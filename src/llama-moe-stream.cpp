#include "llama-moe-stream.h"
#include "llama-moe-hot.h"

#include "llama-impl.h"
#include "llama-model.h"
#include "llama-monitor.h"

#include "hash/hash.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>

#ifdef __linux__
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace {

// O_DIRECT needs the file offset, the length and the buffer aligned to the logical block size of the device
constexpr size_t STREAM_ALIGN = 4096;
// the size of a transparent huge page (x86-64, arm64 with 4 KiB pages)
constexpr size_t THP_SIZE = 2ull*1024*1024;

#ifndef MADV_COLLAPSE
#define MADV_COLLAPSE 25
#endif

// the reads in flight at once, split over the IO threads: an expert is read in several parts. an NVMe drive (Samsung 990 PRO) gives
// 28 % less when 6 MiB or more are requested at the same time (8 threads x 1 MiB 5.7 GB/s, x 512 KiB 7.3 GB/s, 12 x 512 KiB 6.1 GB/s)
constexpr size_t READ_INFLIGHT = 4ull*1024*1024;

constexpr double GiB = 1024.0*1024.0*1024.0;

// the cached experts are saved every that many tokens computed on the CPU
constexpr int STATE_SAVE_TOKENS = 256;

// the usage scores are rescaled when their weight reaches 2^SCORE_RESCALE
constexpr double SCORE_RESCALE = 512.0;

size_t align_down(size_t x, size_t a) { return x / a * a; }
size_t align_up  (size_t x, size_t a) { return (x + a - 1) / a * a; }

double t_now() { return ggml_time_us() * 1e-6; }

const char * policy_name(llama_moe_stream_policy p) {
    switch (p) {
        case LLAMA_MOE_STREAM_POLICY_LRU:  return "lru";
        case LLAMA_MOE_STREAM_POLICY_SLRU: return "slru";
        case LLAMA_MOE_STREAM_POLICY_LFU:  return "lfu";
    }
    return "?";
}

} // namespace

struct llama_moe_stream::impl {
    struct file {
        std::string path;
        int    fd_direct   = -1; // O_DIRECT, -1 if not supported by the file system
        int    fd_buffered = -1; // fallback and fadvise
        size_t size        = 0;

        // O_DIRECT alignment of the file offsets and lengths, and of the memory (statx STATX_DIOALIGN)
        size_t dio_off = STREAM_ALIGN;
        size_t dio_mem = STREAM_ALIGN;

        // the last part of every expert is on the second SSD too, at the same offsets: from the first aligned offset at least cut
        // bytes into the expert, to the aligned end of the expert
        struct part {
            size_t  expert_size;
            int64_t n_expert;
            size_t  cut;
        };
        std::string            path_second;
        int                    fd_second = -1; // O_DIRECT
        std::map<size_t, part> parts;          // by the offset of the tensor
    };

    struct tensor {
        const ggml_tensor * t;

        int     layer;       // index in layers
        int     index;       // index in the tensors of the layer
        int     role;        // index in the banks of the pool, also the staging buffer of its overflow window
        int     file;        // index in files
        size_t  file_offs;   // offset of the data in the file
        size_t  nbytes;
        size_t  expert_size;
        int64_t n_expert;

        // the bank of its role in the pool of the layer (shared by all the layers of the pool)
        ggml_tensor * bank      = nullptr;
        uint8_t *     bank_data = nullptr;

        size_t file_stride;  // from an expert to the next one in the file

        // a residual for large prompt batches (LLAMA_MOE_STREAM_PREFILL), not in the tensors of its layer: it has no RAM
        // cache and no GPU tier, all its selected experts are read from the file
        bool prefill = false;
    };

    struct layer {
        int il;
        int64_t n_expert = 0;
        bool    window   = false; // the cache has an overflow window
        std::vector<int> tensors;

        int     pool      = -1;
        int64_t n_uniform = 0; // cache slots with the uniform split
        int64_t n_min     = 0; // the least cache slots it keeps (n_uniform without a shared pool)
        int64_t n_cached  = 0; // cache slots it has

        std::vector<int32_t> slot_of;   // [n_expert] cache slot of the expert in the pool, -1 if not cached

        // replacement policy
        std::vector<uint64_t> stamp;    // [n_expert] last use
        std::vector<uint8_t>  prot;     // [n_expert] in the protected segment (slru)
        std::vector<double>   score;    // [n_expert] usage by the batches computed on the CPU (generation), decayed
                                        // by their tokens: the eviction order of lfu
        std::vector<double>   rscore;   // [n_expert] usage by all the batches (with the prompts), decayed by all
                                        // the tokens: the order of the reads ahead

        std::vector<uint32_t> mark;     // [n_expert] selected by the current batch
        uint32_t              mark_gen = 0;

        bool dirty = false; // the cached experts changed since the staging buffers were filled

        // when each expert was last evicted (n_evict at the time), 0 = never
        std::vector<uint64_t> evicted_at;
        uint64_t n_evict = 0;

        // statistics of the batches computed on the CPU, since the start
        std::vector<uint64_t> last_use;  // [n_expert] use_tick of the last batch that selected the expert, 0 = never
        uint64_t              use_tick = 0;
        std::vector<uint64_t> sd_hist;   // [n_expert + 1] LRU stack distance of the selected experts, [n_expert] = first use
        std::vector<uint64_t> picks;     // [n_expert] tokens that selected the expert
        uint64_t st_access = 0;
        uint64_t st_hits   = 0;
        uint64_t st_window = 0;

        // prefetch: the slots prefetched for the next batch of this layer, and the experts predicted for it
        std::vector<int32_t> pf_slots;
        std::vector<int32_t> pf_pred;
        bool                 pf_ahead = false; // predicted by the layer before the previous one only

        std::vector<int> visits; // its visits, in the order of the graph

        // some of its experts have to be read now, also of a layer that fits while its RAM is lent out (shrink_cache)
        bool streamed() const { return n_uniform < n_expert || n_cached < n_expert; }
    };

    // a pass through a layer. a looped model computes some layers twice per graph, the second time with an il of its own
    // (llama_model::layer_reuse): the visit li is the first one of layer li, the others follow
    struct visit {
        int li;
        int il;

        // the experts selected in the current graph, for the batches computed on the GPU
        std::vector<int32_t> counts     = {};
        uint32_t             counts_gen = 0;

        // prefill forecast: how many tokens of the batch the router of this layer is predicted to send to each
        // expert (the router of this layer applied to the input of the previous one), valid when fc_gen == graph_gen
        std::vector<int32_t> fc_counts = {};
        uint32_t             fc_gen    = 0;
    };

    // the experts of tensor t in visit vi
    struct use {
        int t;
        int vi;

        bool operator==(const use & o) const { return t == o.t && vi == o.vi; }
    };

    // the eviction order of a cache slot: slru: the probation segment first; lfu: the least used first; then
    // the least recently used first
    struct okey {
        uint8_t  keep;  // 0: a RAM copy of an expert of the GPU tier, evicted first
        uint8_t  prot;
        double   score;
        uint64_t stamp;
        int32_t  slot;

        bool operator<(const okey & o) const {
            if (keep  != o.keep)  { return keep  < o.keep;  }
            if (prot  != o.prot)  { return prot  < o.prot;  }
            if (score != o.score) { return score < o.score; }
            if (stamp != o.stamp) { return stamp < o.stamp; }
            return slot < o.slot;
        }
    };

    // a set of reads to wait for
    struct wait_group {
        int  pending = 0;     // guarded by mtx
        bool error   = false; // guarded by mtx
    };

    // the cache slots of layers with the same experts layout (all of a layer without a shared pool)
    // a bank per role (gate, up, down...): [ne0, ne1, n_slots + n_window], an expert per slot, the window after
    // the slots is an alias of the staging buffer of the role, for the experts of a batch computed on the CPU that
    // do not fit in the cache
    struct pool {
        std::vector<int> layers;
        int64_t n_slots = 0;     // the slots in use: everything but the banks and the windows only sees these
        int64_t n_phys  = 0;     // the slots in the banks, the window after them. n_slots < n_phys while the memory
                                 // of the slots [n_slots, n_phys) is released (shrink_cache)
        bool    window  = false;

        std::vector<int32_t> slot_layer;  // [n_slots] the layer of the expert in the slot
        std::vector<int32_t> slot_expert; // [n_slots] the expert in the slot

        std::set<std::pair<uint64_t, int32_t>> prot; // slru: the protected segment, by (stamp, slot)

        // shared pools: the slots in eviction order, rebuilt when it is not valid
        std::set<okey>    order;
        std::vector<okey> key_of; // [n_slots] the key of the slot in order
        bool              order_valid = false;

        std::vector<ggml_tensor *> bank;      // [n_roles]
        std::vector<uint8_t *>     bank_data; // [n_roles]

        // prefetch, per slot
        std::vector<wait_group> slot_wg;     // the reads of a prefetch into the slot
        std::vector<uint8_t>    busy;        // reads into the slot may be in progress, it cannot be evicted
        std::vector<uint8_t>    pf;          // prefetched for the next batch of its layer, not consumed yet
        std::vector<uint8_t>    pf_started;  // a read of the prefetch was started (guarded by mtx)
        std::vector<int32_t>    pf_vl;       // the expert the prefetch replaced, given its slot back if no read started
        std::vector<int32_t>    pf_ve;
        std::vector<uint8_t>    pf_vprot;
        std::vector<uint64_t>   pf_vevicted;
    };

    enum expert_state : uint8_t {
        EXP_NONE      = 0, // not in the staging buffer
        EXP_PLACED    = 1, // read or being read
        EXP_CANCELLED = 2, // has a place, but its reads were cancelled
    };

    struct slot {
        uint8_t * data = nullptr;

        int    tensor   = -1;    // the tensor held by the staging buffer
        int    visit    = -1;    // for this visit of its layer
        bool   consumed = false; // the tensor was uploaded since it was assigned
        bool   selected = false; // the router selected the experts of the tensor since it was assigned
        size_t fill     = 0;     // bytes of the buffer that are used

        std::vector<size_t>     off;   // [max n_expert] offset of the expert in the buffer
        std::vector<uint8_t>    state; // [max n_expert] expert_state
        std::vector<wait_group> wg;    // [max n_expert] the reads of the expert

        // the uploads from this buffer must finish before it can be overwritten
        ggml_backend_event_t event      = nullptr;
        ggml_backend_t       ev_backend = nullptr;
        bool                 ev_valid   = false; // the event was recorded after the last upload
        bool                 uploading  = false;
    };

    struct job {
        int          file;
        size_t       offs;
        size_t       len;
        uint8_t *    dst;
        wait_group * wg;
        bool         aligned; // offs, len and dst are aligned: read directly, otherwise through a bounce buffer
        bool         second = false; // the second SSD has it too
        int          slot   = -1; // the staging buffer and the expert, for the reads that can be cancelled
        int          expert = -1;
        bool         prefetch = false; // a prefetch into the cache slot pslot of pool
        int          pool     = -1;
        int32_t      pslot    = -1;
    };

    // speculative reads, by rank of the expert in the usage order of its layer, then by submission
    using spec_key = std::pair<int32_t, uint64_t>;

    // user data of the cache ops
    struct op_ctx {
        impl * self;
        int    li;
    };

    // user data of the prefetch and forecast ops
    struct pf_ctx {
        impl * self;
        int    vi;          // the visit whose experts are predicted, -1 if none
        int    src_vi = -1; // the visit whose input predicts them
        int    ahead  = 1;  // vi is the next visit, or the one after it
    };

    bool is_active = false;

    llama_moe_stream_policy policy = LLAMA_MOE_STREAM_POLICY_LRU;

    std::vector<file>   files;
    std::vector<tensor> tensors;
    std::vector<layer>  layers;
    std::vector<pool>   pools;
    std::vector<int32_t> cand; // victim candidates
    std::vector<visit>  visits;
    std::vector<int>    layer_of_il; // [il] index in layers, -1 if not streamed
    std::vector<int>    visit_of_il; // [il] index in visits, -1 if not streamed
    std::vector<op_ctx> op_ctxs;     // [layers.size()]
    std::unordered_map<const ggml_tensor *, int> tensor_idx;
    std::unordered_map<std::string, int>         name_idx;
    int64_t max_n_expert = 0;

    ggml_backend_dev_t target_dev     = nullptr;
    ggml_backend_t     target_backend = nullptr;
    int64_t            n_expert_used  = 0;

    // batches of up to that many tokens are computed on the CPU (LLAMA_MOE_STREAM_CPU_MAX)
    int64_t cpu_max = 32;

    // batches of at least that many tokens add the residuals of the file LLAMA_MOE_STREAM_PREFILL to their experts
    // (LLAMA_MOE_STREAM_PREFILL_MIN, 0: never)
    struct residual {
        ggml_tensor * t = nullptr;
        int     bits_max = 0; // in the file
        int     bits     = 0; // in use
        int     factor   = 1;
    };
    int64_t               prefill_min      = 0;
    bool                  prefill_forced   = false; // set_prefill_forced
    std::string           prefill_path;
    size_t                prefill_slot     = 0; // the staging buffer its largest tensor needs
    ggml_context *        prefill_ctx      = nullptr;
    ggml_backend_buffer_t prefill_buf      = nullptr;
    void *                prefill_map      = nullptr;
    size_t                prefill_map_size = 0;
    std::map<const ggml_tensor *, residual> prefill_of; // by the tensor of the model
    // with the GPU expert tier, at least that many (still within the cache constraints)
    int64_t hot_cpu_max = 0;

    // half-life of the usage scores in tokens (LLAMA_MOE_STREAM_HALFLIFE), of generation in tokens of each sequence
    double halflife = 512.0;
    // LLAMA_MOE_STREAM_TRACE: the selected experts of each layer of the CPU batches are appended to this file
    // (int32 il, k, n, then the k*n ids), for offline studies of the routing
    FILE * trace = nullptr;

    // the weight of a prompt token in the generation scores, relative to a decode token (LLAMA_MOE_STREAM_PROMPT_WEIGHT):
    // with it, a long prompt on another topic moves the eviction order (and the GPU tier) before decode does
    double prompt_weight = 0.0;

    // compute the cached experts while the missing ones are read (LLAMA_MOE_STREAM_OVERLAP)
    bool overlap_mode = false;

    // profile of the batches computed on the CPU (LLAMA_MOE_STREAM_PROFILE): where the time of a token goes
    bool   prof          = false;
    double prof_layer_t0 = 0.0;  // the start of the experts of the current layer (its slots op)
    double prof_last_end = -1.0; // the end of the expert matmuls of the previous layer of the graph
    double prof_graph_t0 = -1.0; // the start of the previous graph
    double prof_graph_w0 = 0.0;  // prof_cpu + prof_between at the start of the previous graph
    // since the last report
    double  prof_outside = 0.0;  // the time of a graph computed on the CPU outside its expert matmuls and between its layers
    int64_t prof_n_outside = 0;
    double  prof_cpu     = 0.0;  // from the slots op of a layer to the end of its expert matmuls
    double  prof_between = 0.0;  // from the end of the expert matmuls of a layer to the slots op of the next one
    double  prof_bytes   = 0.0;  // bytes of the experts computed

    // with overlap_mode: compute the down projection of the cached experts before the wait too
    // (LLAMA_MOE_STREAM_OVERLAP_DOWN=1, default off)
    bool overlap_down_mode = false;

    // the layers with the same experts layout share their cache slots, keeping at least that fraction of their
    // uniform share each (--moe-stream-pool), < 0 = per-layer caches
    double pool_min = -1.0;

    // the statistics of the batches computed on the CPU are logged (and written to the stats file) every that many
    // tokens (LLAMA_MOE_STREAM_INTERVAL)
    int64_t stats_interval = 1024;

    // the GPU expert tier: its experts bypass the cache (the routing of the CPU path is still observed)
    llama_moe_hot *      hot_observer = nullptr;
    llama_moe_hot *      hot_source   = nullptr; // a prompt keeps the tier: its batches on the GPU copy from it
    // [pool][slot] the slot is held: a GPU tier transfer uploads from it, it is not evicted. set between graphs,
    // cleared by the thread of the transfer
    std::vector<std::unique_ptr<std::atomic<uint8_t>[]>> holds;
    std::atomic<int64_t> n_held { 0 };
    std::vector<int32_t> gpu_needed; // the selected experts of a batch that are in the tier

    // the reads of the batch computed on the CPU between the start and the wait ops
    int                  pend_li = -1;
    wait_group           pend_wg;
    std::vector<int32_t> pend_all;   // [k*n] the slot of each selected expert
    std::vector<uint8_t> pend_read;  // [k*n] the expert is being read
    size_t               pend_read_start = 0;

    size_t page_size = 4096;

    // expert cache
    void *         arena      = nullptr; // the cache slots, and the windows mapped over the staging buffers
    size_t         arena_size = 0;
    ggml_backend_buffer_t bank_buf = nullptr;
    ggml_context * bank_ctx   = nullptr;
    std::vector<std::pair<void *, size_t>> bank_ranges; // the parts of the arena that are cache slots

    // transparent huge pages for the cache slots (LLAMA_MOE_STREAM_THP=1): the arena and its regions are aligned to
    // 2 MiB, and after the fill a background thread collapses the slots into huge pages (MADV_COLLAPSE, Linux 6.1+)
    // while no graph is computed. the pages are faulted in as small pages first, so that the startup never waits for
    // the compaction that huge page faults may need (MADV_HUGEPAGE with the default defrag setting)
    bool                 thp = false;
    std::thread          thp_thread;
    std::atomic<bool>    thp_stop { false };
    std::atomic<int>     graphs_running { 0 };
    std::atomic<int64_t> graph_end_us { 0 };
    bool                 thp_fault = true; // advise the next chunks of the cache for huge pages at the fault

    // RAM lent out (shrink_cache / grow_cache): the slots [n_slots, ready[pi]) of each pool are free (faulted in, no
    // expert), [ready[pi], n_phys) are released. grow_thread raises ready, the misses take the free slots
    size_t ram_reserve  = 0;     // RAM left available when the cache grows back (--moe-stream-reserve)
    bool   cache_locked = false; // the slots are locked in RAM (mlock)
    std::unique_ptr<std::atomic<int64_t>[]> ready; // [pools]
    std::thread          grow_thread;
    std::atomic<bool>    grow_stop    { false };
    std::atomic<bool>    grow_running { false };
    std::atomic<bool>    grow_waiting { false }; // grow_thread waits for RAM above the reserve
    std::mutex              grow_mtx;
    std::condition_variable grow_cv;               // wakes grow_thread up for grow_stop
    size_t               filled       = 0;   // bytes of free slots filled by fill_free since the last grow
    size_t               taken        = 0;   // bytes of free slots taken by misses since the last grow, swapped by fill_free
    double               t_filled     = 0.0;
    bool           pinned     = false;

    // staging buffers
    int                   memfd       = -1;      // the staging buffers, so that they can be mapped as windows
    void *                staging     = nullptr; // their mapping
    size_t                staging_size_ = 0;
    ggml_backend_buffer_t host_buf    = nullptr; // fallback without memfd: pinned host buffer
    void *                host_mem    = nullptr; // fallback: normal memory
    size_t                slot_size   = 0;       // the largest part of a tensor that is not cached, with alignment
    std::vector<slot>     slots;

    // pinned memory registration
    bool (*register_fn)(void *, size_t) = nullptr;
    void (*unregister_fn)(void *)       = nullptr;
    std::vector<void *> registered;

    std::string state_path;

    // IO threads
    std::mutex               mtx;
    std::condition_variable  cv_jobs;
    std::condition_variable  cv_done;
    struct reads {
        std::deque<job>         jobs;    // reads that are needed now, first
        std::deque<job>         pf_jobs; // prefetches
        std::deque<job>         bg_jobs; // reads of the GPU tier transfers, after the prefetches
        std::map<spec_key, job> spec;    // speculative reads, when there is nothing else to read
    };
    std::array<reads, 2>     queues;  // [job::second], guarded by mtx
    // the SSD of the model and the second one (LLAMA_MOE_STREAM_SECOND=DIR), each with its own IO threads. the second one takes what it has,
    // the first one takes that too when it has nothing else as urgent to read: the faster one reads more, whatever their speeds are
    struct drive {
        int    pf_inflight = 0;
        // time with at least one read in progress, for the profile
        int    active      = 0;
        double t0          = 0.0;
        double busy        = 0.0;
        double rep_busy    = 0.0;
        size_t bytes       = 0;
        size_t rep_bytes   = 0;
    };
    std::array<drive, 2>     drives;  // guarded by mtx
    std::string              second_dir;
    bool                     second_on = false;
    uint64_t                 spec_seq = 0;
    std::vector<std::thread> workers;
    bool                     stop = false;
    std::atomic<bool>        warned_dio_fallback { false };

    // graph state
    std::vector<use> order; // the tensors streamed by the current graph, in the order of their matmuls
    struct copy_info {
        int vi;
        int pos; // in order, -1 if not streamed
    };
    std::unordered_map<const ggml_tensor *, copy_info> copies; // by the copy of a tensor on the device
    bool     expect_more   = false;
    bool     last_streamed = false;
    int64_t  n_tokens      = 0;
    uint32_t graph_gen     = 0;
    uint64_t clock         = 0;

    // usage scores: an expert selected by a token gets 2^(tclock/halflife - sbase) in rscore, 2^(gclock/halflife - gbase)
    // in score (only generation)
    double tclock = 0.0;
    double sbase  = 0.0;
    double gclock = 0.0;
    double gbase  = 0.0;

    // cross-layer prefetch (LLAMA_MOE_STREAM_PREFETCH=K): while a layer computed on the CPU from the cache is
    // computed, the K experts the router of the next layer selects for its input (with the norm weights of the next
    // layer, LLAMA_MOE_STREAM_PREFETCH_NORM) are read into the cache, at a lower priority than the reads needed now
    int  pf_k            = 0;
    // prefill forecast (LLAMA_MOE_STREAM_FORECAST=1): for the batches computed on the GPU, the experts of the next
    // layer that its router is predicted to select are read ahead first, instead of the most used ones
    bool fc_on           = false;
    int  pf_max_inflight = 1; // prefetch reads in progress at most, per SSD (LLAMA_MOE_STREAM_PREFETCH_INFLIGHT)
    int  pf_inflight_env = 1;
    size_t read_chunk = 0; // the size of one read request
    int  n_slots_env     = 3; // staging buffers (LLAMA_MOE_STREAM_SLOTS)
    bool pin_env         = false; // LLAMA_MOE_STREAM_PIN

    // LLAMA_MOE_STREAM_GPU_AHEAD=1: while the GPU computes a layer of a prompt, the first two expert tensors of the next one, or
    // one, are uploaded into a buffer beside the workspace and copied to their place on the device when their matmul is due.
    // while the matmuls of a layer run, its next tensors go into the parts of the buffer that are free again.
    // a batch that does not leave the memory for it runs without (ahead_open). guarded by mtx, except for what only the thread of the graph changes while no part is open
    static constexpr int    AHEAD_COPIERS = 3;
    static constexpr size_t AHEAD_CHUNK   = 1024*1024;
    struct ahead_part {
        use    u;
        size_t offs = 0;    // in the buffer
        size_t size = 0;    // the place it takes there, for whole experts
        int    slot = -1;   // its staging buffer
        int    busy = 0;    // uploads in progress
        bool   open = true; // its matmul is not due yet
        std::vector<uint8_t> done; // [n_expert]
    };
    struct ahead_item {
        int     part;
        int32_t e;
    };
    bool                        ahead_on   = false;
    int                         ahead_used = 0;     // the tensors the buffer had room for in the last batch on the GPU
    int                         ahead_max  = 2;
    bool                        ahead_hold = false; // the graph uploads what it needs now: nothing beside it
    ggml_context *              ahead_ctx = nullptr;
    ggml_backend_buffer_t       ahead_buf = nullptr;
    ggml_tensor *               ahead_t   = nullptr;
    ggml_backend_sched_t        ahead_sched = nullptr;
    ggml_backend_event_t        ahead_ev  = nullptr; // the last copies out of the buffer
    uint64_t                    ahead_gen = 0;
    std::deque<ahead_part>      ahead_parts; // a deque: parts are added while others are uploaded
    std::deque<ahead_item>      ahead_todo;
    std::vector<ggml_backend_t> ahead_copies;
    std::vector<std::thread>    ahead_threads;
    bool pf_norm         = true;
    // LLAMA_MOE_STREAM_PREFETCH_ADAPTER=FILE: trained routers for the prediction (tools/moe-router)
    std::string pf_adapter_path;
    double pf_prob = 0.5; // LLAMA_MOE_STREAM_PREFETCH_PROB: with an adapter, read the experts that are at least this likely
    double pf_prob2 = 0.6; // LLAMA_MOE_STREAM_PREFETCH_PROB2: the same for the layer after the next one, 1 = no reads for it

    struct pf_adapter {
        ggml_tensor * gate  = nullptr;
        ggml_tensor * bias  = nullptr;
        // the probability of an expert whose score is m above the predicted cut is
        // sigmoid(cal[0]*m + cal[1]*min(m, 0) + cal[2])
        std::array<float, 3> cal = { 0.0f, 0.0f, 0.0f };
    };
    struct pf_target {
        int           next        = -1;      // the next visit
        ggml_tensor * gate_inp    = nullptr;
        ggml_tensor * gate_inp_b  = nullptr;
        ggml_tensor * exp_probs_b = nullptr;
        ggml_tensor * ratio       = nullptr;
        int           next2       = -1;      // the visit after the next one, with an adapter for it
        pf_adapter    adapter;               // for the next layer
        pf_adapter    adapter2;              // for the layer after it
    };
    std::vector<pf_target>             pf_targets; // [visits.size()]
    std::vector<pf_ctx>                pf_op_ctxs;  // [visits.size()]
    std::vector<pf_ctx>                pf_op_ctxs2; // [visits.size()]
    std::vector<ggml_context *>        pf_ctxs;
    std::vector<ggml_backend_buffer_t> pf_bufs;
    std::vector<std::pair<int, int32_t>> busy_list;  // (pool, slot) of the busy slots
    std::vector<std::pair<int, int32_t>> pf_pending; // (pool, slot) of the selected experts whose prefetch is not done
    std::vector<int32_t>               pf_cnt;      // [max n_expert]
    std::vector<float>                 pf_miss;     // [max n_expert]
    std::vector<int32_t>               pf_order;
    std::vector<int32_t>               pf_all;

    // prefetch statistics, since the last report
    int64_t pf_issued    = 0; // experts
    int64_t pf_used      = 0; // selected by the next batch of their layer
    int64_t pf_ready     = 0; // of which the reads were done
    int64_t pf_cancelled = 0; // not selected, no read started: the replaced expert got its slot back
    int64_t pf_wasted    = 0; // not selected, read (partly)
    int64_t pf_noroom    = 0; // predicted, not cached, but no slot could be given
    int64_t pf_pred_sel  = 0; // selected experts that were predicted
    int64_t pf_sel       = 0; // selected experts of the layers with a prediction

    std::vector<int32_t> needed;
    std::vector<int32_t> missing;
    std::vector<int32_t> overflow;
    std::vector<int32_t> cnt;       // [max n_expert] tokens per expert in the current batch
    std::vector<int32_t> ov_index;  // [max n_expert] index in the window, -1 if not in it
    std::vector<uint8_t> being_read; // [max n_expert] read for the current batch
    std::vector<int32_t> rank;

    std::vector<uint8_t> zeros = std::vector<uint8_t>(512, 0); // padding of experts that are not read

    // stats of the current graph
    std::atomic<size_t> bytes_read   { 0 }; // updated by the IO threads
    std::atomic<size_t> bytes_direct { 0 }; // of which read in place into the cache, without a copy
    size_t rep_read   = 0; // bytes_read and bytes_direct at the last decode report
    size_t rep_direct = 0;
    size_t bytes_read_start = 0;
    size_t bytes_up_slot    = 0;
    size_t bytes_up_res     = 0;
    size_t bytes_up_hot     = 0; // copied from the banks of the GPU tier
    size_t bytes_up_ahead   = 0; // uploaded while the GPU computed
    double t_first   = -1.0;
    double t_stalled = 0.0;
    int    n_misses  = 0;
    int    n_wasted  = 0; // tensors in staging buffers reused before they were uploaded
    int    n_noids   = 0; // tensors copied without the selection of the router: all their experts are read
    int64_t pf_need  = 0; // selected experts that were not cached
    int64_t pf_done  = 0; // of which the reads were done when the router selected them
    int64_t pf_queue = 0; // of which the reads were queued or in progress
    size_t  bytes_vain = 0; // read ahead for experts that the router did not select (guarded by mtx)
    int64_t fc_sel   = 0; // forecast: selected experts that were not cached, of the layers with a forecast
    int64_t fc_pred  = 0; // predicted experts that were not cached
    int64_t fc_tp    = 0; // both

    // stats of the batches computed on the CPU, since the last report
    int64_t cpu_tokens  = 0;
    int64_t cpu_batches = 0;
    int64_t cpu_access  = 0;
    int64_t cpu_hits    = 0;
    int64_t cpu_window  = 0;
    size_t  cpu_bytes   = 0;
    double  cpu_t_read  = 0.0;
    double  cpu_t_policy = 0.0; // in the cache bookkeeping of ensure, without waiting for its reads
    // how predictable the misses were: among the 2 / 8 most used experts that were not cached, or most recently evicted
    int64_t cpu_pred_used[2]    = { 0, 0 };
    int64_t cpu_pred_evicted[2] = { 0, 0 };

    // stats file (LLAMA_MOE_STREAM_STATS: a path, or 1 for next to the model; disabled by default)
    std::string stats_path;
    double      alloc_min = 0.5; // minimum slots of a layer in the projected split, relative to the uniform split (LLAMA_MOE_STREAM_ALLOC_MIN)
    double      t_start_all = 0.0;

    struct totals {
        int64_t cpu_tokens = 0, cpu_batches = 0, cpu_access = 0, cpu_hits = 0, cpu_window = 0;
        size_t  cpu_bytes  = 0;
        double  cpu_t_read = 0.0;
        double  cpu_t_policy = 0.0;
        int64_t cpu_pred_used[2] = { 0, 0 }, cpu_pred_evicted[2] = { 0, 0 };
        int64_t gpu_graphs = 0, gpu_tokens = 0, gpu_misses = 0, gpu_wasted = 0, gpu_noids = 0;
        int64_t gpu_pf_need = 0, gpu_pf_done = 0, gpu_pf_queue = 0;
        int64_t gpu_fc_sel = 0, gpu_fc_pred = 0, gpu_fc_tp = 0;
        size_t  gpu_read = 0, gpu_up_slot = 0, gpu_up_res = 0, gpu_up_hot = 0, gpu_up_ahead = 0, gpu_vain = 0;
        double  gpu_time = 0.0, gpu_stalled = 0.0;
    };
    totals tot;  // since the start
    totals last; // of the last interval
    totals agg;  // gpu: the ubatches of the current prompt, logged together

    bool    graph_cached = false; // the current graph was computed from the cache

    llama_monitor * mon = nullptr; // the experts and the graphs are reported while its topics are on
    bool    mon_graph   = false;   // the timeline topic was on at the start of the graph: the counts below are kept
    int64_t mon_t0      = 0;       // start of the current graph
    // reads of the current graph by what became of them, in bytes: read ahead and used, demand (selected, not read
    // ahead: the graph waits for them), read ahead and not selected; and the layers by path
    size_t  mon_used = 0, mon_demand = 0, mon_wasted = 0;
    int     mon_cpu_layers = 0, mon_gpu_layers = 0;
    int64_t mon_stall_us = 0;
    int64_t state_tokens = 0;     // tokens computed on the CPU since the state was saved
    bool    state_dirty  = false;

    impl(const llama_model & model, const std::vector<ggml_backend_t> & backends, const llama_moe_stream_params & params) {
#ifndef __linux__
        GGML_UNUSED(model);
        GGML_UNUSED(backends);
        GGML_UNUSED(params);
        LLAMA_LOG_WARN("moe_stream: MoE streaming is only supported on Linux, disabled\n");
#else
        policy        = params.policy;
        pool_min      = params.pool;
        n_expert_used = model.hparams.n_expert_used_max();
        page_size     = sysconf(_SC_PAGESIZE);

        // the settings first: a bad value throws before any file, memory or thread is taken
        n_slots_env       = (int) llama_env_uint("LLAMA_MOE_STREAM_SLOTS", 3, 2, 256);
        cpu_max           = (int64_t) llama_env_uint("LLAMA_MOE_STREAM_CPU_MAX", cpu_max, 0, INT32_MAX);
        ahead_on          = llama_env_uint("LLAMA_MOE_STREAM_GPU_AHEAD", 0, 0, 1) != 0;
        prefill_min       = (int64_t) llama_env_uint("LLAMA_MOE_STREAM_PREFILL_MIN", prefill_min, 0, INT32_MAX);
        if (const char * path = getenv("LLAMA_MOE_STREAM_PREFILL")) {
            prefill_path = path;
        }
        if (const char * path = getenv("LLAMA_MOE_STREAM_SECOND")) {
            second_dir = path;
        }
        halflife          = llama_env_double("LLAMA_MOE_STREAM_HALFLIFE", halflife, 1.0, 1e12);
        prompt_weight     = llama_env_double("LLAMA_MOE_STREAM_PROMPT_WEIGHT", prompt_weight, 0.0, 1e12);
        overlap_mode      = llama_env_uint("LLAMA_MOE_STREAM_OVERLAP", overlap_mode, 0, 1) != 0;
        prof              = llama_env_uint("LLAMA_MOE_STREAM_PROFILE", prof, 0, 1) != 0;
        thp               = llama_env_uint("LLAMA_MOE_STREAM_THP", thp, 0, 1) != 0;
        if (thp && page_size != 4096) {
            LLAMA_LOG_WARN("moe_stream: THP: needs 4 KiB pages (page size %zu), disabled\n", page_size);
            thp = false;
        }
        pf_k              = (int) llama_env_uint("LLAMA_MOE_STREAM_PREFETCH", pf_k, 0, 1024);
        pf_norm           = llama_env_uint("LLAMA_MOE_STREAM_PREFETCH_NORM", pf_norm, 0, 1) != 0;
        pf_prob           = llama_env_double("LLAMA_MOE_STREAM_PREFETCH_PROB", pf_prob, 0.0, 1.0);
        pf_prob2          = llama_env_double("LLAMA_MOE_STREAM_PREFETCH_PROB2", pf_prob2, 0.0, 1.0);
        if (const char * path = getenv("LLAMA_MOE_STREAM_PREFETCH_ADAPTER")) {
            pf_adapter_path = path;
        }
        fc_on             = llama_env_uint("LLAMA_MOE_STREAM_FORECAST", fc_on, 0, 1) != 0;
        overlap_down_mode = llama_env_uint("LLAMA_MOE_STREAM_OVERLAP_DOWN", overlap_down_mode, 0, 1) != 0;
        alloc_min         = llama_env_double("LLAMA_MOE_STREAM_ALLOC_MIN", alloc_min, 0.0, 1.0);
        stats_interval    = (int64_t) llama_env_uint("LLAMA_MOE_STREAM_INTERVAL", stats_interval, 1, INT64_MAX);
        pin_env           = llama_env_uint("LLAMA_MOE_STREAM_PIN", 0, 0, 1) != 0;
        pf_inflight_env   = (int) llama_env_uint("LLAMA_MOE_STREAM_PREFETCH_INFLIGHT", std::max(1, params.n_threads/2), 1, 1024);

        // the experts are offloaded to the first GPU (see ggml_backend_sched_backend_id_from_cur)
        for (auto * backend : backends) {
            auto * dev = ggml_backend_get_device(backend);
            const auto type = ggml_backend_dev_type(dev);
            if (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                target_dev     = dev;
                target_backend = backend;
                break;
            }
        }
        if (!target_dev) {
            LLAMA_LOG_WARN("moe_stream: no GPU to stream the experts to, MoE streaming disabled\n");
            return;
        }

        if (!collect(model)) {
            return;
        }
        if (prefill_min > 0 && !prefill_path.empty()) {
            load_prefill();
        }
        if (!second_dir.empty()) {
            load_second();
        }

        if (pool_min >= 0.0 && (!model.hdmd.rot.empty() || !model.hdmd.inv.empty())) {
            LLAMA_LOG_WARN("moe_stream: the model has folded Hadamard rotations, the expert cache is not pooled\n");
            pool_min = -1.0;
        }
        make_pools();

        if (const char * env = getenv("LLAMA_MOE_STREAM_TRACE")) {
            trace = fopen(env, "ab");
            if (!trace) {
                LLAMA_LOG_WARN("moe_stream: cannot open the trace file %s\n", env);
            }
        }
        t_start_all = t_now();
        slots.resize(n_slots_env);
        for (auto & sl : slots) {
            sl.off  .assign(max_n_expert, SIZE_MAX);
            sl.state.assign(max_n_expert, EXP_NONE);
            sl.wg = std::vector<wait_group>(max_n_expert);
        }
        cnt     .assign(max_n_expert, 0);
        ov_index.assign(max_n_expert, -1);
        being_read.assign(max_n_expert, 0);

        const int n_threads = std::max(1, params.n_threads);
        read_chunk = std::clamp(align_down(READ_INFLIGHT/n_threads, (size_t) 64*1024), (size_t) 64*1024, (size_t) 1024*1024);

        plan(params.resident, params.reserve, n_threads);
        ram_reserve = params.reserve;

        if (params.state != "none") {
            state_path = params.state.empty() ? files[0].path + ".moe-stream" : params.state;
        }
        if (const char * env = getenv("LLAMA_MOE_STREAM_STATS")) {
            const std::string v = env;
            if (v == "1") {
                stats_path = files[0].path + ".moe-stream-stats.json";
            } else if (!v.empty() && v != "0" && v != "none") {
                stats_path = v;
            }
        }

        for (int i = 0; i < n_threads; ++i) {
            workers.emplace_back([this] { worker(0); });
            if (second_on) {
                workers.emplace_back([this] { worker(1); });
            }
        }

        // the experts are only read with O_DIRECT from now on, drop them from the page cache
        for (const auto & ti : tensors) {
            posix_fadvise(files[ti.file].fd_buffered, ti.file_offs, ti.nbytes, POSIX_FADV_DONTNEED);
        }

        auto * reg = ggml_backend_dev_backend_reg(target_dev);
        if (reg) {
            // the registration of host memory is disabled by default in the CUDA backend, which only uses it for
            // this: enable it unless the user disabled it
            setenv("GGML_CUDA_REGISTER_HOST", "1", 0);
            register_fn   = (bool (*)(void *, size_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_register_host_buffer");
            unregister_fn = (void (*)(void *))         ggml_backend_reg_get_proc_address(reg, "ggml_backend_unregister_host_buffer");
        }

        if (!alloc_staging() || !alloc_cache() || !fill_cache()) {
            return;
        }
        rep_read   = bytes_read;
        rep_direct = bytes_direct;
        {
            std::lock_guard<std::mutex> lk(mtx);
            for (auto & d : drives) {
                d.rep_busy  = d.busy;
                d.rep_bytes = d.bytes;
            }
        }

        setup_prefetch(model);

        check_offload();

        is_active = true;

        size_t bank_bytes = 0;
        for (const auto & r : bank_ranges) {
            bank_bytes += r.second;
        }
        // with all of the slots in huge pages (up to the unaligned ends), there is nothing to collapse
        if (thp && !bank_ranges.empty() && arena_huge_bytes() + bank_ranges.size()*2*THP_SIZE < bank_bytes) {
            if (pinned) {
                LLAMA_LOG_WARN("moe_stream: THP: the cache is pinned (LLAMA_MOE_STREAM_PIN), pinned pages cannot be collapsed, disabled\n");
            } else {
                LLAMA_LOG_INFO("moe_stream: THP: collapsing the cache into huge pages in the background while idle\n");
                thp_thread = std::thread([this] { thp_collapse(); });
            }
        }
#endif
    }

    ~impl() {
        if (trace) {
            fclose(trace);
        }
#ifdef __linux__
        if (is_active) {
            log_gpu();
        }
        if (is_active && state_dirty) {
            save_state();
        }
        if (is_active && tot.cpu_tokens + tot.gpu_tokens > 0) {
            write_stats();
        }
#endif
        {
            std::lock_guard<std::mutex> lk(mtx);
            stop = true;
        }
        cv_jobs.notify_all();
        cv_done.notify_all();
        for (auto & w : workers) {
            w.join();
        }
        for (auto & t : ahead_threads) {
            t.join();
        }
        ahead_free();
        for (auto * b : ahead_copies) {
            ggml_backend_free(b);
        }
        if (ahead_ev) {
            ggml_backend_event_free(ahead_ev);
        }
        thp_stop = true;
        if (thp_thread.joinable()) {
            thp_thread.join();
        }
#ifdef __linux__
        stop_grow();
#endif

#ifdef __linux__
        for (auto & s : slots) {
            if (s.event) {
                ggml_backend_event_free(s.event);
            }
        }
        for (void * p : registered) {
            unregister_fn(p);
        }
        if (bank_ctx) {
            ggml_free(bank_ctx);
        }
        for (auto * b : pf_bufs) {
            ggml_backend_buffer_free(b);
        }
        for (auto * c : pf_ctxs) {
            ggml_free(c);
        }
        if (bank_buf) {
            ggml_backend_buffer_free(bank_buf);
        }
        if (arena) {
            munmap(arena, arena_size);
        }
        if (staging) {
            munmap(staging, staging_size_);
        }
        if (memfd >= 0) {
            close(memfd);
        }
        if (host_buf) {
            ggml_backend_buffer_free(host_buf);
        }
        free(host_mem);
        if (prefill_buf) {
            ggml_backend_buffer_free(prefill_buf);
        }
        if (prefill_ctx) {
            ggml_free(prefill_ctx);
        }
        if (prefill_map) {
            munmap(prefill_map, prefill_map_size);
        }
        for (auto & f : files) {
            if (f.fd_direct >= 0) {
                close(f.fd_direct);
            }
            if (f.fd_second >= 0) {
                close(f.fd_second);
            }
            if (f.fd_buffered >= 0) {
                close(f.fd_buffered);
            }
        }
#endif
    }

#ifdef __linux__
    int open_file(const std::string & path) {
        for (size_t i = 0; i < files.size(); ++i) {
            if (files[i].path == path) {
                return (int) i;
            }
        }

        file f;
        f.path = path;
        f.fd_buffered = open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (f.fd_buffered < 0) {
            LLAMA_LOG_WARN("moe_stream: failed to open %s: %s\n", path.c_str(), strerror(errno));
            return -1;
        }
        f.fd_direct = open(path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
        if (f.fd_direct < 0) {
            LLAMA_LOG_WARN("moe_stream: O_DIRECT is not supported for %s (%s), using buffered reads\n", path.c_str(), strerror(errno));
        }
#ifdef STATX_DIOALIGN
        // the real alignment requirements: usually much less than a page for the memory (4 bytes on NVMe), so that
        // the experts can be read in place into the cache, without a copy through a bounce buffer
        if (f.fd_direct >= 0) {
            struct statx stx;
            if (statx(f.fd_direct, "", AT_EMPTY_PATH, STATX_DIOALIGN, &stx) == 0 && (stx.stx_mask & STATX_DIOALIGN) &&
                    stx.stx_dio_offset_align > 0 && stx.stx_dio_offset_align <= STREAM_ALIGN && stx.stx_dio_mem_align <= STREAM_ALIGN) {
                f.dio_off = stx.stx_dio_offset_align;
                f.dio_mem = std::max<size_t>(1, stx.stx_dio_mem_align);
            }
        }
#endif
        if (f.fd_direct >= 0) {
            LLAMA_LOG_INFO("moe_stream: %s: O_DIRECT alignment %zu bytes (file), %zu bytes (memory)\n", path.c_str(), f.dio_off, f.dio_mem);
        }
        struct stat st;
        if (fstat(f.fd_buffered, &st) == 0) {
            f.size = st.st_size;
        }

        files.push_back(std::move(f));
        return (int) files.size() - 1;
    }

    // the files in second_dir with the name of a file of the model hold a part of its experts, NAME.split tells which one
    // (bench/twossd/mksplit.py). a model without them only uses its own SSD
    void load_second() {
        struct stat st;
        if (stat(second_dir.c_str(), &st) != 0 || !S_ISDIR(st.st_mode)) {
            throw std::runtime_error(format("LLAMA_MOE_STREAM_SECOND: %s is not a folder", second_dir.c_str()));
        }
        size_t bytes = 0;
        for (size_t fi = 0; fi < files.size(); ++fi) {
            auto & f = files[fi];
            const std::string path = second_dir + "/" + f.path.substr(f.path.rfind('/') + 1);
            std::ifstream list(path + ".split");
            if (!list) {
                continue;
            }
            const auto fail = [&](const char * what) {
                throw std::runtime_error(format("moe_stream: %s %s, make it again from %s", path.c_str(), what, f.path.c_str()));
            };
            std::string magic;
            int    version = 0;
            size_t size    = 0;
            if (!(list >> magic >> version >> size) || magic != "moe-stream-split" || version != 1 || size != f.size || f.fd_direct < 0) {
                fail("does not fit the model");
            }
            f.path_second = path;
            f.fd_second   = open(path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
            if (f.fd_second < 0) {
                fail(strerror(errno));
            }
            f.dio_off = STREAM_ALIGN; // for both
            void * mem = nullptr;
            GGML_ASSERT(posix_memalign(&mem, STREAM_ALIGN, 2*STREAM_ALIGN) == 0);
            std::unique_ptr<void, decltype(&free)> buf(mem, free);

            std::string name;
            size_t      offs;
            file::part  p;
            while (list >> name >> offs >> p.expert_size >> p.n_expert >> p.cut) {
                const auto it = name_idx.find(name);
                if (it == name_idx.end()) {
                    continue; // not streamed
                }
                const auto & ti = tensors[it->second];
                if (ti.file != (int) fi || ti.file_offs != offs || ti.file_stride != p.expert_size || ti.expert_size != p.expert_size ||
                        ti.n_expert != p.n_expert || p.cut >= p.expert_size) {
                    fail("does not fit the model");
                }
                // another quant of the same size: a block of an expert from both
                const size_t at = align_up(offs + p.n_expert/2*p.expert_size + p.cut, STREAM_ALIGN);
                uint8_t * a = (uint8_t *) mem;
                if (pread_full(f.fd_direct, a, STREAM_ALIGN, at) != (ssize_t) STREAM_ALIGN ||
                        pread_full(f.fd_second, a + STREAM_ALIGN, STREAM_ALIGN, at) != (ssize_t) STREAM_ALIGN || memcmp(a, a + STREAM_ALIGN, STREAM_ALIGN) != 0) {
                    fail("has other weights than the model");
                }
                f.parts[offs] = p;
                bytes += p.n_expert*(p.expert_size - p.cut);
            }
        }
        second_on = bytes > 0;
        if (second_on) {
            LLAMA_LOG_INFO("moe_stream: second SSD: %.1f GiB of the experts are in %s\n", bytes/GiB, second_dir.c_str());
        } else {
            LLAMA_LOG_INFO("moe_stream: second SSD: nothing of this model in %s, not used\n", second_dir.c_str());
        }
    }

    // find the memory mapped expert tensors in host memory and group them by layer
    bool collect(const llama_model & model) {
        std::map<int, std::vector<tensor>> by_layer;

        int n_unmapped = 0;

        for (const auto & [name, t] : model.tensors_by_name) {
            if (name.find("_exps.weight") == std::string::npos) {
                continue;
            }
            if (!t->buffer || !ggml_backend_buffer_is_host(t->buffer) ||
                ggml_backend_buffer_get_usage(t->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
                continue; // not in host memory
            }
            if (ggml_n_dims(t) != 3 || ggml_nbytes(t) != (size_t) t->nb[2]*t->ne[2]) {
                continue; // not a [.., .., n_expert] tensor with contiguous experts
            }

            int il = -1;
            if (sscanf(name.c_str(), "blk.%d.", &il) != 1 || il < 0) {
                continue;
            }

            std::string path;
            size_t offs = 0;
            if (!model.get_mapped_location(t, path, offs)) {
                n_unmapped++;
                continue;
            }

            const int fi = open_file(path);
            if (fi < 0) {
                n_unmapped++;
                continue;
            }

            tensor ti;
            ti.t           = t;
            ti.layer       = -1;
            ti.index       = -1;
            ti.file        = fi;
            ti.file_offs   = offs;
            ti.nbytes      = ggml_nbytes(t);
            ti.file_stride = t->nb[2];
            ti.expert_size = t->nb[2];
            ti.n_expert    = t->ne[2];

            by_layer[il].push_back(ti);
        }

        if (n_unmapped > 0) {
            LLAMA_LOG_WARN("moe_stream: %d expert tensors in host memory are not memory mapped from the model files, they are not streamed (is mmap disabled?)\n",
                    n_unmapped);
        }

        for (auto & [il, ts] : by_layer) {
            std::sort(ts.begin(), ts.end(), [](const tensor & a, const tensor & b) {
                return a.file != b.file ? a.file < b.file : a.file_offs < b.file_offs;
            });

            layer l;
            l.il       = il;
            l.n_expert = ts[0].n_expert;
            bool ok = true;
            for (const auto & ti : ts) {
                ok = ok && ti.n_expert == l.n_expert;
            }
            if (!ok) {
                LLAMA_LOG_WARN("moe_stream: layer %d has expert tensors with different expert counts, not streamed\n", il);
                continue;
            }

            const int li = (int) layers.size();
            for (auto & ti : ts) {
                ti.layer = li;
                ti.index = (int) l.tensors.size();
                l.tensors.push_back((int) tensors.size());
                tensor_idx[ti.t]     = (int) tensors.size();
                name_idx[ti.t->name] = (int) tensors.size();
                tensors.push_back(ti);
            }
            if ((int) layer_of_il.size() <= il) {
                layer_of_il.resize(il + 1, -1);
            }
            layer_of_il[il] = li;
            max_n_expert = std::max(max_n_expert, l.n_expert);
            layers.push_back(std::move(l));
        }

        if (layers.empty()) {
            LLAMA_LOG_WARN("moe_stream: no memory mapped expert tensors in host memory, MoE streaming disabled\n");
            return false;
        }

        op_ctxs.resize(layers.size());
        for (size_t li = 0; li < layers.size(); ++li) {
            op_ctxs[li] = { this, (int) li };
            visits.push_back({ (int) li, layers[li].il });
            layers[li].visits = { (int) li };
        }
        visit_of_il = layer_of_il;
        const int n_layer_all = (int) model.hparams.n_layer_all;
        const int n_reuse     = (int) model.layer_reuse.size();
        for (int k = 0; k < n_reuse; ++k) {
            const int il  = n_layer_all - n_reuse + k;
            const int src = (int) model.layer_reuse[k];
            layer_of_il.resize(il + 1, -1);
            visit_of_il.resize(il + 1, -1);
            if (layer_of_il[src] >= 0) {
                layer_of_il[il] = layer_of_il[src];
                visit_of_il[il] = (int) visits.size();
                layers[layer_of_il[il]].visits.push_back((int) visits.size());
                visits.push_back({ layer_of_il[il], il });
            }
        }

        return true;
    }

    // the residual of the experts for large prompt batches: finer offsets on top of the experts of the model, which stay where they are
    // (cache, GPU tier, file). the tensors are only mapped to give the graph a tensor in host memory, the staging buffers read them like the
    // others. the first planes of an expert are a coarser residual, only its steps and the planes in use are read
    void load_prefill() {
        const char * path = prefill_path.c_str();
        ggml_context * ctx_file = nullptr;
        gguf_init_params ip = { /*.no_alloc =*/ true, /*.ctx =*/ &ctx_file };
        gguf_context_ptr gguf { gguf_init_from_file(path, ip) };
        ggml_context_ptr ctx_meta { ctx_file };
        const int fi = gguf ? open_file(prefill_path) : -1;
        if (fi < 0 || gguf_find_key(gguf.get(), "prefill_residual.version") < 0) {
            throw std::runtime_error(format("moe_stream: %s is not a residual file", path));
        }
        if (const uint32_t v = gguf_get_val_u32(gguf.get(), gguf_find_key(gguf.get(), "prefill_residual.version")); v != 3) {
            throw std::runtime_error(format("moe_stream: %s is a residual file of version %u, not 3", path, v));
        }
        void * p = mmap(nullptr, files[fi].size, PROT_READ, MAP_SHARED | MAP_NORESERVE, files[fi].fd_buffered, 0);
        if (p == MAP_FAILED) {
            throw std::runtime_error(format("moe_stream: failed to map %s", path));
        }
        prefill_map      = p;
        prefill_map_size = files[fi].size;
        prefill_buf      = ggml_backend_cpu_buffer_from_ptr(p, prefill_map_size);
        ggml_backend_buffer_set_usage(prefill_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        prefill_ctx      = ggml_init({ ggml_tensor_overhead()*(gguf_get_n_tensors(gguf.get()) + 1), nullptr, true });

        // LLAMA_MOE_STREAM_PREFILL_BITS="iq3_s=1,iq4_xs=0": at most so many bits per weight for the experts of these types. all bits of the
        // file for the others
        std::map<std::string, int> most;
        if (const char * env = getenv("LLAMA_MOE_STREAM_PREFILL_BITS")) {
            std::stringstream ss(env);
            for (std::string item; std::getline(ss, item, ','); ) {
                const size_t eq = item.find('=');
                if (eq == std::string::npos || eq == 0 || item.size() != eq + 2 || item[eq + 1] < '0' || item[eq + 1] > '3') {
                    throw std::runtime_error(format("LLAMA_MOE_STREAM_PREFILL_BITS: bad value '%s'", item.c_str()));
                }
                most[item.substr(0, eq)] = item[eq + 1] - '0';
            }
        }

        // a residual only fits the quant it was made for: the hashes of the first 64 KiB of its tensors
        const int64_t k_sha = gguf_find_key(gguf.get(), "prefill_residual.base_sha256");
        if (k_sha < 0 || gguf_get_arr_type(gguf.get(), k_sha) != GGUF_TYPE_STRING || (int64_t) gguf_get_arr_n(gguf.get(), k_sha) != gguf_get_n_tensors(gguf.get())) {
            throw std::runtime_error(format("moe_stream: %s has no hashes of its base", path));
        }
        const auto bytes_of = [&](const char * key) {
            const int64_t k = gguf_find_key(gguf.get(), key);
            if (k < 0 || gguf_get_arr_type(gguf.get(), k) != GGUF_TYPE_UINT8 || (int64_t) gguf_get_arr_n(gguf.get(), k) != gguf_get_n_tensors(gguf.get())) {
                throw std::runtime_error(format("moe_stream: %s has no %s", path, key));
            }
            return (const uint8_t *) gguf_get_arr_data(gguf.get(), k);
        };
        const uint8_t * bits_of = bytes_of("prefill_residual.bits");
        const uint8_t * factors = bytes_of("prefill_residual.factor");
        std::vector<uint8_t> first(64*1024);

        size_t bytes = 0;
        for (ggml_tensor * t = ggml_get_first_tensor(ctx_file); t; t = ggml_get_next_tensor(ctx_file, t)) {
            std::string name = t->name;
            const size_t dot = name.rfind(".residual");
            const auto it = dot == std::string::npos ? name_idx.end() : name_idx.find(name.substr(0, dot) + ".weight");
            const int64_t id = gguf_find_tensor(gguf.get(), t->name);
            const int bits_max = bits_of[id];
            const auto n_bytes = [&](int n_bits) { // of an expert
                const ggml_tensor * w = tensors[it->second].t;
                return (int64_t) ggml_mul_mat_id_residual_steps_size(w->ne[0], bits_max) + n_bits*(w->ne[0]*w->ne[1]/8);
            };
            if (it == name_idx.end() || t->type != GGML_TYPE_I8 || bits_max < 1 || bits_max > 3 || factors[id] < 1 ||
                    t->ne[0] != n_bytes(bits_max) || t->ne[1] != 1 || t->ne[2] != tensors[it->second].n_expert) {
                throw std::runtime_error(format("moe_stream: %s: %s does not fit the experts of the model", path, t->name));
            }
            const tensor base = tensors[it->second];
            const size_t  n_first = std::min(first.size(), base.nbytes);
            if (pread_full(files[base.file].fd_buffered, first.data(), n_first, base.file_offs) != (ssize_t) n_first ||
                    hash_sha256_hex(first.data(), n_first) != gguf_get_arr_str(gguf.get(), k_sha, id)) {
                throw std::runtime_error(format("moe_stream: %s was made for another quant of the model (%s)", path, base.t->name));
            }
            switch (base.t->type) { // what the kernels can add a residual to
                case GGML_TYPE_IQ2_XXS: case GGML_TYPE_IQ2_S: case GGML_TYPE_IQ3_XXS: case GGML_TYPE_IQ3_S: case GGML_TYPE_IQ4_XS:
                case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K: break;
                default: throw std::runtime_error(format("moe_stream: %s: experts of type %s cannot have a residual", path, ggml_type_name(base.t->type)));
            }
            const auto it_most = most.find(ggml_type_name(base.t->type));
            const int  n_bits  = std::min(bits_max, it_most == most.end() ? 3 : it_most->second);
            if (n_bits == 0) {
                continue;
            }
            const size_t offs = gguf_get_data_offset(gguf.get()) + gguf_get_tensor_offset(gguf.get(), id);
            if (offs + ggml_nbytes(t) > prefill_map_size) {
                throw std::runtime_error(format("moe_stream: %s: bad size of %s", path, t->name));
            }

            residual r;
            r.t        = ggml_new_tensor_3d(prefill_ctx, GGML_TYPE_I8, n_bytes(n_bits), 1, t->ne[2]);
            r.bits_max = bits_max;
            r.bits     = n_bits;
            r.factor   = factors[id];
            ggml_set_name(r.t, t->name);
            r.t->buffer = prefill_buf;
            r.t->data   = (uint8_t *) p + offs;

            tensor ti;
            ti.t           = r.t;
            ti.layer       = base.layer;
            ti.index       = -1;
            ti.role        = -1;
            ti.file        = fi;
            ti.file_offs   = offs;
            ti.file_stride = t->nb[2];
            ti.nbytes      = ggml_nbytes(r.t);
            ti.expert_size = r.t->nb[2];
            ti.n_expert    = t->ne[2];
            ti.prefill     = true;
            bytes += ti.nbytes;
            prefill_slot = std::max(prefill_slot, max_slot_bytes(ti, 0));
            prefill_of[base.t] = r;
            tensor_idx[r.t]     = (int) tensors.size();
            name_idx[r.t->name] = (int) tensors.size();
            tensors.push_back(ti);
        }
        for (const auto & m : most) {
            if (std::none_of(tensors.begin(), tensors.end(), [&](const tensor & x) { return !x.prefill && m.first == ggml_type_name(x.t->type); })) {
                LLAMA_LOG_WARN("moe_stream: prefill: LLAMA_MOE_STREAM_PREFILL_BITS: the model has no experts of type %s\n", m.first.c_str());
            }
        }
        LLAMA_LOG_INFO("moe_stream: prefill: batches of %" PRId64 " tokens and more add a residual to %zu expert tensors (%.2f GiB, %s)\n",
                prefill_min, prefill_of.size(), bytes/GiB, path);
    }

    // group the layers in pools: without a shared pool, one per layer, otherwise by experts layout (the type and
    // the shape of each of their tensors)
    void make_pools() {
        pools.clear();
        std::map<std::string, int> by_key;
        for (size_t li = 0; li < layers.size(); ++li) {
            auto & l = layers[li];
            if (pool_min < 0.0) {
                pool p;
                p.layers = { (int) li };
                l.pool = (int) pools.size();
                for (int idx : l.tensors) {
                    tensors[idx].role = tensors[idx].index;
                }
                pools.push_back(std::move(p));
                continue;
            }

            // the roles by name without the layer prefix
            std::vector<std::pair<std::string, int>> roles;
            for (int idx : l.tensors) {
                const char * name = tensors[idx].t->name;
                const char * p    = strchr(name, '.');
                p = p ? strchr(p + 1, '.') : nullptr;
                roles.emplace_back(p ? p + 1 : name, idx);
            }
            std::sort(roles.begin(), roles.end());

            std::string key;
            for (size_t r = 0; r < roles.size(); ++r) {
                const auto * t = tensors[roles[r].second].t;
                char buf[256];
                snprintf(buf, sizeof(buf), "%s:%d:%" PRId64 "x%" PRId64 "x%" PRId64 ":%zu;", roles[r].first.c_str(), (int) t->type,
                        t->ne[0], t->ne[1], t->ne[2], (size_t) t->nb[2]);
                key += buf;
                tensors[roles[r].second].role = (int) r;
            }

            auto it = by_key.find(key);
            if (it == by_key.end()) {
                it = by_key.emplace(key, (int) pools.size()).first;
                pools.emplace_back();
            }
            l.pool = it->second;
            pools[it->second].layers.push_back((int) li);
        }
    }

    bool shared(const layer & l) const {
        return pools[l.pool].layers.size() > 1;
    }

    // the least cache slots of a layer with n slots in the uniform split
    int64_t min_slots(const layer & l, int64_t n) const {
        if (!shared(l)) {
            return n;
        }
        return std::min<int64_t>(n, (int64_t) std::ceil(pool_min*(double) n - 1e-9));
    }

    static size_t mem_available() {
        FILE * f = fopen("/proc/meminfo", "r");
        if (!f) {
            return 0;
        }
        char line[256];
        size_t kb = 0;
        while (fgets(line, sizeof(line), f)) {
            if (sscanf(line, "MemAvailable: %zu kB", &kb) == 1) {
                break;
            }
        }
        fclose(f);
        return kb*1024;
    }

    // the ZFS ARC is not counted in MemAvailable, but it shrinks down to its minimum size when memory is needed
    static size_t arc_evictable() {
        FILE * f = fopen("/proc/spl/kstat/zfs/arcstats", "r");
        if (!f) {
            return 0;
        }
        char line[256];
        char name[128];
        unsigned type = 0;
        unsigned long long value = 0;
        unsigned long long size = 0;
        unsigned long long c_min = 0;
        while (fgets(line, sizeof(line), f)) {
            if (sscanf(line, "%127s %u %llu", name, &type, &value) != 3) {
                continue;
            }
            if (strcmp(name, "size") == 0) {
                size = value;
            } else if (strcmp(name, "c_min") == 0) {
                c_min = value;
            }
        }
        fclose(f);
        return size > c_min ? (size_t) (size - c_min) : 0;
    }

    // the RAM that the cgroup v2 memory limits of the process (its cgroup and the parents) still allow, SIZE_MAX if
    // none. MemAvailable does not see them: in a container, a cache sized from it alone is OOM-killed
    static size_t cgroup_available() {
        std::string path;
        if (FILE * f = fopen("/proc/self/cgroup", "r")) {
            char line[4096];
            while (fgets(line, sizeof(line), f)) {
                if (strncmp(line, "0::", 3) == 0) {
                    path = line + 3;
                    while (!path.empty() && (path.back() == '\n' || path.back() == '/')) {
                        path.pop_back();
                    }
                    break;
                }
            }
            fclose(f);
        }
        if (!path.empty() && path[0] != '/') {
            return SIZE_MAX;
        }
        // the value of a key of a cgroup file (the first word without key), false if absent or not a number ("max")
        auto read_value = [](const std::string & file, const char * key, uint64_t & value) {
            FILE * f = fopen(file.c_str(), "r");
            if (!f) {
                return false;
            }
            char line[256];
            bool found = false;
            const size_t n = key ? strlen(key) : 0;
            while (!found && fgets(line, sizeof(line), f)) {
                if (key && (strncmp(line, key, n) != 0 || line[n] != ' ')) {
                    continue;
                }
                char * end = nullptr;
                const char * p = line + (key ? n + 1 : 0);
                const unsigned long long v = strtoull(p, &end, 10);
                found = end != p;
                value = v;
                if (!key) {
                    break;
                }
            }
            fclose(f);
            return found;
        };
        size_t res = SIZE_MAX;
        for (;;) {
            const std::string dir = "/sys/fs/cgroup" + path;
            uint64_t limit = UINT64_MAX;
            for (const char * name : { "/memory.max", "/memory.high" }) {
                uint64_t v = 0;
                if (read_value(dir + name, nullptr, v)) {
                    limit = std::min(limit, v);
                }
            }
            uint64_t current = 0;
            if (limit != UINT64_MAX && read_value(dir + "/memory.current", nullptr, current)) {
                // the inactive page cache is reclaimed before the limit is hit
                uint64_t inactive_file = 0;
                read_value(dir + "/memory.stat", "inactive_file", inactive_file);
                const uint64_t used = current - std::min(current, inactive_file);
                res = std::min<uint64_t>(res, limit - std::min(limit, used));
            }
            if (path.empty()) {
                break;
            }
            path.resize(path.rfind('/'));
        }
        return res;
    }

    // the RAM the cache can still take: MemAvailable with the evictable ZFS ARC, within the cgroup limits
    static size_t ram_available(size_t * arc_out = nullptr) {
        const size_t arc = arc_evictable();
        if (arc_out) {
            *arc_out = arc;
        }
        return std::min(mem_available() + arc, cgroup_available());
    }

    // the size of a staging buffer for the experts of a tensor that are not cached: each is read as its own
    // aligned range of the file, which can need up to 2 alignment blocks more
    size_t max_slot_bytes(const tensor & ti, int64_t n_cached) const {
        const int64_t n_streamed = ti.n_expert - n_cached;
        if (n_streamed <= 0) {
            return 0;
        }
        return align_up(n_streamed*(ti.expert_size + 2*STREAM_ALIGN), page_size);
    }

    size_t staging_size(double frac) const {
        size_t res = 0;
        for (const auto & l : layers) {
            const int64_t n_cached = min_slots(l, (int64_t) (frac * (double) l.n_expert));
            for (int idx : l.tensors) {
                res = std::max(res, max_slot_bytes(tensors[idx], n_cached));
            }
        }
        return slots.size()*std::max(res, prefill_slot);
    }

    // every layer caches the same fraction of its experts
    // all the experts of a layer have the same size, so the same fraction of experts is the same fraction of bytes
    void plan(size_t resident, size_t reserve, int n_threads) {
        size_t total = 0;
        for (const auto & ti : tensors) {
            total += ti.prefill ? 0 : ti.nbytes;
        }
        slot_size = prefill_slot;

        double frac;
        if (resident == SIZE_MAX) {
            // what is available, minus the reserve, the staging buffers (which shrink as more experts are cached)
            // and the bounce buffers of the IO threads
            size_t arc = 0;
            const size_t avail  = ram_available(&arc);
            const size_t cg     = cgroup_available();
            const size_t bounce = n_threads*(read_chunk + 2*STREAM_ALIGN);
            frac = 0.0;
            for (int i = 0; i < 8; ++i) {
                const double budget = (double) avail - (double) reserve - (double) staging_size(frac) - (double) bounce;
                frac = std::clamp(budget / (double) total, 0.0, 1.0);
            }
            if (cg != SIZE_MAX && cg <= avail) {
                LLAMA_LOG_INFO("moe_stream: auto size: %.2f GiB available (cgroup memory limit), %.2f GiB reserved\n",
                        avail/GiB, reserve/GiB);
            } else if (arc > 0) {
                LLAMA_LOG_INFO("moe_stream: auto size: %.2f GiB available (%.2f GiB of it ZFS ARC), %.2f GiB reserved\n",
                        avail/GiB, arc/GiB, reserve/GiB);
            } else {
                LLAMA_LOG_INFO("moe_stream: auto size: %.2f GiB available, %.2f GiB reserved\n", avail/GiB, reserve/GiB);
            }
        } else {
            frac = std::min(1.0, (double) resident / (double) total);
        }

        for (auto & p : pools) {
            p.n_slots = 0;
        }

        size_t total_res = 0;
        for (auto & l : layers) {
            l.n_uniform = (int64_t) (frac * (double) l.n_expert);
            l.n_min     = min_slots(l, l.n_uniform);
            pools[l.pool].n_slots += l.n_uniform;

            l.slot_of  .assign(l.n_expert, -1);
            l.stamp    .assign(l.n_expert, 0);
            l.prot     .assign(l.n_expert, 0);
            l.score    .assign(l.n_expert, 0.0);
            l.rscore   .assign(l.n_expert, 0.0);
            l.mark     .assign(l.n_expert, 0);
            l.evicted_at.assign(l.n_expert, 0);
            l.last_use  .assign(l.n_expert, 0);
            l.sd_hist   .assign(l.n_expert + 1, 0);
            l.picks     .assign(l.n_expert, 0);

            for (int idx : l.tensors) {
                auto & ti = tensors[idx];
                total_res += (size_t) l.n_uniform * ti.expert_size;
                slot_size = std::max(slot_size, max_slot_bytes(ti, l.n_min));
            }
        }
        for (auto & p : pools) {
            p.slot_layer .assign(p.n_slots, -1);
            p.slot_expert.assign(p.n_slots, -1);
            p.slot_wg     = std::vector<wait_group>(p.n_slots);
            p.busy       .assign(p.n_slots, 0);
            p.pf         .assign(p.n_slots, 0);
            p.pf_started .assign(p.n_slots, 0);
            p.pf_vl      .assign(p.n_slots, -1);
            p.pf_ve      .assign(p.n_slots, -1);
            p.pf_vprot   .assign(p.n_slots, 0);
            p.pf_vevicted.assign(p.n_slots, 0);
        }
        holds.clear();
        for (auto & p : pools) {
            holds.emplace_back(new std::atomic<uint8_t>[p.n_slots]);
            for (int64_t s = 0; s < p.n_slots; ++s) {
                holds.back()[s].store(0);
            }
        }

        LLAMA_LOG_INFO("moe_stream: %zu layers, %.2f GiB of experts, %.2f GiB cached (%" PRId64 "/%" PRId64 " per layer), %s policy\n",
                layers.size(), total/GiB, total_res/GiB, layers[0].n_uniform, layers[0].n_expert, policy_name(policy));

        if (pool_min >= 0.0) {
            int n_shared = 0;
            int n_own    = 0;
            std::string sizes;
            for (const auto & p : pools) {
                if (p.layers.size() > 1) {
                    n_shared++;
                    sizes += (sizes.empty() ? "" : " + ") + std::to_string(p.layers.size());
                } else {
                    n_own++;
                }
            }
            std::string own = n_own == 0 ? "" : n_own == 1 ? ", 1 layer with a unique layout keeps its own cache" :
                ", " + std::to_string(n_own) + " layers with a unique layout keep their own cache";
            LLAMA_LOG_INFO("moe_stream: pooled cache: %d pool%s (%s layers), each layer keeps >= %.0f%% of its share%s\n",
                    n_shared, n_shared == 1 ? "" : "s", sizes.empty() ? "0" : sizes.c_str(), 100.0*pool_min, own.c_str());
        }
    }

    //
    // memory
    //

    bool register_pinned(void * p, size_t n) {
        if (!register_fn || !unregister_fn || n == 0) {
            return false;
        }
        if (!register_fn(p, n)) {
            return false;
        }
        registered.push_back(p);
        return true;
    }

    // the staging buffers: in a memfd, so that each can also be mapped as the overflow window of the cache of the
    // tensors computed on the CPU, and registered as pinned memory for the uploads
    bool alloc_staging() {
        if (slot_size == 0) {
            LLAMA_LOG_INFO("moe_stream: all the experts are cached, nothing to stream\n");
            return true;
        }

        const size_t n_slots = slots.size();
        staging_size_ = n_slots*slot_size;

        uint8_t * base = nullptr;
        bool      pin  = false;

        memfd = memfd_create("moe-stream-staging", MFD_CLOEXEC);
        if (memfd >= 0 && ftruncate(memfd, staging_size_) == 0) {
            void * p = mmap(nullptr, staging_size_, PROT_READ | PROT_WRITE, MAP_SHARED, memfd, 0);
            if (p != MAP_FAILED) {
                staging = p;
                base    = (uint8_t *) p;
                if (mlock(staging, staging_size_) != 0) {
                    LLAMA_LOG_WARN("moe_stream: failed to lock the staging buffers: %s\n", strerror(errno));
                }
                pin = register_pinned(staging, staging_size_);
            }
        }
        if (!base) {
            LLAMA_LOG_WARN("moe_stream: memfd failed (%s), batches computed on the CPU are limited to the cache size\n", strerror(errno));
            if (memfd >= 0) {
                close(memfd);
                memfd = -1;
            }
            if (auto * buft = ggml_backend_dev_host_buffer_type(target_dev)) {
                host_buf = ggml_backend_buft_alloc_buffer(buft, staging_size_ + STREAM_ALIGN);
            }
            if (host_buf) {
                base = (uint8_t *) align_up((size_t) ggml_backend_buffer_get_base(host_buf), STREAM_ALIGN);
                pin  = true;
            } else if (posix_memalign(&host_mem, STREAM_ALIGN, staging_size_) == 0) {
                base = (uint8_t *) host_mem;
            }
        }
        if (!base) {
            LLAMA_LOG_ERROR("moe_stream: failed to allocate %.2f GiB for the staging buffers, MoE streaming disabled\n", staging_size_/GiB);
            return false;
        }

        for (size_t s = 0; s < n_slots; ++s) {
            slots[s].data  = base + s*slot_size;
            slots[s].event = ggml_backend_event_new(target_dev);
        }

        if (!pin) {
            LLAMA_LOG_WARN("moe_stream: the staging buffers are not pinned, uploads from them will be slower\n");
        }
        LLAMA_LOG_INFO("moe_stream: staging: %zu x %.2f GiB %s buffers, %zu IO threads\n",
                n_slots, slot_size/GiB, pin ? "pinned" : "unpinned", workers.size());

        return true;
    }

    // free 2 MiB blocks of the buddy allocator, in all zones (/proc/buddyinfo), -1 if unknown
    int64_t free_huge_blocks() const {
        int hp_order = 0;
        while ((page_size << hp_order) < THP_SIZE) {
            hp_order++;
        }
        std::ifstream f("/proc/buddyinfo");
        std::string line;
        int64_t n = 0;
        bool  any = false;
        while (std::getline(f, line)) {
            std::istringstream ss(line);
            std::string node, node_id, zone, zone_name;
            if (!(ss >> node >> node_id >> zone >> zone_name)) {
                continue;
            }
            int64_t cnt = 0;
            for (int order = 0; ss >> cnt; ++order) {
                if (order >= hp_order) {
                    n += cnt << (order - hp_order);
                }
                any = true;
            }
        }
        return any ? n : -1;
    }

    // the bytes of the cache that the kernel maps with huge pages (/proc/self/smaps)
    size_t arena_huge_bytes() const {
        size_t huge = 0;
        std::ifstream f("/proc/self/smaps");
        std::string line;
        bool in = false;
        const uintptr_t a0 = (uintptr_t) arena;
        const uintptr_t a1 = a0 + arena_size;
        while (std::getline(f, line)) {
            unsigned long b = 0, e = 0;
            if (!line.empty() && line[0] != ' ' && sscanf(line.c_str(), "%lx-%lx", &b, &e) == 2 && line.find('-') < line.find(' ')) {
                in = b >= a0 && e <= a1;
            } else if (in && line.compare(0, 14, "AnonHugePages:") == 0) {
                huge += (size_t) strtoull(line.c_str() + 14, nullptr, 10) * 1024;
            }
        }
        return huge;
    }

    // fault in and lock the cache slots [p, p + n). with LLAMA_MOE_STREAM_THP, each 64 MiB is advised for huge pages
    // before its fault if the buddy allocator has free 2 MiB blocks for it: the faults then take free blocks, without
    // compaction and without a copy. the other chunks stay in small pages (collapsed later, if blocks free up), so
    // that the faults never wait for the compaction of fragmented memory (MADV_HUGEPAGE with the default defrag
    // setting compacts synchronously), and a chunk whose faults took long stops the advice for the rest
    bool lock_pages(uint8_t * p, size_t n) {
        if (!thp) {
            return mlock(p, n) == 0;
        }
        constexpr size_t  STEP    = 32*THP_SIZE;
        constexpr int64_t MARGIN  = 256;    // free blocks left to the others (512 MiB)
        constexpr int64_t SLOW_US = 200000; // a chunk that took longer had to compact
        for (size_t off = 0; off < n; off += STEP) {
            const size_t len = std::min(STEP, n - off);
            bool huge = thp_fault && len % THP_SIZE == 0 && ((uintptr_t) (p + off)) % THP_SIZE == 0;
            if (huge) {
                huge = free_huge_blocks() >= (int64_t) (len/THP_SIZE) + MARGIN;
            }
            if (huge && madvise(p + off, len, MADV_HUGEPAGE) != 0) {
                huge = false;
            }
            const int64_t t = ggml_time_us();
            if (mlock(p + off, len) != 0) {
                return false;
            }
            if (huge && ggml_time_us() - t > SLOW_US) {
                thp_fault = false;
            }
        }
        return true;
    }

    // the collapse of the cache slots into huge pages (LLAMA_MOE_STREAM_THP), on its own thread: a few huge pages per
    // call, only while no graph has been computed for a second, so that the copies and the compaction they may need
    // neither delay the startup nor take memory bandwidth from a batch. the kernel keeps the contents.
    // MADV_COLLAPSE fails a range for many transient or local reasons (pages being read or migrated: EAGAIN, but also
    // EINVAL for a part it cannot collapse), and it still collapses the rest of the range: such chunks are retried in
    // later passes. only a probe on a private test mapping decides whether the kernel supports it at all
    void thp_collapse() {
        constexpr size_t  CHUNK   = 8*THP_SIZE;
        constexpr int64_t IDLE_US = 1000000;
        constexpr int     PASSES  = 4;

        auto thp_setting = [](const char * name) {
            std::ifstream f(std::string("/sys/kernel/mm/transparent_hugepage/") + name);
            std::string s;
            std::getline(f, s);
            return s.empty() ? std::string("?") : s;
        };

        // probe: one touched, aligned huge page of our own
        {
            void * p = mmap(nullptr, 2*THP_SIZE, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (p == MAP_FAILED) {
                return;
            }
            uint8_t * a = (uint8_t *) align_up((size_t) p, THP_SIZE);
            memset(a, 1, THP_SIZE);
            const int rc  = madvise(a, THP_SIZE, MADV_COLLAPSE);
            const int err = errno;
            munmap(p, 2*THP_SIZE);
            if (rc != 0 && err != EAGAIN && err != ENOMEM && err != EBUSY) {
                LLAMA_LOG_WARN("moe_stream: THP: MADV_COLLAPSE does not work here (%s; enabled: %s), the cache stays in small pages\n",
                        strerror(err), thp_setting("enabled").c_str());
                return;
            }
        }

        const double t0 = t_now();
        double t_work   = 0.0;

        auto idle = [&]() {
            while (!thp_stop) {
                if (graphs_running.load() == 0 && ggml_time_us() - graph_end_us.load() >= IDLE_US) {
                    return true;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
            return false;
        };

        std::vector<std::pair<size_t, size_t>> todo; // aligned [begin, end)
        size_t total = 0;
        for (const auto & r : bank_ranges) {
            const size_t b = align_up((size_t) r.first, THP_SIZE);
            const size_t e = ((size_t) r.first + r.second) / THP_SIZE * THP_SIZE;
            for (size_t c = b; c < e; c += CHUNK) {
                todo.emplace_back(c, std::min(c + CHUNK, e));
                total += std::min(c + CHUNK, e) - c;
            }
        }

        // ENOMEM: no free 2 MiB block, even after compaction. with nearly all of the RAM locked, freeing the small
        // pages of a collapsed range rarely makes a new block, so a run of them ends the pass, and a pass that
        // collapses nothing ends the work, instead of compacting in vain for minutes
        constexpr int MAX_NOMEM_RUN = 32;

        std::map<int, int64_t> n_err; // errno -> chunks that failed in the last pass
        bool out_of_blocks = false;
        for (int pass = 0; pass < PASSES && !todo.empty() && !out_of_blocks; ++pass) {
            std::vector<std::pair<size_t, size_t>> again;
            n_err.clear();
            int    nomem_run = 0;
            size_t n_ok      = 0;
            for (size_t i = 0; i < todo.size(); ++i) {
                const auto & c = todo[i];
                if (nomem_run >= MAX_NOMEM_RUN) {
                    again.insert(again.end(), todo.begin() + i, todo.end());
                    n_err[ENOMEM] += (int64_t) (todo.size() - i);
                    break;
                }
                if (!idle()) {
                    return;
                }
                const double t  = t_now();
                const int    rc = madvise((void *) c.first, c.second - c.first, MADV_COLLAPSE);
                const int    err = errno;
                t_work += t_now() - t;
                if (rc != 0) {
                    again.push_back(c);
                    n_err[err]++;
                    nomem_run = err == ENOMEM ? nomem_run + 1 : 0;
                } else {
                    n_ok++;
                    nomem_run = 0;
                }
            }
            out_of_blocks = n_ok == 0 && n_err.count(ENOMEM) > 0;
            todo.swap(again);
            if (!todo.empty() && pass + 1 < PASSES && !out_of_blocks) {
                // give the compaction and the reads in flight time before the next pass
                for (int i = 0; i < 50 && !thp_stop; ++i) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(100));
                }
            }
        }

        const size_t huge = arena_huge_bytes();

        std::string fails;
        for (const auto & [err, n] : n_err) {
            fails += (fails.empty() ? "" : ", ") + std::to_string(n) + " x " + strerror(err);
        }
        LLAMA_LOG_INFO("moe_stream: THP: %.2f of %.2f GiB of the cache in huge pages after %.1f s of work (%.1f s since the start)%s%s%s\n",
                huge/GiB, total/GiB, t_work, t_now() - t0,
                fails.empty() ? "" : "; chunks still failing: ", fails.c_str(), fails.empty() ? "" : (" (defrag: " + thp_setting("defrag") + ")").c_str());
        if (out_of_blocks) {
            LLAMA_LOG_INFO("moe_stream: THP: no free 2 MiB blocks are left: physical memory was fragmented when the cache was allocated."
                    " Compacting it right before the start (as root: sync; echo 3 > /proc/sys/vm/drop_caches; echo 1 > /proc/sys/vm/compact_memory) lets more of it collapse\n");
        }
    }

    //
    // lending RAM out (shrink_cache / grow_cache), e.g. while the GPUs are suspended for another program
    //
    // every slot [0, n_slots) of a pool always holds an expert, and everything but the banks and the windows only
    // looks at those slots. shrinking moves the experts kept from the tail of the slots into the slots of the evicted
    // ones, then lowers n_slots: the slots [n_slots, n_phys) are unreachable (no slot_of points to them, they are not
    // in the eviction order, the loops end at n_slots), and their memory is unlocked and dropped. growing locks it
    // again in the background, chunk by chunk, with no read: each chunk raises ready[pi], and the slots
    // [n_slots, ready[pi]) are free. a miss or a prefetch takes the free slot n_slots (raising n_slots) before it
    // evicts anything, and fill_free reads the most used experts that are not cached into the rest while idle.
    // the windows stay at n_phys. shrinking and fill_free run between graphs, with no read into the cache in progress
    //

    // the bytes of a slot of a pool: one expert of each of its tensors
    size_t slot_bytes(const pool & p) const {
        size_t b = 0;
        for (int idx : layers[p.layers[0]].tensors) {
            b += tensors[idx].expert_size;
        }
        return b;
    }

    // no graph and no read into the cache in progress, so that its slots and their memory can change
    bool cache_quiet() {
        if (graphs_running.load() != 0 || pend_li >= 0 || n_held.load() != 0) {
            return false;
        }
        drain_prefetch(true);
        wait_pf_pending();
        for (const auto & p : pools) {
            for (int64_t s = 0; s < p.n_phys; ++s) {
                if (p.busy[s] || p.pf[s]) {
                    return false;
                }
            }
        }
        for (const auto & l : layers) {
            if (!l.pf_slots.empty() || !l.pf_pred.empty()) {
                return false;
            }
        }
        return true;
    }

    // fault in (and lock, if the cache is locked) [b, b + n): with THP, huge pages only where free 2 MiB blocks are
    // available, as at the start, and small pages elsewhere (MADV_NOHUGEPAGE: no synchronous compaction)
    bool fault_released(uint8_t * b, size_t n) {
        constexpr size_t  STEP    = 32*THP_SIZE;
        constexpr int64_t MARGIN  = 256;
        for (size_t off = 0; off < n; off += STEP) {
            const size_t len = std::min(STEP, n - off);
            if (thp) {
                const bool huge = thp_fault && free_huge_blocks() >= (int64_t) (len/THP_SIZE) + MARGIN;
                madvise(b + off, len, huge ? MADV_HUGEPAGE : MADV_NOHUGEPAGE);
            }
            if (cache_locked && mlock(b + off, len) != 0) {
                return false;
            }
        }
        return true;
    }

    // [b, e) of a bank, rounded inwards (release) or outwards (fault) to pages
    void page_range(uint8_t * b, uint8_t * e, bool inwards, uint8_t *& pb, size_t & n) const {
        const size_t lo = inwards ? align_up((size_t) b, page_size) : (size_t) b / page_size * page_size;
        const size_t hi = inwards ? (size_t) e / page_size * page_size : align_up((size_t) e, page_size);
        pb = (uint8_t *) lo;
        n  = hi > lo ? hi - lo : 0;
    }

    // the slot bookkeeping is consistent: the slots in use and the cached experts map to each other one to one, each
    // layer counts the experts it has, and the released slots hold none. aborts otherwise: an inconsistency here
    // would compute experts from the data of others
    void check_cache(const char * what) const {
        for (size_t pi = 0; pi < pools.size(); ++pi) {
            const auto & p = pools[pi];
            int64_t sum = 0;
            for (int li : p.layers) {
                const auto & l = layers[li];
                int64_t n = 0;
                for (int64_t e = 0; e < l.n_expert; ++e) {
                    const int32_t sl = l.slot_of[e];
                    if (sl < 0) {
                        continue;
                    }
                    if (sl >= p.n_slots || p.slot_layer[sl] != li || p.slot_expert[sl] != e) {
                        GGML_ABORT("moe_stream: %s: expert %d of layer %d maps to slot %d, which does not hold it", what, (int) e, l.il, sl);
                    }
                    n++;
                }
                if (n != l.n_cached) {
                    GGML_ABORT("moe_stream: %s: layer %d has %d cached experts, counts %d", what, l.il, (int) n, (int) l.n_cached);
                }
                sum += n;
            }
            if (sum != p.n_slots) {
                GGML_ABORT("moe_stream: %s: pool %d has %d slots in use and %d cached experts", what, (int) pi, (int) p.n_slots, (int) sum);
            }
            for (int64_t sl = p.n_slots; sl < p.n_phys; ++sl) {
                if (p.slot_layer[sl] != -1 || p.slot_expert[sl] != -1 || p.busy[sl] || p.pf[sl]) {
                    GGML_ABORT("moe_stream: %s: released slot %d of pool %d is in use", what, (int) sl, (int) pi);
                }
            }
        }
    }

    // with THP: the huge pages of the cache, for the logs
    std::string thp_note() const {
        if (!thp) {
            return "";
        }
        size_t res = 0;
        for (const auto & p : pools) {
            res += (size_t) p.n_phys*slot_bytes(p);
        }
        res -= std::min(res, lent_bytes());
        char buf[96];
        snprintf(buf, sizeof(buf), ", %.2f of %.2f GiB of the cache in huge pages", arena_huge_bytes()/GiB, res/GiB);
        return buf;
    }

    // the bytes of the released slots of all the pools, and of the free ones
    size_t lent_bytes() const {
        size_t b = 0;
        for (size_t pi = 0; ready && pi < pools.size(); ++pi) {
            b += (size_t) (pools[pi].n_phys - ready[pi].load(std::memory_order_acquire))*slot_bytes(pools[pi]);
        }
        return b;
    }

    size_t free_bytes() const {
        size_t b = 0;
        for (size_t pi = 0; ready && pi < pools.size(); ++pi) {
            b += (size_t) (ready[pi].load(std::memory_order_acquire) - pools[pi].n_slots)*slot_bytes(pools[pi]);
        }
        return b;
    }

    // the free slot n_slots of pool pi for expert e of layer li (slot_of is left to the caller), -1 if none is ready
    int32_t take_free(int pi, int li, int32_t e) {
        auto & p = pools[pi];
        if (!ready || p.n_slots >= ready[pi].load(std::memory_order_acquire)) {
            return -1;
        }
        const int32_t s = (int32_t) p.n_slots++;
        taken += slot_bytes(p);
        auto & l = layers[li];
        l.n_cached++;
        l.dirty          = true;
        state_dirty      = true;
        p.slot_layer [s] = li;
        p.slot_expert[s] = e;
        if (p.order_valid) {
            if ((int64_t) p.key_of.size() <= s) {
                p.key_of.resize(p.n_phys);
            }
            p.key_of[s] = make_key(p, s);
            p.order.insert(p.key_of[s]);
        }
        return s;
    }

    void stop_grow() {
        {
            std::lock_guard<std::mutex> lk(grow_mtx);
            grow_stop = true;
        }
        grow_cv.notify_all();
        if (grow_thread.joinable()) {
            grow_thread.join();
        }
        grow_stop = false;
    }

    size_t shrink_cache(size_t bytes) {
        if (!is_active || bytes == 0 || bank_ranges.empty()) {
            return 0;
        }
        if (pinned) {
            LLAMA_LOG_WARN("moe_stream: shrink: the cache is pinned (LLAMA_MOE_STREAM_PIN), it cannot release memory\n");
            return 0;
        }
        // the collapse into huge pages works on this memory
        thp_stop = true;
        if (thp_thread.joinable()) {
            thp_thread.join();
        }
        if (!cache_quiet()) {
            LLAMA_LOG_WARN("moe_stream: shrink: the cache is in use, nothing released\n");
            return 0;
        }
        stop_grow();

        size_t total = 0;
        for (const auto & p : pools) {
            total += (size_t) p.n_slots*slot_bytes(p);
        }
        if (total == 0) {
            return 0;
        }

        const double t0 = t_now();
        size_t freed = 0;
        for (size_t pi = 0; pi < pools.size(); ++pi) {
            auto & p = pools[pi];
            const size_t sb = slot_bytes(p);
            if (p.n_slots == 0 || sb == 0) {
                continue;
            }
            // its share of the bytes, the free slots first, no layer below its least slots
            const int64_t r_old = ready[pi].load();
            const size_t  want  = (size_t) ((double) bytes*(double) p.n_slots*(double) sb/(double) total);
            const size_t  fr    = (size_t) (r_old - p.n_slots)*sb;
            int64_t room = 0;
            for (int li : p.layers) {
                room += std::max<int64_t>(0, layers[li].n_cached - layers[li].n_min);
            }
            const int64_t k = std::clamp<int64_t>((int64_t) ((want > fr ? want - fr : 0)/sb), 0, room);

            const int64_t n_old = p.n_slots;
            const int64_t n_new = n_old - k;
            const auto & roles = layers[p.layers[0]].tensors;

            if (k > 0) {
                // the victims: the least valuable experts by the policy (lfu: the least used), each layer keeping its least slots
                std::vector<int32_t> by_value(p.n_slots);
                for (int32_t i = 0; i < (int32_t) p.n_slots; ++i) {
                    by_value[i] = i;
                }
                auto colder = [&](int32_t a, int32_t b) {
                    const auto & la = layers[p.slot_layer[a]];
                    const auto & lb = layers[p.slot_layer[b]];
                    const int32_t ea = p.slot_expert[a];
                    const int32_t eb = p.slot_expert[b];
                    if (policy == LLAMA_MOE_STREAM_POLICY_LFU && la.score[ea] != lb.score[eb]) {
                        return la.score[ea] < lb.score[eb];
                    }
                    if (policy == LLAMA_MOE_STREAM_POLICY_SLRU && la.prot[ea] != lb.prot[eb]) {
                        return la.prot[ea] < lb.prot[eb];
                    }
                    if (la.stamp[ea] != lb.stamp[eb]) {
                        return la.stamp[ea] < lb.stamp[eb];
                    }
                    return a < b;
                };
                std::sort(by_value.begin(), by_value.end(), colder);
                std::vector<int64_t> left(layers.size(), 0);
                for (int li : p.layers) {
                    left[li] = layers[li].n_cached - layers[li].n_min;
                }
                std::vector<uint8_t> victim(p.n_slots, 0);
                int64_t n_victims = 0;
                for (int32_t sl : by_value) {
                    if (n_victims == k) {
                        break;
                    }
                    const int lo = p.slot_layer[sl];
                    if (left[lo] > 0) {
                        left[lo]--;
                        victim[sl] = 1;
                        n_victims++;
                    }
                }
                GGML_ASSERT(n_victims == k);

                // evict the victims
                for (int32_t sl = 0; sl < (int32_t) n_old; ++sl) {
                    if (!victim[sl]) {
                        continue;
                    }
                    auto & lv = layers[p.slot_layer[sl]];
                    const int32_t v = p.slot_expert[sl];
                    GGML_ASSERT(lv.slot_of[v] == sl);
                    if (lv.prot[v]) {
                        lv.prot[v] = 0;
                        p.prot.erase({ lv.stamp[v], sl });
                    }
                    lv.slot_of[v]    = -1;
                    lv.evicted_at[v] = ++lv.n_evict;
                    lv.n_cached--;
                    lv.dirty = true;
                }

                // move the kept experts of the tail [n_new, n_old) into the slots of the victims before it
                std::vector<int32_t> into, from;
                for (int32_t sl = 0; sl < (int32_t) n_new; ++sl) {
                    if (victim[sl]) {
                        into.push_back(sl);
                    }
                }
                for (int32_t sl = (int32_t) n_new; sl < (int32_t) n_old; ++sl) {
                    if (!victim[sl]) {
                        from.push_back(sl);
                    }
                }
                GGML_ASSERT(into.size() == from.size());
                for (size_t i = 0; i < from.size(); ++i) {
                    const int32_t f = from[i];
                    const int32_t d = into[i];
                    const int     lt = p.slot_layer[f];
                    const int32_t et = p.slot_expert[f];
                    auto & lt_ = layers[lt];
                    GGML_ASSERT(lt_.slot_of[et] == f);
                    for (int idx : roles) {
                        const auto & ti = tensors[idx];
                        uint8_t * base = p.bank_data[ti.role];
                        memcpy(base + (size_t) d*ti.expert_size, base + (size_t) f*ti.expert_size, ti.expert_size);
                    }
                    if (lt_.prot[et]) {
                        p.prot.erase({ lt_.stamp[et], f });
                        p.prot.emplace(lt_.stamp[et], d);
                    }
                    lt_.slot_of[et]  = d;
                    p.slot_layer [d] = lt;
                    p.slot_expert[d] = et;
                    lt_.dirty = true;
                }
                for (int32_t sl = (int32_t) n_new; sl < (int32_t) n_old; ++sl) {
                    p.slot_layer [sl] = -1;
                    p.slot_expert[sl] = -1;
                }
                p.n_slots     = n_new;
                p.order_valid = false;
                p.order.clear();
            }

            // release the memory of the slots [n_new, r_old) of each bank: the ones emptied and the free ones
            if (r_old > n_new) {
                for (int idx : roles) {
                    const auto & ti = tensors[idx];
                    uint8_t * base = p.bank_data[ti.role];
                    uint8_t * pb;
                    size_t    n;
                    page_range(base + (size_t) n_new*ti.expert_size, base + (size_t) r_old*ti.expert_size, true, pb, n);
                    if (n > 0) {
                        if (cache_locked) {
                            munlock(pb, n);
                        }
                        madvise(pb, n, MADV_DONTNEED);
                    }
                }
                ready[pi].store(n_new);
                freed += (size_t) (r_old - n_new)*sb;
            }
        }

        check_cache("shrink");
        state_dirty = true;
        LLAMA_LOG_INFO("moe_stream: shrink: released %.2f GiB of the expert cache in %.2f s (%.2f GiB released in all), %.2f GiB available%s\n",
                freed/GiB, t_now() - t0, lent_bytes()/GiB, mem_available()/GiB, thp_note().c_str());
        return freed;
    }

    // grow_thread: fault in the released slots chunk by chunk (no read), each chunk free for the misses as soon as it
    // is in. while the available RAM is down to the reserve (e.g. the buffers of a prompt) it waits for RAM to come
    // back, until all of it is taken back or a shrink stops it
    void regrow() {
        constexpr size_t CHUNK   = 256u*1024*1024;
        constexpr int    POLL_MS = 1000;
        const double t0 = t_now();
        size_t grown    = 0;
        double t_waited = 0.0;
        bool   logged   = false;
        std::string why;
        for (size_t pi = 0; pi < pools.size() && !grow_stop && why.empty(); ++pi) {
            const auto & p = pools[pi];
            const size_t sb = slot_bytes(p);
            if (sb == 0) {
                continue;
            }
            const auto & roles = layers[p.layers[0]].tensors;
            const int64_t step = std::max<int64_t>(1, (int64_t) (CHUNK/sb));
            for (int64_t a = ready[pi].load(); a < p.n_phys && !grow_stop; ) {
                const int64_t b = std::min(p.n_phys, a + step);
                const size_t avail = ram_available();
                if (avail < ram_reserve + (size_t) (b - a)*sb) {
                    if (!logged) {
                        logged = true;
                        LLAMA_LOG_INFO("moe_stream: grow: took back %.2f GiB, the available RAM is down to the reserve (%.2f GiB available), waiting for it to take back %.2f GiB more\n",
                                grown/GiB, avail/GiB, lent_bytes()/GiB);
                    }
                    grow_waiting = true;
                    const double tw = t_now();
                    {
                        std::unique_lock<std::mutex> lk(grow_mtx);
                        grow_cv.wait_for(lk, std::chrono::milliseconds(POLL_MS), [this] { return grow_stop.load(); });
                    }
                    t_waited += t_now() - tw;
                    continue;
                }
                grow_waiting = false;
                bool ok = true;
                for (int idx : roles) {
                    const auto & ti = tensors[idx];
                    uint8_t * base = p.bank_data[ti.role];
                    uint8_t * pb;
                    size_t    n;
                    page_range(base + (size_t) a*ti.expert_size, base + (size_t) b*ti.expert_size, false, pb, n);
                    if (n > 0 && !fault_released(pb, n)) {
                        ok = false;
                        break;
                    }
                }
                if (!ok) {
                    why = std::string("cannot lock the memory of the cache again (") + strerror(errno) + ")";
                    // the chunk stays released (the pages shared with the slots before it are kept)
                    for (int idx : roles) {
                        const auto & ti = tensors[idx];
                        uint8_t * base = p.bank_data[ti.role];
                        uint8_t * pb;
                        size_t    n;
                        page_range(base + (size_t) a*ti.expert_size, base + (size_t) b*ti.expert_size, true, pb, n);
                        if (n > 0) {
                            munlock(pb, n);
                            madvise(pb, n, MADV_DONTNEED);
                        }
                    }
                    break;
                }
                ready[pi].store(b, std::memory_order_release);
                grown += (size_t) (b - a)*sb;
                a = b;
            }
        }
        const size_t lent = lent_bytes();
        if (!why.empty()) {
            LLAMA_LOG_WARN("moe_stream: grow: took back %.2f GiB in %.2f s, %.2f GiB stay released: %s (%.2f GiB available)%s\n",
                    grown/GiB, t_now() - t0, lent/GiB, why.c_str(), mem_available()/GiB, thp_note().c_str());
        } else {
            LLAMA_LOG_INFO("moe_stream: grow: took back %.2f GiB of the expert cache in %.2f s in the background (%.2f s of it waiting for RAM, %.2f GiB still released), %.2f GiB available%s\n",
                    grown/GiB, t_now() - t0, t_waited, lent/GiB, mem_available()/GiB, thp_note().c_str());
        }
        grow_waiting = false;
        grow_running = false;
    }

    // start taking the released memory back in the background, returns the bytes released at the call
    size_t grow_cache() {
        if (!is_active || !ready || grow_running) {
            return 0;
        }
        const size_t lent = lent_bytes();
        if (lent == 0) {
            return 0;
        }
        if (grow_thread.joinable()) {
            grow_thread.join();
        }
        LLAMA_LOG_INFO("moe_stream: grow: taking %.2f GiB of the expert cache back in the background, the misses fill it before they evict\n", lent/GiB);
        grow_stop    = false;
        grow_running = true;
        filled       = 0;
        taken        = 0;
        t_filled     = 0.0;
        grow_thread  = std::thread([this] { regrow(); });
        return lent;
    }

    // released memory is being taken back, or some of it is still free. what the thread waits for does not count: it may never come
    bool refilling() const {
        return free_bytes() > 0 || (grow_running && !grow_waiting && lent_bytes() > 0);
    }

    // between graphs: read the most used experts that are not cached into up to bytes of the free slots, then (lfu)
    // let them replace the least used cached ones, up to the bytes of free slots that the misses took without the
    // admission test. returns the bytes left to do: free slots, released ones while they are taken back, and swaps
    size_t fill_free(size_t bytes) {
        if (!is_active || !ready) {
            return 0;
        }
        if (policy != LLAMA_MOE_STREAM_POLICY_LFU) {
            taken = 0;
        }
        // the RAM the thread waits for is filled by the misses, or by the next idle period, once it is in
        const auto left = [&] { return free_bytes() + (grow_running && !grow_waiting ? lent_bytes() : 0) + taken; };
        if ((free_bytes() == 0 && taken == 0) || !cache_quiet()) {
            return left();
        }

        const double t0 = t_now();
        wait_group wg;
        size_t got     = 0;
        size_t swapped = 0;
        for (size_t pi = 0; pi < pools.size() && got < bytes; ++pi) {
            auto & p = pools[pi];
            const size_t sb = slot_bytes(p);
            if (sb == 0) {
                continue;
            }

            // the most used experts that are not cached, the most used first
            std::vector<std::pair<int, int32_t>> cands;
            for (int li : p.layers) {
                const auto & l = layers[li];
                for (int32_t e = 0; e < (int32_t) l.n_expert; ++e) {
                    if (l.slot_of[e] < 0 && !in_tier(li, e)) {
                        cands.emplace_back(li, e);
                    }
                }
            }
            const int64_t n_free = ready[pi].load(std::memory_order_acquire) - p.n_slots;
            const int64_t n_swap = policy == LLAMA_MOE_STREAM_POLICY_LFU ? (int64_t) (taken/sb) : 0;
            const int64_t n_want = std::min<int64_t>((int64_t) cands.size(), std::min<int64_t>(n_free + n_swap, (int64_t) ((bytes - got + sb - 1)/sb)));
            if (n_want <= 0) {
                continue;
            }
            std::partial_sort(cands.begin(), cands.begin() + n_want, cands.end(), [&](const auto & a, const auto & b) {
                const auto & la = layers[a.first];
                const auto & lb = layers[b.first];
                if (la.score[a.second] != lb.score[b.second]) {
                    return la.score[a.second] > lb.score[b.second];
                }
                if (la.rscore[a.second] != lb.rscore[b.second]) {
                    return la.rscore[a.second] > lb.rscore[b.second];
                }
                return la.stamp[a.second] > lb.stamp[b.second];
            });

            // into the free slots
            const int64_t n_old = p.n_slots;
            const int64_t g = std::min(n_free, n_want);
            for (int64_t i = 0; i < g; ++i) {
                const int32_t sl = (int32_t) (p.n_slots + i);
                const int     li = cands[i].first;
                const int32_t e  = cands[i].second;
                auto & l = layers[li];
                l.slot_of[e]      = sl;
                l.prot[e]         = 0;
                l.n_cached++;
                l.dirty           = true;
                p.slot_layer [sl] = li;
                p.slot_expert[sl] = e;
                read_experts(l, e, sl, 1, wg);
            }
            p.n_slots += g;
            got       += (size_t) g*sb;

            // over the least used cached experts, while that is a gain, each layer keeping its least slots (not the
            // slots being read into above)
            if (n_want > g) {
                std::vector<int32_t> victims(n_old);
                for (int32_t s = 0; s < (int32_t) n_old; ++s) {
                    victims[s] = s;
                }
                std::sort(victims.begin(), victims.end(), [&](int32_t a, int32_t b) { return evict_before(p, a, b); });
                size_t j = 0;
                for (int64_t i = g; i < n_want && j < victims.size(); ++i) {
                    const int     li = cands[i].first;
                    const int32_t e  = cands[i].second;
                    auto & l = layers[li];
                    int32_t s = -1;
                    for (; j < victims.size(); ++j) {
                        const int lo = p.slot_layer[victims[j]];
                        if (lo == li || layers[lo].n_cached > layers[lo].n_min) {
                            s = victims[j++];
                            break;
                        }
                    }
                    if (s < 0) {
                        break;
                    }
                    const int lo = p.slot_layer[s];
                    auto & lv = layers[lo];
                    const int32_t v = p.slot_expert[s];
                    if (!in_tier(lo, v) && l.score[e] <= lv.score[v]) {
                        break; // the next ones are no gain either
                    }
                    if (lv.prot[v]) {
                        lv.prot[v] = 0;
                        p.prot.erase({ lv.stamp[v], s });
                    }
                    lv.slot_of[v]    = -1;
                    lv.evicted_at[v] = ++lv.n_evict;
                    lv.dirty         = true;
                    if (lo != li) {
                        lv.n_cached--;
                        l.n_cached++;
                    }
                    l.slot_of[e]     = s;
                    l.prot[e]        = 0;
                    l.dirty          = true;
                    p.slot_layer [s] = li;
                    p.slot_expert[s] = e;
                    read_experts(l, e, s, 1, wg);
                    got     += sb;
                    swapped += sb;
                }
            }
            p.order_valid = false;
            p.order.clear();
        }
        if (!wait(wg)) {
            GGML_ABORT("moe_stream: grow: failed to read the experts into the cache");
        }
        check_cache("fill");
        state_dirty = true;

        // nothing more to gain once a call does less than it could
        taken = got >= bytes ? taken - std::min(taken, swapped) : 0;
        filled   += got;
        t_filled += t_now() - t0;
        const size_t rest = left();
        if (rest == 0 && filled > 0) {
            LLAMA_LOG_INFO("moe_stream: grow: read %.2f GiB of the most used experts in %.2f s while idle, into free slots and over less used ones\n", filled/GiB, t_filled);
        }
        return rest;
    }

    // the cache: for each role of each pool its slots, ending at a page boundary, followed by its overflow window if any
    bool alloc_cache() {
        struct region {
            int    pool;
            int    role;
            int    t;      // a tensor of the role
            size_t bank;   // bytes of the cache slots
            size_t padded; // rounded up to pages
            bool   window;
        };
        std::vector<region> regions;
        size_t total = 0;
        size_t total_banks = 0;
        int    n_windows = 0;

        // with huge pages each region starts at a 2 MiB boundary: the slots are padded at their front, and the address
        // space after a window is rounded up (left unmapped from the memfd and never touched)
        const size_t align   = thp ? THP_SIZE : page_size;
        const size_t win_len = thp ? align_up(slot_size, THP_SIZE) : slot_size;

        ready.reset(new std::atomic<int64_t>[pools.size()]);
        for (size_t pi = 0; pi < pools.size(); ++pi) {
            auto & p = pools[pi];
            p.n_phys = p.n_slots;
            ready[pi].store(p.n_phys);
            const auto & l0 = layers[p.layers[0]];
            // a window per role, each over its own staging buffer
            p.window = memfd >= 0 && l0.n_min < l0.n_expert && l0.tensors.size() <= slots.size();
            p.bank     .assign(l0.tensors.size(), nullptr);
            p.bank_data.assign(l0.tensors.size(), nullptr);
            for (int li : p.layers) {
                layers[li].window = p.window;
            }
            for (int idx : l0.tensors) {
                const auto & ti = tensors[idx];
                region r;
                r.pool   = (int) pi;
                r.role   = ti.role;
                r.t      = idx;
                r.bank   = p.n_phys*ti.expert_size;
                r.padded = align_up(r.bank, align);
                r.window = p.window;
                if (r.bank == 0 && !r.window) {
                    continue;
                }
                total       += r.padded + (r.window ? win_len : 0);
                total_banks += r.bank;
                n_windows   += r.window;
                regions.push_back(r);
            }
        }
        if (regions.empty()) {
            return true;
        }

        const double t_start = t_now();

        arena_size = total;
        {
            // with huge pages: map 2 MiB more and trim it to an aligned arena
            const size_t extra = thp ? THP_SIZE : 0;
            void * p = mmap(nullptr, arena_size + extra, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
            if (p == MAP_FAILED) {
                LLAMA_LOG_ERROR("moe_stream: failed to allocate %.2f GiB for the expert cache: %s\n", total_banks/GiB, strerror(errno));
                return false;
            }
            uint8_t * base = (uint8_t *) p;
            if (extra > 0) {
                uint8_t * aligned = (uint8_t *) align_up((size_t) base, THP_SIZE);
                if (aligned > base) {
                    munmap(base, aligned - base);
                }
                if (aligned + arena_size < base + arena_size + extra) {
                    munmap(aligned + arena_size, (base + arena_size + extra) - (aligned + arena_size));
                }
                base = aligned;
            }
            arena = base;
        }

        const bool want_pin = pin_env;

        bool lock_failed = false;
        cache_locked = true;
        size_t n_pinned = 0;

        uint8_t * cur = (uint8_t *) arena;
        std::vector<uint8_t *> starts(regions.size());
        for (size_t i = 0; i < regions.size(); ++i) {
            const auto & r  = regions[i];

            if (r.padded > 0) {
                // locking also allocates all the pages now
                if (!lock_failed && !lock_pages(cur, r.padded)) {
                    lock_failed  = true;
                    cache_locked = false;
                    LLAMA_LOG_WARN("moe_stream: failed to lock the expert cache (%s), it may be swapped out\n", strerror(errno));
                    LLAMA_LOG_WARN("moe_stream: raise the limit with 'ulimit -l unlimited' (or LimitMEMLOCK=infinity for a systemd service)\n");
                }
                if (want_pin && register_pinned(cur, r.padded)) {
                    n_pinned += r.padded;
                }
                bank_ranges.emplace_back(cur, r.padded);
            }
            starts[i] = cur + r.padded - r.bank;
            cur += r.padded;

            if (r.window) {
                void * p = mmap(cur, slot_size, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, memfd, (off_t) (r.role*slot_size));
                if (p == MAP_FAILED) {
                    LLAMA_LOG_ERROR("moe_stream: failed to map an overflow window: %s\n", strerror(errno));
                    return false;
                }
                cur += win_len;
            }
        }

        bank_buf = ggml_backend_cpu_buffer_from_ptr(arena, arena_size);
        ggml_backend_buffer_set_usage(bank_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        ggml_init_params ip = {
            /*.mem_size   =*/ ggml_tensor_overhead()*(regions.size() + 1),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        bank_ctx = ggml_init(ip);

        for (size_t i = 0; i < regions.size(); ++i) {
            const auto & r  = regions[i];
            const auto & ti = tensors[r.t];
            auto       & p  = pools[r.pool];

            const int64_t n_window = r.window ? (int64_t) (slot_size / ti.expert_size) : 0;
            for (int li : p.layers) {
                GGML_ASSERT(!r.window || n_window >= layers[li].n_expert - layers[li].n_min);
            }

            ggml_tensor * bank = ggml_new_tensor_3d(bank_ctx, ti.t->type, ti.t->ne[0], ti.t->ne[1], p.n_phys + n_window);
            GGML_ASSERT((size_t) bank->nb[2] == ti.expert_size);
            if (p.layers.size() > 1) {
                const char * name = ti.t->name;
                const char * dot  = strchr(name, '.');
                dot = dot ? strchr(dot + 1, '.') : nullptr;
                ggml_format_name(bank, "pool%d.%s.cache", r.pool, dot ? dot + 1 : name);
            } else {
                ggml_format_name(bank, "%s.cache", ti.t->name);
            }
            ggml_backend_tensor_alloc(bank_buf, bank, starts[i]);
            p.bank     [r.role] = bank;
            p.bank_data[r.role] = starts[i];

            for (int li : p.layers) {
                for (int idx : layers[li].tensors) {
                    if (tensors[idx].role == r.role) {
                        tensors[idx].bank      = bank;
                        tensors[idx].bank_data = starts[i];
                    }
                }
            }
        }

        pinned = want_pin && n_pinned > 0;

        LLAMA_LOG_INFO("moe_stream: cache: %.2f GiB %s in %.1f s, %d overflow windows\n",
                total_banks/GiB, pinned ? "pinned" : "locked", t_now() - t_start, n_windows);
        if (thp) {
            LLAMA_LOG_INFO("moe_stream: THP: %.2f of %.2f GiB of the cache faulted in huge pages%s\n", arena_huge_bytes()/GiB, total_banks/GiB,
                    thp_fault ? "" : " (stopped advising: free memory needed compaction)");
        }

        return true;
    }

    // read the experts of the slots [s0, s0 + n) of a layer, which hold consecutive experts from e0
    void read_experts(const layer & l, int64_t e0, int64_t s0, int64_t n, wait_group & wg) {
        for (int idx : l.tensors) {
            const auto & ti = tensors[idx];
            submit_bounce(ti.file, ti.file_offs + e0*ti.expert_size, n*ti.expert_size, ti.bank_data + s0*ti.expert_size, wg);
        }
    }

    // the slots of each layer of a pool, from the number of experts it wants: the same proportions, each layer
    // keeping at least n_min, the pool full
    void split_pool(const pool & p, const std::vector<int64_t> & want, std::vector<int64_t> & n) const {
        const size_t m = p.layers.size();
        n.assign(m, 0);
        if (m == 1) {
            n[0] = p.n_slots;
            return;
        }
        double sum = 0.0;
        for (size_t i = 0; i < m; ++i) {
            sum += (double) want[i];
        }
        const double scale = sum > 0.0 ? (double) p.n_slots / sum : 0.0;
        std::vector<double> ideal(m);
        int64_t used = 0;
        for (size_t i = 0; i < m; ++i) {
            const auto & l = layers[p.layers[i]];
            ideal[i] = sum > 0.0 ? (double) want[i]*scale : (double) l.n_uniform;
            n[i] = std::clamp<int64_t>((int64_t) ideal[i], l.n_min, l.n_expert);
            used += n[i];
        }
        while (used != p.n_slots) {
            // the layer furthest from its ideal size in the direction needed
            int64_t best = -1;
            double  bd   = 0.0;
            for (size_t i = 0; i < m; ++i) {
                const auto & l = layers[p.layers[i]];
                const double d = used < p.n_slots ? ideal[i] - (double) n[i] : (double) n[i] - ideal[i];
                const bool ok = used < p.n_slots ? n[i] < l.n_expert : n[i] > l.n_min;
                if (ok && (best < 0 || d > bd)) {
                    best = (int64_t) i;
                    bd   = d;
                }
            }
            GGML_ASSERT(best >= 0);
            const int64_t step = used < p.n_slots ? 1 : -1;
            n[best] += step;
            used    += step;
        }
    }

    // fill the cache with the saved experts, or the first ones
    bool fill_cache() {
        std::vector<std::vector<int32_t>> saved(layers.size());
        std::vector<uint8_t> has_saved(layers.size(), 0);
        const int n_loaded = load_state(saved, has_saved);

        const double t_start = t_now();
        const size_t read_start   = bytes_read;
        const size_t direct_start = bytes_direct;

        wait_group wg;
        std::vector<int64_t> want;
        std::vector<int64_t> n;
        for (auto & p : pools) {
            // a run of slots per layer, sized like the saved lists
            want.clear();
            for (int li : p.layers) {
                want.push_back(has_saved[li] ? (int64_t) saved[li].size() : layers[li].n_uniform);
            }
            split_pool(p, want, n);

            int64_t base = 0;
            for (size_t i = 0; i < p.layers.size(); ++i) {
                const int li = p.layers[i];
                auto & l = layers[li];
                l.n_cached = n[i];

                // the saved experts first, most recently used first, then the first experts that are not cached yet
                int64_t s = base;
                for (size_t j = 0; j < saved[li].size() && s < base + n[i]; ++j) {
                    const int32_t e = saved[li][j];
                    l.slot_of[e]     = (int32_t) s;
                    p.slot_layer [s] = li;
                    p.slot_expert[s] = e;
                    l.stamp[e]       = (uint64_t) (saved[li].size() - j);
                    s++;
                }
                int64_t e = 0;
                for (; s < base + n[i]; ++s) {
                    while (l.slot_of[e] >= 0) {
                        e++;
                    }
                    l.slot_of[e]     = (int32_t) s;
                    p.slot_layer [s] = li;
                    p.slot_expert[s] = (int32_t) e;
                }

                // read runs of consecutive experts in consecutive slots together
                for (int64_t s0 = base; s0 < base + n[i]; ) {
                    int64_t k = 1;
                    while (s0 + k < base + n[i] && p.slot_expert[s0 + k] == p.slot_expert[s0] + k) {
                        k++;
                    }
                    read_experts(l, p.slot_expert[s0], s0, k, wg);
                    s0 += k;
                }
                base += n[i];
            }
        }
        if (!wait(wg)) {
            LLAMA_LOG_ERROR("moe_stream: failed to read the experts into the cache\n");
            return false;
        }

        const double t    = std::max(t_now() - t_start, 1e-6);
        const size_t read = bytes_read - read_start;
        LLAMA_LOG_INFO("moe_stream: cache: filled %.2f GiB in %.1f s (%.2f GiB/s, %.0f%% in place), %s\n",
                read/GiB, t, read/GiB/t, 100.0*(bytes_direct - direct_start)/std::max<size_t>(read, 1), n_loaded > 0 ? ("experts of " + std::to_string(n_loaded) + " layers from " + state_path).c_str() : "first experts");

        return true;
    }

    // the largest batch of a layer computed on the CPU, hot_max: the limit of the tier's graphs (set_hot_cpu_max)
    int64_t cpu_limit(const layer & l, int64_t hot_max) const {
        const int64_t limit = std::max(cpu_max, hot_max);
        if (l.n_min >= l.n_expert || l.window) {
            return limit;
        }
        // without a window, all the experts of a batch must fit in the cache
        return std::min<int64_t>(limit, n_expert_used > 0 ? l.n_min / n_expert_used : 0);
    }

    // log how batches are computed
    void check_offload() {
        int64_t lim = INT64_MAX;
        for (const auto & l : layers) {
            lim = std::min(lim, cpu_limit(l, hot_cpu_max));
        }
        LLAMA_LOG_INFO("moe_stream: batches of up to %" PRId64 " tokens on the CPU from the cache%s, larger ones on %s\n",
                lim, overlap_mode ? (overlap_down_mode ? " (reads overlapped with gate, up and down)" : " (reads overlapped with gate and up)") : "", ggml_backend_name(target_backend));
        if (lim < cpu_max) {
            LLAMA_LOG_WARN("moe_stream: without overflow windows, batches on the CPU are limited to %" PRId64 " tokens\n", lim);
        }
        if (!stats_path.empty()) {
            LLAMA_LOG_INFO("moe_stream: statistics written to %s every %" PRId64 " tokens\n", stats_path.c_str(), stats_interval);
        }
    }

    //
    // saved state: the cached experts of each layer, most recently used first, and the usage scores
    //

    // the saved experts of each layer, most recently used first
    int load_state(std::vector<std::vector<int32_t>> & saved, std::vector<uint8_t> & has_saved) {
        if (state_path.empty()) {
            return 0;
        }
        std::ifstream in(state_path);
        if (!in) {
            return 0;
        }

        std::string line;
        if (!std::getline(in, line) || line != "moe-stream-state 3") {
            LLAMA_LOG_WARN("moe_stream: %s is not a state file, ignored\n", state_path.c_str());
            return 0;
        }

        int n_loaded = 0;
        while (std::getline(in, line)) {
            std::istringstream ss(line);
            if (line.rfind("s ", 0) == 0) {
                // scores
                std::string tag;
                int il = -1;
                int64_t n_expert = 0;
                if (!(ss >> tag >> il >> n_expert) || il < 0 || il >= (int) layer_of_il.size() || layer_of_il[il] < 0) {
                    continue;
                }
                auto & l = layers[layer_of_il[il]];
                if (n_expert != l.n_expert) {
                    continue;
                }
                for (int64_t e = 0; e < l.n_expert; ++e) {
                    double v = 0.0;
                    if (!(ss >> v)) {
                        break;
                    }
                    l.score[e] = std::isfinite(v) && v > 0.0 ? v : 0.0;
                }
                continue;
            }
            int il = -1;
            int64_t n_expert = 0;
            int64_t count = 0;
            if (!(ss >> il >> n_expert >> count) || il < 0 || il >= (int) layer_of_il.size() || layer_of_il[il] < 0) {
                continue;
            }
            const int li = layer_of_il[il];
            auto & l = layers[li];
            if (n_expert != l.n_expert) {
                continue;
            }
            std::vector<uint8_t> seen(l.n_expert, 0);
            auto & list = saved[li];
            list.clear();
            for (int64_t i = 0; i < count; ++i) {
                int64_t e = -1;
                if (!(ss >> e) || e < 0 || e >= l.n_expert || seen[e]) {
                    continue;
                }
                seen[e] = 1;
                list.push_back((int32_t) e);
            }
            has_saved[li] = 1;
            n_loaded++;
        }
        clock = 1ull << 20;

        // the reads ahead start from the same usage (both clocks are at 0)
        for (auto & l : layers) {
            l.rscore = l.score;
        }

        return n_loaded;
    }

    void save_state() {
#ifdef LLAMA_PLAYGROUND
        return; // the usage of an edited model
#endif
        if (state_path.empty()) {
            return;
        }
        const std::string tmp = state_path + ".tmp";
        {
            std::ofstream out(tmp);
            if (!out) {
                static bool warned = false;
                if (!warned) {
                    LLAMA_LOG_WARN("moe_stream: cannot write %s, the cached experts are not saved\n", tmp.c_str());
                    warned = true;
                }
                return;
            }
            out << "moe-stream-state 3\n";
            out.precision(6);
            const double w = gweight();
            std::vector<int32_t> es;
            for (const auto & l : layers) {
                es.clear();
                const auto & p = pools[l.pool];
                for (int64_t s = 0; s < p.n_slots; ++s) {
                    const int32_t e = p.slot_expert[s];
                    // a slot reserved for an expert of the tier: saved with the tier below
                    if (p.slot_layer[s] == &l - layers.data() && !(l.slot_of[e] < 0 && hot_observer && hot_observer->contains(l.il, e))) {
                        es.push_back(e);
                    }
                }
                std::sort(es.begin(), es.end(), [&](int32_t a, int32_t b) { return l.stamp[a] > l.stamp[b]; });
                // the experts of the GPU tier are not in RAM (their slots hold other experts): saved first, the most
                // used first, so that a restart caches them
                if (hot_observer) {
                    std::vector<int32_t> hot;
                    for (int32_t e = 0; e < (int32_t) l.n_expert; ++e) {
                        if (l.slot_of[e] < 0 && hot_observer->contains(l.il, e)) {
                            hot.push_back(e);
                        }
                    }
                    std::sort(hot.begin(), hot.end(), [&](int32_t a, int32_t b) { return l.score[a] > l.score[b]; });
                    es.insert(es.begin(), hot.begin(), hot.end());
                }
                out << l.il << " " << l.n_expert << " " << es.size();
                for (int32_t e : es) {
                    out << " " << e;
                }
                out << "\n";

                // relative to the current weight, so that they are restored at the scale of a fresh clock
                out << "s " << l.il << " " << l.n_expert;
                for (int64_t e = 0; e < l.n_expert; ++e) {
                    out << " " << l.score[e]/w;
                }
                out << "\n";
            }
        }
        if (rename(tmp.c_str(), state_path.c_str()) != 0) {
            LLAMA_LOG_WARN("moe_stream: failed to save %s: %s\n", state_path.c_str(), strerror(errno));
            return;
        }
        state_dirty  = false;
        state_tokens = 0;
    }

    //
    // usage scores: each selection adds 2^(tclock/halflife), relative to sbase, the scores are rescaled before
    // the weights get large, so they never overflow
    //

    // the weight of a selection in rscore: all the tokens advance its clock
    double weight() const {
        return std::exp2(tclock/halflife - sbase);
    }

    void advance(int64_t n) {
        tclock += (double) n;
        if (tclock/halflife - sbase > SCORE_RESCALE) {
            const double f = std::exp2(-SCORE_RESCALE);
            for (auto & l : layers) {
                for (auto & v : l.rscore) {
                    v *= f;
                }
            }
            sbase += SCORE_RESCALE;
        }
    }

    // the weight of a selection in score: only the tokens of the batches computed on the CPU (generation) advance its
    // clock, so that a long prompt does not erase what generation used. its unit is a token of each sequence of the
    // batch: with many sequences the experts of each one stay as long as with one
    double gweight() const {
        return std::exp2(gclock/halflife - gbase);
    }

    void gadvance(double n) {
        gclock += n;
        if (gclock/halflife - gbase > SCORE_RESCALE) {
            const double f = std::exp2(-SCORE_RESCALE);
            for (auto & l : layers) {
                for (auto & v : l.score) {
                    v *= f;
                }
            }
            for (auto & p : pools) {
                p.order_valid = false;
            }
            gbase += SCORE_RESCALE;
        }
    }

    // the order in which the experts of a layer that are not cached are read: most used first, or with a forecast
    // of this batch, the most predicted first, then the others most used first
    // prefill: of a residual, all its experts
    void ranked(const visit & v, std::vector<int32_t> & out, bool prefill) const {
        const auto & l = layers[v.li];
        out.clear();
        // the experts that the batches copy from the GPU tier are not read ahead
        ggml_backend_dev_t hot_dev = hot_source ? ggml_backend_get_device(target_backend) : nullptr;
        for (int64_t e = 0; e < l.n_expert; ++e) {
            if (prefill || (l.slot_of[e] < 0 && !(hot_dev && hot_source->holds(l.il, e, hot_dev)))) {
                out.push_back((int32_t) e);
            }
        }
        if (v.fc_gen == graph_gen && (int64_t) v.fc_counts.size() == l.n_expert) {
            std::stable_sort(out.begin(), out.end(), [&](int32_t a, int32_t b) {
                if (v.fc_counts[a] != v.fc_counts[b]) {
                    return v.fc_counts[a] > v.fc_counts[b];
                }
                return l.rscore[a] > l.rscore[b];
            });
            return;
        }
        std::stable_sort(out.begin(), out.end(), [&](int32_t a, int32_t b) { return l.rscore[a] > l.rscore[b]; });
    }

    //
    // replacement policy, for the batches computed on the CPU
    //

    // a GPU tier transfer uploads from the slot
    bool held(const pool & p, int32_t s) const {
        return holds[&p - pools.data()][s].load(std::memory_order_acquire) != 0;
    }

    // the expert is in the GPU tier: its RAM copy is not read by the CPU path
    bool in_tier(int li, int32_t e) const {
        return hot_observer != nullptr && hot_observer->contains(layers[li].il, e);
    }

    // the order of eviction of the cache slots of a pool: the RAM copies of the experts of the GPU tier first, then
    // lru: the least recently used first; slru: the same, the probation segment first; lfu: the least used first
    bool evict_before(const pool & p, int32_t a, int32_t b) const {
        const auto & la = layers[p.slot_layer[a]];
        const auto & lb = layers[p.slot_layer[b]];
        const int32_t ea = p.slot_expert[a];
        const int32_t eb = p.slot_expert[b];
        const bool ta = in_tier(p.slot_layer[a], ea);
        const bool tb = in_tier(p.slot_layer[b], eb);
        if (ta != tb) {
            return ta;
        }
        if (policy == LLAMA_MOE_STREAM_POLICY_SLRU && la.prot[ea] != lb.prot[eb]) {
            return la.prot[ea] < lb.prot[eb];
        }
        if (policy == LLAMA_MOE_STREAM_POLICY_LFU && la.score[ea] != lb.score[eb]) {
            return la.score[ea] < lb.score[eb];
        }
        if (la.stamp[ea] != lb.stamp[eb]) {
            return la.stamp[ea] < lb.stamp[eb];
        }
        return a < b;
    }

    // a slot of the pool of layer li that a missing expert of li can take: an expert of li that the batch did not
    // select, or, if steal, an expert of another layer that has more than its least slots
    bool can_evict(const pool & p, int li, int32_t s, bool steal) const {
        if (p.busy[s] || p.pf[s] || held(p, s)) {
            return false; // reads into it may be in progress
        }
        const int lo = p.slot_layer[s];
        if (lo == li) {
            return layers[li].mark[p.slot_expert[s]] != layers[li].mark_gen;
        }
        return steal && layers[lo].n_cached > layers[lo].n_min;
    }

    okey make_key(const pool & p, int32_t s) const {
        const auto & l = layers[p.slot_layer[s]];
        const int32_t e = p.slot_expert[s];
        okey k;
        k.keep  = !in_tier(p.slot_layer[s], e);
        k.prot  = policy == LLAMA_MOE_STREAM_POLICY_SLRU ? l.prot[e] : 0;
        k.score = policy == LLAMA_MOE_STREAM_POLICY_LFU  ? l.score[e] : 0.0;
        k.stamp = l.stamp[e];
        k.slot  = s;
        return k;
    }

    // the policy state of the expert in slot s changed
    void rekey(pool & p, int32_t s) {
        if (!p.order_valid) {
            return;
        }
        p.order.erase(p.key_of[s]);
        p.key_of[s] = make_key(p, s);
        p.order.insert(p.key_of[s]);
    }

    void build_order(pool & p) {
        p.order.clear();
        p.key_of.resize(p.n_slots);
        for (int32_t s = 0; s < (int32_t) p.n_slots; ++s) {
            p.key_of[s] = make_key(p, s);
            p.order.insert(p.key_of[s]);
        }
        p.order_valid = true;
    }

    // the victim candidates of layer li among its own experts, the first n_want in eviction order at the front
    void collect_victims(const pool & p, int li, size_t n_want) {
        cand.clear();
        const auto & l = layers[li];
        for (int64_t e = 0; e < l.n_expert; ++e) {
            if (l.slot_of[e] >= 0 && l.mark[e] != l.mark_gen && !p.busy[l.slot_of[e]] && !p.pf[l.slot_of[e]] && !held(p, l.slot_of[e])) {
                cand.push_back(l.slot_of[e]);
            }
        }
        auto less = [&](int32_t a, int32_t b) { return evict_before(p, a, b); };
        if (cand.size() > n_want) {
            std::nth_element(cand.begin(), cand.begin() + n_want, cand.end(), less);
            cand.resize(n_want);
        }
        std::sort(cand.begin(), cand.end(), less);
    }

    // a second use promotes to the protected half of the pool (slru), its least recently used expert goes back to probation
    void promote(pool & p, layer & l, int64_t e) {
        if (policy != LLAMA_MOE_STREAM_POLICY_SLRU || l.prot[e]) {
            return;
        }
        const int32_t s = l.slot_of[e];
        l.prot[e] = 1;
        rekey(p, s);
        p.prot.emplace(l.stamp[e], s);
        if ((int64_t) p.prot.size() > p.n_slots/2) {
            auto it = p.prot.begin();
            if (it->second == s) {
                ++it;
            }
            if (it != p.prot.end()) {
                const int32_t d = it->second;
                layers[p.slot_layer[d]].prot[p.slot_expert[d]] = 0;
                p.prot.erase(it);
                rekey(p, d);
            }
        }
    }

    //
    // cross-layer prefetch
    //

    // the trained routers of LLAMA_MOE_STREAM_PREFETCH_ADAPTER, next to the routers that they replace
    void load_prefetch_adapter(const llama_model & model) {
        const char * path = pf_adapter_path.c_str();

        ggml_context * ctx_file = nullptr;
        gguf_init_params ip_file = { /*.no_alloc =*/ false, /*.ctx =*/ &ctx_file };
        gguf_context_ptr file { gguf_init_from_file(path, ip_file) };
        ggml_context_ptr ctx_data { ctx_file };
        if (!file) {
            throw std::runtime_error(format("moe_stream: failed to read the prefetch adapter %s", path));
        }
        auto get_str = [&](const char * key) {
            const int64_t id = gguf_find_key(file.get(), key);
            if (id < 0 || gguf_get_kv_type(file.get(), id) != GGUF_TYPE_STRING) {
                throw std::runtime_error(format("moe_stream: %s is not a prefetch adapter: no %s", path, key));
            }
            return std::string(gguf_get_val_str(file.get(), id));
        };
        const std::string arch  = get_str("moe_router_adapter.model_arch");
        const std::string input = get_str("moe_router_adapter.input");
        if (arch != model.arch_name() || input != "next") {
            throw std::runtime_error(format("moe_stream: the prefetch adapter %s is for %s (input %s), the model is %s",
                    path, arch.c_str(), input.c_str(), model.arch_name().c_str()));
        }

        std::map<ggml_backend_buffer_type_t, ggml_context *> ctx_of;
        std::vector<std::pair<ggml_tensor *, const ggml_tensor *>> copies;
        size_t size = 0;
        int    n    = 0;
        int    n2   = 0;
        auto load = [&](size_t vi, const char * name, const pf_target & t, int target, pf_adapter & out) {
            const std::string prefix = format("blk.%d.%s", visits[vi].il, name);
            const ggml_tensor * w = ggml_get_tensor(ctx_file, (prefix + ".weight").c_str());
            const ggml_tensor * b = ggml_get_tensor(ctx_file, (prefix + ".bias").c_str());
            const ggml_tensor * c = ggml_get_tensor(ctx_file, (prefix + ".cal").c_str());
            if (!w || !b || !c) {
                return false;
            }
            if (w->ne[0] != t.gate_inp->ne[0] || w->ne[1] != layers[visits[target].li].n_expert || ggml_nelements(b) != w->ne[1] || b->type != GGML_TYPE_F32 ||
                    ggml_nelements(c) != (int64_t) out.cal.size() || c->type != GGML_TYPE_F32 || w->ne[1] < 2*n_expert_used) {
                throw std::runtime_error(format("moe_stream: the prefetch adapter %s does not fit layer %d of the model", path, visits[vi].il));
            }
            memcpy(out.cal.data(), c->data, ggml_nbytes(c));
            ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(t.gate_inp->buffer);
            if (ggml_backend_buft_is_host(buft)) {
                buft = ggml_backend_cpu_buffer_type(); // the router can be in the mapped model file
            }
            ggml_context *& ctx = ctx_of[buft];
            if (!ctx) {
                ggml_init_params ip = {
                    /*.mem_size   =*/ ggml_tensor_overhead()*(4*visits.size() + 1),
                    /*.mem_buffer =*/ nullptr,
                    /*.no_alloc   =*/ true,
                };
                ctx = ggml_init(ip);
                pf_ctxs.push_back(ctx);
            }
            out.gate = ggml_dup_tensor(ctx, w);
            out.bias = ggml_dup_tensor(ctx, b);
            ggml_set_name(out.gate, w->name);
            ggml_set_name(out.bias, b->name);
            copies.emplace_back(out.gate, w);
            copies.emplace_back(out.bias, b);
            size += ggml_nbytes(w) + ggml_nbytes(b);
            return true;
        };
        for (size_t vi = 0; vi < visits.size(); ++vi) {
            auto & t = pf_targets[vi];
            if (t.next < 0) {
                continue;
            }
            n += load(vi, "moe_next_gate", t, t.next, t.adapter);
            const int next2 = pf_targets[t.next].next;
            if (pf_prob2 < 1.0 && next2 >= 0 && load(vi, "moe_next2_gate", t, next2, t.adapter2)) {
                t.next2         = next2;
                pf_op_ctxs2[vi] = { this, next2, (int) vi, 2 };
                n2++;
            }
        }
        for (auto & [buft, ctx] : ctx_of) {
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
            if (!buf) {
                throw std::runtime_error(format("moe_stream: failed to allocate the prefetch adapter in %s", ggml_backend_buft_name(buft)));
            }
            ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            pf_bufs.push_back(buf);
        }
        for (auto & [dst, src] : copies) {
            ggml_backend_tensor_set(dst, src->data, 0, ggml_nbytes(src));
        }

        LLAMA_LOG_INFO("moe_stream: prefetch: trained routers (%.1f MiB): the experts of the next layer from a probability of %.2f for %d layers, the ones of the layer after it from %.2f for %d layers, from %s\n",
                size/1024.0/1024.0, pf_prob, n, pf_prob2, n2, path);
    }

    // the routers of the next layers, and the ratios of the norm weights that turn the input of the router of a
    // layer into an estimate of the input of the next one
    void setup_prefetch(const llama_model & model) {
        if (pf_k > 0 && memfd < 0) {
            LLAMA_LOG_WARN("moe_stream: prefetch needs the overflow windows (memfd), disabled\n");
            pf_k = 0;
        }
        if (pf_k <= 0 && !fc_on) {
            return;
        }

        pf_max_inflight = pf_inflight_env;

        pf_cnt.assign(max_n_expert, 0);
        pf_miss.assign(max_n_expert, 1.0f);
        pf_targets.assign(visits.size(), pf_target());
        pf_op_ctxs .resize(visits.size());
        pf_op_ctxs2.resize(visits.size());

        std::map<ggml_backend_buffer_type_t, ggml_context *> ctx_of;
        std::vector<std::pair<ggml_tensor *, std::vector<float>>> ratios;
        int n_targets = 0;
        int n_ratios  = 0;

        for (size_t vi = 0; vi < visits.size(); ++vi) {
            const int il      = visits[vi].il;
            const int il_next = model.layer_next(il);
            pf_op_ctxs[vi] = { this, -1, (int) vi };
            if (il_next < 0 || il_next >= (int) visit_of_il.size() || visit_of_il[il_next] < 0) {
                continue;
            }
            const int next = visit_of_il[il_next];
            const auto & cl = model.layers[il];
            const auto & nl = model.layers[il_next];
            if (!nl.ffn_gate_inp || nl.ffn_gate_inp->ne[1] != layers[visits[next].li].n_expert) {
                continue;
            }
            auto & t = pf_targets[vi];
            t.next        = next;
            t.gate_inp    = nl.ffn_gate_inp;
            t.gate_inp_b  = nl.ffn_gate_inp_b;
            t.exp_probs_b = nl.ffn_exp_probs_b;
            pf_op_ctxs[vi].vi = next;
            n_targets++;

            const int64_t ne = nl.ffn_gate_inp->ne[0];
            if (!pf_norm || !cl.ffn_norm || !nl.ffn_norm || cl.ffn_norm->type != GGML_TYPE_F32 || nl.ffn_norm->type != GGML_TYPE_F32 ||
                    ggml_nelements(cl.ffn_norm) != ne || ggml_nelements(nl.ffn_norm) != ne) {
                continue;
            }
            std::vector<float> wc(ne);
            std::vector<float> wn(ne);
            ggml_backend_tensor_get(cl.ffn_norm, wc.data(), 0, ne*sizeof(float));
            ggml_backend_tensor_get(nl.ffn_norm, wn.data(), 0, ne*sizeof(float));
            float amax = 0.0f;
            for (float v : wc) {
                amax = std::max(amax, std::fabs(v));
            }
            std::vector<float> r(ne);
            for (int64_t c = 0; c < ne; ++c) {
                r[c] = std::fabs(wc[c]) > 1e-6f*amax ? wn[c]/wc[c] : 0.0f;
            }

            // next to the input of the router, on the device of the layer
            ggml_backend_dev_t dev = model.dev_layer(il);
            ggml_backend_buffer_type_t buft = dev ? ggml_backend_dev_buffer_type(dev) : ggml_backend_cpu_buffer_type();
            ggml_context *& ctx = ctx_of[buft];
            if (!ctx) {
                ggml_init_params ip = {
                    /*.mem_size   =*/ ggml_tensor_overhead()*(visits.size() + 1),
                    /*.mem_buffer =*/ nullptr,
                    /*.no_alloc   =*/ true,
                };
                ctx = ggml_init(ip);
            }
            t.ratio = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ne);
            ggml_format_name(t.ratio, "blk.%d.moe_prefetch_norm", il);
            ratios.emplace_back(t.ratio, std::move(r));
            n_ratios++;
        }

        for (auto & [buft, ctx] : ctx_of) {
            pf_ctxs.push_back(ctx);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
            if (!buf) {
                LLAMA_LOG_WARN("moe_stream: failed to allocate the prefetch norm ratios in %s, no norm correction there\n", ggml_backend_buft_name(buft));
                continue;
            }
            ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            pf_bufs.push_back(buf);
        }
        for (auto & [t, r] : ratios) {
            if (t->buffer) {
                ggml_backend_tensor_set(t, r.data(), 0, r.size()*sizeof(float));
            }
        }
        for (auto & t : pf_targets) {
            if (t.ratio && !t.ratio->buffer) {
                t.ratio = nullptr;
                n_ratios--;
            }
        }

        if (pf_k > 0 && !pf_adapter_path.empty()) {
            load_prefetch_adapter(model);
        }

        if (pf_k > 0) {
            LLAMA_LOG_INFO("moe_stream: prefetch: the %d most likely experts of the next layer for %d layers (%d with norm correction), up to %d reads in flight\n",
                    pf_k, n_targets, n_ratios, pf_max_inflight);
        }
        if (fc_on) {
            LLAMA_LOG_INFO("moe_stream: forecast: the batches on the GPU read ahead the experts that the router of the next layer is predicted to select, for %d layers\n",
                    n_targets);
        }
    }

    // clear the busy flag of the slots whose reads are done
    void refresh_busy() {
        if (busy_list.empty()) {
            return;
        }
        std::lock_guard<std::mutex> lk(mtx);
        size_t w = 0;
        for (size_t i = 0; i < busy_list.size(); ++i) {
            const auto [pi, s] = busy_list[i];
            auto & p = pools[pi];
            if (p.slot_wg[s].pending == 0) {
                if (p.slot_wg[s].error) {
                    GGML_ABORT("moe_stream: failed to prefetch an expert of layer %d", layers[p.slot_layer[s]].il);
                }
                p.busy[s] = 0;
            } else {
                busy_list[w++] = busy_list[i];
            }
        }
        busy_list.resize(w);
    }

    // move the queued prefetch reads of a slot to out, as reads needed now
    // call with mtx locked
    void take_pf_jobs(const wait_group * wg, std::vector<job> & out) {
        for (auto & q : queues) {
            std::deque<job> kept;
            for (auto & j : q.pf_jobs) {
                if (j.wg == wg) {
                    j.prefetch = false;
                    out.push_back(j);
                } else {
                    kept.push_back(j);
                }
            }
            q.pf_jobs.swap(kept);
        }
    }

    // queue reads that are needed now, before the others
    // call with mtx locked
    void push_first(const std::vector<job> & js) {
        for (auto it = js.rbegin(); it != js.rend(); ++it) {
            queues[it->second].jobs.push_front(*it);
        }
    }

    // where the read of a range of a file that starts at o ends: a chunk, at an aligned offset, and only what both SSDs have or
    // only what the first one has
    size_t read_end(int fi, size_t o, size_t end, bool & second) const {
        const auto & f = files[fi];
        size_t e = std::min(end, o + read_chunk);
        second = false;
        // the last block of an expert can hold the start of the next one, it counts as that
        const size_t at = o + STREAM_ALIGN - 1;
        auto it = f.parts.upper_bound(at);
        if (it != f.parts.begin()) {
            const auto & [offs, p] = *--it;
            const size_t i = (at - offs)/p.expert_size;
            if (i < (size_t) p.n_expert) {
                const size_t beg = offs + i*p.expert_size;
                const size_t cut = align_up(beg + p.cut, STREAM_ALIGN);
                second = o >= cut;
                e = std::min(e, second ? align_up(beg + p.expert_size, STREAM_ALIGN) : cut);
            }
        }
        if (e < end && align_down(e, f.dio_off) > o) {
            e = align_down(e, f.dio_off);
        }
        return e;
    }

    // a prefetch that was not used and whose reads did not start: the expert it replaced gets its slot back
    void pf_restore(pool & p, int32_t s) {
        const int     li = p.slot_layer[s];
        const int32_t e  = p.slot_expert[s];
        const int     vl = p.pf_vl[s];
        const int32_t v  = p.pf_ve[s];
        auto & l  = layers[li];
        auto & lv = layers[vl];
        GGML_ASSERT(lv.slot_of[v] < 0 && "the expert replaced by a prefetch was cached again");

        l.slot_of[e]     = -1;
        lv.slot_of[v]    = s;
        p.slot_layer [s] = vl;
        p.slot_expert[s] = v;
        lv.evicted_at[v] = p.pf_vevicted[s];
        if (vl != li) {
            l.n_cached--;
            lv.n_cached++;
        }
        if (p.pf_vprot[s]) {
            lv.prot[v] = 1;
            p.prot.emplace(lv.stamp[v], s);
        }
        p.busy[s] = 0;
        rekey(p, s);
    }

    // drop the queued reads of a prefetch that replaced an expert, if none started. the replaced expert can be cached
    // again (a batch of its layer between the prediction and its use), then the reads go on
    // call with mtx locked, then pf_restore
    bool pf_cancel(pool & p, int32_t s) {
        if (p.pf_started[s] || layers[p.pf_vl[s]].slot_of[p.pf_ve[s]] >= 0) {
            return false;
        }
        std::vector<job> dropped;
        take_pf_jobs(&p.slot_wg[s], dropped);
        p.slot_wg[s].pending -= (int) dropped.size();
        GGML_ASSERT(p.slot_wg[s].pending == 0);
        pf_cancelled++;
        return true;
    }

    // a better prediction of layer li (the experts with pf_cnt): the prefetches that it does not confirm are cancelled if
    // none of their reads started
    void revise_prefetch(int li) {
        auto & l = layers[li];
        auto & p = pools[l.pool];
        std::vector<int32_t> restore;
        {
            std::lock_guard<std::mutex> lk(mtx);
            size_t w = 0;
            for (int32_t s : l.pf_slots) {
                if (!pf_cnt[p.slot_expert[s]] && p.pf_vl[s] >= 0 && pf_cancel(p, s)) {
                    p.pf[s] = 0;
                    restore.push_back(s);
                } else {
                    l.pf_slots[w++] = s;
                }
            }
            l.pf_slots.resize(w);
        }
        for (int32_t s : restore) {
            pf_restore(p, s);
        }
        // the predicted experts: the new ones, and the ones whose reads go on
        l.pf_pred.clear();
        for (int32_t s : l.pf_slots) {
            if (!pf_cnt[p.slot_expert[s]]) {
                l.pf_pred.push_back(p.slot_expert[s]);
            }
        }
    }

    // the prefetches of layer li are no longer pending: the selected ones (marked) are used, the others are cancelled
    // if none of their reads started, otherwise they stay in the cache (busy until their reads are done)
    void consume_prefetch(int li, bool count) {
        auto & l = layers[li];
        auto & p = pools[l.pool];

        if (count && !l.pf_pred.empty()) {
            for (int32_t e : l.pf_pred) {
                pf_pred_sel += l.mark[e] == l.mark_gen;
            }
            pf_sel += (int64_t) needed.size();
        }
        l.pf_pred.clear();

        if (l.pf_slots.empty()) {
            return;
        }

        std::vector<int32_t> restore;
        {
            std::lock_guard<std::mutex> lk(mtx);
            for (int32_t s : l.pf_slots) {
                p.pf[s] = 0;
                GGML_ASSERT(p.slot_layer[s] == li);
                const int32_t e = p.slot_expert[s];
                if (count && l.mark[e] == l.mark_gen) {
                    pf_used++;
                    mon_used += mon_graph ? expert_bytes(l) : 0;
                    pf_ready += p.slot_wg[s].pending == 0;
                } else if (p.pf_vl[s] < 0) {
                    // in a free slot: its reads go on, nothing to give back
                } else if (pf_cancel(p, s)) {
                    restore.push_back(s);
                } else {
                    pf_wasted++;
                    mon_wasted += mon_graph ? expert_bytes(l) : 0;
                }
            }
        }
        for (int32_t s : restore) {
            pf_restore(p, s);
        }
        l.pf_slots.clear();
    }

    // the selected experts of a batch of layer li whose reads (prefetched) are not done yet: their queued reads
    // become reads needed now, and the batch waits for them
    void promote_busy(int li) {
        pf_pending.clear();
        if (busy_list.empty()) {
            return;
        }
        auto & l = layers[li];
        auto & p = pools[l.pool];
        std::vector<job> urgent;
        {
            std::lock_guard<std::mutex> lk(mtx);
            for (int32_t e : needed) {
                const int32_t s = l.slot_of[e];
                if (s < 0 || !p.busy[s] || p.slot_wg[s].pending == 0) {
                    continue;
                }
                take_pf_jobs(&p.slot_wg[s], urgent);
                pf_pending.emplace_back(l.pool, s);
            }
            push_first(urgent);
        }
        if (!urgent.empty()) {
            cv_jobs.notify_all();
        }
    }

    void wait_pf_pending() {
        for (const auto & [pi, s] : pf_pending) {
            if (!wait(pools[pi].slot_wg[s])) {
                GGML_ABORT("moe_stream: failed to prefetch an expert of layer %d", layers[pools[pi].slot_layer[s]].il);
            }
        }
        pf_pending.clear();
    }

    // all the prefetches are consumed: unused ones cancelled when possible. with wait_all, also wait for all the
    // reads into the cache, before the cache is uploaded from or changed by something else
    void drain_prefetch(bool wait_all) {
        if (pf_k <= 0) {
            return;
        }
        for (size_t li = 0; li < layers.size(); ++li) {
            if (!layers[li].pf_slots.empty() || !layers[li].pf_pred.empty()) {
                consume_prefetch((int) li, false);
            }
        }
        if (wait_all) {
            for (const auto & [pi, s] : busy_list) {
                if (!wait(pools[pi].slot_wg[s])) {
                    GGML_ABORT("moe_stream: failed to prefetch an expert");
                }
                pools[pi].busy[s] = 0;
            }
            busy_list.clear();
        }
    }

    // a slot that a prefetch of layer li can take while layer src_li is computed: not busy, not an expert that
    // src_li is computing, and if it is of another layer, one that has more than its least slots. mid_li: the layer
    // between them, whose predicted experts stay, or -1
    bool pf_can_evict(const pool & p, int li, int src_li, int mid_li, int32_t s) const {
        if (p.busy[s] || p.pf[s] || held(p, s)) {
            return false;
        }
        const int lo = p.slot_layer[s];
        const auto & lv = layers[lo];
        if (lo == src_li && lv.mark[p.slot_expert[s]] == lv.mark_gen) {
            return false;
        }
        if (lo == li) {
            return !pf_cnt[p.slot_expert[s]]; // not a predicted expert
        }
        if (lo == mid_li && std::find(lv.pf_pred.begin(), lv.pf_pred.end(), p.slot_expert[s]) != lv.pf_pred.end()) {
            return false;
        }
        return lv.n_cached > lv.n_min;
    }

    // read the experts of visit vi predicted by ids into the cache, at a low priority. with the scores of the ids: the
    // ones that at least one token of the batch selects with a probability of pf_prob
    // ahead 2: vi is not the next visit, but the one after it. its own prediction by the next one comes later
    void prefetch(int vi, int src_vi, int ahead, const ggml_tensor * ids, const ggml_tensor * scores) {
        const int li     = visits[vi].li;
        const int src_li = visits[src_vi].li;
        auto & l = layers[li];
        auto & p = pools[l.pool];

        // the predicted experts, the most selected first (router rank outer so ties favor higher-confidence positions)
        const int64_t k = ids->ne[0];
        const int64_t n = ids->ne[1];
        pf_all.clear();
        pf_order.clear();
        for (int64_t i0 = 0; i0 < k; ++i0) {
            for (int64_t i1 = 0; i1 < n; ++i1) {
                if (pad_row(i1, n)) {
                    continue; // a copy of a row of the ubatch: its experts are predicted by its twin
                }
                const int32_t e = *(const int32_t *) ((const char *) ids->data + i0*ids->nb[0] + i1*ids->nb[1]);
                if (e < 0 || e >= l.n_expert || (hot_observer && hot_observer->contains(l.il, e))) {
                    continue;
                }
                if (pf_cnt[e]++ == 0) {
                    pf_all.push_back(e);
                }
            }
        }
        if (scores) {
            GGML_ASSERT(scores->type == GGML_TYPE_F32 && scores->ne[1] == k && scores->ne[2] == n && k > n_expert_used);
            const auto & cal  = ahead == 1 ? pf_targets[src_vi].adapter.cal : pf_targets[src_vi].adapter2.cal;
            const double prob = ahead == 1 ? pf_prob : pf_prob2;
            auto score = [&](int64_t i0, int64_t i1) { return *(const float *) ((const char *) scores->data + i0*scores->nb[1] + i1*scores->nb[2]); };
            for (int32_t e : pf_all) {
                pf_miss[e] = 1.0f; // the probability that no token selects it
            }
            for (int64_t i1 = 0; i1 < n; ++i1) {
                if (pad_row(i1, n)) {
                    continue;
                }
                // the predicted cut is between the last selected expert and the next one
                const float cut = 0.5f*(score(n_expert_used - 1, i1) + score(n_expert_used, i1));
                for (int64_t i0 = 0; i0 < k; ++i0) {
                    const int32_t e = *(const int32_t *) ((const char *) ids->data + i0*ids->nb[0] + i1*ids->nb[1]);
                    if (e >= 0 && e < l.n_expert && pf_cnt[e] > 0) {
                        const float m = score(i0, i1) - cut;
                        pf_miss[e] *= 1.0f - 1.0f/(1.0f + std::exp(-(cal[0]*m + cal[1]*std::min(m, 0.0f) + cal[2])));
                    }
                }
            }
            std::stable_sort(pf_all.begin(), pf_all.end(), [&](int32_t a, int32_t b) { return pf_miss[a] < pf_miss[b]; });
            size_t n_likely = 0;
            while (n_likely < pf_all.size() && 1.0f - pf_miss[pf_all[n_likely]] >= prob) {
                n_likely++;
            }
            for (size_t i = n_likely; i < pf_all.size(); ++i) {
                pf_cnt[pf_all[i]] = 0;
            }
            pf_all.resize(n_likely);
        } else {
            std::stable_sort(pf_all.begin(), pf_all.end(), [&](int32_t a, int32_t b) { return pf_cnt[a] > pf_cnt[b]; });
        }
        // every predicted expert (including RAM-cached ones) is protected from eviction (pf_cnt as a flag until the end)
        for (int32_t e : pf_all) {
            pf_cnt[e] = 1;
        }
        struct clear_flags {
            std::vector<int32_t> & cnt;
            const std::vector<int32_t> & es;
            ~clear_flags() {
                for (int32_t e : es) {
                    cnt[e] = 0;
                }
            }
        } clear { pf_cnt, pf_all };

        if (ahead == 1 && l.pf_ahead && !l.pf_pred.empty()) {
            revise_prefetch(li); // the prediction made one layer earlier
        } else if (!l.pf_slots.empty() || !l.pf_pred.empty()) {
            // leftovers of an earlier prediction of this layer (normally consumed by its batch)
            consume_prefetch(li, false);
        }
        refresh_busy();

        l.pf_pred.insert(l.pf_pred.end(), pf_all.begin(), pf_all.end());
        l.pf_ahead = ahead == 2;
        const int mid_li = ahead == 2 ? visits[pf_targets[src_vi].next].li : -1;
        const int64_t cap = std::max<int64_t>(pf_k, l.n_cached / 2);
        for (int32_t e : pf_all) {
            if (l.slot_of[e] < 0) {
                pf_order.push_back(e);
                if ((int64_t) pf_order.size() >= cap) {
                    break;
                }
            }
        }

        // the victims, in the eviction order of the pool when the layers share it, or of the layer
        const bool steal = shared(l) && order.empty();
        if (steal && !p.order_valid) {
            build_order(p);
        }
        const size_t n_want = pf_order.size();
        if (n_want == 0) {
            return;
        }
        if (!steal) {
            // the cached experts of the layer that its last batch did not select, the least valuable first
            cand.clear();
            for (int64_t e = 0; e < l.n_expert; ++e) {
                const int32_t s = l.slot_of[e];
                if (s >= 0 && l.mark[e] != l.mark_gen && pf_can_evict(p, li, src_li, mid_li, s)) {
                    cand.push_back(s);
                }
            }
            auto less = [&](int32_t a, int32_t b) { return evict_before(p, a, b); };
            if (cand.size() > n_want) {
                std::nth_element(cand.begin(), cand.begin() + n_want, cand.end(), less);
                cand.resize(n_want);
            }
            std::sort(cand.begin(), cand.end(), less);
        }
        auto it = p.order.begin();
        size_t ci = 0;

        for (int32_t e : pf_order) {
            if (l.slot_of[e] >= 0) {
                continue;
            }
            // a free slot first, nothing replaced (the prefetch is never cancelled)
            int32_t s = take_free(l.pool, li, e);
            if (s >= 0) {
                p.pf_vl[s] = -1;
            } else {
                if (steal) {
                    while (it != p.order.end() && !pf_can_evict(p, li, src_li, mid_li, it->slot)) {
                        ++it;
                    }
                    s = it != p.order.end() ? it->slot : -1;
                } else {
                    while (ci < cand.size() && !pf_can_evict(p, li, src_li, mid_li, cand[ci])) {
                        ci++;
                    }
                    s = ci < cand.size() ? cand[ci] : -1;
                }
                if (s < 0) {
                    pf_noroom++;
                    break;
                }
                const int lo = p.slot_layer[s];
                auto & lv = layers[lo];
                const int32_t v = p.slot_expert[s];
                // no lfu admission test: the prediction is likely right, and an expert used less than the one it replaces
                // is the next to be evicted (with lfu as with lru, since its stamp is 0 until its batch selects it)
                if (steal) {
                    ++it; // the key of s changes below, before the current position (stamp 0)
                } else {
                    ci++;
                }

                // remember the replaced expert, for a cancellation
                p.pf_vl[s]       = lo;
                p.pf_ve[s]       = v;
                p.pf_vprot[s]    = lv.prot[v];
                p.pf_vevicted[s] = lv.evicted_at[v];

                if (lv.prot[v]) {
                    lv.prot[v] = 0;
                    p.prot.erase({ lv.stamp[v], s });
                }
                lv.slot_of[v]    = -1;
                lv.evicted_at[v] = ++lv.n_evict;
                if (lo != li) {
                    lv.n_cached--;
                    l.n_cached++;
                    lv.dirty = true;
                }
            }
            l.slot_of[e]     = s;
            p.slot_layer [s] = li;
            p.slot_expert[s] = e;
            // the first to be evicted, unless the batch selects it
            l.stamp[e] = 0;
            l.prot[e]  = 0;
            rekey(p, s);
            l.dirty     = true;
            state_dirty = true;

            p.pf[s]   = 1;
            p.busy[s] = 1;
            busy_list.emplace_back(l.pool, s);
            l.pf_slots.push_back(s);
            submit_prefetch(l, e, s);
            pf_issued++;
        }
    }

    // queue the reads of expert e of layer l into slot s, at a low priority
    void submit_prefetch(const layer & l, int64_t e, int32_t s) {
        auto & p = pools[l.pool];
        std::lock_guard<std::mutex> lk(mtx);
        p.pf_started[s] = 0;
        for (int idx : l.tensors) {
            const auto & ti = tensors[idx];
            const size_t beg = ti.file_offs + e*ti.expert_size;
            const size_t end = beg + ti.expert_size;
            uint8_t *    dst = ti.bank_data + s*ti.expert_size;
            for (size_t o = beg; o < end; ) {
                job j;
                const size_t e_end = read_end(ti.file, o, end, j.second);
                j.file     = ti.file;
                j.offs     = o;
                j.len      = e_end - o;
                j.dst      = dst + (o - beg);
                j.wg       = &p.slot_wg[s];
                j.aligned  = false;
                j.prefetch = true;
                j.pool     = l.pool;
                j.pslot    = s;
                queues[j.second].pf_jobs.push_back(j);
                p.slot_wg[s].pending++;
                o = e_end;
            }
        }
        cv_jobs.notify_all();
    }

    static void prefetch_op(ggml_tensor * dst, int ith, int nth, void * userdata) {
        GGML_UNUSED(nth);
        if (ith != 0) {
            return;
        }
        auto * c = (pf_ctx *) userdata;
        c->self->prefetch(c->vi, c->src_vi, c->ahead, dst->src[0], dst->src[2]);
    }

    // the padding rows of the ubatch of the current graph (llama_ubatch::pad), empty if none
    std::vector<int8_t> row_pad;
    int64_t             row_n_seqs = 1;
    int64_t             n_seqs_unq = 1; // sequences of the current graph

    void set_pad(const int8_t * pad, int64_t n_rows, int64_t n_seqs) {
        row_pad.clear();
        if (pad != nullptr && n_rows > 0) {
            row_pad.assign(pad, pad + n_rows);
        }
        row_n_seqs = std::max<int64_t>(1, n_seqs);
    }

    // is row i1 of the n rows of an ids tensor padding? a pruned layer computes the last rows of each sequence
    bool pad_row(int64_t i1, int64_t n) const {
        if (row_pad.empty()) {
            return false;
        }
        const int64_t n_rows = (int64_t) row_pad.size();
        if (n == n_rows) {
            return row_pad[i1] != 0;
        }
        if (n % row_n_seqs != 0 || n_rows % row_n_seqs != 0) {
            return false;
        }
        const int64_t per = n/row_n_seqs;
        const int64_t L   = n_rows/row_n_seqs;
        if (per > L) {
            return false;
        }
        return row_pad[(i1/per)*L + (L - per) + i1%per] != 0;
    }

    // the forecast of visit vi (the next one) for this batch: the experts its router is predicted to select
    void forecast(int vi, const ggml_tensor * ids) {
        auto & v = visits[vi];
        const auto & l = layers[v.li];
        v.fc_counts.assign(l.n_expert, 0);
        const int64_t k = ids->ne[0];
        const int64_t n = ids->ne[1];
        for (int64_t i1 = 0; i1 < n; ++i1) {
            if (pad_row(i1, n)) {
                continue;
            }
            for (int64_t i0 = 0; i0 < k; ++i0) {
                const int32_t e = *(const int32_t *) ((const char *) ids->data + i0*ids->nb[0] + i1*ids->nb[1]);
                if (e >= 0 && e < l.n_expert) {
                    v.fc_counts[e]++;
                }
            }
        }
        v.fc_gen = graph_gen;

        // the staging buffers that already read ahead for this visit: their queued reads follow the forecast now
        for (size_t s = 0; s < slots.size(); ++s) {
            if (slots[s].tensor >= 0 && slots[s].visit == vi && !slots[s].selected) {
                respec((int) s);
            }
        }
    }

    // move the queued speculative reads of a staging buffer to out
    // call with mtx locked
    void take_spec(int s, std::vector<job> & out) {
        for (auto & q : queues) {
            for (auto it = q.spec.begin(); it != q.spec.end(); ) {
                if (it->second.slot == s) {
                    out.push_back(it->second);
                    it = q.spec.erase(it);
                    continue;
                }
                ++it;
            }
        }
    }

    // reorder the queued speculative reads of a staging buffer by the current ranking of its layer, without
    // cancelling them (the reads in flight, and the chunks already read, stay as they are)
    void respec(int s) {
        auto & sl = slots[s];
        const auto & l = layers[tensors[sl.tensor].layer];
        ranked(visits[sl.visit], rank, tensors[sl.tensor].prefill);
        std::vector<int32_t> pos(l.n_expert, (int32_t) rank.size());
        for (size_t r = 0; r < rank.size(); ++r) {
            pos[rank[r]] = (int32_t) r;
        }
        std::lock_guard<std::mutex> lk(mtx);
        std::vector<job> mine;
        take_spec(s, mine);
        for (const auto & j : mine) {
            queues[j.second].spec.emplace(spec_key(pos[j.expert], spec_seq++), j);
        }
    }

    static void forecast_op(ggml_tensor * dst, int ith, int nth, void * userdata) {
        GGML_UNUSED(nth);
        if (ith != 0) {
            return;
        }
        auto * c = (pf_ctx *) userdata;
        c->self->forecast(c->vi, dst->src[0]);
    }

    // for a batch of n tokens of layer il computed on the GPU: the router of the next layer, false if its experts are
    // not forecast
    bool forecast_info(int il, int64_t n, llama_moe_stream_prefetch & out, int64_t next_n = -1) const {
        if (!fc_on || next_n == 0 || il < 0 || il >= (int) layer_of_il.size() || layer_of_il[il] < 0) {
            return false;
        }
        const auto & t = pf_targets[visit_of_il[il]];
        const int64_t nn = next_n < 0 ? n : next_n;
        if (t.next < 0 || cpu_path(il, n) || cpu_path(visits[t.next].il, nn) || layers[visits[t.next].li].n_uniform >= layers[visits[t.next].li].n_expert) {
            return false;
        }
        out.gate_inp    = t.gate_inp;
        out.gate_inp_b  = t.gate_inp_b;
        out.exp_probs_b = t.exp_probs_b;
        out.norm        = t.ratio;
        out.k           = (int) std::min<int64_t>(std::max<int64_t>(n_expert_used, 1), layers[visits[t.next].li].n_expert);
        return true;
    }

    ggml_tensor * build_forecast(ggml_context * ctx, ggml_tensor * ids, int il) const {
        if (!fc_on || il < 0 || il >= (int) layer_of_il.size() || layer_of_il[il] < 0) {
            return nullptr;
        }
        const int vi = visit_of_il[il];
        if (pf_targets[vi].next < 0) {
            return nullptr;
        }
        ggml_tensor * args[] = { ids };
        return ggml_custom_4d(ctx, GGML_TYPE_I32, 1, 1, 1, 1, args, 1, forecast_op, 1, const_cast<pf_ctx *>(&pf_op_ctxs[vi]));
    }

    bool prefetch_info(int il, int64_t n, llama_moe_stream_prefetch & out, int64_t next_n = -1) const {
        if (pf_k <= 0 || next_n == 0 || il < 0 || il >= (int) layer_of_il.size() || layer_of_il[il] < 0) {
            return false;
        }
        const auto & t = pf_targets[visit_of_il[il]];
        const int64_t nn = next_n < 0 ? n : next_n;
        if (t.next < 0 || !cpu_path(il, n) || !cpu_path(visits[t.next].il, nn)) {
            return false;
        }
        // all its experts are cached, or the busy slots could leave a batch without room (no overflow window)
        const auto & l = layers[visits[t.next].li];
        if (l.n_uniform >= l.n_expert || !l.window) {
            return false;
        }
        out.gate_inp    = t.gate_inp;
        out.gate_inp_b  = t.gate_inp_b;
        out.exp_probs_b = t.exp_probs_b;
        out.norm        = t.ratio;
        out.k           = (int) std::min<int64_t>(pf_k, l.n_expert);
        out.adapter     = t.adapter.gate;
        out.adapter_b   = t.adapter.bias;
        // the layer after the next one: a batch of all the tokens, like the next one
        const layer * l2 = t.next2 >= 0 ? &layers[visits[t.next2].li] : nullptr;
        if (l2 && nn == n && cpu_path(l2->il, n) && l2->n_uniform < l2->n_expert && l2->window) {
            out.adapter2     = t.adapter2.gate;
            out.adapter2_b   = t.adapter2.bias;
            out.exp_probs2_b = pf_targets[t.next].exp_probs_b;
        }
        return true;
    }

    ggml_tensor * build_prefetch(ggml_context * ctx, ggml_tensor * ids, ggml_tensor * scores, ggml_tensor * after, int il, int ahead) const {
        if (pf_k <= 0 || il < 0 || il >= (int) layer_of_il.size() || layer_of_il[il] < 0) {
            return nullptr;
        }
        const int vi = visit_of_il[il];
        if (pf_targets[vi].next < 0) {
            return nullptr;
        }
        ggml_tensor * args[] = { ids, after, scores };
        return ggml_custom_4d(ctx, GGML_TYPE_I32, 1, 1, 1, 1, args, scores ? 3 : 2, prefetch_op, 1, const_cast<pf_ctx *>(ahead == 1 ? &pf_op_ctxs[vi] : &pf_op_ctxs2[vi]));
    }

    // expert e was selected cnt[e] times by the batch: its scores and its place in the eviction order
    void touch(pool & p, layer & l, int32_t e, double w, double rw) {
        if (l.prot[e]) {
            p.prot.erase({ l.stamp[e], l.slot_of[e] });
            p.prot.emplace(clock, l.slot_of[e]);
        }
        l.stamp[e]   = clock;
        l.score[e]  += cnt[e]*w;
        l.rscore[e] += cnt[e]*rw;
        if (l.slot_of[e] >= 0) {
            rekey(p, l.slot_of[e]);
        }
    }

    // the routing of a layer that the GPU tier computed alone (a complete layer, see llama_moe_hot::complete), read
    // after the graph: what ensure does for the experts of the tier; of a prompt only the monitor counts
    void observe(int li, const ggml_tensor * ids, bool prompt) {
        auto & l = layers[li];
        auto & p = pools[l.pool];

        const int64_t k = ids->ne[0];
        const int64_t n = ids->ne[1];

        int64_t n_pad = 0;
        for (int64_t i1 = 0; i1 < n && !row_pad.empty(); ++i1) {
            n_pad += pad_row(i1, n);
        }
        if (prompt) {
            if (mon && mon->on(LLAMA_MONITOR_TOPIC_EXPERTS)) {
                std::fill(cnt.begin(), cnt.begin() + l.n_expert, 0);
                for (int64_t i1 = 0; i1 < n; ++i1) {
                    if (pad_row(i1, n)) {
                        continue;
                    }
                    for (int64_t i0 = 0; i0 < k; ++i0) {
                        const int32_t e = *(const int32_t *) ((const char *) ids->data + i0*ids->nb[0] + i1*ids->nb[1]);
                        GGML_ASSERT(e >= 0 && e < l.n_expert);
                        cnt[e]++;
                    }
                }
                int distinct = 0;
                for (int64_t e = 0; e < l.n_expert; ++e) {
                    if (cnt[e] > 0) {
                        mon->count(l.il, (int32_t) e, (uint32_t) cnt[e]);
                        distinct++;
                    }
                }
                mon->layer_done(l.il, distinct, distinct, 0, 0, (uint64_t) (k*(n - n_pad)));
            }
            return;
        }
        graph_cached = true;
        if (hot_observer) {
            hot_observer->record_routes(l.il, ids, n_pad);
        }
        auto id_at = [&](int64_t i0, int64_t i1) {
            return *(const int32_t *) ((const char *) ids->data + i0*ids->nb[0] + i1*ids->nb[1]);
        };
        if (trace) {
            const int32_t hdr[3] = { l.il, (int32_t) k, (int32_t) n };
            fwrite(hdr, sizeof(hdr), 1, trace);
            for (int64_t i1 = 0; i1 < n; ++i1) {
                for (int64_t i0 = 0; i0 < k; ++i0) {
                    const int32_t e = id_at(i0, i1);
                    fwrite(&e, sizeof(e), 1, trace);
                }
            }
        }
        if (++l.mark_gen == 0) {
            std::fill(l.mark.begin(), l.mark.end(), 0);
            l.mark_gen = 1;
        }

        clock++;

        gpu_needed.clear();
        for (int64_t i1 = 0; i1 < n; ++i1) {
            for (int64_t i0 = 0; i0 < k; ++i0) {
                const int32_t e = id_at(i0, i1);
                GGML_ASSERT(e >= 0 && e < l.n_expert);
                if (l.mark[e] != l.mark_gen) {
                    l.mark[e] = l.mark_gen;
                    cnt[e] = 0;
                    gpu_needed.push_back(e);
                }
                cnt[e] += !pad_row(i1, n);
            }
        }
        const double w  = gweight();
        const double rw = weight();
        for (int32_t e : gpu_needed) {
            touch(p, l, e, w, rw);
        }
        if (mon && mon->on(LLAMA_MONITOR_TOPIC_EXPERTS)) {
            for (int32_t e : gpu_needed) {
                mon->count(l.il, e, cnt[e]);
            }
            mon->layer_done(l.il, (int) gpu_needed.size(), (int) gpu_needed.size(), 0, 0, (uint64_t) (k*(n - n_pad)));
        }
    }

    // make the experts selected by a batch computed on the CPU available and write their slots:
    // the missing experts replace cached ones, or go to the overflow window when the cache is full of experts
    // selected by the batch (or, with lfu, when they are used less than the expert they would replace)
    void ensure(int li, const ggml_tensor * ids, ggml_tensor * out) {
        auto & l = layers[li];
        auto & p = pools[l.pool];

        GGML_ASSERT(pend_li < 0 && "the previous layer did not wait for its reads");

        const double t_ensure = t_now();
        double t_waited = 0.0;

        if (prof) {
            if (prof_last_end >= 0.0) {
                prof_between += t_ensure - prof_last_end;
            }
            prof_layer_t0 = t_ensure;
        }

        // the experts of the other layers of the pool can be evicted when no layer of the graph is streamed:
        // then nothing uploads from the cache while it changes. the eviction order of the pool is kept for that
        const bool steal = shared(l) && order.empty();
        if (steal && !p.order_valid) {
            build_order(p);
        }
        if (!steal) {
            p.order_valid = false;
        }

        const int64_t k = ids->ne[0];
        const int64_t n = ids->ne[1];

        graph_cached = true;
        int64_t n_pad = 0;
        for (int64_t i1 = 0; i1 < n && !row_pad.empty(); ++i1) {
            n_pad += pad_row(i1, n);
        }
        if (hot_observer) {
            hot_observer->record_routes(l.il, ids, n_pad);
        }
        if (trace) {
            const int32_t hdr[3] = { l.il, (int32_t) k, (int32_t) n };
            fwrite(hdr, sizeof(hdr), 1, trace);
            for (int64_t i1 = 0; i1 < n; ++i1) {
                for (int64_t i0 = 0; i0 < k; ++i0) {
                    const int32_t e = *(const int32_t *) ((const char *) ids->data + i0*ids->nb[0] + i1*ids->nb[1]);
                    fwrite(&e, sizeof(e), 1, trace);
                }
            }
        }

        auto id_at = [&](int64_t i0, int64_t i1) {
            return *(const int32_t *) ((const char *) ids->data + i0*ids->nb[0] + i1*ids->nb[1]);
        };
        if (++l.mark_gen == 0) {
            std::fill(l.mark.begin(), l.mark.end(), 0);
            l.mark_gen = 1;
        }

        clock++;

        needed.clear();
        gpu_needed.clear();
        for (int64_t i1 = 0; i1 < n; ++i1) {
            for (int64_t i0 = 0; i0 < k; ++i0) {
                const int32_t e = id_at(i0, i1);
                GGML_ASSERT(e >= 0 && e < l.n_expert);
                if (l.mark[e] != l.mark_gen) {
                    l.mark[e] = l.mark_gen;
                    cnt[e] = 0;
                    if (hot_observer && hot_observer->contains(l.il, e)) {
                        gpu_needed.push_back(e);
                    } else {
                        needed.push_back(e);
                    }
                }
                // padding rows load their experts, but count no uses
                cnt[e] += !pad_row(i1, n);
            }
        }

        if (prof) {
            prof_bytes += (double) needed.size() * (double) expert_bytes(l);
        }

        // the experts prefetched for this batch: the selected ones are hits, the others are cancelled when possible.
        // the selected experts whose prefetch reads are not done are waited for like the missing ones
        refresh_busy();
        if (!l.pf_slots.empty() || !l.pf_pred.empty()) {
            consume_prefetch(li, true);
        }
        promote_busy(li);

        const double w  = gweight(); // the eviction order: generation only
        const double rw = weight();  // the order of the reads ahead
        missing.clear();
        for (int32_t e : needed) {
            cpu_access++;
            if (hot_observer && l.slot_of[e] >= 0) {
                hot_observer->record_ram_hits(cnt[e]);
            }
            if (l.slot_of[e] < 0) {
                missing.push_back(e);
                continue;
            }
            cpu_hits++;
            promote(p, l, e);
        }

        // how the misses could have been predicted, with the scores before this batch
        for (int32_t e : missing) {
            int64_t higher = 0;
            for (int64_t x = 0; x < l.n_expert; ++x) {
                higher += l.slot_of[x] < 0 && l.score[x] > l.score[e];
            }
            cpu_pred_used[0] += higher < 2;
            cpu_pred_used[1] += higher < 8;
            if (l.evicted_at[e] > 0) {
                const uint64_t ago = l.n_evict - l.evicted_at[e];
                cpu_pred_evicted[0] += ago < 2;
                cpu_pred_evicted[1] += ago < 8;
            }
        }

        for (int32_t e : needed) {
            touch(p, l, e, w, rw);
        }
        // the experts of the GPU tier keep their scores, for the tier and the reads ahead of prompt processing
        for (int32_t e : gpu_needed) {
            touch(p, l, e, w, rw);
        }

        // LRU stack distances: how many other experts were selected since the last batch that selected e
        // (all the selections of a batch are at the same distance)
        for (int32_t e : needed) {
            int64_t d = l.n_expert;
            if (l.last_use[e] > 0) {
                d = 0;
                for (int64_t x = 0; x < l.n_expert; ++x) {
                    d += l.last_use[x] > l.last_use[e];
                }
            }
            l.sd_hist[d]++;
            l.picks[e] += cnt[e];
        }
        l.use_tick++;
        for (int32_t e : needed) {
            l.last_use[e] = l.use_tick;
        }
        l.st_access += needed.size();
        l.st_hits   += needed.size() - missing.size();

        if (mon_graph) {
            mon_demand += missing.size()*expert_bytes(l);
            mon_cpu_layers++;
        }
        if (mon && mon->on(LLAMA_MONITOR_TOPIC_EXPERTS)) {
            for (int32_t e : needed) {
                mon->count(l.il, e, cnt[e]);
            }
            for (int32_t e : gpu_needed) {
                mon->count(l.il, e, cnt[e]);
            }
            mon->layer_done(l.il, (int) (needed.size() + gpu_needed.size()), (int) gpu_needed.size(),
                    (int) (needed.size() - missing.size()), (int) missing.size(), (uint64_t) (k*(n - n_pad)));
        }

        overflow.clear();
        const size_t read_start = bytes_read;
        wait_group & wg = pend_wg;
        if (!missing.empty()) {
            const double t0 = t_now();

            // the most used first, so that with lfu they are the ones admitted
            std::stable_sort(missing.begin(), missing.end(), [&](int32_t a, int32_t b) { return l.score[a] > l.score[b]; });

            bool changed = false;
            size_t ci = 0;
            auto it = p.order.begin(); // steal: the next candidate in the eviction order of the pool
            if (!steal) {
                collect_victims(p, li, missing.size());
            }
            for (int32_t e : missing) {
                // a free slot first, nothing evicted
                if (const int32_t s = take_free(l.pool, li, e); s >= 0) {
                    l.slot_of[e] = s;
                    changed      = true;
                    read_experts(l, e, s, 1, wg);
                    continue;
                }
                // the next candidate that can be evicted: the candidates skipped stay unavailable during the
                // batch (selected by it, or of layers at their least slots, which only lose more)
                int32_t s = -1;
                if (steal) {
                    while (it != p.order.end() && !can_evict(p, li, it->slot, true)) {
                        ++it;
                    }
                    s = it != p.order.end() ? it->slot : -1;
                } else {
                    while (ci < cand.size() && !can_evict(p, li, cand[ci], false)) {
                        ci++;
                    }
                    s = ci < cand.size() ? cand[ci] : -1;
                }
                if (s < 0) {
                    overflow.push_back(e);
                    continue;
                }
                const int lo = p.slot_layer[s];
                auto & lv = layers[lo];
                const int32_t v = p.slot_expert[s];
                if (l.window && policy == LLAMA_MOE_STREAM_POLICY_LFU && l.score[e] <= lv.score[v] && !in_tier(lo, v)) {
                    overflow.push_back(e);
                    continue;
                }
                if (steal) {
                    ++it; // the key of s changes below, the new one is after the current position or not a candidate
                } else {
                    ci++;
                }

                if (lv.prot[v]) {
                    lv.prot[v] = 0;
                    p.prot.erase({ lv.stamp[v], s });
                }
                lv.slot_of[v]    = -1;
                lv.evicted_at[v] = ++lv.n_evict;
                if (lo != li) {
                    lv.n_cached--;
                    l.n_cached++;
                    lv.dirty = true;
                }
                l.slot_of[e]     = s;
                p.slot_layer [s] = li;
                p.slot_expert[s] = e;
                changed          = true;
                rekey(p, s);

                read_experts(l, e, s, 1, wg);
            }

            if (!overflow.empty()) {
                GGML_ASSERT(l.window && "more experts selected than cache slots");

                // the windows are the staging buffers of the tensors: wait for what uses them and drop their content
                for (int idx : l.tensors) {
                    const int s = tensors[idx].role;
                    release(s);
                    reset(s, { -1, -1 });
                }
                for (size_t j = 0; j < overflow.size(); ++j) {
                    const int32_t e = overflow[j];
                    ov_index[e] = (int32_t) j;
                    for (int idx : l.tensors) {
                        const auto & ti = tensors[idx];
                        uint8_t * dst = ti.bank_data + (p.n_phys + j)*ti.expert_size;
                        submit_bounce(ti.file, ti.file_offs + e*ti.expert_size, ti.expert_size, dst, wg);
                    }
                }
                cpu_window += overflow.size();
                l.st_window += overflow.size();
            }

            if (changed) {
                l.dirty     = true;
                state_dirty = true;
            }

            if (!overlap_mode) {
                const double tw = t_now();
                if (!wait(wg)) {
                    GGML_ABORT("moe_stream: failed to read the experts of layer %d", l.il);
                }
                cpu_bytes  += bytes_read - read_start;
                cpu_t_read += t_now() - t0;
                t_waited    = t_now() - tw;
            }
        }

        if (!overlap_mode && !pf_pending.empty()) {
            const double tw = t_now();
            wait_pf_pending();
            cpu_t_read += t_now() - tw;
            t_waited   += t_now() - tw;
        }

        // the experts read for this batch: the missing ones, now in a cache slot or in the window, and the prefetched
        // ones whose reads are not done
        for (int32_t e : missing) {
            being_read[e] = 1;
        }
        for (const auto & [pi, s] : pf_pending) {
            being_read[p.slot_expert[s]] = 1;
        }

        int32_t * dst = (int32_t *) out->data;
        pend_all .resize(k*n);
        pend_read.resize(k*n);
        for (int64_t i1 = 0; i1 < n; ++i1) {
            for (int64_t i0 = 0; i0 < k; ++i0) {
                const int32_t e    = id_at(i0, i1);
                if (hot_observer && hot_observer->contains(l.il, e)) {
                    // computed by the GPU tier: a zero row on the CPU
                    pend_all [i1*k + i0] = -1;
                    pend_read[i1*k + i0] = 0;
                    dst[i1*k + i0] = -1;
                    continue;
                }
                const int32_t slot = l.slot_of[e] >= 0 ? l.slot_of[e] : (int32_t) p.n_phys + ov_index[e];
                const bool    rd   = being_read[e] != 0;
                pend_all [i1*k + i0] = slot;
                pend_read[i1*k + i0] = rd;
                dst[i1*k + i0] = overlap_mode && rd ? -1 : slot;
            }
        }

        for (int32_t e : missing) {
            being_read[e] = 0;
        }
        for (const auto & [pi, s] : pf_pending) {
            being_read[p.slot_expert[s]] = 0;
        }
        for (int32_t e : overflow) {
            ov_index[e] = -1;
        }

        if (overlap_mode) {
            pend_li         = li;
            pend_read_start = read_start;
        }

        cpu_t_policy += t_now() - t_ensure - t_waited;
        mon_stall_us += mon_graph ? (int64_t) (t_waited*1e6) : 0;
    }

    // the cached experts are computed: wait for the missing ones
    void wait_reads(int li, ggml_tensor * out) {
        GGML_ASSERT(pend_li == li);
        pend_li = -1;

        const double t0 = t_now();
        if (!wait(pend_wg)) {
            GGML_ABORT("moe_stream: failed to read the experts of layer %d", layers[li].il);
        }
        wait_pf_pending();
        const double waited = t_now() - t0;
        mon_stall_us += mon_graph ? (int64_t) (waited*1e6) : 0;
        cpu_t_read += waited;
        cpu_bytes  += bytes_read - pend_read_start;

        const size_t kn = pend_all.size();
        int32_t * dst = (int32_t *) out->data;
        for (size_t i = 0; i < kn; ++i) {
            dst[i]      = pend_read[i] ? pend_all[i] : -1;
            dst[kn + i] = pend_all[i];
        }
    }

    static void wait_op(ggml_tensor * dst, int ith, int nth, void * userdata) {
        GGML_UNUSED(nth);
        if (ith != 0) {
            return;
        }
        auto * c = (op_ctx *) userdata;
        c->self->wait_reads(c->li, dst);
    }

    ggml_tensor * build_wait(ggml_context * ctx, ggml_tensor * slots_t, const std::vector<ggml_tensor *> & deps, int il) const {
        if (!overlap_mode || il < 0 || il >= (int) layer_of_il.size() || layer_of_il[il] < 0) {
            return nullptr;
        }
        const int li = layer_of_il[il];

        // the first parts are sources, so that the wait is computed after them
        std::vector<ggml_tensor *> args = { slots_t };
        for (ggml_tensor * d : deps) {
            if (args.size() < GGML_MAX_SRC) {
                args.push_back(d);
            }
        }
        return ggml_custom_4d(ctx, GGML_TYPE_I32, slots_t->ne[0], slots_t->ne[1], 2, 1, args.data(), (int) args.size(),
                wait_op, 1, const_cast<op_ctx *>(&op_ctxs[li]));
    }

    static void ensure_op(ggml_tensor * dst, int ith, int nth, void * userdata) {
        GGML_UNUSED(nth);
        if (ith != 0) {
            return;
        }
        auto * c = (op_ctx *) userdata;
        c->self->ensure(c->li, dst->src[0], dst);
    }

    static void mark_op(ggml_tensor * dst, int ith, int nth, void * userdata) {
        GGML_UNUSED(dst);
        GGML_UNUSED(nth);
        if (ith != 0) {
            return;
        }
        auto * c = (op_ctx *) userdata;
        const double t = t_now();
        c->self->prof_cpu     += t - c->self->prof_layer_t0;
        c->self->prof_last_end = t;
    }

    ggml_tensor * build_profile_mark(ggml_context * ctx, ggml_tensor * cur, int il) const {
        if (!prof || il < 0 || il >= (int) layer_of_il.size() || layer_of_il[il] < 0) {
            return nullptr;
        }
        ggml_tensor * args[] = { cur };
        return ggml_custom_4d(ctx, GGML_TYPE_I32, 1, 1, 1, 1, args, 1, mark_op, 1, const_cast<op_ctx *>(&op_ctxs[layer_of_il[il]]));
    }

    bool cpu_path(int il, int64_t n) const {
        if (il < 0 || il >= (int) layer_of_il.size() || layer_of_il[il] < 0 || prefill_forced) {
            return false;
        }
        const auto & l = layers[layer_of_il[il]];
        if (n > cpu_limit(l, hot_cpu_max) || n == 0) {
            return false;
        }
        for (int idx : l.tensors) {
            if (!tensors[idx].bank) {
                return false;
            }
        }
        return true;
    }

    ggml_tensor * build_slots(ggml_context * ctx, ggml_tensor * selected, int il) const {
        const int64_t k = selected->ne[0];
        const int64_t n = selected->ne[1];
        if (!cpu_path(il, n)) {
            return nullptr;
        }
        const int li = layer_of_il[il];

        ggml_tensor * args[] = { selected };
        return ggml_custom_4d(ctx, GGML_TYPE_I32, k, n, 1, 1, args, 1, ensure_op, 1, const_cast<op_ctx *>(&op_ctxs[li]));
    }

    //
    // IO threads
    //

    // read any range of a file into any buffer, through the bounce buffers of the IO threads
    // the reads are split at aligned file offsets, so that only the first and the last read of the range have an
    // unaligned end (see read_job)
    void submit_bounce(int fi, size_t offs, size_t len, uint8_t * dst, wait_group & wg) {
        const size_t end = offs + len;
        std::lock_guard<std::mutex> lk(mtx);
        for (size_t o = offs; o < end; ) {
            job j;
            const size_t e = read_end(fi, o, end, j.second);
            j.file    = fi;
            j.offs    = o;
            j.len     = e - o;
            j.dst     = dst + (o - offs);
            j.wg      = &wg;
            j.aligned = false;
            queues[j.second].jobs.push_back(j);
            wg.pending++;
            o = e;
        }
        cv_jobs.notify_all();
    }

    bool wait(wait_group & wg) {
        std::unique_lock<std::mutex> lk(mtx);
        cv_done.wait(lk, [&] { return wg.pending == 0; });
        const bool ok = !wg.error;
        wg.error = false;
        return ok;
    }

    // read len bytes at offs, or up to the end of the file, returns the bytes read or -1
    static ssize_t pread_full(int fd, uint8_t * dst, size_t len, size_t offs) {
        size_t done = 0;
        while (done < len) {
            const ssize_t r = pread(fd, dst + done, len - done, offs + done);
            if (r < 0) {
                if (errno == EINTR) {
                    continue;
                }
                return -1;
            }
            if (r == 0) {
                break;
            }
            done += r;
        }
        return done;
    }

    // d: the SSD to read from
    bool read_job(const job & j, int d, uint8_t * bounce) {
        const file & f = files[j.file];
        const int fd = d == 0 ? f.fd_direct : f.fd_second;
        const std::string & path = d == 0 ? f.path : f.path_second;

        // the bytes of the job that are in the file: an aligned range can end past the end of the file
        const size_t need = j.offs < f.size ? std::min(j.len, f.size - j.offs) : 0;

        if (fd >= 0) {
            ssize_t r;
            if (j.aligned) {
                r = pread_full(fd, j.dst, j.len, j.offs);
                if (r >= 0 && (size_t) r >= need) {
                    bytes_read   += need;
                    bytes_direct += need;
                    return true;
                }
            } else {
                // the aligned middle of the range is read in place, the blocks at its ends through the bounce buffer
                const size_t a   = f.dio_off;
                const size_t end = j.offs + need;
                const size_t i0  = align_up  (j.offs, a);
                const size_t i1  = align_down(end,    a);
                uint8_t *    d0  = j.dst + (i0 - j.offs);
                if (i1 > i0 && (uintptr_t) d0 % f.dio_mem == 0) {
                    r = 0;
                    bool ok = true;
                    if (i0 > j.offs) {
                        r  = pread_full(fd, bounce, a, i0 - a);
                        ok = r == (ssize_t) a;
                        if (ok) {
                            memcpy(j.dst, bounce + (j.offs - (i0 - a)), i0 - j.offs);
                        }
                    }
                    if (ok) {
                        r  = pread_full(fd, d0, i1 - i0, i0);
                        ok = r == (ssize_t) (i1 - i0);
                    }
                    if (ok && end > i1) {
                        r  = pread_full(fd, bounce, a, i1);
                        ok = r >= (ssize_t) (end - i1);
                        if (ok) {
                            memcpy(d0 + (i1 - i0), bounce, end - i1);
                        }
                    }
                    if (ok) {
                        bytes_read   += need;
                        bytes_direct += i1 - i0;
                        return true;
                    }
                } else {
                    const size_t a0 = align_down(j.offs, a);
                    const size_t a1 = align_up(end, a);
                    r = pread_full(fd, bounce, a1 - a0, a0);
                    if (r >= 0 && a0 + (size_t) r >= end) {
                        memcpy(j.dst, bounce + (j.offs - a0), need);
                        bytes_read += need;
                        return true;
                    }
                }
            }
            if (r < 0 && errno != EINVAL) {
                LLAMA_LOG_ERROR("moe_stream: read of %zu bytes at %zu of %s failed: %s\n", j.len, j.offs, path.c_str(), strerror(errno));
                return false;
            }
            if (!warned_dio_fallback.exchange(true)) {
                LLAMA_LOG_WARN("moe_stream: O_DIRECT read failed for %s, falling back to buffered reads\n", path.c_str());
            }
        }

        const ssize_t r = pread_full(f.fd_buffered, j.dst, need, j.offs);
        if (r < 0 || (size_t) r != need) {
            LLAMA_LOG_ERROR("moe_stream: read of %zu bytes at %zu of %s failed: %s\n", need, j.offs, f.path.c_str(),
                    r < 0 ? strerror(errno) : "unexpected end of file");
            return false;
        }
        bytes_read += need;
        return true;
    }

    // the next read of SSD d, the most urgent one
    // call with mtx locked
    bool take_job(int d, job & j) {
        const auto each = [&](auto && take) {
            return (d == 0 && take(queues[0])) || take(queues[1]);
        };
        const auto front = [&](std::deque<job> & q) {
            if (q.empty()) {
                return false;
            }
            j = q.front();
            q.pop_front();
            return true;
        };
        if (each([&](reads & q) { return front(q.jobs); })) {
            return true;
        }
        // prefetch reads only when no read is needed now, and only some at a time, so that the reads
        // needed by the next batch do not wait long behind them
        if (!stop && drives[d].pf_inflight < pf_max_inflight && each([&](reads & q) { return front(q.pf_jobs); })) {
            drives[d].pf_inflight++;
            pools[j.pool].pf_started[j.pslot] = 1;
            return true;
        }
        if (each([&](reads & q) { return front(q.bg_jobs); })) {
            return true;
        }
        return each([&](reads & q) {
            if (q.spec.empty()) {
                return false;
            }
            j = q.spec.begin()->second;
            q.spec.erase(q.spec.begin());
            return true;
        });
    }

    void worker(int d) {
        void * bounce = nullptr;
        if (posix_memalign(&bounce, STREAM_ALIGN, read_chunk + 2*STREAM_ALIGN) != 0) {
            bounce = nullptr;
        }

        std::unique_lock<std::mutex> lk(mtx);
        for (;;) {
            job j;
            if (!take_job(d, j)) {
                if (stop) {
                    break;
                }
                cv_jobs.wait(lk);
                continue;
            }
            auto & dr = drives[d];
            if (dr.active++ == 0) {
                dr.t0 = t_now();
            }
            lk.unlock();

            const bool ok = bounce && read_job(j, d, (uint8_t *) bounce);

            lk.lock();
            j.wg->error = j.wg->error || !ok;
            if (--j.wg->pending == 0) {
                cv_done.notify_all();
            }
            dr.bytes += j.len;
            if (--dr.active == 0) {
                dr.busy += t_now() - dr.t0;
            }
            if (j.prefetch) {
                dr.pf_inflight--;
                if (!queues[0].pf_jobs.empty() || !queues[1].pf_jobs.empty()) {
                    cv_jobs.notify_all();
                }
            }
        }
        lk.unlock();

        free(bounce);
    }

    //
    // staging buffers, for the batches computed on the GPU: the experts of a tensor that are not cached are read
    // into its buffer most used first, before the router selected them; once it did, the reads of the experts
    // that are not selected are cancelled and the selected ones that are missing are read first
    //

    // cancel the queued reads of a staging buffer, of all its experts or only of those that keep[] rejects
    // call with mtx locked
    template <typename F>
    size_t cancel_locked(int s, F && drop) {
        auto & sl = slots[s];
        size_t dropped = 0;
        for (auto & q : queues) {
            std::deque<job> kept;
            for (auto & j : q.jobs) {
                if (j.slot == s && drop(j.expert)) {
                    j.wg->pending--;
                    sl.state[j.expert] = EXP_CANCELLED;
                    dropped += j.len;
                    continue;
                }
                kept.push_back(j);
            }
            q.jobs.swap(kept);
            for (auto it = q.spec.begin(); it != q.spec.end(); ) {
                job & j = it->second;
                if (j.slot == s && drop(j.expert)) {
                    j.wg->pending--;
                    sl.state[j.expert] = EXP_CANCELLED;
                    dropped += j.len;
                    it = q.spec.erase(it);
                    continue;
                }
                ++it;
            }
        }
        cv_done.notify_all();
        return dropped;
    }

    // wait until a staging buffer can be overwritten
    void release(int s) {
        auto & sl = slots[s];
        if (sl.uploading) {
            if (sl.ev_valid) {
                ggml_backend_event_synchronize(sl.event);
            } else {
                ggml_backend_synchronize(sl.ev_backend);
            }
            sl.uploading = false;
        }
        std::unique_lock<std::mutex> lk(mtx);
        for (auto & p : ahead_parts) {
            if (p.slot == s) {
                p.slot = -1;
                cv_done.wait(lk, [&] { return p.busy == 0; });
            }
        }
        cancel_locked(s, [](int) { return true; });
        cv_done.wait(lk, [&] {
            for (const auto & wg : sl.wg) {
                if (wg.pending > 0) {
                    return false;
                }
            }
            return true;
        });
    }

    // give a staging buffer to the tensor of u (-1 = none), after release()
    void reset(int s, const use & u) {
        auto & sl = slots[s];
        if (sl.tensor >= 0 && !sl.consumed && u.t >= 0) {
            n_wasted++;
        }
        sl.tensor   = u.t;
        sl.visit    = u.vi;
        sl.consumed = false;
        sl.selected = false;
        sl.fill     = 0;
        std::fill(sl.off.begin(),   sl.off.end(),   SIZE_MAX);
        std::fill(sl.state.begin(), sl.state.end(), (uint8_t) EXP_NONE);
        for (auto & wg : sl.wg) {
            wg.error = false;
        }
    }

    // read expert e into its place in the staging buffer: needed now (into head, rank < 0), or speculatively
    // call with mtx locked
    void place_locked(int s, int64_t e, int32_t rank_e, std::vector<job> & head) {
        auto & sl = slots[s];
        const auto & ti = tensors[sl.tensor];
        const size_t es = ti.expert_size;

        const size_t offs = ti.file_offs + e*ti.file_stride;
        const size_t beg = align_down(offs,      STREAM_ALIGN);
        const size_t end = align_up  (offs + es, STREAM_ALIGN);

        uint8_t * dst;
        if (sl.state[e] == EXP_NONE) {
            GGML_ASSERT(sl.fill + (end - beg) <= slot_size);
            sl.off[e] = sl.fill + (offs - beg);
            dst = sl.data + sl.fill;
            sl.fill += end - beg;
        } else {
            // cancelled: read again at the same place, its reads in flight write the same data
            dst = sl.data + sl.off[e] - (offs - beg);
        }
        sl.state[e] = EXP_PLACED;

        for (size_t o = beg; o < end; ) {
            job j;
            const size_t o_end = read_end(ti.file, o, end, j.second);
            j.file    = ti.file;
            j.offs    = o;
            j.len     = o_end - o;
            j.dst     = dst + (o - beg);
            j.wg      = &sl.wg[e];
            j.aligned = true;
            j.slot    = s;
            j.expert  = (int) e;
            if (rank_e < 0) {
                head.push_back(j);
            } else {
                queues[j.second].spec.emplace(spec_key(rank_e, spec_seq++), j);
            }
            sl.wg[e].pending++;
            o = o_end;
        }
    }

    // read the experts that are not cached, most used first, interleaved with the other tensors read ahead by rank
    // all: needed now (the router did not give the selection)
    void speculate(int s, bool all = false) {
        auto & sl = slots[s];

        ranked(visits[sl.visit], rank, tensors[sl.tensor].prefill);

        std::vector<job> head;
        std::lock_guard<std::mutex> lk(mtx);
        if (all) {
            cancel_locked(s, [](int) { return true; }); // move them to the reads needed now
        }
        for (size_t r = 0; r < rank.size(); ++r) {
            const int32_t e = rank[r];
            if (sl.state[e] != EXP_PLACED) {
                place_locked(s, e, all ? -1 : (int32_t) r, head);
            }
        }
        push_first(head);
        cv_jobs.notify_all();
    }

    // the router selected the experts: cancel the reads of the others, read the missing ones first
    void fill(int s, const std::vector<int32_t> & counts) {
        auto & sl = slots[s];
        const auto & l = layers[tensors[sl.tensor].layer];
        const bool prefill = tensors[sl.tensor].prefill;

        std::vector<job> head;
        std::lock_guard<std::mutex> lk(mtx);
        // what was read ahead (or is being read) for the experts that the router did not select
        size_t placed = 0;
        if (!sl.selected) {
            const size_t es = tensors[sl.tensor].expert_size;
            for (int64_t e = 0; e < l.n_expert; ++e) {
                if (counts[e] == 0 && sl.state[e] == EXP_PLACED) {
                    placed += es;
                }
            }
        }
        const size_t dropped = cancel_locked(s, [&](int e) { return counts[e] == 0; });
        if (!sl.selected) {
            bytes_vain += placed > dropped ? placed - dropped : 0;
            sl.selected = true;
        }
        // the speculative reads left are of selected experts: they are needed now, most used first
        take_spec(s, head);
        for (int64_t e = 0; e < l.n_expert; ++e) {
            if (counts[e] > 0 && (prefill || l.slot_of[e] < 0) && sl.state[e] != EXP_PLACED) {
                place_locked(s, e, -1, head);
            }
        }
        push_first(head);
        cv_jobs.notify_all();
    }

    int find_slot(const use & u) const {
        for (size_t s = 0; s < slots.size(); ++s) {
            if (slots[s].tensor == u.t && slots[s].visit == u.vi) {
                return (int) s;
            }
        }
        return -1;
    }

    // the staging buffer to give to a new tensor: not one of the wanted tensors, preferably empty or already uploaded
    int pick_slot(const std::vector<use> & wanted) const {
        int best = -1;
        int best_score = -1;
        for (size_t s = 0; s < slots.size(); ++s) {
            const auto & sl = slots[s];
            if (std::find(wanted.begin(), wanted.end(), use { sl.tensor, sl.visit }) != wanted.end()) {
                continue;
            }
            const int score = sl.tensor < 0 ? 2 : sl.consumed ? 1 : 0;
            if (score > best_score) {
                best       = (int) s;
                best_score = score;
            }
        }
        return best;
    }

    // the selected experts of a layer whose weights the batch needs from the RAM cache or the files: not the ones that it
    // copies from the GPU tier. a residual is not in the tier
    std::vector<int32_t> without_tier(const layer & l, std::vector<int32_t> counts) const {
        ggml_backend_dev_t dev = hot_source ? ggml_backend_get_device(target_backend) : nullptr;
        for (int64_t e = 0; dev && e < l.n_expert; ++e) {
            if (counts[e] > 0 && hot_source->holds(l.il, e, dev)) {
                counts[e] = 0;
            }
        }
        return counts;
    }

    // give a staging buffer to the tensor of u and start its reads
    void assign(int s, const use & u) {
        release(s);
        reset(s, u);
        const auto & v = visits[u.vi];
        if (v.counts_gen == graph_gen) {
            // the router of this layer already selected the experts
            const auto & ti = tensors[u.t];
            fill(s, ti.prefill ? v.counts : without_tier(layers[ti.layer], v.counts));
        } else {
            speculate(s);
        }
    }

    // make sure that u, at position p of the order, has a staging buffer, and start the reads of the next tensors of the
    // graph in the others. the buffers of the tensors already uploaded are reused once their uploads are done, which in the
    // steady state is the previous tensor, whose upload is queued before the upload of u anyway
    int prepare(const use & u, int p) {
        // the tensors wanted in the buffers: u and the next ones, wrapping to the next ubatch if one is expected
        std::vector<use> wanted = { u };
        while (p >= 0 && wanted.size() < slots.size()) {
            p = p + 1 < (int) order.size() ? p + 1 : expect_more ? 0 : -1;
            if (p < 0 || std::find(wanted.begin(), wanted.end(), order[p]) != wanted.end()) {
                break;
            }
            wanted.push_back(order[p]);
        }

        int s = find_slot(u);
        if (s < 0) {
            // not prefetched: the first tensor of a prompt, or the tensors are copied in an unexpected order
            n_misses++;
            s = pick_slot(wanted);
            if (s < 0) {
                s = 0;
            }
            assign(s, u);
        }

        for (size_t i = 1; i < wanted.size(); ++i) {
            if (find_slot(wanted[i]) >= 0) {
                continue;
            }
            const int o = pick_slot(wanted);
            if (o < 0) {
                break;
            }
            assign(o, wanted[i]);
        }

        return s;
    }

    bool expert_ready(int s, int64_t e) {
        const auto & sl = slots[s];
        if (sl.state[e] != EXP_PLACED) {
            return false;
        }
        std::lock_guard<std::mutex> lk(mtx);
        return sl.wg[e].pending == 0 && !sl.wg[e].error;
    }

    //
    // uploads ahead (LLAMA_MOE_STREAM_GPU_AHEAD)
    //

    // the size of the buffer for one expert tensor of a layer (gate or up) or for two (both), res: with their residuals.
    // 0: off. (without the forecast nothing is known of the next layer in time)
    size_t ahead_size(int n, bool res) const {
        if (!ahead_on || !fc_on) {
            return 0;
        }
        size_t most = 0;
        std::vector<std::array<size_t, 2>> sum(layers.size(), { 0, 0 });
        for (const auto & ti : tensors) {
            const std::string name = ti.t->name;
            if (name.find("ffn_down") == std::string::npos && (res || !ti.prefill)) {
                sum[ti.layer][name.find("ffn_up") != std::string::npos] += ti.expert_size*ti.n_expert;
            }
        }
        for (const auto & s : sum) {
            most = std::max(most, n == 2 ? s[0] + s[1] : std::max(s[0], s[1]));
        }
        return most;
    }

    void ahead_open(size_t room) {
        const bool res = std::any_of(order.begin(), order.end(), [&](const use & u) { return tensors[u.t].prefill; });
        size_t size = 0;
        int    n    = ahead_max;
        for (; n > 0; --n) {
            size = ahead_size(n, res);
            if (size > 0 && size <= room) {
                break;
            }
        }
        if (n == 0) {
            return;
        }
        if (ahead_threads.empty()) {
            ahead_ev = ggml_backend_event_new(target_dev);
            for (int i = 0; ahead_ev && i < AHEAD_COPIERS; ++i) {
                ggml_backend_t b = ggml_backend_dev_init(target_dev, nullptr);
                if (!b) {
                    break;
                }
                ahead_copies.push_back(b);
                ahead_threads.emplace_back([this, b] { ahead_thread(b); });
            }
            if (ahead_threads.empty()) {
                ahead_on = false;
                return;
            }
        }
        ahead_ctx = ggml_init({ ggml_tensor_overhead(), nullptr, true });
        ahead_t   = ggml_new_tensor_1d(ahead_ctx, GGML_TYPE_I8, (int64_t) size);
        ahead_buf = ggml_backend_alloc_ctx_tensors_from_buft(ahead_ctx, ggml_backend_dev_buffer_type(target_dev));
        if (!ahead_buf) {
            ahead_free();
            return;
        }
        ahead_used = n;
    }

    // after the graph is computed
    void ahead_free() {
        {
            std::unique_lock<std::mutex> lk(mtx);
            ahead_todo.clear();
            cv_done.wait(lk, [&] { return std::all_of(ahead_parts.begin(), ahead_parts.end(), [](const ahead_part & p) { return p.busy == 0; }); });
            ahead_parts.clear();
            ahead_hold = false;
        }
        if (ahead_buf) {
            ggml_backend_buffer_free(ahead_buf);
        }
        if (ahead_ctx) {
            ggml_free(ahead_ctx);
        }
        ahead_buf = nullptr;
        ahead_ctx = nullptr;
        ahead_t   = nullptr;
    }

    // the host memory of an expert, nullptr while it is not read yet. call with mtx locked
    const uint8_t * ahead_src(const ahead_item & it) const {
        const auto & p  = ahead_parts[it.part];
        const auto & ti = tensors[p.u.t];
        const auto & l  = layers[ti.layer];
        if (!ti.prefill && l.slot_of[it.e] >= 0) {
            return ti.bank_data + l.slot_of[it.e]*ti.expert_size;
        }
        if (p.slot < 0) {
            return nullptr;
        }
        const auto & sl = slots[p.slot];
        const bool ready = sl.state[it.e] == EXP_PLACED && sl.wg[it.e].pending == 0 && !sl.wg[it.e].error;
        return ready ? sl.data + sl.off[it.e] : nullptr;
    }

    void ahead_thread(ggml_backend_t copy) {
        // through pinned memory: a copy from pageable memory is made inside the driver, which blocks the thread of the graph
        ggml_backend_buffer_t staging = ggml_backend_buft_alloc_buffer(ggml_backend_dev_host_buffer_type(target_dev), 2*AHEAD_CHUNK);
        ggml_backend_event_t  ev[2]   = { ggml_backend_event_new(target_dev), ggml_backend_event_new(target_dev) };
        GGML_ASSERT(staging && ev[0] && ev[1]);
        uint8_t * host = (uint8_t *) ggml_backend_buffer_get_base(staging);
        uint64_t  gen  = 0;

        std::unique_lock<std::mutex> lk(mtx);
        for (;;) {
            size_t          i   = 0;
            const uint8_t * src = nullptr;
            cv_done.wait(lk, [&] {
                for (i = 0; !stop && !ahead_hold && i < ahead_todo.size(); ++i) {
                    if ((src = ahead_src(ahead_todo[i])) != nullptr) {
                        return true;
                    }
                }
                return stop;
            });
            if (stop) {
                break;
            }
            const ahead_item it = ahead_todo[i];
            ahead_todo.erase(ahead_todo.begin() + i);
            auto & p = ahead_parts[it.part];
            p.busy++;
            const size_t es   = tensors[p.u.t].expert_size;
            const size_t offs = p.offs + it.e*es;
            const bool   next = gen != ahead_gen;
            gen = ahead_gen;
            lk.unlock();

            if (next) {
                ggml_backend_event_wait(copy, ahead_ev); // the copies of the experts that were in the buffer before
            }
            int h = 0;
            for (size_t o = 0; o < es; o += AHEAD_CHUNK, h ^= 1) {
                const size_t n = std::min(AHEAD_CHUNK, es - o);
                if (o >= 2*AHEAD_CHUNK) {
                    ggml_backend_event_synchronize(ev[h]);
                }
                memcpy(host + h*AHEAD_CHUNK, src + o, n);
                ggml_backend_tensor_set_async(copy, ahead_t, host + h*AHEAD_CHUNK, offs + o, n);
                ggml_backend_event_record(ev[h], copy);
            }
            ggml_backend_synchronize(copy);

            lk.lock();
            p.done[it.e] = 1;
            p.busy--;
            cv_done.notify_all();
        }
        lk.unlock();
        ggml_backend_event_free(ev[0]);
        ggml_backend_event_free(ev[1]);
        ggml_backend_buffer_free(staging);
    }

    // the matmul of u is due: what is in the buffer of it, the rest is uploaded as usual
    const ahead_part * ahead_take(ggml_backend_t backend, const use & u) {
        if (!ahead_t) {
            return nullptr;
        }
        std::unique_lock<std::mutex> lk(mtx);
        for (size_t i = 0; i < ahead_parts.size(); ++i) {
            auto & p = ahead_parts[i];
            if (!p.open || !(p.u == u)) {
                continue;
            }
            const auto mine = [&](const ahead_item & it) { return it.part == (int) i; };
            if (std::any_of(ahead_todo.begin(), ahead_todo.end(), mine)) {
                // the place on the device is in use until the matmul before is done: the uploads into the buffer go on until then
                lk.unlock();
                ggml_backend_synchronize(backend);
                lk.lock();
            }
            p.open     = false;
            ahead_hold = true;
            ahead_todo.erase(std::remove_if(ahead_todo.begin(), ahead_todo.end(), mine), ahead_todo.end());
            cv_done.wait(lk, [&] { return p.busy == 0; });
            return &p;
        }
        ahead_hold = true;
        return nullptr;
    }

    // after the copies for the tensor at position pos of the order: the next tensors of this layer go into what is free of
    // the buffer, as many experts as fit. once all of it is free, the next layer, as many whole tensors as fit
    void ahead_aim(ggml_backend_t backend, int pos) {
        if (!ahead_t) {
            return;
        }
        std::unique_lock<std::mutex> lk(mtx);
        ahead_hold = false;
        if (pos < 0) { // a layer that is not streamed: all of its experts are cached
            cv_done.notify_all();
            return;
        }
        // the uploads from here on start after the copies for this tensor: nothing beside them, and what they read from the buffer stays
        ahead_gen++;
        ggml_backend_event_record(ahead_ev, backend);

        // the open parts are the next ones of the order (up to 5 with the residuals), the largest gap between them is used
        std::vector<std::pair<size_t, size_t>> used;
        for (auto & p : ahead_parts) {
            if (p.open) {
                p.slot = find_slot(p.u);
                used.push_back({ p.offs, p.offs + p.size });
            }
        }
        size_t q = pos + 1 + used.size();
        used.push_back({ ggml_nbytes(ahead_t), 0 });
        std::sort(used.begin(), used.end());
        size_t first = 0;
        size_t end   = 0;
        size_t prev  = 0;
        for (const auto & [a, b] : used) {
            if (a - prev > end - first) {
                first = prev;
                end   = a;
            }
            prev = b;
        }
        // the router selected less than predicted
        ahead_todo.erase(std::remove_if(ahead_todo.begin(), ahead_todo.end(), [&](const ahead_item & it) {
            const auto & v = visits[ahead_parts[it.part].u.vi];
            return v.counts_gen == graph_gen && v.counts[it.e] == 0;
        }), ahead_todo.end());

        const bool open = used.size() > 1;
        const bool same = q < order.size() && order[q].vi == order[pos].vi;
        if (q < order.size() && (same || !open)) {
            const int    vi    = order[q].vi;
            const auto & v     = visits[vi];
            const auto & sel   = v.counts_gen == graph_gen ? v.counts : v.fc_counts;
            const bool   known = v.counts_gen == graph_gen || v.fc_gen == graph_gen;
            if (!open) {
                ahead_parts.clear();
                ahead_todo.clear();
            }
            for (; known && q < order.size() && order[q].vi == vi; ++q) {
                const auto & ti  = tensors[order[q].t];
                const size_t fit = std::min<size_t>(ti.n_expert, (end - first)/ti.expert_size);
                if (fit == 0 || (!same && fit < (size_t) ti.n_expert) || (int64_t) sel.size() != ti.n_expert) {
                    break;
                }
                ahead_part p;
                p.u    = order[q];
                p.offs = first;
                p.size = fit*ti.expert_size;
                p.slot = find_slot(p.u);
                p.done.assign(ti.n_expert, 0);
                for (int32_t e = 0; e < (int32_t) fit; ++e) {
                    if (sel[e] > 0 && (ti.prefill || !hot_source || !hot_source->holds(layers[ti.layer].il, e, target_dev))) {
                        ahead_todo.push_back({ (int) ahead_parts.size(), e });
                    }
                }
                first += p.size;
                ahead_parts.push_back(std::move(p));
            }
        }
        cv_done.notify_all();
    }

    void copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, const std::vector<int32_t> * counts) {
        const int    t  = tensor_idx.at(src);
        const auto & ti = tensors[t];
        auto       & l  = layers[ti.layer];
        const size_t es = ti.expert_size;

        const auto      it = copies.find(dst);
        const copy_info ci = it != copies.end() ? it->second : copy_info { ti.layer, -1 };
        const use       u  = { t, ci.vi };
        auto          & v  = visits[ci.vi];
        const auto cached = [&](int64_t e) { return !ti.prefill && l.slot_of[e] >= 0; };

        // the router selected the experts of this visit: record their usage, once
        if (counts && v.counts_gen != graph_gen) {
            if (v.fc_gen == graph_gen && (int64_t) v.fc_counts.size() == l.n_expert) {
                for (int64_t e = 0; e < l.n_expert; ++e) {
                    if (l.slot_of[e] < 0) {
                        const bool sel  = (*counts)[e] > 0;
                        const bool pred = v.fc_counts[e] > 0;
                        fc_sel  += sel;
                        fc_pred += pred;
                        fc_tp   += sel && pred;
                    }
                }
            }
            v.counts_gen = graph_gen;
            v.counts     = *counts;
            mon_gpu_layers += mon_graph;
            if (mon && mon->on(LLAMA_MONITOR_TOPIC_EXPERTS)) {
                // an expert the GPU tier holds on the device of the batch is copied from the tier (see below)
                ggml_backend_dev_t dev = hot_source ? ggml_backend_get_device(backend) : nullptr;
                int distinct = 0, gpu = 0, ram = 0, miss = 0;
                uint64_t routes = 0;
                for (int64_t e = 0; e < l.n_expert; ++e) {
                    const int32_t c = (*counts)[e];
                    if (c > 0) {
                        mon->count(l.il, (int32_t) e, (uint32_t) c);
                        distinct++;
                        routes += c;
                        (dev && hot_source->holds(l.il, e, dev) ? gpu : l.slot_of[e] >= 0 ? ram : miss)++;
                    }
                }
                mon->layer_done(l.il, distinct, gpu, ram, miss, routes);
            }
            // the order of the reads ahead, and with a prompt weight the eviction order of generation (the cache
            // itself does not change during prompt processing)
            const double w = weight();
            for (int64_t e = 0; e < l.n_expert; ++e) {
                l.rscore[e] += v.counts[e]*w;
            }
            if (prompt_weight > 0.0) {
                const double gw = prompt_weight*gweight();
                for (int64_t e = 0; e < l.n_expert; ++e) {
                    l.score[e] += v.counts[e]*gw;
                }
                pools[l.pool].order_valid = false;
                state_dirty = true;
            }
        }

        // the experts the GPU tier holds on the device of the batch are copied from its banks: not read, not uploaded
        std::vector<std::pair<ggml_tensor *, size_t>> hot_src;
        std::vector<int32_t> rd_counts;
        if (hot_source && !ti.prefill) {
            ggml_backend_dev_t dev = ggml_backend_get_device(backend);
            hot_src.assign(ti.n_expert, { nullptr, 0 });
            bool any = false;
            for (int64_t e = 0; e < ti.n_expert; ++e) {
                if (!counts || (*counts)[e] > 0) {
                    any = hot_source->source(ti.t, l.il, e, dev, &hot_src[e].first, &hot_src[e].second) || any;
                }
            }
            if (!any) {
                hot_src.clear();
            } else if (counts) {
                rd_counts = *counts;
                for (int64_t e = 0; e < ti.n_expert; ++e) {
                    if (hot_src[e].first) {
                        rd_counts[e] = 0;
                    }
                }
            }
        }
        const std::vector<int32_t> * rd = rd_counts.empty() ? counts : &rd_counts;
        auto is_hot = [&](int64_t e) { return !hot_src.empty() && hot_src[e].first != nullptr; };

        int s = -1;
        if (l.streamed() || ti.prefill) {
            if (t_first < 0.0) {
                t_first = t_now();
                bytes_read_start = bytes_read;
            }

            if (counts) {
                // count how many of the selected experts that are not cached were already being read
                const int s0 = find_slot(u);
                std::lock_guard<std::mutex> lk(mtx);
                for (int64_t e = 0; e < l.n_expert; ++e) {
                    if ((*rd)[e] > 0 && !cached(e)) {
                        pf_need++;
                        if (mon_graph) {
                            (s0 < 0 || slots[s0].state[e] != EXP_PLACED ? mon_demand : mon_used) += es;
                        }
                        if (s0 >= 0 && slots[s0].state[e] == EXP_PLACED) {
                            if (slots[s0].wg[e].pending == 0) {
                                pf_done++;
                            } else {
                                pf_queue++;
                            }
                        }
                    }
                }
            }

            s = prepare(u, ci.pos);

            if (rd) {
                // this tensor and the other tensors of the visit that already have a buffer
                const std::vector<int32_t> weights = without_tier(l, *counts);
                for (size_t o = 0; o < slots.size(); ++o) {
                    if (slots[o].tensor >= 0 && slots[o].visit == u.vi) {
                        fill((int) o, tensors[slots[o].tensor].prefill ? *counts : weights);
                    }
                }
            } else {
                speculate(s, true); // all of them
                n_noids++;
            }

            const double t0 = t_now();
            bool ok = true;
            for (int64_t e = 0; e < l.n_expert; ++e) {
                if (cached(e) || (counts && (*counts)[e] == 0) || is_hot(e)) {
                    continue;
                }
                ok = wait(slots[s].wg[e]) && ok;
            }
            t_stalled += t_now() - t0;

            if (!ok) {
                GGML_ABORT("moe_stream: failed to read %s", ti.t->name);
            }
        }

        const ahead_part * ah = ahead_take(backend, u);

        // copy [off, off + size) of the tensor, from the cache or from the staging buffer, whole experts
        // except for the padding after the last one, which is zeros if the expert is not available
        auto put = [&](size_t off, size_t size, bool padding) {
            while (size > 0) {
                const int64_t e   = off / es;
                if (ah && ah->done[e]) {
                    size_t end = (e + 1)*es;
                    while (end < off + size && ah->done[end/es]) {
                        end += es;
                    }
                    const size_t n = std::min(size, end - off);
                    ggml_tensor src_v = *ahead_t;
                    ggml_tensor dst_v = *dst;
                    for (ggml_tensor * v : { &src_v, &dst_v }) {
                        v->type = GGML_TYPE_I8;
                        v->ne[0] = (int64_t) n; v->ne[1] = v->ne[2] = v->ne[3] = 1;
                        v->nb[0] = 1; v->nb[1] = v->nb[2] = v->nb[3] = n;
                        v->view_src = nullptr;
                        v->view_offs = 0;
                    }
                    src_v.data   = (char *) ahead_t->data + ah->offs + off;
                    dst_v.data   = (char *) dst->data + off;
                    dst_v.buffer = dst->view_src ? dst->view_src->buffer : dst->buffer;
                    ggml_backend_tensor_copy_async(backend, backend, &src_v, &dst_v);
                    bytes_up_ahead += n;
                    off  += n;
                    size -= n;
                    continue;
                }
                if (is_hot(e)) {
                    // the bank slot of the expert on the same device: a copy on the stream of the batch
                    const size_t n = std::min(size, (e + 1)*es - off);
                    ggml_tensor src_v = *hot_src[e].first;
                    ggml_tensor dst_v = *dst;
                    for (ggml_tensor * v : { &src_v, &dst_v }) {
                        v->type = GGML_TYPE_I8;
                        v->ne[0] = (int64_t) n; v->ne[1] = v->ne[2] = v->ne[3] = 1;
                        v->nb[0] = 1; v->nb[1] = v->nb[2] = v->nb[3] = n;
                        v->view_src = nullptr;
                        v->view_offs = 0;
                    }
                    src_v.data = (char *) hot_src[e].first->data + hot_src[e].second + (off - e*es);
                    dst_v.data = (char *) dst->data + off;
                    dst_v.buffer = dst->view_src ? dst->view_src->buffer : dst->buffer;
                    ggml_backend_tensor_copy_async(backend, backend, &src_v, &dst_v);
                    bytes_up_hot += n;
                    off  += n;
                    size -= n;
                    continue;
                }
                const bool    res = cached(e);

                // extend over the next cached experts that are in consecutive slots
                int64_t e2  = e;
                size_t  end = (e + 1)*es;
                while (res && end < off + size && e2 + 1 < ti.n_expert && l.slot_of[e2 + 1] == l.slot_of[e2] + 1) {
                    e2++;
                    end += es;
                }
                const size_t n = std::min(size, end - off);

                if (res) {
                    const uint8_t * p = ti.bank_data + l.slot_of[e]*es + (off - e*es);
                    ggml_backend_tensor_set_async(backend, dst, p, off, n);
                    bytes_up_res += n;
                } else if (s >= 0 && expert_ready(s, e)) {
                    const size_t so = slots[s].off[e] + (off - e*es);
                    GGML_ASSERT(so + n <= slot_size);
                    ggml_backend_tensor_set_async(backend, dst, slots[s].data + so, off, n);
                    bytes_up_slot += n;
                } else {
                    GGML_ASSERT(padding && n <= zeros.size() && "an expert was not read");
                    ggml_backend_tensor_set_async(backend, dst, zeros.data(), off, n);
                }

                off  += n;
                size -= n;
            }
        };

        const int64_t n_expert = ti.n_expert;
        for (int64_t first = 0; first < n_expert; ) {
            if (counts && (*counts)[first] == 0) {
                first++;
                continue;
            }
            int64_t last = first;
            while (last + 1 < n_expert && (!counts || (*counts)[last + 1] > 0)) {
                last++;
            }

            put(first*es, (last + 1 - first)*es, false);

            // copy a bit extra to ensure there are no NaNs in the padding of the last expert, this is necessary for MMQ in the CUDA backend
            if (last < n_expert - 1) {
                put((last + 1)*es, std::min<size_t>(es, 512), true);
            }

            first = last + 1;
        }

        if (s >= 0) {
            auto & sl = slots[s];
            sl.ev_backend = backend;
            sl.ev_valid   = sl.event && ggml_backend_get_device(backend) == target_dev;
            if (sl.ev_valid) {
                ggml_backend_event_record(sl.event, backend);
            }
            sl.uploading = true;
            sl.consumed  = true;
        }
        ahead_aim(backend, ci.pos);
    }

    //
    // graph
    //

    void begin_graph(ggml_backend_sched_t sched, ggml_cgraph * gf, int64_t n_tok, bool more, size_t room) {
        graphs_running.fetch_add(1);
        mon_graph = mon && mon->on(LLAMA_MONITOR_TOPIC_TIMELINE);
        if (mon_graph) {
            mon_t0 = ggml_time_us();
            mon_used = mon_demand = mon_wasted = 0;
            mon_cpu_layers = mon_gpu_layers = 0;
            mon_stall_us = 0;
        }
        if (hot_observer) {
            hot_observer->begin_batch();
        }
        if (prof) {
            // graph_cached is still the one of the previous graph
            const double t = t_now();
            if (graph_cached && prof_graph_t0 >= 0.0) {
                // a batch takes little more than its expert matmuls and the work between its layers,
                // a longer gap is the server waiting for a request (after the warmup, between requests)
                const double gap  = t - prof_graph_t0;
                const double work = prof_cpu + prof_between - prof_graph_w0;
                if (gap < 2.0*work + 0.1) {
                    prof_outside += std::max(gap - work, 0.0);
                    prof_n_outside++;
                }
            }
            prof_graph_t0 = t;
            prof_graph_w0 = prof_cpu + prof_between;
            prof_last_end = -1.0;
        }

        order.clear();
        copies.clear();
        std::vector<size_t> n_seen(tensors.size(), 0); // the matmuls of a tensor so far

        graph_gen++;
        advance(n_tok);

        for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
            ggml_tensor * node = ggml_graph_node(gf, i);
            if (node->op != GGML_OP_MUL_MAT_ID || !node->src[0] || ggml_nelements(node) == 0) {
                continue; // no tokens (e.g. the last layer of a ubatch without outputs): its experts are not copied
            }
            for (ggml_tensor * src : { node->src[0], node->src[5] }) { // the experts and their residual
                if (!src) {
                    continue;
                }
                // the scheduler replaces the weights of the offloaded nodes with their copies on the device, named
                // "s<split>#<backend>#<weight>" (a copy per split, without pipeline parallelism) or "<backend>#<weight>#<copy>",
                // the weights of the nodes computed on the CPU stay the same
                const char * name = src->name;
                const char * beg  = strchr(name, '#');
                const char * end  = beg ? strrchr(name, '#') : nullptr;
                if (!beg || end <= beg) {
                    continue;
                }
                auto it = name_idx.find(end + 1);
                if (it == name_idx.end()) {
                    it = name_idx.find(std::string(beg + 1, end));
                }
                if (it == name_idx.end()) {
                    continue;
                }
                ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched, node);
                if (!backend || ggml_backend_dev_type(ggml_backend_get_device(backend)) == GGML_BACKEND_DEVICE_TYPE_CPU) {
                    continue;
                }
                if (copies.count(src)) {
                    continue;
                }
                const int    t = it->second;
                const auto & l = layers[tensors[t].layer];
                const use    u = { t, l.visits[std::min(n_seen[t]++, l.visits.size() - 1)] };
                const bool   read = l.streamed() || tensors[t].prefill;
                copies[src] = { u.vi, read ? (int) order.size() : -1 };
                if (read) {
                    order.push_back(u);
                }
            }
        }

        if (!order.empty()) {
            // the uploads read the cache: the prefetch reads into it must be done
            drain_prefetch(true);

            // the cached experts may have changed since the staging buffers were filled
            for (size_t li = 0; li < layers.size(); ++li) {
                auto & l = layers[li];
                if (!l.dirty) {
                    continue;
                }
                for (size_t s = 0; s < slots.size(); ++s) {
                    const int st = slots[s].tensor;
                    if (st >= 0 && tensors[st].layer == (int) li) {
                        release((int) s);
                        reset((int) s, { -1, -1 });
                    }
                }
                l.dirty = false;
            }
        } else if (last_streamed) {
            // the uploads from the cache and the staging buffers must be done before the cache changes,
            // and generation needs the IO threads
            ggml_backend_sched_synchronize(sched);
            cancel_prefetch();
            log_gpu();
        }
        last_streamed = !order.empty();
        if (last_streamed) {
            ahead_sched = sched;
            ahead_used  = 0;
            ahead_open(room);
        }

        n_tokens      = n_tok;
        expect_more   = more;
        graph_cached  = false;
        t_first       = -1.0;
        t_stalled     = 0.0;
        n_misses      = 0;
        n_wasted      = 0;
        n_noids       = 0;
        pf_need       = 0;
        pf_done       = 0;
        pf_queue      = 0;
        fc_sel        = 0;
        fc_pred       = 0;
        fc_tp         = 0;
        {
            std::lock_guard<std::mutex> lk(mtx);
            bytes_vain = 0;
        }
        bytes_up_slot = 0;
        bytes_up_res  = 0;
        bytes_up_hot  = 0;
        bytes_up_ahead = 0;
    }

    // drop the queued reads into the staging buffers
    void cancel_prefetch() {
        std::lock_guard<std::mutex> lk(mtx);
        for (size_t s = 0; s < slots.size(); ++s) {
            cancel_locked((int) s, [](int) { return true; });
        }
    }

    static void add_cpu(totals & a, const totals & b) {
        a.cpu_tokens  += b.cpu_tokens;
        a.cpu_batches += b.cpu_batches;
        a.cpu_access  += b.cpu_access;
        a.cpu_hits    += b.cpu_hits;
        a.cpu_window  += b.cpu_window;
        a.cpu_bytes   += b.cpu_bytes;
        a.cpu_t_read  += b.cpu_t_read;
        a.cpu_t_policy += b.cpu_t_policy;
        for (int i = 0; i < 2; ++i) {
            a.cpu_pred_used[i]    += b.cpu_pred_used[i];
            a.cpu_pred_evicted[i] += b.cpu_pred_evicted[i];
        }
    }

    //
    // GPU expert tier: between graphs
    //

    // a slot of the pool of layer li for a GPU tier expert: the one that the policy evicts first (a RAM copy of an
    // expert of the tier if there is one). its expert is evicted, the slot is given to expert e of li, which is not
    // mapped to it before commit_ram. -1 if no slot can take it
    int32_t reserve_ram(int li, int e) {
        auto & l = layers[li];
        auto & p = pools[l.pool];
        if (const int32_t s = take_free(l.pool, li, e); s >= 0) {
            l.stamp[e] = ++clock;
            l.prot[e]  = 0;
            p.order_valid = false;
            return s;
        }
        int32_t best = -1;
        for (int32_t s = 0; s < (int32_t) p.n_slots; ++s) {
            const int lo = p.slot_layer[s];
            if (p.busy[s] || p.pf[s] || held(p, s) || (lo != li && layers[lo].n_cached <= layers[lo].n_min)) {
                continue;
            }
            if (best < 0 || evict_before(p, s, best)) {
                best = s;
            }
        }
        if (best < 0) {
            return -1;
        }
        const int old_li = p.slot_layer[best];
        const int old_e  = p.slot_expert[best];
        auto & old = layers[old_li];
        if (old.prot[old_e]) {
            p.prot.erase({ old.stamp[old_e], best });
            old.prot[old_e] = 0;
        }
        old.slot_of[old_e]    = -1;
        old.evicted_at[old_e] = ++old.n_evict;
        if (old_li != li) {
            old.n_cached--;
            l.n_cached++;
        }
        p.slot_layer[best]  = li;
        p.slot_expert[best] = e;
        l.stamp[e] = ++clock;
        l.prot[e]  = 0;
        old.dirty = l.dirty = state_dirty = true;
        p.order_valid = false;
        return best;
    }

    // the bytes of an expert of a layer, all its tensors
    size_t expert_bytes(const layer & l) const {
        size_t b = 0;
        for (int idx : l.tensors) {
            b += tensors[idx].expert_size;
        }
        return b;
    }

    // LRU hit rate of the batches computed on the CPU from the stack distances, with the current uniform split of
    // the cache, and with the split of the same bytes that maximizes the hits, each layer keeping at least alloc_min
    // of its current slots (greedy by hits per byte of the next slot)
    void project(double & cur, double & best, std::vector<int64_t> * split) const {
        uint64_t access = 0, hits_cur = 0;
        size_t   budget = 0;
        std::vector<int64_t> c(layers.size());
        for (size_t li = 0; li < layers.size(); ++li) {
            const auto & l = layers[li];
            for (int64_t d = 0; d < l.n_uniform; ++d) {
                hits_cur += l.sd_hist[d];
            }
            for (uint64_t v : l.sd_hist) {
                access += v;
            }
            budget += l.n_uniform*expert_bytes(l);
            c[li] = std::min<int64_t>(l.n_expert, (int64_t) std::ceil(alloc_min*l.n_uniform));
            budget -= c[li]*expert_bytes(l) <= budget ? c[li]*expert_bytes(l) : budget;
        }

        uint64_t hits_best = 0;
        for (size_t li = 0; li < layers.size(); ++li) {
            for (int64_t d = 0; d < c[li]; ++d) {
                hits_best += layers[li].sd_hist[d];
            }
        }
        for (;;) {
            int64_t bl = -1;
            double  bv = -1.0;
            for (size_t li = 0; li < layers.size(); ++li) {
                const auto & l = layers[li];
                const size_t eb = expert_bytes(l);
                if (c[li] >= l.n_expert || eb > budget) {
                    continue;
                }
                // the hits of the next few slots, so that a gap in the histogram does not stop a layer
                double gain = 0.0;
                for (int64_t d = c[li]; d < std::min<int64_t>(l.n_expert, c[li] + 4); ++d) {
                    gain += l.sd_hist[d];
                }
                gain /= 4.0*eb;
                if (gain > bv) {
                    bv = gain;
                    bl = (int64_t) li;
                }
            }
            if (bl < 0) {
                break;
            }
            hits_best += layers[bl].sd_hist[c[bl]];
            c[bl]++;
            budget -= expert_bytes(layers[bl]);
        }

        cur  = access > 0 ? (double) hits_cur /access : 0.0;
        best = access > 0 ? (double) hits_best/access : 0.0;
        if (split) {
            *split = c;
        }
    }

    void write_stats() {
        if (stats_path.empty()) {
            return;
        }

        double cur = 0.0, best = 0.0;
        std::vector<int64_t> split;
        project(cur, best, &split);

        auto cpu_json = [](std::ostream & o, const totals & t) {
            const double n_miss = (double) std::max<int64_t>(t.cpu_access - t.cpu_hits, 1);
            o << "{\"tokens\": " << t.cpu_tokens << ", \"batches\": " << t.cpu_batches
              << ", \"selected\": " << t.cpu_access << ", \"cached\": " << t.cpu_hits << ", \"overflow_window\": " << t.cpu_window
              << ", \"read_gib\": " << t.cpu_bytes/GiB << ", \"read_or_wait_s\": " << t.cpu_t_read << ", \"policy_s\": " << t.cpu_t_policy
              << ", \"misses_in_top2_used\": " << t.cpu_pred_used[0]/n_miss << ", \"misses_in_top8_used\": " << t.cpu_pred_used[1]/n_miss
              << ", \"misses_in_last2_evicted\": " << t.cpu_pred_evicted[0]/n_miss << ", \"misses_in_last8_evicted\": " << t.cpu_pred_evicted[1]/n_miss << "}";
        };

        // the interval in progress is part of the totals
        totals cur_iv;
        cur_iv.cpu_tokens  = cpu_tokens;
        cur_iv.cpu_batches = cpu_batches;
        cur_iv.cpu_access  = cpu_access;
        cur_iv.cpu_hits    = cpu_hits;
        cur_iv.cpu_window  = cpu_window;
        cur_iv.cpu_bytes   = cpu_bytes;
        cur_iv.cpu_t_read  = cpu_t_read;
        cur_iv.cpu_t_policy = cpu_t_policy;
        for (int i = 0; i < 2; ++i) {
            cur_iv.cpu_pred_used[i]    = cpu_pred_used[i];
            cur_iv.cpu_pred_evicted[i] = cpu_pred_evicted[i];
        }
        totals all = tot;
        if (cpu_tokens > 0) {
            add_cpu(all, cur_iv);
        }

        const std::string tmp = stats_path + ".tmp";
        {
            std::ofstream o(tmp);
            if (!o) {
                static bool warned = false;
                if (!warned) {
                    LLAMA_LOG_WARN("moe_stream: cannot write %s\n", tmp.c_str());
                    warned = true;
                }
                return;
            }
            o.precision(6);
            o << "{\n";
            o << "  \"version\": 1,\n";
            o << "  \"uptime_s\": " << t_now() - t_start_all << ",\n";
            o << "  \"policy\": \"" << policy_name(policy) << "\", \"halflife\": " << halflife << ", \"overlap\": " << (overlap_mode ? "true" : "false")
              << ", \"cpu_max\": " << cpu_max << ", \"staging_buffers\": " << slots.size() << ", \"io_threads\": " << workers.size()
              << ", \"pool_min\": " << pool_min << ", \"pools\": " << pools.size() << ",\n";
            o << "  \"cpu_total\": ";
            cpu_json(o, all);
            o << ",\n  \"cpu_last_interval\": ";
            cpu_json(o, last.cpu_tokens > 0 ? last : cur_iv);
            o << ",\n";
            o << "  \"gpu_total\": {\"ubatches\": " << all.gpu_graphs << ", \"tokens\": " << tot.gpu_tokens << ", \"time_s\": " << tot.gpu_time
              << ", \"stalled_s\": " << tot.gpu_stalled << ", \"read_gib\": " << tot.gpu_read/GiB
              << ", \"uploaded_staged_gib\": " << tot.gpu_up_slot/GiB << ", \"uploaded_cached_gib\": " << tot.gpu_up_res/GiB
              << ", \"selected_not_cached\": " << tot.gpu_pf_need << ", \"read_ahead_done\": " << tot.gpu_pf_done << ", \"read_ahead_in_progress\": " << tot.gpu_pf_queue
              << ", \"misses\": " << tot.gpu_misses << ", \"wasted\": " << tot.gpu_wasted << "},\n";
            o << "  \"projection\": {\"lru_hit_rate_uniform\": " << cur << ", \"lru_hit_rate_best\": " << best << ", \"min_slots_fraction\": " << alloc_min << "},\n";
            o << "  \"layers\": [\n";
            for (size_t li = 0; li < layers.size(); ++li) {
                const auto & l = layers[li];
                o << "    {\"il\": " << l.il << ", \"n_expert\": " << l.n_expert << ", \"pool\": " << l.pool << ", \"slots\": " << l.n_cached
                  << ", \"uniform_slots\": " << l.n_uniform << ", \"min_slots\": " << l.n_min
                  << ", \"best_slots\": " << split[li] << ", \"expert_bytes\": " << expert_bytes(l)
                  << ", \"selected\": " << l.st_access << ", \"cached\": " << l.st_hits << ", \"overflow_window\": " << l.st_window;
                o << ",\n     \"stack_distance\": [";
                for (size_t d = 0; d < l.sd_hist.size(); ++d) {
                    o << (d ? "," : "") << l.sd_hist[d];
                }
                o << "],\n     \"picks\": [";
                for (size_t x = 0; x < l.picks.size(); ++x) {
                    o << (x ? "," : "") << l.picks[x];
                }
                o << "]}" << (li + 1 < layers.size() ? "," : "") << "\n";
            }
            o << "  ]\n}\n";
        }
        if (rename(tmp.c_str(), stats_path.c_str()) != 0) {
            LLAMA_LOG_WARN("moe_stream: failed to write %s: %s\n", stats_path.c_str(), strerror(errno));
        }
    }

    void end_graph(bool success) {
        if (ahead_t) {
            ggml_backend_sched_synchronize(ahead_sched); // the copies out of the buffer are done
            ahead_free();
        }
        graph_end_us = ggml_time_us();
        graphs_running.fetch_sub(1);
        // a failed or aborted graph: its reads are finished, so that the next graph starts from a clean state
        if (!success) {
            drain_prefetch(true);
            wait_pf_pending();
            if (pend_li >= 0) {
                if (!wait(pend_wg)) {
                    GGML_ABORT("moe_stream: the expert reads of an aborted graph failed");
                }
                pend_li = -1;
            }
            if (hot_observer) {
                hot_observer->abort_batch();
            }
            graph_cached = false;
            return;
        }
        // the prefetches of layers that the graph did not compute (e.g. the last layer of a batch without outputs)
        if (graph_cached) {
            drain_prefetch(false);
        }
        if (mon_graph && mon->on(LLAMA_MONITOR_TOPIC_TIMELINE) && (graph_cached || t_first >= 0.0)) {
            size_t vain;
            {
                std::lock_guard<std::mutex> lk(mtx);
                vain = bytes_vain;
            }
            const int64_t dur = graph_end_us - mon_t0;
            mon->emit(LLAMA_MONITOR_EV_MOE_GRAPH, mon_cpu_layers >= mon_gpu_layers ? 0 : 1, mon_t0, dur, (int32_t) n_tokens,
                    mon_cpu_layers, mon_gpu_layers, 0, (int64_t) mon_used, (int64_t) mon_demand, (int64_t) (mon_wasted + vain));
            mon->emit(LLAMA_MONITOR_EV_MOE_UPLOAD, 0, mon_t0, dur, n_misses, pf_need, pf_done + pf_queue, (int32_t) (bytes_up_hot >> 10),
                    (int64_t) bytes_up_slot, (int64_t) bytes_up_res, mon_stall_us + (int64_t) (t_stalled*1e6));
        }

        if (graph_cached && !last_streamed) {
            gadvance((double) n_tokens/n_seqs_unq);
            cpu_tokens   += n_tokens;
            cpu_batches  += 1;
            state_tokens += n_tokens;
            if (trace) {
                fflush(trace);
            }
            if (hot_observer) {
                hot_observer->end_batch(n_tokens, stats_interval);
            }
            if (cpu_tokens >= stats_interval && cpu_access > 0) {
                last.cpu_tokens  = cpu_tokens;
                last.cpu_batches = cpu_batches;
                last.cpu_access  = cpu_access;
                last.cpu_hits    = cpu_hits;
                last.cpu_window  = cpu_window;
                last.cpu_bytes   = cpu_bytes;
                last.cpu_t_read  = cpu_t_read;
                last.cpu_t_policy = cpu_t_policy;
                for (int i = 0; i < 2; ++i) {
                    last.cpu_pred_used[i]    = cpu_pred_used[i];
                    last.cpu_pred_evicted[i] = cpu_pred_evicted[i];
                }
                add_cpu(tot, last);

                std::string spread;
                if (pool_min >= 0.0) {
                    // how far the layers of the shared pools moved from their uniform share
                    int64_t lo = INT64_MAX, hi = 0;
                    for (const auto & l : layers) {
                        if (shared(l) && l.n_uniform > 0) {
                            lo = std::min<int64_t>(lo, 100*l.n_cached/l.n_uniform);
                            hi = std::max<int64_t>(hi, 100*l.n_cached/l.n_uniform);
                        }
                    }
                    if (lo <= hi) {
                        spread = ", layers at " + std::to_string(lo) + "-" + std::to_string(hi) + "% of their share";
                    }
                }
                const size_t rd = bytes_read   - rep_read;
                const size_t dr = bytes_direct - rep_direct;
                rep_read   = bytes_read;
                rep_direct = bytes_direct;
                LLAMA_LOG_INFO("moe_stream: decode: %" PRId64 " tokens, %.1f%% hits, %.2f misses/token, read %.2f GiB (%.0f%% in place), %s %.1f s, cache policy %.2f ms/token%s\n",
                        cpu_tokens, 100.0*cpu_hits/cpu_access, (double) (cpu_access - cpu_hits)/std::max<int64_t>(cpu_tokens, 1),
                        cpu_bytes/GiB, 100.0*dr/std::max<size_t>(rd, 1), overlap_mode ? "waited" : "read time", cpu_t_read,
                        1e3*cpu_t_policy/std::max<int64_t>(cpu_tokens, 1), spread.c_str());

                if (prof && cpu_batches > 0) {
                    const double nb      = (double) cpu_batches;
                    const double cpu     = prof_cpu/nb;
                    const double between = prof_between/nb;
                    const double outside = prof_n_outside > 0 ? prof_outside/prof_n_outside : 0.0;
                    const double total   = cpu + between + outside;
                    const double waited  = cpu_t_read/nb;
                    const double compute = std::max(cpu - waited, 1e-9);
                    LLAMA_LOG_INFO("moe_stream: profile: %.1f ms/batch = %.1f expert matmuls on the CPU (%.1f of them waiting for reads,"
                            " the rest reading %.1f GB/s of expert weights) + %.1f between the layers (GPU, transfers) + %.1f before the first"
                            " and after the last MoE layer (incl. sampling)\n",
                            1e3*total, 1e3*cpu, 1e3*waited, prof_bytes/nb/compute/1e9, 1e3*between, 1e3*outside);
                    for (int d = 0; d < (second_on ? 2 : 1); ++d) {
                        double busy;
                        size_t bytes;
                        {
                            std::lock_guard<std::mutex> lk(mtx);
                            auto & dr = drives[d];
                            const double now = dr.busy + (dr.active > 0 ? t_now() - dr.t0 : 0.0);
                            busy  = std::max(now - dr.rep_busy, 1e-9);
                            bytes = dr.bytes - dr.rep_bytes;
                            dr.rep_busy  = now;
                            dr.rep_bytes = dr.bytes;
                        }
                        LLAMA_LOG_INFO("moe_stream: profile: the %sSSD was reading %.0f%% of the time, at %.2f GB/s while reading (%.2f GB/s on average)\n",
                                d == 0 ? "" : "second ", 100.0*std::min(busy/(nb*total), 1.0), bytes/busy/1e9, bytes/(nb*total)/1e9);
                    }
                    prof_graph_w0 -= prof_cpu + prof_between; // keeps the work of the current graph
                    prof_outside = prof_cpu = prof_between = prof_bytes = 0.0;
                    prof_n_outside = 0;
                }

                if (pf_k > 0) {
                    const int64_t misses = cpu_access - cpu_hits;
                    LLAMA_LOG_INFO("moe_stream: prefetch: %.2f experts/token, %.0f%% used (%.0f%% of them in time), %.0f%% cancelled, %.0f%% read in vain,"
                            " %.0f%% of the misses avoided, prediction recall %.0f%%, %.2f/token without a slot\n",
                            (double) pf_issued/std::max<int64_t>(cpu_tokens, 1),
                            100.0*pf_used/std::max<int64_t>(pf_issued, 1), 100.0*pf_ready/std::max<int64_t>(pf_used, 1),
                            100.0*pf_cancelled/std::max<int64_t>(pf_issued, 1), 100.0*pf_wasted/std::max<int64_t>(pf_issued, 1),
                            100.0*pf_used/std::max<int64_t>(pf_used + misses, 1), 100.0*pf_pred_sel/std::max<int64_t>(pf_sel, 1),
                            (double) pf_noroom/std::max<int64_t>(cpu_tokens, 1));
                    pf_issued = pf_used = pf_ready = pf_cancelled = pf_wasted = pf_noroom = pf_pred_sel = pf_sel = 0;
                }

                cpu_pred_used[0] = cpu_pred_used[1] = 0;
                cpu_pred_evicted[0] = cpu_pred_evicted[1] = 0;
                cpu_tokens  = 0;
                cpu_batches = 0;
                cpu_access  = 0;
                cpu_hits    = 0;
                cpu_window  = 0;
                cpu_bytes   = 0;
                cpu_t_read  = 0.0;
                cpu_t_policy = 0.0;

                write_stats();
            }
            if (state_dirty && state_tokens >= STATE_SAVE_TOKENS) {
                save_state();
            }
        }

        if (t_first < 0.0) {
            return; // no experts were streamed
        }

        const double t    = std::max(t_now() - t_first, 1e-6);
        const size_t read = bytes_read - bytes_read_start;
        size_t vain;
        {
            std::lock_guard<std::mutex> lk(mtx);
            vain = bytes_vain;
        }

        for (totals * a : { &tot, &agg }) {
            a->gpu_graphs++;
            a->gpu_tokens   += n_tokens;
            a->gpu_time     += t;
            a->gpu_stalled  += t_stalled;
            a->gpu_read     += read;
            a->gpu_up_slot  += bytes_up_slot;
            a->gpu_up_res   += bytes_up_res;
            a->gpu_up_hot   += bytes_up_hot;
            a->gpu_up_ahead += bytes_up_ahead;
            a->gpu_pf_need  += pf_need;
            a->gpu_pf_done  += pf_done;
            a->gpu_pf_queue += pf_queue;
            a->gpu_misses   += n_misses;
            a->gpu_wasted   += n_wasted;
            a->gpu_noids    += n_noids;
            a->gpu_vain     += vain;
            a->gpu_fc_sel   += fc_sel;
            a->gpu_fc_pred  += fc_pred;
            a->gpu_fc_tp    += fc_tp;
        }

        t_first = -1.0;

        // one line per prompt: after its last ubatch
        if (!expect_more) {
            log_gpu();
        }
    }

    void log_gpu() {
        if (agg.gpu_graphs == 0) {
            return;
        }
        const double t = std::max(agg.gpu_time, 1e-6);
        LLAMA_LOG_INFO("moe_stream: prompt: %" PRId64 " tokens in %" PRId64 " ubatches, %.1f s (%.1f t/s), read %.2f GiB (%.2f GiB/s, %.2f GiB of it for experts not selected), stalled %.1f s,"
                " read ahead %.0f%% (+%.0f%% in progress)%s%s\n",
                agg.gpu_tokens, agg.gpu_graphs, t, agg.gpu_tokens/t, agg.gpu_read/GiB, agg.gpu_read/GiB/t, agg.gpu_vain/GiB, agg.gpu_stalled,
                100.0*agg.gpu_pf_done/std::max<int64_t>(agg.gpu_pf_need, 1), 100.0*agg.gpu_pf_queue/std::max<int64_t>(agg.gpu_pf_need, 1),
                agg.gpu_misses + agg.gpu_wasted > 0 ? (", " + std::to_string(agg.gpu_misses) + " misses, " + std::to_string(agg.gpu_wasted) + " wasted").c_str() : "",
                agg.gpu_up_hot > 0 ? format(", %.2f of %.2f GiB of experts copied from the GPU tier", agg.gpu_up_hot/GiB,
                    (agg.gpu_up_slot + agg.gpu_up_res + agg.gpu_up_hot)/GiB).c_str() : "");
        if (agg.gpu_up_ahead > 0) {
            LLAMA_LOG_INFO("moe_stream: prompt: %.2f of %.2f GiB of experts uploaded while the GPU computed\n", agg.gpu_up_ahead/GiB,
                    (agg.gpu_up_slot + agg.gpu_up_res + agg.gpu_up_hot + agg.gpu_up_ahead)/GiB);
        }
        if (agg.gpu_noids > 0) {
            LLAMA_LOG_WARN("moe_stream: prompt: %" PRId64 " expert tensors were read without the selection of the router (all their experts that are not cached)\n",
                    agg.gpu_noids);
        }
        if (agg.gpu_fc_sel > 0 || agg.gpu_fc_pred > 0) {
            LLAMA_LOG_INFO("moe_stream: prompt: forecast: %.0f%% of the selected experts that were not cached predicted, %.0f%% of the predicted ones selected\n",
                    100.0*agg.gpu_fc_tp/std::max<int64_t>(agg.gpu_fc_sel, 1), 100.0*agg.gpu_fc_tp/std::max<int64_t>(agg.gpu_fc_pred, 1));
        }
        agg = totals();
    }
#endif // __linux__
};

llama_moe_stream::llama_moe_stream(const llama_model & model, const std::vector<ggml_backend_t> & backends, const llama_moe_stream_params & params)
    : pimpl(std::make_unique<impl>(model, backends, params)) {}

size_t llama_moe_stream::ram_available() {
    return impl::ram_available();
}

llama_moe_stream::~llama_moe_stream() = default;

bool llama_moe_stream::active() const {
    return pimpl->is_active;
}

void llama_moe_stream::set_monitor(llama_monitor * mon) {
#ifdef __linux__
    pimpl->mon = mon;
#else
    GGML_UNUSED(mon);
#endif
}

bool llama_moe_stream::layer_slots(int il, int & n_expert, int & n_cached) const {
#ifdef __linux__
    if (!active() || il < 0 || il >= (int) pimpl->layer_of_il.size() || pimpl->layer_of_il[il] < 0) {
        return false;
    }
    const auto & l = pimpl->layers[pimpl->layer_of_il[il]];
    n_expert = (int) l.n_expert;
    n_cached = (int) l.n_cached;
    return true;
#else
    GGML_UNUSED(il);
    GGML_UNUSED(n_expert);
    GGML_UNUSED(n_cached);
    return false;
#endif
}

bool llama_moe_stream::cached(int il, int e) const {
#ifdef __linux__
    if (!active() || il < 0 || il >= (int) pimpl->layer_of_il.size() || pimpl->layer_of_il[il] < 0) {
        return false;
    }
    const auto & l = pimpl->layers[pimpl->layer_of_il[il]];
    return e >= 0 && e < l.n_expert && l.slot_of[e] >= 0;
#else
    GGML_UNUSED(il);
    GGML_UNUSED(e);
    return false;
#endif
}

void llama_moe_stream::save_state() {
#ifdef __linux__
    if (active() && pimpl->state_dirty) {
        pimpl->save_state();
    }
#endif
}

std::vector<double> llama_moe_stream::usage(int il) const {
    std::vector<double> res;
#ifdef __linux__
    if (!active() || il < 0 || il >= (int) pimpl->layer_of_il.size() || pimpl->layer_of_il[il] < 0) {
        return res;
    }
    const auto & l = pimpl->layers[pimpl->layer_of_il[il]];
    const bool generation = pimpl->gclock >= 64;
    const double w = generation ? pimpl->gweight() : pimpl->weight();
    const auto & score = generation ? l.score : l.rscore;
    res.resize(l.n_expert);
    for (int64_t e = 0; e < l.n_expert; ++e) {
        res[e] = std::isfinite(score[e]) ? score[e]/w : 0.0;
    }
#else
    GGML_UNUSED(il);
#endif
    return res;
}

std::vector<const ggml_tensor *> llama_moe_stream::layer_tensors(int il) const {
    std::vector<const ggml_tensor *> res;
#ifdef __linux__
    if (!active() || il < 0 || il >= (int) pimpl->layer_of_il.size() || pimpl->layer_of_il[il] < 0) {
        return res;
    }
    for (int idx : pimpl->layers[pimpl->layer_of_il[il]].tensors) {
        const auto & t = pimpl->tensors[idx];
        if (!t.bank) {
            return {}; // no RAM cache
        }
        res.push_back(t.t);
    }
    std::sort(res.begin(), res.end(), [](const ggml_tensor * a, const ggml_tensor * b) { return strcmp(a->name, b->name) < 0; });
#else
    GGML_UNUSED(il);
#endif
    return res;
}

void llama_moe_stream::set_hot_observer(llama_moe_hot * observer) {
    pimpl->hot_observer = observer;
    hot_changed();
}

void llama_moe_stream::set_hot_source(llama_moe_hot * tier) {
    pimpl->hot_source = tier;
}

llama_moe_hot * llama_moe_stream::get_hot_observer() const {
    return pimpl->hot_observer;
}

bool llama_moe_stream::cpu_batch(int64_t tokens) const {
#ifdef __linux__
    return active() && !pimpl->layers.empty() && std::all_of(pimpl->layers.begin(), pimpl->layers.end(),
            [&](const auto & l) { return pimpl->cpu_path(l.il, tokens); });
#else
    GGML_UNUSED(tokens);
    return false;
#endif
}

int64_t llama_moe_stream::cpu_batch_max(int64_t hot_max) const {
#ifdef __linux__
    if (!active() || pimpl->layers.empty()) {
        return 0;
    }
    int64_t n = INT64_MAX;
    for (const auto & l : pimpl->layers) {
        // cpu_path() takes from 1 to cpu_limit() tokens, if all the tensors of the layer have a bank
        n = std::min(n, pimpl->cpu_path(l.il, 1) ? pimpl->cpu_limit(l, hot_max) : 0);
    }
    return n;
#else
    GGML_UNUSED(hot_max);
    return 0;
#endif
}

int64_t llama_moe_stream::get_hot_cpu_max() const {
    return pimpl->hot_cpu_max;
}

bool llama_moe_stream::set_hot_cpu_max(int64_t tokens) {
    if (pimpl->hot_cpu_max == tokens) {
        return false;
    }
    pimpl->hot_cpu_max = tokens;
    return true;
}

size_t llama_moe_stream::shrink_cache(size_t bytes) {
#ifdef __linux__
    return pimpl->shrink_cache(bytes);
#else
    GGML_UNUSED(bytes);
    return 0;
#endif
}

size_t llama_moe_stream::grow_cache() {
#ifdef __linux__
    return pimpl->grow_cache();
#else
    return 0;
#endif
}

size_t llama_moe_stream::fill_free(size_t bytes) {
#ifdef __linux__
    return pimpl->fill_free(bytes);
#else
    GGML_UNUSED(bytes);
    return 0;
#endif
}

bool llama_moe_stream::refilling() const {
#ifdef __linux__
    return pimpl->refilling();
#else
    return false;
#endif
}

void llama_moe_stream::hot_changed() {
    // the eviction keys of the pools depend on the tier
    for (auto & p : pimpl->pools) {
        p.order_valid = false;
    }
}

void llama_moe_stream::hot_changed(int il, int expert) {
#ifdef __linux__
    auto & m = *pimpl;
    if (il < 0 || il >= (int) m.layer_of_il.size() || m.layer_of_il[il] < 0) {
        return;
    }
    const auto & l = m.layers[m.layer_of_il[il]];
    if (expert >= 0 && expert < l.n_expert && l.slot_of[expert] >= 0) {
        m.rekey(m.pools[l.pool], l.slot_of[expert]);
    }
#else
    GGML_UNUSED(il);
    GGML_UNUSED(expert);
#endif
}

bool llama_moe_stream::hold_expert(int il, int expert, std::vector<expert_part> & parts, hold_t & hold) {
#ifdef __linux__
    auto & m = *pimpl;
    parts.clear();
    if (il < 0 || il >= (int) m.layer_of_il.size() || m.layer_of_il[il] < 0) {
        return false;
    }
    const auto & l = m.layers[m.layer_of_il[il]];
    if (expert < 0 || expert >= l.n_expert || l.slot_of[expert] < 0) {
        return false;
    }
    const int32_t s = l.slot_of[expert];
    auto & p = m.pools[l.pool];
    if (p.busy[s] || p.pf[s] || m.held(p, s)) {
        return false;
    }
    for (int idx : l.tensors) {
        const auto & t = m.tensors[idx];
        parts.push_back({ t.t, t.bank_data + s*t.expert_size, t.expert_size });
    }
    m.holds[l.pool][s].store(1, std::memory_order_release);
    m.n_held++;
    hold.pool = l.pool;
    hold.slot = s;
    return true;
#else
    GGML_UNUSED(il);
    GGML_UNUSED(expert);
    GGML_UNUSED(parts);
    GGML_UNUSED(hold);
    return false;
#endif
}

void llama_moe_stream::release_hold(hold_t & hold) {
#ifdef __linux__
    if (hold.pool >= 0) {
        pimpl->holds[hold.pool][hold.slot].store(0, std::memory_order_release);
        pimpl->n_held--;
        hold = {};
    }
#else
    GGML_UNUSED(hold);
#endif
}

bool llama_moe_stream::reserve_ram(int il, int expert, std::vector<expert_part> & parts, hold_t & hold) {
#ifdef __linux__
    auto & m = *pimpl;
    parts.clear();
    if (il < 0 || il >= (int) m.layer_of_il.size() || m.layer_of_il[il] < 0) {
        return false;
    }
    const int li = m.layer_of_il[il];
    const auto & l = m.layers[li];
    if (expert < 0 || expert >= l.n_expert || l.slot_of[expert] >= 0) {
        return false;
    }
    const int32_t s = m.reserve_ram(li, expert);
    if (s < 0) {
        return false;
    }
    for (int idx : l.tensors) {
        const auto & t = m.tensors[idx];
        parts.push_back({ t.t, t.bank_data + s*t.expert_size, t.expert_size });
    }
    m.holds[l.pool][s].store(1, std::memory_order_release);
    m.n_held++;
    hold.pool = l.pool;
    hold.slot = s;
    return true;
#else
    GGML_UNUSED(il);
    GGML_UNUSED(expert);
    GGML_UNUSED(parts);
    GGML_UNUSED(hold);
    return false;
#endif
}

void llama_moe_stream::commit_ram(int il, int expert, hold_t & hold) {
#ifdef __linux__
    auto & m = *pimpl;
    const int li = m.layer_of_il.at(il);
    auto & l = m.layers[li];
    auto & p = m.pools[l.pool];
    GGML_ASSERT(hold.pool == l.pool && p.slot_layer[hold.slot] == li && p.slot_expert[hold.slot] == expert && l.slot_of[expert] < 0);
    l.slot_of[expert] = hold.slot;
    p.order_valid = false;
    release_hold(hold);
#else
    GGML_UNUSED(il);
    GGML_UNUSED(expert);
    GGML_UNUSED(hold);
#endif
}

bool llama_moe_stream::read_expert(int il, int expert, std::vector<uint8_t> & buf, std::vector<expert_part> & parts) {
#ifdef __linux__
    auto & m = *pimpl;
    parts.clear();
    if (il < 0 || il >= (int) m.layer_of_il.size() || m.layer_of_il[il] < 0) {
        return false;
    }
    const auto & l = m.layers[m.layer_of_il[il]];
    if (expert < 0 || expert >= l.n_expert) {
        return false;
    }
    buf.resize(m.expert_bytes(l));
    impl::wait_group wg;
    {
        std::lock_guard<std::mutex> lk(m.mtx);
        size_t off = 0;
        for (int idx : l.tensors) {
            const auto & t = m.tensors[idx];
            const size_t beg = t.file_offs + expert*t.expert_size;
            const size_t end = beg + t.expert_size;
            for (size_t o = beg; o < end; ) {
                impl::job j;
                const size_t e = m.read_end(t.file, o, end, j.second);
                j.file    = t.file;
                j.offs    = o;
                j.len     = e - o;
                j.dst     = buf.data() + off + (o - beg);
                j.wg      = &wg;
                j.aligned = false;
                m.queues[j.second].bg_jobs.push_back(j);
                wg.pending++;
                o = e;
            }
            parts.push_back({ t.t, buf.data() + off, t.expert_size });
            off += t.expert_size;
        }
        m.cv_jobs.notify_all();
    }
    return m.wait(wg);
#else
    GGML_UNUSED(il);
    GGML_UNUSED(expert);
    GGML_UNUSED(buf);
    GGML_UNUSED(parts);
    return false;
#endif
}

bool llama_moe_stream::overlap() const {
    return pimpl->is_active && pimpl->overlap_mode;
}

ggml_tensor * llama_moe_stream::build_profile_mark(ggml_context * ctx, ggml_tensor * cur, int il) const {
#ifdef __linux__
    return pimpl->is_active ? pimpl->build_profile_mark(ctx, cur, il) : nullptr;
#else
    GGML_UNUSED(ctx);
    GGML_UNUSED(cur);
    GGML_UNUSED(il);
    return nullptr;
#endif
}

bool llama_moe_stream::forecast_info(int il, int64_t n_tokens, llama_moe_stream_prefetch & out, int64_t next_n_tokens) const {
#ifdef __linux__
    return pimpl->is_active && pimpl->forecast_info(il, n_tokens, out, next_n_tokens);
#else
    GGML_UNUSED(il);
    GGML_UNUSED(n_tokens);
    GGML_UNUSED(out);
    GGML_UNUSED(next_n_tokens);
    return false;
#endif
}

ggml_tensor * llama_moe_stream::build_forecast(ggml_context * ctx, ggml_tensor * ids, int il) const {
#ifdef __linux__
    return pimpl->is_active ? pimpl->build_forecast(ctx, ids, il) : nullptr;
#else
    GGML_UNUSED(ctx);
    GGML_UNUSED(ids);
    GGML_UNUSED(il);
    return nullptr;
#endif
}

bool llama_moe_stream::prefetch_info(int il, int64_t n_tokens, llama_moe_stream_prefetch & out, int64_t next_n_tokens) const {
#ifdef __linux__
    return pimpl->is_active && pimpl->prefetch_info(il, n_tokens, out, next_n_tokens);
#else
    GGML_UNUSED(il);
    GGML_UNUSED(n_tokens);
    GGML_UNUSED(out);
    GGML_UNUSED(next_n_tokens);
    return false;
#endif
}

ggml_tensor * llama_moe_stream::build_prefetch(ggml_context * ctx, ggml_tensor * ids, ggml_tensor * scores, ggml_tensor * after, int il, int ahead) const {
#ifdef __linux__
    return pimpl->is_active ? pimpl->build_prefetch(ctx, ids, scores, after, il, ahead) : nullptr;
#else
    GGML_UNUSED(ctx);
    GGML_UNUSED(ids);
    GGML_UNUSED(after);
    GGML_UNUSED(il);
    return nullptr;
#endif
}

bool llama_moe_stream::overlap_down() const {
    return pimpl->is_active && pimpl->overlap_mode && pimpl->overlap_down_mode;
}

void llama_moe_stream::observe_hot(int il, const ggml_tensor * ids, bool prompt) {
#ifdef __linux__
    auto & m = *pimpl;
    if (m.is_active && il >= 0 && il < (int) m.layer_of_il.size() && m.layer_of_il[il] >= 0) {
        m.observe(m.layer_of_il[il], ids, prompt);
    }
#else
    GGML_UNUSED(il);
    GGML_UNUSED(ids);
    GGML_UNUSED(prompt);
#endif
}

bool llama_moe_stream::cpu_path(int il, int64_t n_tokens) const {
#ifdef __linux__
    return pimpl->is_active && pimpl->cpu_path(il, n_tokens);
#else
    GGML_UNUSED(il);
    GGML_UNUSED(n_tokens);
    return false;
#endif
}

ggml_tensor * llama_moe_stream::build_wait(ggml_context * ctx, ggml_tensor * slots, const std::vector<ggml_tensor *> & deps, int il) const {
#ifdef __linux__
    return pimpl->is_active ? pimpl->build_wait(ctx, slots, deps, il) : nullptr;
#else
    GGML_UNUSED(ctx);
    GGML_UNUSED(slots);
    GGML_UNUSED(deps);
    GGML_UNUSED(il);
    return nullptr;
#endif
}

bool llama_moe_stream::is_streamed(const ggml_tensor * src) const {
    return pimpl->is_active && pimpl->tensor_idx.count(src) > 0;
}

bool llama_moe_stream::has_residual(const ggml_tensor * w, int64_t n_tokens) const {
    return pimpl->is_active && (n_tokens >= pimpl->prefill_min || pimpl->prefill_forced) && pimpl->prefill_of.count(w) > 0;
}

void llama_moe_stream::add_residual(ggml_tensor * mm, const ggml_tensor * w) const {
    if (has_residual(w, mm->src[2]->ne[1])) {
        const auto & r = pimpl->prefill_of.at(w);
        ggml_mul_mat_id_set_residual(mm, r.t, r.bits_max, r.bits, r.factor);
    }
}

void llama_moe_stream::set_prefill_forced(bool on) {
    pimpl->prefill_forced = on && prefill_rows() > 0;
}

bool llama_moe_stream::prefill_forced() const {
    return pimpl->prefill_forced;
}

int64_t llama_moe_stream::prefill_rows() const {
    return pimpl->is_active && !pimpl->prefill_of.empty() ? pimpl->prefill_min : 0;
}

ggml_tensor * llama_moe_stream::get_bank(const ggml_tensor * w) const {
    if (!pimpl->is_active) {
        return nullptr;
    }
    auto it = pimpl->tensor_idx.find(w);
    return it == pimpl->tensor_idx.end() ? nullptr : pimpl->tensors[it->second].bank;
}

ggml_backend_t llama_moe_stream::offload_backend(const ggml_tensor * w) const {
    if (!pimpl->is_active || !pimpl->tensor_idx.count(w)) {
        return nullptr;
    }
    return pimpl->target_backend;
}

ggml_tensor * llama_moe_stream::build_slots(ggml_context * ctx, ggml_tensor * selected_experts, int il) const {
#ifdef __linux__
    return pimpl->is_active ? pimpl->build_slots(ctx, selected_experts, il) : nullptr;
#else
    GGML_UNUSED(ctx);
    GGML_UNUSED(selected_experts);
    GGML_UNUSED(il);
    return nullptr;
#endif
}

void llama_moe_stream::begin_graph(ggml_backend_sched_t sched, ggml_cgraph * gf, int64_t n_tokens, bool expect_more,
        const int8_t * pad, int64_t n_rows, int64_t n_seqs, int64_t n_seqs_unq, size_t room) {
#ifdef __linux__
    pimpl->set_pad(pad, n_rows, n_seqs);
    pimpl->n_seqs_unq = std::max<int64_t>(1, n_seqs_unq);
    pimpl->begin_graph(sched, gf, n_tokens, expect_more, room);
#else
    GGML_UNUSED(sched);
    GGML_UNUSED(gf);
    GGML_UNUSED(n_tokens);
    GGML_UNUSED(expect_more);
    GGML_UNUSED(pad);
    GGML_UNUSED(n_rows);
    GGML_UNUSED(n_seqs);
    GGML_UNUSED(n_seqs_unq);
    GGML_UNUSED(room);
#endif
}

size_t llama_moe_stream::ahead_size(int n, int64_t n_tokens) const {
#ifdef __linux__
    return pimpl->ahead_size(n, pimpl->prefill_min > 0 && (n_tokens >= pimpl->prefill_min || pimpl->prefill_forced));
#else
    GGML_UNUSED(n);
    GGML_UNUSED(n_tokens);
    return 0;
#endif
}

int llama_moe_stream::ahead_max() const {
#ifdef __linux__
    return pimpl->ahead_max;
#else
    return 0;
#endif
}

void llama_moe_stream::set_ahead_max(int n) {
#ifdef __linux__
    pimpl->ahead_max = std::clamp(n, 0, 2);
#else
    GGML_UNUSED(n);
#endif
}

int llama_moe_stream::ahead_used() const {
#ifdef __linux__
    return pimpl->ahead_used;
#else
    return 0;
#endif
}

ggml_backend_dev_t llama_moe_stream::ahead_dev() const {
    return pimpl->target_dev;
}

void llama_moe_stream::end_graph(bool success) {
#ifdef __linux__
    pimpl->end_graph(success);
#else
    GGML_UNUSED(success);
#endif
}

void llama_moe_stream::copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, const std::vector<int32_t> * counts) {
#ifdef __linux__
    pimpl->copy(backend, src, dst, counts);
#else
    GGML_UNUSED(backend);
    GGML_UNUSED(src);
    GGML_UNUSED(dst);
    GGML_UNUSED(counts);
    GGML_ABORT("not supported");
#endif
}
