#pragma once

#include "llama.h"
#include "llama-graph.h"

#include <map>
#include <memory>
#include <functional>
#include <vector>

struct llama_ubatch;

class llama_batch_allocr;

class llama_io_write_i;
class llama_io_read_i;

struct llama_memory_params {
    // kv cache
    ggml_type type_k;
    ggml_type type_v;

    // use full-size SWA cache
    bool swa_full;

    llama_context_type ctx_type;

    llama_memory_t mem_other;

    // only simulate the memory allocations
    bool no_alloc;
};

// the tensor contexts and backend buffers of a memory instance
// with no_alloc, dummy buffers are attached instead of allocating the tensor data, so the memory use can still be measured
struct llama_memory_bufs {
    explicit llama_memory_bufs(bool no_alloc) : no_alloc(no_alloc) {}

    // allocate the tensors of ctx on buft, or attach a dummy buffer if no_alloc is set
    // returns the buffer, for logging
    ggml_backend_buffer_t emplace(ggml_context_ptr ctx, ggml_backend_buffer_type_t buft, const char * name);

    // the memory used by the tensors: the buffer sizes, or the simulated sizes if no_alloc is set
    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const;

    // allocate a single ctx buffer - for the memory instances that keep their own buffer layout
    static ggml_backend_buffer_ptr alloc_buf(ggml_context * ctx, ggml_backend_buffer_type_t buft, bool no_alloc, const char * name);

    // like emplace, in a sparse buffer if the backend has these: the address range of the tensors is reserved, commit()
    // maps memory to it in chunks. every tensor starts a chunk. nothing is mapped yet
    ggml_backend_buffer_t emplace_sparse(ggml_context_ptr ctx, ggml_backend_buffer_type_t buft, const char * name);

    // the size of the chunks of such buffers, 0 if the backend has none
    static size_t sparse_chunk(ggml_backend_buffer_type_t buft);

    // map the memory of the ranges (offset, size pairs) of a sparse buffer, unmap the rest. false if out of memory
    static bool commit(ggml_backend_buffer_t buf, const std::vector<size_t> & ranges);
    // the ranges can be read, as zeros where they have no memory (takes none)
    static void read_zeros(ggml_backend_buffer_t buf, const std::vector<size_t> & ranges);
    // the memory of two ranges changes places (offset, offset, size triples, the offsets at the start of chunks), without
    // a copy and without more memory
    static void swap(ggml_backend_buffer_t buf, const std::vector<size_t> & triples);
    // the bytes of a sparse buffer that are mapped
    static size_t committed(ggml_backend_buffer_t buf);

    bool is_sparse(ggml_backend_buffer_t buf) const;

    bool empty() const { return bufs.empty(); }

    auto begin()       { return bufs.begin(); }
    auto end()         { return bufs.end();   }
    auto begin() const { return bufs.begin(); }
    auto end()   const { return bufs.end();   }

    std::vector<std::pair<ggml_context_ptr, ggml_backend_buffer_ptr>> bufs;
    std::vector<ggml_backend_buffer_t> sparse;

    const bool no_alloc;
};

// device memory by buffer type
using llama_memory_bytes = std::map<ggml_backend_buffer_type_t, size_t>;

// a cache whose streams have the device memory of their own cells only (LLAMA_KV_GROW). the streams of a ubatch are read
// up to the longest one: the shorter ones show zeros there
struct llama_memory_sparse_i {
    virtual ~llama_memory_sparse_i() = default;

    // the cells that each stream has memory for
    virtual std::vector<uint32_t> get_stream_caps() const = 0;
    // memory for these cells of each stream, at least for those in use. false if out of memory (unchanged)
    virtual bool set_stream_caps(const std::vector<uint32_t> & caps) = 0;
    // the memory that these cells of each stream take in all
    virtual void add_stream_bytes(const std::vector<uint32_t> & caps, llama_memory_bytes & out) const = 0;
};

// the sparse caches of a memory (or of several) with the cells of each of their streams
using llama_memory_caps = std::vector<std::pair<llama_memory_sparse_i *, std::vector<uint32_t>>>;

// gives all of them these cells: first the memory that is not needed any more goes back, so that this needs no more than
// the result. false if out of memory: none of them got more than it had
bool llama_memory_set_caps(const llama_memory_caps & caps);

// the memory they take then, exactly, and now
llama_memory_bytes llama_memory_caps_bytes(const llama_memory_caps & caps);
llama_memory_bytes llama_memory_mapped_bytes(const llama_memory_caps & caps);

// some operations on a memory map the cells they need themselves (a state read, the copy of a sequence), with
// llama_memory_map(): the context that runs the operation makes room for them first (room, in this thread while the scope lives)
struct llama_memory_room_scope {
    using room_fn = std::function<void(const llama_memory_caps & caps)>;

    explicit llama_memory_room_scope(room_fn room);
    ~llama_memory_room_scope();

    llama_memory_room_scope(const llama_memory_room_scope &) = delete;
    llama_memory_room_scope & operator=(const llama_memory_room_scope &) = delete;

    room_fn room;
    llama_memory_room_scope * prev;
};

// set_stream_caps() for such an operation, false if out of memory
bool llama_memory_map(llama_memory_sparse_i & mem, const std::vector<uint32_t> & caps);

// the graphs that a model runs on its memory. most have one. the prompts of some run in two: PASS computes all of their rows,
// TAIL the rest of the model for the last ones, later and in chunks (DS4.1: its encoder and its decoder)
enum llama_graph_part {
    LLAMA_GRAPH_PART_ALL  = 0, // the whole model
    LLAMA_GRAPH_PART_PASS = 1,
    LLAMA_GRAPH_PART_TAIL = 2,
};

// what the workspaces (the compute buffers) have to hold for such a model, see llama_memory_i::get_graph_parts()
struct llama_graph_parts {
    bool     split      = false; // the prompts run as PASS and TAIL
    uint32_t n_all_max  = 0;     // the most rows of a ubatch of ALL, 0: any
    uint32_t n_tail_max = 0;     // the most rows per sequence of a chunk of TAIL, 0: the model has no such part
    uint32_t n_tail_due = 0;     // the most rows of a sequence that wait for TAIL now
    uint32_t n_short    = 0;     // a ubatch of up to this many rows per sequence runs in another graph than a larger one and can
                                 // need more memory, 0: there is no such graph
};

enum llama_memory_status {
    LLAMA_MEMORY_STATUS_SUCCESS = 0,
    LLAMA_MEMORY_STATUS_NO_UPDATE,
    LLAMA_MEMORY_STATUS_FAILED_PREPARE,
    LLAMA_MEMORY_STATUS_FAILED_COMPUTE,
};

// helper function for combining the status of two memory contexts
// useful for implementing hybrid memory types (e.g. iSWA)
llama_memory_status llama_memory_status_combine(llama_memory_status s0, llama_memory_status s1);

// helper function for checking if a memory status indicates a failure
bool llama_memory_status_is_fail(llama_memory_status status);

// the interface for managing the memory context during batch processing
// this interface is implemented per memory type. see:
//   - llama_kv_cache_context
//   - llama_kv_cache_iswa_context
//   ...
//
// the only method that should mutate the memory and the memory context is llama_memory_i::apply()
struct llama_memory_context_i {
    virtual ~llama_memory_context_i() = default;

    // consume the current ubatch from the context and proceed to the next one
    // return false if we are done
    virtual bool next() = 0;

    // apply the memory state for the current ubatch to the memory object
    // return false on failure
    virtual bool apply() = 0;

    // get the current ubatch
    virtual const llama_ubatch & get_ubatch() const = 0;

    // get the status of the memory context - used for error handling and checking if any updates would be applied
    virtual llama_memory_status get_status() const = 0;
};

using llama_memory_context_ptr = std::unique_ptr<llama_memory_context_i>;

// general concept of LLM memory
// the KV cache is a type of LLM memory, but there can be other types
struct llama_memory_i {
    // this callback is used to filter out layers that should not be included in the cache
    using layer_filter_cb = std::function<bool(int32_t il)>;

    // this callback is used to specify which layers should reuse memory from other layers
    // return negative value to indicate that the layer il should not reuse memory
    using layer_reuse_cb = std::function<int32_t(int32_t il)>;

    using layer_share_cb = std::function<int32_t(int32_t il)>;

    virtual ~llama_memory_i() = default;

    // split the input batch into a set of ubatches and verify that they can fit into the cache
    // return a context object containing the ubatches and memory state required to process them
    // check the llama_memory_context_i::get_status() for the result
    // embd_all: keep all the tokens of a sequence in one ubatch (all tokens are output, or the attention is non-causal)
    virtual llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) = 0;

    // simulate full cache, used for allocating worst-case compute buffers
    virtual llama_memory_context_ptr init_full() = 0;

    // prepare for any pending memory updates, such as shifts, copies, etc.
    // status == LLAMA_MEMORY_STATUS_NO_UPDATE if there is nothing to update
    virtual llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) = 0;

    // getters
    virtual bool get_can_shift() const = 0;

    //
    // what the planning of prompts has to know about a model (llama-context-workspace.cpp, the server's prefill planner). the
    // defaults: one graph, no padding, a prompt adds a cell per row
    //

    virtual llama_graph_parts get_graph_parts(const llama_cparams & cparams) const { GGML_UNUSED(cparams); return {}; }
    // init_full() for the graphs of one part
    virtual llama_memory_context_ptr init_full_part(llama_graph_part part) { GGML_UNUSED(part); return init_full(); }
    // whether prompts of different lengths run in one ubatch, the shorter ones padded (llama_batch_allocr::split_equal_pad)
    virtual bool pads_prompts() const { return false; }
    // the sequence holds the cells up to this position and computes some of them again, without new cells (-1: it does not)
    virtual llama_pos seq_replay_max(llama_seq_id seq_id) const { GGML_UNUSED(seq_id); return -1; }

    // sparse memory (LLAMA_KV_GROW): each sequence has the device memory of its own cells only

    // the caches of this memory and the cells of their streams that hold seq_caps[s] cells of each sequence s (at least
    // those in use). what a kind of memory has to say about it: set_caps() and the planner's budget follow from it
    virtual void split_caps(const std::vector<uint32_t> & seq_caps, llama_memory_caps & out) const {
        GGML_UNUSED(seq_caps);
        GGML_UNUSED(out);
    }
    // map the cells [0, seq_caps[s]) of each sequence, at least its cells in use, and unmap the others. false if out of
    // memory (no sequence has more than before). sequences that share a stream get the most of them
    bool set_caps(const std::vector<uint32_t> & seq_caps);
    // the same cells for every sequence
    bool set_cap(uint32_t n_cells);

    // the cells mapped (of all streams), 0 = not sparse
    virtual bool     is_sparse() const { return get_cap() > 0; }
    virtual uint32_t get_cap() const { return 0; }
    // max mapped cells of any single stream (equals get_cap() when single-stream)
    virtual uint32_t get_max_stream_cap() const { return get_cap(); }
    // whether this memory would map its cells in steps with LLAMA_KV_GROW (also when it was not allocated so)
    virtual bool get_can_cap() const { return false; }
    virtual uint32_t get_seq_cap(llama_seq_id seq_id) const { GGML_UNUSED(seq_id); return get_cap(); }
    virtual uint32_t get_seq_cells_end(llama_seq_id seq_id) const { GGML_UNUSED(seq_id); return get_cells_end(); }
    // one past the last cell in use
    virtual uint32_t get_cells_end() const { return 0; }

    //
    // ops
    //

    // if data == true, the data buffers will also be cleared together with the metadata
    virtual void clear(bool data) = 0;

    virtual bool seq_rm  (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1) = 0;
    virtual void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) = 0;
    virtual void seq_keep(llama_seq_id seq_id) = 0;
    virtual void seq_add (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, llama_pos shift) = 0;
    virtual void seq_div (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, int d) = 0;

    virtual llama_pos seq_pos_min(llama_seq_id seq_id) const = 0;
    virtual llama_pos seq_pos_max(llama_seq_id seq_id) const = 0;

    // memories with a stream (buffer) per sequence: the stream that holds seq_id, -1 if the sequences share one
    virtual int32_t seq_stream(llama_seq_id seq_id) const { GGML_UNUSED(seq_id); return -1; }
    // exchange the streams of two sequences: each one keeps its contents, which move to the stream of the other.
    // a ubatch of several sequences needs them in consecutive streams (in the order of their ids)
    virtual void seq_stream_swap(llama_seq_id seq_id_a, llama_seq_id seq_id_b) { GGML_UNUSED(seq_id_a); GGML_UNUSED(seq_id_b); }

    virtual std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const = 0;

    //
    // state write/read
    //

    virtual void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const = 0;
    virtual void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) = 0;

    // see llama_memory_seq_state_end
    virtual bool set_state_end(llama_seq_id seq_id, llama_pos p1) { GGML_UNUSED(seq_id); GGML_UNUSED(p1); return false; }
};

using llama_memory_ptr = std::unique_ptr<llama_memory_i>;

// the number of cells of a sequence that the graphs reserved with init_full() plan for, instead of the full cache
// (ubatch_auto), 0 = the full cache. the KV caches whose graphs attend to the used cells only respect it, set for the
// current thread while the scope lives
uint32_t llama_memory_reserve_n_cells();

// the KV caches created while the scope lives allocate sparse buffers (LLAMA_KV_GROW), unmapped until set_cap()
bool llama_memory_sparse();

struct llama_memory_sparse_scope {
    explicit llama_memory_sparse_scope(bool sparse);
    ~llama_memory_sparse_scope();

    llama_memory_sparse_scope(const llama_memory_sparse_scope &) = delete;
    llama_memory_sparse_scope & operator=(const llama_memory_sparse_scope &) = delete;

    bool prev;
};

// the streams that the graphs reserved with init_full() view, from the first one (0 = all): a prompt of one sequence in
// a memory with a stream per sequence (workspace switching reserves the prompt graphs for one sequence)
uint32_t llama_memory_reserve_n_streams();

struct llama_memory_reserve_streams_scope {
    explicit llama_memory_reserve_streams_scope(uint32_t n_streams);
    ~llama_memory_reserve_streams_scope();

    llama_memory_reserve_streams_scope(const llama_memory_reserve_streams_scope &) = delete;
    llama_memory_reserve_streams_scope & operator=(const llama_memory_reserve_streams_scope &) = delete;

    uint32_t prev;
};

struct llama_memory_reserve_scope {
    explicit llama_memory_reserve_scope(uint32_t n_cells);
    ~llama_memory_reserve_scope();

    llama_memory_reserve_scope(const llama_memory_reserve_scope &) = delete;
    llama_memory_reserve_scope & operator=(const llama_memory_reserve_scope &) = delete;

    uint32_t prev;
};
