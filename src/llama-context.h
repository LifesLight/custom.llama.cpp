#pragma once

#include "llama.h"
#include "llama-ext.h"
#include "llama-cparams.h"
#include "llama-monitor.h"
#include "llama-graph.h"
#include "llama-adapter.h"
#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-moe-cache.h"
#include "llama-moe-stream.h"
#include "llama-moe-hot.h"

#include "ggml-cpp.h"
#include "ggml-opt.h"

#include <array>
#include <map>
#include <tuple>
#include <vector>

struct llama_model;
class llama_batch_allocr;
class llama_kv_cache_dsv4;
class llama_moe_cache;

class llama_io_read_i;
class llama_io_write_i;

// "memory" as in abstract memory for the context
struct llama_memory_i;
struct llama_memory_context_i;

// stores copy of the memory in device buffer. used for fast state save/load
struct llama_memory_buffer {
    int n_tensors = 0;
    size_t total_size = 0;

    ggml_backend_buffer_ptr buf;

    ggml_context_ptr ctx;

    std::vector<ggml_tensor *> org;
    std::vector<ggml_tensor *> cpy;
};

using llama_memory_buffers = std::map<ggml_backend_buffer_type_t, llama_memory_buffer>;

struct llama_context {
    // init scheduler and compute buffers, reserve worst-case graphs
    llama_context(
            const llama_model & model,
                  llama_context_params params);

    ~llama_context();

    // reserve a new backend scheduler (if needed)
    // for example, when:
    //   - changing loras
    //   - changing samplers
    //   - changing attention type
    //   - etc.
    void sched_reserve();

    void synchronize();

    // free the GPU expert tier, rebuilt by the next small batch
    void moe_hot_release();
    void workspace_shrink();
    void prompt_workspace_release();
    bool device_room(ggml_backend_dev_t dev, size_t bytes);
    // the decode workspace drops the tokens it grew to for short batches (llama_short_workspace_release)
    void short_workspace_release();
    size_t moe_stream_shrink(size_t bytes);
    size_t moe_stream_grow();
    size_t moe_stream_fill(size_t bytes);
    bool moe_hot_is_enabled() const { return moe_hot_enabled; }
    bool moe_hot_is_warming() const;
    size_t moe_hot_bytes() const;
    uint32_t n_reserves() const { return n_sched_reserve; }
    int64_t  reserve_us() const { return t_sched_reserve_us; }
    // the most rows of a short batch without media (short_batch), 0 if there is none
    uint32_t short_batch_max() const;
    // the most rows of a prompt batch computed on the CPU path of the MoE stream without the tier, 0 if there is none
    uint32_t cpu_batch_max() const;
    // memory->seq_stream_swap() and seq_cp(), the GPU tier makes room for what they may map, see llama_seq_stream_swap
    void seq_stream_swap(llama_seq_id seq_id_a, llama_seq_id seq_id_b);
    void seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1);
    // room on the devices for d_cells cells and d_seqs states besides the cells (get_seq_bytes) that an operation on
    // the sequences a and b may map (both >= 0): a shrinkable GPU tier gives it back, else the tier is released
    void seq_map_room(const char * op, llama_seq_id seq_id_a, llama_seq_id seq_id_b, int64_t d_cells, int64_t d_seqs);

    const llama_model   & get_model()   const;
    const llama_cparams & get_cparams() const;

    bool uses_kv_rows() const { return kv_rows_active; }

    ggml_backend_sched_t get_sched() const;

    uint32_t n_ctx()     const;
    uint32_t n_ctx_seq() const;
    uint32_t n_batch()   const;
    uint32_t n_ubatch()  const;
    uint32_t n_seq_max() const;

    uint32_t n_threads()       const;
    uint32_t n_threads_batch() const;

    llama_memory_t get_memory() const;

    // return true if the memory was updated
    bool memory_update(bool optimize);

    enum llama_pooling_type pooling_type() const;

    float * get_logits();
    float * get_logits_ith(int32_t i);

    float * get_embeddings();
    float * get_embeddings_ith(int32_t i);
    float * get_embeddings_seq(llama_seq_id seq_id);
    float * get_embeddings_span(int32_t span);

    float * get_embeddings_nextn();
    float * get_embeddings_nextn_ith(int32_t i);

    float * get_embeddings_layer_inp(uint32_t lid);

    ggml_tensor * get_layer_inp_dev() const { return layer_inp_dev; }
    ggml_tensor * get_h_nextn_dev()   const { return h_nextn_dev; }

    llama_token * get_sampled_tokens() const;
    llama_token   get_sampled_token_ith(int32_t idx);

    float * get_sampled_logits_ith(int32_t idx);
    size_t  get_sampled_logits_count(int32_t idx);

    float * get_sampled_probs_ith(int32_t idx);
    size_t  get_sampled_probs_count(int32_t idx);

    const llama_token * get_sampled_candidates_ith(int32_t idx);
    size_t get_sampled_candidates_count(int32_t idx);

    bool get_causal_attn() const;

    void attach_threadpool(
            ggml_threadpool_t threadpool,
            ggml_threadpool_t threadpool_batch);

    void detach_threadpool();

    void set_n_threads(int32_t n_threads, int32_t n_threads_batch);

    void set_abort_callback(bool (*abort_callback)(void * data), void * abort_callback_data);

    void set_embeddings (bool value);
    void set_embeddings_nextn(bool value, bool masked);
    void set_embeddings_layer_inp(uint32_t lid, bool enable);
    void set_embeddings_layer_inp_dev(bool value);
    void set_embeddings_layer_inp_tail(uint32_t tail_len);
    int32_t ced_layer_inp_status(llama_seq_id seq_id, llama_pos * pos_beg_out, int32_t * row_beg_out, int32_t * n_rows_out) const;
    void ced_clear_layer_inp_status(llama_seq_id seq_id);
    int32_t ced_flush_deferred(const llama_seq_id * seqs, int32_t n_seqs);
    uint32_t dsv4_swa_rollback_window() const;
    uint32_t dsv4_ced_tail_cap() const;
    uint32_t dsv4_ced_deferred_tokens(llama_seq_id seq_id) const;
    int      dsv4_swa_rollback_prepare(llama_seq_id seq_id, llama_pos target_pos, llama_pos * replay_start_out);
    int      dsv4_swa_rollback_replay(llama_seq_id seq_id, llama_pos target_pos, const llama_batch_ext & batch_inp);
    bool set_embeddings_layer_inp_attn(bool value);

    // whether decode accepts entries whose embd is a row of ctx_other's layer input device buffer
    bool supports_embd_row() const;

    // h_nextn device buffer, see llama_set_embeddings_nextn_dev()
    bool set_embeddings_nextn_dev(bool value);
    bool get_h_nextn_rows(int64_t row0, int64_t n_rows, float * out);
    bool set_h_nextn_rows(int64_t row0, int64_t n_rows, const float * data);

    // state rows read from the h_nextn device buffer of ctx_src, see llama_set_ctx_state_src()
    bool set_ctx_state_src(llama_context * ctx_src);
    bool supports_state_row() const;
    void set_nextn_layer_offset(int32_t offset);
    void set_causal_attn(bool value);

    void set_adapters_lora(llama_adapter_lora ** adapters, size_t n_adapters, float * scales);

    bool adapters_lora_are_same(llama_adapter_lora ** adapters, size_t n_adapters, float * scales);

    bool set_adapter_cvec(
            const float * data,
                 size_t   len,
                int32_t   n_embd,
                int32_t   il_start,
                int32_t   il_end);

    // process a single ubatch with a specific graph type
    // if memory_context is provided, it will be applied first to the context's memory
    // ret contains the status of the graph computation
    // returns nullptr only if ret != GGML_STATUS_SUCCESS
    llm_graph_result * process_ubatch(
                const llama_ubatch & ubatch,
                    llm_graph_type   gtype,
            llama_memory_context_i * mctx,
                       ggml_status & ret);

    // before process_ubatch: the allocator gets the layout of the prompt reservation for this pass
    void ubatch_reserved_layout(const llama_ubatch & ubatch);

    int encode(const llama_batch_ext & batch_inp);
    int decode(const llama_batch_ext & batch_inp, bool startup_probe = false);

    // compat version
    int encode(const llama_batch & batch_inp);
    int decode(const llama_batch & batch_inp);

    //
    // state save/load
    //

    size_t state_get_size();
    size_t state_get_data(      uint8_t * dst, size_t size);
    size_t state_set_data(const uint8_t * src, size_t size);

    size_t state_seq_get_size(llama_seq_id seq_id, llama_state_seq_flags flags);

    size_t state_seq_get_data(llama_seq_id seq_id,       uint8_t * dst, size_t size, llama_state_seq_flags flags);
    size_t state_seq_set_data(llama_seq_id seq_id, const uint8_t * src, size_t size, llama_state_seq_flags flags);

    bool state_load_file(
            const char * filepath,
           llama_token * tokens_out,
                size_t   n_token_capacity,
                size_t * n_token_count_out);

    bool state_save_file(
            const char * filepath,
     const llama_token * tokens,
                size_t   n_token_count);

    size_t state_seq_load_file(
          llama_seq_id   seq_id,
            const char * filepath,
           llama_token * tokens_out,
                size_t   n_token_capacity,
                size_t * n_token_count_out);

    size_t state_seq_save_file(
          llama_seq_id   seq_id,
            const char * filepath,
     const llama_token * tokens,
                size_t   n_token_count);

    //
    // perf
    //

    llama_perf_context_data perf_get_data() const;
    void perf_reset();

    llama_memory_breakdown memory_breakdown() const;

    llama_test_moe_cache_borrow_info moe_cache_borrow_info(ggml_backend_dev_t dev) const;

    size_t moe_cache_borrow_size(ggml_backend_dev_t dev) const;

    // whether this context allows sched_shared_parent, as the parent or as the child
    bool sched_shareable() const;

    //
    // training
    //

    void opt_init(struct llama_model * model, struct llama_opt_params lopt_params);

    // TODO: more flexible combinations of logical/physical batch size and context size
    void opt_epoch(
            ggml_opt_dataset_t      dataset,
            ggml_opt_result_t       result_train,
            ggml_opt_result_t       result_eval,
            int64_t                 idata_split,
            ggml_opt_epoch_callback callback_train,
            ggml_opt_epoch_callback callback_eval);

    void opt_epoch_iter(
            ggml_opt_dataset_t               dataset,
            ggml_opt_result_t                result,
            const std::vector<llama_token> & tokens,
            const std::vector<llama_token> & labels_sparse,
            llama_batch_ext                & batch,
            ggml_opt_epoch_callback          callback,
            bool                             train,
            int64_t                          idata_in_loop,
            int64_t                          ndata_in_loop,
            int64_t                          t_loop_start);

private:
    //
    // output
    //

    // Make sure enough space is available for outputs.
    // Returns max number of outputs for which space was reserved.
    uint32_t output_reserve(int32_t n_outputs);

    void output_reorder();

    // copy t_embd_span rows to embd_span, see llama_ubatch_get_spans()
    void output_embd_spans(const llama_ubatch & ubatch, ggml_tensor * t_embd_span);

    // map the output row index `i` to batch index
    int64_t output_resolve_row(int32_t i) const;

    // async-copy enabled layer-input tensors (per cparams.output_layer_inp)
    // from backend into host-side embd_layer_inp buffers
    bool extract_layer_inputs(const llm_graph_result * res, size_t token_offset, size_t n_tokens);

    // (re)allocate the device buffer for cparams.embeddings_layer_inp_dev
    void layer_inp_dev_alloc();

    // (re)allocate the device buffer for cparams.embeddings_nextn_dev, false if it does not fit
    bool h_nextn_dev_alloc();

    ggml_backend_t backend_from_dev(ggml_backend_dev_t dev) const;

    //
    // graph
    //

public:
    uint32_t graph_max_nodes() const;

    // can reuse the llm_graph_result instance of the context (for example to update a memory module)
    llm_graph_result * get_gf_res_reserve() const;

    // returns the result of ggml_backend_sched_graph_compute_async execution
    ggml_status graph_compute(ggml_cgraph * gf, bool batched);

    // reserve a graph with a dummy ubatch of the specified size (embd: with image rows, the pointer is not read)
    ggml_cgraph * graph_reserve(
        uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx, bool split_only = false, size_t * sizes = nullptr,
        bool no_outputs = false, float * embd = nullptr);

    bool set_sampler(llama_seq_id seq_id, llama_sampler * sampler);

private:
    llm_graph_result * get_gf_res_prev();

    llm_graph_params graph_params(
                        llm_graph_result * res,
                      const llama_ubatch & ubatch,
            const llama_memory_context_i * mctx,
                          llm_graph_type   gtype) const;

    llm_graph_cb graph_get_cb() const;

    // parameters defining the backend scheduler instance
    struct sched_params {
        size_t max_nodes  = 0;
        bool   parallel   = false;
        bool   op_offload = false;

        // a scheduler grows to fit larger graphs, max_nodes only sizes a new one
        bool can_reuse(const sched_params & other) const {
            return parallel   == other.parallel
                && op_offload == other.op_offload;
        }
    };

    // create a new backend scheduler with the given parameters, unless the current one can be reused
    void sched_new(const sched_params & params);

    // switch the workspace for a batch of n_tokens (small or large), and manage the GPU expert tier, false on failure
    // n_seqs: the sequences of the batch, the small workspace takes up to LLAMA_DECODE_WORKSPACE tokens of each
    bool sched_reserve_for_batch(uint32_t n_tokens, bool media, bool startup_probe, bool force_large = false, uint32_t n_seqs = 1, uint32_t n_tokens_grow = UINT32_MAX, uint32_t max_seq_tok = 0);
    // the sequences of the graphs of the current workspace: with workspace switching a large batch is the prompts of the
    // prompt hint (or sched_large_seqs when no hint is set, e.g. an MTP draft context)
    uint32_t n_seqs_reserve() const {
        if (sched_decode_workspace == 0) {
            return cparams.n_seq_max;
        }
        return sched_workspace_small ? std::min(cparams.n_seq_max, sched_small_seqs) :
            std::min<uint32_t>(cparams.n_seq_max, std::max<uint32_t>(1u, ubatch_seqs.empty() ? sched_large_seqs : (uint32_t) ubatch_seqs.size()));
    }
    // the small workspace holds the decode steps of this many sequences (not -np): set at the switch from a prompt,
    // grown when more sequences decode together (see small_seqs_grow)
    uint32_t sched_small_seqs = 1;
    // fallback large-workspace sequence count when ubatch_seqs is empty (e.g. MTP)
    uint32_t sched_large_seqs = 1;
    // grow the small workspace to n_seqs sequences, true if it needs a reservation (a kept GPU tier gives back what it
    // needs, a released one is rebuilt)
    bool small_seqs_grow(uint32_t n_seqs);
    // the small workspace grew: its next reservation measures it and a kept tier gives back what it needs
    bool sched_small_fit = false;
    // a batch of n_rows that the MoE stream computes on its CPU path while a kept GPU tier is in place
    // (LLAMA_MOE_HOT_PREFILL): it runs in the small workspace, grown for it, and computes with the tier as decode does
    // (a short prompt, a short CED decoder flush)
    bool short_batch(uint32_t n_rows, bool media) const;
    // the tokens the small workspace holds for short batches, beyond LLAMA_DECODE_WORKSPACE per sequence: grown on
    // demand, back to 0 at workspace_shrink
    uint32_t sched_small_tokens = 0;
    // the tokens of the small workspace for n_seqs sequences
    uint32_t small_tokens(uint32_t n_seqs) const;
    // grow the small workspace to n_rows tokens, true if it needs a reservation (the tier gives back what it needs)
    bool small_tokens_grow(uint32_t n_rows);

    // ubatch_auto: the largest ubatch from n_min to ubatch_max whose compute buffers fit in the free device memory,
    // for the graphs of mctx (see ubatch_cells); n_min if none fits
    uint32_t ubatch_select(const llama_memory_context_i * mctx, uint32_t n_seqs, uint32_t n_min, uint32_t n_max);
    // a planned prompt pass (llama_ubatch_query): the sequences of the prompt hint that it leaves out and the cells each
    // of them holds then; the other sequences of the hint are in the pass
    struct ubatch_pass_layout {
        const llama_seq_id * seqs  = nullptr;
        const uint32_t     * cells = nullptr;
        int32_t              n     = 0;
    };
    // LLAMA_KV_GROW with a stream per sequence: the cells and recurrent states that a prompt pass of ns sequences
    // attending to n_cells maps beyond those mapped now (negative: the cells kv_grow() gives back), per: the cells of
    // each sequence of the pass. false (all 0) without per-sequence streams
    bool kv_pass_growth(uint32_t n_cells, uint32_t ns, const ubatch_pass_layout * layout, int64_t & d_cells,
            int64_t & d_seqs, uint64_t & per) const;
    // what a budget starts from: the memory the compute buffers may take per backend with the KV as it is (INT64_MAX for
    // the host), and the bytes of a KV cell and of the recurrent state of a sequence
    struct ubatch_memory {
        std::vector<int64_t> free;
        std::map<ggml_backend_buffer_type_t, size_t> cell_bytes;
        std::map<ggml_backend_buffer_type_t, size_t> seq_bytes;
        uint64_t kv_mapped = 0; // the KV cells and recurrent states mapped then
    };
    uint64_t kv_mapped() const;
    uint64_t kv_step_cells(uint32_t n) const {
        return kv_grow_step > 0 ? std::min<uint64_t>(cparams.n_ctx_seq, GGML_PAD((uint64_t) n + kv_grow_ahead, (uint64_t) kv_grow_step)) : 0;
    }
    ubatch_memory ubatch_memory_read(bool include_moe_hot);
    // ubatch_auto: the memory the compute buffers may take per backend (INT64_MAX for the host), for graphs attending
    // to n_cells: a sparse KV cache maps these cells as the prompt reaches them, their memory stays free. layout: of a
    // planned pass (null: the sequences of the prompt hint are the batch, the others hold what they hold now). mem: what
    // was read before (null: read now)
    std::vector<int64_t> ubatch_budget(uint32_t n_cells, uint32_t n_seqs_override = 0, bool include_moe_hot = false,
            const ubatch_pass_layout * layout = nullptr, const ubatch_memory * mem = nullptr);
    // ubatch_auto: the largest cell count from `from` up to `end` (0 = the full context) for which the graphs of
    // n_ubatch tokens still fit, so that one reservation covers the next batches of the prompt
    uint32_t ubatch_extend(uint32_t n_seqs, uint32_t n_ubatch, uint32_t from, uint32_t end);
    // the compute buffer sizes the queries measured, by (sequences, cells, ubatch): a pass layout changes the budget only
    using ubatch_sizes_map = std::map<std::tuple<uint32_t, uint32_t, uint32_t>, std::vector<size_t>>;
    // ubatch_auto: the largest ubatch up to n_max (multiples of 256) whose graphs attending to n_cells fit, 0 if none.
    // sizes_cache: measured sizes to reuse (and add to); rows_fit: whether n_rows fit (the ubatch of a reservation for
    // the rows the prompts have left, ubatch_select), one more measurement when they are between two multiples of 256
    uint32_t ubatch_fit(uint32_t n_seqs, uint32_t n_cells, uint32_t n_max, int & n_tries, uint32_t n_seqs_budget = 0, bool include_moe_hot = false,
            const ubatch_pass_layout * layout = nullptr, ubatch_sizes_map * sizes_cache = nullptr, uint32_t n_rows = 0,
            bool * rows_fit = nullptr, const ubatch_memory * mem = nullptr, uint32_t n_cells_kv = 0);
    // ubatch_auto: compute buffer sizes per backend of the prompt graph of n_ubatch tokens, without allocating them
    void ubatch_sizes(const llama_memory_context_i * mctx, uint32_t n_seqs, uint32_t n_ubatch, std::vector<size_t> & sizes);
    void ubatch_add_cuda_scratch(ggml_cgraph * gf, std::vector<size_t> & out_sizes) const;
    // a kv follower: the compute buffers per backend of its graphs attending to n_cells mapped cells (a size-only
    // measurement, cached per cell count): the lead counts their growth over what the follower holds in its budget
    const std::vector<size_t> & follower_workspace(uint32_t n_cells);
    std::map<uint64_t, std::vector<size_t>> follower_ws_cache;
    // a prompt keeps the GPU tier: the tier gives back what the compute buffers of the selected ubatch (need, per
    // backend) take beyond the budget without it, with the KV cells of n_cells (the cells mapped later take memory of
    // the tier then, moe_hot_room); released if it cannot
    void moe_hot_fit(const std::vector<size_t> & need, uint32_t n_cells);
    // the shrunk GPU tier takes back the free memory of its devices (above its headroom)
    void moe_hot_regrow();
    // the tier gives back the memory the cells about to be mapped need (kv, per buffer type) above the free memory
    void moe_hot_room(const std::map<ggml_backend_buffer_type_t, int64_t> & kv);
    void moe_hot_free(const char * why);
    // the context whose shrinkable GPU tier the memory of this one may take: its own, or the one of the target that
    // it follows (kv_lead, the MTP draft); nullptr if none
    llama_context * hot_ctx();
    // reserve a small ubatch graph on a new scheduler, returns the compute buffer size it needs on each device that can lend it to the MoE cache
    std::vector<std::pair<ggml_backend_t, size_t>> moe_cache_borrow_reserve(const llama_memory_context_i * mctx);

    // ctx_parent if the scheduler can allocate its graphs in the compute buffers of the parent, see ggml_backend_sched_new_child
    llama_context * sched_shared_parent() const;

    // wait until the parent and the other children, which share the compute buffers, are done with them
    void sched_sync_family();

    // ggml_backend_sched copy callback, copies only the experts used by MUL_MAT_ID and updates the MoE cache
    static bool sched_copy_experts(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph, void * user_data);

    // ggml_backend_sched realloc callback, counts and traces the graph reallocations of this context
    static void sched_graph_realloc(ggml_backend_sched_t sched, ggml_cgraph * gf, bool backend_ids_changed, bool graph_size_changed, void * user_data);

    // disable auto fused ops (Flash Attention, Gated Delta Net) whose op lands on a device
    // that differs from the layer it belongs to (usually due to missing backend support)
    void resolve_fused_ops(const llama_memory_context_i * mctx, uint32_t n_seqs);

    // TODO: read/write lora adapters and cvec
    size_t state_write_data(llama_io_write_i & io);
    size_t state_read_data (llama_io_read_i  & io);

    size_t state_seq_write_data(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags);
    // n_state: the bytes of the state if known (a shrinkable GPU tier gives back the memory of its cells)
    size_t state_seq_read_data (llama_io_read_i  & io, llama_seq_id seq_id, llama_state_seq_flags flags, size_t n_state = 0);

    //
    // members
    //

    const llama_model & model;

    llama_cparams cparams;
    bool kv_rows_active = false;

    llama_adapter_cvec_ptr  cvec;
    llama_adapter_loras_ptr loras;

    llama_cross cross; // TODO: tmp for handling cross-attention - need something better probably

    llama_memory_ptr memory;
    llama_moe_cache_ptr moe_cache;
    llama_moe_stream_ptr moe_stream;

public:
    // the monitor feed (llama_monitor_*), emit sites check monitor->on() first
    std::unique_ptr<llama_monitor> monitor;
    uint64_t mon_hot_prev[7] = {}; // totals of the GPU tier at the last report (llama_moe_hot::totals)
    uint32_t mon_hot_epoch   = 0;  // of the monitor at that report
    // held while the tier is created or freed and while monitor_snapshot (another thread) reads it
    std::mutex mon_hot_mtx;
    void monitor_hot();
    void monitor_kv() const;
    void monitor_set_topics(uint32_t topics);
    void monitor_layout(llama_monitor_layout * out) const;
    void monitor_snapshot(llama_monitor_layer * layers, uint32_t * counts, uint8_t * where);
    // llama_kv_grow_due
    bool kv_grow_due(llama_seq_id seq_id) const;
private:
    // the graph kind of the next process_ubatch, for the monitor
    uint8_t monitor_ub_kind = LLAMA_MONITOR_UB_FULL;
    int32_t monitor_dec_tokens = 0, monitor_dec_chunks = 0; // of the current CED decoder pass

    // the GPU expert tier of the MoE stream, for the small-batch phase of workspace switching
    std::unique_ptr<llama_moe_hot> moe_hot;
    llama_moe_hot_params moe_hot_params = {};
    // the routing ids of the complete layers of the tier, read after a graph: pinned (async copies), else pageable
    ggml_backend_buffer_ptr hot_routes_host;
    std::vector<uint8_t>    hot_routes_buf;
    bool moe_hot_enabled   = false;
    bool moe_hot_attempted = false; // in this phase: not rebuilt after a failure
    bool moe_hot_drop      = false; // released with the next workspace
    bool moe_hot_graph     = false; // the graphs compute with the tier (else a prompt keeps it, LLAMA_MOE_HOT_PREFILL)
    bool ubatch_hot_free   = false; // the ubatch of this reservation is selected as if the kept tier were released
    uint32_t moe_hot_n_small = 0;   // small batches in a row, up to 2

    // decode output (2-dimensional array: [n_outputs][n_vocab])
    buffer_view<float> logits = {nullptr, 0};

    // embeddings output (2-dimensional array: [n_outputs][n_embd])
    // populated only when pooling_type == LLAMA_POOLING_TYPE_NONE
    buffer_view<float> embd = {nullptr, 0};

    // hidden state required by the nextn layers (2-dimensional array: [n_outputs][n_embd])
    // populated only when cparams.embeddings_nextn is enabled and the model graph
    // sets llm_graph_result::t_h_nextn
    buffer_view<float> embd_nextn = {nullptr, 0};

    // host buffers for output layer input embeddings, per layer
    // populated when cparams.output_layer_inp[il] is true
    std::vector<buffer_view<float>> embd_layer_inp;
    std::vector<int32_t> embd_batch_idxs; // extracted index -> original batch index

    struct sampling_info {
        // !samplers.empty() to check if any samplers are active
        std::map<llama_seq_id, llama_sampler *> samplers;

        buffer_view<float>       logits     = {nullptr, 0};
        buffer_view<llama_token> sampled    = {nullptr, 0};
        buffer_view<float>       probs      = {nullptr, 0};
        buffer_view<llama_token> candidates = {nullptr, 0};

        std::vector<uint32_t> logits_count;
        std::vector<uint32_t> probs_count;
        std::vector<uint32_t> candidates_count;

        // optimization
        std::vector<llama_token> token_ids_full_vocab;
    };

    sampling_info sampling;

    // sequence embeddings output (map of [n_embd] vectors)
    // populated only when pooling_type != LLAMA_POOLING_TYPE_NONE
    std::map<llama_seq_id, std::vector<float>> embd_seq;

    // span embeddings output, see llama_get_embeddings_pool_span()
    std::map<int32_t, std::vector<float>> embd_span;

    // reuse the batch_allocr to avoid unnecessary memory allocations
    std::unique_ptr<llama_batch_allocr> balloc;

    uint32_t n_input_tensors = 0; // number of tensors marked as input during the last graph reserve
    uint32_t n_outputs = 0; // number of actually-used outputs in the current ubatch or last logical batch

    std::vector<int32_t> output_ids; // map batch token positions to ids of the logits and embd buffers

    struct swap_info {
        uint32_t i0;
        uint32_t i1;
    };

    std::vector<swap_info> output_swaps;

    ggml_backend_sched_ptr sched;

    // the context passed as llama_context_params::ctx_other, e.g. the target of a draft context, it must outlive this context
    llama_context * ctx_parent = nullptr;

    // the scheduler is a child of the scheduler of ctx_parent and allocates its graphs in the compute buffers of the parent
    bool sched_child = false;

    // the contexts whose scheduler is a child of the scheduler of this context
    std::vector<llama_context *> ctx_children;

    sched_params sched_params_cur;

    bool sched_need_reserve = true;
    uint32_t n_sched_reserve = 0; // the reservations so far (llama_n_reserves)
    int64_t  t_sched_reserve_us = 0; // their time (llama_reserve_us)
    bool sched_reserved     = false; // a reservation was logged at info

    // decode workspace switching (LLAMA_DECODE_WORKSPACE): batches of up to that many tokens use a small workspace
    uint32_t sched_decode_workspace   = 0;
    bool     sched_workspace_small    = false;
    bool     sched_workspace_recreate = false; // free the scheduler before the next reservation

    // ubatch_auto: each reservation of the prompt workspace takes the largest ubatch up to ubatch_max that fits in the
    // free device memory, with the graphs attending to the cells the prompt needs (ubatch_need) instead of the full
    // context
    bool     ubatch_auto       = false;
    uint32_t ubatch_max        = 0;     // n_ubatch of the params
    size_t   ubatch_margin     = 0;     // device memory left free
    uint32_t ubatch_min_embd   = 0;     // llama_set_n_ubatch_min_embd
    uint32_t ubatch_hint       = 0;     // llama_set_prompt_hint
    std::vector<llama_seq_id> ubatch_seqs; // and the sequences of the prompts (they prefill together)
    std::vector<uint32_t> ubatch_seq_ends; // and where each of their prompts ends (empty: unknown)
    uint32_t ubatch_res_seqs   = 0;     // the sequences the prompt workspace is reserved for
    uint32_t ubatch_need       = 0;     // cells the next prompt reservation plans for, 0 = the full context
    uint32_t ubatch_need_kv    = 0;     // GLM-5.4: real end of this pass for KV budgeting (0 = use ubatch_need)
    uint32_t ubatch_need_end   = 0;     // cells at the end of the prompt: how far that reservation may cover
    uint32_t ubatch_need_min   = 0;     // smallest ubatch of the next prompt reservation
    uint64_t ubatch_need_used  = 0;     // cells in use when it is planned
    uint64_t ubatch_need_tok   = 0;     // the cells at the end of the prompt, not padded
    uint64_t ubatch_need_left  = 0;     // rows left of the prompt when it is planned, 0 = unknown
    bool     ubatch_need_plan  = false; // the first reservation of a prompt: staged or for its end
    bool     ubatch_probe      = false; // reserving for ubatch_prepare(): the caller cuts its batch at the ubatch
    uint32_t ubatch_pass_rows  = 0;     // and the rows of its planned pass, which the reservation keeps if they fit
    uint32_t ubatch_res_cells  = 0;     // cells the current prompt reservation plans for, 0 = the full context
    uint32_t ubatch_res_kv     = 0;     // GLM-5.4: KV end this prompt reservation was charged for (0 = use ubatch_res_cells)
    uint64_t ubatch_res_used   = 0;     // cells in use when it was planned: fewer is a new prompt, planned again
    bool     ubatch_res_valid  = false; // the prompt workspace is reserved with these
    bool     ubatch_res_short  = false; // its ubatch is the tokens that were left, a longer batch reserves again
    bool     ubatch_startup    = false; // the provisional reservation at load
    std::map<ggml_backend_dev_t, size_t> ubatch_dev_reserve; // llama_set_device_reserve
    uint32_t ubatch_cache_epoch = 0;
    // (sequences, cells, ubatch cap, media, cells and recurrent states the pass maps, rows asked): (encoder, encoder for
    // the rows left, decoder) ubatch
    std::map<std::tuple<uint32_t, uint32_t, uint32_t, bool, int64_t, int64_t, uint32_t>, std::tuple<uint32_t, uint32_t, uint32_t>> ubatch_query_cache;
    ubatch_sizes_map ubatch_query_sizes;
    ubatch_sizes_map ubatch_query_dec_sizes; // of the CED decoder
    size_t           ubatch_query_pool = 0;  // what the CUDA scratch pools held when these sizes were measured
    // a solve of the server's planner asks thousands of times in a row: the memory is read once for all of them, again
    // after a decode or device_room() and when the KV maps other cells
    std::unique_ptr<ubatch_memory> ubatch_query_mem;
    // the memory or the workspace changed: the queries measure again
    void ubatch_query_cache_clear() {
        ubatch_query_cache.clear();
        ubatch_query_sizes.clear();
        ubatch_query_dec_sizes.clear();
        ubatch_query_mem.reset();
    }
    // the KV cells mapped or the reserves changed: the budgets and so the ubatches change, not the graph sizes measured
    // (by sequences, cells and ubatch)
    void ubatch_query_budget_changed() {
        ubatch_query_cache.clear();
        ubatch_query_mem.reset();
    }

    // LLAMA_KV_GROW: the sparse KV cache maps the cells in use and those of the batch (with kv_grow_ahead more) in
    // steps of kv_grow_step cells, a new prompt gives back the others. 0 = off
    uint32_t kv_grow_step    = 0;
    uint32_t kv_grow_ahead   = 64;
    // the mapped cells the current reservation planned for (outside the prompt workspace of ubatch_auto), 0 = all
    uint32_t sched_res_cap   = 0;
    uint32_t kv_cap_pending  = 0; // mapped once the workspace (and the GPU tier) made room
    uint32_t kv_used_last    = 0; // cells in use at the previous batch: fewer starts a new prompt
    std::vector<uint32_t> kv_cap_pending_seqs;
    std::vector<uint32_t> kv_used_last_seqs;
    const std::vector<uint32_t> * kv_seq_tok = nullptr;

    mutable std::vector<uint32_t> mon_kv_seq_used;
    mutable std::vector<uint32_t> mon_kv_seq_cap;

    // the MTP draft context of a target with LLAMA_KV_GROW follows the cap of the target (kv_lead), which plans the
    // memory of both
    llama_context * kv_lead = nullptr;
    std::vector<llama_context *> kv_followers;

    void kv_grow(uint32_t n_tokens, bool small);
    bool kv_set_cap(uint32_t n_cells);
    bool kv_set_caps(const std::vector<uint32_t> & seq_caps);
    // the device memory of the KV cells [from, to) of this context (and its followers), per buffer type
    std::map<ggml_backend_buffer_type_t, int64_t> kv_bytes(uint64_t from, uint64_t to, bool followers = true) const;
    void kv_log_cap(uint32_t from, uint32_t to, int64_t t_start_us, bool followers, const char * what) const;

    // ubatch_auto with workspace switching: the ubatches and reservations of a prompt, logged at its end
    struct prefill_log {
        bool     active  = false;
        int64_t  t_start = 0;
        uint64_t n_from  = 0; // cells in use at its start
        uint64_t n_last  = 0; // and at its last batch
        int      n_res   = 0;
        double   t_res   = 0.0; // ms
        std::vector<std::pair<uint32_t, uint32_t>> ubatches; // runs of (tokens, count)
    } prefill;
    void prefill_end();

    // cells up to the last position of each sequence, at least the cells in use
    // prompt: the longest sequence of the prompt hint (with several sequences, a stream each), the cells a prompt
    // reservation plans for
    uint64_t cells_used(bool prompt = false) const;
    uint64_t rows_left(uint64_t used) const;
    // main, mtp or draft
    const char * log_name() const;

public:
    void set_prompt_hint(const llama_seq_id * seqs, const uint32_t * ends, int32_t n_seqs, uint32_t n_tokens) {
        ubatch_seqs.assign(seqs, seqs + std::max(0, n_seqs));
        ubatch_seq_ends.clear();
        if (ends) {
            ubatch_seq_ends.assign(ends, ends + std::max(0, n_seqs));
        }
        ubatch_hint = n_tokens;
    }
    void set_device_reserve(ggml_backend_dev_t dev, size_t size) {
        if (ubatch_dev_reserve[dev] != size) {
            ubatch_dev_reserve[dev] = size;
            ubatch_cache_epoch++;
            ubatch_query_budget_changed();
        }
    }
    void set_n_ubatch_min_embd(uint32_t n) {
        if (ubatch_min_embd != n) {
            ubatch_min_embd = n;
            ubatch_cache_epoch++;
        }
    }
    uint32_t n_ubatch_max() const { return ubatch_auto ? ubatch_max : cparams.n_ubatch; }
    uint32_t ubatch_prepare(uint32_t n_tokens, bool media, bool pass);
    uint32_t ubatch_reserved(uint32_t * n_seqs) const;
    int32_t  ubatch_measure(uint32_t n_cells, uint32_t n_ubatch, ggml_backend_dev_t * devs, size_t * sizes, int32_t n_max);
    int32_t  ubatch_query(uint32_t n_seqs, uint32_t n_cells_end, bool media, const llama_seq_id * other_seqs,
            const uint32_t * other_cells, int32_t n_other, uint32_t n_rows, uint32_t * enc_ub_out, uint32_t * enc_left_out,
            uint32_t * dec_ub_out);
    void     release_workspace_for_kv();

private:

    // whether the reserve graph has a logits tensor, set in sched_reserve()
    // true until then, because the first output_reserve() runs before any graph is reserved
    bool graph_has_logits = true;

    // state of sched_copy_experts, reset before each graph compute
    struct copy_experts_info {
        const ggml_tensor *  ids = nullptr;
        std::vector<int32_t> ids_data;
        std::vector<bool>    used;
        std::vector<int32_t> counts; // tokens per expert

        void reset() {
            ids = nullptr;
            ids_data.clear();
            used.clear();
            counts.clear();
        }
    };

    copy_experts_info copy_experts;

    // graph reallocations during inference where the backend assignments did not change, split by whether the
    // graph size is the same as the previously scheduled one (unexpected) or different
    int32_t n_reallocs_same = 0;
    int32_t n_reallocs_diff = 0;

    ggml_backend_t backend_cpu = nullptr;
    std::vector<ggml_backend_ptr> backends;

    // training
    ggml_opt_context_t opt_ctx = nullptr;

    ggml_threadpool_t threadpool       = nullptr;
    ggml_threadpool_t threadpool_batch = nullptr;

    ggml_abort_callback abort_callback      = nullptr;
    void *              abort_callback_data = nullptr;

    std::vector<std::pair<ggml_backend_t, ggml_backend_set_n_threads_t>> set_n_threads_fns;

    // pointers and buffer types used for the compute buffer of each backend
    std::vector<ggml_backend_t>             backend_ptrs;
    std::vector<ggml_backend_buffer_type_t> backend_buft;
    std::vector<size_t>                     backend_buf_exp_size; // expected buffer sizes

    // Separate arenas give batches with and without outputs distinct CUDA graph cache keys.
    std::array<llm_graph_result_ptr, 2> gf_res_prev;
    llm_graph_result_ptr gf_res_reserve;

    llm_graph_result * gf_res_prev_active = nullptr;

    // host buffer for the model output (logits and embeddings)
    ggml_backend_buffer_ptr buf_output;

    // device buffer with enabled layer inputs, [n_layer_inp*n_embd, n_batch], row = batch index
    ggml_context_ptr        ctx_layer_inp_dev;
    ggml_backend_buffer_ptr buf_layer_inp_dev;
    ggml_tensor *           layer_inp_dev = nullptr;
    ggml_backend_dev_t      layer_inp_dev_dev = nullptr;
    ggml_backend_t          layer_inp_backend = nullptr;

    // ordering with the reader context (no host sync):
    //   written - recorded by this context after the batch, waited on by the reader
    //   read    - recorded by the reader after it consumed the rows, waited on by this context
    ggml_backend_event_ptr ev_layer_inp_written;
    ggml_backend_event_ptr ev_layer_inp_read;
    bool ev_layer_inp_read_recorded = false;

    // device buffer with the h_nextn rows, F32 [n_embd_nextn, n_batch + n_seq_max]:
    // row r < n_batch is the token at batch index r of the last decode, row n_batch + s is set by the host for seq s
    // ordered with the reader context like the layer input buffer
    ggml_context_ptr        ctx_h_nextn_dev;
    ggml_backend_buffer_ptr buf_h_nextn_dev;
    ggml_tensor *           h_nextn_dev = nullptr;
    ggml_backend_dev_t      h_nextn_dev_dev = nullptr;
    ggml_backend_t          h_nextn_backend = nullptr;
    ggml_backend_event_ptr  ev_h_nextn_written;
    ggml_backend_event_ptr  ev_h_nextn_read;
    bool ev_h_nextn_written_recorded = false;
    bool ev_h_nextn_read_recorded    = false;

    // keep copies of the per-sequence memory on the device
    std::map<llama_seq_id, llama_memory_buffers> mem_storage;

    bool has_evaluated_once = false;

    // env: LLAMA_GRAPH_REUSE_DISABLE
    bool graph_reuse_disable = false;

    // true after the prism.hadamard coverage check passes on a reserved graph
    bool hadamard_verified = false;

    struct ced_flush_req {
        llama_seq_id seq_id = -1;
        llama_pos out_pos = -1;
        int64_t out_row = -1;
        int32_t out_batch_idx = -1;
        int64_t li_row_base = 0;
    };

    struct ced_li_state {
        int32_t status = -1; // -1 = none/standard path, 0 = deferred in encoder tail, 1 = flushed to layer_inp buffers
        llama_pos pos_beg = -1;
        int32_t row_beg = 0;
        int32_t n_rows = 0;
    };

    std::vector<ced_li_state> ced_li_status;
    uint32_t ced_dec_n_ubatch  = 0;
    uint32_t ced_full_n_ubatch = 0;

    llama_kv_cache_dsv4 * get_kv_dsv4() const;
    bool ced_use_split_reserve() const;
    void ced_update_tail_cap_for_li();
    int ced_flush_decoder(const std::vector<ced_flush_req> & reqs, bool from_decode, uint8_t trigger = LLAMA_MONITOR_TRIG_OUTPUT);
    int ced_flush_decoder_run(const std::vector<ced_flush_req> & reqs, bool from_decode);

    // perf
    mutable int64_t t_start_us  = 0;
    mutable int64_t t_load_us   = 0;
    mutable int64_t t_p_eval_us = 0;
    mutable int64_t t_eval_us   = 0;

    mutable int64_t t_compute_start_us = 0;
    mutable int64_t n_queued_tokens    = 0;

    mutable int32_t n_p_eval = 0; // number of tokens in eval calls for the prompt (with batch size > 1)
    mutable int32_t n_eval   = 0; // number of eval calls

    mutable int32_t n_reused = 0; // number of times the previous graph was reused
};
