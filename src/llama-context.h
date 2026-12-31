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
#include <functional>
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
    void moe_hot_share(double share);
    void workspace_shrink();
    void prompt_workspace_release();
    bool device_room(ggml_backend_dev_t dev, size_t bytes);
    // the decode workspace drops the tokens it grew to for short batches (llama_short_workspace_release)
    void short_workspace_release();
    size_t moe_stream_shrink(size_t bytes);
    size_t moe_stream_grow();
    size_t moe_stream_fill(size_t bytes);
    bool   moe_stream_refilling() const;
    bool moe_hot_is_enabled() const { return moe_hot_enabled; }
    bool moe_hot_is_warming() const;
    size_t moe_hot_bytes() const;
    uint32_t n_reserves() const { return n_sched_reserve; }
    int64_t  reserve_us() const { return t_sched_reserve_us; }
    // the most rows of a short batch without media (short_batch), 0 if there is none
    uint32_t short_batch_max() const;
    // the most rows of a prompt batch computed on the CPU path of the MoE stream without the tier, 0 if there is none
    uint32_t cpu_batch_max() const;
    // the least rows of a prompt batch that adds a residual to its experts, 0 without a residual file
    uint32_t prefill_experts_min() const;
    // the next batch adds the residuals of the experts whatever its rows (llama_set_prefill_experts)
    void set_prefill_experts(bool on);
    // memory->seq_stream_swap() and seq_cp(), the GPU tier makes room for what they may map, see llama_seq_stream_swap
    void seq_stream_swap(llama_seq_id seq_id_a, llama_seq_id seq_id_b);
    void seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1);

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

    std::vector<llama_state_run> state_seq_get_runs(llama_seq_id seq_id, llama_state_seq_flags flags);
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

#ifdef LLAMA_PLAYGROUND
    void pg_changed(bool resize);
    void pg_own_kv(uint32_t n_cells); // the KV of the repeated passes
    void pg_own_copy();
    void pg_lens(const llm_graph_result & res);
    void pg_plan_graph();

    std::shared_ptr<struct llama_pg_head> pg_head; // computes the next token after every pass
#endif

    // reserve a graph with a dummy ubatch of the specified size
    ggml_cgraph * graph_reserve(
        uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx, bool split_only = false, size_t * sizes = nullptr);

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

    //
    // what a batch runs on (llama-context-workspace.cpp): the compute buffers (the workspace), the KV cells and the GPU expert
    // tier share the device memory. with workspace switching (LLAMA_DECODE_WORKSPACE) a generation has a small workspace, whose
    // tier takes what is left, and a prompt a large one. all that is specific to a model comes from its memory (llama_memory_i)
    //

    // a prompt pass (one ubatch): the sequences that run in it side by side, each with the same number of rows, and the cells
    // of the others meanwhile. what llama_ubatch_query() answers for a pass, what llama_ubatch_prepare() reserves for it and
    // what the decode maps come from the same functions
    struct prompt_pass {
        struct seq {
            llama_seq_id id     = 0;
            uint32_t     cells  = 0; // it holds before the pass
            uint32_t     replay = 0; // the first of its rows: they compute cells it holds again, and add none
            uint32_t     left   = 0; // its rows to the end of its prompt
        };
        std::vector<seq>      seqs;          // without a stream per sequence: one for all of them
        std::vector<uint32_t> cells;         // [n_seq_max] of the sequences that are not in it
        uint32_t              n_seqs    = 1; // of its graphs
        uint32_t              n_longest = 0; // the rows of the longest prompt to its end
        bool                  media  = false;
        bool                  tail   = false; // the second part of the prompts (llama_graph_parts): it adds no cells
        bool                  ring   = false; // it takes the memory of the weights (llama_weight_ring)
    };

    // whether each sequence has a stream of its own
    bool has_streams() const;
    prompt_pass pass_make(const llama_prompt_pass & in) const;
    // the batch in balloc, which starts from the memory as it is
    prompt_pass pass_of_batch(bool media) const;
    // the rows of its prompts to their ends: each as many as the longest one
    uint32_t pass_left(const prompt_pass & p) const;
    // the cells that each sequence maps for n_rows rows of the pass, in ubatches of n_ubatch, returns the cells its graphs attend to
    uint32_t pass_ends(const prompt_pass & p, uint64_t n_rows, uint64_t n_ubatch, std::vector<uint32_t> & caps) const;
    // whether that many rows run in the small workspace: a decode step, or a batch that the MoE stream computes with the tier
    // as it does a decode step (short_batch)
    bool pass_small(const prompt_pass & p, uint32_t n_rows) const;
    // whether the device memory takes a ubatch of n_rows rows, with the cells for a batch of n_batch rows
    bool pass_fits(const prompt_pass & p, uint32_t n_rows, uint32_t n_batch);
    // a pass of so many rows streams the experts, with uploads ahead if there is memory left beside its workspace
    bool ws_uploads_ahead(uint32_t n_rows) const;
    // whether the graphs of such a ubatch fit in the budget when they attend to n_cells cells. n_cells_max: the pass or the ones
    // after it get there
    bool pass_graphs_fit(const prompt_pass & p, uint32_t n_rows, uint32_t n_cells, uint32_t n_cells_max, const std::vector<int64_t> & budget);
    // the most rows that it takes: n_max, else a multiple of 256, else (below 256) one of the sequences. 0: none
    uint32_t pass_rows(const prompt_pass & p, uint32_t n_max, uint32_t n_batch = 0);
    std::map<std::pair<uint32_t, int>, uint32_t> rows_near; // (sequences, tail): the last of its results below n_max
    // the fewest rows that a ubatch of the pass must have (a picture, a rollback tail)
    uint32_t pass_rows_min(const prompt_pass & p, uint32_t n_rows) const;

    // the prompt workspace: it holds the graphs of n_rows rows of n_seqs sequences that attend to n_cells cells
    struct prompt_ws {
        uint32_t n_seqs      = 0;
        uint32_t n_rows      = 0; // 0: there is none
        uint32_t n_rows_min  = 0; // the batch needs a ubatch of at least so many
        uint32_t n_rows_tail = 0; // of a chunk of the second part of the prompts
        uint32_t n_rows_all  = 0; // of a ubatch that runs both parts at once
        uint32_t n_cells     = 0; // 0: the full context
        std::vector<uint32_t> caps; // the cells of each sequence then: their memory stays free
        bool ring = false; // it has the memory of the weights
        // for the log
        uint32_t from = 0;
        uint32_t end  = 0;
    };
    prompt_ws ws_next; // what the next reservation makes
    prompt_ws ws_cur;  // in place
    // before any prompt is known: at load, before the other allocations of the device memory (draft contexts, the projector)
    prompt_ws ws_startup() const;
    // for a batch of n_rows rows of the pass: n_ws rows, or as many as fit, and as many cells more as cost no rows, so that the
    // next passes run in it too
    prompt_ws pass_workspace(const prompt_pass & p, uint32_t n_rows, uint32_t n_ws);
    // whether the one in place runs the batch in as few ubatches as a new one would
    bool pass_covered(const prompt_pass & p, uint32_t n_rows);

    // the graphs that a workspace holds
    struct ws_graph {
        llama_graph_part part;
        uint32_t         n_rows;
        uint32_t         n_outputs;
        int64_t          hot_cpu_max; // the limit of the MoE stream's CPU path while it runs (llama_moe_stream::set_hot_cpu_max)
    };
    // the compute buffers that such a graph needs per backend, and the scratch memory of its matrix multiplications beside them.
    // measured (nothing is allocated), as if there was no tier, and kept until the graphs change (graphs_changed)
    struct ws_graph_bytes {
        std::vector<size_t> bufs;
        std::vector<size_t> scratch;
    };
    std::map<std::tuple<int, uint32_t, uint32_t, uint32_t, uint32_t, int64_t>, ws_graph_bytes> graph_sizes; // (part, sequences, cells, rows, outputs, limit)
    const ws_graph_bytes & graph_bytes(const ws_graph & g, uint32_t n_seqs, uint32_t n_cells);
    // the graphs of the prompt passes among them: they grow with the rows and the cells, so one measurement answers for many
    // passes
    struct pass_graph_bytes {
        uint32_t n_rows;
        uint32_t n_cells;
        std::vector<const ws_graph_bytes *> graphs;
    };
    std::map<std::pair<uint32_t, bool>, std::vector<pass_graph_bytes>> pass_sizes; // (sequences, tail)
    // as the graph is now, with the tier
    ws_graph_bytes graph_measure(const ws_graph & g, uint32_t n_seqs, uint32_t n_cells);
    ws_graph pass_graph(llama_graph_part part, uint32_t n_seqs, uint32_t n_rows) const;
    // of a workspace that runs whole ubatches of up to n_rows rows, the largest first
    std::vector<ws_graph> whole_graphs(uint32_t n_seqs, uint32_t n_rows, bool small) const;
    // of a prompt workspace (small: of the one of a generation), the main one first
    std::vector<ws_graph> ws_graphs(const prompt_ws & ws, bool small) const;
    // the most rows of a chunk of the second part that fit when each sequence maps the cells of caps, and of a ubatch of both
    // parts whose GPU buffers are no larger than those of the two alone
    uint32_t ws_rows_tail(const prompt_ws & ws, const std::vector<uint32_t> & caps);
    uint32_t ws_rows_all(const prompt_ws & ws);
    // in the steps of a prompt workspace, 0: the full context
    uint32_t ws_cells(uint64_t n_cells) const;
    // the last tokens of a sequence that stay in one ubatch (rollback of a recurrent state), of n_seqs sequences
    uint32_t rs_rows_min(uint32_t n_seqs) const;
    void graph_scratch(ggml_cgraph * gf, std::vector<size_t> & scratch) const;
    // the bytes per backend that the graphs take, with the growth of the scratch pools
    void ws_need(const std::vector<ws_graph> & graphs, uint32_t n_seqs, uint32_t n_cells, std::vector<int64_t> & need);
    // the settings of the context that its graphs depend on changed: the workspace is reserved again
    void graphs_changed();
    // the same if the change is one for the parts of the model
    void graph_parts_change(const std::function<void()> & change);

    // the device memory that the workspace may take while each sequence maps the cells of caps, per backend (INT64_MAX for the
    // host). with_tier: the tier gives up its own
    // ring: the weights give up theirs
    std::vector<int64_t> ws_budget(const std::vector<uint32_t> & caps, bool with_tier, bool ring = false);
    // what it starts from. everything that this context moves between the workspace, the cells and the tier stays in the sum:
    // read once per decode and per plan of the server
    struct device_memory {
        std::vector<int64_t> avail; // free, in the workspace and in the cells
        std::vector<int64_t> tier;
        std::vector<size_t>  pool;  // what the scratch pools hold
        std::vector<std::vector<size_t>> followers; // the workspaces of the kv_followers
    };
    std::unique_ptr<device_memory> dev_mem;
    const device_memory & device_memory_get();
    // the workspace that a kv follower needs with n_cells cells mapped
    void follower_need(uint32_t n_cells, std::vector<int64_t> & need);

    // gets a batch of n_rows rows of the pass all that it runs on, false on failure
    enum ws_mode {
        WS_AUTO,  // the workspace of its size
        WS_LARGE, // the prompt workspace
        WS_PROBE, // the one in place at startup
    };
    bool workspace_for(const prompt_pass & p, uint32_t n_rows, ws_mode mode, uint32_t n_ws = 0);
    void workspace_large(const prompt_pass & p, uint32_t n_rows, uint32_t n_ws);

    // while the compute buffers are freed, before anything else can take their memory: the weights give up theirs for a prompt workspace
    // that wants it, for any other one they are read again first. throws if they do not fit
    void ring_set(bool on);
    bool ring_own = false; // the prompt workspace of this context has the memory of the weights
    // what can be allocated on a device: the memory that the weights need again is not free
    size_t dev_free(ggml_backend_dev_t dev) const;
    void sched_reserve_now();

    // the sequences of the graphs of the current workspace
    uint32_t n_seqs_reserve() const;
    // the cells that the graphs of a generation (and of a context without ubatch_auto) are reserved for when each sequence maps
    // those of caps, 0 = the full context: in the steps of the KV growth, so that they are reserved again once per step
    uint32_t cells_reserve(const std::vector<uint32_t> & caps) const;
    // the small workspace holds the decode steps of this many sequences (not -np): set at the switch from a prompt,
    // grown when more sequences decode together (see small_seqs_grow)
    uint32_t sched_small_seqs = 1;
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

    // LLAMA_KV_GROW: each sequence has memory for its own cells only. a prompt maps the cells of each pass, a generation maps
    // them in steps. the caches of this context, with those of the followers
    llama_memory_caps kv_split(const std::vector<uint32_t> & seq_caps) const;
    // the cells mapped now
    std::vector<uint32_t> kv_caps() const;
    // the cells in use of all sequences, for the monitor
    uint32_t cells_used() const;
    // the device memory that seq_caps take beyond what is mapped
    std::map<ggml_backend_buffer_type_t, int64_t> kv_growth(const std::vector<uint32_t> & seq_caps) const;
    bool kv_set_caps(const std::vector<uint32_t> & seq_caps);
    // the same, and the tier gives back what they need
    bool kv_map(const std::vector<uint32_t> & seq_caps);
    // map want, or at least need: now, else with the next reservation, which frees the workspace and the tier for them
    void kv_request(const std::vector<uint32_t> & want, const std::vector<uint32_t> & need);
    std::vector<uint32_t> kv_want;
    std::vector<uint32_t> kv_need;
    // runs an operation on the memory that maps cells itself (llama_memory_map), with room for them
    void kv_op(const char * what, const std::function<void()> & op);
    void kv_room(const llama_memory_caps & caps);
    void kv_log(uint32_t cap_before, const llama_memory_bytes & before, int64_t t_start_us, const char * what) const;

    // the kept tier gives back what these graphs take beyond the memory that is free when each sequence maps the cells of caps.
    // released if it cannot
    void moe_hot_fit(const std::vector<ws_graph> & graphs, uint32_t n_seqs, uint32_t n_cells, const std::vector<uint32_t> & caps);
    // the memory that the prompt workspace leaves for the uploads ahead of the MoE stream (llama_moe_stream::ahead_size)
    size_t ahead_room() const;
    size_t ahead_scratch = 0; // the scratch memory that the graphs of the workspace take on its device
    int    ahead_query   = 0; // the memory of so many expert tensors counts as taken (ubatch_query_ahead)
    // releases it, false if there is none that is kept
    bool moe_hot_give_up(const char * why);
    // the shrunk GPU tier takes back the free memory of its devices (above its headroom)
    void moe_hot_regrow();
    // the tier gives back what these bytes need above the free memory. headroom: and leaves its own free
    void moe_hot_room(const std::map<ggml_backend_buffer_type_t, int64_t> & bytes, bool headroom);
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
    size_t state_seq_read_data (llama_io_read_i  & io, llama_seq_id seq_id, llama_state_seq_flags flags);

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
    // llama_kv_grow_due, llama_kv_trim
    bool kv_grow_due(llama_seq_id seq_id) const;
    void kv_trim();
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
    bool moe_hot_measure   = false; // the graph is measured as if there was no tier (graph_bytes)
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

    // ubatch_auto: the prompt workspace is reserved for a pass (prompt_ws), with up to ubatch_max rows
    bool     ubatch_auto       = false;
    uint32_t ubatch_max        = 0;     // n_ubatch of the params
    size_t   ubatch_margin     = 0;     // device memory left free
    uint32_t ubatch_min_embd   = 0;     // llama_set_n_ubatch_min_embd
    std::map<ggml_backend_dev_t, size_t> ubatch_dev_reserve; // llama_set_device_reserve
    // of a chunk of the second part of the prompts, and of a ubatch of the whole graph, in the workspace in place
    uint32_t n_ubatch_tail     = 0;
    uint32_t n_ubatch_all      = 0;

    // LLAMA_KV_GROW: the step of a generation in cells (0 = off), and how many more than those of its batch it maps
    uint32_t kv_grow_step    = 0;
    uint32_t kv_grow_ahead   = 64;
    // the cells the graphs in place were reserved for (cells_reserve), 0 = all
    uint32_t sched_res_cap   = 0;

    mutable std::vector<uint32_t> mon_kv_seq_used;
    mutable std::vector<uint32_t> mon_kv_seq_cap;

    // the MTP draft context of a target with LLAMA_KV_GROW follows the cap of the target (kv_lead), which plans the
    // memory of both
    llama_context * kv_lead = nullptr;
    std::vector<llama_context *> kv_followers;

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

    // main, mtp or draft
    const char * log_name() const;

public:
    void set_device_reserve(ggml_backend_dev_t dev, size_t size) {
        ubatch_dev_reserve[dev] = size;
        dev_mem.reset();
    }
    void set_n_ubatch_min_embd(uint32_t n) { ubatch_min_embd = n; }
    uint32_t n_ubatch_max() const { return ubatch_auto ? ubatch_max : cparams.n_ubatch; }
    uint32_t ubatch_query(const llama_prompt_pass & pass, uint32_t n_rows_max, uint32_t n_rows_batch);
    void     ubatch_query_start() { dev_mem.reset(); }
    // LLAMA_WEIGHT_RING: the prompt passes of this context may take the memory of the weights
    bool ring_offered() const;
    void ring_end();
    uint32_t ubatch_query_ahead(const llama_prompt_pass & pass, uint32_t n_rows_max, int n);
    int32_t  prefill_ahead() const { return moe_stream ? moe_stream->ahead_used() : 0; }
    int32_t  prefill_ahead_max() const { return moe_stream && moe_stream->ahead_size(1, 0) > 0 ? moe_stream->ahead_max() : 0; }
    void     set_prefill_ahead_max(int32_t n) { if (moe_stream) { moe_stream->set_ahead_max(n); } }
    uint32_t ubatch_prepare(const llama_prompt_pass & pass, uint32_t n_rows, uint32_t n_rows_ws);
    uint32_t ubatch_reserved(uint32_t * n_seqs) const;
    int32_t  ubatch_measure(uint32_t n_cells, uint32_t n_ubatch, ggml_backend_dev_t * devs, size_t * sizes, int32_t n_max);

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

    llama_kv_cache_dsv4 * get_kv_dsv4() const;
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
