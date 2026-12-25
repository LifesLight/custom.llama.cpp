#pragma once

#include "llama-kv-cache.h"
#include "llama-kv-cache-iswa.h"

#include <cstdint>
#include <map>
#include <memory>
#include <unordered_map>
#include <vector>

// DS4.1 attention of a ubatch with up to this many tokens per stream gathers the keys per query (the window repeated
// for each query, plus its top-k rows): its memory grows with the tokens and the window cells in view, so a workspace
// reserved for more tokens per stream (the dense path) does not hold it
static constexpr uint32_t LLAMA_DSV4_GATHER_SEQ_TOKENS = 32;

enum llama_dsv4_ced_mode {
    LLAMA_DSV4_CED_FULL     = 0,
    LLAMA_DSV4_CED_ENC_ONLY = 1,
    LLAMA_DSV4_CED_DEC_ONLY = 2,
};

struct llama_dsv4_ced_plan {
    llama_dsv4_ced_mode mode = LLAMA_DSV4_CED_FULL;

    // [n_layer] first token index within the ubatch [0 .. n_tokens] that needs
    // SWA K projection (k_start) / full attention+FFN output (o_start) at layer il.
    // Empty = unpruned (all tokens run at all decoder layers).
    std::vector<int32_t> k_start;
    std::vector<int32_t> o_start;

    // Host pointers for LLAMA_DSV4_CED_DEC_ONLY ubatch inputs.
    const float  * dec_h_enc    = nullptr; // [n_tokens * hc_mult * n_embd]
    const float  * dec_pre_prev = nullptr; // [n_tokens * hc_mult]
    const int8_t * dec_is_embd  = nullptr; // [n_tokens] (0 = text, 1 = embedding/VL)
    bool dec_has_vl = false;
    bool dec_all_vl = false;

    // DSpark layer_inp extraction bounds inside [0 .. n_tokens):
    // -1 = normal (all rows), [0 .. n_tokens) = slice [li_start, n_tokens), >= n_tokens = skip
    int32_t li_start      = -1;
    int64_t li_dst_offset = 0;

    // LLAMA_DSV4_CED_ENC_ONLY: max trailing tokens per sequence exported to host ring (0 = all)
    uint32_t tail_keep_max = 0;

    // LLAMA_DSV4_CED_ENC_ONLY: read-only global KV replay (no writes to kv_csa/kv_hca or mirrors)
    bool comp_read_only = false;
};

bool llama_dsv41_ced_env_enabled();
bool llama_dsv41_swa_rollback_env_enabled();

class llama_dsv4_comp_state {
public:
    using stream_copy_info = llama_kv_cache::stream_copy_info;

    stream_copy_info sc_info;

    llama_dsv4_comp_state(
            const llama_model & model,
                         bool   no_alloc,
                         bool   offload,
                         bool   unified,
                     uint32_t   n_seq_max,
                     uint32_t   ratio,
                     uint32_t   state_size,
                     uint32_t   n_embd_state,
                     uint32_t   n_rs_seq,
                   const char * name,
        const llama_memory_i::layer_filter_cb & filter);

    void clear(llama_seq_id seq_id, bool data);
    void seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, uint32_t rs_idx_src);
    void apply_copies(const stream_copy_info & sc_info) const;

    // the stream of each sequence, owned by the DSV4 cache (seq_stream_swap)
    void set_seq_map(const std::vector<uint32_t> * map) { seq_map = map; }
    // exchange the contents of two streams (with their rollback snapshots)
    void swap_streams(uint32_t sa, uint32_t sb);

    uint32_t get_ratio()      const;
    bool     is_overlap()     const; // V4 CSA: state holds 2*ratio rows of 2x width
    uint32_t get_state_size() const;
    uint32_t get_n_stream()   const;
    uint32_t get_n_rs_seq()   const;
    uint32_t get_n_rows()     const;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const;

    void state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags, const std::vector<uint32_t> & rs_idx) const;
    void state_read (llama_io_read_i  & io, llama_seq_id seq_id, llama_state_seq_flags flags);

    ggml_tensor * get_kv       (ggml_context * ctx, int32_t il) const;
    ggml_tensor * get_score    (ggml_context * ctx, int32_t il) const;
    ggml_tensor * get_kv_all   (ggml_context * ctx, int32_t il) const;
    ggml_tensor * get_score_all(ggml_context * ctx, int32_t il) const;

    ggml_tensor * cpy_kv   (ggml_context * ctx, ggml_tensor * cur, ggml_tensor * idxs, int32_t il) const;
    ggml_tensor * cpy_score(ggml_context * ctx, ggml_tensor * cur, ggml_tensor * idxs, int32_t il) const;

private:
    struct layer {
        uint32_t il;

        ggml_tensor * kv;
        ggml_tensor * score;

        std::vector<ggml_tensor *> kv_stream;
        std::vector<ggml_tensor *> score_stream;
    };

    const uint32_t ratio;
    const uint32_t state_size;
    const uint32_t n_embd_state;
    const uint32_t n_stream;
    const uint32_t n_rs_seq;

    const std::vector<uint32_t> * seq_map = nullptr;

    llama_memory_bufs ctxs_bufs;

    std::vector<layer> layers;

    std::unordered_map<int32_t, int32_t> map_layer_ids;

    size_t total_size() const;
};

//
// llama_kv_cache_dsv4
//

// DSV4 uses a normal raw/SWA token cache plus compressed K-only block caches.
// The compressed caches are storage only; DSV4-specific visibility and block
// planning are handled by llama_kv_cache_dsv4_context / llm_graph_input_dsv4.
// FIXME: currently the cache only supports non-unified mode even if unified flag is passed
// FIXME: we currently conflate token_pos and buffer contents. See https://github.com/ggml-org/llama.cpp/pull/25521#discussion_r3558173819

class llama_kv_cache_dsv4 : public llama_memory_i {
public:
    llama_kv_cache_dsv4(
            const llama_model & model,
                         bool   no_alloc,
                    ggml_type   type_k,
                    ggml_type   type_v,
                         bool   v_trans,
                         bool   offload,
                         bool   swa_full,
                         bool   unified,
                     uint32_t   kv_size,
                     uint32_t   n_seq_max,
                     uint32_t   n_ubatch,
                     uint32_t   n_rs_seq,
        const layer_filter_cb & filter,
        const  layer_reuse_cb & reuse);

    ~llama_kv_cache_dsv4() = default;

    //
    // llama_memory_i
    //

    llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) override;

    llama_memory_context_ptr init_batch_ced(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all,
            bool enc_only);

    llama_memory_context_ptr init_dec_only(
            llama_seq_id seq_id,
            std::vector<llama_ubatch> ubatches,
            std::vector<llama_dsv4_ced_plan> ced_plans);

    llama_memory_context_ptr init_enc_replay(
            llama_seq_id seq_id,
            llama_pos target_pos,
            llama_pos p_h_min,
            llama_batch_allocr & balloc,
            uint32_t n_ubatch);

    void swa_rollback_prepare(llama_seq_id seq_id, llama_pos target_pos);
    void set_replay_pos_max(llama_seq_id seq_id, llama_pos pos);
    llama_pos get_replay_pos_max(llama_seq_id seq_id) const;
    llama_pos get_replay_cutoff(llama_seq_id seq_id) const;
    void clear_replay_cutoff(llama_seq_id seq_id);
    llama_pos seq_swa_pos_max(llama_seq_id seq_id) const;

    llama_memory_context_ptr init_full_enc_only();
    llama_memory_context_ptr init_full_dec_only();

    llama_memory_context_ptr init_full() override;

    llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) override;

    bool get_can_shift() const override;

    llama_graph_parts        get_graph_parts(const llama_cparams & cparams) const override;
    llama_memory_context_ptr init_full_part(llama_graph_part part) override;
    bool                     pads_prompts() const override;
    llama_pos                seq_replay_max(llama_seq_id seq_id) const override { return get_replay_cutoff(seq_id); }

    bool     is_sparse() const override;
    uint32_t get_cap() const override;
    uint32_t get_max_stream_cap() const override;
    bool     get_can_cap() const override;
    void     split_caps(const std::vector<uint32_t> & seq_caps, llama_memory_caps & out) const override;
    uint32_t get_seq_cap(llama_seq_id seq_id) const override;
    uint32_t get_seq_cells_end(llama_seq_id seq_id) const override;
    uint32_t get_cells_end() const override;

    void clear(bool data) override;

    bool seq_rm  (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1) override;
    void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) override;
    void seq_keep(llama_seq_id seq_id)                                                          override;
    void seq_add (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, llama_pos shift) override;
    void seq_div (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, int d) override;

    llama_pos seq_pos_min(llama_seq_id seq_id) const override;
    llama_pos seq_pos_max(llama_seq_id seq_id) const override;

    int32_t seq_stream(llama_seq_id seq_id) const override;
    void    seq_stream_swap(llama_seq_id seq_id_a, llama_seq_id seq_id_b) override;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override;

    void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const override;
    void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) override;

    //
    // llama_kv_cache_dsv4 specific API
    //

    // the stream of each sequence in the compressed caches and states (the token caches keep their own copy)
    const std::vector<uint32_t> & get_seq_map() const { return seq_map; }
    uint64_t get_stream_swap_gen() const { return stream_swap_gen; }

    llama_kv_cache_iswa * get_raw() const;
    llama_kv_cache      * get_csa() const;
    llama_kv_cache      * get_hca() const;
    llama_kv_cache      * get_lid() const;
    llama_dsv4_comp_state * get_csa_state() const;
    llama_dsv4_comp_state * get_hca_state() const;
    llama_dsv4_comp_state * get_lid_state() const;

    // layer whose compressed-KV storage `il` reads, -1 = no compressed KV
    int32_t get_comp_read_layer(int32_t il) const;

    uint32_t get_n_rs_seq() const;
    const std::vector<uint32_t> & get_rs_idx() const;
    void update_rs_for_ubatch (const llama_ubatch & ubatch);
    void update_rs_for_ubatches(const std::vector<llama_ubatch> & ubatches);

    // copy the sources into their mirrors after a state read
    void refill_comp_mirrors();

    // CED (Causal Encoder-Decoder) API for DeepSeek-V4.1
    bool      ced_enabled() const;
    int32_t   get_ced_dec_layer() const;
    uint32_t  get_ced_n_swa() const;
    uint32_t  get_ced_hc_mult() const;
    uint32_t  get_ced_n_embd() const;
    uint32_t  get_ced_tail_cap() const;
    uint32_t  get_ced_pending_tail_tokens() const;
    uint32_t  get_ced_dec_ubatch_cap() const;
    void      ced_ensure_tail_cap(uint32_t min_cap);

    bool      ced_has_deferred(llama_seq_id seq_id = -1) const;
    llama_pos seq_dec_pos_max(llama_seq_id seq_id) const;
    void      ced_reset_dec_seq(llama_seq_id seq_id);
    void      ced_clear_tail(llama_seq_id seq_id, bool free_mem = false);
    void      ced_trim_tail_after(llama_seq_id seq_id, llama_pos pos_max_keep);

    void ced_push_tail(
            llama_seq_id seq_id,
            const float     * h_enc,
            const float     * pre_prev,
            const llama_pos * pos,
            const int8_t    * is_embd,
            uint32_t          n_tokens);

    void ced_extract_tail_range(
            llama_seq_id seq_id,
            llama_pos    p_start,
            std::vector<float>     & out_h,
            std::vector<float>     & out_pre,
            std::vector<llama_pos> & out_pos,
            std::vector<int8_t>    & out_is_embd) const;

    void ced_compute_layer_bounds(
            llama_pos p_enc,
            llama_pos dec_pos_max,
            llama_pos p_out_min,
            const std::vector<llama_pos> & p_li_min,
            std::vector<llama_pos> & K_min,
            std::vector<llama_pos> & O_min) const;

    void ced_map_chunk_bounds(
            const llama_pos * chunk_pos,
            uint32_t n_chunk,
            const std::vector<llama_pos> & K_min,
            const std::vector<llama_pos> & O_min,
            std::vector<int32_t> & k_start,
            std::vector<int32_t> & o_start) const;

private:
    friend class llama_kv_cache_dsv4_context;

    struct ced_seq_tail {
        uint32_t head  = 0;
        uint32_t count = 0;
        std::vector<float>     h_enc;    // [cap * hc_mult * n_embd]
        std::vector<float>     pre_prev; // [cap * hc_mult]
        std::vector<llama_pos> pos;      // [cap]
        std::vector<int8_t>    is_embd;  // [cap]
    };

    llama_hparams hparams_raw;
    llama_hparams hparams_csa;
    llama_hparams hparams_hca;
    llama_hparams hparams_lid;

    const uint32_t n_seq_max;
    const uint32_t n_rs_seq;

    bool pad = true; // LLAMA_DSV4_PAD=0: prompts of different lengths are not padded, for comparisons

    int32_t  ced_dec_layer = -1;
    uint32_t ced_n_layer   = 0;
    uint32_t ced_n_swa     = 0;
    uint32_t ced_hc_mult   = 0;
    uint32_t ced_n_embd    = 0;
    uint32_t ced_tail_cap  = 0;
    std::vector<ced_seq_tail> ced_tails;

    std::vector<uint32_t> rs_idx;

    // [n_seq_max] largest rollback whose snapshot the last ubatch of the seq wrote: snapshot d is
    // exact for d <= n tokens of the seq in that ubatch (d == n is the state before the ubatch)
    std::vector<uint32_t> rs_max;

    std::vector<uint32_t> seq_map;
    uint64_t stream_swap_gen = 0;

    // temporary seq_pos_max override during SWA rollback reservation (after kv_swa is cleared)
    std::vector<llama_pos> replay_pos_max;

    // per-sequence fused SWA replay boundary (-1 = none; tokens with pos <= replay_cutoff[s] replay SWA/state without writing global KV or compressed caches)
    std::vector<llama_pos> replay_cutoff;

    // [n_layer] storage layer -> layer whose rows it holds (itself, or the source of a mirror)
    std::vector<int32_t> comp_il_src;

    // [n_layer] layer -> layer whose compressed-KV storage it reads (itself, its V4.1 kv source or a mirror), -1 = none
    std::vector<int32_t> comp_read;

    bool comp_mirrors_stale = false;

    std::unique_ptr<llama_kv_cache_iswa> kv_raw;
    std::unique_ptr<llama_kv_cache>      kv_raw_dec; // CED decoder SWA layers (>= ced_dec_layer), nullptr when CED disabled
    std::unique_ptr<llama_kv_cache>      kv_csa;
    std::unique_ptr<llama_kv_cache>      kv_hca;
    std::unique_ptr<llama_kv_cache>      kv_lid;
    std::unique_ptr<llama_dsv4_comp_state> csa_state;
    std::unique_ptr<llama_dsv4_comp_state> hca_state;
    std::unique_ptr<llama_dsv4_comp_state> lid_state;

    void clear_compressed(llama_seq_id seq_id, bool data);

    // the caches of the compressed rows, with the cells per row
    std::vector<std::pair<llama_kv_cache *, uint32_t>> comp_caches() const;
};

// DSV4 raw attention only uses the SWA half of kv_raw. The base half is kept
// for generic ISWA bookkeeping, but it has no DSV4 layers to expose here.
class llama_kv_cache_dsv4_raw_context : public llama_memory_context_i {
public:
    using slot_info_vec_t = llama_kv_cache::slot_info_vec_t;

    llama_kv_cache_dsv4_raw_context(llama_kv_cache_iswa * kv, llama_kv_cache * kv_dec, int32_t ced_dec_layer, llama_dsv4_ced_mode reserve_mode = LLAMA_DSV4_CED_FULL);

    llama_kv_cache_dsv4_raw_context(
            llama_kv_cache_iswa * kv,
            llama_kv_cache * kv_dec,
            int32_t ced_dec_layer,
            llama_context * lctx,
            bool optimize);

    llama_kv_cache_dsv4_raw_context(
            llama_kv_cache_iswa * kv,
            llama_kv_cache * kv_dec,
            int32_t ced_dec_layer,
            slot_info_vec_t sinfos_base_write,
            slot_info_vec_t sinfos_swa_write,
            slot_info_vec_t sinfos_swa_read,
            slot_info_vec_t sinfos_dec_write,
            slot_info_vec_t sinfos_dec_read,
            std::vector<llama_ubatch> ubatches,
            std::vector<llama_ubatch> ubatches_write,
            std::vector<llama_ubatch> ubatches_dec_write,
            std::vector<llama_ubatch> ubatches_base_write = {},
            std::vector<int32_t> base_idx_for_u = {});

    bool next() override;
    bool apply() override;

    llama_memory_status get_status() const override;
    const llama_ubatch & get_ubatch() const override;

    bool     has_enc() const;
    bool     has_dec() const;
    uint32_t get_n_kv() const;
    uint32_t get_n_kv_dec() const;
    uint32_t get_n_write() const;
    uint32_t get_n_write_dec() const;

    ggml_tensor * get_k(ggml_context * ctx, int32_t il) const;
    ggml_tensor * cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il) const;

    ggml_tensor * build_input_k_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const;
    ggml_tensor * build_input_k_idxs_dec(ggml_context * ctx, const llama_ubatch & ubatch) const;
    std::vector<ggml_tensor *> get_k_rot() const;

    void set_input_k_idxs(ggml_tensor * dst) const;
    void set_input_k_idxs_dec(ggml_tensor * dst) const;
    void set_input_attn_mask(const llm_attn_mask & attn_mask, const llama_ubatch * ubatch, bool causal_attn) const;
    void set_input_attn_mask_dec(const llm_attn_mask & attn_mask, const llama_ubatch * ubatch, bool causal_attn) const;

    // token history of the raw (window) cells, for host-side n-gram hashing (deepseek41 Engram)
    void get_prev_tokens(const llama_ubatch & ubatch, uint32_t n, std::vector<llama_token> & res) const;

private:
    size_t i_next = 0;

    llama_kv_cache * kv_swa = nullptr;
    llama_kv_cache * kv_dec = nullptr;
    int32_t ced_dec_layer   = -1;

    slot_info_vec_t sinfos_write;
    slot_info_vec_t sinfos_read;
    slot_info_vec_t sinfos_dec_write;
    slot_info_vec_t sinfos_dec_read;
    std::vector<llama_ubatch> ubatches;
    std::vector<llama_ubatch> ubatches_write;
    std::vector<llama_ubatch> ubatches_dec_write;
    std::vector<llama_ubatch> ubatches_base_write;
    std::vector<int32_t>      base_idx_for_u;

    const llama_memory_context_ptr ctx_base_mem;
    const llama_memory_context_ptr ctx_swa_mem;
    const llama_memory_context_ptr ctx_dec_mem;

    uint32_t n_kv     = 0;
    uint32_t n_kv_dec = 0;

    const llama_memory_status status;
};

// DSV4 compressed KV rows are graph outputs, not normal token KV writes.
// Keep a small context that exposes K tensors without generic apply() semantics.
class llama_kv_cache_dsv4_comp_context {
public:
    using slot_info_vec_t = llama_kv_cache::slot_info_vec_t;

    llama_kv_cache_dsv4_comp_context(llama_kv_cache * kv, bool single_stream = false);

    llama_kv_cache_dsv4_comp_context(
            llama_kv_cache * kv,
            slot_info_vec_t sinfos,
            std::vector<llama_ubatch> ubatches);

    bool next();

    uint32_t get_n_kv() const;

    // the graph of the current ubatch reads the first n_rows rows of its streams (llama_kv_cache::read_cells)
    void read_rows(uint32_t n_rows);

    ggml_tensor * get_k(ggml_context * ctx, int32_t il) const;
    ggml_tensor * cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il) const;

    std::vector<ggml_tensor *> get_k_rot() const;

private:
    llama_kv_cache * kv;

    size_t i_cur = 0;
    slot_info_vec_t sinfos;
    std::vector<llama_ubatch> ubatches;

    uint32_t n_kv;
};

class llama_kv_cache_dsv4_context : public llama_memory_context_i {
public:
    using slot_info_vec_t = llama_kv_cache::slot_info_vec_t;
    using stream_copy_info = llama_kv_cache::stream_copy_info;

    struct comp_plan {
        // Per-ubatch recipe for updating compressor state, committing completed
        // compressed rows, and masking the compressed attention source.

        // APE row ids, i.e. pos % ratio, for the compressor-state updates.
        std::vector<int32_t> state_pos;

        // Current-ubatch source row ids and unique persistent-state
        // destination row ids for deterministic ring-state updates.
        std::vector<int32_t> state_persist_src_idxs;
        std::vector<int32_t> state_persist_dst_idxs;

        // Device-side rollback restore copies snapshot planes back to the
        // current compressor-state plane before the graph reads it.
        std::vector<int32_t> state_restore_src_idxs;
        std::vector<int32_t> state_restore_dst_idxs;

        // Device-side rollback snapshots copy rows from the graph-local
        // [persistent_state | current_ubatch_scratch] tensor into rollback
        // planes after the graph has computed current-token compressor state.
        std::vector<int32_t> state_snapshot_src_idxs;
        std::vector<int32_t> state_snapshot_dst_idxs;

        // Flattened source row ids used for state-backed commits. Source rows
        // index the graph-local [persistent_state | current_ubatch_scratch]
        // tensor. For overlapped compression the first half is previous rows
        // and the second half is current rows; a final synthetic zero/-inf row
        // may be addressed for the first block's previous half.
        std::vector<int32_t> state_read_idxs;

        // Final compressed-cache row ids written by state-backed commits.
        // A non-boundary CSA/LID decode step can target a masked scratch row.
        std::vector<int64_t> state_write_idxs;

        // RoPE positions for state-backed commits.
        std::vector<int32_t> state_write_pos;

        // Number of completed compressed rows visible for each query token.
        std::vector<int32_t> n_visible;

        // Number of streams used by the attention graph for this ubatch.
        int64_t n_stream = 1;

        // Graph-width for compressed rows. This can be larger than n_visible
        // so masked padding rows do not force a new graph at every CSA block.
        int64_t n_kv = 0;
    };

    llama_kv_cache_dsv4_context(llama_memory_status status);

    llama_kv_cache_dsv4_context(
            llama_kv_cache_dsv4 * kv,
            llama_dsv4_ced_mode reserve_mode = LLAMA_DSV4_CED_FULL);

    llama_kv_cache_dsv4_context(
            llama_kv_cache_dsv4 * kv,
            llama_context * lctx,
            bool optimize,
            stream_copy_info sc_info_csa,
            stream_copy_info sc_info_hca,
            stream_copy_info sc_info_lid);

    llama_kv_cache_dsv4_context(
            llama_kv_cache_dsv4 * kv,
            slot_info_vec_t sinfos_raw_base_write,
            slot_info_vec_t sinfos_raw_swa_write,
            slot_info_vec_t sinfos_raw_swa_read,
            slot_info_vec_t sinfos_raw_dec_write,
            slot_info_vec_t sinfos_raw_dec_read,
            std::vector<llama_ubatch> ubatches,
            std::vector<llama_ubatch> ubatches_raw,
            std::vector<llama_ubatch> ubatches_dec,
            std::vector<llama_dsv4_ced_plan> ced_plans,
            std::vector<llama_ubatch> ubatches_base = {},
            std::vector<int32_t> base_idx_for_u = {});

    // DEC_ONLY constructor
    llama_kv_cache_dsv4_context(
            llama_kv_cache_dsv4 * kv,
            slot_info_vec_t sinfos_raw_dec_write,
            slot_info_vec_t sinfos_raw_dec_read,
            std::vector<llama_ubatch> ubatches,
            std::vector<comp_plan> plans_hca,
            std::vector<llama_dsv4_ced_plan> ced_plans);

    // ENC_REPLAY constructor (SWA-only write, read-only global KV, optional csa_state persist)
    llama_kv_cache_dsv4_context(
            llama_kv_cache_dsv4 * kv,
            slot_info_vec_t sinfos_raw_swa_write,
            slot_info_vec_t sinfos_raw_swa_read,
            std::vector<llama_ubatch> ubatches,
            std::vector<llama_ubatch> ubatches_raw,
            std::vector<comp_plan> plans_csa,
            std::vector<comp_plan> plans_hca,
            std::vector<llama_dsv4_ced_plan> ced_plans);

    virtual ~llama_kv_cache_dsv4_context();

    //
    // llama_memory_context_i
    //

    bool next()  override;
    bool apply() override;

    llama_memory_status  get_status() const override;
    const llama_ubatch & get_ubatch() const override;

    //
    // llama_kv_cache_dsv4_context specific API
    //

    const llama_kv_cache_dsv4_raw_context * get_raw() const;
    const llama_kv_cache_dsv4_comp_context * get_csa() const;
    const llama_kv_cache_dsv4_comp_context * get_hca() const;
    const llama_kv_cache_dsv4_comp_context * get_lid() const;
    const llama_dsv4_comp_state       * get_csa_state() const;
    const llama_dsv4_comp_state       * get_hca_state() const;
    const llama_dsv4_comp_state       * get_lid_state() const;

    const comp_plan & get_csa_plan() const;
    const comp_plan & get_hca_plan() const;
    const comp_plan & get_lid_plan() const;

    const comp_plan & get_csa_plan(const llama_ubatch & ubatch) const;
    const comp_plan & get_hca_plan(const llama_ubatch & ubatch) const;
    const comp_plan & get_lid_plan(const llama_ubatch & ubatch) const;

    const llama_dsv4_ced_plan & get_ced_plan() const;

    int32_t get_comp_read_layer(int32_t il) const;
    uint64_t get_stream_swap_gen() const;

private:
    size_t i_next = 0;

    std::vector<llama_ubatch> ubatches;

    std::vector<comp_plan> plans_csa;
    std::vector<comp_plan> plans_hca;
    std::vector<comp_plan> plans_lid;
    std::vector<llama_dsv4_ced_plan> ced_plans;

    const std::unique_ptr<llama_kv_cache_dsv4_raw_context> ctx_raw;
    const llama_memory_context_ptr ctx_csa_mem;
    const llama_memory_context_ptr ctx_hca_mem;
    const llama_memory_context_ptr ctx_lid_mem;

    const std::unique_ptr<llama_kv_cache_dsv4_comp_context> ctx_csa;
    const std::unique_ptr<llama_kv_cache_dsv4_comp_context> ctx_hca;
    const std::unique_ptr<llama_kv_cache_dsv4_comp_context> ctx_lid;

    llama_dsv4_comp_state * csa_state = nullptr;
    llama_dsv4_comp_state * hca_state = nullptr;
    llama_dsv4_comp_state * lid_state = nullptr;

    stream_copy_info sc_info_csa;
    stream_copy_info sc_info_hca;
    stream_copy_info sc_info_lid;

    bool reserve_plans = false;
    bool update_rs_on_apply = false;
    llama_dsv4_ced_mode reserve_mode = LLAMA_DSV4_CED_FULL;
    mutable comp_plan reserve_plan_csa;
    mutable comp_plan reserve_plan_hca;
    mutable comp_plan reserve_plan_lid;
    llama_dsv4_ced_plan default_ced_plan;

    const llama_memory_status status;

    llama_kv_cache_dsv4 * kv = nullptr;
};
