#pragma once

#include "llama-batch.h"
#include "llama-graph.h"
#include "llama-memory.h"

#include <map>
#include <set>
#include <vector>

//
// llama_memory_recurrent
//

// TODO: extract the cache state used for graph computation into llama_memory_recurrent_context_i
//       see the implementation of llama_kv_cache_context_i for an example how to do it
class llama_memory_recurrent : public llama_memory_i {
public:
    llama_memory_recurrent(
            const llama_model & model,
                         bool   no_alloc,
                    ggml_type   type_r,
                    ggml_type   type_s,
                         bool   offload,
                     uint32_t   mem_size,
                     uint32_t   n_seq_max,
                     uint32_t   n_rs_seq,
                         bool   rs_replay,
        const layer_filter_cb & filter,
                         bool   rs_tape = false,
                         bool   per_seq = false);

    ~llama_memory_recurrent() = default;

    //
    // llama_memory_i
    //

    llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) override;

    llama_memory_context_ptr init_full() override;

    llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) override;

    void clear(bool data) override;

    bool seq_rm  (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1) override;
    void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) override;
    void seq_keep(llama_seq_id seq_id)                                                          override;
    void seq_add (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, llama_pos shift) override;
    void seq_div (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, int d) override;

    llama_pos seq_pos_min(llama_seq_id seq_id) const override;
    llama_pos seq_pos_max(llama_seq_id seq_id) const override;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override;

    bool prepare(const std::vector<llama_ubatch> & ubatches);

    // find a contiguous slot of memory cells and emplace the ubatch there
    bool find_slot(const llama_ubatch & ubatch);

    bool get_can_shift() const override;

    // per_seq: a cell per sequence, the one of its stream (llama_memory_i::seq_stream_swap moves the contents), so
    // the sequences of a ubatch (consecutive streams) are in consecutive cells. the states of a cell are contiguous
    // per buffer, and with LLAMA_KV_GROW a sparse buffer maps only the cells in use (set_seqs_mapped)
    bool    per_seq_cells() const { return per_seq; }
    int32_t seq_cell(llama_seq_id seq_id) const;
    // exchange the cells of two sequences, contents included
    void    seq_cell_swap(llama_seq_id seq_id_a, llama_seq_id seq_id_b);
    // map the cells of the sequences in want (indexed by seq_id) and the cells in use, unmap the others.
    // false if out of memory (unchanged)
    bool    set_seqs_mapped(const std::vector<bool> & want);
    bool    seq_mapped(llama_seq_id seq_id) const;
    // the device memory a mapped cell takes, by buffer type (none if not sparse)
    void    get_seq_bytes(std::map<ggml_backend_buffer_type_t, size_t> & out) const override;
    bool    is_sparse() const override { return !ctxs_bufs.sparse.empty(); }

    // state write/load

    void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const override;
    void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) override;

    uint32_t head = 0; // the location where the batch will be placed in the cache (see find_slot())
    uint32_t size = 0; // total number of cells, shared across all sequences
    uint32_t used = 0; // used cells (i.e. at least one seq_id)

    // number of recurrent-state snapshots per seq for rollback; tensors are widened to (1 + n_rs_seq) groups
    uint32_t n_rs_seq = 0;

    // per-seq rollback index
    std::vector<uint32_t> rs_idx;

    // rs_tape: the S state has no snapshot planes. a cell keeps its state from before the last ubatch of up to
    // n_rs_seq + 1 tokens plus that ubatch's delta-net inputs (k, v, g, beta per token), and the next graph replays the
    // tokens that were kept. the R (conv) state keeps its snapshot planes
    bool     rs_tape = false;
    uint32_t n_tape  = 0; // floats per token of the tape
    // deferred commit: keep one state plane plus the inputs of the last ubatch, replay the accepted part in the next ubatch
    bool rs_replay = false;

    void set_rs_idx(llama_seq_id seq_id, uint32_t idx);

    // computed before each graph build
    uint32_t n = 0;

    // first zero-ed state
    int32_t rs_z = -1;

    // TODO: optimize for recurrent state needs
    struct mem_cell {
        llama_pos pos  = -1;
        int32_t   src  = -1; // used to know where states should be copied from
        int32_t   src0 = -1; // like src, but only used when setting the inputs (allowing to copy once)
        int32_t   tail = -1;

        // largest rollback whose snapshot the last ubatch guarantees: a ubatch of n <= n_rs_seq + 1 tokens
        // writes snapshots 0..n-1, a longer one only guarantees the final state (ggml_ssm_scan)
        uint32_t rs_max = 0;

        // rs_tape: tokens recorded on the tape of this cell, how many of them the state still has to replay, and the
        // count the current graph replays (set by find_slot, read when setting the inputs)
        uint32_t tape_n    = 0;
        uint32_t tape_keep = 0;
        uint32_t n_replay  = 0;
        // rs_replay: valid tokens in the pending rows, and the pending tokens the current ubatch replays
        uint32_t rs_pend = 0;
        uint32_t rs_rep  = 0;

        std::set<llama_seq_id> seq_id;

        bool has_seq_id(const llama_seq_id & id) const {
            return seq_id.find(id) != seq_id.end();
        }

        bool is_empty() const {
            return seq_id.empty();
        }

        bool is_same_seq(const mem_cell & other) const {
            return seq_id == other.seq_id;
        }
    };

    std::vector<mem_cell> cells;

    // per layer
    std::vector<ggml_tensor *> r_l;
    std::vector<ggml_tensor *> s_l;
    // a second conv history that must stay replicated across devices, so it cannot share the r row
    std::vector<ggml_tensor *> p_l;
    // rs_tape: [n_tape, n_rs_seq + 1, mem_size], token rows of a cell
    std::vector<ggml_tensor *> t_l;
    // rs_replay pending gdn inputs: k, v, and the gates then the betas
    std::vector<ggml_tensor *> spk_l;
    std::vector<ggml_tensor *> spv_l;
    std::vector<ggml_tensor *> spgb_l;

private:
    //const llama_model & model;
    const llama_hparams & hparams;

    const uint32_t n_seq_max = 1;

    // ggml contexts for the RS cache along with the allocated backend buffers:
    llama_memory_bufs ctxs_bufs;

    // per_seq: the tensors of a buffer, R [n_embd_r, n_layer_buf, (1 + n_rs_seq)*size] (plane-major, as the layer
    // views index it), S [n_embd_s, n_layer_buf, size] and the tape [n_tape, n_tok, n_layer_buf, size]. the layer
    // tensors are views into them
    struct cell_store {
        ggml_backend_buffer_t buf = nullptr;
        ggml_tensor * r = nullptr;
        ggml_tensor * s = nullptr;
        ggml_tensor * t = nullptr;
    };
    bool per_seq = false;
    std::vector<cell_store> stores;
    std::vector<uint32_t> seq_to_cell;
    std::vector<bool>     cell_mapped;

    // the (offset, size) ranges of cell c in the buffer of store st
    void cell_ranges(const cell_store & st, uint32_t c, std::vector<size_t> & out) const;
    bool map_cells(const std::vector<bool> & want);
    void cell_copy(uint32_t src, uint32_t dst);
    void cell_swap_data(uint32_t ca, uint32_t cb);

    // true if no layers - can happen if the layer filter removes all layers
    bool is_empty() const;

    size_t total_size() const;

    size_t size_r_bytes() const;
    size_t size_s_bytes() const;
    size_t size_p_bytes() const;
    size_t size_t_bytes() const;

    void state_write_meta(llama_io_write_i & io, const std::vector<std::pair<uint32_t, uint32_t>> & cell_ranges, llama_seq_id seq_id = -1) const;
    // tape_cells (rs_tape): the plane 0 row of each written cell and the tape tokens it keeps
    void state_write_data(llama_io_write_i & io, const std::vector<std::pair<uint32_t, uint32_t>> & cell_ranges,
            const std::vector<std::pair<uint32_t, uint32_t>> & tape_cells) const;

    bool state_read_meta(llama_io_read_i & io, uint32_t cell_count, llama_seq_id dest_seq_id = -1);
    bool state_read_data(llama_io_read_i & io, uint32_t cell_count);

    // rs_tape: the kept tape tokens of the written cells, after the data
    void state_write_tape(llama_io_write_i & io, const std::vector<std::pair<uint32_t, uint32_t>> & tape_cells) const;
    bool state_read_tape (llama_io_read_i  & io, uint32_t cell_count);

    void state_clear(llama_seq_id seq_id, uint32_t cell_head, uint32_t cell_count);
};

class llama_memory_recurrent_context : public llama_memory_context_i {
public:
    // used for errors
    llama_memory_recurrent_context(llama_memory_status status);

    // used to create a full-cache or update context
    llama_memory_recurrent_context(
            llama_memory_recurrent * mem);

    // used to create a batch processing context from a batch
    llama_memory_recurrent_context(
            llama_memory_recurrent * mem,
            std::vector<llama_ubatch> ubatches);

    virtual ~llama_memory_recurrent_context();

    //
    // llama_memory_context_i
    //

    bool next()  override;
    bool apply() override;

    llama_memory_status  get_status() const override;
    const llama_ubatch & get_ubatch() const override;

    //
    // llama_memory_recurrent_context specific API
    //

    uint32_t get_n_rs() const;
    uint32_t get_head() const;
    int32_t  get_rs_z() const;
    uint32_t get_size() const;
    bool     get_rs_in_place() const; // every state of the ubatch is read from its own cell

    ggml_tensor * get_r_l(int32_t il) const;
    ggml_tensor * get_s_l(int32_t il) const;
    ggml_tensor * get_p_l(int32_t il) const;
    // rs_tape only, nullptr otherwise
    ggml_tensor * get_t_l(int32_t il) const;
    ggml_tensor * get_spk_l (int32_t il) const;
    ggml_tensor * get_spv_l (int32_t il) const;
    ggml_tensor * get_spgb_l(int32_t il) const;

    int32_t s_copy(int i) const;

    // rs_tape: the plane 0 row the state of cell head + i comes from, and the tape tokens it replays
    int32_t  s_copy_base(int i) const;
    uint32_t n_replay(int i) const;
    uint32_t get_n_tape_tok() const; // n_rs_seq + 1
    bool     has_tape() const;
    bool     get_rs_replay() const;
    bool     get_rs_snapshots() const; // rollback keeps per-seq snapshots: the states are never in place
    uint32_t get_rs_rep(int i) const; // pending tokens replayed by ubatch seq i

private:
    const llama_memory_status status;

    llama_memory_recurrent * mem;

    size_t i_next = 0;

    std::vector<llama_ubatch> ubatches;

    //
    // data needed for building the compute graph for the current ubatch:
    // TODO: extract all the state like `head` and `n` here
    //

    const bool is_full = false;
};
