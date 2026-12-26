#pragma once

// The playground (llama-server-playground): edits of the layers of the model for the decodes of this process, and the next
// token as it stands after every layer. All of it is only compiled with LLAMA_PLAYGROUND, llama-server contains none of it.

#ifndef LLAMA_PLAYGROUND
#error "only for llama-server-playground"
#endif

#include "llama-cpp.h"
#include "ggml-cpp.h"

#include <cstdint>
#include <map>
#include <random>
#include <string>
#include <utility>
#include <vector>

struct llama_hparams;
struct llm_graph_context;
class  llm_graph_result;

// at most so many passes, in times of the ones as trained
static constexpr size_t LLAMA_PG_MAX_TIMES = 4;

enum llama_pg_pick {
    LLAMA_PG_BEST,
    LLAMA_PG_RANDOM,
    LLAMA_PG_OTHER, // experts: all but the best one, indexer: the newest rows
};

// one run of a layer. the model as trained has one per layer, a looped layer has one per round
struct llama_pg_pass {
    int           visit    = 0;     // its position in the model as trained
    int           copy     = 0;     // > 0: the layer runs once more, with a KV of its own
    int           round    = 0;     // of the loop, from 1. 0: not in a loop
    float         attn     = 1.0f;  // strength of the attention, 0: skipped
    float         ffn      = 1.0f;
    int           n_expert = 0;     // experts per token, 0: as trained
    llama_pg_pick experts  = LLAMA_PG_BEST;
    int           indexer  = -1;    // the layer whose indexer picks the rows of the attention, -1: as trained
    int           n_rows   = 0;     // the attention uses only the best of them, 0: all
    float         engram   = 1.0f;  // strength of the Engram, 0: skipped
    bool          engram_open = false; // it adds all of what it looks up, not the part that fits the state (its gate)

    // set by llama_playground::passes()
    int  idx         = 0;
    bool round_first = false;
    bool round_last  = false;
    bool last        = false;

    bool off() const { return attn == 0.0f && ffn == 0.0f; }
};

struct llama_pg_indexer {
    int           n_rows     = -1; // rows it picks, -1: as trained, 0: all
    llama_pg_pick pick       = LLAMA_PG_BEST;
    int           n_blocks   = 0;  // DS4.1: the blocks that its first decoder indexer picks for the others, 0: as trained
    bool          all_blocks = false; // DS4.1: does not restrict itself to these blocks
};

struct llama_pg_edits {
    std::vector<llama_pg_pass>      passes;
    std::map<int, llama_pg_indexer> indexers;  // the edited ones, by layer
    bool                            gate_open = false; // GLM-5.4: the rounds of the loop pass on their whole result
};

// the model as trained, for the page
struct llama_pg_row {
    int  visit   = 0;
    int  layer   = 0;
    int  round   = 0;
    int  indexer = -1; // the layer whose indexer picks its rows
    int  kv      = -1; // the layer whose compressed KV it reads
    int  section = 0;  // passes only move inside of their section
    bool dense   = false;
    bool linear  = false;
    bool window  = false;
    bool engram  = false;
};

struct llama_pg_model {
    std::vector<llama_pg_row> rows;
    std::string name;
    std::string arch;
    int  n_expert      = 0;
    int  n_expert_used = 0;
    int  n_top_k       = 0; // rows an indexer picks
    int  n_streams     = 1; // of the residual
    int  block_indexer = -1;
    int  n_blocks      = 0;
    bool full          = false; // attention, indexers, order and loops can be edited, else only layers and experts
};

// what the last decode of one token gave
struct llama_pg_lens {
    int     n_pass  = 0;
    int     n_vocab = 0;
    float * probs   = nullptr;                 // [n_vocab, n_pass] the next token after every pass
    std::vector<std::vector<int32_t>> experts; // by pass
};

struct llama_playground {
    static llama_playground & get();

    // the playground of the server sets these between decodes, see llama_pg_set()
    llama_pg_edits edits;
    bool           active = false; // the decodes run the edits
    bool           lens   = false; // the decodes of one token also give a llama_pg_lens
    std::mt19937   rng;            // of the random experts and rows

    llama_pg_lens  result;

    // no split into encoder and decoder graphs (DS4.1)
    bool whole_graph() const { return active || lens; }

    //
    // for the graph builders
    //

    // the passes of a graph with the first n of the model as trained
    std::vector<llama_pg_pass> passes(int n, int round_beg = 0, int round_end = 0, int round_width = 0) const;

    // the pass that is built now, which computes layer il
    void begin(const llama_pg_pass & pass, int il);
    void end();

    // memory for the inputs of the graph that only skipped layers read: the batch is written to all of them
    static void keep_inputs(ggml_context * ctx, ggml_cgraph * gf);

    // the pass of layer il, nullptr without edits
    const llama_pg_pass    * pass   (int il) const;
    const llama_pg_indexer * indexer(int il) const;

    // the layers run in the order as trained with the experts as trained: the predictions of the MoE stream hold
    bool in_order() const;

    // a part of a layer with its strength: in + a (out - in)
    static ggml_tensor * mix(ggml_context * ctx, ggml_tensor * out, ggml_tensor * in, float a);

    // the whole layer of a model without edits of its own, cur is its output
    ggml_tensor * layer_out(const llm_graph_context & g, ggml_tensor * cur, int il);

    // the hidden state after the current pass as the output norm would read it, [n_embd, n_tokens]
    void lens_row(const llm_graph_context & g, ggml_tensor * cur) const;

    ggml_tensor * pick_experts(const llm_graph_context & g, ggml_tensor * scores, int64_t n, int il) const;

    // the rows of the attention. an indexer computes a score for every row, [n_rows, n_queries, 1, n_stream], and picks the
    // n_top best ones. the mask has 0 for the visible rows, -inf for the others
    // the score that the current layer picks by instead, and how many. unit: the rows of one score (GLM-5.3 scores pools of rows)
    ggml_tensor * pick_rows(const llm_graph_context & g, ggml_tensor * score, ggml_tensor * mask, uint32_t & n_top, int unit = 1);
    void          set_scores(ggml_tensor * score, int64_t n_top = -1);
    // the ids that the current pass uses. top_k: the ones its own indexer picked, nullptr if it has none
    ggml_tensor * rows_used(const llm_graph_context & g, ggml_tensor * top_k, ggml_tensor * mask, int64_t n_top);
    // the same for an attention that picks by score itself: the scores and how many
    std::pair<ggml_tensor *, int64_t> scores_used(const llm_graph_context & g, ggml_tensor * mask, int64_t n_top, int unit);

    // the current pass is not the first run of its layer
    bool repeated() const { return cur && cur->copy > 0; }

    // of the current pass, or of a layer of a model without edits of its own
    int pass_idx(int il) const { return cur ? cur->idx : il; }

    // the KV tensor of the current pass in place of the one of its layer
    ggml_tensor * own(int il, ggml_tensor * t);

    ggml_tensor * layer_inp = nullptr; // of a model without edits of its own
    int           norm_type = -1;      // llm_norm_type of the output norm

    //
    // the KV of the repeated passes (llama_context::pg_own_kv)
    //

    struct own_tensor {
        ggml_tensor        * base = nullptr;
        ggml_tensor        * t    = nullptr;
        size_t               size = 0;
        bool                 whole = false; // all rows of a small tensor (windows, states), else the first ones of a cache
        std::vector<uint8_t> saved;
    };
    std::map<std::pair<int, ggml_tensor *>, own_tensor> own_kv; // by pass and tensor
    int64_t own_rows = 0; // of the large tensors, 0: all rows
    std::vector<std::pair<ggml_context_ptr, ggml_backend_buffer_ptr>> own_bufs;
    bool own_collect = false;

private:
    struct picked_rows {
        ggml_tensor * score = nullptr;
        ggml_tensor * ids   = nullptr;
        int64_t       n_top = 0;
    };
    std::map<int, picked_rows> picked; // by indexer, in the graph that is built
    int                        picked_last = -1;

    picked_rows & picked_by_pass(const llm_graph_context & g, ggml_tensor * mask, int64_t n_top);

    const llama_pg_pass * cur    = nullptr;
    int                   cur_il = -1;
    llama_pg_pass         cur_pass;
};

// ---- the API of the server

llama_pg_model llama_pg_describe(const llama_model * model);

// the next decodes run these edits, nullptr: the model as trained. the KV of repeated passes gets room for n_cells
// resize: false if the graphs cannot need more memory than the ones before (parts of the model are skipped)
// throws if there is no memory for it
void llama_pg_set(llama_context * ctx, const llama_pg_edits * edits, bool lens, uint32_t n_cells, bool resize = true);

// the same edits, only with or without the tokens after every pass
void llama_pg_lens_set(llama_context * ctx, bool lens);

// the KV of the repeated passes at the end of the prompt: the one of the layers as trained...
void llama_pg_own_copy(llama_context * ctx);
// ... or what they had when it was saved, for a prompt that ran with the edits
void llama_pg_own_save(llama_context * ctx);
void llama_pg_own_load(llama_context * ctx);
