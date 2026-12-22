#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <string>
#include <tuple>
#include <vector>

struct server_prefill_media_span {
    // Work-stream coordinates [0 .. work_len) where SWA replay comes before new tokens.
    int32_t start   = 0;
    int32_t len     = 0;
    bool    mixable = false;
};

struct server_prefill_slot_desc {
    int32_t slot_idx       = -1;
    int32_t slot_id        = -1;
    int32_t cached_tokens   = 0;
    int32_t swa_replay_len  = 0;
    int32_t deferred_tokens = 0;
    int32_t total_tokens    = 0;
    int32_t first_user_pos = -1; // where a checkpoint is due (-1: none)
    bool    has_sys_ckpt   = false;
    bool    can_split      = true;
    bool    has_media      = false;
    bool    dsv4_ced       = false;
    bool    free_ckpt      = false;
    std::vector<server_prefill_media_span> media_spans;

    int32_t new_tokens() const {
        return total_tokens > cached_tokens ? total_tokens - cached_tokens : 0;
    }

    int32_t work_len() const {
        return swa_replay_len + new_tokens();
    }

    bool needs_sys_ckpt() const {
        return (dsv4_ced || free_ckpt) && !has_sys_ckpt && first_user_pos > 0 && total_tokens > first_user_pos;
    }
};

struct server_prefill_cap {
    int32_t enc_ub      = 0; // the ubatch of a reservation for slots that have more rows left (multiples of 256)
    int32_t dec_ub      = 0;
    int32_t enc_ub_left = 0; // at least n_rows when they fit (a reservation of exactly those rows), else enc_ub (or 0)
};

// the largest ubatches of a pass of n_seqs slots attending to n_cells_end. layout: the cells each slot of the input
// (by slot_idx) holds when the pass runs, -1 for the slots of the pass; empty: not known (the caller's KV as it is).
// n_rows (0: none): the rows of a pass that takes all its slots have left, asked when they are more than enc_ub
using server_prefill_oracle_fn = std::function<server_prefill_cap(int32_t n_seqs, int32_t n_cells_end, bool media,
        const std::vector<int32_t> & layout, int32_t n_rows)>;

// where a prompt pass computes the experts (notes/planner-v2.md)
enum server_prefill_pass_kind {
    SERVER_PREFILL_PASS_STREAM = 0, // streams the experts to the GPU, in the prompt workspace
    // as a decode step does: the experts of the GPU tier there, the others on the CPU. the tier may be of any size, also
    // none. a pass with media or SWA replay runs in the prompt workspace, which computes without the tier (0 MiB)
    SERVER_PREFILL_PASS_DEC    = 1,
    SERVER_PREFILL_PASS_KINDS  = 2,
};

const char * server_prefill_pass_kind_name(server_prefill_pass_kind kind);

// the rows llama computes for a pass of n_seqs prompts, the longest with longest tokens: every prompt of the pass is
// padded to it (llama_batch_allocr::split_equal_pad)
int64_t server_prefill_pass_rows(int32_t n_seqs, int32_t longest);

// the kind of a pass of rows from the limits llama reports (llama_short_batch_max, llama_cpu_batch_max; 0: none).
// no_tier: the pass has media or SWA replay rows, which llama runs in the prompt workspace (up to cpu_rows rows as DEC)
server_prefill_pass_kind server_prefill_pass_kind_of(int64_t rows, bool no_tier, int32_t tier_rows, int32_t cpu_rows);

// the time of a pass by its rows: a curve through knots (rows, us), straight between them and along the first or last
// segment outside them, never below 0. Without knots (fewer than two): the line fixed + per row. With knots, fixed and
// per row are a line at or below the curve at every rows >= 1 (the A* lower bounds)
struct server_prefill_pass_cost {
    int64_t fixed_us = 0;
    double  row_us   = 0.0;
    std::vector<std::array<int64_t, 2>> knots; // rows ascending, us not falling

    int64_t at(int64_t rows) const;
};

// what the planner prices plans with
struct server_prefill_costs {
    // per kind, DEC with the tier as it is now; all 0 while the STREAM fit is not ready (plans then compare by their
    // passes, see server_prefill_cost)
    server_prefill_pass_cost price[SERVER_PREFILL_PASS_KINDS];
    server_prefill_pass_cost price_no_tier; // DEC with a tier of 0 MiB
    bool    priced     = false; // the STREAM fit is ready: the prices are set
    int64_t reserve_us = 0;     // R: a reservation of the prompt workspace
    int64_t gap_us     = 0;     // G: what a pass costs beyond its curve (server_prefill_timing::gap_us), per pass
    // the most rows of a DEC pass: in the decode workspace (llama_short_batch_max now, 0: there is no tier), in the
    // prompt workspace (llama_cpu_batch_max). a plan counts on the tier up to its first pass in the prompt workspace,
    // which takes an unknown part of it; the next solve starts from what is left
    int32_t tier_rows  = 0;
    int32_t cpu_rows   = 0;
    bool    ready[SERVER_PREFILL_PASS_KINDS] = {}; // the fit of the kind is ready (else it is priced as STREAM)
    // a CED decoder chunk costs dec_factor times a pass of its kind and rows (it runs fewer layers than the encoder;
    // server_prefill_timing::dec_factor)
    double  dec_factor = 1.0;

    // the time of a pass; tier: a DEC pass that has the tier as it is now
    int64_t pass_us(server_prefill_pass_kind kind, int64_t rows, bool tier) const {
        return (kind == SERVER_PREFILL_PASS_DEC && !tier ? price_no_tier : price[kind]).at(rows);
    }
};

// a measured prompt pass: the rows llama computed, the time of its llama_decode, the GPU tier it computed with (MiB, 0 in
// the prompt workspace)
struct server_prefill_sample {
    int64_t rows     = 0;
    int64_t us       = 0;
    int64_t tier_mib = 0;
};

// fixed + per row from samples (Theil-Sen); ready: >= 4 samples, the largest at least twice the smallest
struct server_prefill_fit {
    server_prefill_pass_cost cost;
    bool ready = false;
};

server_prefill_fit server_prefill_fit_samples(const std::vector<server_prefill_sample> & samples);

// the curve of a kind (server_prefill_pass_cost::knots): a knot at 1, 2, 4, ... rows from the samples near it, else the
// line of all of them; ready as that line
server_prefill_fit server_prefill_curve_samples(const std::vector<server_prefill_sample> & samples);

// the pass times the server measured: the last passes of each kind and size (rows, tier) as they ran, the last reservations, the
// last checkpoint flushes of the CED decoder (the time it took, its price at the fits of the passes: dec_factor = 1),
// the last gaps of the passes (what a pass took beyond its decode: the time since the pass before it and the
// reservations inside it)
struct server_prefill_timing {
    std::vector<server_prefill_sample> passes[SERVER_PREFILL_PASS_KINDS];
    std::vector<int64_t> reserves_us;
    std::vector<std::array<int64_t, 2>> decoders;
    std::vector<int64_t> gaps_us;

    bool dirty = false; // a sample was added since the last save

    void add_pass(server_prefill_pass_kind kind, int64_t rows, int64_t us, int64_t tier_mib);
    void add_reserve(int64_t us);
    void add_decoder(int64_t us, int64_t fit_us);
    void add_gap(int64_t us);

    // the median of took / priced over the decoder flushes, 1 with fewer than 3
    double dec_factor() const;

    // DEC: the share of the time without a tier that each MiB of it saves (0: not known yet), from the passes of about as
    // many rows with different tiers
    double tier_saves() const;
    int64_t tier_max_mib() const; // the largest tier of the samples

    // the curve of a kind; DEC: (the time without a tier) x (1 - tier_saves x tier_mib). every sample counts, whatever its
    // tier was: with the time it would have taken without one. a tier larger than any measured counts as the largest
    server_prefill_fit fit(server_prefill_pass_kind kind, int64_t tier_mib) const;
    int64_t reserve_us() const; // the median of the reservations, 0 without any
    int64_t gap_us() const;     // the median of the gaps, 0 without any

    // a kind not ready is priced like a STREAM pass of the same rows; nothing priced while STREAM is not ready
    server_prefill_costs costs(int32_t tier_rows, int32_t cpu_rows, int64_t tier_mib) const;
    std::string describe(int64_t tier_mib) const;

    // the samples in a file (next to the model), so that a server started for one task plans its first prompts with them
    bool load(const std::string & path);
    bool save(const std::string & path);
};

// the cost of a plan: the estimated time, then (when nothing is priced or at an equal estimate) the passes, the STREAM
// ones among them, the reservations and the rows. all passes first: a full DEC pass takes about as long as a STREAM pass of
// many times its rows, so several of them never stand in for one STREAM pass
struct server_prefill_cost {
    int64_t est_us            = 0;
    int64_t n_passes[SERVER_PREFILL_PASS_KINDS] = {}; // by kind, the CED decoder chunks included
    int64_t n_reservations    = 0;
    int64_t total_real_tokens = 0;
    int64_t total_padded_rows = 0; // the rows llama computes beyond the tokens (server_prefill_pass_rows)

    int64_t total_passes() const {
        return n_passes[SERVER_PREFILL_PASS_STREAM] + n_passes[SERVER_PREFILL_PASS_DEC];
    }

    auto key() const {
        return std::make_tuple(est_us, total_passes(), n_passes[SERVER_PREFILL_PASS_STREAM], n_reservations,
                total_real_tokens + total_padded_rows);
    }

    bool operator<(const server_prefill_cost & other) const {
        return key() < other.key();
    }

    server_prefill_cost & operator+=(const server_prefill_cost & other) {
        est_us += other.est_us;
        for (int k = 0; k < SERVER_PREFILL_PASS_KINDS; ++k) {
            n_passes[k] += other.n_passes[k];
        }
        n_reservations    += other.n_reservations;
        total_real_tokens += other.total_real_tokens;
        total_padded_rows += other.total_padded_rows;
        return *this;
    }
};

enum server_prefill_step_type {
    SERVER_PREFILL_STEP_BATCH          = 0,
    SERVER_PREFILL_STEP_CED_FLUSH_CKPT = 1,
    SERVER_PREFILL_STEP_DEDUP_COPY     = 2,
};

struct server_prefill_step {
    server_prefill_step_type type = SERVER_PREFILL_STEP_BATCH;

    // For BATCH and CED_FLUSH_CKPT: active slot_idx values in ascending slot order.
    // For DEDUP_COPY: target follower slot_idx values.
    std::vector<int32_t> slot_idxs;
    std::vector<int32_t> n_tokens_per; // BATCH: the tokens of each slot; CED_FLUSH_CKPT: the decoder rows it flushes (ced_tail_cap)

    int32_t target_ubatch = 0;
    int32_t n_batch_cap   = 0;
    bool    need_output   = false;

    // For BATCH: how the plan priced it
    server_prefill_pass_kind kind = SERVER_PREFILL_PASS_STREAM;
    bool    prompt_ws = false; // it takes the prompt workspace (a STREAM pass, a DEC pass without a tier or with media / SWA replay)
    int64_t rows   = 0; // server_prefill_pass_rows
    int64_t est_us = 0; // the pass alone (no reservation, no CED decoder)
    int64_t dec_us = 0; // the CED decoder that runs after it, in the same llama_decode (CED_FLUSH_CKPT: its decoder)
    // CED_FLUSH_CKPT: its decoder at dec_factor 1 when every kind it was priced as has a ready fit, else 0: what the
    // flush is a sample of (server_prefill_timing::add_decoder)
    int64_t dec_fit_us = 0;

    // For DEDUP_COPY: source leader slot_idx and uncached prefix length to copy.
    int32_t src_slot_idx = -1;
    int32_t copy_tokens  = 0;
};

struct server_prefill_plan {
    std::vector<server_prefill_step> steps;
    server_prefill_cost cost;
    bool used_dedup = false;
    bool ws_used    = false; // a pass of the plan took the prompt workspace
    int64_t n_states = 0;    // the search states the solve went through
    int64_t n_tries  = 0;    // the passes its searches tried (what its time goes into)
    // with_greedy: the plan of the greedy passes alone (the same solve without the DP and the search), for the monitor
    std::vector<server_prefill_step> greedy_steps;
    server_prefill_cost greedy_cost;
};

struct server_prefill_plan_input {
    std::vector<server_prefill_slot_desc> slots;
    // Symmetric matrix indexed by position in slots: common prompt tokens (< min length of pair).
    std::vector<std::vector<int32_t>> shared_prefix;
    int32_t n_batch_max = 0;
    int32_t ced_tail_cap = 0;
    server_prefill_costs costs;
    // the prompt workspace in place (llama_ubatch_reserved): its ubatch and the slots it is reserved for, 0: none
    int32_t res_seqs   = 0;
    int32_t res_ubatch = 0;
    bool    with_greedy = false; // also solve the greedy plan (server_prefill_plan::greedy_steps)
};

// Solve for the least cost (server_prefill_cost).
server_prefill_plan server_prefill_plan_solve(
        const server_prefill_plan_input & input,
        const server_prefill_oracle_fn  & oracle);
