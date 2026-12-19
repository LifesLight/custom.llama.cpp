#pragma once

#include <cstdint>
#include <functional>
#include <string>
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
    int32_t first_user_pos = -1;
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
        return (dsv4_ced || free_ckpt) && !has_sys_ckpt && first_user_pos > 16 && total_tokens > first_user_pos;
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

// what a prompt pass takes, in microseconds: fixed + per row (padding included). Nothing measured yet: a pass costs
// PASS_US_UNKNOWN whatever it is, so plans compare as (passes, real tokens, reservations, padded rows)
static constexpr int64_t SERVER_PREFILL_PASS_US_UNKNOWN = INT64_C(1000000000000);

struct server_prefill_pass_cost {
    int64_t fixed_us = SERVER_PREFILL_PASS_US_UNKNOWN;
    double  row_us   = 0.0;

    int64_t at(int64_t rows) const { return fixed_us + (int64_t) (row_us * (double) rows); }
};

struct server_prefill_costs {
    server_prefill_pass_cost full;       // a pass that streams the experts
    server_prefill_pass_cost short_pass; // a short pass (no media, up to short_rows rows): on the GPU tier like a decode step
    server_prefill_pass_cost short_late; // the same after a full pass of these prompts (the tier was released for it)
    server_prefill_pass_cost cpu_pass;   // a pass of up to cpu_rows rows that is not short: the experts on the CPU
    int32_t short_rows = 0;     // 0: no short passes
    int32_t cpu_rows   = 0;     // 0: none, or not measured yet (priced as a full pass)
    bool    full_seen  = false; // a full pass of these prompts already ran
};

// where a prompt pass computes the experts, a kind of pass with a cost of its own
enum server_prefill_pass_kind {
    SERVER_PREFILL_PASS_FULL,  // streamed to the GPUs (more rows than the CPU path takes)
    SERVER_PREFILL_PASS_SHORT, // on the GPU tier, in the decode workspace (a short batch)
    SERVER_PREFILL_PASS_CPU,   // on the CPU path of the MoE stream without the tier (none yet, or a media batch)
};

// the pass times the server measured, one fit per kind of pass (full, short, short after a full pass, CPU path):
// least squares of fixed + per row, the recent passes weigh more (the RAM expert cache and the tier change)
struct server_prefill_timing {
    struct fit {
        double w = 0, sx = 0, sy = 0, sxx = 0, sxy = 0; // decayed sums of rows (x) and us (y)
        double row_us = 0.0;                            // kept until passes of different sizes give a new one
        bool   any    = false;

        void add(int64_t rows, int64_t us);
        server_prefill_pass_cost cost() const;
    };

    fit full;
    fit short_pass[2]; // before, after the first full pass of the prompts
    fit cpu;

    bool dirty = false; // a pass was added since the last save

    void add(int64_t rows, server_prefill_pass_kind kind, bool late, int64_t us) {
        (kind == SERVER_PREFILL_PASS_SHORT ? short_pass[late ? 1 : 0] : kind == SERVER_PREFILL_PASS_CPU ? cpu : full).add(rows, us);
        dirty = true;
    }

    // a kind not measured yet: a short pass as after/before the first full pass, else as a full pass; a CPU path pass
    // as a full pass (cpu_rows 0)
    server_prefill_costs costs(int32_t short_rows, int32_t cpu_rows, bool full_seen) const;
    std::string describe() const;

    // the fits in a file (next to the model), so that a server started for one task plans its first prompts with them
    bool load(const std::string & path);
    bool save(const std::string & path);
};

struct server_prefill_cost {
    int64_t est_us            = 0; // the estimated time, see server_prefill_costs
    int64_t total_passes      = 0;
    int64_t total_real_tokens = 0;
    int64_t n_reservations    = 0;
    int64_t total_padded_rows = 0;

    bool operator<(const server_prefill_cost & other) const {
        if (est_us != other.est_us) {
            return est_us < other.est_us;
        }
        if (total_passes != other.total_passes) {
            return total_passes < other.total_passes;
        }
        if (total_real_tokens != other.total_real_tokens) {
            return total_real_tokens < other.total_real_tokens;
        }
        if (n_reservations != other.n_reservations) {
            return n_reservations < other.n_reservations;
        }
        return total_padded_rows < other.total_padded_rows;
    }

    bool operator==(const server_prefill_cost & other) const {
        return est_us            == other.est_us &&
               total_passes      == other.total_passes &&
               total_real_tokens == other.total_real_tokens &&
               n_reservations    == other.n_reservations &&
               total_padded_rows == other.total_padded_rows;
    }

    server_prefill_cost & operator+=(const server_prefill_cost & other) {
        est_us            += other.est_us;
        total_passes      += other.total_passes;
        total_real_tokens += other.total_real_tokens;
        n_reservations    += other.n_reservations;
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
    std::vector<int32_t> n_tokens_per;

    int32_t target_ubatch = 0;
    int32_t n_batch_cap   = 0;
    bool    need_output   = false;

    // For DEDUP_COPY: source leader slot_idx and uncached prefix length to copy.
    int32_t src_slot_idx = -1;
    int32_t copy_tokens  = 0;
};

struct server_prefill_plan {
    std::vector<server_prefill_step> steps;
    server_prefill_cost cost;
    bool used_dedup = false;
    bool full_seen  = false; // a full pass ran by the end of the plan (or before it)
    int64_t n_states = 0;    // the search states the solve went through
    int64_t n_tries  = 0;    // the passes its searches tried (what its time goes into)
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
};

// Solve for the least estimated time, then (total_passes, total_real_tokens, n_reservations, total_padded_rows).
server_prefill_plan server_prefill_plan_solve(
        const server_prefill_plan_input & input,
        const server_prefill_oracle_fn  & oracle);
