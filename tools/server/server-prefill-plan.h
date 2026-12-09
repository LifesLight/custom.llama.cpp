#pragma once

#include <cstdint>
#include <functional>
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

    // Target work offset where [0 .. first_user_pos) is complete and should be checkpointed.
    int32_t sys_ckpt_work() const {
        const int32_t delta = first_user_pos > cached_tokens ? first_user_pos - cached_tokens : 0;
        return swa_replay_len + delta;
    }

    // Hold-back tokens kept for the synchronized final pass.
    int32_t final_hold_tokens() const {
        if (!dsv4_ced) {
            return 0;
        }
        const int32_t w = work_len();
        if (w <= 0) {
            return 0;
        }
        for (const auto & span : media_spans) {
            if (span.start + span.len == w) {
                return span.len;
            }
        }
        return 1;
    }
};

struct server_prefill_cap {
    int32_t enc_ub = 0;
    int32_t dec_ub = 0;
};

using server_prefill_oracle_fn = std::function<server_prefill_cap(int32_t n_seqs, int32_t n_cells_end, bool media)>;

struct server_prefill_cost {
    int64_t total_passes      = 0;
    int64_t total_real_tokens = 0;
    int64_t n_reservations    = 0;
    int64_t total_padded_rows = 0;

    bool operator<(const server_prefill_cost & other) const {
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
        return total_passes      == other.total_passes &&
               total_real_tokens == other.total_real_tokens &&
               n_reservations    == other.n_reservations &&
               total_padded_rows == other.total_padded_rows;
    }

    server_prefill_cost & operator+=(const server_prefill_cost & other) {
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
};

struct server_prefill_plan_input {
    std::vector<server_prefill_slot_desc> slots;
    // Symmetric matrix indexed by position in slots: common prompt tokens (< min length of pair).
    std::vector<std::vector<int32_t>> shared_prefix;
    int32_t n_batch_max = 0;
    int32_t ced_tail_cap = 0;
};

// Solve lexicographically for minimal (total_passes, total_real_tokens, n_reservations, total_padded_rows).
server_prefill_plan server_prefill_plan_solve(
        const server_prefill_plan_input & input,
        const server_prefill_oracle_fn  & oracle);
