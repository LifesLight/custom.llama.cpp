#pragma once

// plans the passes of all prompts that wait (notes/planner-v2.md): which prompts run together, and how many tokens of each.
// nothing here depends on the model or on llama: the caller describes the model (server_prefill_model), the prompts
// (server_prefill_slot_desc) and what the passes cost (server_prefill_costs), and answers what fits (server_prefill_oracle_fn)

#include <array>
#include <cstdint>
#include <functional>
#include <string>
#include <tuple>
#include <vector>

// how llama runs the prompts of the model
struct server_prefill_model {
    // prompts of different lengths run in one ubatch, the shorter ones padded to the longest (llama_memory_pads_prompts). else
    // in several, each with the prompts that still have tokens (llama_batch_allocr::split_equal)
    bool    pads      = true;
    // the prompts run in two parts (llama_prompt_pass::tail): all rows through the first part, and the last tail_rows of them
    // (0: all) through the second one too, once when the prompt ends or at a checkpoint (DS4.1: its encoder and its decoder)
    bool    two_parts = false;
    int32_t tail_rows = 0;
    // a pass that streams the experts is faster with free memory beside its workspace (uploads ahead): each reserves for its own
    // rows and cells, not for all that fit
    bool    tight_ws  = false;
};

struct server_prefill_media_span {
    // Work-stream coordinates [0 .. work_len) where SWA replay comes before new tokens.
    int32_t start   = 0;
    int32_t len     = 0;
    bool    mixable = false;
};

struct server_prefill_slot_desc {
    int32_t slot_idx        = -1;
    int32_t slot_id         = -1;
    int32_t cached_tokens   = 0;
    int32_t swa_replay_len  = 0;
    int32_t deferred_tokens = 0; // its rows that wait for the second part of the model (two_parts)
    int32_t total_tokens    = 0;
    std::vector<int32_t> ckpts;  // where it still gets checkpoints: at so many tokens, ascending
    int32_t system_tokens   = 0; // the end of its system prompt: a pass with tokens before it adds the residual (server_prefill_costs::system_rows)
    bool    can_split       = true;
    bool    has_media       = false;
    std::vector<server_prefill_media_span> media_spans;

    int32_t new_tokens() const {
        return total_tokens > cached_tokens ? total_tokens - cached_tokens : 0;
    }

    int32_t work_len() const {
        return swa_replay_len + new_tokens();
    }
};

// a slot of the input while a pass runs (as llama_prompt_pass_seq)
struct server_prefill_pass_slot {
    int32_t n_cells  = 0; // it holds before the pass
    int32_t n_replay = 0; // so many of its next rows compute cells again that it holds
    int32_t n_left   = 0; // its rows to the end of its prompt, 0: it is not in the pass
};

// a pass that the planner thinks about (as llama_prompt_pass)
struct server_prefill_pass {
    std::vector<server_prefill_pass_slot> slots; // by slot_idx
    bool    media      = false;
    bool    tail       = false; // the second part of the model, for n_left rows of its slots that wait for it
    int32_t rows_max   = 0;
    int32_t rows_batch = 0;     // it runs in several ubatches of so many rows in all (a picture longer than what fits), 0: in one
    int32_t ahead      = 0;     // with the memory to upload so many expert tensors ahead (server_prefill_model::tight_ws)
};

// the most rows of the pass in one ubatch that fit in the device memory (all its slots together, each padded to the longest) beside
// the cells of the whole pass, up to rows_max. fewer rows fit too. 0: not one of each slot
using server_prefill_oracle_fn = std::function<int32_t(const server_prefill_pass & pass)>;

// where a prompt pass computes the experts (notes/planner-v2.md)
enum server_prefill_pass_kind {
    SERVER_PREFILL_PASS_STREAM = 0, // streams the experts to the GPU, in the prompt workspace
    // as a decode step does: the experts of the GPU tier there, the others on the CPU. the tier may be of any size, also
    // none. a pass with media or SWA replay runs in the prompt workspace, which computes without the tier (0 MiB)
    SERVER_PREFILL_PASS_DEC    = 1,
    SERVER_PREFILL_PASS_KINDS  = 2,
};

const char * server_prefill_pass_kind_name(server_prefill_pass_kind kind);

// the rows of the ubatches that llama computes for a pass with so many tokens of each of its prompts. share: the most rows of one
// prompt in a ubatch. one ubatch, unless a picture is longer than share or the model does not pad (server_prefill_model::pads)
std::vector<int64_t> server_prefill_ubatches(const std::vector<int32_t> & n_tokens, int32_t share, bool pads);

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

// how much longer the rows of a pass take for the cells that they attend to: those of the longest of its prompts after it. per row and cell,
// one value for each power of 2 of the cells (from 4096 on), since a model may attend in another way from some length on (GLM-5.3: to all
// cells of a short prompt, to selected ones of a long one)
struct server_prefill_cells_cost {
    std::vector<double> us; // [i]: up to 8192 << i cells, the last one also beyond. empty: not known

    static size_t range_of(int64_t cells) {
        size_t i = 0;
        while ((8192ll << i) <= cells) {
            i++;
        }
        return i;
    }

    double per_row(int64_t cells) const {
        return us.empty() ? 0.0 : us[std::min(range_of(cells), us.size() - 1)]*(double) cells;
    }
};

// what the planner prices plans with
struct server_prefill_costs {
    // per kind, DEC with the tier as it is now; all 0 while the STREAM fit is not ready (plans then compare by their
    // passes, see server_prefill_cost)
    server_prefill_pass_cost price[SERVER_PREFILL_PASS_KINDS];
    server_prefill_pass_cost price_no_tier; // DEC with a tier of 0 MiB
    // STREAM with so many expert tensors uploaded ahead: what a pass gets is asked for each (server_prefill_pass::ahead). price[STREAM]
    // is one curve through them, for all prompts as they are now
    server_prefill_pass_cost price_ahead[3];
    bool    priced     = false; // the STREAM fit is ready: the prices are set
    int64_t reserve_us = 0;     // R: a reservation of the prompt workspace
    int64_t gap_us     = 0;     // G: what a pass costs beyond its curve (server_prefill_timing::gap_us), per pass
    server_prefill_cells_cost cells; // (the curves are without it)
    // the most rows of a DEC pass: in the decode workspace (llama_short_batch_max now, 0: there is no tier), in the
    // prompt workspace (llama_cpu_batch_max). a plan counts on the tier up to its first pass in the prompt workspace,
    // which takes an unknown part of it; the next solve starts from what is left
    int32_t tier_rows  = 0;
    int32_t cpu_rows   = 0;
    // with at least so many rows waiting no pass is to be smaller (server_prefill_cost::n_plain), so that it adds the residual of the
    // experts (llama_prefill_experts_min), however long that takes. 0: only the time counts
    int32_t residual_rows = 0;
    // a pass with tokens of a system prompt always streams the experts with their residual, however small it is (llama_set_prefill_experts):
    // it reserves for so many rows at least and is priced as such a pass. 0: no residual
    int32_t system_rows = 0;
    bool    ready[SERVER_PREFILL_PASS_KINDS] = {}; // the fit of the kind is ready (else it is priced as STREAM)
    // a chunk of the second part costs dec_factor times a pass of its kind and rows (it runs fewer layers than the first;
    // server_prefill_timing::dec_factor)
    double  dec_factor = 1.0;

    // the time of a pass; tier: a DEC pass that has the tier as it is now
    int64_t pass_us(server_prefill_pass_kind kind, int64_t rows, bool tier) const {
        return (kind == SERVER_PREFILL_PASS_DEC && !tier ? price_no_tier : price[kind]).at(rows);
    }

    // the time of a STREAM pass with up to so many tensors ahead: more of them never take longer, whatever the samples say
    int64_t ahead_us(int64_t rows, int ahead) const {
        int64_t us = price_ahead[0].at(rows);
        for (int n = 1; n <= ahead; ++n) {
            us = std::min(us, price_ahead[n].at(rows));
        }
        return us;
    }
};

// a measured prompt pass: the rows llama computed, the time of its llama_decode, the GPU tier it computed with (MiB, 0 in
// the prompt workspace)
struct server_prefill_sample {
    int64_t rows     = 0;
    int64_t us       = 0;
    int64_t tier_mib = 0;
    int64_t ahead    = 0; // STREAM: the expert tensors of the next layer uploaded while a layer was computed (llama_prefill_ahead)
    int64_t cells    = 0; // the cells of its longest prompt after it: what its rows attend to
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
// last runs of the second part for a checkpoint (the time it took, its price at the fits of the passes: dec_factor = 1),
// the last gaps of the passes (what a pass took beyond its decode: the time since the pass before it and the
// reservations inside it)
struct server_prefill_timing {
    std::vector<server_prefill_sample> passes[SERVER_PREFILL_PASS_KINDS];
    std::vector<int64_t> reserves_us;
    std::vector<std::array<int64_t, 2>> decoders;
    std::vector<int64_t> gaps_us;

    // STREAM passes of at least so many rows also stream a residual of the experts (llama_prefill_experts_min): a curve of their own
    // from there on. 0: none. not saved
    int32_t residual_rows = 0;
    // plans with fewer passes below residual_rows come first, whatever they cost (server_prefill_costs::residual_rows). not saved
    bool residual_first = false;
    // the most rows of a STREAM pass that uploads 1 and 2 expert tensors ahead with the memory as it is now (llama_ubatch_query_ahead):
    // passes with 0, 1 and 2 have a curve each, STREAM is priced by the one that holds for its rows. 0: none. not saved
    std::array<int64_t, 2> ahead_rows = { 0, 0 };

    // from the STREAM passes, not saved. not known while no passes of about as many rows ran at different lengths of their prompts. the curves are
    // of the times without it
    server_prefill_cells_cost cells;
    void   fit_cells();
    server_prefill_sample without_cells(server_prefill_sample s) const;

    bool dirty = false; // a sample was added since the last save

    void add_pass(server_prefill_pass_kind kind, int64_t rows, int64_t us, int64_t tier_mib, int64_t ahead = 0, int64_t cells = 0);
    void add_reserve(int64_t us);
    void add_decoder(int64_t us, int64_t fit_us);
    void add_gap(int64_t us);

    // the median of took / priced over those runs, 1 with fewer than 3
    double dec_factor() const;

    // DEC: the share of the time without a tier that each MiB of it saves (0: not known yet), from the passes of about as
    // many rows with different tiers
    double tier_saves() const;
    int64_t tier_max_mib() const; // the largest tier of the samples

    // the curve of a kind; DEC: (the time without a tier) x (1 - tier_saves x tier_mib). every sample counts, whatever its
    // tier was: with the time it would have taken without one. a tier larger than any measured counts as the largest
    server_prefill_fit fit(server_prefill_pass_kind kind, int64_t tier_mib) const;
    // STREAM: the curve of the passes that uploaded so many expert tensors ahead
    server_prefill_fit fit_ahead(int64_t ahead) const;
    std::array<server_prefill_fit, 3> fits_ahead() const; // of 0, 1 and 2, what is not ready from the others
    int64_t reserve_us() const; // the median of the reservations, 0 without any
    int64_t gap_us() const;     // the median of the gaps, 0 without any

    // a kind not ready is priced like a STREAM pass of the same rows; nothing priced while STREAM is not ready
    server_prefill_costs costs(int32_t tier_rows, int32_t cpu_rows, int64_t tier_mib) const;
    std::string describe(int64_t tier_mib) const;

    // the samples in a file (next to the model), so that a server started for one task plans its first prompts with them
    bool load(const std::string & path);
    bool save(const std::string & path);
};

// the cost of a plan: the passes that cannot run, those that miss the residual of the experts, the estimated time, then (when nothing is priced or at an equal estimate) the
// passes, the STREAM ones among them, those that would be faster with the tier, the reservations and the rows. all passes first: a
// full DEC pass takes about as long as a STREAM pass of many times its rows, so several of them never stand in for one STREAM pass
struct server_prefill_cost {
    int64_t n_unfit           = 0; // the passes that cannot run (server_prefill_step::fits)
    int64_t n_plain           = 0; // smaller than server_prefill_costs::residual_rows although enough rows wait
    int64_t est_us            = 0;
    int64_t n_passes[SERVER_PREFILL_PASS_KINDS] = {}; // the ubatches by kind, the chunks of the second part included
    int64_t n_no_tier         = 0; // DEC passes that run without the tier although there is one
    int64_t n_reservations    = 0;
    int64_t total_real_tokens = 0;
    int64_t total_padded_rows = 0; // the rows llama computes beyond the tokens (server_prefill_ubatches)

    int64_t total_passes() const {
        return n_passes[SERVER_PREFILL_PASS_STREAM] + n_passes[SERVER_PREFILL_PASS_DEC];
    }

    auto key() const {
        return std::make_tuple(n_unfit, n_plain, est_us, total_passes(), n_passes[SERVER_PREFILL_PASS_STREAM], n_no_tier, n_reservations,
                total_real_tokens + total_padded_rows);
    }

    bool operator<(const server_prefill_cost & other) const {
        return key() < other.key();
    }

    server_prefill_cost & operator+=(const server_prefill_cost & other) {
        n_unfit += other.n_unfit;
        n_plain += other.n_plain;
        est_us  += other.est_us;
        for (int k = 0; k < SERVER_PREFILL_PASS_KINDS; ++k) {
            n_passes[k] += other.n_passes[k];
        }
        n_no_tier         += other.n_no_tier;
        n_reservations    += other.n_reservations;
        total_real_tokens += other.total_real_tokens;
        total_padded_rows += other.total_padded_rows;
        return *this;
    }
};

enum server_prefill_step_type {
    SERVER_PREFILL_STEP_BATCH      = 0,
    SERVER_PREFILL_STEP_CKPT       = 1,
    SERVER_PREFILL_STEP_DEDUP_COPY = 2,
};

struct server_prefill_step {
    server_prefill_step_type type = SERVER_PREFILL_STEP_BATCH;

    // For BATCH and CKPT: active slot_idx values in ascending slot order.
    // For DEDUP_COPY: target follower slot_idx values.
    std::vector<int32_t> slot_idxs;
    std::vector<int32_t> n_tokens_per; // BATCH: the tokens of each slot; CKPT: the rows of the second part (tail_rows)

    // For BATCH
    int32_t rows_ws     = 0;     // the ubatch to reserve if the pass makes a reservation: for the passes after it too
    bool    fits        = true;  // false: the device memory does not take the cells of its slot, not even when it runs alone
    bool    need_output = false;
    bool    system      = false; // it streams the residual of the experts whatever its rows (server_prefill_costs::system_rows)

    // how the plan priced it
    server_prefill_pass_kind kind = SERVER_PREFILL_PASS_STREAM;
    bool    prompt_ws = false; // it takes the prompt workspace (a STREAM pass, a DEC pass without a tier or with media / SWA replay)
    int64_t rows   = 0; // server_prefill_ubatches
    int64_t est_us = 0; // the pass alone (no reservation, no second part)
    int64_t dec_us = 0; // the second part that runs after it, in the same llama_decode (CKPT: all of it)
    // CKPT: its second part at dec_factor 1 when every kind it was priced as has a ready fit, else 0: what the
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
    bool kept       = false; // it is the rest of the plan before (server_prefill_plan_input::rest)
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
    server_prefill_model model;
    server_prefill_costs costs;
    // the prompt workspace in place (llama_ubatch_reserved): its ubatch and the slots it is reserved for, 0: none
    int32_t res_seqs   = 0;
    int32_t res_ubatch = 0;
    // what is left of the plan before, for the slots above: it stays unless another plan is clearly faster, so that the passes run as
    // they were shown. ignored when it is no plan for them any more (a prompt came or went, a pass does not fit)
    std::vector<server_prefill_step> rest;
    bool    with_greedy = false; // also solve the greedy plan (server_prefill_plan::greedy_steps)
};

// Solve for the least cost (server_prefill_cost).
server_prefill_plan server_prefill_plan_solve(
        const server_prefill_plan_input & input,
        const server_prefill_oracle_fn  & oracle);
