#include "server-prefill-plan.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <numeric>
#include <queue>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace {

// the most states of a phase search and of a solve (all its strategies), and the most passes the searches of a solve
// try: each is an oracle lookup, a bound and a state (~0.6 us), the time of a solve goes into them (at most ~0.1 s)
static const int64_t SEARCH_STATES = 3000;
static const int64_t SOLVE_STATES  = 20000;
static const int64_t SOLVE_TRIES   = 150000;
static const int64_t SEARCH_TRIES  = 6000; // of a phase search: the strategies solved last get their share
// a phase search takes the states by their cost + this x the bound of the rest: above 1 it reaches ends early, which cut
// the states whose cost + bound is no better (a search that ends without running out is exact at any weight)
static const double  BOUND_WEIGHT  = 1.5;
// a phase search completes every so many states it expands with the greedy passes: a better plan found early cuts more
static const int64_t GREEDY_EVERY  = 24;
// the most steps of a table of the least times by rows (rows_cover)
static const int64_t COVER_STEPS   = 2048;

static size_t hash_ints(size_t h, int64_t v) {
    return h ^ ((size_t) v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2));
}

// a query of the oracle (the cells each slot of the input holds at the pass: layout)
struct oracle_key {
    int32_t              k     = 0;
    int32_t              c     = 0;
    bool                 media = false;
    int32_t              rows  = 0;
    std::vector<int32_t> layout;

    bool operator==(const oracle_key & o) const {
        return k == o.k && c == o.c && media == o.media && rows == o.rows && layout == o.layout;
    }
};

struct oracle_key_hash {
    size_t operator()(const oracle_key & q) const {
        size_t h = hash_ints(hash_ints(hash_ints(hash_ints(0, q.k), q.c), q.media), q.rows);
        for (int32_t v : q.layout) {
            h = hash_ints(h, v);
        }
        return h;
    }
};

struct ints_hash {
    size_t operator()(const std::vector<int64_t> & v) const {
        size_t h = 0;
        for (int64_t x : v) {
            h = hash_ints(h, x);
        }
        return h;
    }
};

// the ubatch reserved for a pass of k prompts (llama_context::sched_reserve_for_batch): the rows the prompts of the pass
// have left (k times the most one has left), up to the cap of the pass. the next pass of as many prompts runs in it while
// it covers what that pass needs and fits its cap. prev_k, prev_ub: the reservation before the pass (0: none); returns
// whether the pass reserves again, ub: the reservation after it
static bool pass_reserves(int32_t prev_k, int32_t prev_ub, int32_t k, int32_t cap, int32_t max_left, int32_t & ub) {
    const int32_t need = (int32_t) std::min<int64_t>(cap, (int64_t) k * max_left);
    if (prev_k == k && need <= prev_ub && prev_ub <= cap) {
        ub = prev_ub;
        return false;
    }
    ub = need;
    return true;
}

// how a batch pass was priced (the step shows it)
struct pass_price {
    server_prefill_pass_kind kind = SERVER_PREFILL_PASS_STREAM;
    int64_t rows   = 0;
    int64_t us     = 0;
    int64_t dec_us = 0; // the CED decoder after it
    bool    prompt_ws = true; // it runs in the prompt workspace

    void to(server_prefill_step & step) const {
        step.kind   = kind;
        step.prompt_ws = prompt_ws;
        step.rows   = rows;
        step.est_us = us;
        step.dec_us = dec_us;
    }
};

// Memoized normalized capacity wrapper around the caller's oracle callback.
struct cached_oracle {
    server_prefill_oracle_fn fn;
    int32_t n_batch_max  = 1;
    int32_t ced_tail_cap = 0;
    bool    no_tier      = false; // a slot has media or SWA replay: some passes run in the prompt workspace whatever their rows
    server_prefill_costs costs;
    std::vector<int32_t> base_cells; // the cells each slot of the input holds now (by slot_idx)
    std::unordered_map<oracle_key, server_prefill_cap, oracle_key_hash> cache;
    oracle_key lookup; // the key of a query (no allocation when the answer is known)
    bool    greedy_only = false; // the phases take the greedy passes (no DP, no search): server_prefill_plan::greedy
    int64_t n_states = 0; // the search states of the solve so far
    int64_t n_tries  = 0; // the passes its searches tried
    // the phases solved (the strategies of a solve share phases): by all that the plan of a phase depends on
    std::unordered_map<std::vector<int64_t>, server_prefill_plan, ints_hash> phases;

    // a batch pass of n_seqs prompts (n_tokens tokens, the most of one of them: longest) after a state with ws_used:
    // its kind and price go into c, ws_used is what it is after the pass. returns how it was priced. no_tier: media or SWA
    // replay rows (server_prefill_pass_kind_of)
    pass_price add_pass(server_prefill_cost & c, bool & ws_used, int32_t n_seqs, int32_t longest, int64_t n_tokens, bool no_tier) const {
        pass_price p;
        p.rows = server_prefill_pass_rows(n_seqs, longest);
        p.kind = server_prefill_pass_kind_of(p.rows, no_tier, costs.tier_rows, costs.cpu_rows);
        p.prompt_ws = no_tier || p.rows > costs.tier_rows;
        p.us   = costs.pass_us(p.kind, p.rows, !p.prompt_ws && !ws_used);
        c.est_us += p.us + costs.gap_us;
        c.n_passes[p.kind]  += 1;
        c.total_real_tokens += n_tokens;
        c.total_padded_rows += p.rows - n_tokens;
        ws_used = ws_used || p.prompt_ws;
        return p;
    }

    // the reservation for a pass of k prompts priced as p after the one in place (prev_k, prev_ub; pass_reserves) into
    // c; res_k, res_ub: the one in place after the pass. A pass in the decode workspace reserves nothing and leaves none
    // in place
    void reserve(server_prefill_cost & c, const pass_price & p, int32_t prev_k, int32_t prev_ub, int32_t k, int32_t cap,
            int32_t max_left, int32_t & res_k, int32_t & res_ub) const {
        res_k  = 0;
        res_ub = 0;
        if (!p.prompt_ws) {
            return;
        }
        res_k = k;
        if (pass_reserves(prev_k, prev_ub, k, cap, max_left, res_ub)) {
            c.n_reservations += 1;
            c.est_us += costs.reserve_us;
        }
    }

    // the cap of a pass of n_seqs slots attending to n_cells_end. layout: the cells each slot of the input holds when
    // the pass runs, -1 for the slots of the pass (empty: not known, the oracle counts the others as they are now)
    server_prefill_cap query(int32_t n_seqs, int32_t n_cells_end, bool media, const std::vector<int32_t> & layout, int32_t rows = 0) {
        const int32_t k = std::max<int32_t>(1, n_seqs);
        const int32_t c = std::max<int32_t>(1, n_cells_end); // an empty prompt: not 0, which is the full context (llama_ubatch_query)
        lookup.k     = k;
        lookup.c     = c;
        lookup.media = media;
        lookup.rows  = rows;
        lookup.layout.assign(layout.begin(), layout.end());
        auto it = cache.find(lookup);
        if (it != cache.end()) {
            return it->second;
        }
        server_prefill_cap cap = fn(k, c, media, layout, rows);
        const int32_t max_enc = n_batch_max >= k ? (n_batch_max / k) * k : n_batch_max;
        if (cap.enc_ub <= 0) {
            cap.enc_ub = std::max<int32_t>(k, max_enc);
        }
        cap.enc_ub = std::min(cap.enc_ub, n_batch_max);
        if (cap.enc_ub >= k) {
            cap.enc_ub = std::max(k, (cap.enc_ub / k) * k);
        }
        if (cap.dec_ub <= 0) {
            cap.dec_ub = cap.enc_ub;
        }
        if (cap.dec_ub >= k) {
            cap.dec_ub = std::max(k, (cap.dec_ub / k) * k);
        }
        cap.enc_ub_left = std::min(cap.enc_ub_left, n_batch_max);
        if (cap.enc_ub_left >= k) {
            cap.enc_ub_left = std::max(k, (cap.enc_ub_left / k) * k);
        }
        cap.enc_ub_left = std::max(cap.enc_ub_left, cap.enc_ub);
        cache.emplace(oracle_key{ k, c, media, rows, layout }, cap);
        return cap;
    }

    // the most rows of a pass of n_seqs slots that have rows_left rows left in all (n_seqs times the most one of them
    // has left, 0: the most of any pass): the server reserves those rows when they fit, else the multiples of 256. rows
    // that all fit a pass of the decode workspace run there, whatever the pass takes of them: nothing to ask (a query
    // measures graphs)
    int32_t pass_cap(int32_t n_seqs, int32_t n_cells_end, bool media, const std::vector<int32_t> & layout, int64_t rows_left) {
        if (!no_tier && rows_left > 0 && rows_left <= costs.tier_rows) {
            return (int32_t) rows_left;
        }
        const server_prefill_cap cap = query(n_seqs, n_cells_end, media, layout);
        if (rows_left <= cap.enc_ub || rows_left > n_batch_max) {
            return cap.enc_ub;
        }
        const server_prefill_cap cap_rows = query(n_seqs, n_cells_end, media, layout, (int32_t) rows_left);
        return cap_rows.enc_ub_left >= rows_left ? (int32_t) rows_left : cap.enc_ub;
    }
};

struct slot_work_view {
    int32_t slot_idx       = 0;
    int32_t cached_tokens  = 0;
    int32_t swa_replay_len = 0;
    int32_t total_tokens   = 0;
    int32_t first_user_pos = -1;
    bool    has_sys_ckpt    = false;
    bool    can_split       = true;
    bool    has_media       = false;
    bool    dsv4_ced        = false;
    bool    free_ckpt       = false;
    std::vector<server_prefill_media_span> media_spans;

    int32_t work_len() const {
        const int32_t new_tok = total_tokens > cached_tokens ? total_tokens - cached_tokens : 0;
        return swa_replay_len + new_tok;
    }

    int32_t cells_at(int32_t work_done) const {
        const int32_t after_replay = work_done > swa_replay_len ? work_done - swa_replay_len : 0;
        return cached_tokens + after_replay;
    }

    // Check if work_done is the start of a media span.
    const server_prefill_media_span * span_at(int32_t work_done) const {
        for (const auto & sp : media_spans) {
            if (sp.start == work_done) {
                return &sp;
            }
        }
        return nullptr;
    }

    // Clamp advance from work_done up to upper_lim so it does not cross into a
    // non-mixable chunk or split any media chunk.
    int32_t clamp_advance(int32_t work_done, int32_t upper_lim) const {
        int32_t end = std::min(work_done + upper_lim, work_len());
        for (const auto & sp : media_spans) {
            if (sp.start >= end) {
                break;
            }
            if (sp.start + sp.len <= work_done) {
                continue;
            }
            if (!sp.mixable) {
                if (work_done < sp.start) {
                    end = std::min(end, sp.start);
                } else {
                    // Starting cleanly at a non-mixable span requires solo execution.
                    end = std::min(end, work_done + sp.len);
                }
                break;
            }
            // Causal mixable span: include whole chunk or stop right before it.
            if (sp.start < end && sp.start + sp.len > end) {
                end = std::min(end, sp.start);
                break;
            }
        }
        return std::max<int32_t>(0, end - work_done);
    }

    // a pass from w0 to w1 that llama runs in the prompt workspace whatever its rows: it has media, or starts in the SWA replay
    bool interval_no_tier(int32_t w0, int32_t w1) const {
        return w0 < swa_replay_len || interval_has_media(w0, w1);
    }

    bool interval_has_media(int32_t w0, int32_t w1) const {
        for (const auto & sp : media_spans) {
            if (sp.start < w1 && sp.start + sp.len > w0) {
                return true;
            }
        }
        return false;
    }

    bool pos_inside_media(int32_t work_pos) const {
        for (const auto & sp : media_spans) {
            if (sp.start < work_pos && work_pos < sp.start + sp.len) {
                return true;
            }
        }
        return false;
    }
};

static slot_work_view make_view(const server_prefill_slot_desc & s) {
    slot_work_view v;
    v.slot_idx       = s.slot_idx;
    v.cached_tokens  = s.cached_tokens;
    v.swa_replay_len = s.swa_replay_len;
    v.total_tokens   = s.total_tokens;
    v.first_user_pos = s.first_user_pos;
    v.has_sys_ckpt    = s.has_sys_ckpt;
    v.can_split       = s.can_split;
    v.has_media       = s.has_media;
    v.dsv4_ced        = s.dsv4_ced;
    v.free_ckpt       = s.free_ckpt;
    v.media_spans     = s.media_spans;
    std::sort(v.media_spans.begin(), v.media_spans.end(),
            [](const server_prefill_media_span & a, const server_prefill_media_span & b) {
                return a.start < b.start;
            });
    return v;
}

static bool slot_needs_sys_ckpt(const slot_work_view & v) {
    if ((!v.dsv4_ced && !v.free_ckpt) || v.has_sys_ckpt || v.first_user_pos <= 0 || v.total_tokens <= v.first_user_pos) {
        return false;
    }
    const int32_t delta = v.first_user_pos > v.cached_tokens ? v.first_user_pos - v.cached_tokens : 0;
    const int32_t ckpt_w = v.swa_replay_len + delta;
    return !v.pos_inside_media(ckpt_w);
}

static int32_t slot_sys_ckpt_work(const slot_work_view & v) {
    const int32_t delta = v.first_user_pos > v.cached_tokens ? v.first_user_pos - v.cached_tokens : 0;
    return v.swa_replay_len + delta;
}

static int32_t slot_hold_tokens(const slot_work_view & v, int32_t goal) {
    if (!v.dsv4_ced || goal <= 0) {
        return 0;
    }
    for (const auto & sp : v.media_spans) {
        if (sp.start + sp.len == goal) {
            return sp.len;
        }
    }
    return 1;
}

// Compute exact CED decoder flush cost over right-aligned deferred token lengths,
// matching dynamic active-stream chunking and contiguous span pruning in ced_flush_decoder_run().
// The decoder runs in the workspace in place: in the decode workspace with the tier while no pass took the prompt workspace
// (ws_used, after the pass before it) and the flush is short, else in the prompt workspace, each chunk DEC (without the
// tier) or STREAM by its rows; ws_used is what it is after the flush
static server_prefill_cost eval_decoder_flush_cost(
        const std::vector<int32_t> & deferred_lens,
        const std::vector<int32_t> & cells_end,
        cached_oracle              & oracle,
        bool                         dsv4_ced,
        bool                       & ws_used) {
    server_prefill_cost cost;
    if (!dsv4_ced) {
        return cost;
    }

    struct dec_stream {
        int32_t len;
        int32_t cells;
    };
    std::vector<dec_stream> streams;
    for (size_t i = 0; i < deferred_lens.size(); ++i) {
        if (deferred_lens[i] > 0) {
            const int32_t len = oracle.ced_tail_cap > 0
                ? std::min(deferred_lens[i], oracle.ced_tail_cap)
                : deferred_lens[i];
            streams.push_back({ len, cells_end[i] });
        }
    }
    if (streams.empty()) {
        return cost;
    }

    const int32_t k_tot = (int32_t) streams.size();
    int32_t L_tot = 0;
    int32_t max_cells = 0;
    int64_t real_sum = 0;
    for (const auto & st : streams) {
        L_tot = std::max(L_tot, st.len);
        max_cells = std::max(max_cells, st.cells);
        real_sum += st.len;
    }
    if (L_tot <= 0) {
        return cost;
    }

    // a flush of the longest tail times the prompts is short: with the tier, in the decode workspace, in one chunk
    const auto & cs = oracle.costs;
    const bool tier = !ws_used && (int64_t) L_tot * k_tot <= cs.tier_rows;
    ws_used = !tier;

    // Query dec_ub once for the merged flush (matching flush_run's single ced_dec_n_ubatch).
    const int32_t dec_ub = tier ? L_tot * k_tot : std::max<int32_t>(k_tot, oracle.query(k_tot, max_cells, false, {}).dec_ub);

    // Breakpoints where the contiguous active span [i_lo .. i_hi] can change.
    std::vector<int32_t> bp;
    bp.push_back(0);
    bp.push_back(L_tot);
    for (const auto & st : streams) {
        const int32_t off = L_tot - st.len;
        if (off > 0 && off < L_tot) {
            bp.push_back(off);
        }
    }
    std::sort(bp.begin(), bp.end());
    bp.erase(std::unique(bp.begin(), bp.end()), bp.end());

    // Contiguous active stream span [i_lo .. i_hi] matching flush_run::active_span().
    auto active_span_k = [&](int32_t col) -> int32_t {
        int32_t i_lo = k_tot;
        int32_t i_hi = -1;
        for (int32_t i = 0; i < k_tot; ++i) {
            const int32_t off = L_tot - streams[i].len;
            if (off < col) {
                i_lo = std::min(i_lo, i);
                i_hi = std::max(i_hi, i);
            }
        }
        return i_hi >= i_lo ? (i_hi - i_lo + 1) : 1;
    };

    // a chunk of rows: its kind and price
    const auto add_chunk = [&](server_prefill_cost & c, int64_t rows) {
        const server_prefill_pass_kind kind = tier ? SERVER_PREFILL_PASS_DEC : server_prefill_pass_kind_of(rows, true, 0, cs.cpu_rows);
        c.n_passes[kind] += 1;
        c.est_us += (int64_t) (cs.dec_factor * (double) cs.pass_us(kind, rows, tier));
    };

    if (bp.size() == 2) {
        const int32_t per_s = std::max<int32_t>(1, dec_ub / k_tot);
        for (int32_t col = 0; col < L_tot; col += per_s) {
            add_chunk(cost, (int64_t) std::min(per_s, L_tot - col) * k_tot);
        }
        cost.total_real_tokens = real_sum;
        cost.total_padded_rows = 0;
        return cost;
    }

    // Build exact state coordinates backward from L_tot across breakpoints.
    std::vector<int32_t> pts = bp;
    for (size_t b = bp.size() - 1; b >= 1; --b) {
        const int32_t seg_l = bp[b - 1];
        const int32_t seg_r = bp[b];
        const int32_t k_c   = active_span_k(seg_r);
        const int32_t S_b   = std::max<int32_t>(1, dec_ub / k_c);
        std::vector<int32_t> in_seg;
        for (int32_t p : pts) {
            if (p > seg_l && p <= seg_r) {
                in_seg.push_back(p);
            }
        }
        for (int32_t p : in_seg) {
            const int32_t m = (p - seg_l) / S_b;
            if (m >= 1) {
                if (p - S_b > 0) {
                    pts.push_back(p - S_b);
                }
                const int32_t q_in = p - m * S_b;
                if (q_in > 0) {
                    pts.push_back(q_in);
                }
                const int32_t q_cross = q_in - S_b;
                if (q_cross > 0) {
                    pts.push_back(q_cross);
                }
            } else if (p - S_b > 0) {
                pts.push_back(p - S_b);
            }
        }
        if (seg_r - seg_l > S_b) {
            pts.push_back(seg_l + S_b);
            const int32_t n_full = (seg_r - seg_l) / S_b;
            if (n_full >= 1) {
                pts.push_back(seg_l + n_full * S_b);
            }
        }
    }
    std::sort(pts.begin(), pts.end());
    pts.erase(std::unique(pts.begin(), pts.end()), pts.end());

    struct dp_node {
        int64_t chunks = std::numeric_limits<int64_t>::max() / 4;
        int64_t work   = std::numeric_limits<int64_t>::max() / 4;
        server_prefill_cost chunk_cost; // the chunks so far (add_chunk)
    };

    const size_t M = pts.size();
    std::vector<dp_node> dp(M);
    dp[0] = { 0, 0, {} };

    for (size_t i = 0; i < M; ++i) {
        if (dp[i].chunks >= std::numeric_limits<int64_t>::max() / 8) {
            continue;
        }
        const int32_t cb = pts[i];
        for (size_t j = i + 1; j < M; ++j) {
            const int32_t ce    = pts[j];
            const int32_t k_c   = active_span_k(ce);
            const int32_t per_s = std::max<int32_t>(1, dec_ub / k_c);
            const int32_t dist  = ce - cb;
            bool crosses_bp = false;
            for (size_t b = 1; b + 1 < bp.size(); ++b) {
                if (bp[b] > cb && bp[b] < ce) {
                    crosses_bp = true;
                    break;
                }
            }
            if (crosses_bp && dist > per_s) {
                continue;
            }
            const int64_t ch_add = (dist + per_s - 1) / per_s;
            const int64_t wk_add = (int64_t) dist * (int64_t) k_c;
            if (dp[i].chunks + ch_add < dp[j].chunks || (dp[i].chunks + ch_add == dp[j].chunks && dp[i].work + wk_add < dp[j].work)) {
                dp[j] = { dp[i].chunks + ch_add, dp[i].work + wk_add, dp[i].chunk_cost };
                for (int64_t c = 0; c < ch_add; ++c) {
                    add_chunk(dp[j].chunk_cost, (int64_t) std::min<int64_t>(per_s, dist - c*per_s) * k_c);
                }
            }
        }
    }

    cost = dp.back().chunk_cost;
    cost.total_real_tokens = real_sum;
    cost.total_padded_rows = std::max<int64_t>(0, dp.back().work - real_sum);
    return cost;
}

// Compute a single optimal phase plan moving active slots from start_w[i] to goal_w[i],
// choosing freely via exact A* when to finish slots together vs hold back CED tails.
// the reservation before a pass: the slots and the ubatch (pass_reserves), 0: none known
struct pass_res {
    int32_t k  = 0;
    int32_t ub = 0;
};

// the least time of passes that compute rows [0 .. n] in all, by n / step: least(rows) is at most the time of any pass of
// that many rows or more, rows_max the most rows of a pass. every plan computes at least its tokens as rows, so it takes
// at least that time (the lower bound of the search)
struct rows_cover {
    int64_t step = 16;
    std::vector<int64_t> us;

    template <typename F>
    void init(int64_t n, int64_t rows_max, const F & least) {
        // (long prompts: larger steps, at most COVER_STEPS of them)
        while (n / step > COVER_STEPS) {
            step *= 2;
        }
        us.assign(n / step + 1, 0);
        const int64_t n_max = std::min<int64_t>(us.size() - 1, (rows_max + step - 1) / step);
        // a pass that covers i steps has more than (i - 1) x step rows
        std::vector<int64_t> pass(n_max + 1, 0);
        for (int64_t i = 1; i <= n_max; ++i) {
            pass[i] = least((i - 1)*step + 1);
        }
        for (int64_t k = 1; k < (int64_t) us.size(); ++k) {
            int64_t best = std::numeric_limits<int64_t>::max();
            for (int64_t i = 1; i <= std::min(k, n_max); ++i) {
                best = std::min(best, us[k - i] + pass[i]);
            }
            us[k] = best;
        }
    }

    int64_t at(int64_t rows) const {
        return us[rows / step];
    }
};

static server_prefill_plan solve_phase_search(
        const std::vector<slot_work_view> & views,
        const std::vector<int32_t>        & start_w,
        const std::vector<int32_t>        & goal_w,
        const std::vector<int32_t>        & flushed_base_w,
        int32_t                             n_batch_max,
        cached_oracle                     & oracle,
        bool                                ws_before,
        pass_res                            res_before) {
    const int K = (int) views.size();
    // the cells each slot of the input holds at a pass from the state done (the slots this phase does not plan: what
    // they hold now), -1 for the slots of the pass: the KV cache maps those of the others (llama_ubatch_query)
    auto layout_at = [&](const std::vector<int32_t> & done, const std::vector<int> & pass) {
        std::vector<int32_t> cells = oracle.base_cells;
        for (int i = 0; i < K; ++i) {
            if (views[i].slot_idx >= 0 && (size_t) views[i].slot_idx < cells.size()) {
                cells[views[i].slot_idx] = views[i].cells_at(done[i]);
            }
        }
        for (int i : pass) {
            if (views[i].slot_idx >= 0 && (size_t) views[i].slot_idx < cells.size()) {
                cells[views[i].slot_idx] = -1;
            }
        }
        return cells;
    };
    // the rows the slots of a pass from the state done have left to the end of their prompts (the reservation)
    auto rows_left = [&](const std::vector<int32_t> & done, const std::vector<int> & pass) {
        int32_t most = 0;
        for (int i : pass) {
            most = std::max(most, views[i].work_len() - done[i]);
        }
        return (int64_t) pass.size() * most;
    };
    bool any_work = false;
    bool any_ced  = false;
    for (int i = 0; i < K; ++i) {
        if (goal_w[i] > start_w[i]) {
            any_work = true;
        }
        any_ced = any_ced || views[i].dsv4_ced;
    }

    server_prefill_plan empty_plan;
    empty_plan.ws_used = ws_before;
    if (!any_work) {
        return empty_plan;
    }

    // Exact 1D DP fast-path for K == 1 active slot.
    int n_nonzero = 0;
    int solo_idx  = -1;
    for (int i = 0; i < K; ++i) {
        if (goal_w[i] > start_w[i]) {
            ++n_nonzero;
            solo_idx = i;
        }
    }

    if (n_nonzero == 1 && !oracle.greedy_only) {
        // (position, batch seqs, ubatch, ws_used)
        using dp_key = std::tuple<int32_t, int32_t, int32_t, int32_t>;
        const auto & vw = views[solo_idx];
        const int32_t beg = start_w[solo_idx];
        const int32_t end = goal_w[solo_idx];
        const std::vector<int32_t> solo_layout = layout_at(start_w, { solo_idx });

        std::map<dp_key, server_prefill_cost> best_cost;
        struct edge_rec {
            int32_t prev_pos = 0;
            int32_t prev_k   = 0;
            int32_t prev_ub  = 0;
            int32_t prev_u   = 0;
            int32_t prev_ws   = 0;
            server_prefill_step step;
        };
        std::map<dp_key, edge_rec> parent;

        auto cmp = [](const std::pair<server_prefill_cost, dp_key> & a,
                      const std::pair<server_prefill_cost, dp_key> & b) {
            return b.first < a.first;
        };
        using pq_item = std::pair<server_prefill_cost, dp_key>;
        std::priority_queue<pq_item, std::vector<pq_item>, decltype(cmp)> pq(cmp);

        const dp_key st0 = { beg, res_before.k, res_before.ub, ws_before ? 1 : 0 };
        best_cost[st0] = {};
        pq.push({ {}, st0 });

        dp_key goal_key = { -1, 0, 0, 0 };
        bool    goal_ws  = ws_before;
        int64_t goal_dec = 0;
        server_prefill_cost goal_best;
        bool found_goal = false;

        while (!pq.empty()) {
            const auto [cur_c, key] = pq.top();
            pq.pop();
            auto it_b = best_cost.find(key);
            if (it_b == best_cost.end() || it_b->second < cur_c) {
                continue;
            }
            const int32_t pos     = std::get<0>(key);
            const int32_t prev_k  = std::get<1>(key);
            const int32_t prev_ub = std::get<2>(key);
            const bool    ws_cur  = std::get<3>(key) != 0;
            if (found_goal && !(cur_c < goal_best)) {
                break;
            }
            if (pos == end) {
                server_prefill_cost fin = cur_c;
                bool    fin_ws  = ws_cur;
                int64_t fin_dec = 0;
                if (vw.dsv4_ced && end == vw.work_len()) {
                    const int32_t def_len = std::max<int32_t>(0, end - flushed_base_w[solo_idx]);
                    const server_prefill_cost dec = eval_decoder_flush_cost({ def_len }, { vw.cells_at(end) }, oracle, true, fin_ws);
                    fin += dec;
                    fin_dec = dec.est_us;
                }
                if (!found_goal || fin < goal_best) {
                    found_goal = true;
                    goal_best  = fin;
                    goal_key   = key;
                    goal_ws    = fin_ws;
                    goal_dec   = fin_dec;
                }
                continue;
            }

            std::vector<int32_t> cands;
            const auto * sp_at = vw.span_at(pos);
            if (sp_at && !sp_at->mixable) {
                cands.push_back(sp_at->len);
            } else if (!vw.can_split) {
                cands.push_back(end - pos);
            } else {
                const int32_t cells_cur = vw.cells_at(pos);
                const bool m_cur = vw.interval_has_media(pos, end);
                const int64_t left_cur = vw.work_len() - pos;
                const int32_t ub_low  = std::min(n_batch_max, oracle.pass_cap(1, cells_cur, m_cur, solo_layout, left_cur));
                const int32_t cells_hi = vw.cells_at(std::min(end, pos + ub_low));
                const int32_t ub_hi   = std::min(n_batch_max, oracle.pass_cap(1, cells_hi, m_cur, solo_layout, left_cur));

                const int32_t step_hi = vw.clamp_advance(pos, std::min(end - pos, ub_hi));
                if (step_hi > 0) {
                    cands.push_back(step_hi);
                }
                const int32_t step_lo = vw.clamp_advance(pos, std::min(end - pos, ub_low));
                if (step_lo > 0 && step_lo != step_hi) {
                    cands.push_back(step_lo);
                }
                // the remainder first, whole passes after it (a small remainder runs while the GPU tier is there)
                const int32_t step_rem = vw.clamp_advance(pos, (end - pos) % std::max<int32_t>(1, ub_hi));
                if (step_rem > 0) {
                    cands.push_back(step_rem);
                }
                // as much as a DEC pass takes, the rest after it
                for (int32_t rows : { oracle.costs.tier_rows, oracle.costs.cpu_rows }) {
                    const int32_t step_small = rows < end - pos ? vw.clamp_advance(pos, rows) : 0;
                    if (step_small > 0) {
                        cands.push_back(step_small);
                    }
                }
                // the most that fits a pass which ends in each of the next steps of 4096 cells: what fits does not always fall with the
                // cells (GLM-5.4 takes more tokens at 12k cells than at 8k)
                const int32_t cells_max = vw.cells_at(std::min(end, pos + n_batch_max));
                for (int32_t mult = (cells_cur / 4096 + 1) * 4096; mult < cells_max + 4096; mult += 4096) {
                    const int32_t w_cliff = mult - vw.cached_tokens + vw.swa_replay_len;
                    const int32_t ub      = std::min(n_batch_max, oracle.pass_cap(1, std::min(mult, cells_max), m_cur, solo_layout, left_cur));
                    const int32_t d_cliff = vw.clamp_advance(pos, std::min({ end - pos, w_cliff - pos, ub }));
                    if (d_cliff > 0) {
                        cands.push_back(d_cliff);
                    }
                }
                for (const auto & sp : vw.media_spans) {
                    if (sp.start > pos && sp.start - pos <= ub_low && sp.start <= end) {
                        const int32_t d_m = vw.clamp_advance(pos, sp.start - pos);
                        if (d_m > 0) {
                            cands.push_back(d_m);
                        }
                    }
                }
            }

            std::sort(cands.begin(), cands.end());
            cands.erase(std::unique(cands.begin(), cands.end()), cands.end());

            for (int32_t step_tok : cands) {
                const int32_t npos = pos + step_tok;
                if (npos > end) {
                    continue;
                }
                const bool has_m = vw.interval_has_media(pos, npos);
                const int32_t c_end = vw.cells_at(npos);
                const int32_t enc_ub = std::min(n_batch_max, oracle.pass_cap(1, c_end, has_m, solo_layout, vw.work_len() - pos));
                if (step_tok > enc_ub) {
                    continue;
                }
                server_prefill_cost nc = cur_c;
                bool ws = ws_cur;
                const pass_price price = oracle.add_pass(nc, ws, 1, step_tok, step_tok, vw.interval_no_tier(pos, npos));
                int32_t res_k  = 0;
                int32_t res_ub = 0;
                oracle.reserve(nc, price, prev_k, prev_ub, 1, enc_ub, vw.work_len() - pos, res_k, res_ub);
                const dp_key nkey = { npos, res_k, res_ub, ws ? 1 : 0 };
                auto it_n = best_cost.find(nkey);
                if (it_n == best_cost.end() || nc < it_n->second) {
                    best_cost[nkey] = nc;
                    server_prefill_step st;
                    st.type = SERVER_PREFILL_STEP_BATCH;
                    st.slot_idxs = { vw.slot_idx };
                    st.n_tokens_per = { step_tok };
                    st.target_ubatch = enc_ub;
                    st.n_batch_cap = std::min(n_batch_max, enc_ub);
                    st.need_output = (npos == end && end == vw.work_len());
                    price.to(st);
                    parent[nkey] = { pos, prev_k, prev_ub, step_tok, ws_cur ? 1 : 0, st };
                    pq.push({ nc, nkey });
                }
            }
        }

        oracle.n_states += (int64_t) best_cost.size();
        server_prefill_plan res;
        res.ws_used = ws_before;
        if (found_goal) {
            res.cost = goal_best;
            res.ws_used = goal_ws;
            auto cur = goal_key;
            while (std::get<0>(cur) != beg) {
                const auto & rec = parent.at(cur);
                res.steps.push_back(rec.step);
                cur = { rec.prev_pos, rec.prev_k, rec.prev_ub, rec.prev_ws };
            }
            std::reverse(res.steps.begin(), res.steps.end());
            if (!res.steps.empty()) {
                res.steps.back().dec_us = goal_dec;
            }
        }
        return res;
    }

    // Multi-slot unified A* solver (K >= 2).
    struct search_state {
        std::vector<int32_t> done;
        int32_t prev_k  = 0;
        int32_t prev_ub = 0;     // the ubatch reserved for the last pass (pass_reserves)
        bool    ws_used = false; // a pass took the prompt workspace

        bool operator==(const search_state & o) const {
            return done == o.done && prev_k == o.prev_k && prev_ub == o.prev_ub && ws_used == o.ws_used;
        }
    };
    struct search_state_hash {
        size_t operator()(const search_state & q) const {
            size_t h = hash_ints(hash_ints(hash_ints(0, q.prev_k), q.prev_ub), q.ws_used);
            for (int32_t v : q.done) {
                h = hash_ints(h, v);
            }
            return h;
        }
    };

    const std::vector<int32_t> & phase_end = goal_w;

    auto is_phase_done = [&](const std::vector<int32_t> & d) {
        for (int i = 0; i < K; ++i) {
            if (d[i] < phase_end[i]) {
                return false;
            }
        }
        return true;
    };

    // Precompute capacity upper bounds for the admissible A* heuristic.
    int32_t min_start_cells = views[0].cells_at(start_w[0]);
    for (int i = 1; i < K; ++i) {
        min_start_cells = std::min(min_start_cells, views[i].cells_at(start_w[i]));
    }
    // (the pass of k slots that leaves the least KV to the others: those that hold the most cells)
    std::vector<int> by_cells(K);
    std::iota(by_cells.begin(), by_cells.end(), 0);
    std::sort(by_cells.begin(), by_cells.end(), [&](int a, int b) {
        return views[a].cells_at(start_w[a]) > views[b].cells_at(start_w[b]);
    });
    auto bound_layout = [&](int k) {
        return layout_at(start_w, std::vector<int>(by_cells.begin(), by_cells.begin() + k));
    };
    // (a pass that takes all its slots have left may be up to 255 rows larger than the multiple of 256, see pass_cap)
    const int64_t rows_all = rows_left(start_w, by_cells);
    int32_t max_enc_ub_1   = (int32_t) std::min<int64_t>(n_batch_max, rows_all);
    int32_t max_enc_ub_any = max_enc_ub_1;
    if (oracle.no_tier || rows_all > oracle.costs.tier_rows) {
        const auto bound_cap = [&](int k) {
            return std::min(n_batch_max, oracle.pass_cap(k, min_start_cells, false, bound_layout(k), 0) + 255);
        };
        max_enc_ub_1   = bound_cap(1);
        max_enc_ub_any = max_enc_ub_1;
        for (int k = 2; k <= K; ++k) {
            max_enc_ub_any = std::max(max_enc_ub_any, bound_cap(k));
        }
    }

    // Precompute per-slot decoder lower bounds (zero allocation inside lower_bound).
    std::vector<int32_t> slot_dec_dl(K, 0);
    std::vector<int64_t> slot_dec_lb_max(K, 0);
    int32_t max_dec_ub = std::max(K, oracle.costs.tier_rows); // the most rows of a decoder chunk (eval_decoder_flush_cost)
    if (any_ced) {
        for (int i = 0; i < K; ++i) {
            if (views[i].dsv4_ced && phase_end[i] == views[i].work_len()) {
                int32_t dl = std::max<int32_t>(0, phase_end[i] - flushed_base_w[i]);
                if (oracle.ced_tail_cap > 0) {
                    dl = std::min(dl, oracle.ced_tail_cap);
                }
                if (dl > 0) {
                    slot_dec_dl[i] = dl;
                    int32_t du_per_s = 1;
                    const int32_t c_end = views[i].cells_at(phase_end[i]);
                    for (int k = 1; k <= K; ++k) {
                        const int32_t dec_ub = oracle.query(k, c_end, false, {}).dec_ub;
                        du_per_s   = std::max(du_per_s, dec_ub / k);
                        max_dec_ub = std::max(max_dec_ub, dec_ub);
                    }
                    slot_dec_lb_max[i] = (dl + du_per_s - 1) / du_per_s;
                }
            }
        }
    }

    // the least time of the tokens left: of the prompt passes, each with its gap, and of the decoder chunks
    rows_cover enc_cover;
    rows_cover dec_cover;
    if (oracle.costs.priced) {
        const auto & cs = oracle.costs;
        const int32_t small_rows = std::max(cs.tier_rows, cs.cpu_rows);
        // of a pass of that many rows or more: no curve falls
        const auto least = [&](int64_t rows) {
            int64_t us = cs.price[SERVER_PREFILL_PASS_STREAM].at(rows);
            if (rows <= small_rows) {
                us = std::min({ us, cs.price[SERVER_PREFILL_PASS_DEC].at(rows), cs.price_no_tier.at(rows) });
            }
            return us;
        };
        int64_t n_enc = 0;
        int64_t n_dec = 0;
        for (int i = 0; i < K; ++i) {
            n_enc += std::max<int32_t>(0, phase_end[i] - start_w[i]);
            n_dec += slot_dec_dl[i];
        }
        enc_cover.init(n_enc, std::max(max_enc_ub_any, small_rows), [&](int64_t rows) { return least(rows) + cs.gap_us; });
        dec_cover.init(n_dec, max_dec_ub, [&](int64_t rows) { return (int64_t) (cs.dec_factor * (double) least(rows)); });
    }

    // Admissible lower bound on the cost from the state (d, ws_used): each part of it at most what any plan from there
    // has (allocation-free).
    auto lower_bound = [&](const std::vector<int32_t> & d, bool ws_used) -> server_prefill_cost {
        int32_t rs = 0;
        int32_t solo_idx_rem = -1;
        int64_t rem_sum = 0;
        int32_t rem_max = 0;
        int32_t c_goal_max = 0;
        bool any_media_rem = false;
        int64_t dec_lb = 0;
        int64_t dec_real_lb = 0;

        for (int i = 0; i < K; ++i) {
            const int32_t r = phase_end[i] - d[i];
            if (r > 0) {
                ++rs;
                solo_idx_rem = i;
                rem_sum += r;
                rem_max = std::max(rem_max, r);
                c_goal_max = std::max(c_goal_max, views[i].cells_at(phase_end[i]));
                if (!any_media_rem && views[i].interval_has_media(d[i], phase_end[i])) {
                    any_media_rem = true;
                }
                if (slot_dec_dl[i] > 0) {
                    dec_real_lb += slot_dec_dl[i];
                    dec_lb = std::max(dec_lb, slot_dec_lb_max[i]);
                }
            }
        }
        server_prefill_cost lb;
        if (rs == 0) {
            return lb;
        }

        int64_t enc_lb = std::max<int64_t>(
            (rem_sum + max_enc_ub_any - 1) / max_enc_ub_any,
            (rem_max + max_enc_ub_1 - 1) / max_enc_ub_1);

        if (enc_lb < 2) {
            bool blocked_by_non_mix = false;
            if (rs > 1) {
                for (int i = 0; i < K; ++i) {
                    if (d[i] < phase_end[i]) {
                        for (const auto & sp : views[i].media_spans) {
                            if (!sp.mixable && sp.start < phase_end[i] && sp.start + sp.len > d[i]) {
                                blocked_by_non_mix = true;
                                break;
                            }
                        }
                        if (blocked_by_non_mix) {
                            break;
                        }
                    }
                }
            } else {
                const int idx = solo_idx_rem;
                for (const auto & sp : views[idx].media_spans) {
                    if (!sp.mixable && sp.start < phase_end[idx] && sp.start + sp.len > d[idx]) {
                        if (sp.start != d[idx] || sp.len != phase_end[idx] - d[idx]) {
                            blocked_by_non_mix = true;
                            break;
                        }
                    }
                }
            }
            std::vector<int> rem_pass;
            for (int i = 0; i < K; ++i) {
                if (d[i] < phase_end[i]) {
                    rem_pass.push_back(i);
                }
            }
            const int32_t enc_1pass = std::min(n_batch_max, oracle.pass_cap(rs, c_goal_max, any_media_rem, layout_at(d, rem_pass),
                        rows_left(d, rem_pass)));
            const bool one_pass_ok = !blocked_by_non_mix && ((int64_t) rs * (int64_t) rem_max <= (int64_t) enc_1pass);
            if (!one_pass_ok) {
                enc_lb = 2;
            }
        }

        // a media chunk longer than cpu_rows takes a STREAM pass: the STREAM passes
        // that the remaining long chunks need at least, and their rows
        int64_t long_rows = 0;
        for (int i = 0; i < K; ++i) {
            for (const auto & sp : views[i].media_spans) {
                if (sp.start >= d[i] && sp.start + sp.len <= phase_end[i] && sp.len > oracle.costs.cpu_rows) {
                    long_rows += sp.len;
                }
            }
        }
        const int64_t n_long = (long_rows + max_enc_ub_any - 1) / max_enc_ub_any;

        // without a row limit for DEC every pass, and every decoder chunk, is a STREAM pass
        const auto & cs = oracle.costs;
        const server_prefill_pass_cost & ps = cs.price[SERVER_PREFILL_PASS_STREAM];
        const int32_t small_rows = std::max(cs.tier_rows, cs.cpu_rows);
        lb.n_passes[SERVER_PREFILL_PASS_STREAM] = small_rows > 0 ? n_long : enc_lb + dec_lb;
        lb.n_passes[SERVER_PREFILL_PASS_DEC]    = std::max<int64_t>(0, enc_lb + dec_lb - lb.n_passes[SERVER_PREFILL_PASS_STREAM]);
        lb.total_real_tokens = rem_sum + dec_real_lb;

        // the time: at least one STREAM pass and the other passes DEC (with the tier while no pass took the prompt
        // workspace), or all of it in DEC passes (their rows cost nothing extra); without DEC every token is a row of a
        // STREAM pass
        if (small_rows > 0) {
            int64_t s_min = std::min(ps.fixed_us, cs.price_no_tier.fixed_us);
            if (!ws_used) {
                s_min = std::min(s_min, cs.price[SERVER_PREFILL_PASS_DEC].fixed_us);
            }
            const int64_t n_small = std::max<int64_t>(enc_lb, (rem_sum + small_rows - 1) / small_rows);
            lb.est_us = std::min(ps.fixed_us + (enc_lb - 1)*s_min, n_small*s_min);
            if (long_rows > 0) {
                lb.est_us = std::max(lb.est_us, n_long*ps.fixed_us + (int64_t) (ps.row_us * (double) long_rows));
            }
            lb.est_us += (int64_t) (cs.dec_factor * (double) (dec_lb*s_min));
        } else {
            lb.est_us = enc_lb*ps.fixed_us + (int64_t) (ps.row_us * (double) rem_sum) +
                (int64_t) (cs.dec_factor * ((double) (dec_lb*ps.fixed_us) + ps.row_us * (double) dec_real_lb));
        }
        // every plan from here runs at least enc_lb passes, each with its gap
        lb.est_us += enc_lb*cs.gap_us;
        if (cs.priced) {
            lb.est_us = std::max(lb.est_us, enc_cover.at(rem_sum) + dec_cover.at(dec_real_lb));
        }
        return lb;
    };

    search_state init_st{ start_w, res_before.k, res_before.ub, ws_before };

    // Safe greedy completion with CED hold-back: provides an immediate valid plan & tight upper bound for A*.
    // (from a state of the search at its cost: the plan from there)
    auto build_greedy_plan = [&](const search_state & from, const server_prefill_cost & from_cost) -> server_prefill_plan {
        server_prefill_plan gp;
        search_state st = from;
        server_prefill_cost cur_c = from_cost;
        bool ws_used = from.ws_used;
        while (!is_phase_done(st.done)) {
            std::vector<int> act;
            for (int i = 0; i < K; ++i) {
                if (st.done[i] < phase_end[i]) {
                    act.push_back(i);
                }
            }
            int solo_nm = -1;
            for (int idx : act) {
                const auto * sp = views[idx].span_at(st.done[idx]);
                if (sp && !sp->mixable) {
                    solo_nm = idx;
                    break;
                }
            }
            if (solo_nm >= 0) {
                const int32_t len = views[solo_nm].span_at(st.done[solo_nm])->len;
                search_state nst = st;
                nst.done[solo_nm] += len;
                const int32_t enc_ub = std::min(n_batch_max, oracle.pass_cap(1, views[solo_nm].cells_at(nst.done[solo_nm]), true,
                            layout_at(st.done, { solo_nm }), rows_left(st.done, { solo_nm })));
                pass_price price = oracle.add_pass(cur_c, ws_used, 1, len, len, true);
                oracle.reserve(cur_c, price, st.prev_k, st.prev_ub, 1, enc_ub, views[solo_nm].work_len() - st.done[solo_nm],
                        nst.prev_k, nst.prev_ub);
                const bool reach_end = (nst.done[solo_nm] == views[solo_nm].work_len());
                if (reach_end && views[solo_nm].dsv4_ced) {
                    std::vector<int32_t> fl(K, 0);
                    std::vector<int32_t> ce(K, 0);
                    fl[solo_nm] = std::max<int32_t>(0, nst.done[solo_nm] - flushed_base_w[solo_nm]);
                    ce[solo_nm] = views[solo_nm].cells_at(nst.done[solo_nm]);
                    const server_prefill_cost dec = eval_decoder_flush_cost(fl, ce, oracle, true, ws_used);
                    cur_c += dec;
                    price.dec_us = dec.est_us;
                }
                server_prefill_step step;
                step.type = SERVER_PREFILL_STEP_BATCH;
                step.slot_idxs = { views[solo_nm].slot_idx };
                step.n_tokens_per = { len };
                step.target_ubatch = enc_ub;
                step.n_batch_cap = std::min(n_batch_max, enc_ub);
                step.need_output = reach_end;
                price.to(step);
                gp.steps.push_back(std::move(step));
                st = nst;
                continue;
            }

            // the pass: of the slots that hold the fewest cells (the KV of a pass maps each of its slots to the cells
            // of the longest one), as many as give the least estimated time per token (then the most tokens), each with
            // an equal share of the cap (CED slots hold back their tails until the pass that ends them all)
            std::vector<int> by_c = act;
            std::stable_sort(by_c.begin(), by_c.end(), [&](int a, int b) {
                return views[a].cells_at(st.done[a]) < views[b].cells_at(st.done[b]);
            });
            std::vector<int> b_idxs;
            std::vector<int32_t> b_adv;
            double best_rate = 0.0;
            int64_t best_tok = 0;
            bool any_m = false;
            for (int ks = 1; ks <= (int) by_c.size(); ++ks) {
                std::vector<int> sub(by_c.begin(), by_c.begin() + ks);
                std::sort(sub.begin(), sub.end());
                int32_t max_c   = 0;
                int32_t max_rem = 0;
                bool    sub_m   = false;
                for (int idx : sub) {
                    max_c   = std::max(max_c, views[idx].cells_at(phase_end[idx]));
                    max_rem = std::max(max_rem, phase_end[idx] - st.done[idx]);
                    sub_m   = sub_m || views[idx].interval_has_media(st.done[idx], phase_end[idx]);
                }
                const int32_t enc_sub   = std::min(n_batch_max, oracle.pass_cap(ks, max_c, sub_m, layout_at(st.done, sub), rows_left(st.done, sub)));
                const int32_t share_sub = std::max<int32_t>(1, enc_sub / ks);
                const bool final_batch  = (int) act.size() == ks && max_rem <= share_sub;

                std::vector<int>     c_idxs;
                std::vector<int32_t> c_adv;
                int32_t c_max = 0;
                int64_t c_tok = 0;
                bool    c_nt  = false; // media or SWA replay
                bool    c_ced_end = false; // a CED prompt ends in a pass of fewer than all slots (its decoder alone)
                for (int idx : sub) {
                    const int32_t rem = phase_end[idx] - st.done[idx];
                    int32_t cap = std::min(rem, share_sub);
                    if (!final_batch && views[idx].dsv4_ced && views[idx].can_split && phase_end[idx] == views[idx].work_len()) {
                        const int32_t hold = slot_hold_tokens(views[idx], phase_end[idx]);
                        if (rem > hold) {
                            cap = std::min(cap, rem - hold);
                        }
                    }
                    const int32_t t = views[idx].clamp_advance(st.done[idx], cap);
                    if (t > 0) {
                        c_idxs.push_back(idx);
                        c_adv.push_back(t);
                        c_max = std::max(c_max, t);
                        c_tok += t;
                        c_nt = c_nt || views[idx].interval_no_tier(st.done[idx], st.done[idx] + t);
                        c_ced_end = c_ced_end || (views[idx].dsv4_ced && st.done[idx] + t == views[idx].work_len());
                    }
                }
                if (c_tok == 0 || (c_ced_end && ks < (int) act.size())) {
                    continue;
                }
                server_prefill_cost c_cost;
                bool c_ws = ws_used;
                oracle.add_pass(c_cost, c_ws, (int32_t) c_idxs.size(), c_max, c_tok, c_nt);
                const double rate = (double) c_cost.est_us / (double) c_tok;
                if (b_idxs.empty() || rate < best_rate || (rate == best_rate && c_tok > best_tok)) {
                    best_rate = rate;
                    best_tok  = c_tok;
                    b_idxs    = std::move(c_idxs);
                    b_adv     = std::move(c_adv);
                    any_m     = sub_m;
                }
            }

            if (b_idxs.empty()) {
                const int idx = act[0];
                const int32_t rem = phase_end[idx] - st.done[idx];
                const int32_t enc_ub_1 = std::min(n_batch_max, oracle.pass_cap(1, views[idx].cells_at(phase_end[idx]), any_m,
                            layout_at(st.done, { idx }), rows_left(st.done, { idx })));
                const int32_t t = std::max<int32_t>(1, views[idx].clamp_advance(st.done[idx], std::min(rem, enc_ub_1)));
                b_idxs.push_back(idx);
                b_adv.push_back(t);
            }

            const int32_t ks_b = (int32_t) b_idxs.size();
            int32_t max_c_b = 0;
            bool any_m_b  = false;
            bool any_nt_b = false; // media or SWA replay
            for (size_t j = 0; j < b_idxs.size(); ++j) {
                const int idx = b_idxs[j];
                max_c_b  = std::max(max_c_b, views[idx].cells_at(st.done[idx] + b_adv[j]));
                any_m_b  = any_m_b  || views[idx].interval_has_media(st.done[idx], st.done[idx] + b_adv[j]);
                any_nt_b = any_nt_b || views[idx].interval_no_tier(st.done[idx], st.done[idx] + b_adv[j]);
            }
            const int64_t left_b = rows_left(st.done, b_idxs);
            const int32_t enc_ub = std::min(n_batch_max, oracle.pass_cap(ks_b, max_c_b, any_m_b, layout_at(st.done, b_idxs), left_b));
            const int32_t share_b = std::max<int32_t>(1, enc_ub / ks_b);

            int32_t max_tok = 0;
            int64_t sum_tok = 0;
            search_state nst = st;
            bool any_reach_end = false;
            bool any_ced_finish = false;
            for (size_t j = 0; j < b_idxs.size(); ++j) {
                const int idx = b_idxs[j];
                if (b_adv[j] > share_b) {
                    const int32_t clamped = views[idx].clamp_advance(st.done[idx], share_b);
                    if (clamped > 0) {
                        b_adv[j] = clamped;
                    }
                }
                max_tok = std::max(max_tok, b_adv[j]);
                sum_tok += b_adv[j];
                nst.done[idx] += b_adv[j];
                if (nst.done[idx] == views[idx].work_len()) {
                    any_reach_end = true;
                    if (views[idx].dsv4_ced) {
                        any_ced_finish = true;
                    }
                }
            }
            pass_price price = oracle.add_pass(cur_c, ws_used, ks_b, max_tok, sum_tok, any_nt_b);
            oracle.reserve(cur_c, price, st.prev_k, st.prev_ub, ks_b, enc_ub, (int32_t) (left_b / ks_b), nst.prev_k, nst.prev_ub);
            if (any_ced_finish) {
                std::vector<int32_t> fl(K, 0);
                std::vector<int32_t> ce(K, 0);
                for (int idx : b_idxs) {
                    if (views[idx].dsv4_ced && nst.done[idx] == views[idx].work_len()) {
                        fl[idx] = std::max<int32_t>(0, nst.done[idx] - flushed_base_w[idx]);
                        ce[idx] = views[idx].cells_at(nst.done[idx]);
                    }
                }
                const server_prefill_cost dec = eval_decoder_flush_cost(fl, ce, oracle, true, ws_used);
                cur_c += dec;
                price.dec_us = dec.est_us;
            }
            server_prefill_step step;
            step.type = SERVER_PREFILL_STEP_BATCH;
            for (int idx : b_idxs) {
                step.slot_idxs.push_back(views[idx].slot_idx);
            }
            step.n_tokens_per = std::move(b_adv);
            step.target_ubatch = enc_ub;
            step.n_batch_cap = std::min(n_batch_max, enc_ub);
            step.need_output = any_reach_end;
            price.to(step);
            gp.steps.push_back(std::move(step));
            st = nst;
        }
        gp.cost = cur_c;
        gp.ws_used = ws_used;
        return gp;
    };

    server_prefill_plan greedy_plan = build_greedy_plan(init_st, {});
    if (oracle.greedy_only) {
        return greedy_plan;
    }
    bool have_ub = !greedy_plan.steps.empty();
    bool found_astar = false;
    server_prefill_cost best_end_cost = greedy_plan.cost;

    // the states seen: the least cost to them and the pass there (the steps of a plan are those passes: the slots a
    // pass advances, by how much, its ubatch)
    struct search_node {
        search_state        st;
        server_prefill_cost g;
        int32_t             parent = -1;
        int32_t             enc_ub = 0;
        pass_price          price;
        server_prefill_cost f; // g + the lower bound of the rest
    };
    std::vector<search_node> nodes;
    std::unordered_map<search_state, int32_t, search_state_hash> node_of;

    auto pq_cmp = [](const std::pair<server_prefill_cost, int32_t> & a,
                     const std::pair<server_prefill_cost, int32_t> & b) {
        return b.first < a.first;
    };
    using multi_pq_item = std::pair<server_prefill_cost, int32_t>;
    std::priority_queue<multi_pq_item, std::vector<multi_pq_item>, decltype(pq_cmp)> pq(pq_cmp);
    const auto push = [&](int32_t id) {
        server_prefill_cost order = nodes[id].f;
        order.est_us = nodes[id].g.est_us + (int64_t) (BOUND_WEIGHT * (double) (nodes[id].f.est_us - nodes[id].g.est_us));
        pq.push({ order, id });
    };

    // a pass from the state of node from to nst at cost ng: a new state, or a better way to one seen
    auto relax = [&](int32_t from, search_state && nst, const server_prefill_cost & ng, const server_prefill_cost & nf, int32_t enc_ub,
            const pass_price & price) {
        auto it_n = node_of.find(nst);
        if (it_n != node_of.end()) {
            search_node & n = nodes[it_n->second];
            if (ng < n.g) {
                n.g      = ng;
                n.parent = from;
                n.enc_ub = enc_ub;
                n.price  = price;
                n.f      = nf;
                push(it_n->second);
            }
            return;
        }
        const int32_t id = (int32_t) nodes.size();
        node_of.emplace(nst, id);
        nodes.push_back({ std::move(nst), ng, from, enc_ub, price, nf });
        push(id);
    };

    nodes.push_back({ init_st, {}, -1, 0, {}, lower_bound(start_w, ws_before) });
    node_of.emplace(init_st, 0);
    push(0);

    // the search is bounded (the server plans again before every pass, its main loop waits): by the states it sees,
    // SEARCH_STATES and what is left of SOLVE_STATES of the solve, and by the passes it tries, SEARCH_TRIES and SOLVE_TRIES.
    // cut short, the plan is the best one found, at least the best first pass the search made and then the greedy passes
    const int64_t max_tries = std::min<int64_t>(SOLVE_TRIES, oracle.n_tries + SEARCH_TRIES);
    const size_t max_states = (size_t) std::max<int64_t>(1, std::min<int64_t>(SEARCH_STATES, SOLVE_STATES - oracle.n_states));

    auto generate_subsets = [&](const std::vector<int32_t> & d, int32_t S_all) {
        std::vector<int> rem_ids;
        std::vector<int> mix_ids;
        for (int i = 0; i < K; ++i) {
            if (d[i] < phase_end[i]) {
                rem_ids.push_back(i);
                const auto * sp = views[i].span_at(d[i]);
                if (!sp || sp->mixable) {
                    mix_ids.push_back(i);
                }
            }
        }
        std::vector<std::vector<int>> subs;
        if (rem_ids.empty()) {
            return subs;
        }

        if ((int) rem_ids.size() <= 5) {
            const int M = (int) rem_ids.size();
            for (int mask = 1; mask < (1 << M); ++mask) {
                std::vector<int> sub;
                bool valid = true;
                for (int b = 0; b < M; ++b) {
                    if (mask & (1 << b)) {
                        const int idx = rem_ids[b];
                        const auto * sp = views[idx].span_at(d[idx]);
                        if (sp && !sp->mixable && __builtin_popcount((unsigned) mask) > 1) {
                            valid = false;
                            break;
                        }
                        sub.push_back(idx);
                    }
                }
                if (valid) {
                    subs.push_back(std::move(sub));
                }
            }
            return subs;
        }

        // Structured candidate subsets for |R| >= 6:
        // Solo !mixable if any exists, overflow subset, plus top-k by remaining and cell watermarks.
        for (int idx : rem_ids) {
            const auto * sp = views[idx].span_at(d[idx]);
            if (sp && !sp->mixable) {
                subs.push_back({ idx });
            }
        }
        auto add_k_from_sorted = [&](const std::vector<int> & order) {
            for (int k = 1; k <= (int) order.size(); ++k) {
                std::vector<int> sub(order.begin(), order.begin() + k);
                std::sort(sub.begin(), sub.end());
                subs.push_back(std::move(sub));
            }
        };
        if (!mix_ids.empty()) {
            {
                auto ord = mix_ids;
                std::sort(ord.begin(), ord.end(), [&](int a, int b) {
                    return (phase_end[a] - d[a]) > (phase_end[b] - d[b]);
                });
                add_k_from_sorted(ord);
            }
            {
                auto ord = mix_ids;
                std::sort(ord.begin(), ord.end(), [&](int a, int b) {
                    return (phase_end[a] - d[a]) < (phase_end[b] - d[b]);
                });
                add_k_from_sorted(ord);
            }
            {
                auto ord = mix_ids;
                std::sort(ord.begin(), ord.end(), [&](int a, int b) {
                    return views[a].cells_at(d[a]) < views[b].cells_at(d[b]);
                });
                add_k_from_sorted(ord);
            }
            {
                auto ord = mix_ids;
                std::sort(ord.begin(), ord.end(), [&](int a, int b) {
                    return views[a].cells_at(d[a]) > views[b].cells_at(d[b]);
                });
                add_k_from_sorted(ord);
            }
            if (S_all > 0) {
                std::vector<int> overflow;
                for (int idx : mix_ids) {
                    if (phase_end[idx] - d[idx] > S_all) {
                        overflow.push_back(idx);
                    }
                }
                if (!overflow.empty()) {
                    std::sort(overflow.begin(), overflow.end(), [&](int a, int b) {
                        return (phase_end[a] - d[a]) > (phase_end[b] - d[b]);
                    });
                    add_k_from_sorted(overflow);
                }
            }
        }
        std::sort(subs.begin(), subs.end());
        subs.erase(std::unique(subs.begin(), subs.end()), subs.end());
        return subs;
    };

    int32_t best_end_id = -1;
    bool    cut         = false; // the search ran out of its budget
    // the best plan so far, when that is the passes to a state (tail_id) and the greedy passes from there (tail)
    int32_t             tail_id = -1;
    server_prefill_plan tail;
    const auto complete = [&](int32_t id) {
        server_prefill_plan gp = build_greedy_plan(nodes[id].st, nodes[id].g);
        if (!have_ub || gp.cost < best_end_cost) {
            have_ub       = true;
            best_end_cost = gp.cost;
            tail_id       = id;
            tail          = std::move(gp);
        }
    };
    int64_t n_expanded = 0;
    while (!pq.empty()) {
        if (nodes.size() >= max_states || oracle.n_tries >= max_tries) {
            cut = true;
            break;
        }
        const int32_t cur_id = pq.top().second;
        pq.pop();
        const search_state st = nodes[cur_id].st;
        const server_prefill_cost cur_g = nodes[cur_id].g;
        if (have_ub && !(nodes[cur_id].f < best_end_cost)) {
            continue;
        }
        if (is_phase_done(st.done)) {
            if (!have_ub || cur_g < best_end_cost) {
                found_astar = true;
                have_ub = true;
                best_end_cost = cur_g;
                best_end_id = cur_id;
                tail_id = -1;
                tail    = {};
            }
            continue;
        }
        if (++n_expanded % GREEDY_EVERY == 0) {
            complete(cur_id);
        }

        std::vector<int> rem_ids;
        int32_t c_goal_all = 0;
        bool any_media_all_rem = false;
        for (int i = 0; i < K; ++i) {
            if (st.done[i] < phase_end[i]) {
                rem_ids.push_back(i);
                c_goal_all = std::max(c_goal_all, views[i].cells_at(phase_end[i]));
                if (views[i].interval_has_media(st.done[i], phase_end[i])) {
                    any_media_all_rem = true;
                }
            }
        }
        const int32_t rs = (int32_t) rem_ids.size();
        const int32_t enc_all_rem = rs > 0
            ? std::min(n_batch_max, oracle.pass_cap(rs, c_goal_all, any_media_all_rem, layout_at(st.done, rem_ids), rows_left(st.done, rem_ids)))
            : 0;
        const int32_t S_all = rs > 0 ? (enc_all_rem / rs) : 0;

        const auto subs = generate_subsets(st.done, S_all);
        for (const auto & sub : subs) {
            const int ks = (int) sub.size();
            if (ks == 1) {
                const int idx = sub[0];
                const auto * sp = views[idx].span_at(st.done[idx]);
                if (sp && !sp->mixable) {
                    const int32_t len = sp->len;
                    if (st.done[idx] + len > phase_end[idx]) {
                        continue;
                    }
                    oracle.n_tries++;
                    search_state nst = st;
                    nst.done[idx] += len;
                    const int32_t enc_ub = std::min(n_batch_max, oracle.pass_cap(1, views[idx].cells_at(nst.done[idx]), true,
                                layout_at(st.done, { idx }), rows_left(st.done, { idx })));
                    const bool reach_end = (nst.done[idx] == views[idx].work_len());
                    server_prefill_cost ng = cur_g;
                    pass_price price = oracle.add_pass(ng, nst.ws_used, 1, len, len, true);
                    oracle.reserve(ng, price, st.prev_k, st.prev_ub, 1, enc_ub, views[idx].work_len() - st.done[idx], nst.prev_k, nst.prev_ub);
                    if (reach_end && views[idx].dsv4_ced) {
                        std::vector<int32_t> fl(K, 0);
                        std::vector<int32_t> ce(K, 0);
                        fl[idx] = std::max<int32_t>(0, nst.done[idx] - flushed_base_w[idx]);
                        ce[idx] = views[idx].cells_at(nst.done[idx]);
                        const server_prefill_cost dec = eval_decoder_flush_cost(fl, ce, oracle, true, nst.ws_used);
                        ng += dec;
                        price.dec_us = dec.est_us;
                    }
                    server_prefill_cost nf = ng;
                    nf += lower_bound(nst.done, nst.ws_used);
                    if (have_ub && !(nf < best_end_cost)) {
                        continue;
                    }
                    relax(cur_id, std::move(nst), ng, nf, enc_ub, price);
                    continue;
                }
            }

            // Compute max advance per slot in subset bounded by phase_end and media chunks.
            std::vector<int32_t> max_adv(ks, 0);
            int32_t max_cells_now = 0;
            bool    any_media_all = false;
            int32_t min_non_zero  = std::numeric_limits<int32_t>::max();
            int32_t min_hold_non_zero = std::numeric_limits<int32_t>::max();
            for (int j = 0; j < ks; ++j) {
                const int idx = sub[j];
                const int32_t rem = phase_end[idx] - st.done[idx];
                max_adv[j] = views[idx].clamp_advance(st.done[idx], rem);
                if (max_adv[j] <= 0) {
                    min_non_zero = 0;
                    break;
                }
                min_non_zero = std::min(min_non_zero, max_adv[j]);
                max_cells_now = std::max(max_cells_now, views[idx].cells_at(st.done[idx] + max_adv[j]));
                any_media_all = any_media_all || views[idx].interval_has_media(st.done[idx], st.done[idx] + max_adv[j]);
                if (views[idx].dsv4_ced && phase_end[idx] == views[idx].work_len()) {
                    const int32_t h = slot_hold_tokens(views[idx], phase_end[idx]);
                    const int32_t h_rem = rem > h ? rem - h : 0;
                    const int32_t h_adv = h_rem > 0 ? views[idx].clamp_advance(st.done[idx], h_rem) : 0;
                    min_hold_non_zero = std::min(min_hold_non_zero, h_adv);
                } else {
                    min_hold_non_zero = std::min(min_hold_non_zero, max_adv[j]);
                }
            }
            if (min_non_zero <= 0) {
                continue;
            }

            const std::vector<int32_t> sub_layout = layout_at(st.done, sub);
            const int64_t sub_left = rows_left(st.done, sub);
            const int32_t enc_max = std::min(n_batch_max, oracle.pass_cap(ks, max_cells_now, any_media_all, sub_layout, sub_left));
            const int32_t share_full = enc_max / ks;
            int32_t min_cells_now = 0;
            for (int j = 0; j < ks; ++j) {
                min_cells_now = std::max(min_cells_now, views[sub[j]].cells_at(st.done[sub[j]]));
            }
            const int32_t enc_now = std::min(n_batch_max, oracle.pass_cap(ks, min_cells_now, any_media_all, sub_layout, sub_left));
            const int32_t share_now = enc_now / ks;
            if (share_now <= 0 && share_full <= 0) {
                continue;
            }

            // Candidate per-slot limit choices: full share, finish/hold equalized shares, pre-cliff, and leveling.
            std::vector<int32_t> limits;
            if (share_full > 0) {
                limits.push_back(share_full);
                if (min_non_zero < share_full) {
                    limits.push_back(min_non_zero);
                }
            }
            if (share_now > 0 && share_now != share_full) {
                limits.push_back(share_now);
                if (min_non_zero < share_now) {
                    limits.push_back(min_non_zero);
                }
            }
            // the remainder of the longest first, whole shares after it (a small pass runs while the GPU tier is there)
            if (share_full > 0) {
                const int32_t rem_first = *std::max_element(max_adv.begin(), max_adv.end()) % share_full;
                if (rem_first > 0) {
                    limits.push_back(rem_first);
                }
            }
            // as much as a DEC pass takes, the rest after it
            for (int32_t rows : { oracle.costs.tier_rows, oracle.costs.cpu_rows }) {
                const int32_t lim = rows / ks;
                if (lim > 0 && lim < std::max(share_now, share_full) && lim < *std::max_element(max_adv.begin(), max_adv.end())) {
                    limits.push_back(lim);
                }
            }
            if (any_ced && min_hold_non_zero > 0 && min_hold_non_zero <= std::max(share_now, share_full)) {
                limits.push_back(min_hold_non_zero);
            }
            if (enc_now > enc_max) {
                for (int32_t mult = (min_cells_now / 4096 + 1) * 4096; mult <= max_cells_now; mult += 4096) {
                    int32_t max_step_before_cliff = share_now;
                    for (int j = 0; j < ks; ++j) {
                        const int idx = sub[j];
                        const int32_t c0 = views[idx].cells_at(st.done[idx]);
                        const int32_t rem_rp = std::max<int32_t>(0, views[idx].swa_replay_len - st.done[idx]);
                        if (mult > c0) {
                            max_step_before_cliff = std::min(max_step_before_cliff, rem_rp + (mult - c0));
                        }
                    }
                    if (max_step_before_cliff > 0) {
                        limits.push_back(max_step_before_cliff);
                    }
                }
            }
            if (ks < rs && S_all > 0) {
                int32_t max_other_rem = 0;
                for (int idx : rem_ids) {
                    if (!std::binary_search(sub.begin(), sub.end(), idx)) {
                        max_other_rem = std::max(max_other_rem, phase_end[idx] - st.done[idx]);
                    }
                }
                const int32_t targets[2] = { max_other_rem > 0 ? std::min(S_all, max_other_rem) : 0, S_all };
                for (int32_t tgt : targets) {
                    if (tgt <= 0) {
                        continue;
                    }
                    int32_t lev_lim = 0;
                    for (int idx : sub) {
                        lev_lim = std::max(lev_lim, (phase_end[idx] - st.done[idx]) - tgt);
                    }
                    if (lev_lim > 0 && lev_lim <= std::max(share_now, share_full)) {
                        limits.push_back(lev_lim);
                    }
                }
            }

            std::sort(limits.begin(), limits.end());
            limits.erase(std::unique(limits.begin(), limits.end()), limits.end());

            std::vector<std::vector<int32_t>> seen_adv;
            auto push_transition = [&](std::vector<int32_t> adv, int32_t max_tok, int64_t sum_tok,
                                       int32_t max_cells_step, bool step_has_media) -> std::pair<bool, search_state> {
                oracle.n_tries++;
                const int32_t enc_step = std::min(n_batch_max, oracle.pass_cap(ks, max_cells_step, step_has_media, sub_layout, sub_left));
                if ((int64_t) ks * (int64_t) max_tok > (int64_t) enc_step) {
                    return { false, st };
                }
                for (const auto & prev_a : seen_adv) {
                    if (prev_a == adv) {
                        bool any_end = false;
                        search_state tmp = st;
                        for (int j = 0; j < ks; ++j) {
                            tmp.done[sub[j]] += adv[j];
                            if (tmp.done[sub[j]] == views[sub[j]].work_len()) {
                                any_end = true;
                            }
                        }
                        return { any_end, tmp };
                    }
                }
                seen_adv.push_back(adv);

                search_state nst = st;
                bool any_reach_work_end = false;
                bool any_ced_finish     = false;
                bool no_tier            = false; // media or SWA replay
                for (int j = 0; j < ks; ++j) {
                    no_tier = no_tier || views[sub[j]].interval_no_tier(st.done[sub[j]], st.done[sub[j]] + adv[j]);
                    nst.done[sub[j]] += adv[j];
                    if (nst.done[sub[j]] == views[sub[j]].work_len()) {
                        any_reach_work_end = true;
                        if (views[sub[j]].dsv4_ced) {
                            any_ced_finish = true;
                        }
                    }
                }
                server_prefill_cost ng = cur_g;
                pass_price price = oracle.add_pass(ng, nst.ws_used, ks, max_tok, sum_tok, no_tier);
                oracle.reserve(ng, price, st.prev_k, st.prev_ub, ks, enc_step, (int32_t) (sub_left / ks), nst.prev_k, nst.prev_ub);
                if (any_ced_finish) {
                    std::vector<int32_t> fl(K, 0);
                    std::vector<int32_t> ce(K, 0);
                    for (int j = 0; j < ks; ++j) {
                        const int idx = sub[j];
                        if (views[idx].dsv4_ced && nst.done[idx] == views[idx].work_len()) {
                            fl[idx] = std::max<int32_t>(0, nst.done[idx] - flushed_base_w[idx]);
                            ce[idx] = views[idx].cells_at(nst.done[idx]);
                        }
                    }
                    const server_prefill_cost dec = eval_decoder_flush_cost(fl, ce, oracle, true, nst.ws_used);
                    ng += dec;
                    price.dec_us = dec.est_us;
                }

                server_prefill_cost nf = ng;
                nf += lower_bound(nst.done, nst.ws_used);
                if (have_ub && !(nf < best_end_cost)) {
                    return { any_reach_work_end, nst };
                }

                search_state nst_copy = nst;
                relax(cur_id, std::move(nst_copy), ng, nf, enc_step, price);
                return { any_reach_work_end, nst };
            };

            for (int32_t lim : limits) {
                // Mode F: allow slots in subset to finish up to phase_end.
                std::vector<int32_t> adv_f(ks, 0);
                int32_t max_tok_f = 0;
                int64_t sum_tok_f = 0;
                int32_t max_cells_f = 0;
                bool    media_f = false;
                bool    ok_f = true;
                for (int j = 0; j < ks; ++j) {
                    const int idx = sub[j];
                    const int32_t rem = phase_end[idx] - st.done[idx];
                    if (!views[idx].can_split && rem > lim) {
                        ok_f = false;
                        break;
                    }
                    const int32_t t = views[idx].clamp_advance(st.done[idx], std::min(rem, lim));
                    if (t <= 0) {
                        ok_f = false;
                        break;
                    }
                    adv_f[j] = t;
                    max_tok_f = std::max(max_tok_f, t);
                    sum_tok_f += t;
                    max_cells_f = std::max(max_cells_f, views[idx].cells_at(st.done[idx] + t));
                    media_f = media_f || views[idx].interval_has_media(st.done[idx], st.done[idx] + t);
                }
                if (!ok_f) {
                    continue;
                }
                const auto [any_finish_f, nst_f] = push_transition(std::move(adv_f), max_tok_f, sum_tok_f, max_cells_f, media_f);

                // Mode H: if Mode F finished a synchronized-final slot without finishing all remaining slots, also explore
                // holding back >= hold_tokens so the final pass stays synchronized / merged.
                if (any_ced && any_finish_f && !is_phase_done(nst_f.done)) {
                    std::vector<int32_t> adv_h(ks, 0);
                    int32_t max_tok_h = 0;
                    int64_t sum_tok_h = 0;
                    int32_t max_cells_h = 0;
                    bool    media_h = false;
                    bool    ok_h = true;
                    for (int j = 0; j < ks; ++j) {
                        const int idx = sub[j];
                        if (!views[idx].can_split) {
                            ok_h = false;
                            break;
                        }
                        const int32_t rem = phase_end[idx] - st.done[idx];
                        const int32_t hold = (views[idx].dsv4_ced && phase_end[idx] == views[idx].work_len())
                            ? slot_hold_tokens(views[idx], phase_end[idx])
                            : 0;
                        const int32_t cap_rem = rem > hold ? rem - hold : 0;
                        const int32_t t = cap_rem > 0 ? views[idx].clamp_advance(st.done[idx], std::min(cap_rem, lim)) : 0;
                        if (t <= 0) {
                            ok_h = false;
                            break;
                        }
                        adv_h[j] = t;
                        max_tok_h = std::max(max_tok_h, t);
                        sum_tok_h += t;
                        max_cells_h = std::max(max_cells_h, views[idx].cells_at(st.done[idx] + t));
                        media_h = media_h || views[idx].interval_has_media(st.done[idx], st.done[idx] + t);
                    }
                    if (ok_h) {
                        push_transition(std::move(adv_h), max_tok_h, sum_tok_h, max_cells_h, media_h);
                    }
                }
            }
        }
    }

    oracle.n_states += (int64_t) nodes.size();

    // cut short: each first pass the search made, then the greedy passes (the plan from the next state, solved again,
    // costs no more than the greedy passes from there: the passes run cost no more than the first plan)
    if (cut) {
        for (int32_t id = 1; id < (int32_t) nodes.size(); ++id) {
            if (nodes[id].parent == 0) {
                complete(id);
            }
        }
    }
    if (tail_id >= 0) {
        complete(tail_id); // a cheaper way to that state may have been found since
    }
    if (tail_id < 0 && !found_astar) {
        return greedy_plan;
    }

    // the passes back from the end: those slots that a pass advances, in the order of the slots
    const int32_t end_id = tail_id >= 0 ? tail_id : best_end_id;
    server_prefill_plan res;
    res.ws_used = tail_id >= 0 ? tail.ws_used : nodes[end_id].st.ws_used;
    std::vector<server_prefill_step> prefix_steps;
    for (int32_t id = end_id; nodes[id].parent >= 0; id = nodes[id].parent) {
        const search_node & n    = nodes[id];
        const search_state & prv = nodes[n.parent].st;
        server_prefill_step step;
        step.type          = SERVER_PREFILL_STEP_BATCH;
        step.target_ubatch = n.enc_ub;
        step.n_batch_cap   = std::min(n_batch_max, n.enc_ub);
        n.price.to(step);
        for (int i = 0; i < K; ++i) {
            if (n.st.done[i] > prv.done[i]) {
                step.slot_idxs.push_back(views[i].slot_idx);
                step.n_tokens_per.push_back(n.st.done[i] - prv.done[i]);
                step.need_output = step.need_output || n.st.done[i] == views[i].work_len();
            }
        }
        prefix_steps.push_back(std::move(step));
    }
    std::reverse(prefix_steps.begin(), prefix_steps.end());
    for (auto & st : tail.steps) {
        prefix_steps.push_back(std::move(st));
    }
    res.cost = best_end_cost;
    res.steps = std::move(prefix_steps);
    return res;
}

// a phase: solved once per solve
static server_prefill_plan solve_phase_optimal(
        const std::vector<slot_work_view> & views,
        const std::vector<int32_t>        & start_w,
        const std::vector<int32_t>        & goal_w,
        const std::vector<int32_t>        & flushed_base_w,
        int32_t                             n_batch_max,
        cached_oracle                     & oracle,
        bool                                ws_before,
        pass_res                            res_before) {
    std::vector<int64_t> key = { (int64_t) views.size(), n_batch_max, ws_before, res_before.k, res_before.ub };
    for (size_t i = 0; i < views.size(); ++i) {
        const auto & v = views[i];
        key.insert(key.end(), { v.slot_idx, v.cached_tokens, v.swa_replay_len, v.total_tokens, v.first_user_pos,
                v.has_sys_ckpt, v.can_split, v.has_media, v.dsv4_ced, v.free_ckpt, (int64_t) v.media_spans.size(),
                start_w[i], goal_w[i], flushed_base_w[i] });
        for (const auto & sp : v.media_spans) {
            key.insert(key.end(), { sp.start, sp.len, sp.mixable });
        }
    }
    auto it = oracle.phases.find(key);
    if (it != oracle.phases.end()) {
        return it->second;
    }
    server_prefill_plan plan = solve_phase_search(views, start_w, goal_w, flushed_base_w, n_batch_max, oracle, ws_before, res_before);
    oracle.phases.emplace(std::move(key), plan);
    return plan;
}

// Append plan b after plan a (merging costs).
// (src was solved after dst: its ws_used includes dst's)
static void append_plan(server_prefill_plan & dst, const server_prefill_plan & src) {
    dst.steps.insert(dst.steps.end(), src.steps.begin(), src.steps.end());
    dst.cost += src.cost;
    dst.used_dedup = dst.used_dedup || src.used_dedup;
    dst.ws_used  = dst.ws_used || src.ws_used;
}

// the checkpoint step of the slots ck_ids at end_w after plan, with the decoder flush of a CED model. The passes after it
// are solved on their own and count their reservation again ({}): also after a checkpoint of a recurrent model, which
// leaves the workspace in place, since the cheapest passes before it would depend on the reservation they leave
static void append_ckpt(server_prefill_plan & plan, const std::vector<slot_work_view> & views, const std::vector<int> & ck_ids,
        const std::vector<int32_t> & flushed_at, const std::vector<int32_t> & end_w, cached_oracle & oracle) {
    std::vector<int32_t> def_lens(views.size(), 0);
    std::vector<int32_t> c_ends(views.size(), 0);
    server_prefill_step st;
    st.type = SERVER_PREFILL_STEP_CED_FLUSH_CKPT;
    bool any_ced = false;
    for (int idx : ck_ids) {
        st.slot_idxs.push_back(views[idx].slot_idx);
        if (views[idx].dsv4_ced) {
            any_ced = true;
            def_lens[idx] = std::max<int32_t>(0, end_w[idx] - flushed_at[idx]);
            c_ends[idx]   = views[idx].cells_at(end_w[idx]);
        }
        st.n_tokens_per.push_back(oracle.ced_tail_cap > 0 ? std::min(def_lens[idx], oracle.ced_tail_cap) : def_lens[idx]);
    }
    const server_prefill_cost c = eval_decoder_flush_cost(def_lens, c_ends, oracle, any_ced, plan.ws_used);
    st.dec_us = c.est_us;
    bool fits_ready = oracle.costs.priced && oracle.costs.dec_factor > 0.0;
    for (int k = 0; k < SERVER_PREFILL_PASS_KINDS; ++k) {
        fits_ready = fits_ready && (c.n_passes[k] == 0 || oracle.costs.ready[k]);
    }
    st.dec_fit_us = fits_ready ? (int64_t) ((double) c.est_us / oracle.costs.dec_factor) : 0;
    plan.steps.push_back(std::move(st));
    plan.cost += c;
}

static server_prefill_plan solve_with_sys_ckpts(
        const std::vector<server_prefill_slot_desc> & slots,
        const std::vector<int32_t>                  & initial_deferred,
        int32_t                                       n_batch_max,
        cached_oracle                               & oracle,
        bool                                          ws_before,
        pass_res                                      res_before) {
    const int K = (int) slots.size();
    std::vector<slot_work_view> views;
    views.reserve(K);
    for (const auto & s : slots) {
        views.push_back(make_view(s));
    }

    std::vector<int32_t> zero_w(K, 0);
    std::vector<int32_t> flushed_init_w(K, 0);
    std::vector<int32_t> full_w(K, 0);
    std::vector<int32_t> ckpt_w(K, 0);
    std::vector<int> need_ckpt;
    for (int i = 0; i < K; ++i) {
        flushed_init_w[i] = (i < (int) initial_deferred.size() && initial_deferred[i] > 0) ? -initial_deferred[i] : 0;
        full_w[i] = views[i].work_len();
        if (slot_needs_sys_ckpt(views[i])) {
            ckpt_w[i] = slot_sys_ckpt_work(views[i]);
            need_ckpt.push_back(i);
        }
    }

    if (need_ckpt.empty()) {
        return solve_phase_optimal(views, zero_w, full_w, flushed_init_w, n_batch_max, oracle, ws_before, res_before);
    }

    // If a strict subset C0 is already sitting at ckpt_w == 0, evaluate flushing C0 immediately
    // so those slots can continue in parallel with the rest instead of waiting stalled.
    server_prefill_plan best_ck;
    bool have_best_ck = false;
    {
        std::vector<int> ready_now;
        for (int idx : need_ckpt) {
            if (ckpt_w[idx] == 0) {
                ready_now.push_back(idx);
            }
        }
        if (!ready_now.empty() && ready_now.size() < need_ckpt.size()) {
            server_prefill_plan plan_c;
            std::vector<int32_t> approx_end(K, 0);
            plan_c.ws_used = ws_before;
            append_ckpt(plan_c, views, ready_now, flushed_init_w, approx_end, oracle);
            auto slots_after = slots;
            auto def_after   = initial_deferred;
            if (def_after.size() != (size_t) K) {
                def_after.assign(K, 0);
            }
            for (int idx : ready_now) {
                slots_after[idx].has_sys_ckpt = true;
                def_after[idx] = 0;
            }
            auto tail_c = solve_with_sys_ckpts(slots_after, def_after, n_batch_max, oracle, plan_c.ws_used, {});
            append_plan(plan_c, tail_c);
            best_ck = std::move(plan_c);
            have_best_ck = true;
        }
    }

    // Strategy A (SysCkpt-first): advance subset C together up to ckpt_w, run ONE merged
    // STEP_CED_FLUSH_CKPT, then solve full suffixes of all K slots.
    server_prefill_plan plan_a = solve_phase_optimal(views, zero_w, ckpt_w, flushed_init_w, n_batch_max, oracle, ws_before, res_before);
    append_ckpt(plan_a, views, need_ckpt, flushed_init_w, ckpt_w, oracle);
    {
        std::vector<int32_t> flushed_a = flushed_init_w;
        for (int idx : need_ckpt) {
            flushed_a[idx] = ckpt_w[idx];
        }
        auto tail_a = solve_phase_optimal(views, ckpt_w, full_w, flushed_a, n_batch_max, oracle, plan_a.ws_used, {});
        append_plan(plan_a, tail_a);
    }
    if (!have_best_ck || plan_a.cost < best_ck.cost) {
        best_ck = std::move(plan_a);
        have_best_ck = true;
    }

    if ((int) need_ckpt.size() == K) {
        return best_ck;
    }

    // Strategy B (Joint wavefront to sys ckpt): non-ckpt slots ride along up to work_len - hold
    // while ckpt slots reach ckpt_w, emit ONE merged STEP_CED_FLUSH_CKPT(C), then solve remaining suffixes.
    std::vector<int32_t> joint_w(K, 0);
    for (int i = 0; i < K; ++i) {
        if (slot_needs_sys_ckpt(views[i])) {
            joint_w[i] = ckpt_w[i];
        } else {
            const int32_t h = slot_hold_tokens(views[i], full_w[i]);
            joint_w[i] = std::max<int32_t>(0, full_w[i] - h);
        }
    }
    server_prefill_plan plan_b = solve_phase_optimal(views, zero_w, joint_w, flushed_init_w, n_batch_max, oracle, ws_before, res_before);
    std::vector<int32_t> flushed_b = flushed_init_w;
    for (int idx : need_ckpt) {
        flushed_b[idx] = ckpt_w[idx];
    }
    append_ckpt(plan_b, views, need_ckpt, flushed_init_w, ckpt_w, oracle);
    {
        auto tail_b = solve_phase_optimal(views, joint_w, full_w, flushed_b, n_batch_max, oracle, plan_b.ws_used, {});
        append_plan(plan_b, tail_b);
    }

    return (plan_b.cost < best_ck.cost) ? plan_b : best_ck;
}

} // namespace

static server_prefill_plan solve_input(const server_prefill_plan_input & input, cached_oracle & oracle, int32_t n_batch_max) {
    server_prefill_plan best_plan;
    const int K = (int) input.slots.size();
    std::vector<int32_t> init_deferred(K, 0);
    for (int i = 0; i < K; ++i) {
        init_deferred[i] = std::max<int32_t>(0, input.slots[i].deferred_tokens);
    }

    auto solved = [&]() {
        best_plan.n_states = oracle.n_states;
        best_plan.n_tries  = oracle.n_tries;
        return best_plan;
    };

    // 1. Exact solve without uncached prefix dedup.
    const pass_res res_in = { input.res_seqs, input.res_ubatch };
    best_plan = solve_with_sys_ckpts(input.slots, init_deferred, n_batch_max, oracle, false, res_in);

    // 2. Evaluate candidate shared-prefix deduplications via STEP_DEDUP_COPY (both initial
    // uncached pairs and multi-turn continuation from an already-advanced leader).
    if (K < 2 || input.shared_prefix.size() != (size_t) K) {
        return solved();
    }

    // valid_cut_for_slot checks a prompt-coordinate cut L_cut against slot s.
    // Note: s.media_spans is stored in work-stream coordinates; when swa_replay_len == 0,
    // work offset w maps cleanly to prompt index s.cached_tokens + w.
    auto valid_cut_for_slot = [](const server_prefill_slot_desc & s, int32_t cut) {
        if (cut <= 0 || cut >= s.total_tokens || cut < s.cached_tokens) {
            return false;
        }
        const int32_t rel = cut - s.cached_tokens;
        for (const auto & sp : s.media_spans) {
            if (sp.start < rel && rel < sp.start + sp.len) {
                return false;
            }
        }
        return true;
    };

    // Collect distinct candidate cut lengths across eligible non-replay slots.
    std::vector<int32_t> cand_cuts;
    for (int i = 0; i < K; ++i) {
        if (input.slots[i].swa_replay_len != 0 || !input.slots[i].can_split) {
            continue;
        }
        if (input.slots[i].cached_tokens > 0 && input.slots[i].cached_tokens < input.slots[i].total_tokens) {
            cand_cuts.push_back(input.slots[i].cached_tokens);
        }
        if (input.shared_prefix[i].size() != (size_t) K) {
            continue;
        }
        for (int j = i + 1; j < K; ++j) {
            if (input.slots[j].swa_replay_len != 0 || !input.slots[j].can_split) {
                continue;
            }
            const int32_t lcp = input.shared_prefix[i][j];
            if (lcp > 0) {
                cand_cuts.push_back(lcp);
                if (input.slots[i].first_user_pos > 0 && input.slots[i].first_user_pos <= lcp) {
                    cand_cuts.push_back(input.slots[i].first_user_pos);
                }
            }
        }
    }
    if (cand_cuts.empty()) {
        return solved();
    }
    std::sort(cand_cuts.begin(), cand_cuts.end());
    cand_cuts.erase(std::unique(cand_cuts.begin(), cand_cuts.end()), cand_cuts.end());

    for (int32_t L_cut : cand_cuts) {
        // Find connected components sharing >= L_cut tokens where every member has cached_tokens <= L_cut
        // and at least one follower has cached_tokens < L_cut.
        std::vector<bool> visited(K, false);
        std::vector<std::vector<int>> clusters;
        for (int i = 0; i < K; ++i) {
            if (visited[i] || input.slots[i].swa_replay_len != 0 || !input.slots[i].can_split ||
                    !valid_cut_for_slot(input.slots[i], L_cut)) {
                continue;
            }
            std::vector<int> cl;
            std::vector<int> stk = { i };
            visited[i] = true;
            while (!stk.empty()) {
                const int u = stk.back();
                stk.pop_back();
                cl.push_back(u);
                for (int v = 0; v < K; ++v) {
                    if (!visited[v] && input.slots[v].swa_replay_len == 0 && input.slots[v].can_split &&
                            valid_cut_for_slot(input.slots[v], L_cut) &&
                            input.shared_prefix[u][v] >= L_cut) {
                        visited[v] = true;
                        stk.push_back(v);
                    }
                }
            }
            if (cl.size() >= 2) {
                bool any_uncached_below = false;
                for (int u : cl) {
                    if (input.slots[u].cached_tokens < L_cut) {
                        any_uncached_below = true;
                        break;
                    }
                }
                if (any_uncached_below) {
                    // Pick leader with largest cached_tokens (then has_sys_ckpt, then lowest slot_idx).
                    std::sort(cl.begin(), cl.end(), [&](int a, int b) {
                        if (input.slots[a].cached_tokens != input.slots[b].cached_tokens) {
                            return input.slots[a].cached_tokens > input.slots[b].cached_tokens;
                        }
                        if (input.slots[a].has_sys_ckpt != input.slots[b].has_sys_ckpt) {
                            return input.slots[a].has_sys_ckpt;
                        }
                        return input.slots[a].slot_idx < input.slots[b].slot_idx;
                    });
                    clusters.push_back(std::move(cl));
                }
            }
        }

        if (clusters.empty()) {
            continue;
        }

        // Phase 1: run leaders that still need [cached_tokens .. L_cut) together (preserving real total_tokens
        // so L_cut < total_tokens stays ENC_ONLY without premature tail output).
        std::vector<server_prefill_slot_desc> leader_descs;
        std::vector<int> leader_cluster_idx;
        std::vector<int32_t> ld_goal_all;
        for (size_t c = 0; c < clusters.size(); ++c) {
            const auto & origin = input.slots[clusters[c][0]];
            const int32_t goal_w = L_cut - origin.cached_tokens;
            const bool need_ck_at_zero = (goal_w == 0 && (origin.dsv4_ced || origin.free_ckpt) && !origin.has_sys_ckpt &&
                    origin.first_user_pos > 0 && origin.first_user_pos <= L_cut);
            if (goal_w > 0 || need_ck_at_zero) {
                leader_descs.push_back(origin);
                leader_cluster_idx.push_back((int) c);
                ld_goal_all.push_back(goal_w);
            }
        }

        server_prefill_plan plan_d;
        plan_d.used_dedup = true;
        std::vector<int32_t> cluster_deferred(clusters.size(), 0);
        std::vector<bool> cluster_ckpted(clusters.size(), false);

        for (size_t c = 0; c < clusters.size(); ++c) {
            const auto & origin = input.slots[clusters[c][0]];
            if (origin.has_sys_ckpt && origin.first_user_pos > 0 && origin.first_user_pos <= L_cut) {
                cluster_ckpted[c] = true;
                cluster_deferred[c] = (origin.cached_tokens >= origin.first_user_pos)
                    ? (std::max<int32_t>(0, origin.deferred_tokens) + std::max<int32_t>(0, L_cut - origin.cached_tokens))
                    : std::max<int32_t>(0, L_cut - origin.first_user_pos);
            } else if (origin.dsv4_ced) {
                cluster_deferred[c] = std::max<int32_t>(0, origin.deferred_tokens) + std::max<int32_t>(0, L_cut - origin.cached_tokens);
            }
        }

        if (!leader_descs.empty()) {
            std::vector<slot_work_view> ld_views;
            for (const auto & ld : leader_descs) {
                ld_views.push_back(make_view(ld));
            }
            const int L = (int) leader_descs.size();
            std::vector<int32_t> ld_zero(L, 0);
            std::vector<int32_t> ld_flushed_init(L, 0);
            for (int li = 0; li < L; ++li) {
                if (leader_descs[li].deferred_tokens > 0) {
                    ld_flushed_init[li] = -leader_descs[li].deferred_tokens;
                }
            }

            std::vector<int> ld_need_ckpt;
            std::vector<int32_t> ld_ck_w = ld_goal_all;
            for (int li = 0; li < L; ++li) {
                const auto & origin = leader_descs[li];
                const int32_t ck_rel = origin.first_user_pos - origin.cached_tokens;
                if ((origin.dsv4_ced || origin.free_ckpt) && !origin.has_sys_ckpt && origin.first_user_pos > 0 &&
                        origin.first_user_pos <= L_cut && ck_rel >= 0 && ck_rel <= ld_goal_all[li] &&
                        !ld_views[li].pos_inside_media(ck_rel)) {
                    ld_need_ckpt.push_back(li);
                    ld_ck_w[li] = ck_rel;
                }
            }

            if (!ld_need_ckpt.empty()) {
                auto p1 = solve_phase_optimal(ld_views, ld_zero, ld_ck_w, ld_flushed_init, n_batch_max, oracle, plan_d.ws_used, res_in);
                append_plan(plan_d, p1);
                append_ckpt(plan_d, ld_views, ld_need_ckpt, ld_flushed_init, ld_ck_w, oracle);
                std::vector<int32_t> ld_flushed = ld_flushed_init;
                for (int li : ld_need_ckpt) {
                    if (ld_views[li].dsv4_ced) {
                        ld_flushed[li] = ld_ck_w[li];
                        cluster_deferred[leader_cluster_idx[li]] = L_cut - leader_descs[li].first_user_pos;
                    }
                    cluster_ckpted[leader_cluster_idx[li]] = true;
                }
                auto p2 = solve_phase_optimal(ld_views, ld_ck_w, ld_goal_all, ld_flushed, n_batch_max, oracle, plan_d.ws_used, {});
                append_plan(plan_d, p2);
            } else {
                auto p1 = solve_phase_optimal(ld_views, ld_zero, ld_goal_all, ld_flushed_init, n_batch_max, oracle, plan_d.ws_used, res_in);
                append_plan(plan_d, p1);
            }
        }

        // Emit STEP_DEDUP_COPY from each leader to its cluster followers whose cached_tokens < L_cut.
        std::vector<server_prefill_slot_desc> post_slots = input.slots;
        std::vector<int32_t> post_deferred = init_deferred;
        for (size_t c = 0; c < clusters.size(); ++c) {
            const auto & cl = clusters[c];
            const int lead_pos = cl[0];
            server_prefill_step cp;
            cp.type         = SERVER_PREFILL_STEP_DEDUP_COPY;
            cp.src_slot_idx = input.slots[lead_pos].slot_idx;
            cp.copy_tokens  = L_cut;

            for (size_t fi = 1; fi < cl.size(); ++fi) {
                const int fol_pos = cl[fi];
                if (input.slots[fol_pos].cached_tokens < L_cut) {
                    cp.slot_idxs.push_back(input.slots[fol_pos].slot_idx);
                }
            }
            if (!cp.slot_idxs.empty()) {
                plan_d.steps.push_back(std::move(cp));
            }

            for (int pos_in_cl : cl) {
                auto & ps = post_slots[pos_in_cl];
                const int32_t prev_cached = ps.cached_tokens;
                ps.cached_tokens = L_cut;
                if (cluster_ckpted[c] && ps.first_user_pos > 0 && ps.first_user_pos <= L_cut) {
                    ps.has_sys_ckpt = true;
                }
                post_deferred[pos_in_cl] = cluster_deferred[c];
                // Rebase remaining media spans relative to [L_cut .. total_tokens).
                const int32_t shift = L_cut - prev_cached;
                std::vector<server_prefill_media_span> rem_spans;
                for (const auto & sp : ps.media_spans) {
                    if (sp.start >= shift) {
                        server_prefill_media_span ns = sp;
                        ns.start -= shift;
                        rem_spans.push_back(ns);
                    }
                }
                ps.media_spans = std::move(rem_spans);
                ps.has_media   = !ps.media_spans.empty();
            }
        }

        auto suffix_plan = solve_with_sys_ckpts(post_slots, post_deferred, n_batch_max, oracle, plan_d.ws_used,
                plan_d.steps.empty() ? res_in : pass_res{});
        append_plan(plan_d, suffix_plan);

        if (plan_d.cost < best_plan.cost) {
            best_plan = std::move(plan_d);
        }
    }

    return solved();
}

server_prefill_plan server_prefill_plan_solve(
        const server_prefill_plan_input & input,
        const server_prefill_oracle_fn  & oracle_fn) {
    if (input.slots.empty()) {
        return {};
    }

    int32_t n_batch_max = input.n_batch_max;
    if (n_batch_max <= 0) {
        n_batch_max = 1;
        for (const auto & s : input.slots) {
            n_batch_max = std::max(n_batch_max, s.work_len());
        }
    }

    cached_oracle oracle;
    oracle.fn           = oracle_fn;
    oracle.n_batch_max  = n_batch_max;
    oracle.ced_tail_cap = input.ced_tail_cap;
    oracle.costs        = input.costs;
    oracle.no_tier      = std::any_of(input.slots.begin(), input.slots.end(), [](const server_prefill_slot_desc & s) {
        return s.swa_replay_len > 0 || !s.media_spans.empty();
    });
    oracle.base_cells.assign(input.slots.size(), 0);
    for (const auto & s : input.slots) {
        if (s.slot_idx >= 0 && (size_t) s.slot_idx < input.slots.size()) {
            oracle.base_cells[s.slot_idx] = s.cached_tokens;
        }
    }

    server_prefill_plan plan = solve_input(input, oracle, n_batch_max);
    if (input.with_greedy) {
        oracle.greedy_only = true;
        oracle.phases.clear();
        server_prefill_plan greedy = solve_input(input, oracle, n_batch_max);
        plan.greedy_steps = std::move(greedy.steps);
        plan.greedy_cost  = greedy.cost;
    }
    return plan;
}

const char * server_prefill_pass_kind_name(server_prefill_pass_kind kind) {
    switch (kind) {
        case SERVER_PREFILL_PASS_STREAM: return "STREAM";
        case SERVER_PREFILL_PASS_DEC:    return "DEC";
        default:                         return "?";
    }
}

int64_t server_prefill_pass_rows(int32_t n_seqs, int32_t longest) {
    return (int64_t) n_seqs * longest;
}

server_prefill_pass_kind server_prefill_pass_kind_of(int64_t rows, bool no_tier, int32_t tier_rows, int32_t cpu_rows) {
    return rows <= cpu_rows || (!no_tier && rows <= tier_rows) ? SERVER_PREFILL_PASS_DEC : SERVER_PREFILL_PASS_STREAM;
}

// the middle value (of an even count: the mean of the two in the middle)
static double median_of(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return n % 2 ? v[n/2] : 0.5*(v[n/2 - 1] + v[n/2]);
}

// Theil-Sen: the slope is the median of the slopes between the samples whose rows differ by >= 25 %, the fixed time the
// median of what is left of each sample. Medians ignore up to about a quarter of bad samples (a pass slowed down by
// something else), no other outlier rule
server_prefill_fit server_prefill_fit_samples(const std::vector<server_prefill_sample> & samples) {
    server_prefill_fit f;
    if (samples.empty()) {
        return f;
    }
    int64_t lo = samples[0].rows;
    int64_t hi = samples[0].rows;
    for (const auto & s : samples) {
        lo = std::min(lo, s.rows);
        hi = std::max(hi, s.rows);
    }
    f.ready = samples.size() >= 4 && hi >= 2*lo;

    std::vector<double> slopes;
    for (size_t i = 0; i < samples.size(); ++i) {
        for (size_t j = i + 1; j < samples.size(); ++j) {
            const auto & a = samples[i];
            const auto & b = samples[j];
            if (4*std::max(a.rows, b.rows) >= 5*std::min(a.rows, b.rows)) {
                slopes.push_back((double) (b.us - a.us) / (double) (b.rows - a.rows));
            }
        }
    }
    const double slope = slopes.empty() ? 0.0 : std::max(0.0, median_of(slopes));
    std::vector<double> fixed;
    for (const auto & s : samples) {
        fixed.push_back((double) s.us - slope*(double) s.rows);
    }
    f.cost.row_us   = slope;
    f.cost.fixed_us = (int64_t) std::max(0.0, median_of(fixed));
    return f;
}

int64_t server_prefill_pass_cost::at(int64_t rows) const {
    if (knots.size() < 2) {
        return fixed_us + (int64_t) (row_us * (double) rows);
    }
    // the segment of rows: the first one below the knots, the last one above them
    size_t i = 1;
    while (i + 1 < knots.size() && rows > knots[i][0]) {
        ++i;
    }
    const auto & a = knots[i - 1];
    const auto & b = knots[i];
    const double v = (double) a[1] + (double) (b[1] - a[1]) * (double) (rows - a[0]) / (double) (b[0] - a[0]);
    return std::max<int64_t>(0, (int64_t) v);
}

// the time of a pass is not a line in its rows: a pass of a few rows reads few experts, more rows read more of them
// until a pass reads all it can (GLM: 46 rows cost 11x what 4 rows cost, 300 rows 2.8x what 46 cost). A knot at each
// power of 2 from half the fewest rows to twice the most: the Theil-Sen line of the samples within x3 of its rows (x9
// when those do not make a ready line) at its rows; no knot where neither does. The knots are made monotone (adjacent
// ones that fall are averaged: a larger pass never costs less)
server_prefill_fit server_prefill_curve_samples(const std::vector<server_prefill_sample> & samples) {
    server_prefill_fit f = server_prefill_fit_samples(samples);
    if (samples.empty()) {
        return f;
    }
    int64_t lo = samples[0].rows;
    int64_t hi = samples[0].rows;
    for (const auto & s : samples) {
        lo = std::min(lo, s.rows);
        hi = std::max(hi, s.rows);
    }
    std::vector<std::array<int64_t, 2>> knots;
    std::vector<server_prefill_sample> near;
    for (int64_t r = 1; r <= 2*hi; r *= 2) {
        if (2*r < lo) {
            continue;
        }
        for (int64_t w : { 3, 9 }) {
            near.clear();
            for (const auto & s : samples) {
                if (s.rows*w >= r && s.rows <= r*w) {
                    near.push_back(s);
                }
            }
            const server_prefill_fit nf = server_prefill_fit_samples(near);
            if (nf.ready) {
                knots.push_back({ r, nf.cost.at(r) });
                break;
            }
        }
    }
    if (knots.size() < 2) {
        return f;
    }
    // pool adjacent violators: blocks of knots that share the mean of their times
    std::vector<std::array<int64_t, 3>> blocks; // sum of us, knots, first knot
    for (size_t i = 0; i < knots.size(); ++i) {
        blocks.push_back({ knots[i][1], 1, (int64_t) i });
        while (blocks.size() > 1 && blocks[blocks.size() - 2][0]*blocks.back()[1] > blocks.back()[0]*blocks[blocks.size() - 2][1]) {
            const auto b = blocks.back();
            blocks.pop_back();
            blocks.back()[0] += b[0];
            blocks.back()[1] += b[1];
        }
    }
    for (const auto & b : blocks) {
        for (int64_t i = b[2]; i < b[2] + b[1]; ++i) {
            knots[i][1] = b[0] / b[1];
        }
    }
    f.cost.knots = std::move(knots);
    // the line below the curve: the least slope of its segments through its time at 1 row (the curve less that line
    // does not fall from 1 row on). Where the curve stops at 0 below its first knot, or the line would start below 0:
    // through 0 with at most the slope to its time at 1 row
    const auto & k = f.cost.knots;
    double slope = std::numeric_limits<double>::max();
    for (size_t i = 1; i < k.size(); ++i) {
        slope = std::min(slope, (double) (k[i][1] - k[i - 1][1]) / (double) (k[i][0] - k[i - 1][0]));
    }
    const double at1 = (double) k[0][1] - (double) (k[1][1] - k[0][1]) * (double) (k[0][0] - 1) / (double) (k[1][0] - k[0][0]);
    if (at1 >= slope) {
        f.cost.fixed_us = (int64_t) (at1 - slope);
        f.cost.row_us   = slope;
    } else {
        f.cost.fixed_us = 0;
        f.cost.row_us   = std::max(0.0, std::min(slope, at1));
    }
    return f;
}

// the samples kept: the last 8 passes of a kind in each size class (rows 1, 2-3, 4-7, ...: the many short passes of a
// chat do not push out the few long ones the curve needs), the last 16 reservations, decoder flushes and gaps
static const size_t PASS_PER_SIZE   = 8;
static const size_t PASS_SAMPLES    = 512*PASS_PER_SIZE; // the most a file may hold
static const size_t RESERVE_SAMPLES = 16;
static const size_t DECODER_SAMPLES = 16;
static const size_t GAP_SAMPLES     = 16;

// (the class of the rows, the one of the tier: none, then steps of 2 GiB, so that the passes with the usual tier do not
// push out the few with another one)
static std::pair<int, int64_t> size_class(const server_prefill_sample & s) {
    int c = 0;
    for (int64_t rows = s.rows; rows > 1; rows >>= 1) {
        ++c;
    }
    return { c, (s.tier_mib + 2047) / 2048 };
}

// a pass sample, and the oldest of its size class out when the class holds more than PASS_PER_SIZE
static void push_pass(std::vector<server_prefill_sample> & v, const server_prefill_sample & x) {
    v.push_back(x);
    size_t n = 0;
    for (const auto & s : v) {
        n += size_class(s) == size_class(x);
    }
    if (n > PASS_PER_SIZE) {
        for (auto it = v.begin(); it != v.end(); ++it) {
            if (size_class(*it) == size_class(x)) {
                v.erase(it);
                break;
            }
        }
    }
}

template <typename T>
static void push_last(std::vector<T> & v, const T & x, size_t n_max) {
    v.push_back(x);
    if (v.size() > n_max) {
        v.erase(v.begin(), v.end() - n_max);
    }
}

void server_prefill_timing::add_pass(server_prefill_pass_kind kind, int64_t rows, int64_t us, int64_t tier_mib) {
    push_pass(passes[kind], { rows, us, tier_mib });
    dirty = true;
}

void server_prefill_timing::add_gap(int64_t us) {
    push_last(gaps_us, std::max<int64_t>(0, us), GAP_SAMPLES);
    dirty = true;
}

int64_t server_prefill_timing::gap_us() const {
    if (gaps_us.empty()) {
        return 0;
    }
    return (int64_t) median_of(std::vector<double>(gaps_us.begin(), gaps_us.end()));
}

void server_prefill_timing::add_reserve(int64_t us) {
    push_last(reserves_us, us, RESERVE_SAMPLES);
    dirty = true;
}

void server_prefill_timing::add_decoder(int64_t us, int64_t fit_us) {
    if (fit_us > 0) {
        push_last(decoders, { us, fit_us }, DECODER_SAMPLES);
        dirty = true;
    }
}

double server_prefill_timing::dec_factor() const {
    if (decoders.size() < 3) {
        return 1.0;
    }
    std::vector<double> r;
    for (const auto & d : decoders) {
        r.push_back((double) d[0] / (double) d[1]);
    }
    std::sort(r.begin(), r.end());
    const size_t n = r.size();
    return n % 2 ? r[n/2] : 0.5 * (r[n/2 - 1] + r[n/2]);
}

int64_t server_prefill_timing::tier_max_mib() const {
    int64_t m = 0;
    for (const auto & s : passes[SERVER_PREFILL_PASS_DEC]) {
        m = std::max(m, s.tier_mib);
    }
    return m;
}

// a tier never counts as saving more than this share of the time
static const double TIER_SAVES_MAX = 0.95;

double server_prefill_timing::tier_saves() const {
    const auto & v = passes[SERVER_PREFILL_PASS_DEC];
    const int64_t mib_max = tier_max_mib();
    // two passes: t0*(1 - s*m0) and t0*(1 - s*m1) give s without t0. the median over the pairs whose rows are within 1.5x
    // and whose tiers differ by at least a quarter of the largest
    std::vector<double> est;
    for (size_t i = 0; i < v.size(); ++i) {
        for (size_t j = i + 1; j < v.size(); ++j) {
            const auto & a = v[i].tier_mib <= v[j].tier_mib ? v[i] : v[j];
            const auto & b = v[i].tier_mib <= v[j].tier_mib ? v[j] : v[i];
            if (4*(b.tier_mib - a.tier_mib) < mib_max || b.tier_mib == a.tier_mib ||
                    2*std::max(a.rows, b.rows) > 3*std::min(a.rows, b.rows)) {
                continue;
            }
            const double den = (double) a.us * (double) b.tier_mib - (double) b.us * (double) a.tier_mib;
            est.push_back(den > 0.0 ? (double) (a.us - b.us) / den : 0.0);
        }
    }
    if (est.size() < 4) {
        return 0.0;
    }
    return std::clamp(median_of(est), 0.0, TIER_SAVES_MAX / (double) mib_max);
}

server_prefill_fit server_prefill_timing::fit(server_prefill_pass_kind kind, int64_t tier_mib) const {
    if (kind != SERVER_PREFILL_PASS_DEC) {
        return server_prefill_curve_samples(passes[kind]);
    }
    const double saves = tier_saves();
    std::vector<server_prefill_sample> bare = passes[kind];
    for (auto & s : bare) {
        s.us = (int64_t) ((double) s.us / (1.0 - saves * (double) s.tier_mib));
    }
    server_prefill_fit f = server_prefill_curve_samples(bare);
    const double left = 1.0 - saves * (double) std::min(tier_mib, tier_max_mib());
    f.cost.fixed_us = (int64_t) ((double) f.cost.fixed_us * left);
    f.cost.row_us  *= left;
    for (auto & k : f.cost.knots) {
        k[1] = (int64_t) ((double) k[1] * left);
    }
    return f;
}

int64_t server_prefill_timing::reserve_us() const {
    if (reserves_us.empty()) {
        return 0;
    }
    return (int64_t) median_of(std::vector<double>(reserves_us.begin(), reserves_us.end()));
}

server_prefill_costs server_prefill_timing::costs(int32_t tier_rows, int32_t cpu_rows, int64_t tier_mib) const {
    server_prefill_costs c;
    c.tier_rows = tier_rows;
    c.cpu_rows  = cpu_rows;
    const server_prefill_fit stream = fit(SERVER_PREFILL_PASS_STREAM, tier_mib);
    if (!stream.ready) {
        return c;
    }
    c.priced = true;
    for (int k = 0; k < SERVER_PREFILL_PASS_KINDS; ++k) {
        const server_prefill_fit f = fit((server_prefill_pass_kind) k, tier_mib);
        c.price[k] = f.ready ? f.cost : stream.cost;
        c.ready[k] = f.ready;
    }
    c.price_no_tier = c.ready[SERVER_PREFILL_PASS_DEC] ? fit(SERVER_PREFILL_PASS_DEC, 0).cost : stream.cost;
    c.reserve_us = reserve_us();
    c.gap_us     = gap_us();
    c.dec_factor = dec_factor();
    return c;
}

std::string server_prefill_timing::describe(int64_t tier_mib) const {
    std::string res;
    for (int k = 0; k < SERVER_PREFILL_PASS_KINDS; ++k) {
        const auto kind = (server_prefill_pass_kind) k;
        char buf[128];
        if (passes[k].empty()) {
            snprintf(buf, sizeof(buf), "%s -", server_prefill_pass_kind_name(kind));
        } else {
            const server_prefill_fit f = fit(kind, tier_mib);
            if (f.cost.knots.empty()) {
                snprintf(buf, sizeof(buf), "%s %.2f s + %.2f ms/row (%zu%s)", server_prefill_pass_kind_name(kind),
                        f.cost.fixed_us/1e6, f.cost.row_us/1e3, passes[k].size(), f.ready ? "" : ", not ready");
            } else {
                // the curve: rows:seconds at each knot
                std::string kn;
                for (const auto & kt : f.cost.knots) {
                    char kb[48];
                    snprintf(kb, sizeof(kb), " %lld:%.2f", (long long) kt[0], kt[1]/1e6);
                    kn += kb;
                }
                snprintf(buf, sizeof(buf), " s (%zu%s)", passes[k].size(), f.ready ? "" : ", not ready");
                res += std::string(k > 0 ? ", " : "") + server_prefill_pass_kind_name(kind) + kn + buf;
                continue;
            }
        }
        res += std::string(k > 0 ? ", " : "") + buf;
    }
    if (const double saves = tier_saves(); saves > 0.0) {
        char buf[64];
        snprintf(buf, sizeof(buf), ", the tier saves %.1f %% per GiB", 100.0*1024.0*saves);
        res += buf;
    }
    if (!gaps_us.empty()) {
        char buf[64];
        snprintf(buf, sizeof(buf), ", gap %.2f s (%zu)", gap_us()/1e6, gaps_us.size());
        res += buf;
    }
    if (!reserves_us.empty()) {
        char buf[64];
        snprintf(buf, sizeof(buf), ", reservation %.2f s (%zu)", reserve_us()/1e6, reserves_us.size());
        res += buf;
    }
    if (!decoders.empty()) {
        char buf[64];
        snprintf(buf, sizeof(buf), ", decoder x%.2f (%zu)", dec_factor(), decoders.size());
        res += buf;
    }
    return res;
}

// the file: a header, then per kind "<kind> <n>" and n lines "rows us tier_mib", then "reserve <n>" and n lines "us",
// then "decoder <n>" and n lines "us fit_us", then "gap <n>" and n lines "us". A file with another header is ignored
static const char * const TIMING_HEADER = "prefill-timing 7";

// a section of the file: its tag and count, then count lines of n_vals values (none negative)
static bool read_section(std::istream & in, const char * tag, size_t n_max, size_t n_vals, std::vector<std::vector<int64_t>> & out) {
    std::string line;
    std::string t;
    size_t n = 0;
    if (!std::getline(in, line)) {
        return false;
    }
    std::istringstream hs(line);
    if (!(hs >> t >> n) || t != tag || n > n_max) {
        return false;
    }
    for (size_t i = 0; i < n; ++i) {
        std::vector<int64_t> v(n_vals);
        if (!std::getline(in, line)) {
            return false;
        }
        std::istringstream ss(line);
        for (auto & x : v) {
            if (!(ss >> x) || x < 0) {
                return false;
            }
        }
        out.push_back(std::move(v));
    }
    return true;
}

bool server_prefill_timing::load(const std::string & path) {
    std::ifstream in(path);
    std::string line;
    if (path.empty() || !in || !std::getline(in, line) || line != TIMING_HEADER) {
        return false;
    }
    server_prefill_timing t;
    for (int k = 0; k < SERVER_PREFILL_PASS_KINDS; ++k) {
        std::vector<std::vector<int64_t>> rows;
        if (!read_section(in, server_prefill_pass_kind_name((server_prefill_pass_kind) k), PASS_SAMPLES, 3, rows)) {
            return false;
        }
        for (const auto & v : rows) {
            t.passes[k].push_back({ std::max<int64_t>(1, v[0]), v[1], v[2] });
        }
    }
    std::vector<std::vector<int64_t>> res;
    if (!read_section(in, "reserve", RESERVE_SAMPLES, 1, res)) {
        return false;
    }
    for (const auto & v : res) {
        t.reserves_us.push_back(v[0]);
    }
    std::vector<std::vector<int64_t>> dec;
    if (!read_section(in, "decoder", DECODER_SAMPLES, 2, dec)) {
        return false;
    }
    for (const auto & v : dec) {
        if (v[1] > 0) {
            t.decoders.push_back({ v[0], v[1] });
        }
    }
    std::vector<std::vector<int64_t>> gap;
    if (!read_section(in, "gap", GAP_SAMPLES, 1, gap)) {
        return false;
    }
    for (const auto & v : gap) {
        t.gaps_us.push_back(v[0]);
    }
    *this = std::move(t);
    return true;
}

bool server_prefill_timing::save(const std::string & path) {
    if (path.empty()) {
        return false;
    }
    const std::string tmp = path + ".tmp";
    {
        std::ofstream out(tmp);
        if (!out) {
            return false;
        }
        out << TIMING_HEADER << "\n";
        for (int k = 0; k < SERVER_PREFILL_PASS_KINDS; ++k) {
            out << server_prefill_pass_kind_name((server_prefill_pass_kind) k) << " " << passes[k].size() << "\n";
            for (const auto & s : passes[k]) {
                out << s.rows << " " << s.us << " " << s.tier_mib << "\n";
            }
        }
        out << "reserve " << reserves_us.size() << "\n";
        for (int64_t us : reserves_us) {
            out << us << "\n";
        }
        out << "decoder " << decoders.size() << "\n";
        for (const auto & d : decoders) {
            out << d[0] << " " << d[1] << "\n";
        }
        out << "gap " << gaps_us.size() << "\n";
        for (int64_t us : gaps_us) {
            out << us << "\n";
        }
        if (!out.flush()) {
            return false;
        }
    }
    if (std::rename(tmp.c_str(), path.c_str()) != 0) {
        std::remove(tmp.c_str());
        return false;
    }
    dirty = false;
    return true;
}
