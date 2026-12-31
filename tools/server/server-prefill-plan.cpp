#include "server-prefill-plan.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <map>
#include <numeric>
#include <queue>
#include <sstream>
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
// solve_solo tries multiples of so many rows (of more, if that were more than so many steps)
static const int32_t SOLO_STEP     = 256;
static const int32_t SOLO_STEPS    = 128;

static size_t hash_ints(size_t h, int64_t v) {
    return h ^ ((size_t) v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2));
}

struct ints_hash {
    size_t operator()(const std::vector<int64_t> & v) const {
        size_t h = 0;
        for (int64_t x : v) {
            h = hash_ints(h, x);
        }
        return h;
    }
};

// what fits of a pass: its rows, and those that leave the memory to upload 1 and 2 expert tensors ahead
struct pass_fit {
    int32_t rows = 0;
    std::array<int32_t, 2> ahead = { 0, 0 };

    // the tensors uploaded ahead with a workspace for so many rows
    int tensors(int64_t rows_ws) const {
        return rows_ws <= ahead[1] ? 2 : rows_ws <= ahead[0] ? 1 : 0;
    }
};

// (phase::room) with the weights in place, and with their memory (server_prefill_costs::ring, 0: that is not possible)
struct pass_room {
    pass_fit own;
    pass_fit ring;

    int32_t most() const { return std::max(own.rows, ring.rows); }

    // the numbers of rows where something changes
    std::array<int32_t, 6> steps() const { return { own.rows, own.ahead[0], own.ahead[1], ring.rows, ring.ahead[0], ring.ahead[1] }; }
};

// what add_pass has to know of a pass beside its tokens
struct pass_env {
    int32_t share   = 0;     // the most rows of one of its prompts in a ubatch
    bool    no_tier = false; // media or SWA replay rows (server_prefill_pass_kind_of)
    int     ahead   = 0;     // the expert tensors that it uploads ahead (pass_room)
    bool    ring    = false; // it has the memory of the weights
    bool    system  = false; // it has tokens of a system prompt (server_prefill_costs::system_rows)
    int64_t cells   = 0;     // of the longest of its prompts after it
};

// how a batch pass was priced (the step shows it)
struct pass_price {
    server_prefill_pass_kind kind = SERVER_PREFILL_PASS_STREAM;
    int64_t rows      = 0;
    int64_t us        = 0;
    int64_t dec_us    = 0;    // the second part of the model after it
    int32_t rows_ws   = 0;
    bool    prompt_ws = true; // it runs in the prompt workspace
    bool    ring      = false;
    bool    system    = false;
    bool    fits      = true;

    void to(server_prefill_step & step) const {
        step.kind      = kind;
        step.prompt_ws = prompt_ws;
        step.rows      = rows;
        step.est_us    = us;
        step.dec_us    = dec_us;
        step.rows_ws   = rows_ws;
        step.ring      = ring;
        step.system    = system;
        step.fits      = fits;
    }
};

// Memoized wrapper around the caller's oracle callback.
struct cached_oracle {
    server_prefill_oracle_fn fn;
    server_prefill_model     model;
    server_prefill_costs     costs;
    int32_t n_batch_max = 1;
    std::vector<server_prefill_pass_slot> base; // the slots of the input as they are now (by slot_idx)
    server_prefill_pass  ask;     // the next question, see most_rows
    std::vector<int64_t> ask_key; // (no allocation when the answer is known)
    std::unordered_map<std::vector<int64_t>, int32_t, ints_hash> cache;
    std::unordered_map<std::vector<int64_t>, int32_t, ints_hash> ahead_rows; // most_ahead
    bool    greedy_only = false; // the phases take the greedy passes (no DP, no search): server_prefill_plan::greedy
    int64_t n_states = 0; // the search states of the solve so far
    int64_t n_tries  = 0; // the passes its searches tried
    // the phases solved (the strategies of a solve share phases): by all that the plan of a phase depends on
    std::unordered_map<std::vector<int64_t>, server_prefill_plan, ints_hash> phases;

    // the most rows of the pass in ask, with k slots: a multiple of k, 0: it does not fit
    int32_t most_rows(int32_t k) {
        ask_key.clear();
        ask_key.push_back(ask.rows_max*32ll + ask.ring*16 + ask.ahead*4 + ask.media*2 + ask.tail);
        ask_key.push_back(ask.rows_batch);
        for (const auto & s : ask.slots) {
            ask_key.push_back(s.n_cells | (int64_t) s.n_left << 32);
            if (s.n_replay > 0) {
                ask_key.push_back(-1 - (int64_t) s.n_replay);
            }
        }
        const auto it = cache.find(ask_key);
        if (it != cache.end()) {
            return it->second;
        }
        const int32_t rows = ask.rows_max < k ? 0 : std::min(fn(ask), ask.rows_max)/k*k;
        cache.emplace(ask_key, rows);
        return rows;
    }

    // the most rows of the pass in ask that leave the memory to upload n expert tensors ahead. only the cells of all slots together and those
    // of the longest one count: asked once for each step of both, rounded up (as they are, the first to ask would decide for the others)
    int32_t most_ahead(int32_t k, int n) {
        const auto up = [](int64_t x, int64_t step) { return (x + step - 1)/step*step; };
        int64_t cells = 0, longest = 0;
        for (const auto & s : ask.slots) {
            cells  += up(s.n_cells, 256);
            longest = s.n_left > 0 ? std::max<int64_t>(longest, s.n_cells) : longest;
        }
        longest = up(longest, 512);
        cells   = std::max(longest, up(cells, 512));
        const std::vector<int64_t> key = { k, n + 4*ask.ring, ask.media, cells, longest };
        const auto it = ahead_rows.find(key);
        if (it != ahead_rows.end()) {
            return it->second;
        }
        const server_prefill_pass is = ask;
        ask.rows_max = n_batch_max/k*k;
        ask.ahead    = n;
        int64_t left = cells;
        for (const bool in_pass : { true, false }) {
            for (auto & s : ask.slots) {
                if ((s.n_left > 0) == in_pass) {
                    s.n_cells  = (int32_t) (in_pass ? std::min(left, longest) : left);
                    s.n_left   = in_pass ? ask.rows_max : 0;
                    s.n_replay = 0;
                    left      -= s.n_cells;
                }
            }
        }
        const int32_t rows = most_rows(k);
        ask = is;
        ahead_rows.emplace(key, rows);
        return rows;
    }

    // a batch pass with these tokens of each of its prompts after a state with ws_used: its kind and price go into c, ws_used is what it
    // is after the pass. returns how it was priced
    pass_price add_pass(server_prefill_cost & c, bool & ws_used, const std::vector<int32_t> & n_tokens, const pass_env & env) const {
        const auto [lo, hi]  = std::minmax_element(n_tokens.begin(), n_tokens.end());
        const int64_t n_real = std::accumulate(n_tokens.begin(), n_tokens.end(), (int64_t) 0);
        std::vector<int64_t> cut; // (most passes are one ubatch)
        if (*hi > env.share || (!model.pads && *lo != *hi)) {
            cut = server_prefill_ubatches(n_tokens, env.share, model.pads);
        }
        pass_price p;
        p.rows      = cut.empty() ? (int64_t) n_tokens.size() * *hi : std::accumulate(cut.begin(), cut.end(), (int64_t) 0);
        p.system    = env.system;
        p.ring      = env.ring;
        p.us        = env.ring ? costs.ring_us : 0;
        p.prompt_ws = env.no_tier || env.system || p.rows > costs.tier_rows;
        p.kind = SERVER_PREFILL_PASS_DEC;
        const auto add = [&](int64_t rows) {
            p.us += costs.priced ? (int64_t) (costs.cells.per_row(env.cells)*(double) rows) : 0;
            if (env.system) {
                rows = std::max<int64_t>(rows, costs.system_rows);
            }
            const server_prefill_pass_kind kind = server_prefill_pass_kind_of(rows, p.prompt_ws, costs.tier_rows, costs.cpu_rows);
            const bool tier = !p.prompt_ws && !ws_used;
            c.n_passes[kind] += 1;
            c.n_no_tier      += kind == SERVER_PREFILL_PASS_DEC && !tier && costs.tier_rows > 0;
            c.est_us += costs.gap_us;
            p.us  += kind == SERVER_PREFILL_PASS_STREAM && model.tight_ws ? costs.ahead_us(rows, env.ahead) : costs.pass_us(kind, rows, tier);
            p.kind = std::min(p.kind, kind); // (of several: STREAM if one is)
        };
        if (cut.empty()) {
            add(p.rows);
        }
        for (const int64_t rows : cut) {
            add(rows);
        }
        c.est_us += p.us;
        c.total_real_tokens += n_real;
        c.total_padded_rows += p.rows - n_real;
        ws_used = ws_used || p.prompt_ws;
        return p;
    }
};

struct slot_work_view {
    int32_t slot_idx       = 0;
    int32_t cached_tokens  = 0;
    int32_t swa_replay_len = 0;
    int32_t total_tokens   = 0;
    bool    can_split      = true;
    bool    has_media      = false;
    std::vector<server_prefill_media_span> media_spans;
    std::vector<int32_t> ckpt_w; // the work done where its checkpoints are due, ascending
    int32_t system_w = 0;        // the work done at the end of its system prompt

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

    // of a pass with this slot alone: a chunk that starts here and is longer than what fits a ubatch runs in several of them
    int32_t clamp_advance_solo(int32_t work_done, int32_t upper_lim) const {
        const int32_t t  = clamp_advance(work_done, upper_lim);
        const auto *  sp = t > 0 ? nullptr : span_at(work_done);
        return sp ? sp->len : t;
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
    v.can_split      = s.can_split;
    v.has_media      = s.has_media;
    v.media_spans    = s.media_spans;
    std::sort(v.media_spans.begin(), v.media_spans.end(),
            [](const server_prefill_media_span & a, const server_prefill_media_span & b) {
                return a.start < b.start;
            });
    for (const int32_t n : s.ckpts) {
        const int32_t w = s.swa_replay_len + std::max(0, n - s.cached_tokens);
        if (n > 0 && n < s.total_tokens && !v.pos_inside_media(w)) {
            v.ckpt_w.push_back(w);
        }
    }
    v.system_w = s.system_tokens > s.cached_tokens ? s.swa_replay_len + s.system_tokens - s.cached_tokens : 0;
    return v;
}

// a slot (without SWA replay) as it is with so many tokens cached. it is past its checkpoints up to there
static server_prefill_slot_desc slot_after(server_prefill_slot_desc s, int32_t cached_tokens) {
    const int32_t shift = cached_tokens - s.cached_tokens;
    s.cached_tokens = cached_tokens;
    std::vector<server_prefill_media_span> spans;
    for (auto sp : s.media_spans) {
        if (sp.start >= shift) {
            sp.start -= shift;
            spans.push_back(sp);
        }
    }
    s.media_spans = std::move(spans);
    s.has_media   = !s.media_spans.empty();
    s.ckpts.erase(std::remove_if(s.ckpts.begin(), s.ckpts.end(), [&](int32_t n) { return n <= cached_tokens; }), s.ckpts.end());
    return s;
}

// the last tokens that a prompt of a model in two parts can hold back, so that all prompts end in one pass and run their second
// parts together
static int32_t slot_hold_tokens(const slot_work_view & v, int32_t goal) {
    if (goal <= 0) {
        return 0;
    }
    for (const auto & sp : v.media_spans) {
        if (sp.start + sp.len == goal) {
            return sp.len;
        }
    }
    return 1;
}

// The cost of the second part of the model (server_prefill_model::two_parts) for the slots with due rows, right-aligned, after
// the first part went to done: matching the active-stream chunking and contiguous span pruning of ced_flush_decoder_run().
// It runs in the workspace in place: in the decode workspace with the tier while no pass took the prompt workspace
// (ws_used, after the pass before it) and the flush is short, else in the prompt workspace, each chunk DEC (without the
// tier) or STREAM by its rows; ws_used is what it is after the flush
static server_prefill_cost second_part_cost(
        const std::vector<slot_work_view> & views,
        const std::vector<int32_t>        & done,
        const std::vector<int32_t>        & due,
        cached_oracle                     & oracle,
        bool                              & ws_used) {
    server_prefill_cost cost;
    if (!oracle.model.two_parts) {
        return cost;
    }
    std::vector<int32_t> lens; // of its slots
    auto & ask = oracle.ask;
    ask.slots      = oracle.base;
    ask.media      = false;
    ask.tail       = true;
    ask.rows_batch = 0;
    int32_t L_tot = 0;
    int64_t real_sum = 0;
    for (size_t i = 0; i < views.size(); ++i) {
        const int32_t len = oracle.model.tail_rows > 0 ? std::min(due[i], oracle.model.tail_rows) : due[i];
        ask.slots[views[i].slot_idx] = { views[i].cells_at(done[i]), 0, std::max(0, len) };
        if (len > 0) {
            lens.push_back(len);
            L_tot = std::max(L_tot, len);
            real_sum += len;
        }
    }
    if (lens.empty()) {
        return cost;
    }
    const int32_t k_tot = (int32_t) lens.size();

    // a flush of the longest tail times the prompts is short: with the tier, in the decode workspace, in one chunk
    const auto & cs = oracle.costs;
    const bool tier = !ws_used && (int64_t) L_tot * k_tot <= cs.tier_rows;
    ws_used = !tier;

    // one capacity for the whole flush
    ask.rows_max = (int32_t) std::min<int64_t>((int64_t) L_tot * k_tot, INT32_MAX/4);
    const int32_t dec_ub = tier ? L_tot * k_tot : std::max(k_tot, oracle.most_rows(k_tot));

    // Breakpoints where the contiguous active span [i_lo .. i_hi] can change.
    std::vector<int32_t> bp;
    bp.push_back(0);
    bp.push_back(L_tot);
    for (const int32_t len : lens) {
        const int32_t off = L_tot - len;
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
            const int32_t off = L_tot - lens[i];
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

// a state of a phase
struct phase_state {
    std::vector<int32_t> done;   // the work done per slot
    int32_t res_k   = 0;         // the prompt workspace in place: its slots and its ubatch, 0: none known
    int32_t res_ub  = 0;
    bool    ws_used = false;     // a pass took the prompt workspace

    bool operator==(const phase_state & o) const {
        return done == o.done && res_k == o.res_k && res_ub == o.res_ub && ws_used == o.ws_used;
    }
};

struct phase_state_hash {
    size_t operator()(const phase_state & q) const {
        size_t h = hash_ints(hash_ints(hash_ints(0, q.res_k), q.res_ub), q.ws_used);
        for (int32_t v : q.done) {
            h = hash_ints(h, v);
        }
        return h;
    }
};

// a phase: passes that take the slots to goal_w. all of its solvers build their passes from rows() and run()
struct phase {
    const std::vector<slot_work_view> & views;
    const std::vector<int32_t>        & goal_w;
    const std::vector<int32_t>        & flushed_w; // the rows of each slot up to here went through the second part of the model
    cached_oracle                     & oracle;
    const int                           K;

    bool is_done(const std::vector<int32_t> & done) const {
        for (int i = 0; i < K; ++i) {
            if (done[i] < goal_w[i]) {
                return false;
            }
        }
        return true;
    }

    // the question for a pass from the state done, without its slots. the slots of the input that the phase does not plan hold
    // what they hold now
    server_prefill_pass & ask(const std::vector<int32_t> & done) const {
        auto & q = oracle.ask;
        q.slots = oracle.base;
        for (int i = 0; i < K; ++i) {
            q.slots[views[i].slot_idx].n_cells = views[i].cells_at(done[i]);
        }
        q.media      = false;
        q.tail       = false;
        q.rows_batch = 0;
        q.ahead      = 0;
        q.ring       = false;
        return q;
    }

    // the most rows of a pass of these slots from the state done: a multiple of their number, no more than they have left (any:
    // as if they had more). ring: with the memory of the weights. 0: it does not fit
    int32_t rows(const std::vector<int32_t> & done, const std::vector<int> & pass, bool any = false, bool ring = false) const {
        auto & q = ask(done);
        int32_t most = 0;
        for (int i : pass) {
            auto & s = q.slots[views[i].slot_idx];
            s.n_left   = views[i].work_len() - done[i];
            s.n_replay = std::min(s.n_left, std::max(0, views[i].swa_replay_len - done[i]));
            q.media    = q.media || views[i].interval_has_media(done[i], goal_w[i]);
            most       = std::max(most, s.n_left);
        }
        q.rows_max = any ? oracle.n_batch_max : (int32_t) std::min<int64_t>(oracle.n_batch_max, (int64_t) pass.size()*most);
        q.ring     = ring;
        const int32_t res = oracle.most_rows((int32_t) pass.size());
        // a picture that is longer than that runs alone, in several ubatches beside the cells of all of it
        const auto * sp = pass.size() == 1 ? views[pass[0]].span_at(done[pass[0]]) : nullptr;
        if (sp && sp->len > res) {
            q.rows_batch = sp->len;
            return oracle.most_rows(1);
        }
        return res;
    }

    // the cells of the longest of these slots after a pass
    int64_t cells_after(const std::vector<int32_t> & done, const std::vector<int> & pass, const std::vector<int32_t> & n_tokens) const {
        int64_t res = 0;
        for (size_t j = 0; j < pass.size(); ++j) {
            res = std::max<int64_t>(res, views[pass[j]].cells_at(done[pass[j]] + n_tokens[j]));
        }
        return res;
    }

    // a pass of these slots has tokens of a system prompt
    bool has_system(const std::vector<int32_t> & done, const std::vector<int> & pass) const {
        return oracle.costs.system_rows > 0 && std::any_of(pass.begin(), pass.end(), [&](int i) { return done[i] < views[i].system_w; });
    }

    // the same with what is left for the uploads ahead
    pass_room room(const std::vector<int32_t> & done, const std::vector<int> & pass) const {
        const auto ahead = [&](pass_fit & fit) {
            if (!oracle.model.tight_ws || !oracle.costs.priced || fit.rows == 0) {
                return;
            }
            const int32_t rows_ws = has_system(done, pass) ? std::max(fit.rows, oracle.costs.system_rows) : fit.rows;
            if (rows_ws > std::max(oracle.costs.tier_rows, oracle.costs.cpu_rows)) {
                for (int n = 1; n <= 2 && (n == 1 || fit.ahead[0] > 0); ++n) {
                    fit.ahead[n - 1] = std::min(rows_ws, oracle.most_ahead((int32_t) pass.size(), n));
                }
            }
        };
        pass_room res;
        res.own.rows = rows(done, pass);
        ahead(res.own);
        // (not if it gains neither rows nor uploads ahead)
        if (oracle.costs.ring && (res.own.rows < oracle.ask.rows_max || (oracle.model.tight_ws && res.own.tensors(res.own.rows) < 2))) {
            res.ring.rows = rows(done, pass, false, true);
            ahead(res.ring);
            oracle.ask.ring = false;
        }
        return res;
    }

    // whether a pass of n rows takes the memory of the weights: it does not fit beside them, or the uploads ahead save more time. rows: what it
    // costs (a small one of a system prompt more than its own)
    bool takes_ring(const pass_room & room, int64_t n, int64_t rows) const {
        if (n > room.own.rows || n > room.ring.rows) {
            return room.ring.rows > room.own.rows;
        }
        const auto & cs = oracle.costs;
        return oracle.model.tight_ws && rows > std::max(cs.tier_rows, cs.cpu_rows) &&
            cs.ahead_us(rows, room.ring.tensors(rows)) + cs.ring_us < cs.ahead_us(rows, room.own.tensors(rows));
    }

    // no fewer than any pass of k slots takes after the state done: the slots that hold the fewest cells, as if they took no more
    int32_t rows_bound(const std::vector<int32_t> & done, const std::vector<int> & by_cells, int k, int ahead = 0, bool ring = false) const {
        int32_t most = 1;
        for (int i = 0; i < K; ++i) {
            most = std::max(most, goal_w[i] - done[i]);
        }
        auto & q = ask(done);
        q.rows_max = (int32_t) std::min<int64_t>(oracle.n_batch_max, (int64_t) k*most);
        // (short prompts: not worth measuring a prompt workspace for them)
        const int32_t small = std::min(q.rows_max, oracle.costs.tier_rows);
        if (small == q.rows_max && ahead == 0) {
            return small;
        }
        for (int j = 0; j < k; ++j) {
            auto & s = q.slots[views[by_cells[j]].slot_idx];
            s.n_left = s.n_replay = q.rows_max;
        }
        q.ahead = ahead;
        q.ring  = ring;
        const int32_t res = oracle.most_rows(k);
        q.ahead = 0;
        q.ring  = false;
        return ahead > 0 ? res : std::max({ 1, res, small });
    }

    // the same whatever memory it takes
    int32_t rows_bound_any(const std::vector<int32_t> & done, const std::vector<int> & by_cells, int k) const {
        return std::max(rows_bound(done, by_cells, k), oracle.costs.ring ? rows_bound(done, by_cells, k, 0, true) : 0);
    }

    // the pass that takes the next n_tokens tokens of each of these slots after the state st at cost c: both become what they
    // are after it. room: what room() says of these slots
    pass_price run(phase_state & st, server_prefill_cost & c, const std::vector<int> & pass, const std::vector<int32_t> & n_tokens, const pass_room & room) const {
        const int32_t k = (int32_t) pass.size();
        const int32_t longest = *std::max_element(n_tokens.begin(), n_tokens.end());
        const bool    system  = has_system(st.done, pass);
        const int64_t rows    = std::max<int64_t>((int64_t) k*longest, system ? oracle.costs.system_rows : 0);
        const bool    ring    = takes_ring(room, (int64_t) k*longest, rows);
        const auto &  fit     = ring ? room.ring : room.own;
        const int32_t n_rows  = fit.rows;
        bool    no_tier = false; // media or SWA replay
        int32_t left    = 0;
        for (int j = 0; j < k; ++j) {
            const int32_t w = st.done[pass[j]];
            no_tier = no_tier || views[pass[j]].interval_no_tier(w, w + n_tokens[j]);
            left    = std::max(left, views[pass[j]].work_len() - w);
        }
        // (a chunk without causal attention stays in one ubatch)
        const auto *  sp    = k == 1 ? views[pass[0]].span_at(st.done[pass[0]]) : nullptr;
        const int32_t share = n_rows == 0 || (sp && !sp->mixable) ? longest : n_rows/k;

        // the reservation (llama_ubatch_prepare): the prompt workspace in place stays if it has the slots and the rows of the pass and
        // its cells fit too. a pass in the decode workspace reserves nothing and leaves none in place
        const bool    tight   = oracle.model.tight_ws;
        const int32_t rows_ws = std::max({ k, tight ? (int32_t) std::min<int64_t>(rows, n_rows) : n_rows, system ? oracle.costs.system_rows : 0 });
        const bool    memory  = n_rows < std::min<int64_t>(oracle.n_batch_max/k*k, (int64_t) k*left); // it limits the rows
        const bool    reserve = st.res_k != k || std::min<int64_t>(rows, rows_ws) > st.res_ub || (memory && st.res_ub > n_rows) ||
            (tight && rows > oracle.costs.cpu_rows);

        pass_price p = oracle.add_pass(c, st.ws_used, n_tokens, { share, no_tier, fit.tensors(rows_ws), ring, system, cells_after(st.done, pass, n_tokens) });
        p.fits    = n_rows > 0;
        p.rows_ws = rows_ws;
        c.n_unfit += p.fits ? 0 : 1;
        if (!p.prompt_ws) {
            st.res_k  = 0;
            st.res_ub = 0;
        } else if (reserve) {
            st.res_k  = k;
            st.res_ub = rows_ws;
            c.n_reservations += 1;
            c.est_us += oracle.costs.reserve_us;
        }

        std::vector<int32_t> due;
        for (int j = 0; j < k; ++j) {
            const int i = pass[j];
            st.done[i] += n_tokens[j];
            if (oracle.model.two_parts && st.done[i] == views[i].work_len()) {
                due.resize(K, 0);
                due[i] = std::max<int32_t>(0, st.done[i] - flushed_w[i]);
            }
        }
        if (!due.empty()) {
            const server_prefill_cost dec = second_part_cost(views, st.done, due, oracle, st.ws_used);
            c += dec;
            p.dec_us = dec.est_us;
        }
        return p;
    }

    // that pass as a step of a plan. done: the work done after it
    server_prefill_step step(const std::vector<int> & pass, std::vector<int32_t> n_tokens, const std::vector<int32_t> & done, const pass_price & price) const {
        server_prefill_step res;
        res.type = SERVER_PREFILL_STEP_BATCH;
        for (int i : pass) {
            res.slot_idxs.push_back(views[i].slot_idx);
            res.need_output = res.need_output || done[i] == views[i].work_len();
        }
        res.n_tokens_per = std::move(n_tokens);
        price.to(res);
        return res;
    }
};

// a lower bound of the time for so many rows from the state init on, with the memory for uploads ahead as it is there (it shrinks later)
static rows_cover cover_passes(const phase & ph, const phase_state & init, const std::vector<int> & by_cells, int64_t n, int32_t rows_max, bool rising) {
    const auto & cs = ph.oracle.costs;
    const double own_us = rising && !cs.cells.us.empty() ? *std::min_element(cs.cells.us.begin(), cs.cells.us.end()) : 0.0;
    const int32_t small_rows = std::max(cs.tier_rows, cs.cpu_rows);
    pass_room most;
    for (int k = 1; k <= (int) by_cells.size(); ++k) {
        for (const bool ring : { false, true }) {
            if (ring && !cs.ring) {
                continue;
            }
            auto & fit = ring ? most.ring : most.own;
            fit.rows = std::max(fit.rows, ph.rows_bound(init.done, by_cells, k, 0, ring));
            for (int a = 1; a <= 2 && ph.oracle.model.tight_ws; ++a) {
                fit.ahead[a - 1] = std::max(fit.ahead[a - 1], ph.rows_bound(init.done, by_cells, k, a, ring));
            }
        }
    }
    rows_cover res;
    res.init(n, std::max(rows_max, small_rows), [&](int64_t rows) {
        const auto by = [&](const pass_fit & fit) {
            return ph.oracle.model.tight_ws ? cs.ahead_us(rows, fit.tensors(rows)) : cs.price[SERVER_PREFILL_PASS_STREAM].at(rows);
        };
        int64_t us = by(most.own);
        if (cs.ring) {
            us = rows > most.own.rows ? by(most.ring) + cs.ring_us : std::min(us, by(most.ring) + cs.ring_us);
        }
        if (rows <= small_rows) {
            us = std::min({ us, cs.price[SERVER_PREFILL_PASS_DEC].at(rows), cs.price_no_tier.at(rows) });
        }
        // (the rows of a pass attend to all of its cells: half of its own ones are beyond cells_least)
        return us + cs.gap_us + (int64_t) (0.5*own_us*(double) (rows*rows)/(double) by_cells.size());
    });
    return res;
}

// the same for the cells that the tokens of a prompt attend to: those before each token, or more where that is faster
struct cells_least {
    static constexpr int64_t STEP = 256;
    std::vector<int64_t> us; // of all tokens up to i x STEP
    bool rising = true;      // more cells never take less time

    void init(const server_prefill_cells_cost & cells, int64_t n_max) {
        us.assign(n_max/STEP + 2, 0);
        std::vector<double> row(us.size());
        double least = cells.per_row(n_max + STEP);
        for (int64_t p = 8192; !cells.us.empty() && p < 8192ll << cells.us.size(); p *= 2) {
            // (from the start of a later range on)
            least  = p > n_max ? std::min(least, cells.per_row(p)) : least;
            rising = rising && cells.per_row(p) >= cells.per_row(p - 1);
        }
        for (int64_t i = (int64_t) us.size() - 1; i >= 0; --i) {
            least  = std::min(least, cells.per_row(i*STEP));
            row[i] = least;
        }
        double sum = 0.0;
        for (size_t i = 1; i < us.size(); ++i) {
            sum  += row[i - 1]*(double) STEP;
            us[i] = (int64_t) sum;
        }
    }

    int64_t at(int64_t from, int64_t to) const {
        return std::max<int64_t>(0, us[to/STEP] - us[from/STEP + (from % STEP > 0)]);
    }
};

// the states seen: the least cost to them and the pass there
struct phase_node {
    phase_state         st;
    server_prefill_cost g;
    int32_t             parent = -1;
    pass_price          price;
    server_prefill_cost f; // g + the lower bound of the rest (solve_search)
};

// the steps to a node: its passes back to the first state, the slots of each in ascending order
static std::vector<server_prefill_step> node_steps(const phase & ph, const std::vector<phase_node> & nodes, int32_t id) {
    std::vector<server_prefill_step> res;
    for (; nodes[id].parent >= 0; id = nodes[id].parent) {
        const auto & done = nodes[id].st.done;
        const auto & prev = nodes[nodes[id].parent].st.done;
        std::vector<int>     pass;
        std::vector<int32_t> n_tokens;
        for (int i = 0; i < ph.K; ++i) {
            if (done[i] > prev[i]) {
                pass.push_back(i);
                n_tokens.push_back(done[i] - prev[i]);
            }
        }
        res.push_back(ph.step(pass, std::move(n_tokens), done, nodes[id].price));
    }
    std::reverse(res.begin(), res.end());
    return res;
}

// one slot has work: the fastest passes of all sizes in steps of SOLO_STEP rows, and of those where the price or what fits changes. no
// steps if it does not fit
static server_prefill_plan solve_solo(const phase & ph, const phase_state & init, int idx) {
    const auto & vw = ph.views[idx];
    const auto & costs = ph.oracle.costs;
    const int32_t beg = init.done[idx];
    const int32_t end = ph.goal_w[idx];
    const std::vector<int> pass = { idx };

    // the least that the first pass can take when all after it are full, without a pass more: what the last of the full passes
    // from here has to spare
    int32_t first = 0;
    {
        std::vector<int32_t> done = init.done;
        int32_t & pos = done[idx];
        const int32_t rows0 = ph.rows(done, pass);
        for (int32_t rows = rows0; rows > 0; rows = ph.rows(done, pass)) {
            const int32_t n = vw.clamp_advance_solo(pos, rows);
            if (n <= 0) {
                break;
            }
            if (pos + n >= end) {
                first = pos > beg ? rows0 - (ph.rows(done, pass, true) - (end - pos)) : 0;
                break;
            }
            pos += n;
        }
    }

    // the time left at least, by the rows left (without prices: the fewest passes, larger ones are never worse)
    const int32_t step = std::max(SOLO_STEP, (end - beg + SOLO_STEPS*SOLO_STEP - 1)/(SOLO_STEPS*SOLO_STEP)*SOLO_STEP);
    rows_cover  left_us;
    cells_least left_cells;
    if (costs.priced) {
        left_cells.init(costs.cells, vw.cells_at(end));
        left_us = cover_passes(ph, init, { idx }, end - beg, ph.rows_bound_any(init.done, { idx }, 1), left_cells.rising);
    }

    std::vector<phase_node> nodes = { { init, {}, -1, {}, {} } };
    std::unordered_map<phase_state, int32_t, phase_state_hash> node_of = { { init, 0 } };
    std::unordered_map<int64_t, int64_t> best_us; // by the place and ws_used: the least time to it, whatever the workspace in place
    using item = std::pair<server_prefill_cost, int32_t>;
    // (of equal ones the first found: the larger pass first)
    const auto cmp = [](const item & a, const item & b) { return b.first < a.first || (!(a.first < b.first) && a.second > b.second); };
    std::priority_queue<item, std::vector<item>, decltype(cmp)> pq(cmp);
    const auto push = [&](int32_t id) {
        server_prefill_cost order = nodes[id].g;
        const int32_t pos = nodes[id].st.done[idx];
        order.est_us += costs.priced ? left_us.at(end - pos) + left_cells.at(vw.cells_at(pos), vw.cells_at(end)) : 0;
        pq.push({ order, id });
    };
    // another way to the place was faster by more than a reservation: this one cannot win any more
    const auto late = [&](const phase_state & st, const server_prefill_cost & g) {
        const auto it = best_us.find(2ll*st.done[idx] + st.ws_used);
        return costs.priced && it != best_us.end() && g.n_unfit == 0 && g.est_us > it->second + costs.reserve_us;
    };
    std::vector<char> closed(1, 0);
    push(0);

    server_prefill_plan res;
    res.ws_used = init.ws_used;
    while (!pq.empty()) {
        const int32_t cur_id = pq.top().second;
        pq.pop();
        const server_prefill_cost cur_c = nodes[cur_id].g;
        const phase_state st = nodes[cur_id].st;
        if (closed[cur_id] || late(st, cur_c)) {
            continue;
        }
        closed[cur_id] = 1;
        const int32_t pos  = st.done[idx];
        const int32_t left = end - pos;
        if (left <= 0) {
            res.cost    = cur_c;
            res.ws_used = st.ws_used;
            res.steps   = node_steps(ph, nodes, cur_id);
            break;
        }
        const pass_room room = ph.room(st.done, pass);
        const int32_t   rows = room.most();
        if (rows == 0) {
            continue;
        }
        std::vector<int32_t> cands;
        const auto add = [&](int32_t n) {
            if (n > 0 && n <= rows) {
                cands.push_back(vw.clamp_advance_solo(pos, std::min(left, n)));
            }
        };
        const auto * sp_at = vw.span_at(pos);
        if (sp_at && !sp_at->mixable) {
            cands.push_back(sp_at->len);
        } else if (!vw.can_split) {
            cands.push_back(left);
        } else {
            add(rows);
            for (const int32_t n : room.steps()) {
                add(n);
            }
            for (const int32_t n : { costs.tier_rows, costs.cpu_rows }) {
                add(std::min(rows, n));
            }
            for (int32_t n = step; costs.priced && n < std::min(rows, left); n += step) {
                add(n);
            }
            if (pos == beg) {
                // the odd rest first, while the GPU tier is there
                add(first < rows ? first : 0);
                // and the rest of passes as large as each limit allows (it falls with the cells that the first pass adds)
                const auto steps = room.steps();
                for (size_t i = 0; costs.priced && i < steps.size(); ++i) {
                    if (steps[i] > 0 && steps[i] < left) {
                        std::vector<int32_t> done = st.done;
                        done[idx] = pos + left % steps[i];
                        const int32_t after = ph.room(done, pass).steps()[i];
                        add(after > 0 ? (left % steps[i] + left/steps[i]*std::max(0, steps[i] - after) + 15)/16*16 : 0);
                    }
                }
                for (int32_t n = left % step; costs.priced && n < std::min(rows, left); n += step) {
                    add(n);
                }
            }
            for (const auto & sp : vw.media_spans) {
                if (sp.start > pos && sp.start - pos <= rows) {
                    add(sp.start - pos);
                }
            }
        }
        std::sort(cands.begin(), cands.end(), std::greater<int32_t>());
        cands.erase(std::unique(cands.begin(), cands.end()), cands.end());
        for (const int32_t n : cands) {
            if (n <= 0 || n > left) {
                continue;
            }
            phase_state         nst = st;
            server_prefill_cost nc  = cur_c;
            const pass_price price = ph.run(nst, nc, pass, { n }, room);
            if (late(nst, nc)) {
                continue;
            }
            const auto [at, is_new] = best_us.emplace(2ll*nst.done[idx] + nst.ws_used, nc.est_us);
            at->second = std::min(at->second, nc.est_us);
            const auto it = node_of.find(nst);
            if (it != node_of.end()) {
                phase_node & seen = nodes[it->second];
                if (nc < seen.g) {
                    seen.g      = nc;
                    seen.parent = cur_id;
                    seen.price  = price;
                    closed[it->second] = 0;
                    push(it->second);
                }
                continue;
            }
            const int32_t id = (int32_t) nodes.size();
            node_of.emplace(nst, id);
            nodes.push_back({ std::move(nst), nc, cur_id, price, {} });
            closed.push_back(0);
            push(id);
        }
    }
    ph.oracle.n_states += (int64_t) nodes.size();
    return res;
}

// passes that take the most tokens per time each: a valid plan at once, and a tight upper bound for the
// search. from a state of the search at its cost: the plan from there
static server_prefill_plan greedy_passes(const phase & ph, const phase_state & from, const server_prefill_cost & from_cost) {
    const auto & views  = ph.views;
    const auto & goal_w = ph.goal_w;
    const bool two_parts = ph.oracle.model.two_parts;
    server_prefill_plan gp;
    phase_state st = from;
    server_prefill_cost cur_c = from_cost;
    while (!ph.is_done(st.done)) {
        std::vector<int> act;
        for (int i = 0; i < ph.K; ++i) {
            if (st.done[i] < goal_w[i]) {
                act.push_back(i);
            }
        }
        std::vector<int>     pass;
        std::vector<int32_t> adv;
        int32_t rows = 0;
        std::vector<int> by_c; // those that can run together
        for (int idx : act) {
            const auto * sp = views[idx].span_at(st.done[idx]);
            if (!sp || sp->mixable) {
                by_c.push_back(idx);
            } else if (pass.empty() && (rows = ph.rows(st.done, { idx })) > 0) {
                pass = { idx };
                adv  = { sp->len };
            }
        }

        // the pass: of the slots that hold the fewest cells (the graphs attend to the cells of the longest one), as many as
        // give the least estimated time per token (then the most tokens), each with an equal share of what fits (the slots
        // of a model in two parts hold back their tails until the pass that ends them all)
        if (!pass.empty()) {
            by_c.clear();
        }
        std::stable_sort(by_c.begin(), by_c.end(), [&](int a, int b) {
            return views[a].cells_at(st.done[a]) < views[b].cells_at(st.done[b]);
        });
        double  best_rate = 0.0;
        int64_t best_tok  = 0;
        // such a pass of the slots sub with up to so many rows
        const auto consider = [&](const std::vector<int> & sub, const pass_room & room, int32_t rows_sub) {
            const int     ks    = (int) sub.size();
            const int32_t share = rows_sub/ks;
            if (share == 0) {
                return;
            }
            int32_t max_rem = 0;
            for (int idx : sub) {
                max_rem = std::max(max_rem, goal_w[idx] - st.done[idx]);
            }
            const bool final_batch = (int) act.size() == ks && max_rem <= share;

            std::vector<int>     c_pass;
            std::vector<int32_t> c_adv;
            int64_t c_tok = 0;
            bool    c_nt  = false; // media or SWA replay
            bool    c_end = false; // a prompt of a model in two parts ends in a pass of fewer than all slots (its second part alone)
            for (int idx : sub) {
                const int32_t rem = goal_w[idx] - st.done[idx];
                int32_t cap = std::min(rem, share);
                if (!final_batch && two_parts && views[idx].can_split && goal_w[idx] == views[idx].work_len()) {
                    const int32_t hold = slot_hold_tokens(views[idx], goal_w[idx]);
                    if (rem > hold) {
                        cap = std::min(cap, rem - hold);
                    }
                }
                const int32_t t = ks == 1 ? views[idx].clamp_advance_solo(st.done[idx], cap) : views[idx].clamp_advance(st.done[idx], cap);
                if (t > 0) {
                    c_pass.push_back(idx);
                    c_adv.push_back(t);
                    c_tok += t;
                    c_nt  = c_nt || views[idx].interval_no_tier(st.done[idx], st.done[idx] + t);
                    c_end = c_end || (two_parts && st.done[idx] + t == views[idx].work_len());
                }
            }
            if (c_tok == 0 || (c_end && ks < (int) act.size())) {
                return;
            }
            server_prefill_cost c_cost;
            bool c_ws = st.ws_used;
            const bool    c_sys  = ph.has_system(st.done, c_pass);
            const int64_t c_own  = (int64_t) c_adv.size() * *std::max_element(c_adv.begin(), c_adv.end());
            const int64_t c_rows = std::max<int64_t>(c_own, c_sys ? ph.oracle.costs.system_rows : 0);
            const bool    ring   = ph.takes_ring(room, c_own, c_rows);
            ph.oracle.add_pass(c_cost, c_ws, c_adv, { share, c_nt, (ring ? room.ring : room.own).tensors(c_rows), ring,
                c_sys, ph.cells_after(st.done, c_pass, c_adv) });
            const double rate = (double) c_cost.est_us / (double) c_tok;
            if (pass.empty() || rate < best_rate || (rate == best_rate && c_tok > best_tok)) {
                best_rate = rate;
                best_tok  = c_tok;
                rows      = c_pass.size() == sub.size() ? rows_sub : 0;
                pass      = std::move(c_pass);
                adv       = std::move(c_adv);
            }
        };
        for (int ks = 1; ks <= (int) by_c.size(); ++ks) {
            std::vector<int> sub(by_c.begin(), by_c.begin() + ks);
            std::sort(sub.begin(), sub.end());
            const pass_room room = ph.room(st.done, sub);
            const auto steps = room.steps();
            for (size_t i = 0; i < steps.size(); ++i) {
                if (std::find(steps.begin(), steps.begin() + i, steps[i]) == steps.begin() + i) {
                    consider(sub, room, steps[i]);
                }
            }
        }
        if (rows == 0 && !pass.empty()) { // (not all of the slots it was asked for)
            rows = ph.room(st.done, pass).most();
            for (size_t j = 0; j < pass.size() && pass.size() > 1; ++j) {
                const int32_t t = views[pass[j]].clamp_advance(st.done[pass[j]], rows/(int32_t) pass.size());
                adv[j] = t > 0 ? std::min(adv[j], t) : adv[j];
            }
        }
        if (pass.empty()) {
            // any slot alone. if not even that fits, the plan says so (server_prefill_step::fits): of the longest one
            pass = { act[0] };
            for (int idx : act) {
                if (rows == 0 && ((rows = ph.room(st.done, { idx }).most()) > 0 || views[idx].cells_at(st.done[idx]) > views[pass[0]].cells_at(st.done[pass[0]]))) {
                    pass = { idx };
                }
            }
            const int32_t rem = goal_w[pass[0]] - st.done[pass[0]];
            adv = { std::max(1, views[pass[0]].clamp_advance_solo(st.done[pass[0]], std::min(rem, rows > 0 ? rows : ph.oracle.n_batch_max))) };
        }
        const pass_price price = ph.run(st, cur_c, pass, adv, ph.room(st.done, pass));
        gp.steps.push_back(ph.step(pass, std::move(adv), st.done, price));
    }
    gp.cost    = cur_c;
    gp.ws_used = st.ws_used;
    return gp;
}

// several slots have work: A* over which of them run together and how much of each. greedy: a plan to beat
static server_prefill_plan solve_search(const phase & ph, const phase_state & init, const server_prefill_plan & greedy) {
    const auto & views     = ph.views;
    const auto & phase_end = ph.goal_w;
    auto &       oracle    = ph.oracle;
    const bool   two_parts = oracle.model.two_parts;
    const int    K         = ph.K;

    // Upper bounds of the rows of a pass for the admissible A* heuristic: of one slot, and of any number of them.
    std::vector<int> by_cells(K);
    std::iota(by_cells.begin(), by_cells.end(), 0);
    std::sort(by_cells.begin(), by_cells.end(), [&](int a, int b) {
        return views[a].cells_at(init.done[a]) < views[b].cells_at(init.done[b]);
    });
    const int32_t max_rows_1   = ph.rows_bound_any(init.done, by_cells, 1);
    int32_t       max_rows_any = max_rows_1;
    for (int k = 2; k <= K; ++k) {
        max_rows_any = std::max(max_rows_any, ph.rows_bound_any(init.done, by_cells, k));
    }

    // Precompute per-slot lower bounds of the second part (zero allocation inside lower_bound).
    std::vector<int32_t> slot_dec_dl(K, 0);
    std::vector<int64_t> slot_dec_lb_max(K, 0);
    int32_t max_dec_ub = std::max(K, oracle.costs.tier_rows); // the most rows of one of its chunks (second_part_cost)
    for (int i = 0; two_parts && i < K; ++i) {
        if (phase_end[i] != views[i].work_len()) {
            continue;
        }
        int32_t dl = std::max<int32_t>(0, phase_end[i] - ph.flushed_w[i]);
        if (oracle.model.tail_rows > 0) {
            dl = std::min(dl, oracle.model.tail_rows);
        }
        if (dl <= 0) {
            continue;
        }
        slot_dec_dl[i] = dl;
        // (of k slots: with those that hold the fewest cells now)
        int32_t du_per_s = 1;
        std::vector<int32_t> done = init.done;
        done[i] = phase_end[i];
        for (int k = 1; k <= K; ++k) {
            auto & q = ph.ask(done);
            q.tail     = true;
            q.rows_max = (int32_t) std::min<int64_t>((int64_t) k*dl, INT32_MAX/4);
            q.slots[views[i].slot_idx].n_left = dl;
            for (int j = 0, n = 1; j < K && n < k; ++j) {
                if (by_cells[j] != i) {
                    q.slots[views[by_cells[j]].slot_idx].n_left = dl;
                    n++;
                }
            }
            const int32_t dec_ub = oracle.most_rows(k);
            du_per_s   = std::max(du_per_s, dec_ub / k);
            max_dec_ub = std::max(max_dec_ub, dec_ub);
        }
        slot_dec_lb_max[i] = (dl + du_per_s - 1) / du_per_s;
    }

    // the least time of the tokens left: of the prompt passes, each with its gap, and of the chunks of the second part
    rows_cover  enc_cover;
    cells_least enc_cells;
    rows_cover dec_cover;
    if (oracle.costs.priced) {
        const auto & cs = oracle.costs;
        const int32_t small_rows = std::max(cs.tier_rows, cs.cpu_rows);
        int64_t n_enc = 0;
        int64_t n_dec = 0;
        for (int i = 0; i < K; ++i) {
            n_enc += std::max<int32_t>(0, phase_end[i] - init.done[i]);
            n_dec += slot_dec_dl[i];
        }
        int32_t most_cells = 0;
        for (int i = 0; i < K; ++i) {
            most_cells = std::max(most_cells, views[i].cells_at(phase_end[i]));
        }
        enc_cells.init(cs.cells, most_cells);
        enc_cover = cover_passes(ph, init, by_cells, n_enc, max_rows_any, enc_cells.rising);
        dec_cover.init(n_dec, max_dec_ub, [&](int64_t rows) {
            int64_t us = cs.price[SERVER_PREFILL_PASS_STREAM].at(rows);
            if (rows <= small_rows) {
                us = std::min({ us, cs.price[SERVER_PREFILL_PASS_DEC].at(rows), cs.price_no_tier.at(rows) });
            }
            return (int64_t) (cs.dec_factor * (double) us);
        });
    }

    // Admissible lower bound on the cost from the state (d, ws_used): each part of it at most what any plan from there
    // has.
    auto lower_bound = [&](const std::vector<int32_t> & d, bool ws_used) -> server_prefill_cost {
        int32_t rs = 0;
        int64_t rem_sum = 0;
        int32_t rem_max = 0;
        int64_t dec_lb = 0;
        int64_t dec_real_lb = 0;

        for (int i = 0; i < K; ++i) {
            const int32_t r = phase_end[i] - d[i];
            if (r > 0) {
                ++rs;
                rem_sum += r;
                rem_max = std::max(rem_max, r);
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
            (rem_sum + max_rows_any - 1) / max_rows_any,
            (rem_max + max_rows_1 - 1) / max_rows_1);

        if (enc_lb < 2) {
            // is one pass enough? not if a chunk has to run alone, or if the rows do not fit (those of a DEC pass: assumed)
            bool one_pass = true;
            std::vector<int> rem_pass;
            for (int i = 0; i < K; ++i) {
                if (d[i] >= phase_end[i]) {
                    continue;
                }
                rem_pass.push_back(i);
                for (const auto & sp : views[i].media_spans) {
                    if (!sp.mixable && sp.start < phase_end[i] && sp.start + sp.len > d[i]) {
                        one_pass = one_pass && rs == 1 && sp.start == d[i] && sp.len == phase_end[i] - d[i];
                    }
                }
            }
            const int64_t rows = (int64_t) rs * rem_max;
            if (!one_pass || (rows > oracle.costs.tier_rows && rows > ph.room(d, rem_pass).most())) {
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
        const int64_t n_long = (long_rows + max_rows_any - 1) / max_rows_any;

        // without a row limit for DEC every pass, and every chunk of the second part, is a STREAM pass
        const auto & cs = oracle.costs;
        server_prefill_pass_cost ps = cs.price[SERVER_PREFILL_PASS_STREAM];
        for (int n = 0; n < 3 && cs.ring && oracle.model.tight_ws; ++n) {
            // (the memory of the weights can leave room for uploads ahead at any size)
            ps.fixed_us = std::min(ps.fixed_us, cs.price_ahead[n].fixed_us);
            ps.row_us   = std::min(ps.row_us,   cs.price_ahead[n].row_us);
        }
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
            int64_t us = enc_cover.at(rem_sum) + dec_cover.at(dec_real_lb);
            for (int i = 0; i < K; ++i) {
                us += enc_cells.at(views[i].cells_at(d[i]), views[i].cells_at(phase_end[i]));
            }
            lb.est_us = std::max(lb.est_us, us);
        }
        return lb;
    };

    bool found_astar = false;
    server_prefill_cost best_end_cost = greedy.cost;

    std::vector<phase_node> nodes;
    std::unordered_map<phase_state, int32_t, phase_state_hash> node_of;

    using item = std::pair<server_prefill_cost, int32_t>;
    const auto cmp = [](const item & a, const item & b) { return b.first < a.first; };
    std::priority_queue<item, std::vector<item>, decltype(cmp)> pq(cmp);
    const auto push = [&](int32_t id) {
        server_prefill_cost order = nodes[id].f;
        order.est_us = nodes[id].g.est_us + (int64_t) (BOUND_WEIGHT * (double) (nodes[id].f.est_us - nodes[id].g.est_us));
        pq.push({ order, id });
    };

    // a pass from the state of node from to nst at cost ng: a new state, or a better way to one seen
    auto relax = [&](int32_t from, phase_state && nst, const server_prefill_cost & ng, const pass_price & price) {
        server_prefill_cost nf = ng;
        nf += lower_bound(nst.done, nst.ws_used);
        if (!(nf < best_end_cost)) {
            return;
        }
        auto it_n = node_of.find(nst);
        if (it_n != node_of.end()) {
            phase_node & n = nodes[it_n->second];
            if (ng < n.g) {
                n.g      = ng;
                n.parent = from;
                n.price  = price;
                n.f      = nf;
                push(it_n->second);
            }
            return;
        }
        const int32_t id = (int32_t) nodes.size();
        node_of.emplace(nst, id);
        nodes.push_back({ std::move(nst), ng, from, price, nf });
        push(id);
    };

    nodes.push_back({ init, {}, -1, {}, lower_bound(init.done, init.ws_used) });
    node_of.emplace(init, 0);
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
        server_prefill_plan gp = greedy_passes(ph, nodes[id].st, nodes[id].g);
        if (gp.cost < best_end_cost) {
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
        const phase_state st = nodes[cur_id].st;
        const server_prefill_cost cur_g = nodes[cur_id].g;
        if (!(nodes[cur_id].f < best_end_cost)) {
            continue;
        }
        if (ph.is_done(st.done)) {
            if (cur_g < best_end_cost) {
                found_astar = true;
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
        for (int i = 0; i < K; ++i) {
            if (st.done[i] < phase_end[i]) {
                rem_ids.push_back(i);
            }
        }
        const int32_t rs    = (int32_t) rem_ids.size();
        const int32_t S_all = ph.room(st.done, rem_ids).most() / rs;

        const auto subs = generate_subsets(st.done, S_all);
        for (const auto & sub : subs) {
            const int ks = (int) sub.size();
            const pass_room room = ph.room(st.done, sub);
            const int32_t   rows = room.most();
            if (rows == 0) {
                continue;
            }
            const int32_t share = rows / ks;
            const auto try_pass = [&](const std::vector<int32_t> & adv) {
                oracle.n_tries++;
                phase_state         nst = st;
                server_prefill_cost ng  = cur_g;
                const pass_price price = ph.run(nst, ng, sub, adv, room);
                relax(cur_id, std::move(nst), ng, price);
            };
            if (ks == 1) {
                const auto * sp = views[sub[0]].span_at(st.done[sub[0]]);
                if (sp && !sp->mixable) {
                    if (st.done[sub[0]] + sp->len <= phase_end[sub[0]]) {
                        try_pass({ sp->len });
                    }
                    continue;
                }
            }

            // Compute max advance per slot in subset bounded by phase_end and media chunks.
            int32_t max_adv = 0;
            int32_t min_adv = std::numeric_limits<int32_t>::max();
            int32_t min_hold_adv = std::numeric_limits<int32_t>::max(); // all but the tail that a slot can hold back
            for (int idx : sub) {
                const int32_t rem = phase_end[idx] - st.done[idx];
                const int32_t adv = views[idx].clamp_advance(st.done[idx], rem);
                max_adv = std::max(max_adv, adv);
                min_adv = std::min(min_adv, adv);
                int32_t hold_adv = adv;
                if (two_parts && phase_end[idx] == views[idx].work_len()) {
                    const int32_t h = slot_hold_tokens(views[idx], phase_end[idx]);
                    hold_adv = rem > h ? views[idx].clamp_advance(st.done[idx], rem - h) : 0;
                }
                min_hold_adv = std::min(min_hold_adv, hold_adv);
            }
            if (min_adv <= 0) {
                continue;
            }

            // Candidate per-slot limit choices: full share, finish/hold equalized shares, and leveling.
            std::vector<int32_t> limits;
            const auto add_limit = [&](int32_t lim) {
                if (lim > 0 && lim <= share) {
                    limits.push_back(lim);
                }
            };
            add_limit(share);
            add_limit(min_adv);
            // the remainder of the longest first, whole shares after it (a small pass runs while the GPU tier is there)
            add_limit(max_adv % share);
            // what fits beside the weights, what leaves the memory for the uploads ahead, and the remainder of such passes first
            for (const int32_t n : room.steps()) {
                if (n / ks > 0 && n < rows) {
                    add_limit(n / ks);
                    add_limit(max_adv % (n / ks));
                }
            }
            // as much as a DEC pass takes, the rest after it
            for (int32_t n : { oracle.costs.tier_rows, oracle.costs.cpu_rows }) {
                add_limit(n / ks < max_adv ? n / ks : 0);
            }
            add_limit(two_parts ? min_hold_adv : 0);
            if (ks < rs && S_all > 0) {
                int32_t max_other_rem = 0;
                for (int idx : rem_ids) {
                    if (!std::binary_search(sub.begin(), sub.end(), idx)) {
                        max_other_rem = std::max(max_other_rem, phase_end[idx] - st.done[idx]);
                    }
                }
                for (int32_t tgt : { std::min(S_all, max_other_rem), S_all }) {
                    int32_t lev_lim = 0;
                    for (int idx : sub) {
                        lev_lim = std::max(lev_lim, (phase_end[idx] - st.done[idx]) - tgt);
                    }
                    add_limit(tgt > 0 ? lev_lim : 0);
                }
            }
            std::sort(limits.begin(), limits.end());
            limits.erase(std::unique(limits.begin(), limits.end()), limits.end());

            // the tokens of each slot of the subset with at most lim of them. hold: without the tails that they can hold
            // back. empty: a slot has none
            const auto advances = [&](int32_t lim, bool hold) {
                std::vector<int32_t> adv;
                for (int idx : sub) {
                    int32_t rem = phase_end[idx] - st.done[idx];
                    if (!views[idx].can_split && (hold || rem > lim)) {
                        return std::vector<int32_t> {};
                    }
                    if (hold && phase_end[idx] == views[idx].work_len()) {
                        rem -= std::min(rem, slot_hold_tokens(views[idx], phase_end[idx]));
                    }
                    const int32_t t = ks == 1 && rem > 0 ? views[idx].clamp_advance_solo(st.done[idx], std::min(rem, lim)) :
                        views[idx].clamp_advance(st.done[idx], std::min(rem, lim));
                    if (t <= 0) {
                        return std::vector<int32_t> {};
                    }
                    adv.push_back(t);
                }
                return adv;
            };
            std::vector<std::vector<int32_t>> seen_adv;
            const auto try_new = [&](std::vector<int32_t> adv) {
                if (!adv.empty() && std::find(seen_adv.begin(), seen_adv.end(), adv) == seen_adv.end()) {
                    try_pass(adv);
                    seen_adv.push_back(std::move(adv));
                }
            };
            for (int32_t lim : limits) {
                // Mode F: allow slots in subset to finish up to phase_end.
                const std::vector<int32_t> adv = advances(lim, false);
                if (adv.empty()) {
                    continue;
                }
                try_new(adv);
                // Mode H: if that ended a prompt but not all of them, also hold back the tails, so that the final pass stays
                // synchronized and the second parts run together
                bool any_end  = false;
                bool all_done = ks == rs;
                for (int j = 0; j < ks; ++j) {
                    const int32_t done = st.done[sub[j]] + adv[j];
                    any_end  = any_end || done == views[sub[j]].work_len();
                    all_done = all_done && done >= phase_end[sub[j]];
                }
                if (two_parts && any_end && !all_done) {
                    try_new(advances(lim, true));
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
        return greedy;
    }

    const int32_t end_id = tail_id >= 0 ? tail_id : best_end_id;
    server_prefill_plan res;
    res.cost    = best_end_cost;
    res.ws_used = tail_id >= 0 ? tail.ws_used : nodes[end_id].st.ws_used;
    res.steps   = node_steps(ph, nodes, end_id);
    for (auto & s : tail.steps) {
        res.steps.push_back(std::move(s));
    }
    return res;
}

// the prompt workspace in place before a pass: its slots and its ubatch, 0: none known
struct pass_res {
    int32_t k  = 0;
    int32_t ub = 0;
};

// Compute a single optimal phase plan moving active slots from start_w[i] to goal_w[i], choosing freely when to finish slots
// together vs hold back the tails of a model in two parts.
static server_prefill_plan solve_phase_search(
        const std::vector<slot_work_view> & views,
        const std::vector<int32_t>        & start_w,
        const std::vector<int32_t>        & goal_w,
        const std::vector<int32_t>        & flushed_base_w,
        cached_oracle                     & oracle,
        bool                                ws_before,
        pass_res                            res_before) {
    const phase       ph   = { views, goal_w, flushed_base_w, oracle, (int) views.size() };
    const phase_state init = { start_w, res_before.k, res_before.ub, ws_before };

    std::vector<int> work; // the slots that have some
    for (int i = 0; i < ph.K; ++i) {
        if (goal_w[i] > start_w[i]) {
            work.push_back(i);
        }
    }
    if (work.empty()) {
        server_prefill_plan empty;
        empty.ws_used = ws_before;
        return empty;
    }
    if (work.size() == 1 && !oracle.greedy_only) {
        server_prefill_plan solo = solve_solo(ph, init, work[0]);
        if (!solo.steps.empty()) {
            return solo;
        }
    }
    const server_prefill_plan greedy = greedy_passes(ph, init, {});
    return work.size() == 1 || oracle.greedy_only ? greedy : solve_search(ph, init, greedy);
}

// a phase: solved once per solve
static server_prefill_plan solve_phase_optimal(
        const std::vector<slot_work_view> & views,
        const std::vector<int32_t>        & start_w,
        const std::vector<int32_t>        & goal_w,
        const std::vector<int32_t>        & flushed_base_w,
        cached_oracle                     & oracle,
        bool                                ws_before,
        pass_res                            res_before) {
    std::vector<int64_t> key = { (int64_t) views.size(), ws_before, res_before.k, res_before.ub };
    for (size_t i = 0; i < views.size(); ++i) {
        const auto & v = views[i];
        key.insert(key.end(), { v.slot_idx, v.cached_tokens, v.swa_replay_len, v.total_tokens, v.can_split, v.has_media,
                (int64_t) v.media_spans.size(), start_w[i], goal_w[i], flushed_base_w[i] });
        for (const auto & sp : v.media_spans) {
            key.insert(key.end(), { sp.start, sp.len, sp.mixable });
        }
    }
    auto it = oracle.phases.find(key);
    if (it != oracle.phases.end()) {
        return it->second;
    }
    server_prefill_plan plan = solve_phase_search(views, start_w, goal_w, flushed_base_w, oracle, ws_before, res_before);
    oracle.phases.emplace(std::move(key), plan);
    return plan;
}

// append src to dst. src was solved after dst: its ws_used includes that of dst
static void append_plan(server_prefill_plan & dst, const server_prefill_plan & src) {
    dst.steps.insert(dst.steps.end(), src.steps.begin(), src.steps.end());
    dst.cost += src.cost;
    dst.used_dedup = dst.used_dedup || src.used_dedup;
    dst.ws_used  = dst.ws_used || src.ws_used;
}

// the checkpoint step of the slots ck_ids at end_w after plan: a model in two parts runs the second one for it. The passes after
// it are solved on their own and count their reservation again ({}): also after a checkpoint of a recurrent model, which
// leaves the workspace in place, since the cheapest passes before it would depend on the reservation they leave
static void append_ckpt(server_prefill_plan & plan, const std::vector<slot_work_view> & views, const std::vector<int> & ck_ids,
        const std::vector<int32_t> & flushed_at, const std::vector<int32_t> & end_w, cached_oracle & oracle) {
    std::vector<int32_t> due(views.size(), 0);
    server_prefill_step st;
    st.type = SERVER_PREFILL_STEP_CKPT;
    for (int idx : ck_ids) {
        st.slot_idxs.push_back(views[idx].slot_idx);
        if (oracle.model.two_parts) {
            due[idx] = std::max<int32_t>(0, end_w[idx] - flushed_at[idx]);
        }
        st.n_tokens_per.push_back(oracle.model.tail_rows > 0 ? std::min(due[idx], oracle.model.tail_rows) : due[idx]);
    }
    const server_prefill_cost c = second_part_cost(views, end_w, due, oracle, plan.ws_used);
    st.dec_us = c.est_us;
    bool fits_ready = oracle.costs.priced && oracle.costs.dec_factor > 0.0;
    for (int k = 0; k < SERVER_PREFILL_PASS_KINDS; ++k) {
        fits_ready = fits_ready && (c.n_passes[k] == 0 || oracle.costs.ready[k]);
    }
    st.dec_fit_us = fits_ready ? (int64_t) ((double) c.est_us / oracle.costs.dec_factor) : 0;
    plan.steps.push_back(std::move(st));
    plan.cost += c;
}

// the passes that take the slots from start_w to goal_w, through the checkpoints on their way: next[i] is the next one of slot i
static server_prefill_plan solve_prompts(
        const std::vector<slot_work_view> & views,
        const std::vector<int32_t>        & start_w,
        const std::vector<int32_t>        & goal_w,
        const std::vector<int32_t>        & flushed_w,
        const std::vector<size_t>         & next,
        cached_oracle                     & oracle,
        bool                                ws_before,
        pass_res                            res_before) {
    const int K = (int) views.size();
    std::vector<int>     due;     // the slots with a checkpoint on their way
    std::vector<int>     due_now; // those that are there
    std::vector<int32_t> ckpt_w = start_w;
    for (int i = 0; i < K; ++i) {
        const auto & at = views[i].ckpt_w;
        if (next[i] < at.size() && at[next[i]] <= goal_w[i]) {
            ckpt_w[i] = at[next[i]];
            due.push_back(i);
            if (ckpt_w[i] <= start_w[i]) {
                due_now.push_back(i);
            }
        }
    }
    if (due.empty()) {
        return solve_phase_optimal(views, start_w, goal_w, flushed_w, oracle, ws_before, res_before);
    }

    // plan, then one checkpoint step of the slots ids at end_w, then the rest
    const auto through_ckpt = [&](server_prefill_plan plan, const std::vector<int> & ids, const std::vector<int32_t> & end_w) {
        append_ckpt(plan, views, ids, flushed_w, end_w, oracle);
        std::vector<int32_t> flushed = flushed_w;
        std::vector<size_t>  after   = next;
        for (int i : ids) {
            flushed[i] = end_w[i];
            after[i]++;
        }
        append_plan(plan, solve_prompts(views, end_w, goal_w, flushed, after, oracle, plan.ws_used, {}));
        return plan;
    };

    // the slots with a checkpoint go there, the others wait
    server_prefill_plan best = through_ckpt(solve_phase_optimal(views, start_w, ckpt_w, flushed_w, oracle, ws_before, res_before), due, ckpt_w);
    const auto consider = [&](server_prefill_plan plan) {
        if (plan.cost < best.cost) {
            best = std::move(plan);
        }
    };
    // some are there already: their checkpoint first, then they go on together with the others
    if (!due_now.empty() && due_now.size() < due.size()) {
        server_prefill_plan now;
        now.ws_used = ws_before;
        consider(through_ckpt(std::move(now), due_now, start_w));
    }
    // the others come along, almost to their ends
    if ((int) due.size() < K) {
        std::vector<int32_t> joint_w = ckpt_w;
        for (int i = 0; i < K; ++i) {
            if (std::find(due.begin(), due.end(), i) == due.end()) {
                const int32_t hold = goal_w[i] == views[i].work_len() ? slot_hold_tokens(views[i], goal_w[i]) : 0;
                joint_w[i] = std::max(start_w[i], goal_w[i] - hold);
            }
        }
        consider(through_ckpt(solve_phase_optimal(views, start_w, joint_w, flushed_w, oracle, ws_before, res_before), due, joint_w));
    }
    return best;
}

// the slots from where they are to the end, or so many tokens of their work (goal_w)
static server_prefill_plan solve_slots(
        const std::vector<server_prefill_slot_desc> & slots,
        const std::vector<int32_t>                  & deferred,
        const std::vector<int32_t>                  * goal_w,
        cached_oracle                               & oracle,
        bool                                          ws_before,
        pass_res                                      res_before) {
    std::vector<slot_work_view> views;
    std::vector<int32_t> full_w;
    std::vector<int32_t> flushed_w;
    for (size_t i = 0; i < slots.size(); ++i) {
        views.push_back(make_view(slots[i]));
        full_w.push_back(views[i].work_len());
        flushed_w.push_back(-deferred[i]);
    }
    return solve_prompts(views, std::vector<int32_t>(slots.size(), 0), goal_w ? *goal_w : full_w, flushed_w,
            std::vector<size_t>(slots.size(), 0), oracle, ws_before, res_before);
}

} // namespace

static server_prefill_plan solve_input(const server_prefill_plan_input & input, cached_oracle & oracle) {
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
    best_plan = solve_slots(input.slots, init_deferred, nullptr, oracle, false, res_in);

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
                for (const int32_t n : input.slots[i].ckpts) {
                    if (n > 0 && n <= lcp) {
                        cand_cuts.push_back(n);
                    }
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
                    // Pick leader with largest cached_tokens (then the fewest checkpoints to make, then lowest slot_idx).
                    std::sort(cl.begin(), cl.end(), [&](int a, int b) {
                        if (input.slots[a].cached_tokens != input.slots[b].cached_tokens) {
                            return input.slots[a].cached_tokens > input.slots[b].cached_tokens;
                        }
                        if (input.slots[a].ckpts.size() != input.slots[b].ckpts.size()) {
                            return input.slots[a].ckpts.size() < input.slots[b].ckpts.size();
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

        // Phase 1: run leaders that still need [cached_tokens .. L_cut) together, with their checkpoints up to there (preserving real
        // total_tokens so L_cut < total_tokens stays ENC_ONLY without premature tail output).
        std::vector<server_prefill_slot_desc> leader_descs;
        std::vector<int32_t> leader_deferred;
        std::vector<int32_t> leader_goal_w;
        std::vector<int32_t> cluster_deferred; // of each leader at L_cut
        for (const auto & cl : clusters) {
            const auto &  origin   = input.slots[cl[0]];
            const int32_t deferred = init_deferred[cl[0]];
            const int32_t goal_w   = L_cut - origin.cached_tokens;
            int32_t last_ckpt = -deferred;
            bool    has_ckpt  = false;
            for (const int32_t w : make_view(origin).ckpt_w) {
                if (w <= goal_w) {
                    last_ckpt = w;
                    has_ckpt  = true;
                }
            }
            cluster_deferred.push_back(goal_w - last_ckpt);
            if (goal_w > 0 || has_ckpt) {
                leader_descs.push_back(origin);
                leader_deferred.push_back(deferred);
                leader_goal_w.push_back(goal_w);
            }
        }

        server_prefill_plan plan_d;
        if (!leader_descs.empty()) {
            plan_d = solve_slots(leader_descs, leader_deferred, &leader_goal_w, oracle, false, res_in);
        }
        plan_d.used_dedup = true;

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
                post_slots[pos_in_cl]    = slot_after(post_slots[pos_in_cl], L_cut); // (the copy brings the checkpoints of the leader)
                post_deferred[pos_in_cl] = cluster_deferred[c];
            }
        }

        auto suffix_plan = solve_slots(post_slots, post_deferred, nullptr, oracle, plan_d.ws_used, plan_d.steps.empty() ? res_in : pass_res{});
        append_plan(plan_d, suffix_plan);

        if (plan_d.cost < best_plan.cost) {
            best_plan = std::move(plan_d);
        }
    }

    return solved();
}

// what is left of the plan before (input.rest) as a plan from the state of the input. no steps if it is none
static server_prefill_plan solve_rest(const server_prefill_plan_input & input, cached_oracle & oracle) {
    const int K = (int) input.slots.size();
    std::vector<server_prefill_slot_desc> slots = input.slots;
    std::vector<slot_work_view> views(K);
    std::vector<int32_t> done(K);
    std::vector<int32_t> flushed(K);
    std::vector<size_t>  next(K);
    std::vector<int>     pos(K, -1); // by slot_idx
    const auto start = [&](int i, int32_t deferred) {
        views[i]   = make_view(slots[i]);
        done[i]    = 0;
        flushed[i] = -deferred;
        next[i]    = 0;
    };
    for (int i = 0; i < K; ++i) {
        pos.at(slots[i].slot_idx) = i;
        start(i, std::max(0, slots[i].deferred_tokens));
    }

    server_prefill_plan plan;
    pass_res res = { input.res_seqs, input.res_ubatch };
    for (size_t j = 0; j < input.rest.size(); ++j) {
        const auto & st = input.rest[j];
        std::vector<int> ids;
        for (const int32_t idx : st.slot_idxs) {
            ids.push_back(pos.at(idx));
        }
        if (st.type == SERVER_PREFILL_STEP_DEDUP_COPY) {
            const int     src      = pos.at(st.src_slot_idx);
            const int32_t deferred = done[src] - flushed[src];
            const auto takes = [&](int i) {
                return slots[i].swa_replay_len == 0 && slots[i].cached_tokens + done[i] < st.copy_tokens && st.copy_tokens < slots[i].total_tokens &&
                    input.shared_prefix.size() == (size_t) K && input.shared_prefix[src][i] >= st.copy_tokens;
            };
            if (slots[src].swa_replay_len != 0 || slots[src].cached_tokens + done[src] != st.copy_tokens || !std::all_of(ids.begin(), ids.end(), takes)) {
                return {};
            }
            plan.steps.push_back(st);
            plan.used_dedup = true;
            ids.push_back(src);
            for (int i : ids) {
                slots[i] = slot_after(slots[i], st.copy_tokens);
                start(i, deferred);
            }
            res = {};
            continue;
        }
        if (st.type == SERVER_PREFILL_STEP_CKPT) {
            // (a recurrent model makes the last one with the pass after it: not due any more then)
            ids.erase(std::remove_if(ids.begin(), ids.end(), [&](int i) {
                return next[i] == views[i].ckpt_w.size() || views[i].ckpt_w[next[i]] != done[i];
            }), ids.end());
            if (!ids.empty()) {
                append_ckpt(plan, views, ids, flushed, done, oracle);
                for (int i : ids) {
                    flushed[i] = done[i];
                    next[i]++;
                }
                res = {};
            }
            continue;
        }
        // where the slots are at the next checkpoint or copy, as the plan was made
        std::vector<int32_t> goal_w = done;
        for (size_t z = j; z < input.rest.size() && input.rest[z].type == SERVER_PREFILL_STEP_BATCH; ++z) {
            for (size_t x = 0; x < input.rest[z].slot_idxs.size(); ++x) {
                goal_w[pos.at(input.rest[z].slot_idxs[x])] += input.rest[z].n_tokens_per[x];
            }
        }
        const phase ph = { views, goal_w, flushed, oracle, K };
        const int32_t k      = (int32_t) ids.size();
        const pass_room room = ph.room(done, ids);
        const int32_t n_rows = room.most();
        for (int x = 0; x < k; ++x) {
            const auto &  v  = views[ids[x]];
            const int32_t w  = done[ids[x]];
            const int32_t n  = st.n_tokens_per[x];
            const auto *  sp = v.span_at(w);
            const bool    alone = k == 1 && sp && sp->len == n; // a picture
            if (n <= 0 || goal_w[ids[x]] > v.work_len() || n != (k == 1 ? v.clamp_advance_solo(w, n) : v.clamp_advance(w, n)) ||
                    (k > 1 && sp && !sp->mixable) || st.fits != (n_rows > 0) || (st.fits && !alone && (int64_t) k*n > n_rows)) {
                return {};
            }
        }
        phase_state ps = { done, res.k, res.ub, plan.ws_used };
        const pass_price price = ph.run(ps, plan.cost, ids, st.n_tokens_per, room);
        done         = ps.done;
        res          = { ps.res_k, ps.res_ub };
        plan.ws_used = ps.ws_used;
        plan.steps.push_back(ph.step(ids, st.n_tokens_per, done, price));
    }
    for (int i = 0; i < K; ++i) {
        if (done[i] != views[i].work_len() || next[i] != views[i].ckpt_w.size()) {
            return {};
        }
    }
    return plan;
}

// another plan is worth it: at least 1 % faster (the prices move a little with every pass), or fewer passes when nothing is priced
static bool clearly_cheaper(const server_prefill_cost & a, const server_prefill_cost & b) {
    if (a.n_unfit == b.n_unfit && a.est_us > 0 && b.est_us > 0) {
        return a.est_us < b.est_us - b.est_us/100;
    }
    return a < b;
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
    oracle.fn          = oracle_fn;
    oracle.model       = input.model;
    oracle.costs       = input.costs;
    oracle.n_batch_max = n_batch_max;
    oracle.base.resize(input.slots.size());
    for (const auto & s : input.slots) {
        oracle.base.at(s.slot_idx).n_cells = s.cached_tokens;
    }

    server_prefill_plan plan = solve_input(input, oracle);
    if (!input.rest.empty()) {
        server_prefill_plan rest = solve_rest(input, oracle);
        if (!rest.steps.empty() && !clearly_cheaper(plan.cost, rest.cost)) {
            rest.kept     = true;
            rest.n_states = plan.n_states;
            rest.n_tries  = plan.n_tries;
            plan = std::move(rest);
        }
    }
    if (input.with_greedy) {
        oracle.greedy_only = true;
        oracle.phases.clear();
        server_prefill_plan greedy = solve_input(input, oracle);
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

std::vector<int64_t> server_prefill_ubatches(const std::vector<int32_t> & n_tokens, int32_t share, bool pads) {
    std::vector<int64_t> res;
    std::vector<int32_t> ends = n_tokens;
    std::sort(ends.begin(), ends.end());
    if (pads && !ends.empty()) {
        ends.assign(ends.size(), ends.back());
    }
    int32_t done = 0;
    for (size_t i = 0; i < ends.size(); ++i) {
        // (the prompts that still have tokens)
        while (done < ends[i]) {
            const int32_t n = std::min(share, ends[i] - done);
            res.push_back((int64_t) (ends.size() - i)*n);
            done += n;
        }
    }
    return res;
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
static void curve_from_knots(server_prefill_fit & f, std::vector<std::array<int64_t, 2>> knots);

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
    if (knots.size() >= 2) {
        curve_from_knots(f, std::move(knots));
    }
    return f;
}

// the curve of f through the knots
static void curve_from_knots(server_prefill_fit & f, std::vector<std::array<int64_t, 2>> knots) {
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
}

// a curve below split and another one from split on, each from its own samples. one curve while a side is not ready
static server_prefill_fit curve_samples_split(const std::vector<server_prefill_sample> & samples, int64_t split) {
    server_prefill_fit f = server_prefill_curve_samples(samples);
    std::vector<server_prefill_sample> side[2];
    for (const auto & s : samples) {
        side[s.rows >= split].push_back(s);
    }
    const server_prefill_fit lo = server_prefill_curve_samples(side[0]);
    const server_prefill_fit hi = server_prefill_curve_samples(side[1]);
    if (split < 3 || !lo.ready || !hi.ready) {
        return f;
    }
    std::vector<std::array<int64_t, 2>> knots;
    for (const auto & k : lo.cost.knots) {
        if (k[0] < split - 1) {
            knots.push_back(k);
        }
    }
    if (knots.empty()) {
        knots.push_back({ 1, lo.cost.at(1) });
    }
    knots.push_back({ split - 1, lo.cost.at(split - 1) });
    knots.push_back({ split,     hi.cost.at(split) });
    for (const auto & k : hi.cost.knots) {
        if (k[0] > split) {
            knots.push_back(k);
        }
    }
    if (knots.back()[0] == split) {
        knots.push_back({ 2*split, hi.cost.at(2*split) });
    }
    curve_from_knots(f, std::move(knots));
    return f;
}

// one curve from several: part i holds up to its last row, the last one from there on
static server_prefill_fit curves_join(const std::vector<std::pair<int64_t, server_prefill_fit>> & parts) {
    server_prefill_fit f = parts.back().second;
    std::vector<std::array<int64_t, 2>> knots;
    int64_t from = 1;
    for (size_t i = 0; i < parts.size(); ++i) {
        const auto & cost = parts[i].second.cost;
        const bool   last = i + 1 == parts.size() || parts[i].first >= INT32_MAX;
        const int64_t to  = last ? std::max(2*from, cost.knots.empty() ? 0 : cost.knots.back()[0]) : parts[i].first;
        if (to < from) {
            continue;
        }
        knots.push_back({ from, cost.at(from) });
        for (const auto & k : cost.knots) {
            if (k[0] > from && k[0] < to) {
                knots.push_back(k);
            }
        }
        if (to > from) {
            knots.push_back({ to, cost.at(to) });
        }
        if (last) {
            break;
        }
        from = to + 1;
    }
    curve_from_knots(f, std::move(knots));
    return f;
}

// the samples kept: the last 8 passes of a kind in each size class (rows 1, 2-3, 4-7, ...: the many short passes of a
// chat do not push out the few long ones the curve needs), the last 16 reservations, decoder flushes and gaps
static const size_t PASS_PER_SIZE   = 8;
static const size_t PASS_SAMPLES    = 512*PASS_PER_SIZE; // the most a file may hold
static const size_t RESERVE_SAMPLES = 16;
static const size_t DECODER_SAMPLES = 16;
static const size_t GAP_SAMPLES     = 16;
static const size_t RING_SAMPLES    = 16;

// (the class of the rows, the one of the tier: none, then steps of 2 GiB, so that the passes with the usual tier do not
// push out the few with another one, and the expert tensors uploaded ahead)
static std::array<int64_t, 3> size_class(const server_prefill_sample & s) {
    int c = 0;
    for (int64_t rows = s.rows; rows > 1; rows >>= 1) {
        ++c;
    }
    return { c, (s.tier_mib + 2047) / 2048, s.ahead };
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

// least squares by the normal equations. rows: n values and y. a small weight on every x keeps them solvable
static std::vector<double> least_squares(const std::vector<std::vector<double>> & rows, size_t n) {
    std::vector<std::vector<double>> a(n, std::vector<double>(n + 1, 0.0));
    for (const auto & r : rows) {
        for (size_t i = 0; i < n; ++i) {
            for (size_t j = 0; r[i] != 0.0 && j <= n; ++j) {
                a[i][j] += r[i]*r[j];
            }
        }
    }
    for (size_t k = 0; k < n; ++k) {
        for (size_t i = k + 1; i < n; ++i) {
            const double f = a[i][k]/a[k][k];
            for (size_t j = k; j <= n; ++j) {
                a[i][j] -= f*a[k][j];
            }
        }
    }
    std::vector<double> x(n, 0.0);
    for (size_t k = n; k-- > 0; ) {
        double v = a[k][n];
        for (size_t j = k + 1; j < n; ++j) {
            v -= a[k][j]*x[j];
        }
        x[k] = v/a[k][k];
    }
    return x;
}

void server_prefill_timing::fit_cells() {
    const auto & v = passes[SERVER_PREFILL_PASS_STREAM];
    cells.us.clear();
    int     n_pairs   = 0;
    int64_t rows_min  = INT64_MAX, rows_max = 1, cells_max = 0;
    for (size_t i = 0; i < v.size(); ++i) {
        rows_min  = std::min(rows_min,  v[i].rows);
        rows_max  = std::max(rows_max,  v[i].rows);
        cells_max = std::max(cells_max, v[i].cells);
        for (size_t j = i + 1; j < v.size(); ++j) {
            const auto [c0, c1] = std::minmax(v[i].cells, v[j].cells);
            n_pairs += 2*std::max(v[i].rows, v[j].rows) <= 3*std::min(v[i].rows, v[j].rows) && c0 > 0 && c1 >= c0 + std::max<int64_t>(4096, c0/2);
        }
    }
    if (n_pairs < 3) {
        return;
    }
    // seconds of a pass = a curve of its rows (straight between powers of 2) + a line of its rows for each number of tensors uploaded ahead +
    // rows x cells x the value of the range of its cells. relative errors, large ones count less (they are outliers)
    std::vector<int64_t> at = { rows_min };
    while (2*at.back() < rows_max) {
        at.push_back(2*at.back());
    }
    at.push_back(std::max(rows_max, rows_min + 1));
    const size_t n_at    = at.size();
    const size_t n_range = server_prefill_cells_cost::range_of(cells_max) + 1;
    const size_t n       = n_at + 4 + n_range;
    std::vector<char> seen(n_range, 0);
    std::vector<std::vector<double>> a;
    for (const auto & s : v) {
        std::vector<double> r(n + 1, 0.0);
        size_t i = 0;
        while (i + 2 < n_at && s.rows > at[i + 1]) {
            i++;
        }
        const double t = (double) (s.rows - at[i])/(double) (at[i + 1] - at[i]);
        r[i]     = 1.0 - t;
        r[i + 1] = t;
        if (s.ahead > 0) {
            r[n_at + 2*(s.ahead - 1)]     = 1.0;
            r[n_at + 2*(s.ahead - 1) + 1] = (double) s.rows/1e4;
        }
        const size_t range = server_prefill_cells_cost::range_of(s.cells);
        r[n_at + 4 + range] = (double) (s.rows*s.cells)/1e8;
        seen[range] = 1;
        r[n] = (double) s.us/1e6;
        for (double & x : r) {
            x /= std::max(1e-3, (double) s.us/1e6);
        }
        a.push_back(std::move(r));
    }
    std::vector<std::vector<double>> rest; // a little weight against values without passes: near 0, those of the ranges near each other
    for (size_t i = 0; i < n; ++i) {
        std::vector<double> r(n + 1, 0.0);
        r[i] = 1e-3;
        rest.push_back(r);
        if (i >= n_at + 4 && i + 1 < n) {
            r[i]     =  0.02;
            r[i + 1] = -0.02;
            rest.push_back(r);
        }
    }
    std::vector<double> x;
    std::vector<double> w(a.size(), 1.0);
    for (int iter = 0; iter < 8; ++iter) {
        auto rows = rest;
        for (size_t i = 0; i < a.size(); ++i) {
            rows.push_back(a[i]);
            for (double & y : rows.back()) {
                y *= std::sqrt(w[i]);
            }
        }
        // more rows never take less time: in the passes of one long prompt the rows fall while the cells grow, a curve that may fall gives
        // the time of the one to the other
        std::vector<char> flat(n_at, 0);
        for (bool again = true; again; ) {
            x     = least_squares(rows, n);
            again = false;
            for (size_t i = 0; i + 1 < n_at; ++i) {
                if (!flat[i] && x[i + 1] < x[i]) {
                    std::vector<double> r(n + 1, 0.0);
                    r[i]     = -10.0;
                    r[i + 1] =  10.0;
                    rows.push_back(std::move(r));
                    flat[i] = 1;
                    again   = true;
                }
            }
        }
        for (size_t i = 0; i < a.size(); ++i) {
            const double e = std::inner_product(x.begin(), x.end(), a[i].begin(), 0.0) - a[i][n];
            w[i] = 0.01/std::max(0.01, std::fabs(e));
        }
    }
    for (size_t i = 0; i < n_range; ++i) {
        cells.us.push_back(std::max(0.0, x[n_at + 4 + i]/1e2)); // (us per row and cell)
    }
    for (size_t i = n_range - 1; i-- > 0; ) {
        cells.us[i] = seen[i] ? cells.us[i] : cells.us[i + 1];
    }
}

server_prefill_sample server_prefill_timing::without_cells(server_prefill_sample s) const {
    s.us = std::max<int64_t>(s.us/4, s.us - (int64_t) (cells.per_row(s.cells)*(double) s.rows));
    return s;
}

void server_prefill_timing::add_pass(server_prefill_pass_kind kind, int64_t rows, int64_t us, int64_t tier_mib, int64_t ahead, int64_t cells, int64_t ring_us) {
    push_pass(passes[kind], { rows, us, tier_mib, ahead, cells, ring_us });
    fit_cells();
    dirty = true;
}

void server_prefill_timing::add_gap(int64_t us) {
    push_last(gaps_us, std::max<int64_t>(0, us), GAP_SAMPLES);
    dirty = true;
}

void server_prefill_timing::add_ring_switch(int64_t us) {
    push_last(ring_switches_us, std::max<int64_t>(0, us), RING_SAMPLES);
    dirty = true;
}

int64_t server_prefill_timing::ring_us() const {
    const auto median = [](const std::vector<int64_t> & v) {
        return v.empty() ? 0 : (int64_t) median_of(std::vector<double>(v.begin(), v.end()));
    };
    std::vector<int64_t> waits;
    for (const auto & s : passes[SERVER_PREFILL_PASS_STREAM]) {
        if (s.ring_us > 0) {
            waits.push_back(s.ring_us);
        }
    }
    return median(waits) + median(ring_switches_us);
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

server_prefill_fit server_prefill_timing::fit_ahead(int64_t ahead) const {
    std::vector<server_prefill_sample> v;
    for (const auto & s : passes[SERVER_PREFILL_PASS_STREAM]) {
        if (s.ahead == ahead) {
            v.push_back(without_cells(s));
        }
    }
    return residual_rows > 0 ? curve_samples_split(v, residual_rows) : server_prefill_curve_samples(v);
}

static void fit_scale(server_prefill_fit & f, double by) {
    f.cost.fixed_us = (int64_t) ((double) f.cost.fixed_us * by);
    f.cost.row_us  *= by;
    for (auto & k : f.cost.knots) {
        k[1] = (int64_t) ((double) k[1] * by);
    }
}

std::array<server_prefill_fit, 3> server_prefill_timing::fits_ahead() const {
    // a curve that is not ready (one tensor fits in a narrow range of rows only): the one with fewer tensors, by how much faster the
    // passes were (median). without any: all passes as one
    std::vector<server_prefill_sample> all;
    for (const auto & s : passes[SERVER_PREFILL_PASS_STREAM]) {
        all.push_back(without_cells(s));
    }
    std::array<server_prefill_fit, 3> by;
    for (int n = 0; n < 3; ++n) {
        by[n] = fit_ahead(n);
        if (by[n].ready) {
            continue;
        }
        by[n] = n > 0 ? by[n - 1] : residual_rows > 0 ? curve_samples_split(all, residual_rows) : server_prefill_curve_samples(all);
        std::vector<double> share;
        for (const auto & s : all) {
            if (n > 0 && s.ahead == n && by[n].ready) {
                share.push_back((double) s.us / (double) std::max<int64_t>(1, by[n].cost.at(s.rows)));
            }
        }
        if (share.size() >= 3) {
            fit_scale(by[n], std::min(1.0, median_of(share)));
        }
    }
    return by;
}

server_prefill_fit server_prefill_timing::fit(server_prefill_pass_kind kind, int64_t tier_mib) const {
    if (kind != SERVER_PREFILL_PASS_DEC) {
        const auto by = fits_ahead();
        if (!by[0].ready || ahead_rows[0] <= 0) {
            return by[0];
        }
        return curves_join({ { ahead_rows[1], by[2] }, { std::max(ahead_rows[0], ahead_rows[1]), by[1] }, { INT64_MAX, by[0] } });
    }
    const double saves = tier_saves();
    std::vector<server_prefill_sample> bare = passes[kind];
    for (auto & s : bare) {
        s    = without_cells(s);
        s.us = (int64_t) ((double) s.us / (1.0 - saves * (double) s.tier_mib));
    }
    server_prefill_fit f = server_prefill_curve_samples(bare);
    fit_scale(f, 1.0 - saves * (double) std::min(tier_mib, tier_max_mib()));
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
    c.system_rows   = residual_rows > 0 ? std::max({ residual_rows, tier_rows + 1, cpu_rows + 1 }) : 0;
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
    const auto by = fits_ahead();
    for (int n = 0; n < 3; ++n) {
        c.price_ahead[n] = by[n].cost;
    }
    c.price_no_tier = c.ready[SERVER_PREFILL_PASS_DEC] ? fit(SERVER_PREFILL_PASS_DEC, 0).cost : stream.cost;
    c.reserve_us = reserve_us();
    c.gap_us     = gap_us();
    c.cells      = cells;
    c.dec_factor = dec_factor();
    c.ring_us    = ring_us();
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
    if (!ring_switches_us.empty()) {
        char buf[64];
        snprintf(buf, sizeof(buf), ", ring + %.2f s (%zu)", ring_us()/1e6, ring_switches_us.size());
        res += buf;
    }
    return res;
}

// the file: a header, then per kind "<kind> <n>" and n lines "rows us tier_mib ahead cells ring_us", then "reserve <n>" and n lines "us",
// then "decoder <n>" and n lines "us fit_us", then "gap <n>" and n lines "us", then
// "ring <n>" and n lines "us" (ring_switches_us). A file with another header is ignored
static const char * const TIMING_HEADER = "prefill-timing 11";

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
        if (!read_section(in, server_prefill_pass_kind_name((server_prefill_pass_kind) k), PASS_SAMPLES, 6, rows)) {
            return false;
        }
        for (const auto & v : rows) {
            t.passes[k].push_back({ std::max<int64_t>(1, v[0]), v[1], v[2], std::min<int64_t>(v[3], 2), v[4], v[5] });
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
    std::vector<std::vector<int64_t>> switches;
    if (!read_section(in, "ring", RING_SAMPLES, 1, switches)) {
        return false;
    }
    for (const auto & v : switches) {
        t.ring_switches_us.push_back(v[0]);
    }
    t.residual_rows  = residual_rows; // not in the file
    t.fit_cells();
    t.ahead_rows     = ahead_rows;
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
                out << s.rows << " " << s.us << " " << s.tier_mib << " " << s.ahead << " " << s.cells << " " << s.ring_us << "\n";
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
        out << "ring " << ring_switches_us.size() << "\n";
        for (int64_t us : ring_switches_us) {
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
