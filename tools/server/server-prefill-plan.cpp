#include "server-prefill-plan.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <map>
#include <numeric>
#include <queue>
#include <tuple>
#include <vector>

namespace {

// Memoized normalized capacity wrapper around the caller's oracle callback.
struct cached_oracle {
    server_prefill_oracle_fn fn;
    int32_t n_batch_max  = 1;
    int32_t ced_tail_cap = 0;
    std::map<uint64_t, server_prefill_cap> cache;

    server_prefill_cap query(int32_t n_seqs, int32_t n_cells_end, bool media) {
        const int32_t k = std::max<int32_t>(1, n_seqs);
        const int32_t c = std::max<int32_t>(0, n_cells_end);
        const uint64_t key = ((uint64_t) (media ? 1 : 0) << 48) | ((uint64_t) (uint32_t) k << 32) | (uint32_t) c;
        auto it = cache.find(key);
        if (it != cache.end()) {
            return it->second;
        }
        server_prefill_cap cap = fn(k, c, media);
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
        cache[key] = cap;
        return cap;
    }
};

struct slot_work_view {
    int32_t slot_idx       = 0;
    int32_t cached_tokens  = 0;
    int32_t swa_replay_len = 0;
    int32_t total_tokens   = 0;
    int32_t first_user_pos = -1;
    bool    has_sys_ckpt   = false;
    bool    can_split      = true;
    bool    has_media      = false;
    bool    dsv4_ced       = false;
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
    v.has_sys_ckpt   = s.has_sys_ckpt;
    v.can_split      = s.can_split;
    v.has_media      = s.has_media;
    v.dsv4_ced       = s.dsv4_ced;
    v.media_spans    = s.media_spans;
    std::sort(v.media_spans.begin(), v.media_spans.end(),
            [](const server_prefill_media_span & a, const server_prefill_media_span & b) {
                return a.start < b.start;
            });
    return v;
}

static bool slot_needs_sys_ckpt(const slot_work_view & v) {
    if (!v.dsv4_ced || v.has_sys_ckpt || v.first_user_pos <= 16 || v.total_tokens <= v.first_user_pos) {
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
// matching dynamic active-stream chunking and pruning in ced_flush_decoder_run().
static server_prefill_cost eval_decoder_flush_cost(
        const std::vector<int32_t> & deferred_lens,
        const std::vector<int32_t> & cells_end,
        cached_oracle              & oracle,
        bool                         dsv4_ced) {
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

    int32_t L_tot = 0;
    int64_t real_sum = 0;
    for (const auto & st : streams) {
        L_tot = std::max(L_tot, st.len);
        real_sum += st.len;
    }
    if (L_tot <= 0) {
        return cost;
    }

    // Breakpoints where the active stream count k_c changes in right-aligned layout.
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

    // Simulate active-stream chunking across each homogeneous segment or greedily across L_tot.
    // A chunk covering [cb, ce) pays k_c(ce) active streams (right-aligned pruning).
    struct dp_node {
        int64_t chunks = std::numeric_limits<int64_t>::max() / 4;
        int64_t work   = std::numeric_limits<int64_t>::max() / 4;
    };

    auto active_for_col = [&](int32_t col, int32_t & k_out, int32_t & max_c_out) {
        int32_t k = 0;
        int32_t mc = 0;
        for (const auto & st : streams) {
            if (col > L_tot - st.len) {
                ++k;
                mc = std::max(mc, st.cells);
            }
        }
        k_out = std::max<int32_t>(1, k);
        max_c_out = mc;
    };

    // Candidate coordinates are exact offsets reachable by chunks within/across segments.
    // Since optimal multi-stream flush uses exact DP on L_tot columns for <= 8 streams,
    // use compressed segment DP + boundary offsets whenever L_tot is large.
    if (bp.size() == 2) {
        int32_t k_c = 1;
        int32_t mc = 0;
        active_for_col(L_tot, k_c, mc);
        const int32_t dec_ub = oracle.query(k_c, mc, false).dec_ub;
        const int32_t per_s  = std::max<int32_t>(1, dec_ub / k_c);
        const int64_t chunks = (L_tot + per_s - 1) / per_s;
        cost.total_passes      = chunks;
        cost.total_real_tokens = real_sum;
        // All streams share the same length L_tot here, so padded rows = 0.
        cost.total_padded_rows = 0;
        return cost;
    }

    // Build exact segment-based state coordinates (0, offsets L_tot - len_i, plus per-segment multiples).
    std::vector<int32_t> pts;
    pts.push_back(0);
    for (size_t b = 1; b < bp.size(); ++b) {
        const int32_t seg_l = bp[b - 1];
        const int32_t seg_r = bp[b];
        int32_t k_c = 1;
        int32_t mc = 0;
        active_for_col(seg_r, k_c, mc);
        const int32_t dec_ub = oracle.query(k_c, mc, false).dec_ub;
        const int32_t per_s  = std::max<int32_t>(1, dec_ub / k_c);
        pts.push_back(seg_l);
        pts.push_back(seg_r);
        if (seg_r - seg_l > per_s) {
            // Only the remainder modulo per_s near segment boundary is needed to capture transitions cleanly.
            const int32_t n_full = (seg_r - seg_l) / per_s;
            pts.push_back(seg_l + per_s);
            pts.push_back(seg_r - per_s);
            if (n_full >= 2) {
                pts.push_back(seg_l + n_full * per_s);
            }
        }
    }
    std::sort(pts.begin(), pts.end());
    pts.erase(std::unique(pts.begin(), pts.end()), pts.end());

    const size_t M = pts.size();
    std::vector<dp_node> dp(M);
    dp[0] = { 0, 0 };

    for (size_t i = 0; i < M; ++i) {
        if (dp[i].chunks >= std::numeric_limits<int64_t>::max() / 8) {
            continue;
        }
        const int32_t cb = pts[i];
        // Can jump up to L_tot in chunks governed by endpoint column ce's active_for_col.
        for (size_t j = i + 1; j < M; ++j) {
            const int32_t ce = pts[j];
            int32_t k_c = 1;
            int32_t mc = 0;
            active_for_col(ce, k_c, mc);
            const int32_t dec_ub = oracle.query(k_c, mc, false).dec_ub;
            const int32_t per_s  = std::max<int32_t>(1, dec_ub / k_c);
            const int32_t dist   = ce - cb;
            // Multi-chunk jumps only stay valid within a homogeneous k_c segment; cross-breakpoint transitions use a single chunk.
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
            const dp_node cand = { dp[i].chunks + ch_add, dp[i].work + wk_add };
            if (cand.chunks < dp[j].chunks || (cand.chunks == dp[j].chunks && cand.work < dp[j].work)) {
                dp[j] = cand;
            }
        }
    }

    cost.total_passes      = dp.back().chunks;
    cost.total_real_tokens = real_sum;
    cost.total_padded_rows = std::max<int64_t>(0, dp.back().work - real_sum);
    return cost;
}

// Compute a single phase plan moving active slots from start_w[i] to goal_w[i],
// optionally synchronizing all slots finishing at work_len with hold-backs into
// one final need_output=true batch and one merged decoder flush.
static server_prefill_plan solve_phase_range(
        const std::vector<slot_work_view> & views,
        const std::vector<int32_t>        & start_w,
        const std::vector<int32_t>        & goal_w,
        const std::vector<int32_t>        & flushed_base_w,
        int32_t                             n_batch_max,
        cached_oracle                     & oracle,
        bool                                sync_final_pass) {
    const int K = (int) views.size();
    bool any_work = false;
    bool all_ced  = !views.empty();
    for (int i = 0; i < K; ++i) {
        if (goal_w[i] > start_w[i]) {
            any_work = true;
        }
        all_ced = all_ced && views[i].dsv4_ced;
    }

    server_prefill_plan empty_plan;
    if (!any_work) {
        return empty_plan;
    }

    std::vector<int32_t> cap_w = goal_w;
    std::vector<int32_t> hold_w(K, 0);
    bool do_sync = sync_final_pass && all_ced;
    if (do_sync) {
        int active_goal_cnt = 0;
        for (int i = 0; i < K; ++i) {
            if (goal_w[i] > start_w[i] && goal_w[i] == views[i].work_len()) {
                const int32_t h = slot_hold_tokens(views[i], goal_w[i]);
                if (goal_w[i] - start_w[i] >= h) {
                    hold_w[i] = h;
                    cap_w[i]  = goal_w[i] - h;
                    ++active_goal_cnt;
                }
            }
        }
        if (active_goal_cnt <= 1) {
            do_sync = false;
            cap_w = goal_w;
            std::fill(hold_w.begin(), hold_w.end(), 0);
        } else {
            // Ensure the synchronized final hold tokens can actually all fit in one final batch.
            int32_t max_h = 0;
            int32_t max_cells = 0;
            bool any_m = false;
            int active_h = 0;
            for (int i = 0; i < K; ++i) {
                if (hold_w[i] > 0) {
                    ++active_h;
                    max_h = std::max(max_h, hold_w[i]);
                    max_cells = std::max(max_cells, views[i].cells_at(goal_w[i]));
                    any_m = any_m || views[i].interval_has_media(cap_w[i], goal_w[i]);
                }
            }
            const int32_t enc_tail = oracle.query(active_h, max_cells, any_m).enc_ub;
            if (active_h * max_h > std::min(n_batch_max, enc_tail)) {
                do_sync = false;
                cap_w = goal_w;
                std::fill(hold_w.begin(), hold_w.end(), 0);
            }
        }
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

    if (n_nonzero == 1) {
        const auto & vw = views[solo_idx];
        const int32_t beg = start_w[solo_idx];
        const int32_t end = goal_w[solo_idx];

        // Collect all reachable breakpoints (greedy max steps, media boundaries, cell cliffs).
        struct state_1d {
            int32_t pos = 0;
            server_prefill_cost cost;
            int32_t last_k  = 0;
            int32_t last_cb = -1;
            int32_t last_u  = 0;
        };

        std::map<std::tuple<int32_t, int32_t, int32_t>, server_prefill_cost> best_cost;
        struct edge_rec {
            int32_t prev_pos = 0;
            int32_t prev_k   = 0;
            int32_t prev_cb  = -1;
            int32_t prev_u   = 0;
            server_prefill_step step;
        };
        std::map<std::tuple<int32_t, int32_t, int32_t>, edge_rec> parent;

        auto cmp = [](const std::pair<server_prefill_cost, std::tuple<int32_t, int32_t, int32_t>> & a,
                      const std::pair<server_prefill_cost, std::tuple<int32_t, int32_t, int32_t>> & b) {
            return b.first < a.first;
        };
        using pq_item = std::pair<server_prefill_cost, std::tuple<int32_t, int32_t, int32_t>>;
        std::priority_queue<pq_item, std::vector<pq_item>, decltype(cmp)> pq(cmp);

        const std::tuple<int32_t, int32_t, int32_t> st0 = { beg, 0, -1 };
        best_cost[st0] = {};
        pq.push({ {}, st0 });

        std::tuple<int32_t, int32_t, int32_t> goal_key = { -1, 0, 0 };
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
            const int32_t prev_cb = std::get<2>(key);
            if (found_goal && !(cur_c < goal_best)) {
                break;
            }
            if (pos == end) {
                // Add final CED flush cost once at prompt end if this phase finishes work_len.
                server_prefill_cost fin = cur_c;
                if (vw.dsv4_ced && end == vw.work_len()) {
                    const int32_t def_len = std::max<int32_t>(0, end - flushed_base_w[solo_idx]);
                    fin += eval_decoder_flush_cost({ def_len }, { vw.cells_at(end) }, oracle, true);
                }
                if (!found_goal || fin < goal_best) {
                    found_goal = true;
                    goal_best  = fin;
                    goal_key   = key;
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
                const int32_t ub_low  = std::min(n_batch_max, oracle.query(1, cells_cur, m_cur).enc_ub);
                const int32_t cells_hi = vw.cells_at(std::min(end, pos + ub_low));
                const int32_t ub_hi   = std::min(n_batch_max, oracle.query(1, cells_hi, m_cur).enc_ub);

                const int32_t step_hi = vw.clamp_advance(pos, std::min(end - pos, ub_hi));
                if (step_hi > 0) {
                    cands.push_back(step_hi);
                }
                const int32_t step_lo = vw.clamp_advance(pos, std::min(end - pos, ub_low));
                if (step_lo > 0 && step_lo != step_hi) {
                    cands.push_back(step_lo);
                }
                // Check pre-drop plateau boundaries (multiples of 4096 or capacity cliff).
                for (int32_t mult = (cells_cur / 4096 + 1) * 4096; mult <= cells_hi; mult += 4096) {
                    const int32_t w_cliff = mult - vw.cached_tokens + vw.swa_replay_len;
                    const int32_t d_cliff = vw.clamp_advance(pos, std::min(end - pos, w_cliff - pos));
                    if (d_cliff > 0) {
                        cands.push_back(d_cliff);
                    }
                }
                // Also stop cleanly right before a media chunk or right at the last token if helpful.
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
                const int32_t enc_ub = std::min(n_batch_max, oracle.query(1, c_end, has_m).enc_ub);
                if (step_tok > enc_ub) {
                    continue;
                }
                const int32_t cb = (c_end + 4095) / 4096;
                server_prefill_cost nc = cur_c;
                nc.total_passes += 1;
                nc.total_real_tokens += step_tok;
                if (prev_k != 1 || prev_cb != cb) {
                    nc.n_reservations += 1;
                }
                const std::tuple<int32_t, int32_t, int32_t> nkey = { npos, 1, cb };
                auto it_n = best_cost.find(nkey);
                if (it_n == best_cost.end() || nc < it_n->second) {
                    best_cost[nkey] = nc;
                    server_prefill_step st;
                    st.type = SERVER_PREFILL_STEP_BATCH;
                    st.slot_idxs = { vw.slot_idx };
                    st.n_tokens_per = { step_tok };
                    st.target_ubatch = std::min(enc_ub, step_tok <= enc_ub ? enc_ub : step_tok);
                    st.n_batch_cap = std::min(n_batch_max, st.target_ubatch);
                    st.need_output = (npos == end && end == vw.work_len());
                    parent[nkey] = { pos, prev_k, prev_cb, step_tok, st };
                    pq.push({ nc, nkey });
                }
            }
        }

        server_prefill_plan res;
        if (found_goal) {
            res.cost = goal_best;
            auto cur = goal_key;
            while (std::get<0>(cur) != beg) {
                const auto & rec = parent.at(cur);
                res.steps.push_back(rec.step);
                cur = { rec.prev_pos, rec.prev_k, rec.prev_cb };
            }
            std::reverse(res.steps.begin(), res.steps.end());
        }
        return res;
    }

    // Multi-slot solver (K >= 2): phase 1 moves start_w -> cap_w, then if do_sync, phase 2 finishes cap_w -> goal_w.
    struct search_state {
        std::vector<int32_t> done;
        int32_t prev_k  = 0;
        int32_t prev_cb = -1;

        bool operator<(const search_state & o) const {
            if (done != o.done) { return done < o.done; }
            if (prev_k != o.prev_k) { return prev_k < o.prev_k; }
            return prev_cb < o.prev_cb;
        }
    };

    const std::vector<int32_t> & phase_end = cap_w;

    auto is_phase_done = [&](const std::vector<int32_t> & d) {
        for (int i = 0; i < K; ++i) {
            if (d[i] < phase_end[i]) {
                return false;
            }
        }
        return true;
    };

    // Admissible lower bound on remaining encoder passes + tokens.
    const int32_t max_single_ub = std::min(n_batch_max, oracle.query(1, 0, false).enc_ub);
    auto lower_bound = [&](const std::vector<int32_t> & d) -> server_prefill_cost {
        int64_t rem_sum = 0;
        int32_t rem_max = 0;
        int32_t rem_slots = 0;
        for (int i = 0; i < K; ++i) {
            const int32_t r = phase_end[i] - d[i];
            if (r > 0) {
                rem_sum += r;
                rem_max = std::max(rem_max, r);
                ++rem_slots;
            }
        }
        server_prefill_cost lb;
        if (rem_sum == 0) {
            return lb;
        }
        int64_t passes_lb = (rem_sum + n_batch_max - 1) / std::max<int32_t>(1, n_batch_max);
        if (rem_slots == 1) {
            passes_lb = std::max<int64_t>(passes_lb, (rem_max + std::max<int32_t>(1, max_single_ub) - 1) / std::max<int32_t>(1, max_single_ub));
        }
        lb.total_passes = passes_lb;
        lb.total_real_tokens = rem_sum;
        return lb;
    };

    struct multi_parent_rec {
        search_state prev;
        server_prefill_step step;
    };

    std::map<search_state, server_prefill_cost> g_cost;
    std::map<search_state, multi_parent_rec> parent_map;

    auto pq_cmp = [](const std::pair<server_prefill_cost, search_state> & a,
                     const std::pair<server_prefill_cost, search_state> & b) {
        return b.first < a.first;
    };
    using multi_pq_item = std::pair<server_prefill_cost, search_state>;
    std::priority_queue<multi_pq_item, std::vector<multi_pq_item>, decltype(pq_cmp)> pq(pq_cmp);

    search_state init_st{ start_w, 0, -1 };
    g_cost[init_st] = {};
    pq.push({ lower_bound(start_w), init_st });

    bool found_phase = false;
    search_state best_end_st;
    server_prefill_cost best_end_cost;
    server_prefill_cost fallback_base_cost;

    const int max_expansions = (K <= 4) ? 6000 : 350;
    int expansions = 0;

    auto generate_subsets = [&](const std::vector<int32_t> & d) {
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

        if (K <= 4) {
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

        // Structured candidate subsets for 5 <= K <= 8:
        // Solo !mixable if any exists, plus top-k by remaining, bottom-k by remaining, and cell watermarks.
        for (int idx : rem_ids) {
            const auto * sp = views[idx].span_at(d[idx]);
            if (sp && !sp->mixable) {
                subs.push_back({ idx });
            }
        }
        auto add_k_from_sorted = [&](std::vector<int> order) {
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
        }
        std::sort(subs.begin(), subs.end());
        subs.erase(std::unique(subs.begin(), subs.end()), subs.end());
        return subs;
    };

    auto finish_cost_for_state = [&](const std::vector<int32_t> & d, const server_prefill_cost & cur_c,
                                     std::vector<server_prefill_step> * extra_steps) -> server_prefill_cost {
        server_prefill_cost fin = cur_c;
        std::vector<int32_t> def_lens(K, 0);
        std::vector<int32_t> c_ends(K, 0);

        if (do_sync) {
            std::vector<int32_t> tail_idxs;
            std::vector<int32_t> tail_toks;
            int32_t max_cells = 0;
            int32_t max_tok   = 0;
            int64_t sum_tok   = 0;
            bool    any_m     = false;
            for (int i = 0; i < K; ++i) {
                const int32_t h = goal_w[i] - phase_end[i];
                if (h > 0) {
                    tail_idxs.push_back(i);
                    tail_toks.push_back(h);
                    max_tok = std::max(max_tok, h);
                    sum_tok += h;
                    max_cells = std::max(max_cells, views[i].cells_at(goal_w[i]));
                    any_m = any_m || views[i].interval_has_media(phase_end[i], goal_w[i]);
                }
            }
            if (!tail_idxs.empty()) {
                const int32_t ks = (int32_t) tail_idxs.size();
                const int32_t enc_ub = std::min(n_batch_max, oracle.query(ks, max_cells, any_m).enc_ub);
                const int32_t row_tot = ks * max_tok;
                fin.total_passes      += 1;
                fin.total_real_tokens += sum_tok;
                fin.total_padded_rows += (row_tot - sum_tok);
                fin.n_reservations    += 1;
                if (extra_steps) {
                    server_prefill_step st;
                    st.type = SERVER_PREFILL_STEP_BATCH;
                    for (size_t j = 0; j < tail_idxs.size(); ++j) {
                        st.slot_idxs.push_back(views[tail_idxs[j]].slot_idx);
                    }
                    st.n_tokens_per  = tail_toks;
                    st.target_ubatch = enc_ub;
                    st.n_batch_cap   = std::min(n_batch_max, enc_ub);
                    st.need_output   = true;
                    extra_steps->push_back(std::move(st));
                }
            }
        }

        // Wait: in A* do_sync == false, decoder flushes are already accounted for on reaching work_len.
        // Only charge end decoder flush in do_sync mode or greedy fallback (!found_by_astar).
        if (all_ced && do_sync) {
            bool any_prompt_end = false;
            for (int i = 0; i < K; ++i) {
                if (goal_w[i] > start_w[i] && goal_w[i] == views[i].work_len()) {
                    any_prompt_end = true;
                }
            }
            if (any_prompt_end) {
                for (int i = 0; i < K; ++i) {
                    def_lens[i] = std::max<int32_t>(0, goal_w[i] - flushed_base_w[i]);
                    c_ends[i]   = views[i].cells_at(goal_w[i]);
                }
                fin += eval_decoder_flush_cost(def_lens, c_ends, oracle, true);
            }
        }
        (void) d;
        return fin;
    };

    while (!pq.empty() && expansions < max_expansions) {
        const auto [f_val, st] = pq.top();
        pq.pop();
        auto it_g = g_cost.find(st);
        if (it_g == g_cost.end()) {
            continue;
        }
        const server_prefill_cost cur_g = it_g->second;
        if (found_phase && !(f_val < best_end_cost)) {
            break;
        }
        if (is_phase_done(st.done)) {
            const server_prefill_cost fin = finish_cost_for_state(st.done, cur_g, nullptr);
            if (!found_phase || fin < best_end_cost) {
                found_phase = true;
                best_end_cost = fin;
                best_end_st = st;
            }
            continue;
        }

        ++expansions;
        const auto subs = generate_subsets(st.done);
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
                    search_state nst = st;
                    nst.done[idx] += len;
                    const int32_t enc_ub = std::min(n_batch_max, oracle.query(1, views[idx].cells_at(nst.done[idx]), true).enc_ub);
                    const int32_t cb = (views[idx].cells_at(nst.done[idx]) + 4095) / 4096;
                    nst.prev_k  = 1;
                    nst.prev_cb = cb;

                    server_prefill_cost ng = cur_g;
                    ng.total_passes += 1;
                    ng.total_real_tokens += len;
                    if (st.prev_k != 1 || st.prev_cb != cb) {
                        ng.n_reservations += 1;
                    }
                    auto it_n = g_cost.find(nst);
                    if (it_n == g_cost.end() || ng < it_n->second) {
                        g_cost[nst] = ng;
                        server_prefill_step step;
                        step.type = SERVER_PREFILL_STEP_BATCH;
                        step.slot_idxs = { views[idx].slot_idx };
                        step.n_tokens_per = { len };
                        step.target_ubatch = enc_ub;
                        step.n_batch_cap = std::min(n_batch_max, enc_ub);
                        step.need_output = false;
                        parent_map[nst] = { st, step };
                        server_prefill_cost nf = ng;
                        nf += lower_bound(nst.done);
                        pq.push({ nf, nst });
                    }
                    continue;
                }
            }

            // Compute max advance per slot in subset bounded by phase_end and media chunks.
            std::vector<int32_t> max_adv(ks, 0);
            int32_t max_cells_now = 0;
            bool    any_media_all = false;
            int32_t min_non_zero  = std::numeric_limits<int32_t>::max();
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
            }
            if (min_non_zero <= 0) {
                continue;
            }

            const int32_t enc_max = std::min(n_batch_max, oracle.query(ks, max_cells_now, any_media_all).enc_ub);
            const int32_t share_full = enc_max / ks;
            int32_t min_cells_now = 0;
            for (int j = 0; j < ks; ++j) {
                min_cells_now = std::max(min_cells_now, views[sub[j]].cells_at(st.done[sub[j]]));
            }
            const int32_t enc_now = std::min(n_batch_max, oracle.query(ks, min_cells_now, any_media_all).enc_ub);
            const int32_t share_now = enc_now / ks;
            if (share_now <= 0 && share_full <= 0) {
                continue;
            }

            // Candidate per-slot limit choices: full share, zero-padding equalized share, and pre-cliff bounds.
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

            std::sort(limits.begin(), limits.end());
            limits.erase(std::unique(limits.begin(), limits.end()), limits.end());

            for (int32_t lim : limits) {
                std::vector<int32_t> adv(ks, 0);
                int32_t max_tok = 0;
                int64_t sum_tok = 0;
                int32_t max_cells_step = 0;
                bool    step_has_media = false;
                bool    ok_step = true;

                for (int j = 0; j < ks; ++j) {
                    const int idx = sub[j];
                    const int32_t rem = phase_end[idx] - st.done[idx];
                    if (!views[idx].can_split && rem > lim) {
                        ok_step = false;
                        break;
                    }
                    const int32_t t = views[idx].clamp_advance(st.done[idx], std::min(rem, lim));
                    if (t <= 0) {
                        ok_step = false;
                        break;
                    }
                    adv[j] = t;
                    max_tok = std::max(max_tok, t);
                    sum_tok += t;
                    max_cells_step = std::max(max_cells_step, views[idx].cells_at(st.done[idx] + t));
                    step_has_media = step_has_media || views[idx].interval_has_media(st.done[idx], st.done[idx] + t);
                }
                if (!ok_step || (int64_t) ks * (int64_t) max_tok > (int64_t) std::min(n_batch_max, oracle.query(ks, max_cells_step, step_has_media).enc_ub)) {
                    continue;
                }

                const int32_t enc_step = std::min(n_batch_max, oracle.query(ks, max_cells_step, step_has_media).enc_ub);
                const int32_t cb = (max_cells_step + 4095) / 4096;

                search_state nst = st;
                bool any_reach_work_end = false;
                for (int j = 0; j < ks; ++j) {
                    nst.done[sub[j]] += adv[j];
                    if (!do_sync && nst.done[sub[j]] == views[sub[j]].work_len()) {
                        any_reach_work_end = true;
                    }
                }
                nst.prev_k  = ks;
                nst.prev_cb = cb;

                server_prefill_cost ng = cur_g;
                ng.total_passes      += 1;
                ng.total_real_tokens += sum_tok;
                ng.total_padded_rows += ((int64_t) ks * max_tok - sum_tok);
                if (st.prev_k != ks || st.prev_cb != cb) {
                    ng.n_reservations += 1;
                }
                // In non-sync mode, an intermediate slot completing its prompt triggers its decoder flush.
                if (!do_sync && any_reach_work_end && all_ced) {
                    std::vector<int32_t> fl(K, 0);
                    std::vector<int32_t> ce(K, 0);
                    for (int j = 0; j < ks; ++j) {
                        const int idx = sub[j];
                        if (nst.done[idx] == views[idx].work_len()) {
                            fl[idx] = std::max<int32_t>(0, nst.done[idx] - flushed_base_w[idx]);
                            ce[idx] = views[idx].cells_at(nst.done[idx]);
                        }
                    }
                    ng += eval_decoder_flush_cost(fl, ce, oracle, true);
                }

                auto it_n = g_cost.find(nst);
                if (it_n == g_cost.end() || ng < it_n->second) {
                    g_cost[nst] = ng;
                    server_prefill_step step;
                    step.type = SERVER_PREFILL_STEP_BATCH;
                    for (int idx : sub) {
                        step.slot_idxs.push_back(views[idx].slot_idx);
                    }
                    step.n_tokens_per  = std::move(adv);
                    step.target_ubatch = enc_step;
                    step.n_batch_cap   = std::min(n_batch_max, enc_step);
                    step.need_output   = any_reach_work_end;
                    parent_map[nst] = { st, std::move(step) };

                    server_prefill_cost nf = ng;
                    nf += lower_bound(nst.done);
                    pq.push({ nf, std::move(nst) });
                }
            }
        }
    }

    // Fallback greedy completion if expansion cap reached before finding exact end.
    if (!found_phase) {
        search_state st = init_st;
        server_prefill_cost cur_c;
        while (!is_phase_done(st.done)) {
            std::vector<int> act;
            for (int i = 0; i < K; ++i) {
                if (st.done[i] < phase_end[i]) {
                    act.push_back(i);
                }
            }
            // Run non-mixable solo if at start of one.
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
                const int32_t enc_ub = std::min(n_batch_max, oracle.query(1, views[solo_nm].cells_at(nst.done[solo_nm]), true).enc_ub);
                const int32_t cb = (views[solo_nm].cells_at(nst.done[solo_nm]) + 4095) / 4096;
                nst.prev_k = 1;
                nst.prev_cb = cb;
                if (st.prev_k != 1 || st.prev_cb != cb) {
                    cur_c.n_reservations += 1;
                }
                cur_c.total_passes += 1;
                cur_c.total_real_tokens += len;
                server_prefill_step step;
                step.type = SERVER_PREFILL_STEP_BATCH;
                step.slot_idxs = { views[solo_nm].slot_idx };
                step.n_tokens_per = { len };
                step.target_ubatch = enc_ub;
                step.n_batch_cap = std::min(n_batch_max, enc_ub);
                parent_map[nst] = { st, std::move(step) };
                st = nst;
                continue;
            }

            const int ks = (int) act.size();
            int32_t max_c = 0;
            bool any_m = false;
            for (int idx : act) {
                max_c = std::max(max_c, views[idx].cells_at(phase_end[idx]));
                any_m = any_m || views[idx].interval_has_media(st.done[idx], phase_end[idx]);
            }
            const int32_t enc_ub = std::min(n_batch_max, oracle.query(ks, max_c, any_m).enc_ub);
            const int32_t share  = std::max<int32_t>(1, enc_ub / ks);
            std::vector<int32_t> adv;
            int32_t max_tok = 0;
            int64_t sum_tok = 0;
            int32_t max_c_step = 0;
            search_state nst = st;
            for (int idx : act) {
                const int32_t t = std::max<int32_t>(1, views[idx].clamp_advance(st.done[idx], std::min(phase_end[idx] - st.done[idx], share)));
                adv.push_back(t);
                max_tok = std::max(max_tok, t);
                sum_tok += t;
                nst.done[idx] += t;
                max_c_step = std::max(max_c_step, views[idx].cells_at(nst.done[idx]));
            }
            const int32_t cb = (max_c_step + 4095) / 4096;
            nst.prev_k = ks;
            nst.prev_cb = cb;
            if (st.prev_k != ks || st.prev_cb != cb) {
                cur_c.n_reservations += 1;
            }
            cur_c.total_passes += 1;
            cur_c.total_real_tokens += sum_tok;
            cur_c.total_padded_rows += ((int64_t) ks * max_tok - sum_tok);
            server_prefill_step step;
            step.type = SERVER_PREFILL_STEP_BATCH;
            for (int idx : act) {
                step.slot_idxs.push_back(views[idx].slot_idx);
            }
            step.n_tokens_per = std::move(adv);
            step.target_ubatch = enc_ub;
            step.n_batch_cap = std::min(n_batch_max, enc_ub);
            parent_map[nst] = { st, std::move(step) };
            st = nst;
        }
        best_end_st = st;
        fallback_base_cost = cur_c;
        best_end_cost = finish_cost_for_state(st.done, cur_c, nullptr);
        if (all_ced && !do_sync) {
            bool any_prompt_end = false;
            std::vector<int32_t> dl(K, 0);
            std::vector<int32_t> ce(K, 0);
            for (int i = 0; i < K; ++i) {
                if (goal_w[i] > start_w[i] && goal_w[i] == views[i].work_len()) {
                    any_prompt_end = true;
                    dl[i] = std::max<int32_t>(0, goal_w[i] - flushed_base_w[i]);
                    ce[i] = views[i].cells_at(goal_w[i]);
                }
            }
            if (any_prompt_end) {
                best_end_cost += eval_decoder_flush_cost(dl, ce, oracle, true);
            }
        }
        found_phase = true;
    }

    server_prefill_plan res;
    if (found_phase) {
        std::vector<server_prefill_step> prefix_steps;
        search_state cur = best_end_st;
        while (cur.done != init_st.done || cur.prev_k != init_st.prev_k || cur.prev_cb != init_st.prev_cb) {
            const auto & rec = parent_map.at(cur);
            prefix_steps.push_back(rec.step);
            cur = rec.prev;
        }
        std::reverse(prefix_steps.begin(), prefix_steps.end());
        if (g_cost.count(best_end_st)) {
            res.cost = finish_cost_for_state(best_end_st.done, g_cost[best_end_st], &prefix_steps);
        } else {
            finish_cost_for_state(best_end_st.done, fallback_base_cost, &prefix_steps);
            res.cost = best_end_cost;
        }
        res.steps = std::move(prefix_steps);
    }
    return res;
}

static server_prefill_plan solve_phase_best(
        const std::vector<slot_work_view> & views,
        const std::vector<int32_t>        & start_w,
        const std::vector<int32_t>        & goal_w,
        const std::vector<int32_t>        & flushed_base_w,
        int32_t                             n_batch_max,
        cached_oracle                     & oracle) {
    auto p_sync = solve_phase_range(views, start_w, goal_w, flushed_base_w, n_batch_max, oracle, true);
    auto p_free = solve_phase_range(views, start_w, goal_w, flushed_base_w, n_batch_max, oracle, false);
    if (p_free.steps.empty()) {
        return p_sync;
    }
    if (p_sync.steps.empty()) {
        return p_free;
    }
    return (p_sync.cost < p_free.cost || p_sync.cost == p_free.cost) ? p_sync : p_free;
}

// Append plan b after plan a (merging costs).
static void append_plan(server_prefill_plan & dst, const server_prefill_plan & src) {
    dst.steps.insert(dst.steps.end(), src.steps.begin(), src.steps.end());
    dst.cost += src.cost;
    dst.used_dedup = dst.used_dedup || src.used_dedup;
}

static server_prefill_plan solve_with_sys_ckpts(
        const std::vector<server_prefill_slot_desc> & slots,
        const std::vector<int32_t>                  & initial_deferred,
        int32_t                                       n_batch_max,
        cached_oracle                               & oracle) {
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
        return solve_phase_best(views, zero_w, full_w, flushed_init_w, n_batch_max, oracle);
    }

    auto make_ckpt_step = [&](const std::vector<int> & ck_ids, const std::vector<int32_t> & flushed_at,
                              const std::vector<int32_t> & end_w) {
        std::vector<int32_t> def_lens(K, 0);
        std::vector<int32_t> c_ends(K, 0);
        server_prefill_step st;
        st.type = SERVER_PREFILL_STEP_CED_FLUSH_CKPT;
        for (int idx : ck_ids) {
            st.slot_idxs.push_back(views[idx].slot_idx);
            def_lens[idx] = std::max<int32_t>(0, end_w[idx] - flushed_at[idx]);
            c_ends[idx]   = views[idx].cells_at(end_w[idx]);
        }
        server_prefill_cost c = eval_decoder_flush_cost(def_lens, c_ends, oracle, true);
        return std::make_pair(st, c);
    };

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
            for (int idx : ready_now) {
                approx_end[idx] = flushed_init_w[idx] < 0 ? 0 : slots[idx].first_user_pos;
            }
            auto [ck0, c0] = make_ckpt_step(ready_now, flushed_init_w, approx_end);
            plan_c.steps.push_back(std::move(ck0));
            plan_c.cost += c0;
            auto slots_after = slots;
            auto def_after   = initial_deferred;
            if (def_after.size() != (size_t) K) {
                def_after.assign(K, 0);
            }
            for (int idx : ready_now) {
                slots_after[idx].has_sys_ckpt = true;
                def_after[idx] = 0;
            }
            auto tail_c = solve_with_sys_ckpts(slots_after, def_after, n_batch_max, oracle);
            append_plan(plan_c, tail_c);
            best_ck = std::move(plan_c);
            have_best_ck = true;
        }
    }

    // Strategy A (SysCkpt-first): advance subset C together up to ckpt_w, run ONE merged
    // STEP_CED_FLUSH_CKPT, then solve full suffixes of all K slots.
    server_prefill_plan plan_a = solve_phase_best(views, zero_w, ckpt_w, flushed_init_w, n_batch_max, oracle);
    {
        auto [ck_st, ck_c] = make_ckpt_step(need_ckpt, flushed_init_w, ckpt_w);
        plan_a.steps.push_back(std::move(ck_st));
        plan_a.cost += ck_c;
    }
    {
        std::vector<int32_t> flushed_a = flushed_init_w;
        for (int idx : need_ckpt) {
            flushed_a[idx] = ckpt_w[idx];
        }
        auto tail_a = solve_phase_best(views, ckpt_w, full_w, flushed_a, n_batch_max, oracle);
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
    server_prefill_plan plan_b = solve_phase_best(views, zero_w, joint_w, flushed_init_w, n_batch_max, oracle);
    std::vector<int32_t> flushed_b = flushed_init_w;
    for (int idx : need_ckpt) {
        flushed_b[idx] = ckpt_w[idx];
    }
    {
        auto [ck_st, ck_c] = make_ckpt_step(need_ckpt, flushed_init_w, ckpt_w);
        plan_b.steps.push_back(std::move(ck_st));
        plan_b.cost += ck_c;
    }
    {
        auto tail_b = solve_phase_best(views, joint_w, full_w, flushed_b, n_batch_max, oracle);
        append_plan(plan_b, tail_b);
    }

    return (plan_b.cost < best_ck.cost) ? plan_b : best_ck;
}

} // namespace

server_prefill_plan server_prefill_plan_solve(
        const server_prefill_plan_input & input,
        const server_prefill_oracle_fn  & oracle_fn) {
    server_prefill_plan best_plan;
    if (input.slots.empty()) {
        return best_plan;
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

    const int K = (int) input.slots.size();
    std::vector<int32_t> zero_deferred(K, 0);

    // 1. Exact solve without uncached prefix dedup.
    best_plan = solve_with_sys_ckpts(input.slots, zero_deferred, n_batch_max, oracle);

    // 2. Evaluate candidate shared-prefix deduplications via STEP_DEDUP_COPY (both initial
    // uncached pairs and multi-turn continuation from an already-advanced leader).
    if (K < 2 || input.shared_prefix.size() != (size_t) K) {
        return best_plan;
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
                if (input.slots[i].first_user_pos > 16 && input.slots[i].first_user_pos <= lcp) {
                    cand_cuts.push_back(input.slots[i].first_user_pos);
                }
            }
        }
    }
    if (cand_cuts.empty()) {
        return best_plan;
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
            const bool need_ck_at_zero = (goal_w == 0 && origin.dsv4_ced && !origin.has_sys_ckpt &&
                    origin.first_user_pos > 16 && origin.first_user_pos <= L_cut);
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
            if (origin.has_sys_ckpt && origin.first_user_pos > 16 && origin.first_user_pos <= L_cut) {
                cluster_ckpted[c] = true;
                cluster_deferred[c] = std::max<int32_t>(0, L_cut - std::max(origin.first_user_pos, origin.cached_tokens));
            } else if (origin.dsv4_ced) {
                cluster_deferred[c] = std::max<int32_t>(0, L_cut - origin.cached_tokens);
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

            std::vector<int> ld_need_ckpt;
            std::vector<int32_t> ld_ck_w = ld_goal_all;
            for (int li = 0; li < L; ++li) {
                const auto & origin = leader_descs[li];
                const int32_t ck_rel = origin.first_user_pos - origin.cached_tokens;
                if (origin.dsv4_ced && !origin.has_sys_ckpt && origin.first_user_pos > 16 &&
                        origin.first_user_pos <= L_cut && ck_rel >= 0 && ck_rel <= ld_goal_all[li] &&
                        !ld_views[li].pos_inside_media(ck_rel)) {
                    ld_need_ckpt.push_back(li);
                    ld_ck_w[li] = ck_rel;
                    if (origin.cached_tokens > 0) {
                        ld_flushed_init[li] = -origin.cached_tokens;
                    }
                }
            }

            if (!ld_need_ckpt.empty()) {
                auto p1 = solve_phase_best(ld_views, ld_zero, ld_ck_w, ld_flushed_init, n_batch_max, oracle);
                append_plan(plan_d, p1);
                server_prefill_step ck;
                ck.type = SERVER_PREFILL_STEP_CED_FLUSH_CKPT;
                std::vector<int32_t> defs(L, 0);
                std::vector<int32_t> cends(L, 0);
                std::vector<int32_t> ld_flushed = ld_flushed_init;
                for (int li : ld_need_ckpt) {
                    ck.slot_idxs.push_back(ld_views[li].slot_idx);
                    defs[li] = std::max<int32_t>(0, ld_ck_w[li] - ld_flushed_init[li]);
                    cends[li] = ld_views[li].cells_at(ld_ck_w[li]);
                    ld_flushed[li] = ld_ck_w[li];
                    cluster_ckpted[leader_cluster_idx[li]] = true;
                    cluster_deferred[leader_cluster_idx[li]] = L_cut - leader_descs[li].first_user_pos;
                }
                plan_d.steps.push_back(std::move(ck));
                plan_d.cost += eval_decoder_flush_cost(defs, cends, oracle, true);
                auto p2 = solve_phase_best(ld_views, ld_ck_w, ld_goal_all, ld_flushed, n_batch_max, oracle);
                append_plan(plan_d, p2);
            } else {
                auto p1 = solve_phase_best(ld_views, ld_zero, ld_goal_all, ld_zero, n_batch_max, oracle);
                append_plan(plan_d, p1);
            }
        }

        // Emit STEP_DEDUP_COPY from each leader to its cluster followers whose cached_tokens < L_cut.
        std::vector<server_prefill_slot_desc> post_slots = input.slots;
        std::vector<int32_t> post_deferred(K, 0);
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
                if (cluster_ckpted[c] && ps.first_user_pos > 16 && ps.first_user_pos <= L_cut) {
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

        auto suffix_plan = solve_with_sys_ckpts(post_slots, post_deferred, n_batch_max, oracle);
        append_plan(plan_d, suffix_plan);

        // Dedup wins strictly iff it does not add a pass and uses fewer real tokens (or strictly fewer passes).
        if (plan_d.cost.total_passes < best_plan.cost.total_passes ||
                (plan_d.cost.total_passes == best_plan.cost.total_passes &&
                 plan_d.cost.total_real_tokens < best_plan.cost.total_real_tokens) ||
                (plan_d.cost.total_passes == best_plan.cost.total_passes &&
                 plan_d.cost.total_real_tokens == best_plan.cost.total_real_tokens &&
                 plan_d.cost < best_plan.cost)) {
            best_plan = std::move(plan_d);
        }
    }

    return best_plan;
}
