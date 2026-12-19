#include "server-prefill-plan.h"

#include <algorithm>
#include <ctime>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <map>
#include <random>
#include <string>
#include <tuple>
#include <vector>

#include <unistd.h>

#define CHECK_COND(cond)                                                               \
    do {                                                                               \
        if (!(cond)) {                                                                 \
            std::fprintf(stderr, "CHECK_COND failed at line %d: %s\n", __LINE__, #cond); \
            std::abort();                                                              \
        }                                                                              \
    } while (0)

namespace {

// the oracle layout of a pass from the work done per slot: the cells of the slots outside it, -1 for those in it
static std::vector<int32_t> pass_layout(const server_prefill_plan_input & input, const std::vector<int32_t> & work_done,
        const std::vector<int> & pass) {
    std::vector<int32_t> layout(input.slots.size());
    for (size_t i = 0; i < input.slots.size(); ++i) {
        layout[i] = input.slots[i].cached_tokens + std::max<int32_t>(0, work_done[i] - input.slots[i].swa_replay_len);
    }
    for (int i : pass) {
        layout[i] = -1;
    }
    return layout;
}

// Validate structural invariants of every generated plan and simulate its token progress.
static void verify_plan_invariants(
        const server_prefill_plan_input & input,
        const server_prefill_plan       & plan,
        const server_prefill_oracle_fn  & oracle) {
    const int K = (int) input.slots.size();
    std::vector<int32_t> cached(K);
    std::vector<int32_t> swa_rem(K);
    std::vector<int32_t> work_done(K, 0);
    std::vector<bool>    has_ckpt(K, false);

    for (int i = 0; i < K; ++i) {
        cached[i]   = input.slots[i].cached_tokens;
        swa_rem[i]  = input.slots[i].swa_replay_len;
        has_ckpt[i] = input.slots[i].has_sys_ckpt;
    }

    auto inside_media = [](const server_prefill_slot_desc & s, int32_t pos) {
        for (const auto & sp : s.media_spans) {
            if (sp.start < pos && pos < sp.start + sp.len) {
                return true;
            }
        }
        return false;
    };

    int64_t real_tokens_exec = 0;
    std::vector<int32_t> dec_pending(K, 0);
    for (int i = 0; i < K; ++i) {
        dec_pending[i] = std::max<int32_t>(0, input.slots[i].deferred_tokens);
    }
    auto clamp_dec = [&](int32_t n) -> int32_t {
        return input.ced_tail_cap > 0 ? std::min(n, input.ced_tail_cap) : n;
    };
    for (const auto & st : plan.steps) {
        if (st.type == SERVER_PREFILL_STEP_DEDUP_COPY) {
            CHECK_COND(st.src_slot_idx >= 0 && st.src_slot_idx < K);
            const int src = st.src_slot_idx;
            const int32_t src_pos = cached[src] + std::max<int32_t>(0, work_done[src] - swa_rem[src]);
            CHECK_COND(src_pos == st.copy_tokens);
            CHECK_COND(swa_rem[src] == 0);
            for (int32_t dst : st.slot_idxs) {
                CHECK_COND(dst >= 0 && dst < K && dst != src);
                CHECK_COND(swa_rem[dst] == 0);
                CHECK_COND(input.shared_prefix[src][dst] >= st.copy_tokens);
                CHECK_COND(st.copy_tokens < input.slots[dst].total_tokens);
                const int32_t dst_pos = cached[dst] + work_done[dst];
                CHECK_COND(dst_pos <= st.copy_tokens);
                const int32_t delta = st.copy_tokens - dst_pos;
                work_done[dst] += delta;
                dec_pending[dst] = dec_pending[src];
                if (has_ckpt[src] && input.slots[dst].first_user_pos > 16 && input.slots[dst].first_user_pos <= st.copy_tokens) {
                    has_ckpt[dst] = true;
                }
            }
            continue;
        }

        if (st.type == SERVER_PREFILL_STEP_CED_FLUSH_CKPT) {
            CHECK_COND(!st.slot_idxs.empty());
            for (int32_t idx : st.slot_idxs) {
                CHECK_COND(idx >= 0 && idx < K);
                has_ckpt[idx] = true;
                if (input.slots[idx].dsv4_ced) {
                    real_tokens_exec += clamp_dec(dec_pending[idx]);
                }
                dec_pending[idx] = 0;
            }
            continue;
        }

        CHECK_COND(st.type == SERVER_PREFILL_STEP_BATCH);
        CHECK_COND(!st.slot_idxs.empty());
        CHECK_COND(st.slot_idxs.size() == st.n_tokens_per.size());
        const int ks = (int) st.slot_idxs.size();
        const std::vector<int32_t> layout = pass_layout(input, work_done, std::vector<int>(st.slot_idxs.begin(), st.slot_idxs.end()));
        int32_t max_t = 0;
        int32_t max_c = 0;
        int32_t max_left = 0; // the rows the slots of the pass have left before it (what the server reserves)
        bool any_media = false;
        for (int j = 0; j < ks; ++j) {
            const int idx = st.slot_idxs[j];
            const int32_t t = st.n_tokens_per[j];
            max_left = std::max(max_left, input.slots[idx].work_len() - work_done[idx]);
            CHECK_COND(t > 0);
            const auto & sd = input.slots[idx];
            const int32_t w0 = work_done[idx];
            const int32_t w1 = w0 + t;
            CHECK_COND(w1 <= sd.work_len());
            CHECK_COND(!inside_media(sd, w0));
            CHECK_COND(!inside_media(sd, w1));
            for (const auto & sp : sd.media_spans) {
                if (sp.start < w1 && sp.start + sp.len > w0) {
                    any_media = true;
                    if (!sp.mixable) {
                        CHECK_COND(ks == 1);
                        CHECK_COND(t == sp.len);
                    }
                }
            }
            work_done[idx] = w1;
            dec_pending[idx] += t;
            real_tokens_exec += t;
            max_t = std::max(max_t, t);
            const int32_t after_rp = std::max<int32_t>(0, w1 - swa_rem[idx]);
            max_c = std::max(max_c, cached[idx] + after_rp);
            if (sd.dsv4_ced && w1 == sd.work_len()) {
                real_tokens_exec += clamp_dec(dec_pending[idx]);
                dec_pending[idx] = 0;
            }
        }
        // the server reserves the rows the slots have left when they fit (asked as n_rows: enc_ub_left), else enc_ub
        const int64_t rows = (int64_t) ks * max_left;
        const server_prefill_cap cap = oracle(ks, max_c, any_media, layout, 0);
        bool rows_fit = rows <= cap.enc_ub;
        if (!rows_fit && rows <= input.n_batch_max) {
            rows_fit = oracle(ks, max_c, any_media, layout, (int32_t) rows).enc_ub_left >= rows;
        }
        const int64_t cap_enc = std::min<int64_t>(input.n_batch_max, rows_fit ? std::max<int64_t>(rows, cap.enc_ub) : cap.enc_ub);
        CHECK_COND((int64_t) ks * (int64_t) max_t <= (int64_t) cap_enc);
    }

    for (int i = 0; i < K; ++i) {
        CHECK_COND(work_done[i] == input.slots[i].work_len());
        // (not inside an image: the planner skips such a checkpoint, e.g. the 4-token tail cut of a prompt that ends
        // with an image and a short template suffix)
        const auto & sd = input.slots[i];
        if (sd.needs_sys_ckpt() && !inside_media(sd, sd.swa_replay_len + std::max<int32_t>(0, sd.first_user_pos - sd.cached_tokens))) {
            CHECK_COND(has_ckpt[i]);
        }
        if (input.slots[i].dsv4_ced && dec_pending[i] > 0) {
            real_tokens_exec += clamp_dec(dec_pending[i]);
        }
    }
    CHECK_COND(real_tokens_exec == plan.cost.total_real_tokens);
}

// Brute-force minimal cost enumerator over discrete small problems (K <= 4) on batch subsets & chunking
// without dedup/ckpt, verifying exact global optimality against the DP/A* solver.
static int64_t brute_force_min_batch_passes(
        const server_prefill_plan_input & input,
        const server_prefill_oracle_fn  & oracle) {
    const int K = (int) input.slots.size();
    std::vector<int32_t> goal(K);
    for (int i = 0; i < K; ++i) {
        goal[i] = input.slots[i].work_len();
    }

    std::map<std::vector<int32_t>, std::pair<int64_t, int64_t>> memo;

    auto valid_adv = [&](int i, int32_t w0, int32_t t, bool solo) {
        const auto & s = input.slots[i];
        const int32_t w1 = w0 + t;
        if (t <= 0 || w1 > goal[i]) {
            return false;
        }
        for (const auto & sp : s.media_spans) {
            if (sp.start < w1 && sp.start + sp.len > w0) {
                if (sp.start < w0 || sp.start + sp.len > w1) {
                    return false;
                }
                if (!sp.mixable && (!solo || t != sp.len)) {
                    return false;
                }
            }
        }
        return true;
    };

    std::function<std::pair<int64_t, int64_t>(const std::vector<int32_t> &)> dfs =
        [&](const std::vector<int32_t> & cur) -> std::pair<int64_t, int64_t> {
            bool done = true;
            for (int i = 0; i < K; ++i) {
                if (cur[i] < goal[i]) {
                    done = false;
                    break;
                }
            }
            if (done) {
                return { 0, 0 };
            }
            auto it = memo.find(cur);
            if (it != memo.end()) {
                return it->second;
            }
            std::pair<int64_t, int64_t> best = { std::numeric_limits<int64_t>::max() / 4, 0 };

            // Enumerate all non-empty subsets of unfinished slots.
            std::vector<int> rem;
            for (int i = 0; i < K; ++i) {
                if (cur[i] < goal[i]) {
                    rem.push_back(i);
                }
            }
            const int M = (int) rem.size();
            for (int mask = 1; mask < (1 << M); ++mask) {
                std::vector<int> sub;
                for (int b = 0; b < M; ++b) {
                    if (mask & (1 << b)) {
                        sub.push_back(rem[b]);
                    }
                }
                const int ks = (int) sub.size();
                // Bounded recursive enumeration of steps t_j in sub.
                std::vector<int32_t> adv(ks, 0);
                std::function<void(int, int32_t)> enum_adv = [&](int pos, int32_t cur_max_c) {
                    if (pos == ks) {
                        int32_t max_t = 0;
                        int64_t sum_t = 0;
                        bool any_m = false;
                        std::vector<int32_t> nxt = cur;
                        for (int j = 0; j < ks; ++j) {
                            const int idx = sub[j];
                            max_t = std::max(max_t, adv[j]);
                            sum_t += adv[j];
                            nxt[idx] += adv[j];
                            for (const auto & sp : input.slots[idx].media_spans) {
                                if (sp.start < nxt[idx] && sp.start + sp.len > cur[idx]) {
                                    any_m = true;
                                }
                            }
                        }
                        const int32_t cap = std::min(input.n_batch_max, oracle(ks, cur_max_c, any_m, pass_layout(input, cur, sub), 0).enc_ub);
                        if ((int64_t) ks * max_t > (int64_t) cap) {
                            return;
                        }
                        auto sub_res = dfs(nxt);
                        const std::pair<int64_t, int64_t> cand = { 1 + sub_res.first, sum_t + sub_res.second };
                        if (cand < best) {
                            best = cand;
                        }
                        return;
                    }
                    const int idx = sub[pos];
                    const int32_t lim = goal[idx] - cur[idx];
                    for (int32_t t = 1; t <= lim; ++t) {
                        if (!valid_adv(idx, cur[idx], t, ks == 1)) {
                            continue;
                        }
                        adv[pos] = t;
                        const int32_t aft = std::max<int32_t>(0, (cur[idx] + t) - input.slots[idx].swa_replay_len);
                        const int32_t nc = input.slots[idx].cached_tokens + aft;
                        enum_adv(pos + 1, std::max(cur_max_c, nc));
                    }
                };
                enum_adv(0, 0);
            }
            memo[cur] = best;
            return best;
        };

    return dfs(std::vector<int32_t>(K, 0)).first;
}

static server_prefill_slot_desc make_slot(
        int32_t idx,
        int32_t total,
        int32_t cached = 0,
        int32_t swa_replay = 0,
        int32_t first_user_pos = -1,
        bool has_sys_ckpt = false,
        bool dsv4_ced = false) {
    server_prefill_slot_desc s;
    s.slot_idx       = idx;
    s.slot_id        = idx;
    s.cached_tokens  = cached;
    s.swa_replay_len = swa_replay;
    s.total_tokens   = total;
    s.first_user_pos = first_user_pos;
    s.has_sys_ckpt   = has_sys_ckpt;
    s.can_split      = true;
    s.has_media      = false;
    s.dsv4_ced       = dsv4_ced;
    return s;
}

static void test_brute_force_small_cases() {
    std::printf("Running brute-force planner optimality tests (K=1..3)...\n");

    // 1. Non-linear capacity drop-off: k=1 -> 12, k=2 -> 12 (6 each), k=3 -> 9 (3 each).
    auto oracle_nl = [](int32_t k, int32_t cells_end, bool /*media*/, const std::vector<int32_t> & /*layout*/, int32_t /*n_rows*/) -> server_prefill_cap {
        (void) cells_end;
        if (k == 1) { return { 12, 12 }; }
        if (k == 2) { return { 12, 12 }; }
        if (k == 3) { return { 9, 9 }; }
        return { k * 2, k * 2 };
    };

    {
        server_prefill_plan_input in;
        in.n_batch_max = 16;
        in.slots = { make_slot(0, 12), make_slot(1, 6), make_slot(2, 6) };
        const int64_t bf = brute_force_min_batch_passes(in, oracle_nl);
        const auto plan = server_prefill_plan_solve(in, oracle_nl);
        verify_plan_invariants(in, plan, oracle_nl);
        CHECK_COND(plan.cost.total_passes == bf);
    }

    // 2. Cell-bucket cliff oracle: at cells > 4096, k=2 enc_ub drops from 16 to 8.
    auto oracle_cliff = [](int32_t k, int32_t cells_end, bool /*media*/, const std::vector<int32_t> & /*layout*/, int32_t /*n_rows*/) -> server_prefill_cap {
        if (cells_end <= 4096) {
            return { k * 8, k * 8 };
        }
        return { k * 4, k * 4 };
    };
    {
        server_prefill_plan_input in;
        in.n_batch_max = 32;
        // Cached up to 4088, total 4100 (12 new tokens): crossing 4096 drops cap!
        in.slots = {
            make_slot(0, 4100, 4088, 0),
            make_slot(1, 4100, 4088, 0),
        };
        const int64_t bf = brute_force_min_batch_passes(in, oracle_cliff);
        const auto plan = server_prefill_plan_solve(in, oracle_cliff);
        verify_plan_invariants(in, plan, oracle_cliff);
        CHECK_COND(plan.cost.total_passes == bf);
    }

    // 3. Fused SWA replay + new tokens (replay doesn't increase cells_end past cached).
    auto oracle_rp = [](int32_t k, int32_t cells_end, bool /*media*/, const std::vector<int32_t> & /*layout*/, int32_t /*n_rows*/) -> server_prefill_cap {
        if (cells_end <= 4096) {
            return { k * 6, k * 6 };
        }
        return { k * 3, k * 3 };
    };
    {
        server_prefill_plan_input in;
        in.n_batch_max = 24;
        // Slot 0 has 6 replay tokens + 6 new tokens at 4090 cached (crosses 4096 only on new tokens).
        // Slot 1 has 4 replay + 4 new tokens at 4088 cached.
        in.slots = {
            make_slot(0, 4096, 4090, 6),
            make_slot(1, 4092, 4088, 4),
        };
        const int64_t bf = brute_force_min_batch_passes(in, oracle_rp);
        const auto plan = server_prefill_plan_solve(in, oracle_rp);
        verify_plan_invariants(in, plan, oracle_rp);
        CHECK_COND(plan.cost.total_passes == bf);
    }

    // 4. Mixed causal + non-causal media spans.
    {
        server_prefill_plan_input in;
        in.n_batch_max = 24;
        auto s0 = make_slot(0, 12);
        s0.has_media = true;
        s0.media_spans = { { 4, 4, false } }; // non-causal solo chunk at [4, 8)
        auto s1 = make_slot(1, 10);
        s1.has_media = true;
        s1.media_spans = { { 2, 3, true } }; // causal mixable chunk at [2, 5)
        in.slots = { s0, s1 };
        const int64_t bf = brute_force_min_batch_passes(in, oracle_nl);
        const auto plan = server_prefill_plan_solve(in, oracle_nl);
        verify_plan_invariants(in, plan, oracle_nl);
        CHECK_COND(plan.cost.total_passes == bf);
    }

    // 5. Exhaustive check on asymmetrical K=4 with oracle capacity drop-off.
    {
        auto oracle_k4 = [](int32_t k, int32_t /*c*/, bool /*m*/, const std::vector<int32_t> & /*layout*/, int32_t /*n_rows*/) -> server_prefill_cap {
            if (k == 1) { return { 10, 10 }; }
            if (k == 2) { return { 10, 10 }; }
            if (k == 3) { return { 9, 9 }; }
            return { 8, 8 };
        };
        server_prefill_plan_input in;
        in.n_batch_max = 16;
        in.slots = { make_slot(0, 7), make_slot(1, 5), make_slot(2, 3), make_slot(3, 2) };
        const int64_t bf = brute_force_min_batch_passes(in, oracle_k4);
        const auto plan = server_prefill_plan_solve(in, oracle_k4);
        verify_plan_invariants(in, plan, oracle_k4);
        CHECK_COND(plan.cost.total_passes == bf);
    }
    std::printf("  [PASS] brute-force optimality tests\n");
}

static void test_dsv41_planner_features() {
    std::printf("Running DS4.1 planner feature tests (dedup, sys-ckpt, CED, K=8)...\n");

    auto oracle_ds41 = [](int32_t k, int32_t cells_end, bool /*media*/, const std::vector<int32_t> & /*layout*/, int32_t /*n_rows*/) -> server_prefill_cap {
        const int32_t base_enc = (cells_end <= 32768) ? 8192 : (cells_end <= 131072 ? 6144 : 4096);
        const int32_t base_dec = (cells_end <= 65536) ? 4096 : 2048;
        const int32_t eu = std::max(k, (base_enc / k) * k);
        const int32_t du = std::max(k, (base_dec / k) * k);
        return { eu, du };
    };

    // A. Uncached shared prefix: long shared prefix (24000 tokens) across 4 slots -> dedup wins!
    {
        server_prefill_plan_input in;
        in.n_batch_max = 8192;
        for (int i = 0; i < 4; ++i) {
            in.slots.push_back(make_slot(i, 24500, 0, 0, -1, false, true));
        }
        in.shared_prefix.assign(4, std::vector<int32_t>(4, 24000));
        for (int i = 0; i < 4; ++i) {
            in.shared_prefix[i][i] = 24499;
        }
        const auto plan = server_prefill_plan_solve(in, oracle_ds41);
        verify_plan_invariants(in, plan, oracle_ds41);
        CHECK_COND(plan.used_dedup);
        auto in_nd = in;
        in_nd.shared_prefix.clear();
        const auto plan_nd = server_prefill_plan_solve(in_nd, oracle_ds41);
        CHECK_COND(plan.cost.total_real_tokens < plan_nd.cost.total_real_tokens);
        CHECK_COND(plan.cost.total_passes < plan_nd.cost.total_passes);
        // 3 enc (leader 24000) + 1 enc (4*500) + ceil(24500 / 1024)=24 dec = 28 passes vs 12+24=36 without dedup.
        CHECK_COND(plan.cost.total_passes == 28);
    }

    // B. Short shared prefix that fits alongside new tokens in ONE single ubatch: dedup MUST skip if it adds a pass!
    {
        server_prefill_plan_input in;
        in.n_batch_max = 8192;
        in.slots = {
            make_slot(0, 1200, 0, 0, -1, false, true),
            make_slot(1, 1200, 0, 0, -1, false, true),
        };
        in.shared_prefix = { { 1199, 800 }, { 800, 1199 } };
        const auto plan = server_prefill_plan_solve(in, oracle_ds41);
        verify_plan_invariants(in, plan, oracle_ds41);
        // Both fit in ONE combined 2400-token batch (1 enc + 1 dec = 2 passes),
        // whereas dedup would need leader(800 -> copy -> 2*400 = 2 enc passes + dec = 3 passes)!
        CHECK_COND(!plan.used_dedup);
        CHECK_COND(plan.cost.total_passes == 2);
    }

    // C. Multi-turn continuation dedup: leader already cached 24000 tokens, follower starts at 0.
    {
        server_prefill_plan_input in;
        in.n_batch_max = 8192;
        in.slots = {
            make_slot(0, 24500, 24000, 0, -1, false, true),
            make_slot(1, 24500,     0, 0, -1, false, true),
        };
        in.shared_prefix = { { 24499, 24000 }, { 24000, 24499 } };
        const auto plan = server_prefill_plan_solve(in, oracle_ds41);
        verify_plan_invariants(in, plan, oracle_ds41);
        CHECK_COND(plan.used_dedup);
        CHECK_COND(plan.steps[0].type == SERVER_PREFILL_STEP_DEDUP_COPY);
        CHECK_COND(plan.cost.total_real_tokens == 2000);
    }

    // D. System prompt checkpoint: <= 16 skips interrupting ckpt; > 16 creates ONE merged STEP_CED_FLUSH_CKPT.
    {
        server_prefill_plan_input in_short;
        in_short.n_batch_max = 8192;
        in_short.slots = {
            make_slot(0, 2000, 0, 0, 14, false, true),
            make_slot(1, 2000, 0, 0, 16, false, true),
        };
        const auto p_short = server_prefill_plan_solve(in_short, oracle_ds41);
        verify_plan_invariants(in_short, p_short, oracle_ds41);
        for (const auto & st : p_short.steps) {
            CHECK_COND(st.type != SERVER_PREFILL_STEP_CED_FLUSH_CKPT);
        }

        server_prefill_plan_input in_sys;
        in_sys.n_batch_max = 8192;
        in_sys.slots = {
            make_slot(0, 4000, 0, 0, 1500, false, true),
            make_slot(1, 4000, 0, 0, 1500, false, true),
        };
        const auto p_sys = server_prefill_plan_solve(in_sys, oracle_ds41);
        verify_plan_invariants(in_sys, p_sys, oracle_ds41);
        int ckpt_steps = 0;
        for (const auto & st : p_sys.steps) {
            if (st.type == SERVER_PREFILL_STEP_CED_FLUSH_CKPT) {
                ++ckpt_steps;
                CHECK_COND(st.slot_idxs.size() == 2); // merged single flush for both!
            }
        }
        CHECK_COND(ckpt_steps == 1);
    }

    // F. ced_tail_cap clamping & exact decoder real token counting.
    {
        server_prefill_plan_input in;
        in.n_batch_max  = 8192;
        in.ced_tail_cap = 2546;
        in.slots = { make_slot(0, 10000, 0, 0, -1, false, true) };
        const auto p = server_prefill_plan_solve(in, oracle_ds41);
        verify_plan_invariants(in, p, oracle_ds41);
        // 2 encoder passes (8192 + 1808) + 1 clamped decoder pass (2546 <= 4096) = 3 passes, 12546 real tokens.
        CHECK_COND(p.cost.total_passes == 3);
        CHECK_COND(p.cost.total_real_tokens == 12546);
    }

    // G. Production task 503/504 scenario: two 3228/3226 prompts sharing 3199-token system prompt deduplicate cleanly.
    {
        auto oracle_prod = [](int32_t k, int32_t /*cells_end*/, bool /*media*/, const std::vector<int32_t> & /*layout*/, int32_t /*n_rows*/) -> server_prefill_cap {
            return { (8192 / k) * k, (5104 / k) * k };
        };
        server_prefill_plan_input in;
        in.n_batch_max  = 8192;
        in.ced_tail_cap = 2546;
        in.slots = {
            make_slot(0, 3228, 0, 0, 3199, false, true),
            make_slot(1, 3226, 0, 0, 3199, false, true),
        };
        in.shared_prefix = { { 3227, 3199 }, { 3199, 3227 } };
        const auto p = server_prefill_plan_solve(in, oracle_prod);
        verify_plan_invariants(in, p, oracle_prod);
        CHECK_COND(p.used_dedup);
        CHECK_COND(p.cost.total_passes == 4);
        CHECK_COND(p.cost.total_real_tokens == 5857);

        auto in_nd = in;
        in_nd.shared_prefix.clear();
        const auto p_nd = server_prefill_plan_solve(in_nd, oracle_prod);
        verify_plan_invariants(in_nd, p_nd, oracle_prod);
        CHECK_COND(p_nd.cost.total_passes == 4);
        CHECK_COND(p_nd.cost.total_real_tokens == 11602);
    }

    // E. K = 8 scaling & asymmetric SWA replay + causal media + sys ckpt performance test.
    {
        server_prefill_plan_input in8;
        in8.n_batch_max = 8192;
        for (int i = 0; i < 8; ++i) {
            auto s = make_slot(i, 6000 + i * 1200, i % 2 ? 3000 : 0, i % 2 ? 4374 : 0, 1800, i % 2 == 1, true);
            if (i == 2) {
                s.has_media = true;
                s.media_spans = { { 1900, 256, true } };
            }
            in8.slots.push_back(std::move(s));
        }
        // CPU time, with room for a loaded machine (ctest -j, busy hyperthread siblings): about 150 ms alone. the
        // bound catches a search that blows up, not small slowdowns
        const std::clock_t t0 = std::clock();
        const auto p8 = server_prefill_plan_solve(in8, oracle_ds41);
        const long long dt_ms = (long long) ((std::clock() - t0) * 1000 / CLOCKS_PER_SEC);
        verify_plan_invariants(in8, p8, oracle_ds41);
        CHECK_COND(dt_ms < 1000);
        std::printf("  [PASS] K=8 mixed SWA+replay+media+sys-ckpt solved in %lld ms (%lld passes)\n",
                (long long) dt_ms, (long long) p8.cost.total_passes);
    }
}

// Exact O(L_tot) reference DP matching llama_context::ced_flush_decoder_run() (flush_run).
static server_prefill_cost ref_decoder_flush_cost(
        const std::vector<int32_t> & deferred_lens,
        const std::vector<int32_t> & cells_end,
        int32_t                      ced_tail_cap,
        const server_prefill_oracle_fn & oracle) {
    struct stream_t {
        int32_t len;
        int32_t cells;
    };
    std::vector<stream_t> st;
    for (size_t i = 0; i < deferred_lens.size(); ++i) {
        if (deferred_lens[i] > 0) {
            const int32_t len = ced_tail_cap > 0 ? std::min(deferred_lens[i], ced_tail_cap) : deferred_lens[i];
            st.push_back({ len, cells_end[i] });
        }
    }
    server_prefill_cost out;
    if (st.empty()) {
        return out;
    }
    const int32_t k = (int32_t) st.size();
    int32_t L_tot = 0;
    int32_t max_c = 0;
    int64_t real_sum = 0;
    for (const auto & s : st) {
        L_tot = std::max(L_tot, s.len);
        max_c = std::max(max_c, s.cells);
        real_sum += s.len;
    }
    const int32_t dec_ub = std::max<int32_t>(k, oracle(k, max_c, false, {}, 0).dec_ub);

    auto active_span_k = [&](int32_t ce) -> int32_t {
        int32_t i_lo = k;
        int32_t i_hi = -1;
        for (int32_t i = 0; i < k; ++i) {
            const int32_t off = L_tot - st[i].len;
            if (off < ce) {
                i_lo = std::min(i_lo, i);
                i_hi = std::max(i_hi, i);
            }
        }
        return i_hi >= i_lo ? (i_hi - i_lo + 1) : 1;
    };

    struct node_t {
        int64_t chunks = std::numeric_limits<int64_t>::max() / 4;
        int64_t work   = std::numeric_limits<int64_t>::max() / 4;
    };
    std::vector<node_t> dp(L_tot + 1);
    dp[0] = { 0, 0 };
    for (int32_t ce = 1; ce <= L_tot; ++ce) {
        const int32_t k_c = active_span_k(ce);
        const int32_t C_c = std::max<int32_t>(1, dec_ub / k_c);
        const int32_t lo_cb = ce > C_c ? ce - C_c : 0;
        for (int32_t cb = lo_cb; cb < ce; ++cb) {
            const node_t cand = { dp[cb].chunks + 1, dp[cb].work + (int64_t) (ce - cb) * (int64_t) k_c };
            if (cand.chunks < dp[ce].chunks || (cand.chunks == dp[ce].chunks && cand.work <= dp[ce].work)) {
                dp[ce] = cand;
            }
        }
    }
    out.total_passes      = dp[L_tot].chunks;
    out.total_real_tokens = real_sum;
    out.total_padded_rows = std::max<int64_t>(0, dp[L_tot].work - real_sum);
    return out;
}

// Brute-force minimal cost enumerator including CED right-aligned decoder flushes.
static int64_t brute_force_min_ced_passes(
        const server_prefill_plan_input & input,
        const server_prefill_oracle_fn  & oracle) {
    const int K = (int) input.slots.size();
    std::vector<int32_t> goal(K);
    for (int i = 0; i < K; ++i) {
        goal[i] = input.slots[i].work_len();
    }

    std::map<std::vector<int32_t>, std::pair<int64_t, int64_t>> memo;

    auto valid_adv = [&](int i, int32_t w0, int32_t t, bool solo) {
        const auto & s = input.slots[i];
        const int32_t w1 = w0 + t;
        if (t <= 0 || w1 > goal[i]) {
            return false;
        }
        for (const auto & sp : s.media_spans) {
            if (sp.start < w1 && sp.start + sp.len > w0) {
                if (sp.start < w0 || sp.start + sp.len > w1) {
                    return false;
                }
                if (!sp.mixable && (!solo || t != sp.len)) {
                    return false;
                }
            }
        }
        return true;
    };

    std::function<std::pair<int64_t, int64_t>(const std::vector<int32_t> &)> dfs =
        [&](const std::vector<int32_t> & cur) -> std::pair<int64_t, int64_t> {
            bool done = true;
            for (int i = 0; i < K; ++i) {
                if (cur[i] < goal[i]) {
                    done = false;
                    break;
                }
            }
            if (done) {
                return { 0, 0 };
            }
            auto it = memo.find(cur);
            if (it != memo.end()) {
                return it->second;
            }
            std::pair<int64_t, int64_t> best = { std::numeric_limits<int64_t>::max() / 4, 0 };

            std::vector<int> rem;
            for (int i = 0; i < K; ++i) {
                if (cur[i] < goal[i]) {
                    rem.push_back(i);
                }
            }
            const int M = (int) rem.size();
            for (int mask = 1; mask < (1 << M); ++mask) {
                std::vector<int> sub;
                for (int b = 0; b < M; ++b) {
                    if (mask & (1 << b)) {
                        sub.push_back(rem[b]);
                    }
                }
                const int ks = (int) sub.size();
                std::vector<int32_t> adv(ks, 0);
                std::function<void(int, int32_t)> enum_adv = [&](int pos, int32_t cur_max_c) {
                    if (pos == ks) {
                        int32_t max_t = 0;
                        int64_t sum_t = 0;
                        bool any_m = false;
                        std::vector<int32_t> nxt = cur;
                        std::vector<int32_t> fl(K, 0);
                        std::vector<int32_t> ce(K, 0);
                        bool any_ced_finish = false;
                        for (int j = 0; j < ks; ++j) {
                            const int idx = sub[j];
                            max_t = std::max(max_t, adv[j]);
                            sum_t += adv[j];
                            nxt[idx] += adv[j];
                            for (const auto & sp : input.slots[idx].media_spans) {
                                if (sp.start < nxt[idx] && sp.start + sp.len > cur[idx]) {
                                    any_m = true;
                                }
                            }
                            if (input.slots[idx].dsv4_ced && nxt[idx] == goal[idx]) {
                                any_ced_finish = true;
                                fl[idx] = input.slots[idx].deferred_tokens + nxt[idx];
                                const int32_t aft = std::max<int32_t>(0, nxt[idx] - input.slots[idx].swa_replay_len);
                                ce[idx] = input.slots[idx].cached_tokens + aft;
                            }
                        }
                        const int32_t cap = std::min(input.n_batch_max, oracle(ks, cur_max_c, any_m, pass_layout(input, cur, sub), 0).enc_ub);
                        if ((int64_t) ks * max_t > (int64_t) cap) {
                            return;
                        }
                        server_prefill_cost dec_c;
                        if (any_ced_finish) {
                            dec_c = ref_decoder_flush_cost(fl, ce, input.ced_tail_cap, oracle);
                        }
                        auto sub_res = dfs(nxt);
                        const std::pair<int64_t, int64_t> cand = {
                            1 + dec_c.total_passes + sub_res.first,
                            sum_t + dec_c.total_real_tokens + sub_res.second
                        };
                        if (cand < best) {
                            best = cand;
                        }
                        return;
                    }
                    const int idx = sub[pos];
                    const int32_t lim = goal[idx] - cur[idx];
                    for (int32_t t = 1; t <= lim; ++t) {
                        if (!valid_adv(idx, cur[idx], t, ks == 1)) {
                            continue;
                        }
                        adv[pos] = t;
                        const int32_t aft = std::max<int32_t>(0, (cur[idx] + t) - input.slots[idx].swa_replay_len);
                        const int32_t nc = input.slots[idx].cached_tokens + aft;
                        enum_adv(pos + 1, std::max(cur_max_c, nc));
                    }
                };
                enum_adv(0, 0);
            }
            memo[cur] = best;
            return best;
        };

    return dfs(std::vector<int32_t>(K, 0)).first;
}

static void test_ced_sync_and_regressions() {
    std::printf("Running CED synchronized end-pass & regression tests (H, I, J)...\n");

    // H. Exact 7-slot production regression from user log:
    // Must defer all 7 decoders until a single merged end flush (2 enc + 1 dec = 3 passes),
    // and maintain Bellman consistency across step 0 -> step 1 re-solve.
    {
        auto oracle_log7 = [](int32_t k, int32_t /*cells_end*/, bool /*media*/, const std::vector<int32_t> & /*layout*/, int32_t /*n_rows*/) -> server_prefill_cap {
            return { (6800 / k) * k, (10240 / k) * k };
        };
        struct log_slot_cfg {
            int32_t id;
            int32_t cached;
            int32_t total;
            int32_t img_start;
            int32_t img_len;
        };
        const log_slot_cfg cfgs[7] = {
            { 0, 3425, 4097, 44,  622 },
            { 1, 5886, 6945, 43, 1010 },
            { 2, 3445, 4126, 43,  632 },
            { 4, 3299, 3980, 43,  632 },
            { 5, 3350, 4016, 42,  618 },
            { 6, 3339, 4006, 43,  618 },
            { 7, 3544, 4224, 42,  632 },
        };
        server_prefill_plan_input in;
        in.n_batch_max  = 8192;
        in.ced_tail_cap = 5081;
        for (int i = 0; i < 7; ++i) {
            auto s = make_slot(i, cfgs[i].total, cfgs[i].cached, 0, -1, true, true);
            s.slot_id     = cfgs[i].id;
            s.has_media   = true;
            s.media_spans = { { cfgs[i].img_start, cfgs[i].img_len, true } };
            in.slots.push_back(std::move(s));
        }

        const auto plan = server_prefill_plan_solve(in, oracle_log7);
        verify_plan_invariants(in, plan, oracle_log7);
        CHECK_COND(plan.cost.total_passes == 3);
        CHECK_COND(plan.steps.size() == 2);
        CHECK_COND(!plan.steps[0].need_output);
        CHECK_COND(plan.steps[1].slot_idxs.size() == 7);

        // Bellman consistency: apply step 0, re-solve, and verify step 1 takes 1 enc + 1 dec = 2 passes.
        server_prefill_plan_input in2 = in;
        const auto & st0 = plan.steps[0];
        for (size_t j = 0; j < st0.slot_idxs.size(); ++j) {
            const int idx = st0.slot_idxs[j];
            const int32_t adv = st0.n_tokens_per[j];
            auto & sl = in2.slots[idx];
            sl.cached_tokens   += adv;
            sl.deferred_tokens += adv;
            CHECK_COND(sl.cached_tokens < sl.total_tokens);
            std::vector<server_prefill_media_span> rem;
            for (const auto & sp : sl.media_spans) {
                if (sp.start >= adv) {
                    auto ns = sp;
                    ns.start -= adv;
                    rem.push_back(ns);
                }
            }
            sl.media_spans = std::move(rem);
            sl.has_media   = !sl.media_spans.empty();
        }
        const auto plan2 = server_prefill_plan_solve(in2, oracle_log7);
        verify_plan_invariants(in2, plan2, oracle_log7);
        CHECK_COND(plan2.cost.total_passes == 2);
        CHECK_COND(plan2.steps.size() == 1);
        CHECK_COND(plan2.steps[0].slot_idxs.size() == 7);
    }

    // I. Brute-force CED optimality tests including decoder flushes (K=2..4).
    {
        auto oracle_ced_bigdec = [](int32_t k, int32_t /*c*/, bool /*m*/, const std::vector<int32_t> & /*layout*/, int32_t /*n_rows*/) -> server_prefill_cap {
            return { (12 / k) * k, (36 / k) * k };
        };
        server_prefill_plan_input in1;
        in1.n_batch_max = 16;
        in1.slots = {
            make_slot(0, 10, 0, 0, -1, false, true),
            make_slot(1,  4, 0, 0, -1, false, true),
            make_slot(2,  4, 0, 0, -1, false, true),
        };
        const int64_t bf1 = brute_force_min_ced_passes(in1, oracle_ced_bigdec);
        const auto p1 = server_prefill_plan_solve(in1, oracle_ced_bigdec);
        verify_plan_invariants(in1, p1, oracle_ced_bigdec);
        CHECK_COND(p1.cost.total_passes == bf1);
        CHECK_COND(p1.cost.total_passes == 3); // 2 enc + 1 merged dec

        auto oracle_ced_smalldec = [](int32_t k, int32_t /*c*/, bool /*m*/, const std::vector<int32_t> & /*layout*/, int32_t /*n_rows*/) -> server_prefill_cap {
            return { (12 / k) * k, (6 / k) * k };
        };
        server_prefill_plan_input in2;
        in2.n_batch_max = 16;
        in2.slots = {
            make_slot(0, 10, 0, 0, -1, false, true),
            make_slot(1,  6, 0, 0, -1, false, true),
            make_slot(2,  4, 0, 0, -1, false, true),
        };
        const int64_t bf2 = brute_force_min_ced_passes(in2, oracle_ced_smalldec);
        const auto p2 = server_prefill_plan_solve(in2, oracle_ced_smalldec);
        verify_plan_invariants(in2, p2, oracle_ced_smalldec);
        CHECK_COND(p2.cost.total_passes == bf2);

        // CED with causal + non-causal media and cell-bucket cliff.
        auto oracle_ced_cliff = [](int32_t k, int32_t cells_end, bool /*m*/, const std::vector<int32_t> & /*layout*/, int32_t /*n_rows*/) -> server_prefill_cap {
            if (cells_end <= 4096) {
                return { k * 6, k * 12 };
            }
            return { k * 3, k * 6 };
        };
        server_prefill_plan_input in3;
        in3.n_batch_max = 24;
        auto s0 = make_slot(0, 4100, 4090, 0, -1, false, true);
        s0.has_media = true;
        s0.media_spans = { { 2, 3, true } };
        auto s1 = make_slot(1, 4098, 4090, 0, -1, false, true);
        s1.has_media = true;
        s1.media_spans = { { 4, 3, false } };
        auto s2 = make_slot(2, 4096, 4090, 0, -1, false, true);
        in3.slots = { s0, s1, s2 };
        const int64_t bf3 = brute_force_min_ced_passes(in3, oracle_ced_cliff);
        const auto p3 = server_prefill_plan_solve(in3, oracle_ced_cliff);
        verify_plan_invariants(in3, p3, oracle_ced_cliff);
        CHECK_COND(p3.cost.total_passes == bf3);

        // Asymmetric K=4 CED optimality.
        auto oracle_ced_k4 = [](int32_t k, int32_t /*c*/, bool /*m*/, const std::vector<int32_t> & /*layout*/, int32_t /*n_rows*/) -> server_prefill_cap {
            int32_t eu = 8;
            if (k == 1 || k == 2) { eu = 10; }
            else if (k == 3) { eu = 9; }
            return { eu, (24 / k) * k };
        };
        server_prefill_plan_input in4;
        in4.n_batch_max = 16;
        in4.slots = {
            make_slot(0, 7, 0, 0, -1, false, true),
            make_slot(1, 5, 0, 0, -1, false, true),
            make_slot(2, 3, 0, 0, -1, false, true),
            make_slot(3, 2, 0, 0, -1, false, true),
        };
        const int64_t bf4 = brute_force_min_ced_passes(in4, oracle_ced_k4);
        const auto p4 = server_prefill_plan_solve(in4, oracle_ced_k4);
        verify_plan_invariants(in4, p4, oracle_ced_k4);
        CHECK_COND(p4.cost.total_passes == bf4);
    }

    // J. Exact eval_decoder_flush_cost vs O(L_tot) reference DP (cross-breakpoint & non-contiguous span).
    {
        // Cross-breakpoint chunking: L_tot = 1059, stream 1 = 681 -> bp = 378, dec_ub = 1200 -> S_2 = 600.
        // Optimal 2 chunks [0, 459) (crosses bp=378 with dist=459 <= S_2=600) + [459, 1059) (k=2).
        auto oracle_j1 = [](int32_t k, int32_t /*c*/, bool /*m*/, const std::vector<int32_t> & /*layout*/, int32_t /*n_rows*/) -> server_prefill_cap {
            return { 8192, (1200 / k) * k };
        };
        server_prefill_plan_input inj1;
        inj1.n_batch_max = 8192;
        inj1.slots = {
            make_slot(0, 1059, 0, 0, -1, false, true),
            make_slot(1,  681, 0, 0, -1, false, true),
        };
        const auto pj1 = server_prefill_plan_solve(inj1, oracle_j1);
        verify_plan_invariants(inj1, pj1, oracle_j1);
        const auto ref1 = ref_decoder_flush_cost({ 1059, 681 }, { 1059, 681 }, 0, oracle_j1);
        CHECK_COND(pj1.steps.size() == 1);
        CHECK_COND(pj1.cost.total_passes == 1 + ref1.total_passes);
        CHECK_COND(pj1.cost.total_padded_rows == (2 * 1059 - (1059 + 681)) + ref1.total_padded_rows);

        // Non-contiguous active span [1000, 100, 1000]: stream 1 is padded even though middle stream has len 100.
        auto oracle_j2 = [](int32_t k, int32_t /*c*/, bool /*m*/, const std::vector<int32_t> & /*layout*/, int32_t /*n_rows*/) -> server_prefill_cap {
            return { 8192, (900 / k) * k };
        };
        server_prefill_plan_input inj2;
        inj2.n_batch_max = 8192;
        inj2.slots = {
            make_slot(0, 1000, 0, 0, -1, false, true),
            make_slot(1,  100, 0, 0, -1, false, true),
            make_slot(2, 1000, 0, 0, -1, false, true),
        };
        const auto pj2 = server_prefill_plan_solve(inj2, oracle_j2);
        verify_plan_invariants(inj2, pj2, oracle_j2);
        const auto ref2 = ref_decoder_flush_cost({ 1000, 100, 1000 }, { 1000, 100, 1000 }, 0, oracle_j2);
        CHECK_COND(pj2.steps.size() == 1);
        CHECK_COND(pj2.cost.total_passes == 1 + ref2.total_passes);
        CHECK_COND(pj2.cost.total_padded_rows == (3 * 1000 - 2100) + ref2.total_padded_rows);
    }

    // K. Capped non-monotonic reservation oracle: prevents upward jump above reserved n_ubatch (no tiny slivers).
    {
        auto oracle_nonmono = [](int32_t /*k*/, int32_t cells_end, bool /*media*/, const std::vector<int32_t> & /*layout*/, int32_t /*n_rows*/) -> server_prefill_cap {
            if (cells_end <= 118784) { return { 6144, 2552 }; }
            if (cells_end <= 122880) { return { 5120, 2552 }; }
            if (cells_end <= 131072) { return { 6144, 2552 }; }
            if (cells_end <= 143360) { return { 5632, 2552 }; }
            if (cells_end <= 155648) { return { 5888, 2552 }; }
            if (cells_end <= 184320) { return { 6144, 2552 }; } // capped at active reservation (was 6400/6656 uncapped)
            if (cells_end <= 192512) { return { 5888, 2552 }; }
            if (cells_end <= 204800) { return { 5632, 2552 }; }
            if (cells_end <= 217088) { return { 5376, 2552 }; }
            if (cells_end <= 237568) { return { 5120, 2552 }; }
            if (cells_end <= 245760) { return { 4864, 2552 }; }
            if (cells_end <= 258048) { return { 4608, 2552 }; }
            return { 4352, 2552 };
        };
        server_prefill_plan_input ink;
        ink.n_batch_max = 8192;
        ink.ced_tail_cap = 5094;
        ink.slots = { make_slot(0, 271722, 105154, 0, 271721, false, true) };
        const auto pk = server_prefill_plan_solve(ink, oracle_nonmono);
        verify_plan_invariants(ink, pk, oracle_nonmono);
        int32_t pos = 105154;
        for (const auto & st : pk.steps) {
            if (st.type != SERVER_PREFILL_STEP_BATCH) {
                continue;
            }
            const int32_t t = st.n_tokens_per[0];
            if (pos + t <= 184320) {
                CHECK_COND(t <= 6144);
            }
            if (pos + t < 271721) {
                CHECK_COND(t >= 1024);
            }
            pos += t;
        }
    }

    std::printf("  [PASS] CED sync & regression tests\n");
}

static void test_glm5_planner_features() {
    std::printf("Running GLM-5.3 planner feature tests (free_ckpt, uneven packing, dedup)...\n");

    auto oracle_glm5 = [](int32_t k, int32_t cells_end, bool /*media*/, const std::vector<int32_t> & /*layout*/, int32_t /*n_rows*/) -> server_prefill_cap {
        const int32_t base_enc = (cells_end <= 16384) ? 2048 : 1024;
        const int32_t eu = std::max(k, (base_enc / k) * k);
        return { eu, eu };
    };

    // 1. free_ckpt without dsv4_ced: emits SERVER_PREFILL_STEP_CED_FLUSH_CKPT at 0 extra pass cost.
    {
        server_prefill_plan_input in;
        in.n_batch_max = 2048;
        auto s0 = make_slot(0, 2500, 0, 0, 1200, false, false);
        s0.free_ckpt = true;
        in.slots = { s0 };
        const auto plan = server_prefill_plan_solve(in, oracle_glm5);
        verify_plan_invariants(in, plan, oracle_glm5);
        bool saw_ckpt = false;
        int64_t batch_passes = 0;
        for (const auto & st : plan.steps) {
            if (st.type == SERVER_PREFILL_STEP_CED_FLUSH_CKPT) {
                saw_ckpt = true;
            } else if (st.type == SERVER_PREFILL_STEP_BATCH) {
                batch_passes++;
            }
        }
        CHECK_COND(saw_ckpt);
        // Zero CED flush pass cost: total_passes equals pure encoder batch passes (1200 + 1300 = 2 passes at <=16384).
        CHECK_COND(plan.cost.total_passes == batch_passes);
        CHECK_COND(plan.cost.total_passes == 2);
        CHECK_COND(plan.cost.total_real_tokens == 2500);
    }

    // 2. Uneven GLM-5.3 packing minimizes passes using subset selection and trailing-pad ubatches.
    {
        // (a) s0=2500, s1=600 at n_batch_max=2048 -> 2 passes (vs 3 sequential: [2048,1024] + [452,600] or [1476,0] + [1024,600]).
        server_prefill_plan_input in;
        in.n_batch_max = 2048;
        in.slots = {
            make_slot(0, 2500, 0, 0, -1, false, false),
            make_slot(1,  600, 0, 0, -1, false, false),
        };
        const auto plan = server_prefill_plan_solve(in, oracle_glm5);
        verify_plan_invariants(in, plan, oracle_glm5);
        CHECK_COND(plan.cost.total_passes == 2);
        const auto & last = plan.steps.back();
        CHECK_COND(last.type == SERVER_PREFILL_STEP_BATCH);
        CHECK_COND(last.slot_idxs.size() == 2);
        CHECK_COND(last.need_output);
    }
    {
        // (b) s0=800, s1=600 at n_batch_max=2048 -> 1 padded pass (k=2 cap=1024 covers both).
        server_prefill_plan_input in;
        in.n_batch_max = 2048;
        in.slots = {
            make_slot(0, 800, 0, 0, -1, false, false),
            make_slot(1, 600, 0, 0, -1, false, false),
        };
        const auto plan = server_prefill_plan_solve(in, oracle_glm5);
        verify_plan_invariants(in, plan, oracle_glm5);
        CHECK_COND(plan.cost.total_passes == 1);
        CHECK_COND(plan.steps.size() == 1);
        CHECK_COND(plan.steps[0].slot_idxs.size() == 2);
        CHECK_COND(plan.steps[0].need_output);
    }

    // 3. Shared-prefix DEDUP_COPY with free_ckpt across K=4 slots.
    {
        server_prefill_plan_input in;
        in.n_batch_max = 2048;
        for (int i = 0; i < 4; ++i) {
            auto s = make_slot(i, 4200 + 50 * i, 0, 0, 1500, false, false);
            s.free_ckpt = true;
            in.slots.push_back(s);
        }
        in.shared_prefix.assign(4, std::vector<int32_t>(4, 4000));
        for (int i = 0; i < 4; ++i) {
            in.shared_prefix[i][i] = 4200 + 50 * i - 1;
        }
        const auto plan = server_prefill_plan_solve(in, oracle_glm5);
        verify_plan_invariants(in, plan, oracle_glm5);
        CHECK_COND(plan.used_dedup);
        // Leader processes 4000 tokens in 2 passes (1500 + ckpt + 2500/2048 -> 3 passes) + DEDUP_COPY + 1 synced tail pass.
        CHECK_COND(plan.cost.total_real_tokens < 4200 * 4);
    }

    std::printf("  [PASS] GLM-5.3 planner feature tests\n");
}

} // namespace

static void test_measured_costs() {
    std::printf("Running measured pass cost tests (timing fit, short passes first)...\n");

    // 1. the fit recovers fixed + per row from passes of different sizes; an unmeasured kind takes the closest one
    {
        server_prefill_timing tm;
        CHECK_COND(tm.costs(32, 32, false).full.fixed_us == SERVER_PREFILL_PASS_US_UNKNOWN);
        for (int64_t rows : { 100, 400, 800, 1600, 200, 1200 }) {
            tm.add(rows, SERVER_PREFILL_PASS_FULL, false, 2000000 + 3000*rows);
        }
        for (int64_t rows : { 8, 16, 32, 12 }) {
            tm.add(rows, SERVER_PREFILL_PASS_SHORT, false, 100000 + 2000*rows);
        }
        const auto c = tm.costs(32, 32, false);
        CHECK_COND(std::abs(c.full.fixed_us - 2000000) < 20000);
        CHECK_COND(std::abs(c.full.row_us - 3000.0) < 30.0);
        CHECK_COND(std::abs(c.short_pass.fixed_us - 100000) < 2000);
        CHECK_COND(c.short_late.fixed_us == c.short_pass.fixed_us); // not measured: as before a full pass
        CHECK_COND(c.short_rows == 32);
    }

    // 2. three cached chats with a 4-token turn and a new 208-token prompt: one padded pass (832 rows) without
    //    measurements; with them, a short pass of the turns first (on the GPU tier), then the prompt alone
    auto oracle = [](int32_t k, int32_t /*cells_end*/, bool /*media*/, const std::vector<int32_t> & /*layout*/, int32_t /*n_rows*/) -> server_prefill_cap {
        const int32_t eu = std::max(k, (2048 / k) * k);
        return { eu, eu };
    };
    server_prefill_plan_input in;
    in.n_batch_max = 2048;
    in.slots = { make_slot(0, 1004, 1000), make_slot(1, 1004, 1000), make_slot(2, 208), make_slot(3, 1004, 1000) };
    {
        const auto plan = server_prefill_plan_solve(in, oracle);
        verify_plan_invariants(in, plan, oracle);
        CHECK_COND(plan.cost.total_passes == 1);
        CHECK_COND(plan.cost.est_us == SERVER_PREFILL_PASS_US_UNKNOWN);
    }
    {
        in.costs.full       = { 20000000, 20000.0 };
        in.costs.short_pass = {   300000,  5000.0 };
        in.costs.short_late = {  1500000,  8000.0 };
        in.costs.short_rows = 32;
        const auto plan = server_prefill_plan_solve(in, oracle);
        verify_plan_invariants(in, plan, oracle);
        CHECK_COND(plan.cost.total_passes == 2);
        CHECK_COND(plan.full_seen);
        const auto & st = plan.steps.front();
        CHECK_COND(st.type == SERVER_PREFILL_STEP_BATCH);
        // the new prompt puts 4 of its tokens in the short pass too (4 x 4 rows, no padding)
        CHECK_COND(st.slot_idxs == std::vector<int32_t>({ 0, 1, 2, 3 }));
        CHECK_COND(st.n_tokens_per == std::vector<int32_t>({ 4, 4, 4, 4 }));
        CHECK_COND(plan.cost.est_us == 300000 + 5000*16 + 20000000 + 20000*204);
    }
    // 3. after a full pass of these prompts (the tier gave its memory to it) a short pass costs more: padded again
    {
        in.costs.full_seen  = true;
        in.costs.short_late = { 15000000, 8000.0 }; // 15.1 + 24.1 s vs 20 + 16.6 s padded
        const auto plan = server_prefill_plan_solve(in, oracle);
        verify_plan_invariants(in, plan, oracle);
        CHECK_COND(plan.cost.total_passes == 1);
    }
    // 4. no tier (a fresh server): small passes run on the CPU path of the stream. Not measured yet (cpu_rows 0) they
    //    cost a full pass: one padded pass; measured, the turns go first as a CPU path pass, then the prompt
    {
        in.costs.full_seen  = false;
        in.costs.short_rows = 0;
        in.costs.cpu_rows   = 0;
        in.costs.cpu_pass   = { 2600000, 100000.0 };
        auto plan = server_prefill_plan_solve(in, oracle);
        verify_plan_invariants(in, plan, oracle);
        CHECK_COND(plan.cost.total_passes == 1);
        CHECK_COND(plan.cost.est_us == 20000000 + 20000*832);
        in.costs.cpu_rows = 32;
        plan = server_prefill_plan_solve(in, oracle);
        verify_plan_invariants(in, plan, oracle);
        CHECK_COND(plan.cost.total_passes == 2);
        // a row costs more on the CPU path than in the full pass: the new prompt stays out of it (unlike case 2). The
        // order of the two passes costs the same (a CPU path pass is priced the same after a full pass)
        const auto & st = plan.steps[plan.steps[0].slot_idxs.size() == 3 ? 0 : 1];
        CHECK_COND(st.type == SERVER_PREFILL_STEP_BATCH);
        CHECK_COND(st.slot_idxs == std::vector<int32_t>({ 0, 1, 3 }));
        CHECK_COND(st.n_tokens_per == std::vector<int32_t>({ 4, 4, 4 }));
        CHECK_COND(plan.cost.est_us == 2600000 + 100000*12 + 20000000 + 20000*208);
        // the CPU path is slow per row: padding wins again
        in.costs.cpu_pass = { 2600000, 1500000.0 };
        plan = server_prefill_plan_solve(in, oracle);
        verify_plan_invariants(in, plan, oracle);
        CHECK_COND(plan.cost.total_passes == 1);
    }
    std::printf("  [PASS] measured pass cost tests\n");
}

// the KV the other slots hold at a pass decides what it fits (LLAMA_KV_GROW, a stream per sequence): the owner's GLM
// batch after an unsuspend (2026-12-19). 8 slots with ~3000 cached tokens each get 39 tokens, a 1302-token image and 4
// tokens. A 4-wide pass of the images fits while the other 4 slots hold their cached tokens (5208 of 5224 rows), not
// once 4 slots are done (5036 rows): planned with the KV as it is now, the plan was a CPU path pass of the 39 tokens of
// all 8 and two 4-wide passes, and the second became two passes (98.8 s instead of ~84 s)
static void test_kv_layout() {
    std::printf("Running KV layout tests (the other slots' cells at each pass)...\n");

    // calibrated on the owner's log: ~17.5 KiB of KV per cell (the MTP draft included), ~0.48 MiB of compute buffer
    // per row; the pass maps 16384 cells per sequence, the others what they hold (256-padded)
    auto cap_of = [](int32_t k, const std::vector<int32_t> & layout) -> server_prefill_cap {
        int64_t cells = 16384LL*k;
        for (int32_t c : layout) {
            if (c >= 0) {
                cells += (c + 255)/256*256;
            }
        }
        const double rows = (3869.6 - 0.0175*(double) cells)/0.48;
        const int32_t eu = rows < k ? k : ((int32_t) rows/k)*k;
        return { eu, eu };
    };
    auto oracle = [&](int32_t k, int32_t /*cells_end*/, bool /*media*/, const std::vector<int32_t> & layout, int32_t /*n_rows*/) {
        return cap_of(k, layout);
    };

    server_prefill_plan_input in;
    in.n_batch_max = 8192;
    for (int i = 0; i < 8; ++i) {
        const int32_t cached = 3000 + i;
        const int32_t total  = cached + 39 + 1302 + 4;
        auto s = make_slot(i, total, cached, 0, total - 4, false, false);
        s.free_ckpt = true;
        s.has_media = true;
        s.media_spans = { { 39, 1302, true } };
        in.slots.push_back(s);
    }
    // no GPU tier (the GPUs came back from ComfyUI): no short passes, the CPU path up to 640 rows
    in.costs.full     = { 16730000, 3180.0 };
    in.costs.cpu_pass = {  2650000, 45990.0 };
    in.costs.cpu_rows = 640;

    // the calibration: 4 images fit with the other 4 slots at their cached tokens, not after 4 slots are done
    {
        std::vector<int32_t> now(8), later(8);
        for (int i = 0; i < 8; ++i) {
            now[i]   = i < 4 ? -1 : in.slots[i].cached_tokens;
            later[i] = i < 4 ? in.slots[i].total_tokens - 4 : -1;
        }
        CHECK_COND(cap_of(4, now).enc_ub >= 4*1302 && cap_of(4, later).enc_ub < 4*1302);
    }

    const auto plan = server_prefill_plan_solve(in, oracle);
    verify_plan_invariants(in, plan, oracle); // every pass fits with the cells the others hold then
    int64_t full = 0, small = 0;
    for (const auto & st : plan.steps) {
        if (st.type != SERVER_PREFILL_STEP_BATCH) {
            continue;
        }
        int32_t max_t = 0;
        for (int32_t t : st.n_tokens_per) {
            max_t = std::max(max_t, t);
        }
        const int64_t rows = (int64_t) st.slot_idxs.size()*max_t;
        (rows > in.costs.cpu_rows ? full : small) += 1;
    }
    // three passes of the images with their 39 tokens (4023, 4023, 2682 rows), then the 4-token tails on the CPU path
    CHECK_COND(full == 3 && small == 1);
    const int64_t est = 3*16730000 + (int64_t) (3180.0*(4023 + 4023 + 2682)) + 2650000 + (int64_t) (45990.0*32);
    CHECK_COND(std::llabs(plan.cost.est_us - est) < 10000);
    std::printf("  [PASS] the passes fit the KV of the slots done before them\n");

    // the cap of the same pass shrinks a little with the KV of the slots done before it (4 rows per slot, like DS4.1),
    // up to 5 prompts fit in a pass: the server runs the second of two passes of 4 prompts in the reservation of the
    // first one, so the planner counts one (not two like for 3 + 5, which costs the same)
    {
        auto oracle_ds = [](int32_t k, int32_t /*cells_end*/, bool /*media*/, const std::vector<int32_t> & layout, int32_t /*n_rows*/) {
            int64_t grown = 0;
            for (int32_t c : layout) {
                grown += c >= 0 ? c - 2760 : 0;
            }
            const int32_t eu = k > 5 ? k : (int32_t) (7796 - grown/247)/k*k;
            return server_prefill_cap{ eu, eu };
        };
        server_prefill_plan_input in_ds;
        in_ds.n_batch_max = 8192;
        for (int i = 0; i < 8; ++i) {
            in_ds.slots.push_back(make_slot(i, 2760 + 988, 2760));
        }
        in_ds.costs.full = { 9700000, 2500.0 };
        const auto p_ds = server_prefill_plan_solve(in_ds, oracle_ds);
        verify_plan_invariants(in_ds, p_ds, oracle_ds);
        size_t k0 = 0;
        bool same_k = true;
        for (const auto & st : p_ds.steps) {
            if (st.type == SERVER_PREFILL_STEP_BATCH) {
                k0 = k0 == 0 ? st.slot_idxs.size() : k0;
                same_k = same_k && st.slot_idxs.size() == k0;
            }
        }
        CHECK_COND(p_ds.cost.total_passes == 2 && p_ds.cost.total_real_tokens == 8*988);
        CHECK_COND(p_ds.cost.n_reservations == 1 && same_k);
        std::printf("  [PASS] passes that keep the reservation count one\n");
    }

    // the plan is solved again before every pass: 5 slots left after a pass of 3 (up to 3 fit), the next pass keeps the
    // reservation in place (3 + 2, one more), also when the 2 come first without it
    {
        auto oracle_3 = [](int32_t k, int32_t /*cells_end*/, bool /*media*/, const std::vector<int32_t> & /*layout*/, int32_t /*n_rows*/) {
            const int32_t eu = k > 3 ? k : 3*1700/k*k;
            return server_prefill_cap{ eu, eu, eu };
        };
        server_prefill_plan_input in5;
        in5.n_batch_max = 8192;
        for (int i = 0; i < 5; ++i) {
            in5.slots.push_back(make_slot(i, 4000 + 1600, 4000));
        }
        in5.costs.full = { 14000000, 3000.0 };
        auto first_k = [&](const server_prefill_plan & p) {
            for (const auto & st : p.steps) {
                if (st.type == SERVER_PREFILL_STEP_BATCH) {
                    return (int) st.slot_idxs.size();
                }
            }
            return 0;
        };
        for (int32_t res_k : { 3, 2 }) {
            in5.res_seqs   = res_k;
            in5.res_ubatch = res_k*1600;
            const auto p5 = server_prefill_plan_solve(in5, oracle_3);
            verify_plan_invariants(in5, p5, oracle_3);
            CHECK_COND(p5.cost.total_passes == 2 && first_k(p5) == res_k && p5.cost.n_reservations == 1);
        }
        in5.res_seqs   = 0;
        in5.res_ubatch = 0;
        CHECK_COND(server_prefill_plan_solve(in5, oracle_3).cost.n_reservations == 2);
        std::printf("  [PASS] the next pass keeps the reservation in place\n");
    }
}

// A server that runs the plans on a GPU of random size with a KV stream per sequence: the plan is solved again before
// every step and its first step runs the way server-context.cpp runs it (the slot descriptions, the reservation of
// llama_ubatch_prepare and llama_ubatch_reserved, the cut of a pass to its reserved ubatch). Every pass must run as
// planned, every plan must be valid, and the prompts must end.
struct sim_gpu {
    int64_t free_bytes      = 0; // for the compute buffers and the KV the pass maps
    int64_t row_bytes       = 0; // compute buffer per row
    int64_t media_row_bytes = 0;
    int64_t seq_bytes       = 0; // per sequence of the pass
    int64_t cell_bytes      = 0; // KV per cell
    int32_t grow_step       = 4096;
    int32_t ub_max          = 8192;

    // the most rows of a pass of k sequences up to n_max that fit (multiples of k) and the ubatch a reservation of more
    // rows gets (llama_context::ubatch_fit: n_max if it fits, else multiples of 256 aligned to k, at least k)
    void caps(int32_t k, int32_t cells_end, bool media, const std::vector<int32_t> & layout, int32_t n_max,
            int32_t & exact, int32_t & ub) const {
        int64_t cells = (int64_t) k * ((cells_end + grow_step - 1) / grow_step * grow_step);
        for (int32_t c : layout) {
            cells += c >= 0 ? (c + 255) / 256 * 256 : 0;
        }
        const int64_t avail = free_bytes - cell_bytes * cells - seq_bytes * k;
        const int64_t rows  = avail > 0 ? avail / (media ? media_row_bytes : row_bytes) : 0;
        const int32_t top   = std::max(k, std::min(n_max, ub_max) / k * k);
        exact = (int32_t) std::max<int64_t>(k, std::min<int64_t>(top, rows / k * k));
        const int32_t step = (256 + k - 1) / k * k;
        ub = exact == top ? top : std::max(k, exact / step * step);
    }
};

struct sim_slot {
    int32_t cached = 0;
    int32_t total  = 0;
    int32_t first_user = -1;                       // the first user message (the system prompt before it)
    std::vector<std::pair<int32_t, int32_t>> media; // [start, len) in tokens
    bool    media_mix = true;
    std::vector<int32_t> ckpts;
    int32_t deferred = 0; // DS4.1 CED: encoded, the decoder not run yet
};

struct sim_res {
    bool    valid    = false;
    int32_t k        = 0;
    int32_t ub       = 0;
    bool    is_short = false;
};

static void test_server_loop_fuzz() {
    // PREFILL_PLAN_FUZZ_N cases (default 40, seconds) from case PREFILL_PLAN_FUZZ_FROM: longer runs in parallel parts
    const char * env_n    = getenv("PREFILL_PLAN_FUZZ_N");
    const char * env_from = getenv("PREFILL_PLAN_FUZZ_FROM");
    const int n_cases = env_n ? atoi(env_n) : 40;
    const int c_from  = env_from ? atoi(env_from) : 0;
    std::printf("Running server loop tests (%d random cases from %d: plans solved again before every step)...\n", n_cases, c_from);

    int64_t n_steps = 0, n_more = 0, n_solves = 0;
    double  t_max_ms = 0.0;
    for (int c = c_from; c < c_from + n_cases; ++c) {
        std::mt19937 rng(1000 + c);
        auto rnd = [&](int lo, int hi) { return std::uniform_int_distribution<int>(lo, hi)(rng); };

        const bool ds  = rnd(0, 2) == 0;      // DS4.1 CED, else a recurrent model with free checkpoints (GLM, Qwen4)
        const int  K   = rnd(0, 3) == 0 ? rnd(1, 3) : rnd(2, 8);
        const int32_t sys_min = rnd(0, 1) ? 1023 : 16;

        sim_gpu gpu;
        gpu.ub_max          = rnd(0, 3) == 0 ? 4096 : 8192;
        gpu.cell_bytes      = rnd(8, 40) * 1024;               // KiB per cell
        gpu.row_bytes       = rnd(200, 900) * 1024;            // KiB per row
        gpu.media_row_bytes = gpu.row_bytes + rnd(0, 300) * 1024;
        gpu.seq_bytes       = rnd(0, 64) << 20;
        gpu.grow_step       = rnd(0, 1) ? 4096 : 256;
        std::vector<sim_slot> sl(K);
        for (auto & x : sl) {
            const int kind = rnd(0, 9);
            x.cached = kind < 3 ? 0 : rnd(0, 30000);
            const int32_t n_new = kind == 9 ? rnd(1, 40) : (kind < 6 ? rnd(200, 9000) : rnd(1000, 26000));
            x.total = x.cached + n_new;
            if (rnd(0, 2) == 0) {
                x.first_user = rnd(1, x.total);
            }
            const int n_media = rnd(0, 4) == 0 ? rnd(1, 3) : 0;
            x.media_mix = rnd(0, 5) != 0;
            // images are in user messages: after the system prompt
            int32_t pos = std::max(x.cached, x.first_user) + rnd(0, std::min<int32_t>(n_new, 300));
            for (int m = 0; m < n_media; ++m) {
                const int32_t len = rnd(64, 2400);
                if (pos + len + 1 > x.total) {
                    break;
                }
                x.media.push_back({ pos, len });
                pos += len + rnd(1, 400);
            }
        }
        // the GPU holds the KV of all prompts at their ends and the largest image alone (the server reserves for it at
        // startup), plus 1024-8192 rows and up to 4 GiB for the passes
        {
            int64_t cells = 0;
            int32_t img   = 256;
            for (const auto & x : sl) {
                cells += (x.total + gpu.grow_step - 1) / gpu.grow_step * gpu.grow_step;
                for (const auto & m : x.media) {
                    img = std::max(img, m.second);
                }
            }
            gpu.free_bytes = gpu.cell_bytes * cells + gpu.seq_bytes * K + gpu.media_row_bytes * img +
                gpu.row_bytes * rnd(1024, 8192) + ((int64_t) rnd(0, 4096) << 20);
        }
        // a common system prompt of some slots (the same tokens): the planner may compute it once and copy it
        std::vector<std::vector<int32_t>> shared;
        if (K > 1 && rnd(0, 2) == 0) {
            const int32_t n_sys = rnd(100, 6000);
            shared.assign(K, std::vector<int32_t>(K, 0));
            for (int i = 0; i < K; ++i) {
                shared[i][i] = sl[i].total;
                for (int j = 0; j < K; ++j) {
                    if (i != j && i % 2 == j % 2) {
                        shared[i][j] = std::min({ n_sys, sl[i].total - 1, sl[j].total - 1 });
                    }
                }
            }
        }

        server_prefill_costs costs;
        if (rnd(0, 4) != 0) {
            costs.full = { rnd(2000, 17000) * 1000LL, rnd(500, 5000) * 1.0 };
            if (rnd(0, 1)) {
                costs.cpu_rows = rnd(0, 1) ? 640 : 384;
                costs.cpu_pass = { rnd(500, 3000) * 1000LL, rnd(5000, 140000) * 1.0 };
            }
            if (rnd(0, 1)) {
                costs.short_rows = rnd(0, 1) ? 56 : 384;
                costs.short_pass = { rnd(50, 500) * 1000LL, rnd(1000, 30000) * 1.0 };
                costs.short_late = costs.short_pass;
            }
        }

        sim_res res;
        const int32_t n_batch_max = rnd(0, 3) == 0 ? 4096 : 8192;
        auto oracle = [&](int32_t k, int32_t cells_end, bool media, const std::vector<int32_t> & layout, int32_t /*n_rows*/) {
            // llama_ubatch_query: the reservation in place of as many sequences caps the queries (res_covers); the rows
            // asked fit when they are not more than exact (enc_ub_left at least those rows)
            const bool covers = res.valid && !res.is_short && res.k == k;
            int32_t exact = 0, ub = 0;
            gpu.caps(k, cells_end, media, layout, covers ? res.ub : gpu.ub_max, exact, ub);
            return server_prefill_cap{ ub, ub, exact };
        };

        int32_t max_steps = 40;
        for (const auto & x : sl) {
            max_steps += (x.total - x.cached) / 256 + 4;
        }
        int step_i = 0;
        int64_t planned_first = -1;
        int64_t passes_run    = 0;
        for (; step_i < max_steps; ++step_i) {
            std::vector<int> active;
            for (int i = 0; i < K; ++i) {
                if (sl[i].cached < sl[i].total) {
                    active.push_back(i);
                }
            }
            if (active.empty()) {
                break;
            }
            // the descriptions (server-context.cpp)
            server_prefill_plan_input in;
            in.n_batch_max  = n_batch_max;
            in.ced_tail_cap = ds ? 2546 : 0;
            in.costs        = costs;
            in.res_seqs     = res.valid ? res.k : 0;
            in.res_ubatch   = res.valid ? res.ub : 0;
            const int KA = (int) active.size();
            for (int a = 0; a < KA; ++a) {
                const sim_slot & x = sl[active[a]];
                auto has_ckpt = [&](int32_t p) { return std::find(x.ckpts.begin(), x.ckpts.end(), p) != x.ckpts.end(); };
                server_prefill_slot_desc d;
                d.slot_idx        = a;
                d.slot_id         = active[a];
                d.cached_tokens   = x.cached;
                d.total_tokens    = x.total;
                d.deferred_tokens = ds ? x.deferred : 0;
                const bool sys_ck = x.cached > x.first_user || (x.first_user > sys_min && has_ckpt(x.first_user));
                d.first_user_pos  = x.first_user > sys_min ? x.first_user : -1;
                d.has_sys_ckpt    = sys_ck;
                const bool past   = sys_ck || x.first_user <= sys_min || x.total <= x.first_user;
                if (ds && past && x.total - 1 > 16 && x.cached < x.total) {
                    d.first_user_pos = x.total - 1;
                    d.has_sys_ckpt   = has_ckpt(x.total - 1);
                }
                if (!ds && past && x.total - 4 > 16 && x.cached < x.total - 4) {
                    d.first_user_pos = x.total - 4;
                    d.has_sys_ckpt   = has_ckpt(x.total - 4);
                }
                d.can_split = true;
                d.has_media = !x.media.empty();
                d.dsv4_ced  = ds;
                d.free_ckpt = !ds;
                for (const auto & [ms, ml] : x.media) {
                    if (ms >= x.cached) {
                        d.media_spans.push_back({ ms - x.cached, ml, x.media_mix });
                    }
                }
                in.slots.push_back(d);
            }
            if (!shared.empty()) {
                in.shared_prefix.assign(KA, std::vector<int32_t>(KA, 0));
                for (int a = 0; a < KA; ++a) {
                    for (int b = 0; b < KA; ++b) {
                        in.shared_prefix[a][b] = shared[active[a]][active[b]];
                    }
                }
            }

            const std::clock_t t0 = std::clock();
            const auto plan = server_prefill_plan_solve(in, oracle);
            const double dt_solve = (double) (std::clock() - t0) * 1000.0 / CLOCKS_PER_SEC;
            t_max_ms = std::max(t_max_ms, dt_solve);
            n_solves++;
            CHECK_COND(!plan.steps.empty());
            verify_plan_invariants(in, plan, oracle);
            if (planned_first < 0) {
                planned_first = plan.cost.total_passes;
            }

            const auto & st = plan.steps[0];
            n_steps++;
            if (st.type == SERVER_PREFILL_STEP_DEDUP_COPY) {
                for (int32_t dst : st.slot_idxs) {
                    sl[active[dst]].cached   = st.copy_tokens;
                    sl[active[dst]].deferred = sl[active[st.src_slot_idx]].deferred;
                }
                continue;
            }
            if (st.type == SERVER_PREFILL_STEP_CED_FLUSH_CKPT) {
                for (int32_t a : st.slot_idxs) {
                    sl[active[a]].ckpts.push_back(sl[active[a]].cached);
                    sl[active[a]].deferred = 0;
                }
                if (ds) {
                    res.valid = false; // the decoder flush reserves its own
                }
                continue;
            }
            // a batch pass: the reservation of llama_ubatch_prepare (kept while it covers the pass: the same sequences,
            // a reservation of the rows that were left covers what is left now), else the rows left when they fit, else
            // the ubatch_fit steps
            const int32_t k = (int32_t) st.slot_idxs.size();
            int32_t most = 0, most_left = 0, cells_end = 0;
            bool media = false;
            std::vector<int32_t> layout(KA, -1);
            for (int a = 0; a < KA; ++a) {
                layout[a] = sl[active[a]].cached;
            }
            for (int j = 0; j < k; ++j) {
                const sim_slot & x = sl[active[st.slot_idxs[j]]];
                layout[st.slot_idxs[j]] = -1;
                most      = std::max(most, st.n_tokens_per[j]);
                most_left = std::max(most_left, x.total - x.cached);
                cells_end = std::max(cells_end, x.cached + st.n_tokens_per[j]);
                for (const auto & [ms, ml] : x.media) {
                    media = media || (ms < x.cached + st.n_tokens_per[j] && ms + ml > x.cached);
                }
            }
            const int32_t rows_left = k * most_left;
            const bool covered = res.valid && res.k == k && (!res.is_short || rows_left <= res.ub);
            if (!covered) {
                int32_t exact = 0, ub = 0;
                gpu.caps(k, cells_end, media, layout, gpu.ub_max, exact, ub);
                const int32_t top = std::max(k, gpu.ub_max / k * k);
                res = rows_left < top && rows_left <= exact ? sim_res{ true, k, rows_left, true } : sim_res{ true, k, ub, false };
            }
            // the server cuts the tokens of a slot to the reserved ubatch per prompt: a plan that does not fit it
            if ((int64_t) k * most > res.ub) {
                std::printf("  case %d step %d: pass %dx%d planned, reserved ubatch %d (rows left %d, %s)\n", c, step_i, k, most,
                        res.ub, rows_left, covered ? "kept" : "new");
            }
            CHECK_COND((int64_t) k * most <= res.ub);
            passes_run++;
            for (int j = 0; j < k; ++j) {
                sim_slot & x = sl[active[st.slot_idxs[j]]];
                if (!ds && x.cached == x.total - 4) {
                    x.ckpts.push_back(x.cached); // create_checkpoint at the start of the 4-token tail
                }
                x.cached += st.n_tokens_per[j];
                x.deferred = ds && x.cached < x.total ? x.deferred + st.n_tokens_per[j] : 0;
            }
        }
        if (step_i >= max_steps) {
            std::printf("  case %d did not end: K %d ds %d\n", c, K, (int) ds);
        }
        CHECK_COND(step_i < max_steps);
        n_more += passes_run > planned_first;
    }
    std::printf("  [PASS] %lld steps of %d cases ran as planned (%lld solves, slowest %.0f ms; %lld cases ran more passes than first planned)\n",
            (long long) n_steps, n_cases, (long long) n_solves, t_max_ms, (long long) n_more);
}

static void test_timing_file() {
    std::printf("Running pass time file tests (save, restore)...\n");

    char tmpl[] = "/tmp/test-prefill-timing-XXXXXX";
    const int fd = mkstemp(tmpl);
    CHECK_COND(fd >= 0);
    close(fd);
    const std::string path = tmpl;

    const auto same_fit = [](const server_prefill_timing::fit & a, const server_prefill_timing::fit & b) {
        return a.w == b.w && a.sx == b.sx && a.sy == b.sy && a.sxx == b.sxx && a.sxy == b.sxy && a.row_us == b.row_us && a.any == b.any;
    };
    const auto same = [&](const server_prefill_timing & a, const server_prefill_timing & b) {
        return same_fit(a.full, b.full) && same_fit(a.short_pass[0], b.short_pass[0]) && same_fit(a.short_pass[1], b.short_pass[1]) &&
            same_fit(a.cpu, b.cpu);
    };

    // 1. not a file of the fits (the empty temp file), or none: nothing restored
    server_prefill_timing a;
    CHECK_COND(!a.load(path));
    CHECK_COND(!a.load(path + ".missing"));

    // 2. saved and restored exactly (doubles with all digits), the unmeasured kind stays unmeasured, the costs agree
    for (int64_t rows : { 4512, 907, 208 }) {
        a.add(rows, SERVER_PREFILL_PASS_FULL, false, 1000000 + 1840*rows + rows*rows/7);
    }
    a.add(16, SERVER_PREFILL_PASS_SHORT, false, 120000);
    a.add(8, SERVER_PREFILL_PASS_CPU, false, 2650000);
    CHECK_COND(a.dirty);
    CHECK_COND(a.save(path));
    CHECK_COND(!a.dirty);
    {
        server_prefill_timing r;
        CHECK_COND(r.load(path));
        CHECK_COND(same(r, a));
        CHECK_COND(!r.short_pass[1].any);
        CHECK_COND(r.describe() == a.describe());
        CHECK_COND(r.costs(32, 256, true).short_late.fixed_us == a.costs(32, 256, true).short_late.fixed_us);
        CHECK_COND(r.costs(32, 256, true).cpu_pass.fixed_us == 2650000 && r.costs(32, 256, true).cpu_rows == 256);
        // a restored fit goes on learning like the one that was saved
        server_prefill_timing a2 = a;
        a2.add(3000, SERVER_PREFILL_PASS_FULL, false, 7000000);
        r.add(3000, SERVER_PREFILL_PASS_FULL, false, 7000000);
        CHECK_COND(same(r, a2));
        // a later save replaces the file
        CHECK_COND(a2.save(path));
        server_prefill_timing r2;
        CHECK_COND(r2.load(path) && same(r2, a2));
    }

    // 3. a damaged file restores nothing (the fits stay as they were), and the next save replaces it
    {
        FILE * f = std::fopen(path.c_str(), "w");
        CHECK_COND(f);
        std::fputs("prefill-timing 2\nfull 1 2 3\n", f);
        std::fclose(f);
        server_prefill_timing r;
        CHECK_COND(!r.load(path));
        CHECK_COND(!r.full.any);
        CHECK_COND(a.save(path));
        CHECK_COND(r.load(path) && same(r, a));
        f = std::fopen(path.c_str(), "w");
        CHECK_COND(f);
        std::fputs("prefill-timing 2\nfull 1 2 3 4 5 nan\nshort 0 0 0 0 0 0\nlate 0 0 0 0 0 0\ncpu 0 0 0 0 0 0\n", f);
        std::fclose(f);
        server_prefill_timing r4;
        CHECK_COND(!r4.load(path));
        // a file of version 1 (three fits, the CPU path passes counted as full passes) is not restored
        f = std::fopen(path.c_str(), "w");
        CHECK_COND(f);
        std::fputs("prefill-timing 1\nfull 1 2 3 4 5 6\nshort 0 0 0 0 0 0\nlate 0 0 0 0 0 0\n", f);
        std::fclose(f);
        server_prefill_timing r3;
        CHECK_COND(!r3.load(path));
    }

    std::remove(path.c_str());
    std::printf("  [PASS] pass time file tests\n");
}

int main() {
    if (getenv("PREFILL_PLAN_FUZZ_N")) {
        // a part of a longer server loop run: only those cases
        test_server_loop_fuzz();
        return 0;
    }
    test_brute_force_small_cases();
    test_dsv41_planner_features();
    test_ced_sync_and_regressions();
    test_glm5_planner_features();
    test_measured_costs();
    test_kv_layout();
    test_server_loop_fuzz();
    test_timing_file();
    std::printf("ALL server-prefill-plan tests passed.\n");
    return 0;
}
