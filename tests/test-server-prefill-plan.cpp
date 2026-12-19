#include "server-prefill-plan.h"

#include <algorithm>
#include <ctime>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <map>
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
        int32_t max_t = 0;
        int32_t max_c = 0;
        bool any_media = false;
        for (int j = 0; j < ks; ++j) {
            const int idx = st.slot_idxs[j];
            const int32_t t = st.n_tokens_per[j];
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
        const int32_t cap_enc = std::min(input.n_batch_max, oracle(ks, max_c, any_media).enc_ub);
        CHECK_COND((int64_t) ks * (int64_t) max_t <= (int64_t) cap_enc);
    }

    for (int i = 0; i < K; ++i) {
        CHECK_COND(work_done[i] == input.slots[i].work_len());
        if (input.slots[i].needs_sys_ckpt()) {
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
                        const int32_t cap = std::min(input.n_batch_max, oracle(ks, cur_max_c, any_m).enc_ub);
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
    auto oracle_nl = [](int32_t k, int32_t cells_end, bool /*media*/) -> server_prefill_cap {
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
    auto oracle_cliff = [](int32_t k, int32_t cells_end, bool /*media*/) -> server_prefill_cap {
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
    auto oracle_rp = [](int32_t k, int32_t cells_end, bool /*media*/) -> server_prefill_cap {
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
        auto oracle_k4 = [](int32_t k, int32_t /*c*/, bool /*m*/) -> server_prefill_cap {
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

    auto oracle_ds41 = [](int32_t k, int32_t cells_end, bool /*media*/) -> server_prefill_cap {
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
        auto oracle_prod = [](int32_t k, int32_t /*cells_end*/, bool /*media*/) -> server_prefill_cap {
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
    const int32_t dec_ub = std::max<int32_t>(k, oracle(k, max_c, false).dec_ub);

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
                        const int32_t cap = std::min(input.n_batch_max, oracle(ks, cur_max_c, any_m).enc_ub);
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
        auto oracle_log7 = [](int32_t k, int32_t /*cells_end*/, bool /*media*/) -> server_prefill_cap {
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
        auto oracle_ced_bigdec = [](int32_t k, int32_t /*c*/, bool /*m*/) -> server_prefill_cap {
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

        auto oracle_ced_smalldec = [](int32_t k, int32_t /*c*/, bool /*m*/) -> server_prefill_cap {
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
        auto oracle_ced_cliff = [](int32_t k, int32_t cells_end, bool /*m*/) -> server_prefill_cap {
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
        auto oracle_ced_k4 = [](int32_t k, int32_t /*c*/, bool /*m*/) -> server_prefill_cap {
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
        auto oracle_j1 = [](int32_t k, int32_t /*c*/, bool /*m*/) -> server_prefill_cap {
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
        auto oracle_j2 = [](int32_t k, int32_t /*c*/, bool /*m*/) -> server_prefill_cap {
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
        auto oracle_nonmono = [](int32_t /*k*/, int32_t cells_end, bool /*media*/) -> server_prefill_cap {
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

    auto oracle_glm5 = [](int32_t k, int32_t cells_end, bool /*media*/) -> server_prefill_cap {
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
    auto oracle = [](int32_t k, int32_t /*cells_end*/, bool /*media*/) -> server_prefill_cap {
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
        const auto & st = plan.steps.front();
        CHECK_COND(st.type == SERVER_PREFILL_STEP_BATCH);
        // a row costs more on the CPU path than in the full pass: the new prompt stays out of it (unlike case 2)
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
    test_brute_force_small_cases();
    test_dsv41_planner_features();
    test_ced_sync_and_regressions();
    test_glm5_planner_features();
    test_measured_costs();
    test_timing_file();
    std::printf("ALL server-prefill-plan tests passed.\n");
    return 0;
}
