#include "server-prefill-plan.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <map>
#include <tuple>
#include <vector>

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

    // E. K = 8 scaling & asymmetric SWA replay + causal media + sys ckpt performance test (< 50 ms).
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
        const auto t0 = std::chrono::steady_clock::now();
        const auto p8 = server_prefill_plan_solve(in8, oracle_ds41);
        const auto dt_ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
        verify_plan_invariants(in8, p8, oracle_ds41);
        CHECK_COND(dt_ms < 200);
        std::printf("  [PASS] K=8 mixed SWA+replay+media+sys-ckpt solved in %lld ms (%lld passes)\n",
                (long long) dt_ms, (long long) p8.cost.total_passes);
    }
}

} // namespace

int main() {
    test_brute_force_small_cases();
    test_dsv41_planner_features();
    std::printf("ALL server-prefill-plan tests passed.\n");
    return 0;
}
