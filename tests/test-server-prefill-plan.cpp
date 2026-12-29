#include "server-prefill-plan.h"

#include <algorithm>
#include <ctime>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <limits>
#include <chrono>
#include <map>
#include <numeric>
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

// what fits, as a table: the most rows of a ubatch (and of a chunk of the second part of the model) of k slots that attend to so
// many cells, while the others hold theirs. fewer rows and fewer cells fit too
struct caps {
    int32_t pass = 0;
    int32_t tail = 0;
};
using caps_fn = std::function<caps(int32_t k, int32_t cells_end, const std::vector<int32_t> & others)>;

// the planner's question answered from such a table. small: so many rows fit always (the decode workspace)
static server_prefill_oracle_fn oracle_of(const caps_fn & fn, int32_t small = 0) {
    return [=](const server_prefill_pass & p) -> int32_t {
        int32_t k = 0;
        bool replay = false;
        std::vector<int32_t> others;
        for (const auto & s : p.slots) {
            if (s.n_left > 0) {
                k++;
                replay = replay || s.n_replay > 0;
            } else {
                others.push_back(s.n_cells);
            }
        }
        CHECK_COND(k > 0);
        const auto fits = [&](int32_t n) { // n rows of each slot
            int32_t end = 0;
            for (const auto & s : p.slots) {
                if (s.n_left > 0) {
                    end = std::max(end, s.n_cells + (p.tail ? 0 : std::max(0, std::min(std::max(n, p.rows_batch/k), s.n_left) - s.n_replay)));
                }
            }
            const caps c = fn(k, end, others);
            return (int64_t) k*n <= (p.tail ? c.tail : c.pass);
        };
        int32_t lo = 0;
        int32_t hi = p.rows_max/k;
        while (lo < hi) {
            const int32_t mid = lo + (hi - lo + 1)/2;
            (fits(mid) ? lo : hi) = fits(mid) ? mid : mid - 1;
        }
        return std::max(lo, p.tail || p.media || replay ? 0 : std::min(p.rows_max, small)/k)*k;
    };
}

// the question for a pass of these slots from the work done per slot
static server_prefill_pass pass_of(const server_prefill_plan_input & input, const std::vector<int32_t> & work_done, const std::vector<int> & pass) {
    server_prefill_pass p;
    for (size_t i = 0; i < input.slots.size(); ++i) {
        const auto & s = input.slots[i];
        p.slots.push_back({ s.cached_tokens + std::max<int32_t>(0, work_done[i] - s.swa_replay_len), 0, 0 });
    }
    int32_t most = 0;
    for (int i : pass) {
        const auto & s = input.slots[i];
        p.slots[i].n_left   = s.work_len() - work_done[i];
        p.slots[i].n_replay = std::min(p.slots[i].n_left, std::max<int32_t>(0, s.swa_replay_len - work_done[i]));
        most = std::max(most, p.slots[i].n_left);
        for (const auto & sp : s.media_spans) {
            p.media = p.media || sp.start + sp.len > work_done[i];
        }
    }
    p.rows_max = (int32_t) std::min<int64_t>(input.n_batch_max/(int32_t) pass.size()*(int32_t) pass.size(), (int64_t) pass.size()*most);
    return p;
}

// what fits of that pass. a picture that is longer than that runs alone, in several ubatches beside the cells of all of it
static int32_t rows_of(const server_prefill_plan_input & input, const std::vector<int32_t> & work_done, const std::vector<int> & pass,
        const server_prefill_oracle_fn & oracle) {
    server_prefill_pass p = pass_of(input, work_done, pass);
    const int32_t rows = oracle(p);
    for (const auto & sp : input.slots[pass[0]].media_spans) {
        if (pass.size() == 1 && sp.start == work_done[pass[0]] && sp.len > rows) {
            p.rows_batch = sp.len;
            return oracle(p);
        }
    }
    return rows;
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

    for (int i = 0; i < K; ++i) {
        cached[i]   = input.slots[i].cached_tokens;
        swa_rem[i]  = input.slots[i].swa_replay_len;
    }

    auto inside_media = [](const server_prefill_slot_desc & s, int32_t pos) {
        for (const auto & sp : s.media_spans) {
            if (sp.start < pos && pos < sp.start + sp.len) {
                return true;
            }
        }
        return false;
    };

    // the checkpoints each slot still needs, by the work done there: every one is made exactly there. (not inside an image: the planner
    // skips such a checkpoint, e.g. the 4-token tail cut of a prompt that ends with an image and a short template suffix)
    std::vector<std::deque<int32_t>> ckpts(K);
    for (int i = 0; i < K; ++i) {
        const auto & sd = input.slots[i];
        for (const int32_t n : sd.ckpts) {
            const int32_t w = sd.swa_replay_len + std::max<int32_t>(0, n - sd.cached_tokens);
            if (n < sd.total_tokens && !inside_media(sd, w)) {
                ckpts[i].push_back(w);
            }
        }
    }

    int64_t real_tokens_exec = 0;
    std::vector<int32_t> dec_pending(K, 0);
    for (int i = 0; i < K; ++i) {
        dec_pending[i] = std::max<int32_t>(0, input.slots[i].deferred_tokens);
    }
    auto clamp_dec = [&](int32_t n) -> int32_t {
        return !input.model.two_parts ? 0 : input.model.tail_rows > 0 ? std::min(n, input.model.tail_rows) : n;
    };
    for (const auto & st : plan.steps) {
        if (st.type == SERVER_PREFILL_STEP_DEDUP_COPY) {
            CHECK_COND(st.src_slot_idx >= 0 && st.src_slot_idx < K);
            const int src = st.src_slot_idx;
            const int32_t src_pos = cached[src] + std::max<int32_t>(0, work_done[src] - swa_rem[src]);
            CHECK_COND(src_pos == st.copy_tokens);
            CHECK_COND(ckpts[src].empty() || ckpts[src].front() > work_done[src]);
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
                while (!ckpts[dst].empty() && ckpts[dst].front() <= work_done[dst]) {
                    ckpts[dst].pop_front(); // the copy brings those of the source
                }
            }
            continue;
        }

        if (st.type == SERVER_PREFILL_STEP_CKPT) {
            CHECK_COND(!st.slot_idxs.empty());
            for (int32_t idx : st.slot_idxs) {
                CHECK_COND(idx >= 0 && idx < K);
                CHECK_COND(!ckpts[idx].empty() && ckpts[idx].front() == work_done[idx]);
                ckpts[idx].pop_front();
                real_tokens_exec += clamp_dec(dec_pending[idx]);
                dec_pending[idx] = 0;
            }
            continue;
        }

        CHECK_COND(st.type == SERVER_PREFILL_STEP_BATCH);
        CHECK_COND(!st.slot_idxs.empty());
        CHECK_COND(st.slot_idxs.size() == st.n_tokens_per.size());
        const int ks = (int) st.slot_idxs.size();
        const int32_t rows = rows_of(input, work_done, std::vector<int>(st.slot_idxs.begin(), st.slot_idxs.end()), oracle);
        int32_t max_t = 0;
        int32_t max_left = 0;
        bool one_chunk = false; // it is a picture and nothing else
        bool any_media = false;
        bool any_replay = false;
        bool any_system = false; // it has tokens of a system prompt
        for (int j = 0; j < ks; ++j) {
            const int idx = st.slot_idxs[j];
            const int32_t t = st.n_tokens_per[j];
            max_left = std::max(max_left, input.slots[idx].work_len() - work_done[idx]);
            CHECK_COND(t > 0);
            const auto & sd = input.slots[idx];
            const int32_t w0 = work_done[idx];
            any_replay = any_replay || w0 < swa_rem[idx];
            any_system = any_system || (input.costs.system_rows > 0 && w0 < sd.swa_replay_len + sd.system_tokens - sd.cached_tokens);
            const int32_t w1 = w0 + t;
            CHECK_COND(w1 <= sd.work_len());
            CHECK_COND(ckpts[idx].empty() || w1 <= ckpts[idx].front());
            CHECK_COND(!inside_media(sd, w0));
            CHECK_COND(!inside_media(sd, w1));
            for (const auto & sp : sd.media_spans) {
                if (sp.start < w1 && sp.start + sp.len > w0) {
                    any_media = true;
                    one_chunk = ks == 1 && t == sp.len;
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
            if (w1 == sd.work_len()) {
                real_tokens_exec += clamp_dec(dec_pending[idx]);
                dec_pending[idx] = 0;
            }
        }
        // it fits as planned. only a picture can take several ubatches, when it is larger than what fits
        CHECK_COND(st.fits == (rows > 0));
        CHECK_COND(!st.fits || (int64_t) ks*max_t <= rows || one_chunk);
        const auto ubatches = server_prefill_ubatches(st.n_tokens_per, rows > 0 ? rows/ks : max_t, input.model.pads);
        CHECK_COND(st.rows == std::accumulate(ubatches.begin(), ubatches.end(), (int64_t) 0) || one_chunk);
        CHECK_COND(st.rows_ws >= ks && st.rows_ws <= std::max({ ks, rows, st.system ? input.costs.system_rows : 0 }));
        CHECK_COND(st.system == any_system && (!st.system || (st.kind == SERVER_PREFILL_PASS_STREAM && st.rows_ws >= input.costs.system_rows)));
        // a pass of the decode workspace: up to tier_rows, no media or SWA replay
        CHECK_COND(st.prompt_ws == (any_media || any_replay || any_system || st.rows > input.costs.tier_rows));
        CHECK_COND(st.prompt_ws || st.kind == SERVER_PREFILL_PASS_DEC);
    }

    for (int i = 0; i < K; ++i) {
        CHECK_COND(work_done[i] == input.slots[i].work_len());
        CHECK_COND(ckpts[i].empty());
        real_tokens_exec += clamp_dec(dec_pending[i]);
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
                const int32_t cap = oracle(pass_of(input, cur, sub));
                // Bounded recursive enumeration of steps t_j in sub.
                std::vector<int32_t> adv(ks, 0);
                std::function<void(int)> enum_adv = [&](int pos) {
                    if (pos == ks) {
                        int32_t max_t = 0;
                        int64_t sum_t = 0;
                        std::vector<int32_t> nxt = cur;
                        for (int j = 0; j < ks; ++j) {
                            const int idx = sub[j];
                            max_t = std::max(max_t, adv[j]);
                            sum_t += adv[j];
                            nxt[idx] += adv[j];
                        }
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
                        enum_adv(pos + 1);
                    }
                };
                enum_adv(0);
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
        int32_t ckpt = -1,
        bool has_ckpt = false) {
    server_prefill_slot_desc s;
    s.slot_idx       = idx;
    s.slot_id        = idx;
    s.cached_tokens  = cached;
    s.swa_replay_len = swa_replay;
    s.total_tokens   = total;
    if (ckpt > 0 && !has_ckpt) {
        s.ckpts = { ckpt };
    }
    s.can_split      = true;
    s.has_media      = false;
    return s;
}

// a model whose prompts run in two parts (DS4.1)
static server_prefill_model two_parts(int32_t tail_rows = 0) {
    server_prefill_model m;
    m.two_parts = true;
    m.tail_rows = tail_rows;
    return m;
}

// (DEC without the tier and with it)
static server_prefill_costs priced(server_prefill_pass_cost stream, server_prefill_pass_cost no_tier, server_prefill_pass_cost tier,
        int32_t tier_rows, int32_t cpu_rows) {
    server_prefill_costs c;
    c.priced = true;
    c.price[SERVER_PREFILL_PASS_STREAM] = stream;
    c.price[SERVER_PREFILL_PASS_DEC]    = tier;
    c.price_no_tier = no_tier;
    c.tier_rows = tier_rows;
    c.cpu_rows  = cpu_rows;
    for (bool & r : c.ready) {
        r = true;
    }
    return c;
}

static void test_brute_force_small_cases() {
    std::printf("Running brute-force planner optimality tests (K=1..3)...\n");

    // 1. Non-linear capacity drop-off: k=1 -> 12, k=2 -> 12 (6 each), k=3 -> 9 (3 each).
    auto oracle_nl = oracle_of([](int32_t k, int32_t /*cells_end*/, const std::vector<int32_t> & /*others*/) -> caps {
        if (k == 1) { return { 12, 12 }; }
        if (k == 2) { return { 12, 12 }; }
        if (k == 3) { return { 9, 9 }; }
        return { k * 2, k * 2 };
    });

    {
        server_prefill_plan_input in;
        in.n_batch_max = 16;
        in.slots = { make_slot(0, 12), make_slot(1, 6), make_slot(2, 6) };
        const int64_t bf = brute_force_min_batch_passes(in, oracle_nl);
        const auto plan = server_prefill_plan_solve(in, oracle_nl);
        verify_plan_invariants(in, plan, oracle_nl);
        CHECK_COND(plan.cost.total_passes() == bf);
    }

    // 2. Cell-bucket cliff oracle: at cells > 4096, k=2 enc_ub drops from 16 to 8.
    auto oracle_cliff = oracle_of([](int32_t k, int32_t cells_end, const std::vector<int32_t> & /*others*/) -> caps {
        if (cells_end <= 4096) {
            return { k * 8, k * 8 };
        }
        return { k * 4, k * 4 };
    });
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
        CHECK_COND(plan.cost.total_passes() == bf);
    }

    // 3. Fused SWA replay + new tokens (replay doesn't increase cells_end past cached).
    auto oracle_rp = oracle_of([](int32_t k, int32_t cells_end, const std::vector<int32_t> & /*others*/) -> caps {
        if (cells_end <= 4096) {
            return { k * 6, k * 6 };
        }
        return { k * 3, k * 3 };
    });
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
        CHECK_COND(plan.cost.total_passes() == bf);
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
        CHECK_COND(plan.cost.total_passes() == bf);
    }

    // 5. Exhaustive check on asymmetrical K=4 with oracle capacity drop-off.
    {
        auto oracle_k4 = oracle_of([](int32_t k, int32_t /*cells_end*/, const std::vector<int32_t> & /*others*/) -> caps {
            if (k == 1) { return { 10, 10 }; }
            if (k == 2) { return { 10, 10 }; }
            if (k == 3) { return { 9, 9 }; }
            return { 8, 8 };
        });
        server_prefill_plan_input in;
        in.n_batch_max = 16;
        in.slots = { make_slot(0, 7), make_slot(1, 5), make_slot(2, 3), make_slot(3, 2) };
        const int64_t bf = brute_force_min_batch_passes(in, oracle_k4);
        const auto plan = server_prefill_plan_solve(in, oracle_k4);
        verify_plan_invariants(in, plan, oracle_k4);
        CHECK_COND(plan.cost.total_passes() == bf);
    }
    std::printf("  [PASS] brute-force optimality tests\n");
}

static void test_dsv41_planner_features() {
    std::printf("Running DS4.1 planner feature tests (dedup, sys-ckpt, CED, K=8)...\n");

    auto oracle_ds41 = oracle_of([](int32_t k, int32_t cells_end, const std::vector<int32_t> & /*others*/) -> caps {
        const int32_t base_enc = (cells_end <= 32768) ? 8192 : (cells_end <= 131072 ? 6144 : 4096);
        const int32_t base_dec = (cells_end <= 65536) ? 4096 : 2048;
        const int32_t eu = std::max(k, (base_enc / k) * k);
        const int32_t du = std::max(k, (base_dec / k) * k);
        return { eu, du };
    });

    // A. Uncached shared prefix: long shared prefix (24000 tokens) across 4 slots -> dedup wins!
    {
        server_prefill_plan_input in;
        in.model = two_parts();
        in.n_batch_max = 8192;
        for (int i = 0; i < 4; ++i) {
            in.slots.push_back(make_slot(i, 24500, 0, 0, -1, false));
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
        CHECK_COND(plan.cost.total_passes() < plan_nd.cost.total_passes());
        // 3 enc (leader 24000) + 1 enc (4*500) + ceil(24500 / 1024)=24 dec = 28 passes vs 12+24=36 without dedup.
        CHECK_COND(plan.cost.total_passes() == 28);
    }

    // B. Short shared prefix that fits alongside new tokens in ONE single ubatch: dedup MUST skip if it adds a pass!
    {
        server_prefill_plan_input in;
        in.model = two_parts();
        in.n_batch_max = 8192;
        in.slots = {
            make_slot(0, 1200, 0, 0, -1, false),
            make_slot(1, 1200, 0, 0, -1, false),
        };
        in.shared_prefix = { { 1199, 800 }, { 800, 1199 } };
        const auto plan = server_prefill_plan_solve(in, oracle_ds41);
        verify_plan_invariants(in, plan, oracle_ds41);
        // Both fit in ONE combined 2400-token batch (1 enc + 1 dec = 2 passes),
        // whereas dedup would need leader(800 -> copy -> 2*400 = 2 enc passes + dec = 3 passes)!
        CHECK_COND(!plan.used_dedup);
        CHECK_COND(plan.cost.total_passes() == 2);
    }

    // C. Multi-turn continuation dedup: leader already cached 24000 tokens, follower starts at 0.
    {
        server_prefill_plan_input in;
        in.model = two_parts();
        in.n_batch_max = 8192;
        in.slots = {
            make_slot(0, 24500, 24000, 0, -1, false),
            make_slot(1, 24500,     0, 0, -1, false),
        };
        in.shared_prefix = { { 24499, 24000 }, { 24000, 24499 } };
        const auto plan = server_prefill_plan_solve(in, oracle_ds41);
        verify_plan_invariants(in, plan, oracle_ds41);
        CHECK_COND(plan.used_dedup);
        CHECK_COND(plan.steps[0].type == SERVER_PREFILL_STEP_DEDUP_COPY);
        CHECK_COND(plan.cost.total_real_tokens == 2000);
    }

    // D. System prompt checkpoint: none due (-1: the server applies its minimum length) runs no STEP_CKPT, two
    //    due ones make ONE merged step.
    {
        server_prefill_plan_input in_short;
        in_short.model = two_parts();
        in_short.n_batch_max = 8192;
        in_short.slots = {
            make_slot(0, 2000, 0, 0, -1, false),
            make_slot(1, 2000, 0, 0, -1, false),
        };
        const auto p_short = server_prefill_plan_solve(in_short, oracle_ds41);
        verify_plan_invariants(in_short, p_short, oracle_ds41);
        for (const auto & st : p_short.steps) {
            CHECK_COND(st.type != SERVER_PREFILL_STEP_CKPT);
        }

        server_prefill_plan_input in_sys;
        in_sys.model = two_parts();
        in_sys.n_batch_max = 8192;
        in_sys.slots = {
            make_slot(0, 4000, 0, 0, 1500, false),
            make_slot(1, 4000, 0, 0, 1500, false),
        };
        const auto p_sys = server_prefill_plan_solve(in_sys, oracle_ds41);
        verify_plan_invariants(in_sys, p_sys, oracle_ds41);
        int ckpt_steps = 0;
        for (const auto & st : p_sys.steps) {
            if (st.type == SERVER_PREFILL_STEP_CKPT) {
                ++ckpt_steps;
                CHECK_COND(st.slot_idxs.size() == 2); // merged single flush for both!
            }
        }
        CHECK_COND(ckpt_steps == 1);
    }

    // F. tail_rows clamping & exact decoder real token counting.
    {
        server_prefill_plan_input in;
        in.n_batch_max  = 8192;
        in.model = two_parts(2546);
        in.slots = { make_slot(0, 10000, 0, 0, -1, false) };
        const auto p = server_prefill_plan_solve(in, oracle_ds41);
        verify_plan_invariants(in, p, oracle_ds41);
        // 2 encoder passes (8192 + 1808) + 1 clamped decoder pass (2546 <= 4096) = 3 passes, 12546 real tokens.
        CHECK_COND(p.cost.total_passes() == 3);
        CHECK_COND(p.cost.total_real_tokens == 12546);
    }

    // G. Production task 503/504 scenario: two 3228/3226 prompts sharing 3199-token system prompt deduplicate cleanly.
    {
        auto oracle_prod = oracle_of([](int32_t k, int32_t /*cells_end*/, const std::vector<int32_t> & /*others*/) -> caps {
            return { (8192 / k) * k, (5104 / k) * k };
        });
        server_prefill_plan_input in;
        in.n_batch_max  = 8192;
        in.model = two_parts(2546);
        in.slots = {
            make_slot(0, 3228, 0, 0, 3199, false),
            make_slot(1, 3226, 0, 0, 3199, false),
        };
        in.shared_prefix = { { 3227, 3199 }, { 3199, 3227 } };
        const auto p = server_prefill_plan_solve(in, oracle_prod);
        verify_plan_invariants(in, p, oracle_prod);
        CHECK_COND(p.used_dedup);
        CHECK_COND(p.cost.total_passes() == 4);
        CHECK_COND(p.cost.total_real_tokens == 5857);

        auto in_nd = in;
        in_nd.shared_prefix.clear();
        const auto p_nd = server_prefill_plan_solve(in_nd, oracle_prod);
        verify_plan_invariants(in_nd, p_nd, oracle_prod);
        CHECK_COND(p_nd.cost.total_passes() == 4);
        CHECK_COND(p_nd.cost.total_real_tokens == 11602);
    }

    // E. K = 8 scaling & asymmetric SWA replay + causal media + sys ckpt performance test.
    {
        server_prefill_plan_input in8;
        in8.model = two_parts();
        in8.n_batch_max = 8192;
        for (int i = 0; i < 8; ++i) {
            auto s = make_slot(i, 6000 + i * 1200, i % 2 ? 3000 : 0, i % 2 ? 4374 : 0, 1800, i % 2 == 1);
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
                (long long) dt_ms, (long long) p8.cost.total_passes());
    }
}

// Exact O(L_tot) reference DP matching llama_context::ced_flush_decoder_run() (flush_run).
static server_prefill_cost ref_decoder_flush_cost(
        const std::vector<int32_t> & deferred_lens,
        const std::vector<int32_t> & cells_end,
        int32_t                      tail_rows,
        const server_prefill_oracle_fn & oracle) {
    struct stream_t {
        int32_t len;
        int32_t cells;
    };
    std::vector<stream_t> st;
    for (size_t i = 0; i < deferred_lens.size(); ++i) {
        if (deferred_lens[i] > 0) {
            const int32_t len = tail_rows > 0 ? std::min(deferred_lens[i], tail_rows) : deferred_lens[i];
            st.push_back({ len, cells_end[i] });
        }
    }
    server_prefill_cost out;
    if (st.empty()) {
        return out;
    }
    const int32_t k = (int32_t) st.size();
    int32_t L_tot = 0;
    int64_t real_sum = 0;
    server_prefill_pass pass;
    pass.tail = true;
    for (const auto & s : st) {
        L_tot = std::max(L_tot, s.len);
        real_sum += s.len;
        pass.slots.push_back({ s.cells, 0, s.len });
    }
    pass.rows_max = k*L_tot;
    const int32_t dec_ub = std::max<int32_t>(k, oracle(pass));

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
    out.n_passes[SERVER_PREFILL_PASS_STREAM] = dp[L_tot].chunks;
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
                const int32_t cap = oracle(pass_of(input, cur, sub));
                std::vector<int32_t> adv(ks, 0);
                std::function<void(int)> enum_adv = [&](int pos) {
                    if (pos == ks) {
                        int32_t max_t = 0;
                        int64_t sum_t = 0;
                        std::vector<int32_t> nxt = cur;
                        std::vector<int32_t> fl(K, 0);
                        std::vector<int32_t> ce(K, 0);
                        bool any_ced_finish = false;
                        for (int j = 0; j < ks; ++j) {
                            const int idx = sub[j];
                            max_t = std::max(max_t, adv[j]);
                            sum_t += adv[j];
                            nxt[idx] += adv[j];
                            if (nxt[idx] == goal[idx]) {
                                any_ced_finish = true;
                                fl[idx] = input.slots[idx].deferred_tokens + nxt[idx];
                                const int32_t aft = std::max<int32_t>(0, nxt[idx] - input.slots[idx].swa_replay_len);
                                ce[idx] = input.slots[idx].cached_tokens + aft;
                            }
                        }
                        if ((int64_t) ks * max_t > (int64_t) cap) {
                            return;
                        }
                        server_prefill_cost dec_c;
                        if (any_ced_finish) {
                            dec_c = ref_decoder_flush_cost(fl, ce, input.model.tail_rows, oracle);
                        }
                        auto sub_res = dfs(nxt);
                        const std::pair<int64_t, int64_t> cand = {
                            1 + dec_c.total_passes() + sub_res.first,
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
                        enum_adv(pos + 1);
                    }
                };
                enum_adv(0);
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
        auto oracle_log7 = oracle_of([](int32_t k, int32_t /*cells_end*/, const std::vector<int32_t> & /*others*/) -> caps {
            return { (6800 / k) * k, (10240 / k) * k };
        });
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
        in.model = two_parts(5081);
        for (int i = 0; i < 7; ++i) {
            auto s = make_slot(i, cfgs[i].total, cfgs[i].cached, 0, -1, true);
            s.slot_id     = cfgs[i].id;
            s.has_media   = true;
            s.media_spans = { { cfgs[i].img_start, cfgs[i].img_len, true } };
            in.slots.push_back(std::move(s));
        }

        const auto plan = server_prefill_plan_solve(in, oracle_log7);
        verify_plan_invariants(in, plan, oracle_log7);
        CHECK_COND(plan.cost.total_passes() == 3);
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
        CHECK_COND(plan2.cost.total_passes() == 2);
        CHECK_COND(plan2.steps.size() == 1);
        CHECK_COND(plan2.steps[0].slot_idxs.size() == 7);
    }

    // I. Brute-force CED optimality tests including decoder flushes (K=2..4).
    {
        auto oracle_ced_bigdec = oracle_of([](int32_t k, int32_t /*cells_end*/, const std::vector<int32_t> & /*others*/) -> caps {
            return { (12 / k) * k, (36 / k) * k };
        });
        server_prefill_plan_input in1;
        in1.model = two_parts();
        in1.n_batch_max = 16;
        in1.slots = {
            make_slot(0, 10, 0, 0, -1, false),
            make_slot(1,  4, 0, 0, -1, false),
            make_slot(2,  4, 0, 0, -1, false),
        };
        const int64_t bf1 = brute_force_min_ced_passes(in1, oracle_ced_bigdec);
        const auto p1 = server_prefill_plan_solve(in1, oracle_ced_bigdec);
        verify_plan_invariants(in1, p1, oracle_ced_bigdec);
        CHECK_COND(p1.cost.total_passes() == bf1);
        CHECK_COND(p1.cost.total_passes() == 3); // 2 enc + 1 merged dec

        auto oracle_ced_smalldec = oracle_of([](int32_t k, int32_t /*cells_end*/, const std::vector<int32_t> & /*others*/) -> caps {
            return { (12 / k) * k, (6 / k) * k };
        });
        server_prefill_plan_input in2;
        in2.model = two_parts();
        in2.n_batch_max = 16;
        in2.slots = {
            make_slot(0, 10, 0, 0, -1, false),
            make_slot(1,  6, 0, 0, -1, false),
            make_slot(2,  4, 0, 0, -1, false),
        };
        const int64_t bf2 = brute_force_min_ced_passes(in2, oracle_ced_smalldec);
        const auto p2 = server_prefill_plan_solve(in2, oracle_ced_smalldec);
        verify_plan_invariants(in2, p2, oracle_ced_smalldec);
        CHECK_COND(p2.cost.total_passes() == bf2);

        // CED with causal + non-causal media and cell-bucket cliff.
        auto oracle_ced_cliff = oracle_of([](int32_t k, int32_t cells_end, const std::vector<int32_t> & /*others*/) -> caps {
            if (cells_end <= 4096) {
                return { k * 6, k * 12 };
            }
            return { k * 3, k * 6 };
        });
        server_prefill_plan_input in3;
        in3.model = two_parts();
        in3.n_batch_max = 24;
        auto s0 = make_slot(0, 4100, 4090, 0, -1, false);
        s0.has_media = true;
        s0.media_spans = { { 2, 3, true } };
        auto s1 = make_slot(1, 4098, 4090, 0, -1, false);
        s1.has_media = true;
        s1.media_spans = { { 4, 3, false } };
        auto s2 = make_slot(2, 4096, 4090, 0, -1, false);
        in3.slots = { s0, s1, s2 };
        const int64_t bf3 = brute_force_min_ced_passes(in3, oracle_ced_cliff);
        const auto p3 = server_prefill_plan_solve(in3, oracle_ced_cliff);
        verify_plan_invariants(in3, p3, oracle_ced_cliff);
        CHECK_COND(p3.cost.total_passes() == bf3);

        // Asymmetric K=4 CED optimality.
        auto oracle_ced_k4 = oracle_of([](int32_t k, int32_t /*cells_end*/, const std::vector<int32_t> & /*others*/) -> caps {
            int32_t eu = 8;
            if (k == 1 || k == 2) { eu = 10; }
            else if (k == 3) { eu = 9; }
            return { eu, (24 / k) * k };
        });
        server_prefill_plan_input in4;
        in4.model = two_parts();
        in4.n_batch_max = 16;
        in4.slots = {
            make_slot(0, 7, 0, 0, -1, false),
            make_slot(1, 5, 0, 0, -1, false),
            make_slot(2, 3, 0, 0, -1, false),
            make_slot(3, 2, 0, 0, -1, false),
        };
        const int64_t bf4 = brute_force_min_ced_passes(in4, oracle_ced_k4);
        const auto p4 = server_prefill_plan_solve(in4, oracle_ced_k4);
        verify_plan_invariants(in4, p4, oracle_ced_k4);
        CHECK_COND(p4.cost.total_passes() == bf4);
    }

    // J. Exact eval_decoder_flush_cost vs O(L_tot) reference DP (cross-breakpoint & non-contiguous span).
    {
        // Cross-breakpoint chunking: L_tot = 1059, stream 1 = 681 -> bp = 378, dec_ub = 1200 -> S_2 = 600.
        // Optimal 2 chunks [0, 459) (crosses bp=378 with dist=459 <= S_2=600) + [459, 1059) (k=2).
        auto oracle_j1 = oracle_of([](int32_t k, int32_t /*cells_end*/, const std::vector<int32_t> & /*others*/) -> caps {
            return { 8192, (1200 / k) * k };
        });
        server_prefill_plan_input inj1;
        inj1.model = two_parts();
        inj1.n_batch_max = 8192;
        inj1.slots = {
            make_slot(0, 1059, 0, 0, -1, false),
            make_slot(1,  681, 0, 0, -1, false),
        };
        const auto pj1 = server_prefill_plan_solve(inj1, oracle_j1);
        verify_plan_invariants(inj1, pj1, oracle_j1);
        const auto ref1 = ref_decoder_flush_cost({ 1059, 681 }, { 1059, 681 }, 0, oracle_j1);
        CHECK_COND(pj1.steps.size() == 1);
        CHECK_COND(pj1.cost.total_passes() == 1 + ref1.total_passes());
        CHECK_COND(pj1.cost.total_padded_rows == (2 * 1059 - (1059 + 681)) + ref1.total_padded_rows);

        // Non-contiguous active span [1000, 100, 1000]: stream 1 is padded even though middle stream has len 100.
        auto oracle_j2 = oracle_of([](int32_t k, int32_t /*cells_end*/, const std::vector<int32_t> & /*others*/) -> caps {
            return { 8192, (900 / k) * k };
        });
        server_prefill_plan_input inj2;
        inj2.model = two_parts();
        inj2.n_batch_max = 8192;
        inj2.slots = {
            make_slot(0, 1000, 0, 0, -1, false),
            make_slot(1,  100, 0, 0, -1, false),
            make_slot(2, 1000, 0, 0, -1, false),
        };
        const auto pj2 = server_prefill_plan_solve(inj2, oracle_j2);
        verify_plan_invariants(inj2, pj2, oracle_j2);
        const auto ref2 = ref_decoder_flush_cost({ 1000, 100, 1000 }, { 1000, 100, 1000 }, 0, oracle_j2);
        CHECK_COND(pj2.steps.size() == 1);
        CHECK_COND(pj2.cost.total_passes() == 1 + ref2.total_passes());
        CHECK_COND(pj2.cost.total_padded_rows == (3 * 1000 - 2100) + ref2.total_padded_rows);
    }

    // K. what fits falls with the cells in steps (GLM-5.4 on the owner's GPUs): as few passes as full ones take, none tiny but one
    {
        auto oracle_steps = oracle_of([](int32_t /*k*/, int32_t cells_end, const std::vector<int32_t> & /*others*/) -> caps {
            const int32_t n = (cells_end + 4095)/4096;
            const int32_t ub = n <= 6 ? 6144 : std::max(1280, 6144 - 256*(n - 6));
            return { ub, 2552 };
        });
        for (const int32_t total : { 12200, 30000, 61000, 100000, 127000 }) {
            server_prefill_plan_input ink;
            ink.n_batch_max = 6144;
            ink.slots = { make_slot(0, total) };
            const auto pk = server_prefill_plan_solve(ink, oracle_steps);
            verify_plan_invariants(ink, pk, oracle_steps);
            size_t n_full = 0;
            for (int32_t pos = 0; pos < total; ++n_full) {
                pos += oracle_steps(pass_of(ink, { pos }, { 0 }));
            }
            CHECK_COND(pk.steps.size() == n_full);
            CHECK_COND(std::count_if(pk.steps.begin(), pk.steps.end(), [](const auto & st) { return st.rows < 1024; }) <= 1);
            // a small remainder goes where a DEC pass has the tier: first
            ink.costs = priced({ 90000000, 4500.0 }, { 3000000, 150000.0 }, { 2000000, 100000.0 }, 640, 128);
            const auto pr = server_prefill_plan_solve(ink, oracle_steps);
            verify_plan_invariants(ink, pr, oracle_steps);
            CHECK_COND(pr.steps.size() == n_full && !(pk.cost < server_prefill_cost()));
        }
    }

    // L. a picture that is longer than what fits a ubatch runs alone in several of them, text beside it does not
    {
        auto oracle_small = oracle_of([](int32_t k, int32_t cells_end, const std::vector<int32_t> & /*others*/) -> caps {
            const int32_t ub = cells_end <= 100000 ? 4096 : 1280;
            return { ub/k*k, ub/k*k };
        });
        server_prefill_plan_input in;
        in.n_batch_max = 6144;
        for (int i = 0; i < 2; ++i) {
            auto s = make_slot(i, 101000 + 40 + 2000 + 10, 101000);
            s.has_media = true;
            s.media_spans = { { 40, 2000, true } };
            in.slots.push_back(s);
        }
        const auto plan = server_prefill_plan_solve(in, oracle_small);
        verify_plan_invariants(in, plan, oracle_small);
        int64_t n_ubatches = plan.cost.total_passes();
        CHECK_COND(plan.cost.n_unfit == 0 && n_ubatches == 2 + 2*2); // the texts together, each picture in 1280 + 720 rows
    }

    // M. too little memory for the cells: the plan says from where on nothing fits. a prompt that does fit goes first
    {
        auto oracle_full = oracle_of([](int32_t k, int32_t cells_end, const std::vector<int32_t> & others) -> caps {
            int64_t cells = (int64_t) k*cells_end;
            for (int32_t c : others) {
                cells += c;
            }
            return cells <= 100000 ? caps { 4096/k*k, 4096/k*k } : caps {};
        });
        server_prefill_plan_input in;
        in.n_batch_max = 4096;
        in.slots = { make_slot(0, 95000, 60000), make_slot(1, 9000, 1000) };
        const auto plan = server_prefill_plan_solve(in, oracle_full);
        CHECK_COND(plan.cost.n_unfit > 0 && plan.steps[0].fits);
        bool fits = true;
        for (const auto & st : plan.steps) {
            CHECK_COND(fits || !st.fits); // (once nothing fits, nothing later does)
            fits = st.fits;
        }
        in.slots = { make_slot(0, 125000, 100000) };
        CHECK_COND(!server_prefill_plan_solve(in, oracle_full).steps[0].fits);
    }

    std::printf("  [PASS] CED sync & regression tests\n");
}

static void test_glm5_planner_features() {
    std::printf("Running GLM-5.3 planner feature tests (free checkpoints, uneven packing, dedup)...\n");

    auto oracle_glm5 = oracle_of([](int32_t k, int32_t cells_end, const std::vector<int32_t> & /*others*/) -> caps {
        const int32_t base_enc = (cells_end <= 16384) ? 2048 : 1024;
        const int32_t eu = std::max(k, (base_enc / k) * k);
        return { eu, eu };
    });

    // 1. a checkpoint of a model in one part: emits SERVER_PREFILL_STEP_CKPT at 0 extra pass cost.
    {
        server_prefill_plan_input in;
        in.n_batch_max = 2048;
        auto s0 = make_slot(0, 2500, 0, 0, 1200, false);
        in.slots = { s0 };
        const auto plan = server_prefill_plan_solve(in, oracle_glm5);
        verify_plan_invariants(in, plan, oracle_glm5);
        bool saw_ckpt = false;
        int64_t batch_passes = 0;
        for (const auto & st : plan.steps) {
            if (st.type == SERVER_PREFILL_STEP_CKPT) {
                saw_ckpt = true;
            } else if (st.type == SERVER_PREFILL_STEP_BATCH) {
                batch_passes++;
            }
        }
        CHECK_COND(saw_ckpt);
        // Zero CED flush pass cost: total_passes equals pure encoder batch passes (1200 + 1300 = 2 passes at <=16384).
        CHECK_COND(plan.cost.total_passes() == batch_passes);
        CHECK_COND(plan.cost.total_passes() == 2);
        CHECK_COND(plan.cost.total_real_tokens == 2500);
    }

    // 2. Uneven GLM-5.3 packing minimizes passes using subset selection and trailing-pad ubatches.
    {
        // (a) s0=2500, s1=600 at n_batch_max=2048 -> 2 passes (vs 3 sequential: [2048,1024] + [452,600] or [1476,0] + [1024,600]).
        server_prefill_plan_input in;
        in.n_batch_max = 2048;
        in.slots = {
            make_slot(0, 2500, 0, 0, -1, false),
            make_slot(1,  600, 0, 0, -1, false),
        };
        const auto plan = server_prefill_plan_solve(in, oracle_glm5);
        verify_plan_invariants(in, plan, oracle_glm5);
        CHECK_COND(plan.cost.total_passes() == 2);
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
            make_slot(0, 800, 0, 0, -1, false),
            make_slot(1, 600, 0, 0, -1, false),
        };
        const auto plan = server_prefill_plan_solve(in, oracle_glm5);
        verify_plan_invariants(in, plan, oracle_glm5);
        CHECK_COND(plan.cost.total_passes() == 1);
        CHECK_COND(plan.steps.size() == 1);
        CHECK_COND(plan.steps[0].slot_idxs.size() == 2);
        CHECK_COND(plan.steps[0].need_output);
    }

    // 3. Shared-prefix DEDUP_COPY with a checkpoint across K=4 slots.
    {
        server_prefill_plan_input in;
        in.n_batch_max = 2048;
        for (int i = 0; i < 4; ++i) {
            auto s = make_slot(i, 4200 + 50 * i, 0, 0, 1500, false);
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

static std::vector<server_prefill_sample> line_samples(std::initializer_list<int64_t> rows, int64_t fixed_us, double row_us, int64_t mib = 0) {
    std::vector<server_prefill_sample> res;
    for (int64_t r : rows) {
        res.push_back({ r, fixed_us + (int64_t) (row_us * (double) r), mib });
    }
    return res;
}

static void test_fit() {
    std::printf("Running pass time fit tests (Theil-Sen, ready, last samples, tier, prices)...\n");

    // 1. passes on a line give it back exactly; ready from 4 passes whose rows span 2x
    {
        const auto f = server_prefill_fit_samples(line_samples({ 100, 400, 800, 1600, 200, 1200 }, 2000000, 3000.0));
        CHECK_COND(f.ready && f.cost.fixed_us == 2000000 && f.cost.row_us == 3000.0);
        CHECK_COND(!server_prefill_fit_samples({}).ready);
        CHECK_COND(!server_prefill_fit_samples(line_samples({ 100, 400, 800 }, 2000000, 3000.0)).ready);
        CHECK_COND(!server_prefill_fit_samples(line_samples({ 500, 600, 700, 999 }, 2000000, 3000.0)).ready);
        CHECK_COND(server_prefill_fit_samples(line_samples({ 500, 600, 700, 1000 }, 2000000, 3000.0)).ready);
        // passes of one size give no slope: the median time
        const auto one = server_prefill_fit_samples(line_samples({ 4, 4, 4, 4, 4 }, 1420000, 0.0));
        CHECK_COND(!one.ready && one.cost.row_us == 0.0 && one.cost.fixed_us == 1420000);
        // the fit never goes negative
        const auto neg = server_prefill_fit_samples(line_samples({ 100, 200, 400, 800 }, 100000, -50.0));
        CHECK_COND(neg.cost.row_us == 0.0 && neg.cost.fixed_us >= 0);
    }

    // 2. a quarter of the passes slowed down 3x by something else moves the fit by a few percent
    {
        auto s = line_samples({ 300, 600, 900, 1200, 1500, 1800, 2100, 2400, 2700, 3000, 3300, 3600 }, 5410000, 2280.0);
        for (int i : { 1, 6, 10 }) {
            s[i].us *= 3;
        }
        const auto f = server_prefill_fit_samples(s);
        CHECK_COND(f.ready);
        CHECK_COND(std::abs(f.cost.row_us - 2280.0) < 0.1*2280.0);
        CHECK_COND(std::llabs(f.cost.fixed_us - 5410000) < 0.1*5410000);
    }

    // 3. the last 8 passes of a kind in each size class (rows 1, 2-3, 4-7, ...) and the last 16 reservations: older
    //    ones drop out, but many short passes do not push out the long ones
    {
        server_prefill_timing tm;
        const std::initializer_list<int64_t> rows = { 600, 800, 1200, 1600, 2400, 3200 };
        for (int rep = 0; rep < 8; ++rep) {
            for (int64_t r : rows) {
                tm.add_pass(SERVER_PREFILL_PASS_STREAM, r, 30000000 + 9000*r, 0); // slow
            }
        }
        for (int rep = 0; rep < 8; ++rep) {
            for (int64_t r : rows) {
                tm.add_pass(SERVER_PREFILL_PASS_STREAM, r, 5000000 + 2000*r, 0);
            }
        }
        CHECK_COND(tm.passes[SERVER_PREFILL_PASS_STREAM].size() == 3*8);
        {
            // passes that upload experts ahead are faster: a curve for 0, 1 and 2 tensors, joined where the memory ends
            server_prefill_timing ta;
            const auto us = [](int64_t rows, int64_t ahead) { return 20000000 + 2500*rows - ahead*(2000000 + 200*rows); };
            for (int64_t r : { 700, 1200, 2500, 4000, 7000, 12000 }) {
                for (int64_t n = 0; n < 3; ++n) {
                    ta.add_pass(SERVER_PREFILL_PASS_STREAM, r, us(r, n), 0, n);
                }
            }
            CHECK_COND(ta.passes[SERVER_PREFILL_PASS_STREAM].size() == 18);
            const auto near = [](int64_t a, int64_t b) { return std::llabs(a - b) < b/50; };
            for (const auto & [one, two] : { std::pair<int64_t, int64_t>{ 0, 0 }, { 9000, 5000 }, { 5000, 0 }, { 5000, 5000 }, { INT32_MAX, 6000 }, { INT32_MAX, INT32_MAX } }) {
                ta.ahead_rows = { one, two };
                const auto f = ta.fit(SERVER_PREFILL_PASS_STREAM, 0);
                CHECK_COND(f.ready);
                int64_t prev = 0;
                for (int64_t r = 700; r <= 12000; r += 50) {
                    const int64_t t = f.cost.at(r);
                    CHECK_COND(near(t, us(r, r <= two ? 2 : r <= one ? 1 : 0)));
                    CHECK_COND(t >= prev);
                    prev = t;
                }
            }
            // too few passes with 1: priced as without
            server_prefill_timing tf;
            for (int64_t r : { 700, 1200, 2500, 4000, 7000, 12000 }) {
                tf.add_pass(SERVER_PREFILL_PASS_STREAM, r, us(r, 0), 0, 0);
            }
            const auto plain = tf.fit(SERVER_PREFILL_PASS_STREAM, 0);
            tf.add_pass(SERVER_PREFILL_PASS_STREAM, 4000, us(4000, 1), 0, 1);
            tf.ahead_rows = { 9000, 5000 };
            CHECK_COND(near(tf.fit(SERVER_PREFILL_PASS_STREAM, 0).cost.at(4000), plain.cost.at(4000)));
            // 3 of them, in a range too narrow for a curve: by how much they were faster
            tf.add_pass(SERVER_PREFILL_PASS_STREAM, 4400, us(4400, 1), 0, 1);
            tf.add_pass(SERVER_PREFILL_PASS_STREAM, 5000, us(5000, 1), 0, 1);
            const auto some = tf.fit(SERVER_PREFILL_PASS_STREAM, 0);
            CHECK_COND(near(some.cost.at(4000), us(4000, 1)) && near(some.cost.at(6000), us(6000, 1)) && near(some.cost.at(12000), us(12000, 0)));
        }
        {
            // rows that attend to more cells take longer, from 32768 on less (selected ones): found from the passes of prompts of different lengths
            server_prefill_timing tc;
            const auto us = [](int64_t rows, int64_t cells, int64_t ahead) {
                return 18000000 + 1500*rows + (int64_t) ((cells < 32768 ? 0.055 : 0.02)*(double) (rows*cells)) - ahead*(1000000 + 300*rows);
            };
            for (int64_t r : { 700, 1500, 3000, 6000, 12000 }) {
                tc.add_pass(SERVER_PREFILL_PASS_STREAM, r, us(r, r, 0), 0, 0, r);
            }
            CHECK_COND(tc.cells.us.empty()); // each size at one length only: not known
            for (int64_t c : { 14000, 21000, 29000, 40000, 58000 }) {
                for (int64_t r : { 3500, 7000, 10000 }) {
                    const int64_t n = r < 8000;
                    tc.add_pass(SERVER_PREFILL_PASS_STREAM, r, us(r, c, n)*(c == 21000 && r == 7000 ? 2 : 1), 0, n, c); // (one of them much too slow)
                }
            }
            CHECK_COND(tc.cells.us.size() == 4 && std::fabs(tc.cells.us[1] - 0.055) < 0.008 && std::fabs(tc.cells.us[2] - 0.055) < 0.008 && std::fabs(tc.cells.us[3] - 0.02) < 0.006);
            const auto cc = tc.costs(0, 0, 0);
            for (const auto & [r, c] : { std::pair<int64_t, int64_t>{ 4000, 4000 }, { 10000, 30000 }, { 9000, 60000 } }) {
                const double p = (double) cc.price_ahead[0].at(r) + cc.cells.per_row(c)*(double) r;
                CHECK_COND(std::fabs(p/(double) us(r, c, 0) - 1.0) < 0.08);
            }
        }
        {
            // from 3584 rows on the passes stream other experts: a curve on each side, a step between them
            server_prefill_timing ts;
            ts.residual_rows = 3584;
            const auto us = [](int64_t r) { return 5000000 + 2000*r + (r >= 3584 ? 15000000 : 0); };
            for (int64_t r : { 600, 800, 1200, 1600, 2400, 3200 }) {
                ts.add_pass(SERVER_PREFILL_PASS_STREAM, r, us(r), 0);
            }
            CHECK_COND(std::llabs(ts.fit(SERVER_PREFILL_PASS_STREAM, 0).cost.at(8192) - (5000000 + 2000*8192)) <= 2);
            for (int64_t r : { 3600, 5000, 7000, 8000 }) {
                ts.add_pass(SERVER_PREFILL_PASS_STREAM, r, us(r), 0);
            }
            const auto fs = ts.fit(SERVER_PREFILL_PASS_STREAM, 0);
            CHECK_COND(fs.ready);
            for (int64_t r : { 600, 1000, 3583, 3584, 5000, 8192 }) {
                CHECK_COND(std::llabs(fs.cost.at(r) - us(r)) <= 4);
            }
            for (int64_t r : { 1, 600, 3583, 3584, 8192 }) {
                CHECK_COND(fs.cost.fixed_us + (int64_t) (fs.cost.row_us * (double) r) <= fs.cost.at(r) + 4); // the bound
            }
        }
        const auto f = tm.fit(SERVER_PREFILL_PASS_STREAM, 0);
        CHECK_COND(f.ready);
        for (int64_t r : { 1, 600, 1000, 3200, 8192 }) {
            CHECK_COND(std::llabs(f.cost.at(r) - (5000000 + 2000*r)) <= 2);
        }
        for (int i = 0; i < 4; ++i) {
            tm.add_pass(SERVER_PREFILL_PASS_DEC, 300, 7000000, 0);
        }
        for (int i = 0; i < 100; ++i) {
            tm.add_pass(SERVER_PREFILL_PASS_DEC, 4 + i % 4, 600000, i < 2 ? 0 : 12000);
        }
        // (the many with the usual tier do not push out the two without one)
        CHECK_COND(tm.passes[SERVER_PREFILL_PASS_DEC].size() == 4 + 2 + 8);
        CHECK_COND(tm.passes[SERVER_PREFILL_PASS_DEC].front().rows == 300);
        for (int i = 0; i < 20; ++i) {
            tm.add_reserve(i < 4 ? 9000000 : 200000 + 1000*i);
        }
        CHECK_COND(tm.reserves_us.size() == 16 && tm.reserve_us() == 200000 + 1000*12 - 500); // the median of 4..19
        // the gaps: the last 16, their median
        CHECK_COND(tm.gap_us() == 0);
        for (int i = 0; i < 20; ++i) {
            tm.add_gap(i < 4 ? 9000000 : 100000 + 1000*i);
        }
        CHECK_COND(tm.gaps_us.size() == 16 && tm.gap_us() == 100000 + 1000*12 - 500);
        CHECK_COND(tm.costs(0, 0, 0).gap_us == tm.gap_us());
    }

    // 4. DEC: one curve for every size of the tier, which saves a share of the time
    {
        const auto us = [](int64_t rows, int64_t mib) { return (int64_t) ((900000 + 30000*rows) * (1.0 - 0.00005*(double) mib)); };
        server_prefill_timing tm;
        for (int64_t rows : { 20, 40, 80, 160, 320 }) {
            tm.add_pass(SERVER_PREFILL_PASS_DEC, rows, us(rows, 10000), 10000);
        }
        // only one size measured: nothing known about another one
        CHECK_COND(tm.tier_saves() == 0.0 && tm.tier_max_mib() == 10000);
        CHECK_COND(std::llabs(tm.fit(SERVER_PREFILL_PASS_DEC, 0).cost.at(100) - us(100, 10000)) <= 10);
        for (int64_t rows : { 20, 40, 160, 320 }) {
            tm.add_pass(SERVER_PREFILL_PASS_DEC, rows, us(rows, 0), 0);
        }
        CHECK_COND(std::fabs(tm.tier_saves() - 0.00005) < 1e-6);
        for (int64_t mib : { 0, 2500, 5000, 10000 }) {
            for (int64_t rows : { 1, 20, 100, 300 }) {
                const auto f = tm.fit(SERVER_PREFILL_PASS_DEC, mib);
                CHECK_COND(f.ready && std::llabs(f.cost.at(rows) - us(rows, mib)) <= us(rows, mib)/1000);
            }
        }
        // a larger tier than any measured counts as the largest one
        CHECK_COND(tm.fit(SERVER_PREFILL_PASS_DEC, 20000).cost.at(100) == tm.fit(SERVER_PREFILL_PASS_DEC, 10000).cost.at(100));
        // the prices of a plan: with the tier now, and without one
        for (int64_t rows : { 1000, 2000, 4000, 8000 }) {
            tm.add_pass(SERVER_PREFILL_PASS_STREAM, rows, 5000000 + 2000*rows, 0);
        }
        const auto c = tm.costs(640, 640, 5000);
        CHECK_COND(std::llabs(c.pass_us(SERVER_PREFILL_PASS_DEC, 100, true)  - us(100, 5000)) <= 4000);
        CHECK_COND(std::llabs(c.pass_us(SERVER_PREFILL_PASS_DEC, 100, false) - us(100, 0)) <= 4000);
        // passes that took longer with a larger tier: it saves nothing
        server_prefill_timing up;
        for (int64_t rows : { 20, 40, 80, 160, 320 }) {
            up.add_pass(SERVER_PREFILL_PASS_DEC, rows, 10000*rows, 0);
            up.add_pass(SERVER_PREFILL_PASS_DEC, rows, 12000*rows, 8000);
        }
        CHECK_COND(up.tier_saves() == 0.0);
    }

    // 5. the prices: none before STREAM is ready (plans compare by passes); then a kind not ready costs a STREAM pass
    {
        server_prefill_timing tm;
        for (const auto & x : line_samples({ 4, 6 }, 1100000, 55000.0)) {
            tm.add_pass(SERVER_PREFILL_PASS_DEC, x.rows, x.us, 0);
        }
        for (const auto & x : line_samples({ 2000, 8192, 8192 }, 19360000, 2600.0)) {
            tm.add_pass(SERVER_PREFILL_PASS_STREAM, x.rows, x.us, 0);
        }
        tm.add_reserve(300000);
        auto c = tm.costs(640, 384, 3000);
        CHECK_COND(!c.priced && c.tier_rows == 640 && c.cpu_rows == 384 && c.reserve_us == 0);
        for (const auto & p : c.price) {
            CHECK_COND(p.fixed_us == 0 && p.row_us == 0.0);
        }
        tm.add_pass(SERVER_PREFILL_PASS_STREAM, 1000, 19360000 + 2600000, 0);
        c = tm.costs(640, 384, 3000);
        CHECK_COND(c.priced && c.reserve_us == 300000);
        CHECK_COND(std::llabs(c.price[SERVER_PREFILL_PASS_STREAM].at(1000) - (19360000 + 2600000)) <= 2);
        CHECK_COND(c.price[SERVER_PREFILL_PASS_DEC].at(1000) == c.price[SERVER_PREFILL_PASS_STREAM].at(1000));
        CHECK_COND(c.price_no_tier.at(1000) == c.price[SERVER_PREFILL_PASS_STREAM].at(1000));
        for (const auto & x : line_samples({ 10, 20 }, 1100000, 55000.0)) {
            tm.add_pass(SERVER_PREFILL_PASS_DEC, x.rows, x.us, 0);
        }
        c = tm.costs(640, 384, 3000);
        for (int64_t r : { 1, 4, 13, 20, 300 }) {
            CHECK_COND(std::llabs(c.price[SERVER_PREFILL_PASS_DEC].at(r) - (1100000 + 55000*r)) <= 2);
        }
    }

    // 7. the curve: a pass of a few rows reads few experts, a larger one more until it reads all it can. The owner's GLM
    //    DEC passes (12 GiB tier): the line through them was 40 % low at 46 rows and 30 % high at 300
    {
        const std::vector<server_prefill_sample> glm = {
            { 1, 469962, 0 }, { 4, 832386, 0 }, { 4, 602038, 0 }, { 4, 583572, 0 }, { 4, 886920, 0 }, { 4, 862098, 0 },
            { 4, 501173, 0 }, { 4, 457860, 0 }, { 4, 455443, 0 }, { 8, 624551, 0 }, { 11, 1562865, 0 }, { 14, 2012240, 0 },
            { 16, 3808030, 0 }, { 16, 2350940, 0 }, { 16, 950152, 0 }, { 17, 3903152, 0 }, { 23, 2338240, 0 }, { 28, 4133277, 0 },
            { 46, 6638634, 0 }, { 46, 6495185, 0 }, { 46, 7157067, 0 }, { 46, 6742497, 0 }, { 47, 5716684, 0 }, { 53, 3248389, 0 },
            { 74, 7044850, 0 }, { 112, 10639821, 0 }, { 160, 11671190, 0 }, { 181, 14555139, 0 }, { 237, 15156389, 0 },
            { 288, 18005750, 0 }, { 294, 18857978, 0 }, { 301, 18489653, 0 },
        };
        const auto line  = server_prefill_fit_samples(glm);
        const auto curve = server_prefill_curve_samples(glm);
        CHECK_COND(curve.ready == line.ready && curve.ready && curve.cost.knots.size() >= 4);
        // closer to what the passes took than the line, at both ends of the bend
        for (const auto & [r, us] : std::vector<std::pair<int64_t, int64_t>> { { 46, 6700000 }, { 300, 18500000 } }) {
            CHECK_COND(4*std::llabs(curve.cost.at(r) - us) < 3*std::llabs(line.cost.at(r) - us));
        }
        // never falls, no jump past the samples, and the line of the A* bounds is at or below it everywhere
        int64_t prev = 0;
        for (int64_t r = 1, step = 1; r <= 20000; r += step, step = r < 700 ? 1 : 97) {
            const int64_t v = curve.cost.at(r);
            CHECK_COND(v >= prev && v - prev < step*1000000); // < 1 s per row: no step at a knot or past the samples
            CHECK_COND(curve.cost.fixed_us + (int64_t) (curve.cost.row_us * (double) r) <= v + 1);
            CHECK_COND(curve.cost.fixed_us >= 0 && curve.cost.row_us >= 0.0);
            prev = v;
        }
        // a knot that falls is averaged with its neighbour: the knots never fall
        auto dip = line_samples({ 8, 10, 12, 16, 20, 24, 32, 40, 48 }, 1000000, 50000.0);
        for (int64_t r : { 64, 80, 96, 128, 160, 192 }) {
            dip.push_back({ r, 1000000 + 50000*16, 0 }); // larger passes as fast as one of 16 rows, some faster
        }
        dip.push_back({ 70, 900000, 0 });
        dip.push_back({ 90, 950000, 0 });
        const auto dc = server_prefill_curve_samples(dip);
        CHECK_COND(dc.cost.knots.size() >= 2);
        for (size_t i = 1; i < dc.cost.knots.size(); ++i) {
            CHECK_COND(dc.cost.knots[i][0] > dc.cost.knots[i - 1][0] && dc.cost.knots[i][1] >= dc.cost.knots[i - 1][1]);
        }
        // samples of one or two sizes make no curve: the line
        const auto two = server_prefill_curve_samples(line_samples({ 100, 100, 400, 400 }, 2000000, 3000.0));
        CHECK_COND(two.cost.knots.empty() || std::llabs(two.cost.at(250) - (2000000 + 3000*250)) <= 2);
        CHECK_COND(server_prefill_curve_samples({}).cost.knots.empty() && !server_prefill_curve_samples({}).ready);
        // a curve that would go below 0 under its first knot stops at 0, and its bound line too
        const auto steep = server_prefill_curve_samples(line_samples({ 64, 80, 100, 128, 160, 200, 256 }, -3000000, 60000.0));
        CHECK_COND(steep.cost.at(1) >= 0 && steep.cost.fixed_us == 0 && steep.cost.row_us >= 0.0);
        for (int64_t r = 1; r <= 400; ++r) {
            CHECK_COND(steep.cost.fixed_us + (int64_t) (steep.cost.row_us * (double) r) <= steep.cost.at(r) + 1);
        }
    }

    // 6. the kind of a pass and its rows
    {
        const auto cut = [](const std::vector<int32_t> & n, int32_t share, bool pads) { return server_prefill_ubatches(n, share, pads); };
        using rows_t = std::vector<int64_t>;
        CHECK_COND(cut({ 692, 702, 5, 100 }, 1024, true) == rows_t({ 4*702 }));
        CHECK_COND(cut({ 702, 702 }, 1024, false) == rows_t({ 2*702 }));
        // without padding: a ubatch per length, of the prompts that still have tokens
        CHECK_COND(cut({ 700, 100, 300 }, 1024, false) == rows_t({ 3*100, 2*200, 400 }));
        // a picture that is longer than what fits
        CHECK_COND(cut({ 2000 }, 768, true) == rows_t({ 768, 768, 464 }));
        CHECK_COND(server_prefill_pass_kind_of(306, false, 640, 640) == SERVER_PREFILL_PASS_DEC);
        CHECK_COND(server_prefill_pass_kind_of(306, true, 640, 640) == SERVER_PREFILL_PASS_DEC);
        CHECK_COND(server_prefill_pass_kind_of(306, false, 0, 640) == SERVER_PREFILL_PASS_DEC);
        // (Qwen4: CPU_MAX 16, a decode workspace for 512 rows)
        CHECK_COND(server_prefill_pass_kind_of(306, false, 512, 16) == SERVER_PREFILL_PASS_DEC);
        CHECK_COND(server_prefill_pass_kind_of(306, true, 512, 16) == SERVER_PREFILL_PASS_STREAM);
        CHECK_COND(server_prefill_pass_kind_of(641, false, 640, 640) == SERVER_PREFILL_PASS_STREAM);
        CHECK_COND(server_prefill_pass_kind_of(1, false, 0, 0) == SERVER_PREFILL_PASS_STREAM);
    }
    std::printf("  [PASS] pass time fit tests\n");
}

// the batch passes of a plan as (kind, rows)
static std::vector<std::pair<server_prefill_pass_kind, int64_t>> plan_passes(const server_prefill_plan & plan) {
    std::vector<std::pair<server_prefill_pass_kind, int64_t>> res;
    for (const auto & st : plan.steps) {
        if (st.type == SERVER_PREFILL_STEP_BATCH) {
            res.push_back({ st.kind, st.rows });
        }
    }
    return res;
}

// A* stays exact with curves and the gap of a pass: one prompt, a random curve for STREAM (no DEC) from
// samples of a + b*rows^e (e 0.3..1: the passes measured bend that way, a larger pass costs less per row), a random G,
// passes of at most 512 rows: the plan costs what the cheapest split of the rows costs (a DP over the rows done). The
// planner tries the pass sizes that are the cheapest when a larger pass never costs more per row: with e > 1 more,
// smaller passes would cost less, and its plan costs more than the DP's (as with any line before, it does not split)
static void test_priced_optimal() {
    std::printf("Running priced optimality tests (curves, gap per pass)...\n");
    std::mt19937 rng(20261220);
    auto oracle = oracle_of([](int32_t k, int32_t /*cells_end*/, const std::vector<int32_t> & /*others*/) -> caps {
        const int32_t eu = std::max(k, 512 / k * k);
        return { eu, eu };
    });
    int n_split = 0;
    for (int c = 0; c < 30; ++c) {
        const double a = 50000.0 + (double) (rng() % 2000000);
        const double b = 1000.0 + (double) (rng() % 200000);
        const double e = 0.3 + 0.025*(double) (rng() % 29);
        std::vector<server_prefill_sample> samples;
        for (int64_t r : { 1, 2, 4, 6, 9, 16, 24, 40, 64, 100, 160, 256, 400, 512 }) {
            samples.push_back({ r, (int64_t) (a + b*std::pow((double) r, e)), 0 });
        }
        const server_prefill_fit f = server_prefill_curve_samples(samples);
        CHECK_COND(f.ready && f.cost.knots.size() >= 2);
        const int64_t gap = c % 3 == 0 ? 0 : (int64_t) (rng() % 1000000);
        server_prefill_plan_input in;
        in.n_batch_max = 512;
        const int32_t n = 200 + (int32_t) (rng() % 1800);
        in.slots = { make_slot(0, n) };
        in.costs = priced(f.cost, f.cost, f.cost, 0, 0);
        in.costs.gap_us = gap;
        const auto plan = server_prefill_plan_solve(in, oracle);
        verify_plan_invariants(in, plan, oracle);
        std::vector<int64_t> dp(n + 1, std::numeric_limits<int64_t>::max());
        dp[0] = 0;
        for (int32_t i = 1; i <= n; ++i) {
            for (int32_t r = 1; r <= std::min(i, 512); ++r) {
                dp[i] = std::min(dp[i], dp[i - r] + f.cost.at(r) + gap);
            }
        }
        CHECK_COND(plan.cost.est_us >= dp[n] && plan.cost.est_us <= dp[n] + 4); // (a few us: rounding)
        n_split += plan_passes(plan).size() > (size_t) (n + 511)/512;
    }
    std::printf("  [PASS] 30 random curves and gaps: every plan costs the cheapest split (%d split more than the fewest passes)\n", n_split);
}

// passes from so many rows on add a residual to the experts (server_prefill_costs::residual_rows): if that many rows wait, every pass
// gets them if it can, and the plan is the fastest of those that do (a DP over the rows done: the fewest passes without it, then the time)
static void test_residual() {
    std::printf("Running residual tests (no small pass of a long prompt)...\n");
    const auto solve = [](std::vector<server_prefill_slot_desc> slots, int32_t most, int32_t limit, int32_t cpu_rows, const server_prefill_fit & f, const server_prefill_pass_cost & dec) {
        auto oracle = oracle_of([=](int32_t k, int32_t /*cells_end*/, const std::vector<int32_t> & /*others*/) -> caps { return { std::max(k, most/k*k), most }; });
        server_prefill_plan_input in;
        in.n_batch_max = most;
        in.slots       = std::move(slots);
        in.costs       = priced(f.cost, dec, dec, 0, cpu_rows);
        in.costs.residual_rows = limit;
        auto plan = server_prefill_plan_solve(in, oracle);
        verify_plan_invariants(in, plan, oracle);
        return plan;
    };
    std::mt19937 rng(20261229);
    int n_cut = 0;
    for (int c = 0; c < 200; ++c) {
        const int32_t limit = c % 4 == 0 ? 1024 : 300 + (int32_t) (rng() % 1200);
        const int32_t most  = c % 5 == 0 ? limit + (int32_t) (rng() % limit) : 2*limit + (int32_t) (rng() % 6000);
        const int32_t cpu   = c % 3 == 0 ? 0 : 128;
        const int32_t n     = 100 + (int32_t) (rng() % (c % 2 ? 3*limit : 3*most));
        const double  a     = 1e6*(double) (5 + rng() % 40);
        const double  b     = 1e3*(double) (2 + rng() % 20);
        const double  step  = 1e6*(double) (rng() % 40);
        server_prefill_timing t;
        t.residual_rows = limit;
        for (double x = 100; x < 9000; x *= 1.4) {
            t.add_pass(SERVER_PREFILL_PASS_STREAM, (int64_t) x, (int64_t) (a + b*x + (x >= limit ? step : 0)), 0);
        }
        const auto f = t.fit(SERVER_PREFILL_PASS_STREAM, 0);
        const server_prefill_pass_cost dec = { 1000000, 1e3*(double) (100 + rng() % 200) };
        const auto plan = solve({ make_slot(0, n) }, most, limit, cpu, f, dec);
        using cost = std::pair<int64_t, int64_t>;
        std::vector<cost> dp(n + 1, { INT32_MAX, 0 });
        dp[0] = { 0, 0 };
        for (int32_t i = 1; i <= n; ++i) {
            for (int32_t r = 1; r <= std::min(i, most); ++r) {
                dp[i] = std::min(dp[i], cost{ dp[i - r].first + (n >= limit && r < limit), dp[i - r].second + (r <= cpu ? dec.at(r) : f.cost.at(r)) });
            }
        }
        CHECK_COND(plan.cost.n_plain == dp[n].first);
        CHECK_COND(plan.cost.est_us <= dp[n].second + dp[n].second/100);
        CHECK_COND(most < 2*limit || n < limit || plan.cost.n_plain == 0);
        // without the limit only the time counts: never slower than with it
        const auto free = solve({ make_slot(0, n) }, most, 0, cpu, f, dec);
        CHECK_COND(free.cost.n_plain == 0 && free.cost.est_us <= plan.cost.est_us + plan.cost.est_us/100);
        n_cut += n >= limit && plan_passes(plan).size() > 1;
    }
    // a picture stays whole: the first pass takes all of it
    {
        server_prefill_timing t;
        for (int64_t r : { 300, 1000, 3000, 8000 }) {
            t.add_pass(SERVER_PREFILL_PASS_STREAM, r, 40000000 + 12000*r, 0);
        }
        auto s = make_slot(0, 9000);
        s.has_media   = true;
        s.media_spans = { { 600, 1500, true } };
        const auto plan = solve({ s }, 8192, 1024, 128, t.fit(SERVER_PREFILL_PASS_STREAM, 0), { 1000000, 200000.0 });
        CHECK_COND(plan.cost.n_plain == 0 && plan.steps.size() == 2 && plan.steps[0].n_tokens_per[0] >= 2100);
    }
    std::printf("  [PASS] 200 random prompts, limits and curves (%d in several passes)\n", n_cut);
}

// the tier is trusted only until the first pass of the prompts in the prompt workspace (notes/planner-v2.md), the owner's logs
// three prompts of a recurrent model at the prices of GLM: the search ends without running out of its budget, so the plan
// costs the same in whatever slots the prompts are, and never more than the greedy passes
static void test_search_ends() {
    std::printf("Running search tests (three prompts in every order of the slots)...\n");
    std::mt19937 rng(20261223);
    auto oracle = oracle_of([](int32_t k, int32_t cells_end, const std::vector<int32_t> & others) -> caps {
        int64_t cells = (int64_t) k * ((cells_end + 4095) / 4096);
        for (int32_t c : others) {
            cells += c > 0 ? (c + 4095) / 4096 : 0;
        }
        const int32_t ub = std::max<int32_t>(1024, 8192 - 256*(int32_t) (cells / 6));
        const int32_t eu = std::max(k, ub / k * k);
        return { eu, eu };
    });
    server_prefill_pass_cost stream;
    server_prefill_pass_cost dec;
    stream.knots    = {{ 512, 21590000 }, { 1024, 22410000 }, { 2048, 23920000 }, { 4096, 28940000 }, { 8192, 39090000 }};
    stream.fixed_us = 19900000;
    stream.row_us   = 1470.0;
    dec.knots       = {{ 1, 390000 }, { 8, 1120000 }, { 32, 4530000 }, { 128, 10150000 }, { 512, 16940000 }, { 1024, 32870000 }};
    dec.fixed_us    = 370000;
    dec.row_us      = 17680.0;
    int n_better = 0;
    for (int c = 0; c < 20; ++c) {
        std::vector<server_prefill_slot_desc> prompts;
        for (int i = 0; i < 3; ++i) {
            const int32_t cached = rng() % 2 ? (int32_t) (rng() % 20000) : 0;
            const int32_t n_new  = rng() % 2 ? 30 + (int32_t) (rng() % 1000) : 1000 + (int32_t) (rng() % 9000);
            prompts.push_back(make_slot(i, cached + n_new, cached));
        }
        std::vector<int> order = { 0, 1, 2 };
        int64_t est = -1;
        do {
            server_prefill_plan_input in;
            in.n_batch_max = 8192;
            in.costs       = priced(stream, dec, dec, 640, 640);
            in.costs.reserve_us = 450000;
            in.costs.gap_us     = 260000;
            in.with_greedy = true;
            for (int i = 0; i < 3; ++i) {
                in.slots.push_back(prompts[order[i]]);
                in.slots.back().slot_idx = i;
            }
            const auto plan = server_prefill_plan_solve(in, oracle);
            verify_plan_invariants(in, plan, oracle);
            CHECK_COND(!(plan.greedy_cost < plan.cost));
            CHECK_COND(est < 0 || plan.cost.est_us == est);
            est = plan.cost.est_us;
            n_better += plan.cost.est_us < plan.greedy_cost.est_us;
        } while (std::next_permutation(order.begin(), order.end()));
    }
    std::printf("  [PASS] 20 cases cost the same in every order (%d of 120 plans are cheaper than the greedy passes)\n", n_better);
}

static void test_tier_rule() {
    std::printf("Running tier rule tests (the owner's GLM and DS logs)...\n");
    auto oracle = oracle_of([](int32_t k, int32_t /*cells_end*/, const std::vector<int32_t> & /*others*/) -> caps {
        const int32_t eu = std::max(k, (8192 / k) * k);
        return { eu, eu };
    });
    const auto S = SERVER_PREFILL_PASS_STREAM;
    const auto D = SERVER_PREFILL_PASS_DEC;

    // 1. GLM, 16694 new tokens cut 4 before the end (16690 + 4), the tier takes up to 640 rows: the remainder that fits the
    //    tier goes first (DEC 306, STREAM 8192, STREAM 8192, DEC 4 without the tier: 90.9 s; the small pass last was 100.7 s, three
    //    balanced STREAM passes 102.8 s; the run of the log took 105 s)
    server_prefill_plan_input glm;
    glm.n_batch_max = 8192;
    auto s = make_slot(0, 16694, 0, 0, 16690, false);
    glm.slots = { s };
    glm.costs = priced({ 19360000, 2600.0 }, { 1120000, 55360.0 }, { 1040000, 23610.0 }, 640, 640);
    {
        const auto plan = server_prefill_plan_solve(glm, oracle);
        verify_plan_invariants(glm, plan, oracle);
        const std::vector<std::pair<server_prefill_pass_kind, int64_t>> want = { { D, 306 }, { S, 8192 }, { S, 8192 }, { D, 4 } };
        CHECK_COND(plan_passes(plan) == want);
        CHECK_COND(std::llabs(plan.cost.est_us - 90900000) < 100000);
        CHECK_COND(!plan.steps[0].prompt_ws && plan.steps[1].prompt_ws);
        CHECK_COND(plan.ws_used && plan.steps[0].est_us == 1040000 + (int64_t) (23610.0*306));
    }
    // the greedy plan (for the monitor): full passes first, a valid plan that costs no less
    {
        server_prefill_plan_input in = glm;
        in.with_greedy = true;
        const auto plan = server_prefill_plan_solve(in, oracle);
        server_prefill_plan greedy;
        greedy.steps = plan.greedy_steps;
        greedy.cost  = plan.greedy_cost;
        verify_plan_invariants(in, greedy, oracle);
        const std::vector<std::pair<server_prefill_pass_kind, int64_t>> want = { { S, 8192 }, { S, 8192 }, { D, 306 }, { D, 4 } };
        CHECK_COND(plan_passes(greedy) == want);
        CHECK_COND(plan.cost.est_us < greedy.cost.est_us && plan_passes(plan)[0].first == D);
    }
    // no tier: the small passes cost the same wherever they go, in the prompt workspace
    {
        glm.costs.tier_rows = 0;
        const auto plan = server_prefill_plan_solve(glm, oracle);
        verify_plan_invariants(glm, plan, oracle);
        CHECK_COND(plan.cost.n_passes[S] == 2 && plan.cost.n_passes[D] == 2);
        for (const auto & st : plan.steps) {
            CHECK_COND(st.type != SERVER_PREFILL_STEP_BATCH || st.prompt_ws);
        }
        CHECK_COND(std::llabs(plan.cost.est_us - 100700000) < 100000);
        glm.costs.tier_rows = 640;
    }
    // nothing priced: the fewest passes, then the fewest STREAM ones: the same passes as priced
    {
        glm.costs = server_prefill_costs();
        glm.costs.tier_rows = 640;
        glm.costs.cpu_rows  = 640;
        const auto plan = server_prefill_plan_solve(glm, oracle);
        verify_plan_invariants(glm, plan, oracle);
        const std::vector<std::pair<server_prefill_pass_kind, int64_t>> want = { { D, 306 }, { S, 8192 }, { S, 8192 }, { D, 4 } };
        CHECK_COND(plan_passes(plan) == want && plan.cost.est_us == 0);
    }

    // 2. DS4.1, 4 prompts of 692 / 706 / 2087 / 702 new tokens, up to 7684 rows for 4 (padded), no tier: the long one
    //    alone, then the 4 together (20.4 s) rather than its first 166 tokens in a DEC pass and then 4 x 1921 padded
    //    rows (29.4 s, what ran with one-sample fits). Not priced, that plan wins: fewer STREAM passes
    server_prefill_plan_input ds;
    ds.model = two_parts();
    ds.n_batch_max = 8192;
    int i = 0;
    for (int32_t n_new : { 692, 706, 2087, 702 }) {
        ds.slots.push_back(make_slot(i, 3000 + i + n_new, 3000 + i, 0, -1, false));
        i++;
    }
    auto oracle_ds = oracle_of([](int32_t k, int32_t /*cells_end*/, const std::vector<int32_t> & /*others*/) -> caps {
        const int32_t eu = std::max(k, std::min(7684, 8192 / k * k));
        return { eu, eu };
    });
    ds.costs = priced({ 5410000, 2280.0 }, { 0, 39000.0 }, { 0, 0.0 }, 0, 384);
    {
        const auto plan = server_prefill_plan_solve(ds, oracle_ds);
        verify_plan_invariants(ds, plan, oracle_ds);
        const auto passes = plan_passes(plan);
        CHECK_COND(passes.size() == 2 && passes[0].first == S && passes[1].first == S);
        CHECK_COND(plan.cost.n_passes[D] == 0);
        CHECK_COND(std::llabs((passes[0].second + passes[1].second) - (1381 + 4*706)) <= 8);
    }
    {
        ds.costs = server_prefill_costs();
        ds.costs.cpu_rows = 384;
        const auto plan = server_prefill_plan_solve(ds, oracle_ds);
        verify_plan_invariants(ds, plan, oracle_ds);
        const auto passes = plan_passes(plan);
        CHECK_COND(passes.size() == 2 && plan.cost.n_passes[D] == 1);
        // the DEC pass takes all it can (384), not only the 166 tokens that make the rest fit
        CHECK_COND(passes[0].first == D && passes[0].second == 384 && passes[1].first == S && passes[1].second == 4*1703);
    }

    // 3. a DEC pass runs in the decode workspace: it reserves nothing, the first STREAM pass after it reserves, the second
    //    one keeps that, the tail after the checkpoint runs in the decode workspace again
    {
        server_prefill_plan_input in = glm;
        in.costs = priced({ 19360000, 2600.0 }, { 1120000, 55360.0 }, { 1040000, 23610.0 }, 640, 640);
        in.costs.reserve_us = 500000;
        const auto plan = server_prefill_plan_solve(in, oracle);
        verify_plan_invariants(in, plan, oracle);
        CHECK_COND(plan_passes(plan)[0].first == D && plan.cost.n_reservations == 1);
        CHECK_COND(std::llabs(plan.cost.est_us - 91400000) < 100000);
    }

    // 4. llama runs the SWA replay of a DS4.1 rollback in the prompt workspace: a pass that starts in it runs
    //    without the tier (the same follow-up without a replay in the decode workspace)
    {
        server_prefill_plan_input in;
        in.model = two_parts();
        in.n_batch_max = 8192;
        in.costs = priced({ 5410000, 2280.0 }, { 0, 39000.0 }, { 0, 4000.0 }, 256, 384);
        in.slots = { make_slot(0, 3010, 3000, 100, -1, false) };
        const auto plan = server_prefill_plan_solve(in, oracle_ds);
        verify_plan_invariants(in, plan, oracle_ds);
        CHECK_COND(!plan_passes(plan).empty() && plan_passes(plan)[0].first == D);
        in.slots = { make_slot(0, 3010, 3000, 0, -1, false) };
        const auto plan_nr = server_prefill_plan_solve(in, oracle_ds);
        verify_plan_invariants(in, plan_nr, oracle_ds);
        CHECK_COND(!plan_passes(plan_nr).empty() && plan_passes(plan_nr)[0].first == D);
    }

    // 5. the DS4.1 decoder runs in the workspace in place: with the tier after passes in the decode workspace while
    //    its flush is short, else in the prompt workspace (DEC without the tier or STREAM by its rows)
    {
        server_prefill_plan_input in;
        in.model = two_parts();
        in.n_batch_max = 8192;
        in.costs = priced({ 5410000, 2280.0 }, { 0, 39000.0 }, { 100000, 4000.0 }, 384, 384);
        const auto dec_of = [&](int32_t n_new, bool no_tier) {
            in.slots = { make_slot(0, 3000 + n_new, 3000, 0, -1, false) };
            in.costs.tier_rows = no_tier ? 0 : 384;
            const auto plan = server_prefill_plan_solve(in, oracle_ds);
            verify_plan_invariants(in, plan, oracle_ds);
            int64_t dec_us = 0;
            for (const auto & st : plan.steps) {
                dec_us += st.dec_us;
            }
            return std::make_pair(plan, dec_us);
        };
        const auto [p_tier, d_tier] = dec_of(200, false);
        CHECK_COND(d_tier == 100000 + 4000*200 && p_tier.cost.n_passes[S] == 0 && !p_tier.ws_used);
        const auto [p_cpu, d_cpu] = dec_of(200, true);
        CHECK_COND(d_cpu == 39000*200 && p_cpu.cost.n_passes[S] == 0 && p_cpu.ws_used);
        const auto [p_long, d_long] = dec_of(2000, false);
        CHECK_COND(d_long == 5410000 + (int64_t) (2280.0*2000) && p_long.ws_used);

        // the decoder factor scales the decoder chunks, not the passes
        in.costs.dec_factor = 0.5;
        const auto [p_half, d_half] = dec_of(200, true);
        CHECK_COND(d_half == 39000*200/2);
        CHECK_COND(p_half.cost.est_us == p_cpu.cost.est_us - d_cpu/2);
    }

    // 6. a checkpoint's decoder flush is a sample of the decoder factor (dec_fit_us: its price at factor 1) when every
    //    kind it is priced as has a ready fit
    {
        server_prefill_plan_input in;
        in.model = two_parts();
        in.n_batch_max = 8192;
        in.costs = priced({ 5410000, 2280.0 }, { 0, 39000.0 }, { 100000, 4000.0 }, 384, 384);
        in.costs.tier_rows  = 0;
        in.costs.dec_factor = 0.7;
        in.slots = { make_slot(0, 3200, 3000, 0, 3199, false) };
        const auto flush_of = [&]() {
            const auto plan = server_prefill_plan_solve(in, oracle_ds);
            verify_plan_invariants(in, plan, oracle_ds);
            for (const auto & st : plan.steps) {
                if (st.type == SERVER_PREFILL_STEP_CKPT) {
                    return st;
                }
            }
            return server_prefill_step();
        };
        const auto ck = flush_of();
        CHECK_COND(ck.type == SERVER_PREFILL_STEP_CKPT && ck.dec_us > 0);
        CHECK_COND(std::llabs(ck.dec_fit_us - 39000*199) <= 2 && ck.n_tokens_per.size() == 1 && ck.n_tokens_per[0] == 199);
        in.costs.ready[SERVER_PREFILL_PASS_DEC] = false; // priced as STREAM: not a sample
        const auto ck2 = flush_of();
        CHECK_COND(ck2.type == SERVER_PREFILL_STEP_CKPT && ck2.dec_fit_us == 0);
    }

    // 7. a little more than a DEC pass takes: as much as it takes, then the rest, not one STREAM pass
    {
        server_prefill_plan_input in;
        in.n_batch_max = 8192;
        in.costs = priced({ 19360000, 2600.0 }, { 1120000, 27000.0 }, { 1040000, 23610.0 }, 640, 640);
        in.slots = { make_slot(0, 660) };
        auto plan = server_prefill_plan_solve(in, oracle);
        CHECK_COND(plan.cost.n_passes[D] == 2 && plan.cost.n_passes[S] == 0 && plan.steps[0].rows + plan.steps[1].rows == 660);
        in.costs.tier_rows = 0;
        plan = server_prefill_plan_solve(in, oracle);
        CHECK_COND(plan.cost.n_passes[D] == 2 && plan.cost.n_passes[S] == 0);
        in.slots = { make_slot(0, 330), make_slot(1, 330) };
        in.costs.tier_rows = 640;
        plan = server_prefill_plan_solve(in, oracle);
        CHECK_COND(plan.cost.n_passes[D] == 2 && plan.cost.n_passes[S] == 0);
    }

    // 8. a short tail does not ride along with a long prompt of any model: llama would pad it to the long one
    {
        server_prefill_plan_input in;
        in.n_batch_max = 16384;
        in.costs = priced({ 19360000, 2600.0 }, { 1120000, 55360.0 }, { 0, 0.0 }, 0, 640);
        in.slots = { make_slot(0, 16694, 16690), make_slot(1, 4000) };
        auto oracle_16k = oracle_of([](int32_t k, int32_t /*cells_end*/, const std::vector<int32_t> & /*others*/) -> caps {
            return { 16384 / k * k, 16384 / k * k };
        });
        const auto plan = server_prefill_plan_solve(in, oracle_16k);
        CHECK_COND(plan.cost.n_passes[S] == 1 && plan.cost.n_passes[D] == 1 && plan.cost.total_padded_rows == 0);
    }

    // 9. prompts that all fit a DEC pass: planned with a few questions, none about a pass of the prompt workspace (the answer measures
    //    its graphs)
    {
        int n_query = 0;
        const server_prefill_oracle_fn counting = [&](const server_prefill_pass & p) -> int32_t {
            n_query++;
            CHECK_COND(p.rows_max <= 640);
            return p.rows_max;
        };
        server_prefill_plan_input in;
        in.n_batch_max = 8192;
        in.costs = priced({ 19360000, 2600.0 }, { 1120000, 55360.0 }, { 1040000, 23610.0 }, 640, 640);
        for (int i = 0; i < 8; ++i) {
            in.slots.push_back(make_slot(i, 3000 + 40 + i, 3000));
        }
        const auto plan = server_prefill_plan_solve(in, counting);
        CHECK_COND(plan.cost.n_passes[D] == 1 && plan.cost.total_passes() == 1 && n_query <= 500);
    }

    // 10. nothing priced yet: a prompt runs as one STREAM pass, not cut into passes that fill the tier. A small remainder
    //     of two full passes still goes to the tier
    {
        server_prefill_plan_input in;
        in.n_batch_max = 8192;
        in.costs.tier_rows = 640;
        in.costs.cpu_rows  = 640;
        in.slots = { make_slot(0, 1626) };
        auto plan = server_prefill_plan_solve(in, oracle);
        const std::vector<std::pair<server_prefill_pass_kind, int64_t>> want_one = { { S, 1626 } };
        CHECK_COND(plan_passes(plan) == want_one);
        in.slots = { make_slot(0, 2*8192 + 306) };
        plan = server_prefill_plan_solve(in, oracle);
        CHECK_COND(plan.cost.n_passes[S] == 2 && plan.cost.n_passes[D] == 1);
    }
    std::printf("  [PASS] tier rule tests\n");
}

// the KV the other slots hold at a pass decides what it fits (LLAMA_KV_GROW, a stream per sequence): the owner's GLM
// batch after an unsuspend (2026-12-19). 8 slots with ~3000 cached tokens each get 39 tokens, a 1302-token image and 4
// tokens. A 4-wide pass of the images fits while the other 4 slots hold their cached tokens (5208 of 5224 rows), not
// once 4 slots are done (5036 rows): planned with the KV as it is now, the plan was a DEC pass of the 39 tokens of
// all 8 and two 4-wide passes, and the second became two passes (98.8 s instead of ~84 s)
static void test_kv_layout() {
    std::printf("Running KV layout tests (the other slots' cells at each pass)...\n");

    // calibrated on the owner's log: ~17.5 KiB of KV per cell (the MTP draft included), ~0.48 MiB of compute buffer
    // per row; the pass maps 16384 cells per sequence, the others what they hold (256-padded)
    auto cap_of = [](int32_t k, const std::vector<int32_t> & others) -> caps {
        int64_t cells = 16384LL*k;
        for (int32_t c : others) {
            cells += (c + 255)/256*256;
        }
        const double rows = (3869.6 - 0.0175*(double) cells)/0.48;
        const int32_t eu = rows < k ? k : ((int32_t) rows/k)*k;
        return { eu, eu };
    };
    auto oracle = oracle_of([&](int32_t k, int32_t /*cells_end*/, const std::vector<int32_t> & others) -> caps {
        return cap_of(k, others);
    });

    server_prefill_plan_input in;
    in.n_batch_max = 8192;
    for (int i = 0; i < 8; ++i) {
        const int32_t cached = 3000 + i;
        const int32_t total  = cached + 39 + 1302 + 4;
        auto s = make_slot(i, total, cached, 0, total - 4, false);
        s.has_media = true;
        s.media_spans = { { 39, 1302, true } };
        in.slots.push_back(s);
    }
    // no GPU tier (the GPUs came back from ComfyUI): DEC passes up to 640 rows, in the prompt workspace
    in.costs = priced({ 16730000, 3180.0 }, { 2650000, 45990.0 }, { 16730000, 3180.0 }, 0, 640);

    // the calibration: 4 images fit with the other 4 slots at their cached tokens, not after 4 slots are done
    {
        std::vector<int32_t> now, later;
        for (int i = 0; i < 4; ++i) {
            now.push_back(in.slots[4 + i].cached_tokens);
            later.push_back(in.slots[i].total_tokens - 4);
        }
        CHECK_COND(cap_of(4, now).pass >= 4*1302 && cap_of(4, later).pass < 4*1302);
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
    // three passes of the images with their 39 tokens (4023, 4023, 2682 rows), then the 4-token tails in a DEC pass
    CHECK_COND(full == 3 && small == 1);
    const int64_t est = 3*16730000 + (int64_t) (3180.0*(4023 + 4023 + 2682)) + 2650000 + (int64_t) (45990.0*32);
    CHECK_COND(std::llabs(plan.cost.est_us - est) < 10000);
    std::printf("  [PASS] the passes fit the KV of the slots done before them\n");

    // the cap of the same pass shrinks a little with the KV of the slots done before it (4 rows per slot, like DS4.1),
    // up to 5 prompts fit in a pass: the server runs the second of two passes of 4 prompts in the reservation of the
    // first one, so the planner counts one (not two like for 3 + 5, which costs the same)
    {
        auto oracle_ds = oracle_of([](int32_t k, int32_t /*cells_end*/, const std::vector<int32_t> & others) -> caps {
            int64_t grown = 0;
            for (int32_t c : others) {
                grown += c >= 0 ? c - 2760 : 0;
            }
            const int32_t eu = k > 5 ? k : (int32_t) (7796 - grown/247)/k*k;
            return caps{ eu, eu };
        });
        server_prefill_plan_input in_ds;
        in_ds.n_batch_max = 8192;
        for (int i = 0; i < 8; ++i) {
            in_ds.slots.push_back(make_slot(i, 2760 + 988, 2760));
        }
        in_ds.costs = priced({ 9700000, 2500.0 }, { 9700000, 2500.0 }, { 9700000, 2500.0 }, 0, 0);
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
        CHECK_COND(p_ds.cost.total_passes() == 2 && p_ds.cost.total_real_tokens == 8*988);
        CHECK_COND(p_ds.cost.n_reservations == 1 && same_k);
        std::printf("  [PASS] passes that keep the reservation count one\n");
    }

    // the plan is solved again before every pass: 5 slots left after a pass of 3 (up to 3 fit), the next pass keeps the
    // reservation in place (3 + 2, one more), also when the 2 come first without it
    {
        auto oracle_3 = oracle_of([](int32_t k, int32_t /*cells_end*/, const std::vector<int32_t> & /*others*/) -> caps {
            const int32_t eu = k > 3 ? k : 3*1700/k*k;
            return caps{ eu, eu };
        });
        server_prefill_plan_input in5;
        in5.n_batch_max = 8192;
        for (int i = 0; i < 5; ++i) {
            in5.slots.push_back(make_slot(i, 4000 + 1600, 4000));
        }
        in5.costs = priced({ 14000000, 3000.0 }, { 14000000, 3000.0 }, { 14000000, 3000.0 }, 0, 0);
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
            CHECK_COND(p5.cost.total_passes() == 2 && first_k(p5) == res_k && p5.cost.n_reservations == 1);
        }
        in5.res_seqs   = 0;
        in5.res_ubatch = 0;
        CHECK_COND(server_prefill_plan_solve(in5, oracle_3).cost.n_reservations == 2);
        std::printf("  [PASS] the next pass keeps the reservation in place\n");
    }
}

// A server that runs the plans on a GPU of random size with a KV stream per sequence, with the memory rules of llama
// (llama-context-workspace.cpp): a sequence maps its own cells, a workspace is reserved for the rows and as many cells as fit with
// them, and it stays while it covers the passes. The plan is solved again before every step and its first step runs the way
// server-context.cpp runs it. Every pass must run as planned, every plan must be valid, and the prompts must end.
struct sim_gpu {
    int64_t free_bytes = 0; // for the compute buffers and the KV
    int64_t row_bytes  = 0; // compute buffer per row
    int64_t att_bytes  = 0; // and per row and 4096 cells that it attends to
    int64_t seq_bytes  = 0; // per sequence of the pass
    int64_t cell_bytes = 0; // KV per cell
    int64_t up_bytes   = 0; // to upload an expert tensor ahead
    bool    pads       = true;

    int64_t graph(int32_t k, int64_t rows, int64_t cells) const {
        return rows*(row_bytes + att_bytes*((cells + 4095)/4096)) + seq_bytes*k;
    }

    // after n rows of each slot of the pass: the KV of all slots, and the cells that its graph attends to
    int64_t kv(const server_prefill_pass & p, int32_t n, int64_t & end) const {
        int32_t k = 0;
        for (const auto & x : p.slots) {
            k += x.n_left > 0;
        }
        int64_t cells = 0;
        end = 0;
        for (const auto & x : p.slots) {
            // (the padding of a shorter prompt takes cells too while the pass runs)
            const int32_t own = p.tail || x.n_left == 0 ? 0 : std::max(0, std::min(n, x.n_left) - x.n_replay);
            const int32_t all = p.tail || x.n_left == 0 ? 0 : std::max(0, (pads && k > 1 ? n : std::min(n, x.n_left)) - x.n_replay);
            cells += (x.n_cells + all + 255)/256*256;
            end    = std::max(end, x.n_left > 0 ? (int64_t) x.n_cells + own : 0);
        }
        return cells*cell_bytes;
    }

    // llama_ubatch_query
    int32_t rows(const server_prefill_pass & p) const {
        int32_t k = 0;
        for (const auto & x : p.slots) {
            k += x.n_left > 0;
        }
        const auto fits = [&](int64_t rows) {
            int64_t end = 0;
            const int64_t mem = kv(p, (int32_t) (std::max<int64_t>(rows, p.rows_batch)/k), end);
            return mem + graph(k, rows, end) + p.ahead*up_bytes <= free_bytes;
        };
        const int32_t top = p.rows_max/k*k;
        if (top == 0 || fits(top)) {
            return top;
        }
        int32_t most = top;
        for (const int32_t step : { (256 + k - 1)/k*k, k }) {
            int32_t lo = 0;
            int32_t hi = (most - 1)/step;
            while (lo < hi) {
                const int32_t mid = lo + (hi - lo + 1)/2;
                const bool ok = fits((int64_t) mid*step);
                lo = ok ? mid : lo;
                hi = ok ? hi : mid - 1;
            }
            if (lo > 0) {
                return lo*step;
            }
            most = std::min(most, step);
        }
        return 0;
    }
};

struct sim_slot {
    int32_t cached = 0;
    int32_t total  = 0;
    int32_t first_user = -1;                       // the first user message (the system prompt before it)
    std::vector<std::pair<int32_t, int32_t>> media; // [start, len) in tokens
    bool    media_mix = true;
    std::vector<int32_t> ckpts;
    int32_t deferred = 0; // of a model in two parts: the rows that wait for the second one
};

// the prompt workspace in place
struct sim_ws {
    int32_t k     = 0; // 0: none
    int32_t ub    = 0;
    int64_t cells = 0;
};

// the sizes, the order and the groups of the passes against every possible plan on a grid, at the times measured with GLM-5.3 Flash: with two
// expert tensors uploaded ahead up to about 8900 rows, with one up to 12600, both less the more cells the prompts hold
static void test_all_plans() {
    std::printf("Running comparisons with every possible plan (sizes, order, groups)...\n");
    const auto line = [](std::vector<std::array<int64_t, 2>> knots) {
        server_prefill_pass_cost c;
        c.fixed_us = knots[0][1];
        c.knots    = std::move(knots);
        return c;
    };
    server_prefill_costs costs;
    costs.priced = true;
    costs.price_ahead[0] = line({ { 1, 19800000 }, { 700, 20200000 }, { 2500, 25800000 }, { 4000, 29400000 }, { 7000, 36900000 }, { 10000, 45700000 }, { 16300, 64600000 }, { 17408, 68000000 } });
    costs.price_ahead[1] = line({ { 1, 18600000 }, { 700, 19000000 }, { 4000, 24600000 }, { 7000, 29000000 }, { 10000, 36300000 }, { 12600, 44000000 } });
    costs.price_ahead[2] = line({ { 1, 17500000 }, { 700, 18100000 }, { 4000, 21000000 }, { 7000, 24600000 }, { 9000, 27200000 } });
    costs.price[SERVER_PREFILL_PASS_STREAM] = costs.price_ahead[0];
    costs.price[SERVER_PREFILL_PASS_DEC]    = line({ { 1, 500000 }, { 152, 4600000 }, { 640, 17000000 } });
    costs.price_no_tier                     = line({ { 1, 600000 }, { 152, 6900000 }, { 640, 26000000 } });
    costs.gap_us   = 300000;
    costs.cpu_rows = 640;
    costs.cells.us = { 0.041, 0.049, 0.055, 0.021 }; // (all cells up to 32768, selected ones from there on)
    const auto most = [](int64_t cells, int ahead) { return (int32_t) std::max<int64_t>(0, std::array<int64_t, 3> { 17408, 12600, 8900 }[ahead] - cells*8/100); };
    const auto oracle = [&](const server_prefill_pass & p) {
        int32_t k = 0;
        int64_t cells = 0;
        for (const auto & x : p.slots) {
            k     += x.n_left > 0;
            cells += x.n_cells;
        }
        return std::min(p.rows_max, most(cells, p.ahead))/k*k;
    };
    std::mt19937 rng(20261229);
    for (int K = 1; K <= 3; ++K) {
        const int32_t unit = K == 1 ? 64 : K == 2 ? 256 : 512;
        const int n_cases  = K == 1 ? 60 : K == 2 ? 40 : 12;
        double sum = 0.0, worst = 0.0, best = 0.0;
        double ms = 0.0;
        for (int c = 0; c < n_cases; ++c) {
            server_prefill_plan_input in;
            in.n_batch_max    = 17408;
            in.model.tight_ws = true;
            in.costs          = costs;
            in.costs.tier_rows = c % 2 ? 640 : 0;
            std::vector<int32_t> n(K);
            for (int i = 0; i < K; ++i) {
                n[i] = K == 1 ? 700 + (int32_t) (rng() % (c % 3 ? 24000 : 50000)) : unit*(1 + (int32_t) (rng() % (K == 2 ? 36 : 12)));
                const int32_t cached = c % 4 == 3 ? (int32_t) (rng() % 40000) : 0;
                in.slots.push_back(make_slot(i, n[i] + cached, cached));
            }
            int64_t cells0 = 0;
            for (const auto & x : in.slots) {
                cells0 += x.cached_tokens;
            }
            const auto t0 = std::chrono::steady_clock::now();
            const auto plan = server_prefill_plan_solve(in, oracle);
            ms = std::max(ms, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            verify_plan_invariants(in, plan, oracle);
            // every plan: the least time from what is left of each prompt, with and without the tier
            std::map<std::pair<std::vector<int32_t>, bool>, int64_t> memo;
            const std::function<int64_t(const std::vector<int32_t> &, bool)> least = [&](const std::vector<int32_t> & left, bool tier) -> int64_t {
                if (std::all_of(left.begin(), left.end(), [](int32_t x) { return x == 0; })) {
                    return 0;
                }
                const auto it = memo.find({ left, tier });
                if (it != memo.end()) {
                    return it->second;
                }
                int64_t cells = cells0;
                for (int i = 0; i < K; ++i) {
                    cells += n[i] - left[i];
                }
                int64_t res = std::numeric_limits<int64_t>::max();
                std::vector<int32_t> adv(K, 0);
                const std::function<void(int)> pick = [&](int i) {
                    if (i < K) {
                        for (int32_t t = 0; t < left[i] + unit; t += unit) {
                            adv[i] = std::min(t, left[i]);
                            pick(i + 1);
                        }
                        adv[i] = 0;
                        return;
                    }
                    const int32_t longest = *std::max_element(adv.begin(), adv.end());
                    const int64_t rows    = (int64_t) longest * (K - std::count(adv.begin(), adv.end(), 0));
                    if (rows == 0 || rows > most(cells, 0)) {
                        return;
                    }
                    int64_t us = 0;
                    bool    ti = tier;
                    if (tier && rows <= in.costs.tier_rows) {
                        us = in.costs.price[SERVER_PREFILL_PASS_DEC].at(rows);
                    } else {
                        ti = false;
                        us = rows <= in.costs.cpu_rows ? in.costs.price_no_tier.at(rows) : in.costs.ahead_us(rows, rows <= most(cells, 2) ? 2 : rows <= most(cells, 1) ? 1 : 0);
                    }
                    std::vector<int32_t> rest = left;
                    int64_t end = 0;
                    for (int j = 0; j < K; ++j) {
                        rest[j] -= adv[j];
                        end = adv[j] > 0 ? std::max<int64_t>(end, in.slots[j].cached_tokens + n[j] - rest[j]) : end;
                    }
                    us += (int64_t) (in.costs.cells.per_row(end)*(double) rows);
                    res = std::min(res, us + in.costs.gap_us + least(rest, ti));
                };
                pick(0);
                return memo[{ left, tier }] = res;
            };
            const int64_t us = least(n, in.costs.tier_rows > 0);
            const double over = (double) plan.cost.est_us/(double) us - 1.0;
            sum  += over;
            worst = std::max(worst, over);
            best  = std::min(best, over);
            if (getenv("PREFILL_PLAN_SHOW") && over > 0.01) {
                std::printf("  %d prompts, case %d:", K, c);
                for (int i = 0; i < K; ++i) {
                    std::printf(" %d", n[i]);
                }
                std::printf(" (tier %d): %.1f s, best %.1f s:", in.costs.tier_rows, plan.cost.est_us/1e6, us/1e6);
                for (const auto & st : plan.steps) {
                    std::printf(" %s", server_prefill_pass_kind_name(st.kind));
                    for (size_t j = 0; j < st.slot_idxs.size(); ++j) {
                        std::printf("%c%d:%d", j ? '+' : ' ', st.slot_idxs[j], st.n_tokens_per[j]);
                    }
                }
                std::printf("\n");
            }
        }
        std::printf("  %d prompt%s, %d cases: %.2f %% slower than the best plan on average, at most %.2f %% (%.2f %% faster at best, sizes off the grid), planned in up to %.1f ms\n",
                K, K > 1 ? "s" : "", n_cases, 100.0*sum/n_cases, 100.0*worst, -100.0*best, ms);
        CHECK_COND(K > 1 || worst < 0.01);
    }
    std::printf("  [PASS] comparisons with every possible plan\n");
}

static void test_server_loop_fuzz() {
    // PREFILL_PLAN_FUZZ_N cases (default 40, seconds) from case PREFILL_PLAN_FUZZ_FROM: longer runs in parallel parts
    const char * env_n    = getenv("PREFILL_PLAN_FUZZ_N");
    const char * env_from = getenv("PREFILL_PLAN_FUZZ_FROM");
    const int n_cases = env_n ? atoi(env_n) : 40;
    const int c_from  = env_from ? atoi(env_from) : 0;
    std::printf("Running server loop tests (%d random cases from %d: plans solved again before every step)...\n", n_cases, c_from);

    int64_t n_steps = 0, n_more = 0, n_solves = 0, n_full = 0, n_reserves = 0, n_planned_reserves = 0, n_changed = 0;
    double  t_max_ms = 0.0;
    for (int c = c_from; c < c_from + n_cases; ++c) {
        std::mt19937 rng(1000 + c);
        auto rnd = [&](int lo, int hi) { return std::uniform_int_distribution<int>(lo, hi)(rng); };

        const bool ds   = rnd(0, 2) == 0;      // in two parts (DS4.1), else a recurrent model with free checkpoints (GLM, Qwen4)
        const int  K    = rnd(0, 3) == 0 ? rnd(1, 3) : rnd(2, 8);
        const bool full = rnd(0, 7) == 0;      // the KV of all prompts does not fit
        const int32_t sys_min = rnd(0, 1) ? 1023 : 16;

        server_prefill_model model;
        model.pads      = ds || rnd(0, 3) != 0;
        model.two_parts = ds;
        model.tight_ws  = c % 2 == 1; // uploads ahead: a workspace for each pass
        model.tail_rows = ds ? 2546 : 0;

        sim_gpu gpu;
        gpu.pads       = model.pads;
        gpu.cell_bytes = rnd(8, 40) * 1024;               // KiB per cell
        gpu.row_bytes  = rnd(200, 900) * 1024;            // KiB per row
        gpu.att_bytes  = rnd(0, 60) * 1024;
        gpu.seq_bytes  = rnd(0, 64) << 20;
        gpu.up_bytes   = 1500ll << 20;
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
        // the GPU holds the KV of all prompts at their ends and passes of 1024-8192 rows, or not even the KV
        {
            int64_t cells = 0, longest = 0;
            for (const auto & x : sl) {
                cells  += (x.total + 255)/256*256;
                longest = std::max<int64_t>(longest, x.total);
            }
            gpu.free_bytes = full ? (int64_t) (gpu.cell_bytes*cells*(0.01*rnd(60, 100))) + gpu.graph(1, 512, longest) :
                gpu.cell_bytes*(cells + K*1024) + gpu.graph(K, rnd(1024, 8192), longest);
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

        // the limits llama reports and the prices (none: not priced yet), the tier trusted or not
        server_prefill_costs costs;
        costs.cpu_rows  = rnd(0, 1) ? (rnd(0, 1) ? 640 : 384) : 0;
        costs.tier_rows = rnd(0, 1) ? (rnd(0, 1) ? 56 : 384) : 0;
        costs.residual_rows = !ds && c % 3 == 0 ? 1024 : 0;
        costs.system_rows   = !ds && c % 4 < 2 ? 1024 : 0;
        if (c % 5 != 0) {
            costs.cells.us = c % 2 ? std::vector<double> { 0.05 } : std::vector<double> { 0.04, 0.05, 0.02 };
        }
        if (rnd(0, 4) != 0) {
            costs.priced = true;
            costs.price[SERVER_PREFILL_PASS_STREAM] = { rnd(2000, 17000) * 1000LL, rnd(500, 5000) * 1.0 };
            costs.price_no_tier                     = { rnd(500, 3000) * 1000LL, rnd(5000, 140000) * 1.0 };
            // (with the tier: never slower than without)
            const int64_t fixed_us = rnd(50, 500) * 1000LL;
            const double  row_us   = rnd(1000, 30000) * 1.0;
            costs.price[SERVER_PREFILL_PASS_DEC]    = { fixed_us, std::min(row_us, costs.price_no_tier.row_us) };
            costs.reserve_us = rnd(0, 1500) * 1000LL;
        }
        for (int n = 0; n < 3; ++n) { // each expert tensor uploaded ahead saves some of the time
            costs.price_ahead[n] = costs.price[SERVER_PREFILL_PASS_STREAM];
            costs.price_ahead[n].fixed_us -= n*costs.price_ahead[n].fixed_us/10;
            costs.price_ahead[n].row_us   *= 1.0 - 0.1*n;
        }

        sim_ws res;
        const int32_t n_batch_max = rnd(0, 3) == 0 ? 4096 : 8192;
        const server_prefill_oracle_fn oracle = [&](const server_prefill_pass & p) { return gpu.rows(p); };

        // (a prompt runs in DEC passes only when those are the cheapest)
        const int32_t rows_min = costs.tier_rows > 0 ? std::min(256, costs.tier_rows) : 256;
        int32_t max_steps = 40;
        for (const auto & x : sl) {
            max_steps += (x.total - x.cached) / (full ? 8 : rows_min) + 4;
        }
        int step_i = 0;
        int64_t planned_first = -1;
        int64_t passes_run    = 0;
        std::vector<server_prefill_step> rest; // of the plan, with the slots of the server
        int64_t rest_us = -1;                  // the most it takes, -1: not every prompt fits
        int64_t rest_plain = 0;                // its passes without the residual of the experts, although enough rows wait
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
            in.model        = model;
            in.costs        = costs;
            in.res_seqs     = res.k;
            in.res_ubatch   = res.ub;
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
                const int32_t n_sys = x.first_user > sys_min && x.first_user < x.total && x.cached <= x.first_user && !has_ckpt(x.first_user) ? x.first_user : 0;
                const int32_t n_end = ds ? x.total - 1 : x.total - 4;
                d.system_tokens = std::max(0, x.first_user);
                if (n_sys > 0) {
                    d.ckpts.push_back(n_sys);
                }
                if (n_end > std::max(16, n_sys) && x.cached < n_end + (ds ? 1 : 0) && !has_ckpt(n_end)) {
                    d.ckpts.push_back(n_end);
                }
                d.can_split = true;
                d.has_media = !x.media.empty();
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

            // the plan in force, for the prompts that are left
            for (auto st : rest) {
                for (auto & v : st.slot_idxs) {
                    v = (int32_t) (std::find(active.begin(), active.end(), v) - active.begin());
                }
                if (st.type == SERVER_PREFILL_STEP_DEDUP_COPY) {
                    st.src_slot_idx = (int32_t) (std::find(active.begin(), active.end(), st.src_slot_idx) - active.begin());
                }
                in.rest.push_back(std::move(st));
            }

            const std::clock_t t0 = std::clock();
            const auto plan = server_prefill_plan_solve(in, oracle);
            const double dt_solve = (double) (std::clock() - t0) * 1000.0 / CLOCKS_PER_SEC;
            t_max_ms = std::max(t_max_ms, dt_solve);
            n_solves++;
            CHECK_COND(!plan.steps.empty());
            verify_plan_invariants(in, plan, oracle);
            if (planned_first < 0) {
                planned_first = plan.cost.total_passes();
                n_planned_reserves += plan.cost.n_reservations;
                CHECK_COND(full || plan.cost.n_unfit == 0);
                // the greedy plan of the first solve (the monitor): valid, no cheaper than the plan
                server_prefill_plan_input in_g = in;
                in_g.with_greedy = true;
                const auto plan_g = server_prefill_plan_solve(in_g, oracle);
                server_prefill_plan greedy;
                greedy.steps = plan_g.greedy_steps;
                greedy.cost  = plan_g.greedy_cost;
                CHECK_COND(!greedy.steps.empty() && !(greedy.cost < plan_g.cost));
                verify_plan_invariants(in_g, greedy, oracle);
            }

            const auto & st = plan.steps[0];
            n_steps++;
            // nothing comes from outside here: the prompts go on as planned, or faster. (a plan does not know how many cells the workspace
            // in place covers: the next pass can make a reservation more)
            // (or slower, but with the residual in more passes)
            CHECK_COND(rest_us < 0 || plan.cost.n_plain <= rest_plain);
            if (rest_us >= 0 && plan.cost.n_plain == rest_plain) {
                CHECK_COND(plan.cost.est_us <= rest_us + costs.reserve_us);
                CHECK_COND(plan.kept || !costs.priced || plan.cost.est_us < rest_us + costs.reserve_us);
                n_changed += !plan.kept;
            }
            rest.assign(plan.steps.begin() + 1, plan.steps.end());
            for (auto & r : rest) {
                for (auto & v : r.slot_idxs) {
                    v = active[v];
                }
                if (r.type == SERVER_PREFILL_STEP_DEDUP_COPY) {
                    r.src_slot_idx = active[r.src_slot_idx];
                }
            }
            // (with the reservation of this step, if it makes one. a plan that leaves fewer prompts out may take longer)
            rest_us = plan.cost.n_unfit > 0 ? -1 : plan.cost.est_us - st.est_us - st.dec_us;
            rest_plain = plan.cost.n_plain - (plan.cost.n_plain > 0 && st.type == SERVER_PREFILL_STEP_BATCH && !st.system && st.rows < costs.residual_rows);
            if (st.type == SERVER_PREFILL_STEP_DEDUP_COPY) {
                for (int32_t dst : st.slot_idxs) {
                    sl[active[dst]].cached   = st.copy_tokens;
                    sl[active[dst]].deferred = sl[active[st.src_slot_idx]].deferred;
                }
                continue;
            }
            if (st.type == SERVER_PREFILL_STEP_CKPT) {
                for (int32_t a : st.slot_idxs) {
                    sl[active[a]].ckpts.push_back(sl[active[a]].cached);
                    sl[active[a]].deferred = 0;
                }
                continue;
            }
            if (!st.fits) {
                // the prompt of the step cannot run, not even alone: it ends with an error, which frees its cells
                CHECK_COND(full && st.slot_idxs.size() == 1);
                CHECK_COND(rows_of(in, std::vector<int32_t>(KA, 0), { st.slot_idxs[0] }, oracle) == 0);
                sl[active[st.slot_idxs[0]]].cached = 0;
                sl[active[st.slot_idxs[0]]].total  = 0;
                rest    = {};
                rest_us = -1;
                n_full++;
                continue;
            }
            // a batch pass: llama_ubatch_prepare. a pass of the decode workspace (by the limits at the pass, the tier is still
            // there) reserves nothing and leaves no prompt workspace
            const int32_t k = (int32_t) st.slot_idxs.size();
            const int32_t most = *std::max_element(st.n_tokens_per.begin(), st.n_tokens_per.end());
            server_prefill_pass p = pass_of(in, std::vector<int32_t>(KA, 0), std::vector<int>(st.slot_idxs.begin(), st.slot_idxs.end()));
            bool media = false;
            bool chunk = false; // a picture alone
            for (int j = 0; j < k; ++j) {
                for (const auto & sp : in.slots[st.slot_idxs[j]].media_spans) {
                    media = media || sp.start < st.n_tokens_per[j];
                    chunk = chunk || (k == 1 && sp.start == 0 && sp.len == most);
                }
            }
            CHECK_COND(st.prompt_ws == (media || st.system || st.rows > costs.tier_rows));
            if (!st.prompt_ws) {
                res = {};
            } else {
                int64_t end = 0;
                int64_t kv  = gpu.kv(p, most, end);
                if (res.k != k || end > res.cells || std::min(std::max(k*most, st.system ? costs.system_rows : 0), st.rows_ws) > res.ub || (in.model.tight_ws && (st.system || k*most > costs.cpu_rows)) || kv + gpu.graph(k, res.ub, res.cells) > gpu.free_bytes) {
                    p.rows_max   = st.rows_ws;
                    p.rows_batch = k*most; // its cells are in place before its first ubatch
                    res.k  = k;
                    res.ub = gpu.rows(p);
                    CHECK_COND(res.ub == st.rows_ws || (st.system && res.ub >= k*most)); // what the plan counted on
                    // as many cells as cost no rows
                    int32_t n = std::max(most, res.ub/k);
                    int64_t mem = gpu.kv(p, n, end);
                    res.cells = (end + 4095)/4096*4096;
                    while (mem + gpu.graph(k, res.ub, end) <= gpu.free_bytes && res.cells < (1 << 20)) {
                        res.cells = (end + 4095)/4096*4096;
                        n += 4096;
                        mem = gpu.kv(p, n, end);
                        end = std::max<int64_t>(end, res.cells + 4096);
                    }
                    n_reserves++;
                }
                // the server cuts the tokens of a slot to the reserved ubatch per prompt: a plan that does not fit it
                if ((int64_t) k * most > res.ub && !chunk) {
                    std::printf("  case %d step %d: pass %dx%d planned, reserved ubatch %d\n", c, step_i, k, most, res.ub);
                }
                CHECK_COND((int64_t) k * most <= res.ub || chunk);
            }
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
        n_more += !full && passes_run > planned_first;
    }
    std::printf("  [PASS] %lld steps of %d cases ran as planned (%lld solves, %lld found a faster plan, slowest %.0f ms; %lld cases ran more passes than first planned; "
            "%lld reservations, %lld planned at first; %lld prompts did not fit)\n", (long long) n_steps, n_cases, (long long) n_solves, (long long) n_changed, t_max_ms,
            (long long) n_more, (long long) n_reserves, (long long) n_planned_reserves, (long long) n_full);
}

static void test_timing_file() {
    std::printf("Running pass time file tests (save, restore)...\n");

    char tmpl[] = "/tmp/test-prefill-timing-XXXXXX";
    const int fd = mkstemp(tmpl);
    CHECK_COND(fd >= 0);
    close(fd);
    const std::string path = tmpl;

    const auto same = [](const server_prefill_timing & a, const server_prefill_timing & b) {
        for (int k = 0; k < SERVER_PREFILL_PASS_KINDS; ++k) {
            if (a.passes[k].size() != b.passes[k].size()) {
                return false;
            }
            for (size_t i = 0; i < a.passes[k].size(); ++i) {
                const auto & x = a.passes[k][i];
                const auto & y = b.passes[k][i];
                if (x.rows != y.rows || x.us != y.us || x.tier_mib != y.tier_mib) {
                    return false;
                }
            }
        }
        return a.reserves_us == b.reserves_us && a.decoders == b.decoders && a.gaps_us == b.gaps_us;
    };
    const auto write = [&](const char * text) {
        FILE * f = std::fopen(path.c_str(), "w");
        CHECK_COND(f);
        std::fputs(text, f);
        std::fclose(f);
    };

    // 1. not a file of the samples (the empty temp file), or none: nothing restored
    server_prefill_timing a;
    CHECK_COND(!a.load(path));
    CHECK_COND(!a.load(path + ".missing"));

    // 2. saved and restored exactly (the samples, in order)
    for (int64_t rows : { 4512, 907, 208, 8192 }) {
        a.add_pass(SERVER_PREFILL_PASS_STREAM, rows, 1000000 + 1840*rows + rows*rows/7, 0);
    }
    a.add_pass(SERVER_PREFILL_PASS_DEC, 16, 120000, 2310);
    a.add_reserve(410000);
    a.add_gap(270000);
    a.add_gap(180000);
    // the decoder factor: 1 below 3 flushes, then the median of took / priced (a flush priced 0 is no sample)
    a.add_decoder(7800000, 10890000);
    a.add_decoder(3720000, 6340000);
    a.add_decoder(5000000, 0);
    CHECK_COND(a.decoders.size() == 2 && a.dec_factor() == 1.0);
    a.add_decoder(14880000, 16220000);
    CHECK_COND(std::fabs(a.dec_factor() - 7800000.0/10890000.0) < 1e-9);
    CHECK_COND(a.dirty);
    CHECK_COND(a.save(path));
    CHECK_COND(!a.dirty);
    {
        server_prefill_timing r;
        CHECK_COND(r.load(path));
        CHECK_COND(same(r, a) && !r.dirty);
        CHECK_COND(r.passes[SERVER_PREFILL_PASS_DEC].size() == 1);
        CHECK_COND(r.describe(2310) == a.describe(2310));
        // a restored timing goes on learning like the one that was saved
        server_prefill_timing a2 = a;
        a2.add_pass(SERVER_PREFILL_PASS_DEC, 300, 7000000, 0);
        r.add_pass(SERVER_PREFILL_PASS_DEC, 300, 7000000, 0);
        CHECK_COND(same(r, a2));
        // a later save replaces the file
        CHECK_COND(a2.save(path));
        server_prefill_timing r2;
        CHECK_COND(r2.load(path) && same(r2, a2));
        // the least rows of a residual come from the model, not from the file
        server_prefill_timing r3;
        r3.residual_rows = 1024;
        CHECK_COND(r3.load(path) && same(r3, a2) && r3.residual_rows == 1024 && r3.costs(0, 0, 0).residual_rows == 0);
        r3.residual_first = true;
        CHECK_COND(r3.load(path) && r3.residual_rows == 1024 && r3.costs(0, 0, 0).residual_rows == 1024);
    }

    // 3. a damaged file restores nothing (the samples stay as they were), and the next save replaces it
    {
        write("prefill-timing 10\nSTREAM 2\n100 2000 0\n");
        server_prefill_timing r;
        r.add_reserve(5);
        CHECK_COND(!r.load(path));
        CHECK_COND(r.reserves_us.size() == 1 && r.passes[SERVER_PREFILL_PASS_STREAM].empty());
        CHECK_COND(a.save(path));
        CHECK_COND(r.load(path) && same(r, a));
        const std::string rest = "DEC 0\nreserve 0\ndecoder 0\ngap 0\n";
        write(("prefill-timing 10\nSTREAM 1\n100 -2000 0\n" + rest).c_str());
        CHECK_COND(!r.load(path));
        write("prefill-timing 10\nSTREAM 4097\n");
        CHECK_COND(!r.load(path));
        write(("prefill-timing 10\nSTREAM 0\n" + rest).c_str());
        server_prefill_timing e;
        CHECK_COND(e.load(path) && same(e, server_prefill_timing()));
        // every section is needed
        write("prefill-timing 10\nSTREAM 0\nDEC 0\nreserve 0\ndecoder 0\n");
        CHECK_COND(!e.load(path));
        write("prefill-timing 10\nSTREAM 0\nDEC 0\nreserve 0\ndecoder 1\n700 1000\ngap 2\n300000\n100000\n");
        CHECK_COND(e.load(path) && e.decoders.size() == 1 && e.decoders[0][1] == 1000 && e.gaps_us.size() == 2 && e.gap_us() == 200000);
        // a file of another version is not restored
        write(("prefill-timing 5\nSTREAM 0\n" + rest).c_str());
        CHECK_COND(!r.load(path));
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
    test_all_plans();
    test_brute_force_small_cases();
    test_dsv41_planner_features();
    test_ced_sync_and_regressions();
    test_glm5_planner_features();
    test_fit();
    test_priced_optimal();
    test_residual();
    test_search_ends();
    test_tier_rule();
    test_kv_layout();
    test_server_loop_fuzz();
    test_timing_file();
    std::printf("ALL server-prefill-plan tests passed.\n");
    return 0;
}
