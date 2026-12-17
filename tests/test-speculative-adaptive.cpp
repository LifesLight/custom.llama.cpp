#include "speculative-adaptive.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

static double true_latency_ds(int K, int L, double sum_ctx_k) {
    const int    B      = K * (1 + L);
    const double ctx_ex = std::max(0.0, sum_ctx_k - (double) K);
    return 0.200 + 0.055 * (double) (B - 1) + 0.080 * (double) (K - 1) + 0.002 * ctx_ex;
}

static bool near_rel(double got, double expected, double tol) {
    return std::fabs(got - expected) <= tol * std::max(1e-6, std::fabs(expected));
}

// Simulates calibrated token acceptance observations along with step latency through start/start_batch.
static void feed_acc(common_spec_adaptive & ad, int K, int L) {
    for (int i = 0; i < K; ++i) {
        const float confs[5] = { 0.90f, 0.80f, 0.65f, 0.45f, 0.30f };
        for (int j = 0; j < L; ++j) {
            const float c = confs[j % 5];
            // deterministic pseudo-outcome matching confidence roughly
            const bool acc = ((j * 37 + i * 13) % 100) < (int) (c * 100.0f);
            ad.observe_acc(c, j, 0.6, acc);
        }
    }
}

static int test_multidim_and_ctx_norm() {
    common_spec_adaptive ad;
    ad.init(8, 5);

    int64_t t_us = 1'000'000;
    const std::vector<float> train_confs = { 0.95f, 0.92f, 0.88f, 0.85f, 0.80f };

    // Train K=1 across short (2k) and long (60k) contexts with varied L
    for (int step = 0; step < 80; ++step) {
        const int64_t pos0 = (step % 2 == 0) ? 2048 : 61440;
        const int     L    = step % 6;
        const int     acc  = std::min(L, (step % 3));
        const double  ctxk = (double) pos0 / 1024.0;
        const double  dt_s = true_latency_ds(1, L, ctxk);

        ad.observe_step(1, L, ctxk, dt_s, 1.0 + acc);
        feed_acc(ad, 1, L);
        t_us += (int64_t) std::llround(dt_s * 1e6);
    }

    // Train K=4 at ~2k context per stream (sum_ctx_k ~= 8k)
    for (int step = 0; step < 50; ++step) {
        const int    L    = step % 6;
        const double dt_s = true_latency_ds(4, L, 8.0);
        ad.observe_step(4, L, 8.0, dt_s, 4.0 * (1.0 + std::min((double) L, 1.5)));
        feed_acc(ad, 4, L);
        t_us += (int64_t) std::llround(dt_s * 1e6);
    }

    // 4-feature parameters should be within 15% of truth
    if (!near_rel(ad.lat_w[0], 0.200, 0.15) ||
        !near_rel(ad.lat_w[1], 0.055, 0.15) ||
        !near_rel(ad.lat_w[2], 0.080, 0.15) ||
        !near_rel(ad.lat_w[3], 0.002, 0.15)) {
        std::fprintf(stderr, "Test 1 failed: lat_w = [%.4f, %.4f, %.4f, %.5f]\n",
                ad.lat_w[0], ad.lat_w[1], ad.lat_w[2], ad.lat_w[3]);
        return 1;
    }

    // Stabilize K=1 EWMA briefly at short ctx = 2k, then verify immediate context-jump adaptation
    for (int step = 0; step < 60; ++step) {
        const double dt_s = true_latency_ds(1, 2, 2.0);
        ad.observe_step(1, 2, 2.0, dt_s, 2.4);
    }

    auto r_2k  = ad.start(0, 2048,  0.6f, t_us);
    ad.reset(0);
    auto r_60k = ad.start(0, 61440, 0.6f, t_us);
    ad.reset(0);

    if (!(r_60k.rate < r_2k.rate * 0.85)) {
        std::fprintf(stderr, "Test 1 failed: r_60k.rate (%.3f) should be noticeably lower than r_2k.rate (%.3f)\n",
                r_60k.rate, r_2k.rate);
        return 1;
    }

    // Evaluate a draft block where marginal tokens fall cleanly between R*(60k)*dt and R*(2k)*dt.
    // Find a confidence profile where L_60k > L_2k under the learned R*(60k) vs R*(2k).
    bool found_longer_at_60k = false;
    for (float c = 0.25f; c <= 0.85f; c += 0.05f) {
        const std::vector<float> prof = { 0.96f, c, c, c, c };
        auto t2k  = r_2k;
        auto t60k = r_60k;
        const int L_2k  = ad.choose_block(t2k,  prof);
        const int L_60k = ad.choose_block(t60k, prof);
        if (L_60k > L_2k) {
            found_longer_at_60k = true;
            break;
        }
    }
    if (!found_longer_at_60k) {
        std::fprintf(stderr, "Test 1 failed: choose_block never picked longer L at 60k ctx than at 2k ctx (r_2k=%.2f, r_60k=%.2f)\n",
                r_2k.rate, r_60k.rate);
        return 1;
    }

    // Silence unused variable warning if any
    (void) train_confs;

    // Test 2: Cross-K generalization to completely unseen K=8
    if (!ad.warm()) {
        std::fprintf(stderr, "Test 2 failed: expected warm() == true\n");
        return 1;
    }
    const std::vector<int>     seqs8 = { 0, 1, 2, 3, 4, 5, 6, 7 };
    const std::vector<int64_t> pos8(8, 2048); // sum_ctx_k = 16.0
    const std::vector<float>   tmp8(8, 0.6f);
    auto runs8 = ad.start_batch(seqs8, pos8, tmp8, t_us + 100'000);
    if ((int) runs8.size() != 8) {
        std::fprintf(stderr, "Test 2 failed: expected 8 runs\n");
        return 1;
    }
    for (int i = 0; i < 8; ++i) {
        if (runs8[i].cap != (1 << 30)) {
            std::fprintf(stderr, "Test 2 failed: unseen K=8 got warmup random cap %d\n", runs8[i].cap);
            return 1;
        }
    }
    for (int L = 0; L <= 5; ++L) {
        const double pred = ad.cost_mean(8, L, 16.0);
        const double tru  = true_latency_ds(8, L, 16.0);
        if (!near_rel(pred, tru, 0.15)) {
            std::fprintf(stderr, "Test 2 failed: unseen K=8 L=%d pred=%.3f vs true=%.3f\n", L, pred, tru);
            return 1;
        }
    }
    const double rate8 = ad.current_rate(8, 16.0);
    // Roughly 8 * 2.4 / true_latency_ds(8, 2, 16.0)
    const double exp_rate8 = (8.0 * 2.4) / true_latency_ds(8, 2, 16.0);
    if (!near_rel(rate8, exp_rate8, 0.30)) {
        std::fprintf(stderr, "Test 2 failed: unseen K=8 rate=%.2f vs expected~%.2f\n", rate8, exp_rate8);
        return 1;
    }

    std::printf("[PASS] Test 1 & 2: 4-feature learning, context normalization, unseen K=8\n");
    return 0;
}

static int test_warming_and_reset_resistance() {
    common_spec_adaptive ad;
    ad.init(4, 5);

    int64_t t_us = 1'000'000;
    const std::vector<float> confs = { 0.90f, 0.85f, 0.80f, 0.70f, 0.50f };

    // Warm up cleanly on K=1 (note first start has warming=false so step 1 starts observing)
    int64_t pos = 2048;
    ad.start(0, pos, 0.6f, t_us, false);
    ad.submitted(0, confs, 3);
    for (int i = 0; i < 24; ++i) {
        pos += 2;
        t_us += (int64_t) std::llround(true_latency_ds(1, 3, 2.0) * 1e6);
        ad.start(0, pos, 0.6f, t_us, false);
        ad.submitted(0, confs, 3);
    }

    if (!ad.warm()) {
        std::fprintf(stderr, "Test 3 failed: controller did not warm up\n");
        return 1;
    }

    const int64_t steps_before = ad.lat_n_steps;
    const auto    w_before     = ad.lat_w;
    const int64_t acc_before   = ad.n_acc_obs;

    // Step started with warming = true (3x latency) -> should update acc ONLY, not latency
    t_us += 2'000'000;
    ad.start(0, pos + 2, 0.6f, t_us, /*warming=*/true);
    ad.submitted(0, confs, 3);
    pos += 2;

    // End the warming step with warming = true (still warming while ending)
    t_us += 1'500'000;
    ad.start(0, pos + 2, 0.6f, t_us, /*warming=*/true);
    ad.submitted(0, confs, 3);
    pos += 2;

    // End that warming step with warming = false (q.warming was still true for the step just ending)
    t_us += 1'500'000;
    ad.start(0, pos + 2, 0.6f, t_us, /*warming=*/false);
    ad.submitted(0, confs, 3);
    pos += 2;

    if (ad.lat_n_steps != steps_before || ad.lat_w != w_before) {
        std::fprintf(stderr, "Test 3 failed: warming steps mutated latency (%lld vs %lld)\n",
                (long long) ad.lat_n_steps, (long long) steps_before);
        return 1;
    }
    if (ad.n_acc_obs <= acc_before) {
        std::fprintf(stderr, "Test 3 failed: warming steps did not update acceptance (%lld vs %lld)\n",
                (long long) ad.n_acc_obs, (long long) acc_before);
        return 1;
    }

    // Also test post-reset guard (first step after reset(0) may have KV/cache/prefill hangover)
    const int64_t acc_mid = ad.n_acc_obs;
    ad.reset(0);
    t_us += 500'000;
    ad.start(0, 4096, 0.6f, t_us, /*warming=*/false);
    ad.submitted(0, confs, 3);

    t_us += 1'600'000; // 3x slow first step after reset
    ad.start(0, 4098, 0.6f, t_us, /*warming=*/false);
    ad.submitted(0, confs, 3);

    if (ad.lat_n_steps != steps_before || ad.lat_w != w_before) {
        std::fprintf(stderr, "Test 3 failed: first post-reset step mutated latency\n");
        return 1;
    }
    if (ad.n_acc_obs <= acc_mid) {
        std::fprintf(stderr, "Test 3 failed: first post-reset step skipped acceptance\n");
        return 1;
    }

    // Second post-reset step at normal speed SHOULD resume latency updates
    t_us += (int64_t) std::llround(true_latency_ds(1, 3, 4.0) * 1e6);
    ad.start(0, 4100, 0.6f, t_us, /*warming=*/false);
    if (ad.lat_n_steps != steps_before + 1) {
        std::fprintf(stderr, "Test 3 failed: normal step after post-reset did not resume latency (%lld vs %lld)\n",
                (long long) ad.lat_n_steps, (long long) steps_before + 1);
        return 1;
    }

    // Also verify start_batch(K=4) warming = true guard skips latency while recording acc
    const int64_t steps_batch_ref = ad.lat_n_steps;
    const int64_t acc_batch_ref   = ad.n_acc_obs;
    ad.reset(0);
    const std::vector<int> seqs4 = { 0, 1, 2, 3 };
    std::vector<int64_t> pos4 = { 2048, 2048, 2048, 2048 };
    const std::vector<float> tmp4 = { 0.6f, 0.6f, 0.6f, 0.6f };
    ad.start_batch(seqs4, pos4, tmp4, t_us, /*warming=*/true);
    for (int s : seqs4) {
        ad.submitted(s, confs, 3);
    }
    t_us += 4'000'000;
    for (int i = 0; i < 4; ++i) {
        pos4[i] += 2;
    }
    ad.start_batch(seqs4, pos4, tmp4, t_us, /*warming=*/false);
    if (ad.lat_n_steps != steps_batch_ref || ad.n_acc_obs <= acc_batch_ref) {
        std::fprintf(stderr, "Test 3 failed: K=4 warming step mutated latency or skipped acceptance\n");
        return 1;
    }

    std::printf("[PASS] Test 3: Warming and post-reset latency guard\n");
    return 0;
}

static int test_persistence_v2() {
#ifdef _WIN32
    const long pid = (long) _getpid();
#else
    const long pid = (long) getpid();
#endif
    const std::string path = "/tmp/test_spec_adaptive_" + std::to_string(pid) + ".spec-adaptive";
    const std::string fp   = "draft-dspark|tgt|dft|nmax=5";

    common_spec_adaptive ad;
    ad.init(8, 5);
    ad.state_path = path;
    ad.fingerprint = fp;
    ad.save_every = 8;

    int64_t t_us = 1'000'000;
    const std::vector<float> confs = { 0.90f, 0.85f, 0.70f, 0.55f, 0.40f };

    // Feed K=1 steps first, saving via force or reaching save_every
    int64_t p0 = 2048;
    ad.start(0, p0, 0.6f, t_us, false);
    ad.submitted(0, confs, 2);
    for (int i = 0; i < 20; ++i) {
        p0 += 2;
        t_us += (int64_t) std::llround(true_latency_ds(1, 2, 2.0) * 1e6);
        ad.start(0, p0, 0.6f, t_us, false);
        ad.submitted(0, confs, 2);
    }

    // Now run >= save_every K=4 joint rounds WITHOUT manual save_state(); verify autosave triggers!
    ad.reset(0);
    const std::vector<int> seqs4 = { 0, 1, 2, 3 };
    std::vector<int64_t> pos4 = { 2048, 2048, 2048, 2048 };
    const std::vector<float> tmp4 = { 0.6f, 0.6f, 0.6f, 0.6f };
    ad.start_batch(seqs4, pos4, tmp4, t_us, false);
    for (int s : seqs4) {
        ad.submitted(s, confs, 3);
    }
    for (int i = 0; i < 12; ++i) {
        for (int k = 0; k < 4; ++k) {
            pos4[k] += 2;
        }
        t_us += (int64_t) std::llround(true_latency_ds(4, 3, 8.0) * 1e6);
        ad.start_batch(seqs4, pos4, tmp4, t_us, false);
        for (int s : seqs4) {
            ad.submitted(s, confs, 3);
        }
    }

    // Check file exists cleanly; save final dirty tail too so exact state matches
    if (!ad.dirty && ad.lat_n_batch_steps < 8) {
        std::fprintf(stderr, "Test 4 failed: expected K=4 steps\n");
        return 1;
    }
    // Check autosave already persisted at least K=4 steps before manual save
    {
        common_spec_adaptive ad_auto;
        ad_auto.init(8, 5);
        ad_auto.state_path = path;
        ad_auto.fingerprint = fp;
        if (!ad_auto.load_state() || ad_auto.lat_k.find(4) == ad_auto.lat_k.end() || ad_auto.lat_k.find(1) == ad_auto.lat_k.end()) {
            std::fprintf(stderr, "Test 4 failed: periodic autosave during K=4 did not persist k=1 and k=4\n");
            return 1;
        }
    }

    ad.save_state();

    common_spec_adaptive ad2;
    ad2.init(8, 5);
    ad2.state_path = path;
    ad2.fingerprint = fp;
    if (!ad2.load_state() || !ad2.warm()) {
        std::fprintf(stderr, "Test 4 failed: load_state() returned false or not warm\n");
        return 1;
    }
    if (ad2.lat_n_steps != ad.lat_n_steps || ad2.lat_n_batch_steps != ad.lat_n_batch_steps ||
        ad2.n_acc_obs != ad.n_acc_obs || !near_rel(ad2.lat_w[0], ad.lat_w[0], 1e-7) ||
        !near_rel(ad2.cost_mean(1, 2, 2.0), ad.cost_mean(1, 2, 2.0), 1e-7) ||
        !near_rel(ad2.cost_mean(4, 3, 8.0), ad.cost_mean(4, 3, 8.0), 1e-7) ||
        !near_rel(ad2.current_rate(4, 8.0), ad.current_rate(4, 8.0), 1e-7)) {
        std::fprintf(stderr, "Test 4 failed: round-trip mismatch\n");
        return 1;
    }

    // Verify v1 format is cleanly rejected
    {
        std::ofstream out(path);
        out << "spec-adaptive-state 1\nfp " << fp << "\n5 100 200 10.0 1.0 0.001\n";
    }
    common_spec_adaptive ad3;
    ad3.init(8, 5);
    ad3.state_path = path;
    ad3.fingerprint = fp;
    if (ad3.load_state()) {
        std::fprintf(stderr, "Test 4 failed: v1 state should be rejected\n");
        return 1;
    }

    std::remove(path.c_str());
    std::printf("[PASS] Test 4: Persistence v2 round-trip, K>1 autosave, v1 rejection\n");
    return 0;
}

static int test_fast_gpu_outlier() {
    common_spec_adaptive ad;
    ad.init(4, 5);

    for (int step = 0; step < 40; ++step) {
        const int    L   = step % 6;
        const double tru = 0.020 + 0.002 * L;
        const double t   = (step == 1) ? 5.0 : tru;
        ad.observe_step(1, L, 1.0, t, 1.0 + std::min(L, 2));
    }

    for (int L = 0; L <= 5; ++L) {
        const double pred = ad.cost_mean(1, L, 1.0);
        const double tru  = 0.020 + 0.002 * L;
        if (pred <= 0.0 || !near_rel(pred, tru, 0.25)) {
            std::fprintf(stderr, "Test 5 failed: L=%d pred=%.4f vs true=%.4f\n", L, pred, tru);
            return 1;
        }
    }
    const double r = ad.current_rate(1, 1.0);
    if (r < 20.0 || r > 200.0) {
        std::fprintf(stderr, "Test 5 failed: unreasonable current_rate %.2f tok/s\n", r);
        return 1;
    }

    std::printf("[PASS] Test 5: Fast-GPU outlier resistance (rate=%.1f tok/s)\n", r);
    return 0;
}

static int test_regime_shift() {
    common_spec_adaptive ad;
    ad.init(4, 5);

    for (int step = 0; step < 2000; ++step) {
        const int L = step % 6;
        ad.observe_step(1, L, 2.0, 0.200 + 0.055 * L + 0.004, 1.0 + std::min(L, 2));
    }

    for (int step = 0; step < 60; ++step) {
        const int L = step % 6;
        ad.observe_step(1, L, 2.0, 0.125 + 0.035 * L + 0.0024, 1.0 + std::min(L, 2));
    }

    for (int L = 0; L <= 5; ++L) {
        const double pred = ad.cost_mean(1, L, 2.0);
        const double tru  = 0.125 + 0.035 * L + 0.0024;
        if (!near_rel(pred, tru, 0.15)) {
            std::fprintf(stderr, "Test 6 failed: L=%d pred=%.4f vs new regime %.4f\n", L, pred, tru);
            return 1;
        }
    }

    std::printf("[PASS] Test 6: Regime-shift adaptation within 60 steps\n");
    return 0;
}

static int test_short_prompt_no_ctx_contamination() {
    common_spec_adaptive ad;
    ad.init(8, 5);

    // Run K=1 and K=4 at short contexts (<= 512 tok/stream => sum_ctx_k <= K) with noise/cold offsets
    for (int step = 0; step < 100; ++step) {
        const int    L    = step % 6;
        const double ctxk = 0.0625 + 0.004 * (step % 100); // ~64..464 tokens
        const double t    = (0.160 + 0.070 * L) * ((step % 2 == 0) ? 1.05 : 0.95);
        ad.observe_step(1, L, ctxk, t, 1.0 + std::min((double) L, 1.5));
    }
    for (int step = 0; step < 60; ++step) {
        const int    L        = step % 6;
        const double sum_ctxk = 4.0 * (0.0625 + 0.003 * (step % 80)); // < 4.0
        const double cold     = (step < 15) ? 0.060 : 0.0;
        const double t        = 0.160 + 0.070 * (double) (4 * (1 + L) - 1) + 0.050 * 3.0 + cold;
        ad.observe_step(4, L, sum_ctxk, t, 4.0 * (1.0 + std::min((double) L, 1.5)));
    }

    if (ad.lat_w[3] != 0.0) {
        std::fprintf(stderr, "Test 7 failed: short prompts contaminated lat_w[3] = %.6f\n", ad.lat_w[3]);
        return 1;
    }

    std::printf("[PASS] Test 7: Short prompts keep lat_w[3] == 0.0\n");
    return 0;
}

int main() {
    if (test_multidim_and_ctx_norm() != 0) { return 1; }
    if (test_warming_and_reset_resistance() != 0) { return 1; }
    if (test_persistence_v2() != 0) { return 1; }
    if (test_fast_gpu_outlier() != 0) { return 1; }
    if (test_regime_shift() != 0) { return 1; }
    if (test_short_prompt_no_ctx_contamination() != 0) { return 1; }
    std::printf("All common_spec_adaptive tests passed.\n");
    return 0;
}
