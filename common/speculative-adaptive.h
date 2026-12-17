#pragma once

// adaptive draft length for the drafters that score each draft token (MTP, DSpark)
//
// Bayesian Renewal-Reward Optimal Stopping controller:
//  - Acceptance model: online Bayesian logistic regression (Laplace/EKF-RLS) over
//    [1, logit(c), max(0, logit(c)), log1p(pos), temp], giving high resolution near c -> 1,
//    position-dependent decay, temperature sensitivity, and principled UCB uncertainty.
//  - Latency model: Huber-weighted online Bayesian linear regression over global features
//    [1, K*(1 + L) - 1, K - 1, max(0, sum_ctx_k - K)] shared across concurrencies K and contexts,
//    paired with persisted per-K nonlinear residuals res_m/res_prec and context-normalized EWMAs.
//    Only the marginal token-slope variance P[1][1] + per-K residual variance enters cost_lcb(),
//    preventing intercept/context uncertainty from distorting incremental step costs.
//  - Decision rule (Dinkelbach's theorem): maximizes long-run throughput R* = E[tokens] / E[time]
//    by keeping token k+1 iff P_{k+1} > R* * (T_lcb(k+1) - T_lcb(k)) (sequentially for MTP, or
//    globally over L in 0..n_max for DSpark's parallel block and K > 1 joint batches).
//  - Warmup resistance & persistence: skips latency updates while moe_hot is seeding/regrowing or
//    immediately after prefill/pause resets while still learning acceptance calibration, and saves
//    state (including all K models) frequently in spec-adaptive-state 2 format.

#include "ggml.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <random>
#include <string>
#include <vector>

struct common_spec_adaptive {
    static constexpr int NA = 5; // [1, logit(c), max(0, logit(c)), log1p(pos), temp]
    static constexpr int NG = 4; // [1, K*(1 + L) - 1, K - 1, max(0, sum_ctx_k - K)]

    static constexpr double lat_prior_diag[NG] = { 10.0, 1.0, 1.0, 2.5e-5 };
    static constexpr double lat_floor_diag[NG] = { 1e-8, 1e-9, 1e-8, 1e-12 };
    static constexpr double lat_w_lo[NG]       = { 1e-4, 0.0, 0.0, 0.0 };
    static constexpr double lat_w_hi[NG]       = { 30.0, 5.0, 10.0, 0.05 };

    // parameters
    int32_t n_max      = 0;     // longest draft
    double  p_warm     = 0.45;  // warmup: draft while joint acceptance >= p_warm
    int32_t n_warmup   = 16;    // steps measured before learned rule is used
    double  beta_lat   = 1.0;   // LCB exploration weight on latency uncertainty
    double  beta_acc   = 0.5;   // UCB exploration weight on acceptance uncertainty
    double  max_step   = 60.0;  // longer steps (s) are ignored
    int32_t log_every  = 128;   // steps between summaries, 0 = none
    int32_t save_every = 32;    // steps between periodic disk saves, 0 = only on exit

    std::string state_path;     // empty = disabled
    std::string fingerprint;    // model+draft+n_max identifier

    // acceptance Bayesian logistic regression state
    std::array<double, NA> acc_w = { 0.0, 1.0, 0.0, -0.1, 0.0 };
    double acc_P[NA][NA] = {};
    int64_t n_acc_obs = 0;

    // global 4-feature Bayesian linear latency regression state
    std::array<double, NG> lat_w = { 0.0, 0.0, 0.0, 0.0 };
    double  lat_P[NG][NG]     = {};
    double  lat_rel_var       = 0.0225; // relative squared error variance (0.15^2)
    int64_t lat_n_steps       = 0;
    int64_t lat_n_batch_steps = 0;

    // global per-sequence EWMAs for cold-starting unseen concurrency K
    double ewma_seq_tok = 0.0;
    double ewma_seq_L   = 0.0;
    double ewma_seq_w   = 0.0;

    // per-K residual & context-normalized rate tracker (persisted to disk)
    struct k_model {
        int64_t n_steps = 0;
        std::vector<double> res_m;
        std::vector<double> res_prec;
        double ewma_tok   = 0.0;
        double ewma_time  = 0.0;
        double ewma_tpred = 0.0;
        double ewma_L     = 0.0;
        double ewma_w     = 0.0;
    };
    std::map<int, k_model> lat_k;

    // per-sequence step state
    struct seq_state {
        bool     valid      = false;
        bool     post_reset = false;
        bool     warming    = false;
        int64_t  t0         = 0;
        int64_t  pos0       = 0;
        float    temp       = 0.0f;
        int      n_joint    = 1;
        uint64_t joint_id   = 0;
        std::vector<float> conf;
    };
    std::vector<seq_state> seqs;
    uint64_t next_joint_id = 1;

    std::mt19937 rng { 0x5eed };

    // reporting & persistence tracking
    int64_t st_steps         = 0;
    int64_t st_tokens        = 0;
    int64_t st_draft         = 0;
    double  st_time          = 0.0;
    int     last_K           = 1;
    double  last_sum_ctx_k   = 0.0;
    bool    was_warm         = false;
    bool    dirty            = false;
    bool    warned_io        = false;
    int64_t steps_since_save = 0;

    static double sigmoid(double z) {
        if (z >= 0.0) {
            const double e = std::exp(-z);
            return 1.0 / (1.0 + e);
        }
        const double e = std::exp(z);
        return e / (1.0 + e);
    }

    static double logit(double c) {
        c = std::clamp(c, 1e-4, 1.0 - 1e-4);
        return std::log(c / (1.0 - c));
    }

    void reset_priors() {
        acc_w = { 0.0, 1.0, 0.0, -0.1, 0.0 };
        for (int i = 0; i < NA; ++i) {
            for (int j = 0; j < NA; ++j) {
                acc_P[i][j] = 0.0;
            }
        }
        acc_P[0][0] = 1.0;
        acc_P[1][1] = 0.5;
        acc_P[2][2] = 0.5;
        acc_P[3][3] = 0.5;
        acc_P[4][4] = 0.5;
        n_acc_obs = 0;

        lat_w = { 0.0, 0.0, 0.0, 0.0 };
        for (int i = 0; i < NG; ++i) {
            for (int j = 0; j < NG; ++j) {
                lat_P[i][j] = (i == j) ? lat_prior_diag[i] : 0.0;
            }
        }
        lat_rel_var       = 0.0225;
        lat_n_steps       = 0;
        lat_n_batch_steps = 0;
        ewma_seq_tok      = 0.0;
        ewma_seq_L        = 0.0;
        ewma_seq_w        = 0.0;
        lat_k.clear();

        st_steps         = 0;
        st_tokens        = 0;
        st_draft         = 0;
        st_time          = 0.0;
        last_K           = 1;
        last_sum_ctx_k   = 0.0;
        was_warm         = false;
        dirty            = false;
        steps_since_save = 0;
    }

    void init(int32_t n_seq, int32_t n_max_) {
        n_max = std::max(0, n_max_);
        seqs.assign(std::max(1, n_seq), seq_state());
        reset_priors();
    }

    //
    // acceptance model
    //

    static std::array<double, NA> acc_features(double c, int pos, double temp) {
        const double lc = logit(c);
        return {
            1.0,
            lc,
            std::max(0.0, lc),
            std::log1p((double) std::max(0, pos)),
            std::clamp(temp, 0.0, 2.0),
        };
    }

    void observe_acc(double c, int pos, double temp, bool accepted) {
        const auto x = acc_features(c, pos, temp);
        double z = 0.0;
        for (int i = 0; i < NA; ++i) {
            z += acc_w[i] * x[i];
        }
        const double p = sigmoid(z);
        const double r = std::max(1e-4, p * (1.0 - p));

        double Px[NA] = {};
        double xPx = 0.0;
        for (int i = 0; i < NA; ++i) {
            double s = 0.0;
            for (int j = 0; j < NA; ++j) {
                s += acc_P[i][j] * x[j];
            }
            Px[i] = s;
            xPx += x[i] * s;
        }
        const double denom = 1.0 + r * std::max(0.0, xPx);
        const double scale = r / denom;
        for (int i = 0; i < NA; ++i) {
            for (int j = i; j < NA; ++j) {
                const double v = acc_P[i][j] - scale * Px[i] * Px[j];
                acc_P[i][j] = v;
                acc_P[j][i] = v;
            }
        }
        // gentle process noise floor so long-lived disk state stays adaptable
        static constexpr double acc_prior_diag[NA] = { 1.0, 0.5, 0.5, 0.5, 0.5 };
        for (int i = 0; i < NA; ++i) {
            acc_P[i][i] = std::min(acc_prior_diag[i], std::max(acc_P[i][i], 1e-5) + 1e-6);
        }

        // post-update Px / denom = P_new * x
        const double err = (accepted ? 1.0 : 0.0) - p;
        for (int i = 0; i < NA; ++i) {
            const double step = (Px[i] / denom) * err;
            acc_w[i] = std::clamp(acc_w[i] + step, -12.0, 12.0);
        }
        n_acc_obs++;
        dirty = true;
    }

    double acc_logit_var(const std::array<double, NA> & x) const {
        double v = 0.0;
        for (int i = 0; i < NA; ++i) {
            double s = 0.0;
            for (int j = 0; j < NA; ++j) {
                s += acc_P[i][j] * x[j];
            }
            v += x[i] * s;
        }
        return std::max(0.0, v);
    }

    double acc_mean(double c, int pos, double temp) const {
        const auto x = acc_features(c, pos, temp);
        double z = 0.0;
        for (int i = 0; i < NA; ++i) {
            z += acc_w[i] * x[i];
        }
        return std::clamp(sigmoid(z), 0.01, 0.999);
    }

    double acc_ucb(double c, int pos, double temp) const {
        const auto x = acc_features(c, pos, temp);
        double z = 0.0;
        for (int i = 0; i < NA; ++i) {
            z += acc_w[i] * x[i];
        }
        const double sd = std::sqrt(acc_logit_var(x));
        return std::clamp(sigmoid(z + beta_acc * sd), 0.01, 0.999);
    }

    //
    // multi-dimensional latency model
    //

    k_model & get_k(int K) {
        auto & km = lat_k[K];
        if ((int) km.res_m.size() != n_max + 1) {
            km.res_m.assign(n_max + 1, 0.0);
            km.res_prec.assign(n_max + 1, 0.0);
        }
        return km;
    }

    static std::array<double, NG> lat_features(int K, int L, double sum_ctx_k) {
        const int K_eff = std::max(1, K);
        const int L_eff = std::max(0, L);
        const int B     = K_eff * (1 + L_eff);
        return {
            1.0,
            (double) (B - 1),
            (double) (K_eff - 1),
            std::max(0.0, sum_ctx_k - (double) K_eff),
        };
    }

    double obs_var(double t_scale) const {
        const double s = std::max(t_scale, 1e-3);
        return std::max(1e-6, lat_rel_var * s * s);
    }

    double cost_linear(int K, int L, double sum_ctx_k) const {
        const auto phi = lat_features(K, L, sum_ctx_k);
        double t = 0.0;
        for (int i = 0; i < NG; ++i) {
            t += lat_w[i] * phi[i];
        }
        return std::max(1e-4, t);
    }

    double cost_mean(int K, int L, double sum_ctx_k) const {
        if (lat_n_steps < 2) {
            return 1.0;
        }
        const double t_lin = cost_linear(K, L, sum_ctx_k);
        const auto it = lat_k.find(std::max(1, K));
        if (it != lat_k.end() && L >= 0 && L < (int) it->second.res_m.size()) {
            const double rp = it->second.res_prec[L];
            if (rp > 0.0) {
                const double prior_p = 4.0 / obs_var(t_lin);
                const double t = t_lin + it->second.res_m[L] * (rp / (rp + prior_p));
                return std::max(0.5 * t_lin, t);
            }
        }
        return t_lin;
    }

    double cost_marg_std(int K, int L, double sum_ctx_k) const {
        const double t_lin   = cost_linear(K, L, sum_ctx_k);
        const double d       = (double) std::max(1, K) * (double) std::max(0, L);
        const double v_lin   = d * d * std::max(0.0, lat_P[1][1]);
        const double prior_p = 4.0 / obs_var(t_lin);
        double rp = 0.0;
        const auto it = lat_k.find(std::max(1, K));
        if (it != lat_k.end() && L >= 0 && L < (int) it->second.res_prec.size()) {
            rp = it->second.res_prec[L];
        }
        const double r_var = 1.0 / (prior_p + rp);
        return std::sqrt(std::max(0.0, v_lin + r_var));
    }

    double cost_lcb(int K, int L, double sum_ctx_k) const {
        if (lat_n_steps < 2) {
            return 1.0;
        }
        const double cm = cost_mean(K, L, sum_ctx_k);
        return std::max(0.5 * cm, cm - beta_lat * cost_marg_std(K, L, sum_ctx_k));
    }

    double cost_mean_interp(int K, double avg_L, double sum_ctx_k) const {
        const double clamped_L = std::clamp(avg_L, 0.0, (double) n_max);
        const int    L_lo      = (int) std::floor(clamped_L);
        const int    L_hi      = std::min((int) n_max, L_lo + 1);
        const double frac      = clamped_L - (double) L_lo;
        return (1.0 - frac) * cost_mean(K, L_lo, sum_ctx_k) + frac * cost_mean(K, L_hi, sum_ctx_k);
    }

    bool warm() const {
        return lat_n_steps >= n_warmup;
    }

    double current_rate(int K, double sum_ctx_k) const {
        const int    K_eff = std::max(1, K);
        const double lo    = 0.5 / cost_mean(K_eff, 0, sum_ctx_k);
        const double hi    = (double) K_eff * (1.0 + n_max) / cost_mean(K_eff, n_max, sum_ctx_k);
        const auto   it    = lat_k.find(K_eff);
        if (it != lat_k.end() && it->second.ewma_w > 1e-6 && it->second.ewma_time > 1e-6) {
            const auto & km          = it->second;
            const double avg_L       = km.ewma_L / km.ewma_w;
            const double t_pred_now  = cost_mean_interp(K_eff, avg_L, sum_ctx_k);
            const double t_meas      = km.ewma_time / km.ewma_w;
            const double t_pred_prev = km.ewma_tpred / km.ewma_w;
            const double t_now       = std::max(0.5 * t_pred_now, t_meas + (t_pred_now - t_pred_prev));
            const double tok_per_step = km.ewma_tok / km.ewma_w;
            return std::clamp(tok_per_step / t_now, lo, std::max(lo, hi));
        }
        if (ewma_seq_w > 1e-6) {
            const double avg_L        = ewma_seq_L / ewma_seq_w;
            const double t_pred_now   = cost_mean_interp(K_eff, avg_L, sum_ctx_k);
            const double tok_per_step = (double) K_eff * (ewma_seq_tok / ewma_seq_w);
            return std::clamp(tok_per_step / t_pred_now, lo, std::max(lo, hi));
        }
        return std::clamp((double) K_eff / cost_mean(K_eff, 0, sum_ctx_k), lo, std::max(lo, hi));
    }

    void observe_step(int K, int L, double sum_ctx_k, double t, double total_tok) {
        if (K < 1 || L < 0 || L > n_max || t <= 0.0 || t >= max_step) {
            return;
        }
        const double t_hat = (lat_n_steps >= 4) ? cost_mean(K, L, sum_ctx_k) : t;
        if (lat_n_steps >= n_warmup && t > 4.0 * std::max(t_hat, 1e-3)) {
            return;
        }

        const double err      = t - t_hat;
        const double base_var = obs_var(t_hat);
        const double sigma    = std::sqrt(base_var);
        double w_huber = 1.0;
        if (lat_n_steps >= 8 && std::fabs(err) > 2.5 * sigma) {
            w_huber = (2.5 * sigma) / std::fabs(err);
        }

        const double var_obs  = base_var / std::max(w_huber, 1e-3);
        const auto   phi      = lat_features(K, L, sum_ctx_k);
        double pred_lin = 0.0;
        for (int i = 0; i < NG; ++i) {
            pred_lin += lat_w[i] * phi[i];
        }
        const double r_lin = t - pred_lin;

        double Pphi[NG] = {};
        double q = 0.0;
        for (int i = 0; i < NG; ++i) {
            double s = 0.0;
            for (int j = 0; j < NG; ++j) {
                s += lat_P[i][j] * phi[j];
            }
            Pphi[i] = s;
            q += phi[i] * s;
        }
        const double denom = var_obs + std::max(0.0, q);
        double Kg[NG] = {};
        for (int i = 0; i < NG; ++i) {
            Kg[i] = Pphi[i] / denom;
            lat_w[i] = std::clamp(lat_w[i] + Kg[i] * r_lin, lat_w_lo[i], lat_w_hi[i]);
        }
        for (int i = 0; i < NG; ++i) {
            for (int j = i; j < NG; ++j) {
                const double v = lat_P[i][j] - Kg[i] * Pphi[j];
                lat_P[i][j] = v;
                lat_P[j][i] = v;
            }
        }
        for (int i = 0; i < NG; ++i) {
            const double drift = std::max(lat_floor_diag[i], 2e-4 * lat_w[i] * lat_w[i]);
            lat_P[i][i] = std::min(lat_prior_diag[i], std::max(lat_P[i][i], lat_floor_diag[i]) + drift);
        }

        if (lat_n_steps >= 4) {
            const double rel_err = std::clamp(err / std::max(t_hat, 1e-3), -0.75, 0.75);
            lat_rel_var = std::clamp(0.98 * lat_rel_var + 0.02 * (rel_err * rel_err), 1e-4, 0.25);
        }

        k_model & km = get_k(K);
        if (lat_n_steps >= 8 && (K == 1 || lat_n_batch_steps >= 4)) {
            for (int j = 0; j <= n_max; ++j) {
                km.res_prec[j] *= 0.99;
            }
            const double t_lin_post = cost_linear(K, L, sum_ctx_k);
            const double r_post     = std::clamp(t - t_lin_post, -0.5 * t_lin_post, 1.0 * t_lin_post);
            const double v_post     = obs_var(t_lin_post);
            const double w_obs      = w_huber / v_post;
            const double p_new      = km.res_prec[L] + w_obs;
            if (p_new > 0.0) {
                km.res_m[L]    = (km.res_prec[L] * km.res_m[L] + w_obs * r_post) / p_new;
                km.res_prec[L] = std::min(p_new, 100.0 / v_post);
            }
        }

        const double t_pred_ewma = (lat_n_steps >= 2) ? cost_mean(K, L, sum_ctx_k) : t;
        const double t_clip      = (lat_n_steps >= n_warmup) ? std::min(t, 4.0 * std::max(t_pred_ewma, 1e-3)) : t;
        km.ewma_tok   = 0.95 * km.ewma_tok   + total_tok;
        km.ewma_time  = 0.95 * km.ewma_time  + t_clip;
        km.ewma_tpred = 0.95 * km.ewma_tpred + t_pred_ewma;
        km.ewma_L     = 0.95 * km.ewma_L     + (double) L;
        km.ewma_w     = 0.95 * km.ewma_w     + 1.0;
        km.n_steps++;

        ewma_seq_tok = 0.95 * ewma_seq_tok + total_tok / (double) K;
        ewma_seq_L   = 0.95 * ewma_seq_L   + (double) L;
        ewma_seq_w   = 0.95 * ewma_seq_w   + 1.0;

        lat_n_steps++;
        if (K > 1) {
            lat_n_batch_steps++;
        }
        dirty = true;

        st_steps++;
        st_tokens      += (int64_t) std::llround(total_tok);
        st_draft       += (int64_t) K * L;
        st_time        += t;
        last_K          = K;
        last_sum_ctx_k  = sum_ctx_k;
    }

    //
    // drafting
    //

    void reset(int s) {
        if (s >= 0 && s < (int) seqs.size()) {
            seqs[s].valid      = false;
            seqs[s].post_reset = true;
            seqs[s].warming    = false;
        }
    }

    struct draft_run {
        double p_all     = 1.0;
        double sum       = 0.0;
        double rate      = 1.0;
        double sum_ctx_k = 0.0;
        double temp      = 0.0;
        int    K         = 1;
        int    n_keep    = 0;
        int    cap       = 1 << 30;
    };

    draft_run start(int s, int64_t pos0, float temp, int64_t t_us, bool warming = false) {
        draft_run r;
        if (s < 0 || s >= (int) seqs.size()) {
            return r;
        }
        auto & q = seqs[s];
        if (q.valid) {
            const int64_t tokens = pos0 - q.pos0;
            const int     L      = (int) q.conf.size();
            const double  t      = (t_us - q.t0) * 1e-6;
            const double  q_ctxk = std::max(0.0, (double) q.pos0) / 1024.0;
            if (tokens >= 1 && tokens - 1 <= L && t > 0.0 && t < max_step) {
                const int A = (int) tokens - 1;
                for (int j = 0; j < A; ++j) {
                    observe_acc(q.conf[j], j, q.temp, true);
                }
                if (A < L) {
                    observe_acc(q.conf[A], A, q.temp, false);
                }
                if (q.n_joint == 1 && !q.warming && !warming) {
                    observe_step(1, L, q_ctxk, t, (double) tokens);
                }
                if (save_every > 0 && ++steps_since_save >= save_every && dirty) {
                    save_state();
                }
            }
        }

        const double ctx_k = std::max(0.0, (double) pos0) / 1024.0;
        r.sum_ctx_k = ctx_k;
        r.temp      = std::clamp((double) temp, 0.0, 2.0);
        r.K         = 1;
        r.rate      = current_rate(1, ctx_k);

        if (!warm() && n_max > 0 && !warming) {
            std::uniform_real_distribution<double> u(0.0, 1.0);
            if (u(rng) < 0.30) {
                r.cap = std::uniform_int_distribution<int>(0, n_max)(rng);
            }
        }

        q.valid      = true;
        q.warming    = warming || q.post_reset;
        q.post_reset = false;
        q.t0         = t_us;
        q.pos0       = pos0;
        q.temp       = temp;
        q.n_joint    = 1;
        q.joint_id   = 0;
        q.conf.clear();
        return r;
    }

    // start a joint round for K >= 1 drafting sequences; K == 1 delegates to start(), while K > 1
    // updates acceptance on every verified token and the unified multi-dimensional latency model once per joint round
    std::vector<draft_run> start_batch(
            const std::vector<int>     & active_seqs,
            const std::vector<int64_t> & pos0s,
            const std::vector<float>   & temps,
            int64_t                      t_us,
            bool                         warming = false) {
        const int K = (int) active_seqs.size();
        if (K == 1) {
            return { start(active_seqs[0], pos0s[0], temps[0], t_us, warming) };
        }

        std::vector<draft_run> runs(K);
        if (K == 0) {
            return runs;
        }

        struct joint_obs {
            int    n_joint  = 0;
            int    L        = 0;
            int    count    = 0;
            bool   warming  = false;
            double sum_tok  = 0.0;
            double sum_ctxk = 0.0;
            double t        = 0.0;
        };
        std::map<uint64_t, joint_obs> groups;
        bool any_obs = false;

        for (int i = 0; i < K; ++i) {
            const int s = active_seqs[i];
            if (s < 0 || s >= (int) seqs.size()) {
                continue;
            }
            auto & q = seqs[s];
            if (q.valid) {
                const int64_t tokens = pos0s[i] - q.pos0;
                const int     L      = (int) q.conf.size();
                const double  t      = (t_us - q.t0) * 1e-6;
                const double  q_ctxk = std::max(0.0, (double) q.pos0) / 1024.0;
                if (tokens >= 1 && tokens - 1 <= L && t > 0.0 && t < max_step) {
                    any_obs = true;
                    const int A = (int) tokens - 1;
                    for (int j = 0; j < A; ++j) {
                        observe_acc(q.conf[j], j, q.temp, true);
                    }
                    if (A < L) {
                        observe_acc(q.conf[A], A, q.temp, false);
                    }
                    if (q.n_joint == 1) {
                        if (!q.warming && !warming) {
                            observe_step(1, L, q_ctxk, t, (double) tokens);
                        }
                    } else if (q.joint_id > 0) {
                        auto & g = groups[q.joint_id];
                        g.n_joint   = q.n_joint;
                        g.L         = L;
                        g.count    += 1;
                        g.warming   = g.warming || q.warming || warming;
                        g.sum_tok  += (double) tokens;
                        g.sum_ctxk += q_ctxk;
                        g.t         = t;
                    }
                }
            }
        }

        for (const auto & kv : groups) {
            const auto & g = kv.second;
            if (g.count == g.n_joint && g.n_joint > 1 && !g.warming) {
                observe_step(g.n_joint, g.L, g.sum_ctxk, g.t, g.sum_tok);
            }
        }

        if (any_obs && save_every > 0 && ++steps_since_save >= save_every && dirty) {
            save_state();
        }

        double sum_ctx_k = 0.0;
        for (int i = 0; i < K; ++i) {
            sum_ctx_k += std::max(0.0, (double) pos0s[i]) / 1024.0;
        }
        const double rate = current_rate(K, sum_ctx_k);

        int shared_cap = 1 << 30;
        if (!warm() && n_max > 0 && !warming) {
            std::uniform_real_distribution<double> u(0.0, 1.0);
            if (u(rng) < 0.30) {
                shared_cap = std::uniform_int_distribution<int>(0, n_max)(rng);
            }
        }

        const uint64_t jid = next_joint_id++;
        for (int i = 0; i < K; ++i) {
            const int s = active_seqs[i];
            if (s < 0 || s >= (int) seqs.size()) {
                continue;
            }
            runs[i].sum_ctx_k = sum_ctx_k;
            runs[i].temp      = std::clamp((double) temps[i], 0.0, 2.0);
            runs[i].K         = K;
            runs[i].rate      = rate;
            runs[i].cap       = shared_cap;

            auto & q     = seqs[s];
            q.valid      = true;
            q.warming    = warming || q.post_reset;
            q.post_reset = false;
            q.t0         = t_us;
            q.pos0       = pos0s[i];
            q.temp       = temps[i];
            q.n_joint    = K;
            q.joint_id   = jid;
            q.conf.clear();
        }
        return runs;
    }

    enum next_t {
        NEXT_STOP = 0,
        NEXT_KEEP = 1,
        NEXT_LAST = 2,
    };

    // sequential decision for autoregressive drafters (MTP)
    next_t next(draft_run & r, double c) {
        if (r.n_keep >= r.cap || r.n_keep >= n_max) {
            return NEXT_STOP;
        }
        if (!warm()) {
            const double a = acc_mean(c, r.n_keep, r.temp);
            if (r.p_all * a < p_warm) {
                return NEXT_STOP;
            }
            r.p_all *= a;
            r.sum   += r.p_all;
            r.n_keep++;
            return NEXT_KEEP;
        }
        const double a  = acc_ucb(c, r.n_keep, r.temp);
        const double p  = r.p_all * a;
        const double dt = std::max(0.0, cost_lcb(r.K, r.n_keep + 1, r.sum_ctx_k) - cost_lcb(r.K, r.n_keep, r.sum_ctx_k));
        if (p > r.rate * dt) {
            r.p_all = p;
            r.sum  += p;
            r.n_keep++;
            return NEXT_KEEP;
        }
        return NEXT_STOP;
    }

    // joint sequential decision for K > 1 autoregressive drafters (MTP) sharing one batch
    next_t next_joint(std::vector<draft_run> & runs, const std::vector<float> & confs) {
        const int K = (int) runs.size();
        GGML_ASSERT((int) confs.size() == K);
        if (K <= 0) {
            return NEXT_STOP;
        }
        if (K == 1) {
            return next(runs[0], confs[0]);
        }

        int min_cap = n_max;
        for (int i = 0; i < K; ++i) {
            min_cap = std::min(min_cap, runs[i].cap);
        }
        const int n_keep = runs[0].n_keep;
        if (n_keep >= min_cap || n_keep >= n_max) {
            return NEXT_STOP;
        }

        std::vector<double> p_next(K);
        double sum_p = 0.0;

        if (!warm()) {
            for (int i = 0; i < K; ++i) {
                const double a = acc_mean(confs[i], runs[i].n_keep, runs[i].temp);
                p_next[i] = runs[i].p_all * a;
                sum_p += p_next[i];
            }
            if (sum_p / K < p_warm) {
                return NEXT_STOP;
            }
        } else {
            const double sum_ctx_k = runs[0].sum_ctx_k;
            const double rate      = runs[0].rate;
            const double dt        = std::max(0.0, cost_lcb(K, n_keep + 1, sum_ctx_k) - cost_lcb(K, n_keep, sum_ctx_k));
            for (int i = 0; i < K; ++i) {
                const double a = acc_ucb(confs[i], runs[i].n_keep, runs[i].temp);
                p_next[i] = runs[i].p_all * a;
                sum_p += p_next[i];
            }
            if (sum_p <= rate * dt) {
                return NEXT_STOP;
            }
        }

        for (int i = 0; i < K; ++i) {
            runs[i].p_all = p_next[i];
            runs[i].sum  += p_next[i];
            runs[i].n_keep++;
        }
        return NEXT_KEEP;
    }

    // global block selection for parallel drafters (DSpark)
    int choose_block(draft_run & r, const std::vector<float> & confs) {
        const int n = std::min({ (int) confs.size(), n_max, r.cap });
        if (!warm()) {
            int L = 0;
            for (int i = 0; i < n; ++i) {
                const auto nxt = next(r, confs[i]);
                if (nxt == NEXT_STOP) {
                    break;
                }
                L++;
                if (nxt == NEXT_LAST) {
                    break;
                }
            }
            return L;
        }

        int    best_L = 0;
        double best_J = 1.0 - r.rate * cost_lcb(r.K, 0, r.sum_ctx_k);
        double p_all  = 1.0;
        double sum_p  = 0.0;
        for (int L = 1; L <= n; ++L) {
            const double a = acc_ucb(confs[L - 1], L - 1, r.temp);
            p_all *= a;
            sum_p += p_all;
            const double J = (1.0 + sum_p) - r.rate * cost_lcb(r.K, L, r.sum_ctx_k);
            if (J > best_J) {
                best_J = J;
                best_L = L;
            }
        }
        return best_L;
    }

    // joint block selection for K > 1 parallel drafters sharing one verify batch: picks one L in 0..n_max
    // maximizing aggregate Dinkelbach renewal reward sum_i E[tokens_i(L)] - R_K * T_K_lcb(L)
    int choose_block_joint(std::vector<draft_run> & runs, const std::vector<std::vector<float>> & confs) {
        const int K = (int) runs.size();
        if (K <= 0) {
            return 0;
        }
        if (K == 1) {
            return choose_block(runs[0], confs[0]);
        }

        int n = std::min(n_max, runs[0].cap);
        for (int i = 0; i < K; ++i) {
            n = std::min(n, (int) confs[i].size());
        }
        if (n <= 0) {
            return 0;
        }

        if (!warm()) {
            int sum_L = 0;
            for (int i = 0; i < K; ++i) {
                int L_i = 0;
                for (int k = 0; k < n; ++k) {
                    const double a = acc_mean(confs[i][k], runs[i].n_keep, runs[i].temp);
                    if (runs[i].p_all * a < p_warm) {
                        break;
                    }
                    runs[i].p_all *= a;
                    runs[i].sum   += runs[i].p_all;
                    runs[i].n_keep++;
                    L_i++;
                }
                sum_L += L_i;
            }
            return std::min(n, (sum_L + K / 2) / K);
        }

        const double sum_ctx_k = runs[0].sum_ctx_k;
        const double rate      = runs[0].rate;

        std::vector<double> p_all(K, 1.0);
        std::vector<double> sum_p(K, 0.0);

        int    best_L = 0;
        double best_J = (double) K - rate * cost_lcb(K, 0, sum_ctx_k);
        for (int L = 1; L <= n; ++L) {
            double total_tok = (double) K;
            for (int i = 0; i < K; ++i) {
                const double a = acc_ucb(confs[i][L - 1], L - 1, runs[i].temp);
                p_all[i] *= a;
                sum_p[i] += p_all[i];
                total_tok += sum_p[i];
            }
            const double J = total_tok - rate * cost_lcb(K, L, sum_ctx_k);
            if (J > best_J) {
                best_J = J;
                best_L = L;
            }
        }
        return best_L;
    }

    void submitted(int s, const std::vector<float> & conf, int L) {
        if (s < 0 || s >= (int) seqs.size()) {
            return;
        }
        L = std::clamp(L, 0, (int) conf.size());
        seqs[s].conf.assign(conf.begin(), conf.begin() + L);
    }

    //
    // persistence (spec-adaptive-state 2)
    //

    bool load_state() {
        if (state_path.empty()) {
            return false;
        }
        std::ifstream in(state_path);
        if (!in) {
            return false;
        }
        std::string line;
        if (!std::getline(in, line) || line != "spec-adaptive-state 2") {
            return false;
        }
        if (!std::getline(in, line) || line.rfind("fp ", 0) != 0) {
            return false;
        }
        const std::string file_fp = line.substr(3);
        if (!fingerprint.empty() && file_fp != fingerprint) {
            return false;
        }

        int32_t f_n_max = 0;
        int64_t f_lat_n_steps = 0, f_lat_n_batch = 0, f_n_acc = 0;
        double  f_lat_rel_var = 0.0225, f_ewma_seq_tok = 0.0, f_ewma_seq_L = 0.0, f_ewma_seq_w = 0.0;
        if (!(in >> f_n_max >> f_lat_n_steps >> f_lat_n_batch >> f_n_acc
                 >> f_lat_rel_var >> f_ewma_seq_tok >> f_ewma_seq_L >> f_ewma_seq_w)) {
            return false;
        }
        if (f_n_max != n_max || f_lat_n_steps < 0 || f_lat_n_batch < 0 || f_n_acc < 0 ||
                !std::isfinite(f_lat_rel_var) || f_lat_rel_var <= 0.0 ||
                !std::isfinite(f_ewma_seq_tok) || f_ewma_seq_tok < 0.0 ||
                !std::isfinite(f_ewma_seq_L)   || f_ewma_seq_L   < 0.0 ||
                !std::isfinite(f_ewma_seq_w)   || f_ewma_seq_w   < 0.0) {
            return false;
        }

        std::array<double, NA> f_acc_w;
        double f_acc_P[NA][NA];
        for (int i = 0; i < NA; ++i) {
            if (!(in >> f_acc_w[i]) || !std::isfinite(f_acc_w[i])) { return false; }
        }
        for (int i = 0; i < NA; ++i) {
            for (int j = 0; j < NA; ++j) {
                if (!(in >> f_acc_P[i][j]) || !std::isfinite(f_acc_P[i][j])) { return false; }
            }
        }

        std::array<double, NG> f_lat_w;
        double f_lat_P[NG][NG];
        for (int i = 0; i < NG; ++i) {
            if (!(in >> f_lat_w[i]) || !std::isfinite(f_lat_w[i])) { return false; }
            f_lat_w[i] = std::clamp(f_lat_w[i], lat_w_lo[i], lat_w_hi[i]);
        }
        for (int i = 0; i < NG; ++i) {
            for (int j = 0; j < NG; ++j) {
                if (!(in >> f_lat_P[i][j]) || !std::isfinite(f_lat_P[i][j])) { return false; }
            }
        }

        int f_nk = 0;
        if (!(in >> f_nk) || f_nk < 0 || f_nk > 1024) {
            return false;
        }
        std::map<int, k_model> f_lat_k;
        for (int idx = 0; idx < f_nk; ++idx) {
            std::string tag;
            int f_k = 0;
            k_model km;
            if (!(in >> tag >> f_k >> km.n_steps >> km.ewma_tok >> km.ewma_time
                     >> km.ewma_tpred >> km.ewma_L >> km.ewma_w)) {
                return false;
            }
            if (tag != "k" || f_k < 1 || km.n_steps < 0 ||
                    !std::isfinite(km.ewma_tok)   || km.ewma_tok   < 0.0 ||
                    !std::isfinite(km.ewma_time)  || km.ewma_time  < 0.0 ||
                    !std::isfinite(km.ewma_tpred) || km.ewma_tpred < 0.0 ||
                    !std::isfinite(km.ewma_L)     || km.ewma_L     < 0.0 ||
                    !std::isfinite(km.ewma_w)     || km.ewma_w     < 0.0) {
                return false;
            }
            km.res_m.assign(n_max + 1, 0.0);
            km.res_prec.assign(n_max + 1, 0.0);
            for (int i = 0; i <= n_max; ++i) {
                if (!(in >> km.res_m[i] >> km.res_prec[i]) ||
                        !std::isfinite(km.res_m[i]) || !std::isfinite(km.res_prec[i]) ||
                        km.res_prec[i] < 0.0) {
                    return false;
                }
            }
            f_lat_k[f_k] = std::move(km);
        }

        lat_n_steps       = f_lat_n_steps;
        lat_n_batch_steps = f_lat_n_batch;
        n_acc_obs         = f_n_acc;
        lat_rel_var       = std::clamp(f_lat_rel_var, 1e-4, 0.25);
        ewma_seq_tok      = f_ewma_seq_tok;
        ewma_seq_L        = f_ewma_seq_L;
        ewma_seq_w        = f_ewma_seq_w;
        acc_w             = f_acc_w;
        std::memcpy(acc_P, f_acc_P, sizeof(acc_P));
        lat_w             = f_lat_w;
        std::memcpy(lat_P, f_lat_P, sizeof(lat_P));
        lat_k             = std::move(f_lat_k);
        was_warm          = warm();
        dirty             = false;
        steps_since_save  = 0;
        return true;
    }

    bool save_state() {
        if (state_path.empty() || !dirty) {
            return false;
        }
        const std::string tmp = state_path + ".tmp";
        {
            std::ofstream out(tmp);
            if (!out) {
                if (!warned_io) {
                    std::fprintf(stderr, "spec adaptive: cannot write %s (%s)\n", tmp.c_str(), std::strerror(errno));
                    warned_io = true;
                }
                return false;
            }
            out.precision(10);
            out << "spec-adaptive-state 2\n";
            out << "fp " << fingerprint << "\n";
            out << n_max << " " << lat_n_steps << " " << lat_n_batch_steps << " " << n_acc_obs << " "
                << lat_rel_var << " " << ewma_seq_tok << " " << ewma_seq_L << " " << ewma_seq_w << "\n";
            for (int i = 0; i < NA; ++i) {
                out << (i ? " " : "") << acc_w[i];
            }
            out << "\n";
            for (int i = 0; i < NA; ++i) {
                for (int j = 0; j < NA; ++j) {
                    out << (j ? " " : "") << acc_P[i][j];
                }
                out << "\n";
            }
            for (int i = 0; i < NG; ++i) {
                out << (i ? " " : "") << lat_w[i];
            }
            out << "\n";
            for (int i = 0; i < NG; ++i) {
                for (int j = 0; j < NG; ++j) {
                    out << (j ? " " : "") << lat_P[i][j];
                }
                out << "\n";
            }

            int n_k = 0;
            for (const auto & kv : lat_k) {
                if (kv.second.n_steps > 0) {
                    n_k++;
                }
            }
            out << n_k << "\n";
            for (const auto & kv : lat_k) {
                const auto & km = kv.second;
                if (km.n_steps <= 0) {
                    continue;
                }
                out << "k " << kv.first << " " << km.n_steps << " "
                    << km.ewma_tok << " " << km.ewma_time << " " << km.ewma_tpred << " "
                    << km.ewma_L << " " << km.ewma_w << "\n";
                for (int i = 0; i <= n_max; ++i) {
                    const double rm = i < (int) km.res_m.size()    ? km.res_m[i]    : 0.0;
                    const double rp = i < (int) km.res_prec.size() ? km.res_prec[i] : 0.0;
                    out << rm << " " << rp << "\n";
                }
            }

            out.flush();
            if (!out) {
                return false;
            }
        }
        if (std::rename(tmp.c_str(), state_path.c_str()) != 0) {
            if (!warned_io) {
                std::fprintf(stderr, "spec adaptive: failed to rename %s -> %s (%s)\n",
                             tmp.c_str(), state_path.c_str(), std::strerror(errno));
                warned_io = true;
            }
            return false;
        }
        dirty = false;
        steps_since_save = 0;
        return true;
    }

    //
    // reporting
    //

    bool just_warmed() {
        if (!was_warm && warm()) {
            was_warm = true;
            return true;
        }
        return false;
    }

    bool should_log() const {
        return log_every > 0 && st_steps >= log_every;
    }

    std::string summary() {
        char buf[768];
        const double ts = st_steps > 0 ? (double) st_tokens / st_steps : 0.0;
        const double ms = st_steps > 0 ? 1e3 * st_time / st_steps : 0.0;
        int n = std::snprintf(buf, sizeof(buf),
                "adaptive draft: %lld steps, %.2f tokens/step, %.0f ms/step (%.2f t/s), drafted %.2f/step, %s",
                (long long) st_steps, ts, ms, st_time > 0.0 ? st_tokens / st_time : 0.0,
                st_steps > 0 ? (double) st_draft / st_steps : 0.0, warm() ? "learned" : "warming up");
        if (lat_n_steps >= 2 && n > 0 && n < (int) sizeof(buf)) {
            const int    K     = std::max(1, last_K);
            const double ctx_k = std::max(0.0, last_sum_ctx_k);
            n += std::snprintf(buf + n, sizeof(buf) - n,
                    ", model %.0f ms + %.0f ms/tok + %.0f ms/seq + %.1f ms/ktok, K=%d ctx=%.1fk R*=%.2f t/s, T(L) =",
                    1e3 * lat_w[0], 1e3 * lat_w[1], 1e3 * lat_w[2], 1e3 * lat_w[3],
                    K, ctx_k, current_rate(K, ctx_k));
            for (int L = 0; L <= n_max && n > 0 && n < (int) sizeof(buf); ++L) {
                n += std::snprintf(buf + n, sizeof(buf) - n, " %.0f", 1e3 * cost_mean(K, L, ctx_k));
            }
        }
        if (n > 0 && n < (int) sizeof(buf)) {
            std::snprintf(buf + n, sizeof(buf) - n, ", acc(0.5/0.7/0.9)=%.2f/%.2f/%.2f",
                    acc_mean(0.5, 0, 0.0), acc_mean(0.7, 0, 0.0), acc_mean(0.9, 0, 0.0));
        }
        st_steps = st_tokens = st_draft = 0;
        st_time  = 0.0;
        return buf;
    }
};
