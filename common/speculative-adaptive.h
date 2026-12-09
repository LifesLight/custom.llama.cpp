#pragma once

// adaptive draft length for the drafters that score each draft token (MTP, DSpark)
//
// Bayesian Renewal-Reward Optimal Stopping controller:
//  - Acceptance model: online Bayesian logistic regression (Laplace/EKF-RLS) over
//    [1, logit(c), max(0, logit(c)), log1p(pos), temp], giving high resolution near c -> 1,
//    position-dependent decay, temperature sensitivity, and principled UCB uncertainty.
//  - Latency model: outlier-robust (Huber-weighted) online Bayesian linear regression over
//    [1, L, ctx_k, L * ctx_k] plus decaying per-length residuals (so unvisited lengths regain
//    uncertainty and stale residuals fade back to 0 instead of trapping L at 0..1).
//  - Decision rule (Dinkelbach's theorem): maximizes long-run throughput R* = E[tokens] / E[time]
//    by keeping token k+1 iff P_{k+1} > R* * (T_lcb(k+1) - T_lcb(k)) (sequentially for MTP, or
//    globally over L in 0..n_max for DSpark's parallel block).
//  - Exact speculative sampling: decisions depend only on pre-sampling confidences (or argmax
//    token probability), position, temperature, and context length, never on the sampled token.
//  - Persistent state: sufficient statistics are saved atomically to disk and restored on startup
//    when the model+draft fingerprint matches.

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
#include <sstream>
#include <string>
#include <vector>

struct common_spec_adaptive {
    static constexpr int NA = 5; // [1, logit(c), max(0, logit(c)), log1p(pos), temp]
    static constexpr int NL = 2; // [1, L]

    // parameters
    int32_t n_max      = 0;     // longest draft
    double  p_warm     = 0.45;  // warmup: draft while joint acceptance >= p_warm
    int32_t n_warmup   = 16;    // steps measured before learned rule is used
    double  beta_lat   = 1.0;   // LCB exploration weight on latency uncertainty
    double  beta_acc   = 0.5;   // UCB exploration weight on acceptance uncertainty
    double  max_step   = 60.0;  // longer steps (s) are ignored
    int32_t log_every  = 128;   // steps between summaries, 0 = none
    int32_t save_every = 128;   // steps between periodic disk saves, 0 = only on exit

    std::string state_path;     // empty = disabled
    std::string fingerprint;    // model+draft+n_max identifier

    // acceptance Bayesian logistic regression state
    std::array<double, NA> acc_w = { 0.0, 1.0, 0.0, -0.1, 0.0 };
    double acc_P[NA][NA] = {};
    int64_t n_acc_obs = 0;

    // latency Bayesian linear regression state (per batch concurrency K; K=1 is persisted to disk)
    struct lat_model {
        std::array<double, NL> lat_w = { 0.0, 0.0 };
        double lat_P[NL][NL] = {};
        double lat_var = 1e-4;
        std::vector<double> res_m;
        std::vector<double> res_prec;
        int64_t n_steps = 0;

        // fast-adapting throughput R* (tok/s) for current context/regime
        double ewma_tok  = 0.0;
        double ewma_time = 0.0;
        bool   was_warm  = false;

        void reset_priors(int n_max) {
            lat_w = { 0.0, 0.0 };
            for (int i = 0; i < NL; ++i) {
                for (int j = 0; j < NL; ++j) {
                    lat_P[i][j] = 0.0;
                }
            }
            lat_P[0][0] = 10.0;
            lat_P[1][1] = 1.0;
            lat_var = 1e-4;

            res_m.assign(n_max + 1, 0.0);
            res_prec.assign(n_max + 1, 0.0);
            n_steps   = 0;
            ewma_tok  = 0.0;
            ewma_time = 0.0;
            was_warm  = false;
        }

        double res_prior_prec() const {
            return 4.0 / std::max(lat_var, 1e-5);
        }

        double cost_linear(int L, double /*ctx_k*/) const {
            return std::max(1e-3, lat_w[0]) + std::max(0.0, lat_w[1]) * (double) L;
        }

        double cost_mean(int L, double ctx_k) const {
            if (n_steps < 2) {
                return 1.0;
            }
            double t = cost_linear(L, ctx_k);
            if (L >= 0 && L < (int) res_m.size() && res_prec[L] > 0.0) {
                t += res_m[L] * (res_prec[L] / (res_prec[L] + res_prior_prec()));
            }
            return std::max(t, 1e-4);
        }

        double cost_std(int L, double /*ctx_k*/) const {
            const std::array<double, NL> phi = { 1.0, (double) L };
            double v = 0.0;
            for (int i = 0; i < NL; ++i) {
                double s = 0.0;
                for (int j = 0; j < NL; ++j) {
                    s += lat_P[i][j] * phi[j];
                }
                v += phi[i] * s;
            }
            double r_var = 0.0;
            if (L >= 0 && L < (int) res_prec.size()) {
                r_var = 1.0 / (res_prior_prec() + res_prec[L]);
            }
            return std::sqrt(std::max(0.0, v + r_var));
        }

        double cost_lcb(int L, double ctx_k) const {
            if (n_steps < 2) {
                return 1.0;
            }
            return std::max(1e-4, cost_mean(L, ctx_k) - 1.0 * cost_std(L, ctx_k));
        }

        double cost_lcb_beta(int L, double ctx_k, double beta_lat) const {
            if (n_steps < 2) {
                return 1.0;
            }
            return std::max(1e-4, cost_mean(L, ctx_k) - beta_lat * cost_std(L, ctx_k));
        }

        bool warm(int32_t n_warmup) const {
            return n_steps >= n_warmup;
        }

        double current_rate(double ctx_k, int32_t n_max, int k_seq = 1) const {
            const double lo = 0.5 / cost_mean(0, ctx_k);
            const double hi = (double) std::max(1, k_seq) * (1.0 + n_max) / cost_mean(n_max, ctx_k);
            if (ewma_time <= 1e-6) {
                return std::clamp((double) std::max(1, k_seq) / cost_mean(0, ctx_k), lo, std::max(lo, hi));
            }
            return std::clamp(ewma_tok / ewma_time, lo, std::max(lo, hi));
        }

        void observe_step(int L, double ctx_k, double t, int32_t n_max, int32_t n_warmup, double max_step) {
            if (L < 0 || L > n_max || t <= 0.0 || t >= max_step) {
                return;
            }
            const double t_hat = (n_steps >= 4) ? cost_mean(L, ctx_k) : t;
            if (n_steps >= n_warmup && t > 4.0 * std::max(t_hat, 1e-3)) {
                return;
            }

            const double err = t - t_hat;
            const double sigma = std::sqrt(std::max(lat_var, 1e-6));
            double w_huber = 1.0;
            if (n_steps >= 8 && std::fabs(err) > 2.5 * sigma) {
                w_huber = (2.5 * sigma) / std::fabs(err);
            }

            const double base_var = std::max(lat_var, 1e-5);
            const double var_obs  = base_var / std::max(w_huber, 1e-3);

            const std::array<double, NL> phi = { 1.0, (double) L };
            const double pred_lin = cost_linear(L, ctx_k);
            const double r_lin = t - pred_lin;

            double Pphi[NL] = {};
            double q = 0.0;
            for (int i = 0; i < NL; ++i) {
                double s = 0.0;
                for (int j = 0; j < NL; ++j) {
                    s += lat_P[i][j] * phi[j];
                }
                Pphi[i] = s;
                q += phi[i] * s;
            }
            const double denom = var_obs + std::max(0.0, q);
            double K[NL] = {};
            for (int i = 0; i < NL; ++i) {
                K[i] = Pphi[i] / denom;
                lat_w[i] += K[i] * r_lin;
            }
            for (int i = 0; i < NL; ++i) {
                for (int j = i; j < NL; ++j) {
                    const double v = lat_P[i][j] - K[i] * Pphi[j];
                    lat_P[i][j] = v;
                    lat_P[j][i] = v;
                }
            }
            static constexpr double lat_prior_diag[NL] = { 10.0, 1.0 };
            for (int i = 0; i < NL; ++i) {
                lat_P[i][i] = std::min(lat_prior_diag[i], std::max(lat_P[i][i], 1e-7) + 1e-7);
            }

            if (n_steps >= 4) {
                const double clipped_err = std::clamp(err, -3.0 * sigma, 3.0 * sigma);
                lat_var = 0.98 * lat_var + 0.02 * (clipped_err * clipped_err);
                lat_var = std::clamp(lat_var, 1e-6, 1.0);
            }

            // decay all per-length residual precisions so unvisited lengths regain uncertainty
            for (int j = 0; j <= n_max; ++j) {
                res_prec[j] *= 0.995;
            }
            const double r_post = t - cost_linear(L, ctx_k);
            const double w_obs  = w_huber / base_var;
            const double p_new  = res_prec[L] + w_obs;
            if (p_new > 0.0) {
                res_m[L]    = (res_prec[L] * res_m[L] + w_obs * r_post) / p_new;
                res_prec[L] = std::min(p_new, 200.0 / base_var);
            }

            n_steps++;
        }

        void observe_ewma(double tokens, double t, int L, double ctx_k, int32_t n_warmup) {
            const double t_clip = warm(n_warmup) ? std::min(t, 4.0 * cost_mean(L, ctx_k)) : t;
            ewma_tok  = 0.95 * ewma_tok  + tokens;
            ewma_time = 0.95 * ewma_time + t_clip;
        }
    };

    lat_model lat_solo;
    std::map<int, lat_model> lat_batch; // in-memory latency models for K > 1 concurrent drafting sequences

    // per-sequence step state
    struct seq_state {
        bool     valid    = false;
        int64_t  t0       = 0;
        int64_t  pos0     = 0;
        float    temp     = 0.0f;
        int      n_joint  = 1;
        uint64_t joint_id = 0;
        std::vector<float> conf;
    };
    std::vector<seq_state> seqs;
    uint64_t next_joint_id = 1;

    std::mt19937 rng { 0x5eed };

    // reporting & persistence tracking
    int64_t st_steps  = 0;
    int64_t st_tokens = 0;
    int64_t st_draft  = 0;
    double  st_time   = 0.0;
    bool    was_warm  = false;
    bool    dirty     = false;
    bool    warned_io = false;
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

        lat_solo.reset_priors(n_max);
        lat_batch.clear();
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
    // latency model (delegated to lat_solo for K=1)
    //

    double cost_mean(int L, double ctx_k) const {
        return lat_solo.cost_mean(L, ctx_k);
    }

    double cost_lcb(int L, double ctx_k) const {
        return lat_solo.cost_lcb_beta(L, ctx_k, beta_lat);
    }

    void observe_step(int L, double ctx_k, double t) {
        const int64_t prev = lat_solo.n_steps;
        lat_solo.observe_step(L, ctx_k, t, n_max, n_warmup, max_step);
        if (lat_solo.n_steps != prev) {
            dirty = true;
        }
    }

    bool warm() const {
        return lat_solo.warm(n_warmup);
    }

    double current_rate(double ctx_k) const {
        return lat_solo.current_rate(ctx_k, n_max, 1);
    }

    //
    // drafting
    //

    void reset(int s) {
        if (s >= 0 && s < (int) seqs.size()) {
            seqs[s].valid = false;
        }
    }

    struct draft_run {
        double p_all  = 1.0;
        double sum    = 0.0;
        double rate   = 1.0;
        double ctx_k  = 0.0;
        double temp   = 0.0;
        int    n_keep = 0;
        int    cap    = 1 << 30;
    };

    draft_run start(int s, int64_t pos0, float temp, int64_t t_us) {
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
                if (q.n_joint == 1) {
                    observe_step(L, q_ctxk, t);
                    lat_solo.observe_ewma((double) tokens, t, L, q_ctxk, n_warmup);

                    st_steps++;
                    st_tokens += tokens;
                    st_draft  += L;
                    st_time   += t;

                    if (save_every > 0 && ++steps_since_save >= save_every && dirty) {
                        save_state();
                    }
                }
            }
        }

        const double ctx_k = std::max(0.0, (double) pos0) / 1024.0;
        r.ctx_k = ctx_k;
        r.temp  = std::clamp((double) temp, 0.0, 2.0);
        r.rate  = current_rate(ctx_k);

        if (!warm() && n_max > 0) {
            std::uniform_real_distribution<double> u(0.0, 1.0);
            if (u(rng) < 0.30) {
                r.cap = std::uniform_int_distribution<int>(0, n_max)(rng);
            }
        }

        q.valid    = true;
        q.t0       = t_us;
        q.pos0     = pos0;
        q.temp     = temp;
        q.n_joint  = 1;
        q.joint_id = 0;
        q.conf.clear();
        return r;
    }

    // start a joint round for K >= 1 drafting sequences; K == 1 delegates to start(), while K > 1 keeps
    // K=1 persisted latency state untouched and updates an in-memory per-K latency model once per round
    std::vector<draft_run> start_batch(
            const std::vector<int>     & active_seqs,
            const std::vector<int64_t> & pos0s,
            const std::vector<float>   & temps,
            int64_t                      t_us) {
        const int K = (int) active_seqs.size();
        if (K == 1) {
            return { start(active_seqs[0], pos0s[0], temps[0], t_us) };
        }

        std::vector<draft_run> runs(K);
        if (K == 0) {
            return runs;
        }

        struct joint_obs {
            int    n_joint  = 0;
            int    L        = 0;
            int    count    = 0;
            double sum_tok  = 0.0;
            double sum_ctxk = 0.0;
            double t        = 0.0;
        };
        std::map<uint64_t, joint_obs> groups;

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
                    const int A = (int) tokens - 1;
                    for (int j = 0; j < A; ++j) {
                        observe_acc(q.conf[j], j, q.temp, true);
                    }
                    if (A < L) {
                        observe_acc(q.conf[A], A, q.temp, false);
                    }
                    if (q.n_joint == 1) {
                        observe_step(L, q_ctxk, t);
                        lat_solo.observe_ewma((double) tokens, t, L, q_ctxk, n_warmup);
                    } else if (q.joint_id > 0) {
                        auto & g = groups[q.joint_id];
                        g.n_joint   = q.n_joint;
                        g.L         = L;
                        g.count    += 1;
                        g.sum_tok  += (double) tokens;
                        g.sum_ctxk += q_ctxk;
                        g.t         = t;
                    }
                }
            }
        }

        for (const auto & kv : groups) {
            const auto & g = kv.second;
            if (g.count == g.n_joint && g.n_joint > 1) {
                auto & lm = lat_batch[g.n_joint];
                if (lm.res_m.empty()) {
                    lm.reset_priors(n_max);
                }
                const double avg_ctxk = g.sum_ctxk / g.count;
                lm.observe_step(g.L, avg_ctxk, g.t, n_max, n_warmup, max_step);
                lm.observe_ewma(g.sum_tok, g.t, g.L, avg_ctxk, n_warmup);
            }
        }

        auto & lm_cur = lat_batch[K];
        if (lm_cur.res_m.empty()) {
            lm_cur.reset_priors(n_max);
        }

        int shared_cap = 1 << 30;
        if (!lm_cur.warm(n_warmup) && n_max > 0) {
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
            const double ctx_k = std::max(0.0, (double) pos0s[i]) / 1024.0;
            runs[i].ctx_k = ctx_k;
            runs[i].temp  = std::clamp((double) temps[i], 0.0, 2.0);
            runs[i].rate  = lm_cur.current_rate(ctx_k, n_max, K);
            runs[i].cap   = shared_cap;

            auto & q   = seqs[s];
            q.valid    = true;
            q.t0       = t_us;
            q.pos0     = pos0s[i];
            q.temp     = temps[i];
            q.n_joint  = K;
            q.joint_id = jid;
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
        const double dt = std::max(0.0, cost_lcb(r.n_keep + 1, r.ctx_k) - cost_lcb(r.n_keep, r.ctx_k));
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

        auto it = lat_batch.find(K);
        if (it == lat_batch.end() || !it->second.warm(n_warmup)) {
            for (int i = 0; i < K; ++i) {
                const double a = acc_mean(confs[i], runs[i].n_keep, runs[i].temp);
                p_next[i] = runs[i].p_all * a;
                sum_p += p_next[i];
            }
            if (sum_p / K < p_warm) {
                return NEXT_STOP;
            }
        } else {
            const auto & lm = it->second;
            double avg_ctxk = 0.0;
            for (int i = 0; i < K; ++i) {
                avg_ctxk += runs[i].ctx_k;
            }
            avg_ctxk /= K;
            const double rate = lm.current_rate(avg_ctxk, n_max, K);
            const double dt = std::max(0.0, lm.cost_lcb_beta(n_keep + 1, avg_ctxk, beta_lat) - lm.cost_lcb_beta(n_keep, avg_ctxk, beta_lat));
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
        const int n = std::min((int) confs.size(), n_max);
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
        double best_J = 1.0 - r.rate * cost_lcb(0, r.ctx_k);
        double p_all  = 1.0;
        double sum_p  = 0.0;
        for (int L = 1; L <= n; ++L) {
            const double a = acc_ucb(confs[L - 1], L - 1, r.temp);
            p_all *= a;
            sum_p += p_all;
            const double J = (1.0 + sum_p) - r.rate * cost_lcb(L, r.ctx_k);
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

        auto it = lat_batch.find(K);
        if (it == lat_batch.end() || !it->second.warm(n_warmup)) {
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

        const auto & lm = it->second;
        double avg_ctxk = 0.0;
        for (int i = 0; i < K; ++i) {
            avg_ctxk += runs[i].ctx_k;
        }
        avg_ctxk /= K;
        const double rate = lm.current_rate(avg_ctxk, n_max, K);

        std::vector<double> p_all(K, 1.0);
        std::vector<double> sum_p(K, 0.0);

        int    best_L = 0;
        double best_J = (double) K - rate * lm.cost_lcb_beta(0, avg_ctxk, beta_lat);
        for (int L = 1; L <= n; ++L) {
            double total_tok = (double) K;
            for (int i = 0; i < K; ++i) {
                const double a = acc_ucb(confs[i][L - 1], L - 1, runs[i].temp);
                p_all[i] *= a;
                sum_p[i] += p_all[i];
                total_tok += sum_p[i];
            }
            const double J = total_tok - rate * lm.cost_lcb_beta(L, avg_ctxk, beta_lat);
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
    // persistence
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
        if (!std::getline(in, line) || line != "spec-adaptive-state 1") {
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
        int64_t f_n_steps = 0, f_n_acc = 0;
        double f_ewma_tok = 0.0, f_ewma_time = 0.0, f_lat_var = 1e-4;
        if (!(in >> f_n_max >> f_n_steps >> f_n_acc >> f_ewma_tok >> f_ewma_time >> f_lat_var)) {
            return false;
        }
        if (f_n_max != n_max || f_n_steps < 0 || f_n_acc < 0 || !std::isfinite(f_lat_var) || f_lat_var <= 0.0) {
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

        std::array<double, NL> f_lat_w;
        double f_lat_P[NL][NL];
        for (int i = 0; i < NL; ++i) {
            if (!(in >> f_lat_w[i]) || !std::isfinite(f_lat_w[i])) { return false; }
        }
        for (int i = 0; i < NL; ++i) {
            for (int j = 0; j < NL; ++j) {
                if (!(in >> f_lat_P[i][j]) || !std::isfinite(f_lat_P[i][j])) { return false; }
            }
        }

        std::vector<double> f_res_m(n_max + 1, 0.0);
        std::vector<double> f_res_prec(n_max + 1, 0.0);
        for (int i = 0; i <= n_max; ++i) {
            if (!(in >> f_res_m[i] >> f_res_prec[i]) || !std::isfinite(f_res_m[i]) || !std::isfinite(f_res_prec[i])) {
                return false;
            }
        }

        lat_solo.n_steps   = f_n_steps;
        n_acc_obs          = f_n_acc;
        lat_solo.ewma_tok  = std::isfinite(f_ewma_tok)  ? f_ewma_tok  : 0.0;
        lat_solo.ewma_time = std::isfinite(f_ewma_time) ? f_ewma_time : 0.0;
        lat_solo.lat_var   = std::clamp(f_lat_var, 1e-6, 1.0);
        acc_w              = f_acc_w;
        std::memcpy(acc_P, f_acc_P, sizeof(acc_P));
        lat_solo.lat_w     = f_lat_w;
        std::memcpy(lat_solo.lat_P, f_lat_P, sizeof(lat_solo.lat_P));
        lat_solo.res_m     = std::move(f_res_m);
        lat_solo.res_prec  = std::move(f_res_prec);
        lat_solo.was_warm  = warm();
        dirty              = false;
        steps_since_save   = 0;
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
            out << "spec-adaptive-state 1\n";
            out << "fp " << fingerprint << "\n";
            out << n_max << " " << lat_solo.n_steps << " " << n_acc_obs << " "
                << lat_solo.ewma_tok << " " << lat_solo.ewma_time << " " << lat_solo.lat_var << "\n";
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
            for (int i = 0; i < NL; ++i) {
                out << (i ? " " : "") << lat_solo.lat_w[i];
            }
            out << "\n";
            for (int i = 0; i < NL; ++i) {
                for (int j = 0; j < NL; ++j) {
                    out << (j ? " " : "") << lat_solo.lat_P[i][j];
                }
                out << "\n";
            }
            for (int i = 0; i <= n_max; ++i) {
                out << lat_solo.res_m[i] << " " << lat_solo.res_prec[i] << "\n";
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
        if (!lat_solo.was_warm && warm()) {
            lat_solo.was_warm = true;
            return true;
        }
        return false;
    }

    bool should_log() const {
        return log_every > 0 && st_steps >= log_every;
    }

    std::string summary() {
        char buf[640];
        const double ts = st_steps > 0 ? (double) st_tokens / st_steps : 0.0;
        const double ms = st_steps > 0 ? 1e3 * st_time / st_steps : 0.0;
        int n = std::snprintf(buf, sizeof(buf),
                "adaptive draft: %lld steps, %.2f tokens/step, %.0f ms/step (%.2f t/s), drafted %.2f/step, %s",
                (long long) st_steps, ts, ms, st_time > 0.0 ? st_tokens / st_time : 0.0,
                st_steps > 0 ? (double) st_draft / st_steps : 0.0, warm() ? "learned" : "warming up");
        if (lat_solo.n_steps >= 2 && n > 0 && n < (int) sizeof(buf)) {
            const double ctx_k = seqs.empty() ? 0.0 : std::max(0.0, (double) seqs[0].pos0) / 1024.0;
            n += std::snprintf(buf + n, sizeof(buf) - n, ", R*=%.2f t/s, step %.0f ms + %.0f ms/tok, T(L) =",
                    current_rate(ctx_k), 1e3 * lat_solo.lat_w[0], 1e3 * lat_solo.lat_w[1]);
            for (int L = 0; L <= n_max && n > 0 && n < (int) sizeof(buf); ++L) {
                n += std::snprintf(buf + n, sizeof(buf) - n, " %.0f", 1e3 * cost_mean(L, ctx_k));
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
