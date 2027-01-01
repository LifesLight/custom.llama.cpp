#include "server-prefill-calibrate.h"
#include "server-common.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>
#include <random>
#include <set>

using curve_points = std::vector<std::array<int64_t, 2>>;

static const int32_t CELLS_ROWS = 12288;  // the passes of the long prompt
static const int32_t CELLS_MAX  = 131072; // its length, less if it takes more than CELLS_MINUTES
static const double  CELLS_MINUTES = 10.0;
static const int     DEC_CHATS  = 4;      // each with half of its passes beside a full GPU tier, half without
static const int     DEC_ROUNDS = 5;      // the passes of a size in such a half, 2 of the large ones
static const int32_t DEC_LARGE  = 256;
static const int32_t DEC_WARM   = 128;    // the tokens of a chat before its passes count, and then as many decode steps, for the tier to take the
                                          // experts of this chat: its choice forgets in 12 to 48 decoded tokens (LLAMA_MOE_STREAM_HALFLIFE)
static const int     DEC_STEPS  = 4;      // the decode steps between two passes: a prompt comes after an answer

static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return n == 0 ? 0.0 : n % 2 ? v[n/2] : 0.5*(v[n/2 - 1] + v[n/2]);
}

curve_points server_prefill_measure_curve(const std::function<int64_t(int64_t)> & sample, int64_t lo, int64_t hi, double step) {
    curve_points res;
    for (double rows = (double) lo; rows < (double) hi/std::sqrt(step); rows *= step) {
        res.push_back({ (int64_t) rows, 0 });
    }
    res.push_back({ hi, 0 });
    for (auto & p : res) {
        p[1] = sample(p[0]);
        if (p[1] <= 0) {
            return {};
        }
    }
    std::set<size_t> again; // (something else can slow a pass, nothing makes it faster)
    for (size_t i = 1; i + 1 < res.size(); ++i) {
        const auto & a = res[i - 1];
        const auto & b = res[i + 1];
        const double line = (double) a[1] + (double) (b[1] - a[1])*(double) (res[i][0] - a[0])/(double) (b[0] - a[0]);
        if (std::fabs((double) res[i][1]/line - 1.0) > 0.1) {
            again.insert({ i - 1, i, i + 1 });
        }
    }
    for (size_t i : again) {
        const int64_t us = sample(res[i][0]);
        if (us <= 0) {
            return {};
        }
        res[i][1] = std::min(res[i][1], us);
    }
    return res;
}

server_prefill_pass_cost server_prefill_measure_cells(int64_t rows, const curve_points & passes, int64_t n_ctx) {
    if (passes.size() < 2) {
        return {};
    }
    // up to the end of the first pass as steep as between the first two: the curves of the rows are without that part, so it only divides a time
    const auto & a = passes[0];
    const auto & b = passes[1];
    const double first = std::max(0.0, (double) (b[1] - a[1]))*(double) a[0]/(double) (b[0] - a[0]);
    curve_points res = { { 1, 0 } };
    for (const auto & p : passes) {
        res.push_back({ p[0], (int64_t) std::max(0.0, (first + (double) (p[1] - a[1]))*1000.0/(double) rows) });
    }
    res = server_prefill_curve(std::move(res)).knots;
    if (n_ctx > res.back()[0]) { // as steep as the upper half of the points (the last two alone: noise)
        const auto & mid  = res[res.size()/2];
        const auto   last = res.back();
        res.push_back({ n_ctx, last[1] + (last[1] - mid[1])*(n_ctx - last[0])/std::max<int64_t>(1, last[0] - mid[0]) });
    }
    return server_prefill_curve(std::move(res));
}

namespace {

struct pass_result {
    int64_t us      = -1; // the pass alone, below 0: it failed
    int64_t wait_us = 0;  // for the weights whose memory it has
    int     ahead   = 0;
};

// runs passes of one prompt after the other in sequence 0
struct pass_runner {
    llama_context * ctx;
    const std::vector<llama_token> & text;
    const server_prefill_hooks & hooks;
    size_t      at   = 0; // the next token of the text
    int32_t     held = 0; // the tokens that the prompt has
    bool        ring = false;
    common_batch batch;
    std::vector<double> reserves;
    std::vector<double> gaps;
    int64_t     reserved_us = 0; // in the last pass, by all contexts

    pass_runner(llama_context * ctx, const std::vector<llama_token> & text, const server_prefill_hooks & hooks) : ctx(ctx), text(text), hooks(hooks), batch(ctx) {
        int64_t t[3];
        ring = llama_weight_ring_us(ctx, &t[0], &t[1], &t[2]);
    }

    void new_prompt() {
        hooks.clear();
        held = 0;
    }

    int64_t switched_us() const { // taking the memory of the weights and reading them back, so far
        int64_t t[3] = { 0, 0, 0 };
        return llama_weight_ring_us(ctx, &t[0], &t[1], &t[2]) ? t[1] + t[2] : 0;
    }

    int64_t waited_us() const {
        int64_t t[3] = { 0, 0, 0 };
        return llama_weight_ring_us(ctx, &t[0], &t[1], &t[2]) ? t[0] : 0;
    }

    // the most rows of a pass of a prompt that holds so many tokens, with room for so many tensors ahead
    int32_t most_rows(int32_t n_held, int ahead) const {
        const int32_t n_batch = (int32_t) llama_n_batch(ctx);
        llama_prompt_pass_seq seq = { 0, (uint32_t) n_held, 0, (uint32_t) n_batch };
        const llama_prompt_pass pass = { &seq, 1, false, false, ring };
        llama_ubatch_query_start(ctx);
        return (int32_t) (ahead > 0 ? llama_ubatch_query_ahead(ctx, &pass, (uint32_t) n_batch, ahead) : llama_ubatch_query(ctx, &pass, (uint32_t) n_batch, 0));
    }

    // the prompt goes on with a pass of so many rows. stream: with the memory of the weights. decode: as a decode step, with an output (only that builds
    // the GPU tier, and runs the second part of a model)
    pass_result run(int32_t rows, int ahead, bool stream, bool decode = false) {
        pass_result res;
        if (at + rows > text.size()) {
            at = (at*7919 + 1) % 1000; // (the text again, cut into other passes)
        }
        if (held > 0) {
            const int64_t t = ggml_time_us();
            hooks.between(held);
            gaps.push_back((double) (ggml_time_us() - t));
        }
        batch.clear();
        for (int32_t i = 0; i < rows; ++i) {
            batch.add(text[at++], held + i, 0, decode && i + 1 == rows);
        }
        llama_batch_ext * b = batch.get();
        llama_prompt_pass_seq seq = { 0, (uint32_t) held, 0, (uint32_t) rows };
        const llama_prompt_pass pass = { &seq, 1, false, false, stream && ring };
        llama_set_prefill_ahead_max(ctx, ahead);
        const int64_t t0 = ggml_time_us();
        const int64_t s0 = switched_us();
        const uint32_t n_res = llama_n_reserves(ctx);
        if (!decode && (int32_t) llama_ubatch_prepare(ctx, &pass, (uint32_t) rows, (uint32_t) rows) < rows) {
            SRV_ERR("a pass of %d rows does not fit after %d tokens\n", rows, held);
            return res;
        }
        llama_synchronize(ctx);
        const int64_t t1 = ggml_time_us();
        const int64_t s1 = switched_us();
        if (stream && llama_n_reserves(ctx) != n_res) {
            reserves.push_back((double) (t1 - t0 - (s1 - s0)));
        }
        const int64_t w1 = waited_us();
        const int64_t r1 = hooks.reserve_us();
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b) != 0 || !hooks.decoded(batch)) {
            SRV_ERR("a pass of %d rows failed after %d tokens\n", rows, held);
            return res;
        }
        llama_synchronize(ctx);
        held += rows;
        reserved_us = hooks.reserve_us() - r1;
        res.wait_us = waited_us() - w1;
        res.us      = std::max<int64_t>(1, ggml_time_us() - t1 - res.wait_us - reserved_us - (switched_us() - s1));
        res.ahead   = stream ? llama_prefill_ahead(ctx) : 0;
        return res;
    }
};

} // namespace

bool server_prefill_calibrate(llama_context * ctx, const std::vector<llama_token> & text, const server_prefill_model & model, const server_prefill_hooks & hooks,
        server_prefill_times & times) {
    const int32_t n_batch  = (int32_t) llama_n_batch(ctx);
    const int32_t cpu_rows = (int32_t) llama_cpu_batch_max(ctx);
    const int32_t residual = (int32_t) llama_prefill_experts_min(ctx);
    if ((int64_t) text.size() < 2*n_batch) {
        SRV_ERR("the text has %zu tokens, too few\n", text.size());
        return false;
    }
    const int64_t t_start = ggml_time_us();
    const auto minutes = [&]() { return (ggml_time_us() - t_start)/60e6; };
    pass_runner r(ctx, text, hooks);
    times = {};

    // (before all that takes long)
    for (int i = 0; llama_moe_hot_enabled(ctx) && i < 20 && (i == 0 || llama_moe_hot_bytes(ctx) == 0); ++i) {
        if (r.run(1, 0, false, true).us < 0) {
            return false;
        }
    }
    if (llama_moe_hot_enabled(ctx) && llama_moe_hot_bytes(ctx) == 0) {
        SRV_ERR("%s", "the GPU tier stays empty, its passes cannot be measured\n");
        return false;
    }
    if (llama_moe_hot_enabled(ctx)) {
        llama_moe_hot_share(ctx, 1.0f); // (empty again: prompts keep it, and STREAM is measured without)
    }

    // 1. STREAM by the rows, with 2, 1 and 0 tensors ahead. with the memory of the weights: then 2 have room at most sizes. (the first pass also fills
    // the caches: it is measured twice)
    curve_points stream[3];
    curve_points wait[3];
    const int32_t lo = cpu_rows + 1;
    for (int n = 2; n >= 0; --n) {
        r.new_prompt();
        int32_t hi = std::min(n_batch, r.most_rows(0, n));
        std::map<int64_t, pass_result> best;
        const auto sample = [&](int64_t rows) -> int64_t {
            r.new_prompt();
            const pass_result p = r.run((int32_t) rows, n, true);
            if (p.us < 0 || p.ahead != n) {
                return -1;
            }
            LOG_INF("calibrate: %5.1f min: STREAM, %d ahead, %5d rows: %8.3f s + %.3f s waiting for weights\n", minutes(), n, (int) rows, p.us/1e6, p.wait_us/1e6);
            auto & b = best[rows];
            b = b.us > 0 && b.us < p.us ? b : p;
            return b.us;
        };
        // (what fits with uploads ahead is estimated)
        while (hi > lo && n > 0 && sample(hi) < 0) {
            hi -= hi/16;
        }
        std::vector<std::array<int32_t, 2>> parts = { { lo, hi } };
        if (residual > lo && residual < hi) { // from there on a pass streams more: a step
            parts = { { lo, residual - 1 }, { residual, hi } };
        }
        for (const auto & [a, b] : parts) {
            if (a < b && server_prefill_measure_curve(sample, a, b, n == 2 ? 2.0 : 3.0).empty()) {
                return false;
            }
        }
        if (n == 2 && best.empty() && r.most_rows(0, n) > lo) {
            SRV_ERR("%s", "passes with room for 2 tensors ahead upload none\n");
            return false;
        }
        for (const auto & [rows, p] : best) {
            stream[n].push_back({ rows, p.us });
            wait[n].push_back({ rows, p.wait_us });
        }
    }
    if (stream[0].empty()) {
        SRV_ERR("no pass of more than %d rows fits\n", cpu_rows);
        return false;
    }

    // 2. the length of the prompt: one long prompt in large passes, all with as many tensors ahead as fit at its end
    {
        const int32_t rows = std::min(CELLS_ROWS, n_batch);
        const int32_t end  = std::min<int32_t>((int32_t) llama_n_ctx_seq(ctx), CELLS_MAX)/rows*rows;
        int n = 2;
        while (n > 0 && r.most_rows(std::min(end, 5*rows) - rows, n) < rows) {
            --n;
        }
        curve_points points;
        r.new_prompt();
        const double t0 = minutes();
        for (int i = 0; rows > cpu_rows && r.held + rows <= end && (i < 5 || minutes() - t0 < CELLS_MINUTES) && r.most_rows(r.held, n) >= rows; ++i) {
            const pass_result p = r.run(rows, n, true);
            if (p.us < 0) {
                return false;
            }
            if (p.ahead == n) {
                points.push_back({ r.held, p.us });
            }
            LOG_INF("calibrate: %5.1f min: STREAM, %d ahead, %d rows, prompt of %6d tokens: %8.3f s\n", minutes(), p.ahead, rows, r.held, p.us/1e6);
        }
        times.cells = server_prefill_measure_cells(rows, points, llama_n_ctx_seq(ctx));
    }
    for (int n = 0; n < 3; ++n) {
        // (a number that never fits: as with fewer)
        if (stream[n].empty()) {
            times.stream[n]    = times.stream[n - 1];
            times.ring_wait[n] = times.ring_wait[n - 1];
            continue;
        }
        for (auto & p : stream[n]) {
            p[1] = std::max<int64_t>(1, p[1] - times.cells.at(p[0])*p[0]/1000);
        }
        times.stream[n]    = server_prefill_curve(stream[n]);
        times.ring_wait[n] = r.ring ? server_prefill_curve(wait[n]) : server_prefill_pass_cost();
    }
    times.reserve_us = (int64_t) median(r.reserves);
    times.gap_us     = (int64_t) median(r.gaps);

    // 3. DEC by the rows, without a GPU tier and with all of it. what a pass takes depends on the experts that its text uses and where they are: many
    // passes, each after a few decode steps as a message comes after an answer, every other one with text from elsewhere
    std::vector<int32_t> sizes;
    for (int32_t rows = 1; 2*rows <= cpu_rows; rows *= 4) {
        sizes.push_back(rows);
    }
    sizes.push_back(std::max(1, cpu_rows));
    const int n_tiers = llama_moe_hot_enabled(ctx) ? 2 : 1;
    std::vector<std::map<int32_t, std::vector<double>>> dec(n_tiers);
    std::vector<std::vector<double>> mib(n_tiers);
    std::mt19937 rng(1);
    const auto steps = [&](int least) { // single tokens until the tier has its experts
        for (int i = 0; i < least || (i < 100 && llama_moe_hot_warming(ctx)); ++i) {
            if (r.run(1, 0, false, true).us < 0) {
                return false;
            }
        }
        return true;
    };
    for (int chat = 0; chat < DEC_CHATS; ++chat) {
        r.new_prompt();
        if (r.run(std::max(1, std::min(DEC_WARM, cpu_rows)), 0, false).us < 0 || !steps(DEC_WARM)) {
            return false;
        }
        for (int half = 0; half < n_tiers; ++half) {
            const int k = n_tiers > 1 ? (chat + half) % 2 : 0;
            if (n_tiers > 1) {
                llama_moe_hot_share(ctx, (float) k);
            }
            if (!steps(DEC_WARM/4)) {
                return false;
            }
            for (int round = 0; round < DEC_ROUNDS; ++round) {
                std::shuffle(sizes.begin(), sizes.end(), rng);
                std::string all;
                for (int32_t rows : sizes) {
                    if (rows >= DEC_LARGE && round >= 2) {
                        continue;
                    }
                    if (!steps(DEC_STEPS)) {
                        return false;
                    }
                    if (round % 2) {
                        r.at = rng() % (text.size() - rows);
                    }
                    const double m = llama_moe_hot_bytes(ctx)/1048576.0;
                    const pass_result p = r.run(rows, 0, false);
                    if (p.us < 0) {
                        return false;
                    }
                    dec[k][rows].push_back((double) (p.us - times.cells.at(r.held)*rows/1000));
                    mib[k].push_back(m);
                    llama_short_workspace_release(ctx);
                    all += string_format(" %d: %.3f", rows, p.us/1e6);
                }
                LOG_INF("calibrate: %5.1f min: DEC, chat %d, tier %6.0f MiB, %s, s by rows:%s\n", minutes(), chat + 1, median(mib[k]), round % 2 ? "other text" : "same text", all.c_str());
            }
        }
    }
    if (n_tiers > 1) {
        llama_moe_hot_share(ctx, 1.0f);
    }
    for (int k = 0; k < n_tiers; ++k) {
        const int64_t m = k == 0 ? 0 : (int64_t) median(mib[k]);
        if (k > 0 && m <= times.dec.back().first) {
            continue;
        }
        curve_points points;
        for (const auto & [rows, v] : dec[k]) {
            // (more tier never takes longer)
            const int64_t us = std::max<int64_t>(1, (int64_t) median(v));
            points.push_back({ rows, k == 0 ? us : std::min(us, times.dec.back().second.at(rows)) });
        }
        times.dec.push_back({ m, server_prefill_curve(std::move(points)) });
    }

    // 4. a short pass after a large one of the same prompt: the reservations of the decode workspace with its tier. (without the memory of the
    // weights: that would come back with it)
    if (r.ring) {
        llama_weight_ring_end(ctx);
    }
    {
        std::vector<double> us;
        for (int i = 0; i < 3 && r.most_rows(0, 0) > cpu_rows; ++i) {
            r.new_prompt();
            const bool ring = r.ring;
            r.ring = false;
            const bool ok = steps(16) && r.run(lo, 2, true).us >= 0;
            const int64_t t = ggml_time_us();
            const pass_result p = ok ? r.run(4, 0, false) : pass_result();
            r.ring = ring;
            if (p.us < 0) {
                return false;
            }
            us.push_back((double) (ggml_time_us() - t - p.us) - r.gaps.back());
        }
        times.back_us = std::max<int64_t>(0, (int64_t) median(us));
        LOG_INF("calibrate: %5.1f min: between two passes %.3f s, a reservation %.3f s, back to the decode workspace %.3f s\n", minutes(), times.gap_us/1e6, times.reserve_us/1e6, times.back_us/1e6);
    }

    // 5. the memory of the weights: there and back
    if (r.ring) {
        std::vector<double> us;
        for (int i = 0; i < 5; ++i) {
            r.new_prompt();
            const int64_t s0 = r.switched_us();
            llama_prompt_pass_seq seq = { 0, 0, 0, (uint32_t) n_batch };
            const llama_prompt_pass pass = { &seq, 1, false, false, true };
            const uint32_t rows = (uint32_t) stream[0].back()[0];
            llama_ubatch_prepare(ctx, &pass, rows, rows);
            llama_weight_ring_end(ctx);
            us.push_back((double) (r.switched_us() - s0));
        }
        times.ring_us = (int64_t) median(us);
        LOG_INF("calibrate: %5.1f min: taking the memory of the weights and reading them back %.3f s\n", minutes(), times.ring_us/1e6);
    }

    // 6. the second part of a model that runs its prompts in two, against passes of its kind and rows
    if (model.two_parts) {
        std::vector<double> by[SERVER_PREFILL_PASS_KINDS];
        const int32_t most = model.tail_rows > 0 ? std::min(model.tail_rows, n_batch) : n_batch;
        for (int32_t rows : { std::max(1, cpu_rows/8), std::max(1, cpu_rows), (cpu_rows + most)/2, most }) {
            for (int i = 0; i < 2; ++i) {
                const bool stream = rows > cpu_rows;
                r.new_prompt();
                if (!steps(1) || r.run(rows, 2, stream).us < 0) {
                    return false;
                }
                const int64_t tier = (int64_t) (llama_moe_hot_bytes(ctx) >> 20);
                const int64_t t0   = ggml_time_us();
                const int64_t s0   = r.switched_us();
                const int64_t r0   = hooks.reserve_us();
                const llama_seq_id seq = 0;
                if (llama_ced_flush_deferred(ctx, &seq, 1) != 0) {
                    return false;
                }
                llama_synchronize(ctx);
                const int64_t us = ggml_time_us() - t0 - (hooks.reserve_us() - r0) - (r.switched_us() - s0);
                auto & v = by[stream ? SERVER_PREFILL_PASS_STREAM : SERVER_PREFILL_PASS_DEC];
                v.push_back((double) us/(double) std::max<int64_t>(1, (stream ? times.stream[0] : times.dec_at(tier)).at(rows)));
                LOG_INF("calibrate: %5.1f min: second part, %d rows: %.3f s, x%.2f of a pass\n", minutes(), rows, us/1e6, v.back());
            }
        }
        for (int k = 0; k < SERVER_PREFILL_PASS_KINDS; ++k) {
            times.dec_factor[k] = by[k].empty() ? 1.0 : std::max(0.01, median(by[k]));
        }
    }
    r.new_prompt();
    LOG_INF("calibrate: %5.1f min: done\n", minutes());
    return true;
}
