#include "server-monitor.h"

#include "common.h"
#include "log.h"
#include "speculative.h"

#include "ggml-backend.h"

#include <algorithm>
#include <cpp-httplib/httplib.h>

#include "monitor-page.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <condition_variable>
#include <cstdarg>
#include <cstdio>
#include <deque>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

static constexpr int TICK_MS = 150;

// the expert usage histograms of /api/experts: bin 0 never selected, then XB_PER bins per decade of the selection
// rate (selections per token) from 10^XB_LO up to 1
static constexpr int XB_LO  = -6;
static constexpr int XB_PER = 10;
static constexpr int XB_N   = 1 - XB_LO*XB_PER;
static constexpr size_t XS_MAX = 1500; // samples kept: beyond, every other one goes and the interval doubles

// an event of the server only: a span in which nothing was recorded, no page was connected
static constexpr int EV_NOT_RECORDED = 99;

// printf into a string
static void append(std::string & s, const char * fmt, ...) {
    char buf[512];
    va_list ap;
    va_start(ap, fmt);
    const int n = vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    if (n > 0) {
        s.append(buf, std::min<size_t>(n, sizeof(buf) - 1));
    }
}

static uint32_t parse_topics(const std::string & q) {
    uint32_t t = 0;
    if (q.find("timeline") != std::string::npos) {
        t |= LLAMA_MONITOR_TOPIC_TIMELINE;
    }
    if (q.find("experts") != std::string::npos) {
        t |= LLAMA_MONITOR_TOPIC_EXPERTS;
    }
    return t;
}

static std::string json_str(const std::string & s) {
    std::string r = "\"";
    for (char c : s) {
        if (c == '"' || c == '\\') {
            r += '\\';
            r += c;
        } else if ((unsigned char) c >= 0x20) {
            r += c;
        }
    }
    return r + "\"";
}

struct server_monitor::impl {
    using with_ctx_fn = server_monitor::with_ctx_fn;

    common_params params;
    with_ctx_fn   with_ctx;
    server_monitor::prefill_fn prefill;

    httplib::Server svr;
    std::thread     t_listen, t_tick;
    std::atomic<bool> stopping{false};
    int64_t base_us = 0;

    // one message of the feed, shared by the clients, each takes the parts of its topics
    struct tick {
        uint64_t    id;
        std::string head; // always
        std::string tl;   // timeline
        std::string ex;   // experts
    };
    std::mutex              mtx;
    std::condition_variable cv;
    std::deque<tick>        ticks;
    uint64_t                next_id = 1;
    std::map<int, uint32_t> clients; // id -> topics
    int                     next_client = 1;
    std::string             last_where;
    // the expert usage while pages were connected (/api/experts): selections per layer and expert of the prompt and
    // the generation phase, and the histograms of their rates over time. tick thread writes, xmtx guards
    struct xsample {
        uint64_t id;
        double   t;
        uint64_t tok[2];
        int32_t  h[3][XB_N]; // prompt, generation, both
    };
    std::mutex              xmtx;
    uint32_t                x_epoch = 1;    // changes when the counts start again
    int32_t                 x_nl = 0, x_ne = 0, x_k = 0;
    std::vector<int32_t>    x_lne;          // experts of each layer, 0: not a tracked MoE layer
    std::vector<int32_t>    x_hot, x_cached;
    std::string             x_where;        // the last residency of the experts, as in the feed
    std::vector<uint64_t>   x_cum[2];       // all phases, generation: each read on its own, prompt = all - gen
    std::vector<uint32_t>   x_prev[2];      // of the context generation x_gen
    uint64_t                x_gen = 0;
    double                  x_t0 = -1, x_last = -1, x_dt = 2000;
    uint64_t                x_tok_last = 0, x_next_id = 1;
    std::deque<xsample>     x_samples;

    // what was recorded while pages were connected, a page that connects gets this history
    struct hist_entry { uint64_t id; std::string tl; int32_t n; };
    std::deque<hist_entry>  hist;
    size_t                  hist_n = 0;
    static constexpr size_t HIST_MAX = 200000; // events

    uint32_t topics_all() const {
        uint32_t t = 0;
        for (const auto & [id, c] : clients) {
            t |= c;
        }
        return t;
    }

    double ms(int64_t us) const { return (us - base_us)/1000.0; }

    std::string layout_json() {
        std::string r = "{\"error\":\"no model\"}";
        with_ctx([&](llama_context * ctx, uint64_t, bool suspended) { r = layout_of(ctx, suspended); });
        return r;
    }

    std::string layout_of(llama_context * ctx, bool suspended) {
        std::string r = "{";
        const llama_model * model = llama_get_model(ctx);
        char buf[256] = { 0 };
        llama_model_meta_val_str(model, "general.architecture", buf, sizeof(buf));
        append(r, "\"arch\":%s,", json_str(buf).c_str());
        // the layers [start, end) that a looped model computes count times per token
        const std::string loop = std::string(buf) + ".loop.";
        char beg[16], end[16], cnt[16];
        if (llama_model_meta_val_str(model, (loop + "start").c_str(), beg, sizeof(beg)) > 0 &&
            llama_model_meta_val_str(model, (loop + "end").c_str(),   end, sizeof(end)) > 0 &&
            llama_model_meta_val_str(model, (loop + "count").c_str(), cnt, sizeof(cnt)) > 0) {
            append(r, "\"loop\":[%d,%d,%d],", atoi(beg), atoi(end), atoi(cnt));
        }
        buf[0] = 0;
        llama_model_desc(model, buf, sizeof(buf));
        append(r, "\"model\":%s,", json_str(buf).c_str());
        llama_monitor_layout lo = {};
        llama_monitor_get_layout(ctx, &lo);
        append(r, "\"n_layer\":%d,\"n_expert\":%d,\"n_expert_used\":%d,\"n_moe_layer\":%d,", lo.n_layer, lo.n_expert, lo.n_expert_used, lo.n_moe_layer);
        llama_monitor_status st = {};
        llama_monitor_get_status(ctx, &st);
        append(r, "\"n_ctx\":%u,\"n_ctx_seq\":%u,\"n_batch\":%u,\"n_ubatch\":%u,\"now\":%.1f,", llama_n_ctx(ctx), llama_n_ctx_seq(ctx), llama_n_batch(ctx), llama_n_ubatch(ctx), ms(llama_monitor_now_us()));
        append(r, "\"kv_used\":%d,\"kv_cap\":%d,", st.kv_used, st.kv_cap);
        append(r, "\"n_draft_max\":%d,", common_speculative_n_max(&params.speculative));
        r += "\"devices\":[";
        bool first = true;
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
                continue;
            }
            size_t free = 0, total = 0;
            if (!suspended) {
                ggml_backend_dev_memory(dev, &free, &total);
            }
            append(r, "%s{\"name\":%s,\"total\":%zu}", first ? "" : ",", json_str(ggml_backend_dev_name(dev)).c_str(), total);
            first = false;
        }
        r += "],\"layers\":[";
        std::vector<llama_monitor_layer> layers(lo.n_layer);
        llama_monitor_snapshot(ctx, layers.data(), nullptr, nullptr);
        for (int il = 0; il < lo.n_layer; ++il) {
            const auto & l = layers[il];
            append(r, "%s[%d,%d,%d,%d]", il ? "," : "", l.moe, l.n_expert, l.n_cached, l.n_hot);
        }
        return r + "]}";
    }

    std::string mem_json() {
        std::string r = "[";
        bool first = true;
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
                continue;
            }
            size_t free = 0, total = 0;
            ggml_backend_dev_memory(dev, &free, &total);
            append(r, "%s[%s,%zu,%zu]", first ? "" : ",", json_str(ggml_backend_dev_name(dev)).c_str(), total - free, total);
            first = false;
        }
        return r + "]";
    }

    // what the tick thread keeps between the ticks
    struct tick_state {
        std::vector<llama_monitor_event> evs = std::vector<llama_monitor_event>(2048);
        std::vector<uint32_t> counts, prev, counts_gen;
        std::vector<uint8_t>  where;
        std::vector<llama_monitor_layer> layers;
        uint64_t generation = 0; // of the context the topics are set on
        uint32_t topics = 0;
        int      n_tick = 0;
        int64_t  t_off  = -1;    // since when nothing is recorded, -1: recording or nothing recorded yet
    };

    // with the context held: set the topics, then drain and snapshot into tk
    void collect(tick_state & s, llama_context * ctx, uint64_t generation, bool suspended, uint32_t t, bool want_ex, tick & tk) {
        if (generation != s.generation || t != s.topics) {
            llama_monitor_set_topics(ctx, t);
            s.generation = generation;
            s.topics     = t;
            s.prev.clear();
            s.n_tick = 0;
            std::lock_guard<std::mutex> lk(mtx);
            last_where.clear();
        }
        if (t == 0) {
            return;
        }
        llama_monitor_status st = {};
        llama_monitor_get_status(ctx, &st);
        append(tk.head, "\"now\":%.1f,\"st\":[%.3f,%d,%d,%d,%d,%d]", ms(llama_monitor_now_us()),
                st.t_graph_us > 0 ? ms(st.t_graph_us) : -1.0, st.tokens, st.phase, st.kv_used, st.kv_cap, suspended ? 1 : 0);
        if (s.n_tick % 7 == 0 && !suspended) {
            append(tk.head, ",\"mem\":%s", mem_json().c_str());
        }
        if (t & LLAMA_MONITOR_TOPIC_TIMELINE) {
            uint64_t dropped = 0;
            int32_t  n = llama_monitor_drain(ctx, s.evs.data(), (int32_t) s.evs.size(), &dropped);
            if (dropped) {
                append(tk.head, ",\"dropped\":%llu", (unsigned long long) dropped);
            }
            tk.tl = "[";
            for (int32_t i = 0; i < n; ++i) {
                const auto & e = s.evs[i];
                append(tk.tl, "%s[%u,%u,%u,%.3f,%.3f,%d,%d,%d,%d,%lld,%lld,%lld,%u]", i ? "," : "", e.type, e.kind, e.seq, ms(e.t_us), e.dur_us/1000.0,
                        e.n[0], e.n[1], e.n[2], e.n[3], (long long) e.x[0], (long long) e.x[1], (long long) e.x[2], e.flags);
            }
            tk.tl += "]";
        }
        if (t & LLAMA_MONITOR_TOPIC_EXPERTS) {
            llama_monitor_layout lo = {};
            llama_monitor_get_layout(ctx, &lo);
            const size_t ne = lo.n_expert;
            s.layers.resize(lo.n_layer);
            s.counts.resize((size_t) lo.n_layer*ne);
            const bool with_where = s.n_tick % 7 == 0;
            s.where.assign((size_t) lo.n_layer*ne, 0);
            llama_monitor_snapshot(ctx, s.layers.data(), s.counts.data(), with_where ? s.where.data() : nullptr);
            s.counts_gen.resize(s.counts.size());
            llama_monitor_counts_gen(ctx, s.counts_gen.data());
            x_update(s, lo, generation, with_where);
        }
        if ((t & LLAMA_MONITOR_TOPIC_EXPERTS) && want_ex) {
            llama_monitor_layout lo = {};
            llama_monitor_get_layout(ctx, &lo);
            const size_t ne = lo.n_expert;
            const bool with_where = s.n_tick % 7 == 0;
            tk.ex = "{\"l\":[";
            for (int il = 0; il < lo.n_layer; ++il) {
                const auto & l = s.layers[il];
                append(tk.ex, "%s[%d,%llu,%llu,%llu,%llu,%d,%d,%d,%d]", il ? "," : "", l.distinct, (unsigned long long) l.hit_gpu, (unsigned long long) l.hit_ram,
                        (unsigned long long) l.miss, (unsigned long long) l.routes, l.n_cached, l.n_hot, l.n_expert, l.phase);
            }
            tk.ex += "],\"h\":{";
            bool first = true;
            if (s.prev.size() == s.counts.size()) {
                for (int il = 0; il < lo.n_layer; ++il) {
                    bool any = false;
                    for (size_t e = 0; e < ne && !any; ++e) {
                        any = s.counts[il*ne + e] != s.prev[il*ne + e];
                    }
                    if (!any) {
                        continue;
                    }
                    append(tk.ex, "%s\"%d\":[", first ? "" : ",", il);
                    first = false;
                    for (size_t e = 0; e < ne; ++e) {
                        append(tk.ex, "%s%u", e ? "," : "", s.counts[il*ne + e] - s.prev[il*ne + e]);
                    }
                    tk.ex += "]";
                }
            }
            tk.ex += "}";
            if (with_where) {
                std::string w = ",\"w\":[";
                for (int il = 0; il < lo.n_layer; ++il) {
                    w += il ? ",\"" : "\"";
                    for (size_t e = 0; e < ne; ++e) {
                        w += (char) ('0' + s.where[il*ne + e]);
                    }
                    w += "\"";
                }
                w += "]";
                tk.ex += w;
                std::lock_guard<std::mutex> lk(mtx);
                last_where = w;
            }
            tk.ex += "}";
            s.prev = s.counts;
        } else {
            s.prev.clear();
        }
        s.n_tick++;
    }

    // the selections of expert i in a phase (0 prompt, 1 generation, 2 both). the two counters are read one after
    // the other: a selection of the generation may be in the second only, for a tick
    uint64_t x_count(int ph, size_t i) const {
        const uint64_t a = x_cum[0][i], g = std::min(x_cum[1][i], a);
        return ph == 2 ? a : ph == 1 ? g : a - g;
    }

    // the rate histogram of a phase over the experts of the tracked layers
    void x_hist(int ph, int32_t * h, uint64_t * tok) const {
        std::fill(h, h + XB_N, 0);
        uint64_t tmax = 0;
        for (int il = 0; il < x_nl; ++il) {
            const size_t o = (size_t) il*x_ne;
            uint64_t routes = 0;
            for (int e = 0; e < x_lne[il]; ++e) {
                routes += x_count(ph, o + e);
            }
            const double tokens = (double) routes/std::max(x_k, 1);
            if (routes == 0) {
                continue;
            }
            tmax = std::max<uint64_t>(tmax, (uint64_t) (tokens + 0.5));
            for (int e = 0; e < x_lne[il]; ++e) {
                const uint64_t c = x_count(ph, o + e);
                int b = 0;
                if (c > 0) {
                    b = 1 + (int) std::floor((std::log10(c/tokens) - XB_LO)*XB_PER + 1e-9);
                    b = std::max(1, std::min(XB_N - 1, b));
                }
                h[b]++;
            }
        }
        if (tok) {
            *tok = tmax;
        }
    }

    // on the tick thread, with the counters of the context just read into s
    void x_update(tick_state & s, const llama_monitor_layout & lo, uint64_t generation, bool with_where) {
        std::lock_guard<std::mutex> lk(xmtx);
        const size_t n = s.counts.size();
        if (lo.n_layer != x_nl || lo.n_expert != x_ne) {
            x_reset();
            x_nl = lo.n_layer;
            x_ne = lo.n_expert;
            x_k  = lo.n_expert_used;
            x_cum[0].assign(n, 0);
            x_cum[1].assign(n, 0);
            x_prev[0].clear();
        }
        // a new context counts from 0
        if (generation != x_gen || x_prev[0].size() != n) {
            x_gen = generation;
            x_prev[0].assign(n, 0);
            x_prev[1].assign(n, 0);
        }
        bool any = false;
        for (size_t i = 0; i < n; ++i) {
            const uint32_t a = s.counts[i]     - x_prev[0][i];
            x_cum[0][i] += a;
            x_cum[1][i] += s.counts_gen[i] - x_prev[1][i];
            any = any || a;
        }
        x_prev[0] = s.counts;
        x_prev[1] = s.counts_gen;
        x_lne.resize(x_nl);
        x_hot.resize(x_nl);
        x_cached.resize(x_nl);
        for (int il = 0; il < x_nl; ++il) {
            x_lne[il]    = s.layers[il].moe ? std::min(s.layers[il].n_expert, x_ne) : 0;
            x_hot[il]    = s.layers[il].n_hot;
            x_cached[il] = s.layers[il].n_cached;
        }
        if (with_where) {
            x_where.clear();
            for (int il = 0; il < x_nl; ++il) {
                x_where += il ? ",\"" : "\"";
                for (int e = 0; e < x_ne; ++e) {
                    x_where += (char) ('0' + s.where[(size_t) il*x_ne + e]);
                }
                x_where += "\"";
            }
        }
        const double now = ms(llama_monitor_now_us());
        if (any && x_t0 < 0) {
            x_t0 = now;
        }
        // a sample when something was counted since the last one, x_dt apart
        if (x_t0 < 0 || now - x_last < x_dt) {
            return;
        }
        xsample xs = {};
        uint64_t tok_all = 0;
        x_hist(0, xs.h[0], &xs.tok[0]);
        x_hist(1, xs.h[1], &xs.tok[1]);
        x_hist(2, xs.h[2], &tok_all);
        if (tok_all == x_tok_last) {
            return;
        }
        x_tok_last = tok_all;
        x_last = now;
        xs.id = x_next_id++;
        xs.t  = now;
        x_samples.push_back(xs);
        if (x_samples.size() > XS_MAX) {
            std::deque<xsample> kept;
            for (size_t i = 0; i < x_samples.size(); ++i) {
                if (i % 2 == 1 || i + 1 == x_samples.size()) {
                    kept.push_back(x_samples[i]);
                }
            }
            x_samples.swap(kept);
            x_dt *= 2;
        }
    }

    // with xmtx held: the counts start again (the counters of the context keep going)
    void x_reset() {
        x_epoch++;
        std::fill(x_cum[0].begin(), x_cum[0].end(), 0);
        std::fill(x_cum[1].begin(), x_cum[1].end(), 0);
        x_samples.clear();
        x_t0 = x_last = -1;
        x_dt = 2000;
        x_tok_last = 0;
    }

    // GET /api/experts?since=<sample id>&epoch=<epoch>: the counts, and the samples after since (all of them if the
    // epoch is not the current one)
    std::string experts_json(uint64_t since, uint32_t epoch) {
        std::lock_guard<std::mutex> lk(xmtx);
        if (epoch != x_epoch) {
            since = 0;
        }
        std::string r;
        r.reserve(16 + (size_t) x_nl*x_ne*12);
        append(r, "{\"epoch\":%u,\"nl\":%d,\"ne\":%d,\"k\":%d,\"t0\":%.1f,\"now\":%.1f,\"dt\":%.0f,\"bins\":[%d,%d,%d],",
                x_epoch, x_nl, x_ne, x_k, x_t0, ms(llama_monitor_now_us()), x_dt, XB_LO, XB_PER, XB_N);
        auto ints = [&](const char * key, const std::vector<int32_t> & v) {
            append(r, "\"%s\":[", key);
            for (size_t i = 0; i < v.size(); ++i) {
                append(r, "%s%d", i ? "," : "", v[i]);
            }
            r += "],";
        };
        ints("lne", x_lne);
        ints("hot", x_hot);
        ints("cached", x_cached);
        r += "\"w\":[" + x_where + "],";
        for (int ph = 0; ph < 2; ++ph) {
            r += ph ? "\"cg\":[" : "\"cp\":[";
            for (size_t i = 0; i < x_cum[0].size(); ++i) {
                append(r, "%s%llu", i ? "," : "", (unsigned long long) x_count(ph, i));
            }
            r += "],";
        }
        r += "\"samples\":[";
        bool first = true;
        for (const auto & xs : x_samples) {
            if (xs.id <= since) {
                continue;
            }
            append(r, "%s[%llu,%.1f,%llu,%llu", first ? "" : ",", (unsigned long long) xs.id, xs.t,
                    (unsigned long long) xs.tok[0], (unsigned long long) xs.tok[1]);
            first = false;
            for (int ph = 0; ph < 3; ++ph) {
                r += ",[";
                for (int b = 0; b < XB_N; ++b) {
                    append(r, "%s%d", b ? "," : "", xs.h[ph][b]);
                }
                r += "]";
            }
            r += "]";
        }
        return r + "]}";
    }

    void push_history(uint64_t id, const std::string & tl, int32_t n) {
        hist.push_back({ id, tl, n });
        hist_n += n;
        while (hist_n > HIST_MAX && !hist.empty()) {
            hist_n -= hist.front().n;
            hist.pop_front();
        }
    }

    // the broadcaster: while a page is connected, drain the events and snapshot the counters, once per tick. without
    // one the topics are off and this thread sleeps
    void tick_loop() {
        tick_state s;
        while (!stopping) {
            uint32_t t;
            bool     want_ex;
            {
                std::unique_lock<std::mutex> lk(mtx);
                if (clients.empty() && s.topics == 0) {
                    cv.wait(lk, [&]{ return stopping || !clients.empty(); });
                } else {
                    cv.wait_for(lk, std::chrono::milliseconds(TICK_MS), [&]{ return stopping.load(); });
                }
                if (stopping) {
                    break;
                }
                t = topics_all();
                want_ex = (t & LLAMA_MONITOR_TOPIC_EXPERTS) != 0;
                // the expert usage (/api/experts) is counted while any page is connected
                if (t != 0) {
                    t |= LLAMA_MONITOR_TOPIC_TIMELINE | LLAMA_MONITOR_TOPIC_EXPERTS;
                }
            }
            if (t != 0 && s.t_off >= 0) {
                const int64_t now = llama_monitor_now_us();
                std::string tl;
                append(tl, "[[%d,0,0,%.3f,%.3f,0,0,0,0,0,0,0,0]]", EV_NOT_RECORDED, ms(s.t_off), (now - s.t_off)/1000.0);
                std::lock_guard<std::mutex> lk(mtx);
                push_history(next_id++, tl, 1);
                s.t_off = -1;
            }
            tick tk;
            const bool have = with_ctx([&](llama_context * ctx, uint64_t generation, bool suspended) {
                collect(s, ctx, generation, suspended, t, want_ex, tk);
            });
            if (!have) {
                s.topics = 0;
            }
            if (t == 0) {
                // the last page left
                std::lock_guard<std::mutex> lk(mtx);
                if (!hist.empty() && s.t_off < 0) {
                    s.t_off = llama_monitor_now_us();
                }
                ticks.clear();
                continue;
            }
            if (!have) {
                continue;
            }
            {
                std::lock_guard<std::mutex> lk(mtx);
                tk.id = next_id++;
                if (tk.tl.size() > 2) {
                    push_history(tk.id, tk.tl, (int32_t) std::count(tk.tl.begin(), tk.tl.end(), ']') - 1);
                }
                ticks.push_back(std::move(tk));
                while (ticks.size() > 64) {
                    ticks.pop_front();
                }
            }
            cv.notify_all();
        }
        with_ctx([](llama_context * ctx, uint64_t, bool) { llama_monitor_set_topics(ctx, 0); });
    }

    struct client_state {
        int      id       = 0;
        uint64_t last     = 0;     // the last tick sent
        bool     hello    = false; // the id and the history are sent
        bool     first_ex = true;  // the next expert part is the first since the topic was asked for
    };

    // one SSE message of the ticks after st.last for a client
    bool message(client_state & st, std::string & out) {
        std::unique_lock<std::mutex> lk(mtx);
        cv.wait_for(lk, std::chrono::milliseconds(1000), [&]{ return stopping || !st.hello || (!ticks.empty() && ticks.back().id > st.last); });
        if (stopping) {
            return false;
        }
        const auto client = clients.find(st.id);
        const uint32_t topics = client != clients.end() ? client->second : 0;
        out.clear();
        // a new page: its id, then the recorded timeline before the ticks it gets below, chunked
        if (!st.hello) {
            st.hello = true;
            append(out, "data: {\"hello\":%d}\n\n", st.id);
            const uint64_t id0 = ticks.empty() ? next_id : ticks.front().id;
            std::string ev;
            int32_t chunk_n = 0;
            static constexpr int32_t CHUNK_MAX = 4000;
            for (const auto & h : hist) {
                if (h.id >= id0) {
                    break;
                }
                ev += ev.empty() ? "" : ",";
                ev.append(h.tl, 1, h.tl.size() - 2);
                chunk_n += h.n;
                if (chunk_n >= CHUNK_MAX) {
                    out += "data: {\"history\":true,\"ev\":[" + ev + "]}\n\n";
                    ev.clear();
                    chunk_n = 0;
                }
            }
            if (!ev.empty()) {
                out += "data: {\"history\":true,\"ev\":[" + ev + "]}\n\n";
            }
        }
        for (const auto & tk : ticks) {
            if (tk.id <= st.last) {
                continue;
            }
            st.last = tk.id;
            out += "data: {" + tk.head;
            if (!tk.tl.empty()) {
                out += ",\"ev\":" + tk.tl;
            }
            if ((topics & LLAMA_MONITOR_TOPIC_EXPERTS) && !tk.ex.empty()) {
                std::string ex = tk.ex;
                if (st.first_ex && !last_where.empty() && ex.find("\"w\":") == std::string::npos) {
                    ex.insert(ex.size() - 1, last_where);
                }
                out += ",\"ex\":" + ex;
                st.first_ex = false;
            } else if (!(topics & LLAMA_MONITOR_TOPIC_EXPERTS)) {
                st.first_ex = true;
            }
            out += "}\n\n";
        }
        if (out.empty()) {
            out = ": ping\n\n";
        }
        return true;
    }

    void routes() {
        svr.new_task_queue = [] { return new httplib::ThreadPool(8); };
        svr.Get("/", [](const httplib::Request &, httplib::Response & res) {
            res.set_content((const char *) monitor_page, sizeof(monitor_page), "text/html; charset=utf-8");
        });
        svr.Get("/api/layout", [this](const httplib::Request &, httplib::Response & res) {
            res.set_content(layout_json(), "application/json");
        });
        svr.Get("/api/experts", [this](const httplib::Request & req, httplib::Response & res) {
            res.set_content(experts_json(std::strtoull(req.get_param_value("since").c_str(), nullptr, 10),
                    (uint32_t) atoi(req.get_param_value("epoch").c_str())), "application/json");
        });
        svr.Get("/api/prefill", [this](const httplib::Request &, httplib::Response & res) {
            res.set_content(prefill(), "application/json");
        });
        svr.Post("/api/experts/reset", [this](const httplib::Request &, httplib::Response & res) {
            {
                std::lock_guard<std::mutex> lk(xmtx);
                x_reset();
            }
            res.set_content("{}", "application/json");
        });
        // change the topics of a stream: ?id= of its hello message, &topics=
        svr.Get("/api/topics", [this](const httplib::Request & req, httplib::Response & res) {
            const int id = atoi(req.get_param_value("id").c_str());
            {
                std::lock_guard<std::mutex> lk(mtx);
                const auto it = clients.find(id);
                if (it != clients.end()) {
                    it->second = parse_topics(req.get_param_value("topics")) | LLAMA_MONITOR_TOPIC_TIMELINE;
                }
            }
            cv.notify_all();
            res.set_content("{}", "application/json");
        });
        svr.Get("/api/stream", [this](const httplib::Request & req, httplib::Response & res) {
            const uint32_t topics = (req.has_param("topics") ? parse_topics(req.get_param_value("topics")) : 0) | LLAMA_MONITOR_TOPIC_TIMELINE;
            auto st = std::make_shared<client_state>();
            {
                std::lock_guard<std::mutex> lk(mtx);
                st->id = next_client++;
                clients[st->id] = topics;
            }
            cv.notify_all();
            res.set_header("Cache-Control", "no-cache");
            res.set_chunked_content_provider("text/event-stream",
                [this, st](size_t, httplib::DataSink & sink) {
                    std::string out;
                    if (!message(*st, out)) {
                        return false;
                    }
                    return sink.write(out.data(), out.size());
                },
                [this, st](bool) {
                    std::lock_guard<std::mutex> lk(mtx);
                    clients.erase(st->id);
                    cv.notify_all();
                });
        });
    }
};

server_monitor::server_monitor(const common_params & params, with_ctx_fn with_ctx, prefill_fn prefill) : pimpl(new impl) {
    pimpl->params   = params;
    pimpl->with_ctx = std::move(with_ctx);
    pimpl->prefill  = std::move(prefill);
}

server_monitor::~server_monitor() {
    stop();
}

bool server_monitor::start() {
    auto & p = *pimpl;
    p.base_us = llama_monitor_now_us();
    p.routes();
    if (!p.svr.bind_to_port(p.params.monitor_host, p.params.monitor_port)) {
        LOG_ERR("monitor: failed to bind %s:%d\n", p.params.monitor_host.c_str(), p.params.monitor_port);
        return false;
    }
    p.t_tick   = std::thread([&p] { p.tick_loop(); });
    p.t_listen = std::thread([&p] { p.svr.listen_after_bind(); });
    LOG_INF("monitor: listening on http://%s:%d/\n", p.params.monitor_host.c_str(), p.params.monitor_port);
    return true;
}

void server_monitor::stop() {
    auto & p = *pimpl;
    if (p.stopping.exchange(true)) {
        return;
    }
    {
        // a thread between its check of stopping and its wait holds the lock: it waits by the time we have it
        std::lock_guard<std::mutex> lk(p.mtx);
    }
    p.cv.notify_all();
    p.svr.stop();
    if (p.t_listen.joinable()) {
        p.t_listen.join();
    }
    if (p.t_tick.joinable()) {
        p.t_tick.join();
    }
}
