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
        std::vector<uint32_t> counts, prev;
        std::vector<uint8_t>  where;
        std::vector<llama_monitor_layer> layers;
        uint64_t generation = 0; // of the context the topics are set on
        uint32_t topics = 0;
        int      n_tick = 0;
        int64_t  t_off  = -1;    // since when nothing is recorded, -1: recording or nothing recorded yet
    };

    // with the context held: set the topics, then drain and snapshot into tk
    void collect(tick_state & s, llama_context * ctx, uint64_t generation, bool suspended, uint32_t t, tick & tk) {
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
        }
        s.n_tick++;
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
                if (t != 0) {
                    t |= LLAMA_MONITOR_TOPIC_TIMELINE;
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
                collect(s, ctx, generation, suspended, t, tk);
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

server_monitor::server_monitor(const common_params & params, with_ctx_fn with_ctx) : pimpl(new impl) {
    pimpl->params   = params;
    pimpl->with_ctx = std::move(with_ctx);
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
