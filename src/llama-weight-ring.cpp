#include "llama-weight-ring.h"

#include "llama-impl.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <map>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unordered_map>

#if defined(__linux__)
#include <fcntl.h>
#include <unistd.h>
#endif

// the layers of a device whose memory the others share: one is computed, the next ones are read meanwhile
static constexpr int    RING_SLOTS = 4;
static constexpr int    RING_READS = 4;            // at once per device
static constexpr size_t RING_PIECE = 4*1024*1024;  // of a read
static constexpr size_t RING_ALIGN = 4096;         // of O_DIRECT
static constexpr size_t RING_GAP   = 1024*1024;    // tensors that are no farther apart in the file are read at once

template <typename F>
static F ring_proc(ggml_backend_buffer_type_t buft, const char * name) {
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    return reg ? (F) ggml_backend_reg_get_proc_address(reg, name) : nullptr;
}

struct llama_weight_ring::impl {
    struct weight {
        ggml_tensor * t;
        size_t        offs; // in the file
    };
    // tensors that are read together
    struct run {
        int                 file;
        size_t              first; // aligned
        size_t              size;
        std::vector<weight> weights;
    };
    struct group {
        int  dev     = -1;
        int  il      = -1;
        bool in_file = true;
        bool used    = false; // by the prompt graphs
        bool rings   = false; // it takes turns
        std::map<int, std::vector<weight>> files;
        std::vector<run> runs;
        size_t chunk   = 0; // the chunks that hold nothing but this group: the others stay
        size_t n_chunk = 0;
        int    slot    = -1;
        bool   valid   = true; // its weights are in its own memory
    };
    struct slot {
        int     owner    = -1; // the group whose memory it is
        int     holds    = -1; // the group whose weights are in it, -1: none
        int64_t used     = -1; // the last visit that the thread loaded for
        int64_t released = -1; // the last visit whose nodes are all queued: event comes after them
        ggml_backend_event_t event = nullptr;
    };
    struct visit {
        int64_t n;
        int     group;
    };
    // a buffer
    struct device {
        ggml_backend_buffer_t buf   = nullptr;
        ggml_backend_dev_t    dev   = nullptr;
        size_t                chunk = 0;
        size_t                gain  = 0;
        std::vector<slot>     slots;
        bool                  shared = false; // its layers take turns now
        ggml_backend_buffer_t host = nullptr;
        // the thread
        std::thread       th;
        std::deque<visit> todo;
        bool              busy  = false;
        int64_t           ready = -1; // the weights of its visits up to here are in place
        // the visit whose nodes are being queued
        int64_t           cur   = -1;
        int               cur_slot = -1;
        ggml_backend_t    backend  = nullptr;
    };

    std::vector<std::string> paths;
    std::vector<int>         fds;
    std::vector<group>       groups;
    std::vector<device>      devs;
    std::unordered_map<const ggml_tensor *, int> group_of;

    bool refused = false;
    bool planned = false;
    bool on      = false;

    std::mutex              m;
    std::condition_variable cv;
    bool                    quit   = false;
    bool                    failed = false;
    std::vector<visit>      order; // of the graph that runs
    int64_t                 n_next = 0;
    std::atomic<int64_t>    waited { 0 };
    int64_t                 t_start = 0;
    int64_t                 t_stop  = 0;

    ggml_backend_sched_weights cbs = {};

    impl() {
        cbs.user_data = this;
        cbs.group = [](const ggml_tensor * t, void * p) {
            const auto & s  = *(const impl *) p;
            const auto   it = s.group_of.find(t);
            return it == s.group_of.end() || !(s.planned ? s.groups[it->second].rings : s.groups[it->second].in_file) ? -1 : it->second;
        };
        cbs.begin = [](const int * g, const ggml_backend_t * b, int n, void * p) { ((impl *) p)->begin(g, b, n); };
        cbs.visit = [](int i, void * p) { return ((impl *) p)->visit_start(i); };
        cbs.end   = [](void * p) { ((impl *) p)->end(); };
    }

    ~impl() {
        threads_end();
#if defined(__linux__)
        for (const int fd : fds) {
            close(fd);
        }
#endif
    }

    int file(const std::string & path) {
        const auto it = std::find(paths.begin(), paths.end(), path);
        if (it != paths.end()) {
            return (int) (it - paths.begin());
        }
        int fd = -1;
#if defined(__linux__)
        fd = open(path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
        if (fd < 0) {
            fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
        }
#endif
        if (fd < 0) {
            return -1;
        }
        paths.push_back(path);
        fds.push_back(fd);
        return (int) fds.size() - 1;
    }

    //
    // the plan
    //

    void make_plan() {
        // whose tensors each chunk holds, -2: of several groups
        std::vector<std::vector<int>> owner(devs.size());
        for (size_t id = 0; id < devs.size(); ++id) {
            owner[id].assign(ggml_backend_buffer_get_size(devs[id].buf)/devs[id].chunk + 1, -1);
        }
        for (const auto & [t, ig] : group_of) {
            const auto & d = devs[groups[ig].dev];
            const size_t at   = (const char *) t->data - (const char *) ggml_backend_buffer_get_base(d.buf);
            const size_t size = ggml_backend_buffer_get_alloc_size(d.buf, t);
            for (size_t c = at/d.chunk; c <= (at + size - 1)/d.chunk; ++c) {
                int & o = owner[groups[ig].dev][c];
                o = o == -1 || o == ig ? ig : -2;
            }
        }
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            auto & g = groups[ig];
            // (the tensors of a layer lie in a row)
            const auto & o = owner[g.dev];
            g.chunk = std::find(o.begin(), o.end(), (int) ig) - o.begin();
            while (g.chunk + g.n_chunk < o.size() && o[g.chunk + g.n_chunk] == (int) ig) {
                g.n_chunk++;
            }
            g.rings = !refused && g.used && g.in_file && g.n_chunk > 0;
            for (auto & [f, ws] : g.files) {
                std::sort(ws.begin(), ws.end(), [](const weight & a, const weight & b) { return a.offs < b.offs; });
                for (const auto & w : ws) {
                    const size_t end = w.offs + ggml_nbytes(w.t);
                    if (g.runs.empty() || g.runs.back().file != f || w.offs > g.runs.back().first + g.runs.back().size + RING_GAP) {
                        g.runs.push_back({ f, w.offs/RING_ALIGN*RING_ALIGN, 0, {} });
                    }
                    auto & r = g.runs.back();
                    r.size = GGML_PAD(end - r.first, RING_ALIGN);
                    r.weights.push_back(w);
                }
            }
        }
        for (size_t id = 0; id < devs.size(); ++id) {
            auto & d = devs[id];
            std::vector<int> all; // in the order of the layers
            for (size_t i = 0; i < groups.size(); ++i) {
                if (groups[i].dev == (int) id && groups[i].rings) {
                    all.push_back((int) i);
                }
            }
            std::sort(all.begin(), all.end(), [&](int a, int b) { return groups[a].il < groups[b].il; });
            if (all.size() <= (size_t) RING_SLOTS) {
                for (const int i : all) {
                    groups[i].rings = false;
                }
                continue;
            }
            // the memory of the largest ones holds each of them
            std::vector<int> own = all;
            std::stable_sort(own.begin(), own.end(), [&](int a, int b) { return groups[a].n_chunk > groups[b].n_chunk; });
            own.resize(RING_SLOTS);
            std::sort(own.begin(), own.end(), [&](int a, int b) { return groups[a].il < groups[b].il; });
            d.slots.resize(RING_SLOTS);
            const auto pos = [&](int g) { return (int) (std::find(all.begin(), all.end(), g) - all.begin()); };
            for (int s = 0; s < RING_SLOTS; ++s) {
                d.slots[s].owner = own[s];
                groups[own[s]].slot = s;
            }
            // the others: the slot whose layers before and after it are the farthest away
            std::vector<int> last(RING_SLOTS, -1000);
            for (int k = 0; k < (int) all.size(); ++k) {
                auto & g = groups[all[k]];
                if (g.slot < 0) {
                    int best = -1;
                    for (int s = 0; s < RING_SLOTS; ++s) {
                        const int at   = pos(d.slots[s].owner);
                        const int dist = std::min(k - last[s], at > k ? at - k : 1000);
                        if (best < 0 || dist > best) {
                            best   = dist;
                            g.slot = s;
                        }
                    }
                    d.gain += g.n_chunk*d.chunk;
                }
                last[g.slot] = k;
            }
        }
        planned = true;
    }

    //
    // reading a layer
    //

    // into the host buffer of d, then to its device
    bool load(device & d, const group & g) {
#if defined(__linux__)
        char * host = (char *) GGML_PAD((uintptr_t) ggml_backend_buffer_get_base(d.host), RING_ALIGN);
        struct piece { int fd; size_t at; size_t size; size_t need; char * dst; };
        std::vector<piece> pieces;
        std::vector<char *> bases;
        size_t n = 0;
        for (const auto & r : g.runs) {
            bases.push_back(host + n);
            const size_t need = r.weights.back().offs + ggml_nbytes(r.weights.back().t) - r.first;
            for (size_t o = 0; o < r.size; o += RING_PIECE) {
                const size_t size = std::min(RING_PIECE, r.size - o);
                pieces.push_back({ fds[r.file], r.first + o, size, std::min(size, need - std::min(need, o)), host + n + o });
            }
            n += r.size;
        }
        std::atomic<size_t> next { 0 };
        std::atomic<bool>   ok   { true };
        const auto read = [&]() {
            for (size_t i; ok && (i = next++) < pieces.size();) {
                const auto & p = pieces[i];
                for (size_t done = 0; done < p.need;) {
                    // (the last block of the file is shorter)
                    const ssize_t r = pread(p.fd, p.dst + done, p.size - done, p.at + done);
                    if (r <= 0 && !(r < 0 && errno == EINTR)) {
                        LLAMA_LOG_ERROR("weight_ring: cannot read layer %d: %s\n", g.il, r < 0 ? strerror(errno) : "end of file");
                        ok = false;
                        return;
                    }
                    done += r > 0 ? (size_t) r : 0;
                }
            }
        };
        std::vector<std::thread> readers;
        for (int i = 1; i < std::min<int>(RING_READS, pieces.size()); ++i) {
            readers.emplace_back(read);
        }
        read();
        for (auto & t : readers) {
            t.join();
        }
        if (!ok) {
            return false;
        }
        for (size_t i = 0; i < g.runs.size(); ++i) {
            for (const auto & w : g.runs[i].weights) {
                ggml_backend_tensor_set(w.t, bases[i] + (w.offs - g.runs[i].first), 0, ggml_nbytes(w.t));
                // the padding of its rows must be 0 (as the buffer set it at load): the kernels read it, and another layer was there
                const size_t size = ggml_nbytes(w.t), alloc = ggml_backend_buffer_get_alloc_size(w.t->buffer, w.t);
                if (alloc > size) {
                    ggml_tensor all = *w.t;
                    all.type  = GGML_TYPE_I8;
                    all.ne[0] = (int64_t) alloc;
                    all.nb[0] = 1;
                    for (int d = 1; d < GGML_MAX_DIMS; ++d) {
                        all.ne[d] = 1;
                        all.nb[d] = alloc;
                    }
                    ggml_backend_tensor_memset(&all, 0, size, alloc - size);
                }
            }
        }
        return true;
#else
        GGML_UNUSED(d);
        GGML_UNUSED(g);
        return false;
#endif
    }

    //
    // while a graph runs
    //

    void run(device & d) {
        std::unique_lock<std::mutex> lock(m);
        for (;;) {
            cv.wait(lock, [&] { return quit || !d.todo.empty(); });
            if (quit) {
                return;
            }
            const visit v = d.todo.front();
            const group & g = groups[v.group];
            slot & s = d.slots[g.slot];
            if (s.holds != v.group) {
                // the nodes that read the layer before it in this memory: queued, then computed
                cv.wait(lock, [&] { return quit || d.todo.empty() || s.released >= s.used; });
                if (quit || d.todo.empty()) {
                    continue;
                }
                s.holds = -1;
                d.busy  = true;
                lock.unlock();
                ggml_backend_event_synchronize(s.event);
                const bool ok = load(d, g);
                lock.lock();
                d.busy  = false;
                failed  = failed || !ok;
                s.holds = ok ? v.group : -1;
            }
            s.used  = v.n;
            d.ready = v.n;
            if (!d.todo.empty()) {
                d.todo.pop_front();
            }
            cv.notify_all();
        }
    }

    // the nodes of the current visit of a device are all queued
    void release(device & d) {
        if (d.cur < 0) {
            return;
        }
        slot & s = d.slots[d.cur_slot];
        ggml_backend_event_record(s.event, d.backend);
        s.released = d.cur;
        d.cur = -1;
    }

    void host_alloc(device & d) {
        if (d.host) {
            return;
        }
        size_t most = 0;
        for (const auto & g : groups) {
            size_t n = 0;
            for (const auto & r : g.runs) {
                n += r.size;
            }
            most = g.rings && &devs[g.dev] == &d ? std::max(most, n) : most;
        }
        ggml_backend_buffer_type_t buft = ggml_backend_dev_host_buffer_type(d.dev);
        d.host = buft ? ggml_backend_buft_alloc_buffer(buft, most + RING_ALIGN) : nullptr;
        if (!d.host) {
            d.host = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), most + RING_ALIGN);
        }
    }

    void begin(const int * g, const ggml_backend_t * b, int n) {
        for (auto & d : devs) {
            if (d.shared && !d.th.joinable()) {
                host_alloc(d);
                for (auto & s : d.slots) {
                    s.event = ggml_backend_event_new(d.dev);
                }
                d.th = std::thread([this, &d] { run(d); });
            }
        }
        std::lock_guard<std::mutex> lock(m);
        order.clear();
        for (int i = 0; i < n; ++i) {
            auto & d = devs[groups[g[i]].dev];
            d.backend = b[i];
            order.push_back({ n_next++, g[i] });
            d.todo.push_back(order.back());
        }
        cv.notify_all();
    }

    bool visit_start(int i) {
        const visit & v = order[i];
        const group & g = groups[v.group];
        device & d = devs[g.dev];
        std::unique_lock<std::mutex> lock(m);
        release(d);
        cv.notify_all();
        const int64_t t0 = ggml_time_us();
        cv.wait(lock, [&] { return failed || d.ready >= v.n; });
        waited += ggml_time_us() - t0;
        if (failed) {
            return false;
        }
        d.cur      = v.n;
        d.cur_slot = g.slot;
        return true;
    }

    void end() {
        std::unique_lock<std::mutex> lock(m);
        for (auto & d : devs) {
            release(d);
            d.todo.clear(); // (a graph that was aborted)
        }
        cv.notify_all();
        cv.wait(lock, [&] { return std::none_of(devs.begin(), devs.end(), [](const device & d) { return d.busy; }); });
        for (auto & d : devs) {
            for (auto & s : d.slots) {
                // loaded for a visit that never came
                s.released = std::max(s.released, s.used);
            }
        }
        failed = false;
    }

    void threads_end() {
        {
            std::lock_guard<std::mutex> lock(m);
            quit = true;
        }
        cv.notify_all();
        for (auto & d : devs) {
            if (d.th.joinable()) {
                d.th.join();
            }
            for (auto & s : d.slots) {
                ggml_backend_event_free(s.event);
                s.event = nullptr;
            }
            ggml_backend_buffer_free(d.host);
            d.host = nullptr;
        }
        quit = false;
    }
};

llama_weight_ring::llama_weight_ring() : pimpl(std::make_unique<impl>()) {}
llama_weight_ring::~llama_weight_ring() = default;

ggml_backend_buffer_t llama_weight_ring::alloc(ggml_context * ctx, ggml_backend_buffer_type_t buft) {
    const auto chunk  = ring_proc<ggml_backend_cuda_buffer_sparse_chunk_t> (buft, "ggml_backend_cuda_buffer_sparse_chunk");
    const auto create = ring_proc<ggml_backend_cuda_buffer_sparse_alloc_t> (buft, "ggml_backend_cuda_buffer_sparse_alloc");
    const auto commit = ring_proc<ggml_backend_cuda_buffer_sparse_commit_t>(buft, "ggml_backend_cuda_buffer_sparse_commit");
    if (!chunk || !create || !commit || chunk(buft) == 0) {
        return nullptr;
    }
    // (a tensor and its place)
    std::vector<std::pair<ggml_tensor *, size_t>> place;
    const size_t align = ggml_backend_buft_get_alignment(buft);
    size_t size = 0;
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
        if (t->data != nullptr || t->view_src != nullptr) {
            return nullptr;
        }
        place.emplace_back(t, size);
        size += GGML_PAD(ggml_backend_buft_get_alloc_size(buft, t), align);
    }
    ggml_backend_buffer_t buf = size > 0 ? create(buft, size) : nullptr;
    if (!buf) {
        return nullptr;
    }
    const size_t all[2] = { 0, size };
    bool ok = commit(buf, all, 1);
    for (const auto & [t, offs] : place) {
        ok = ok && ggml_backend_tensor_alloc(buf, t, (char *) ggml_backend_buffer_get_base(buf) + offs) == GGML_STATUS_SUCCESS;
    }
    if (!ok) {
        ggml_backend_buffer_free(buf);
        return nullptr;
    }
    return buf;
}

void llama_weight_ring::add(ggml_tensor * t, int il, const std::string & path, size_t offs) {
    auto & s = *pimpl;
    int id = -1;
    for (size_t i = 0; i < s.devs.size(); ++i) {
        id = s.devs[i].buf == t->buffer ? (int) i : id;
    }
    if (id < 0) {
        ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(t->buffer);
        id = (int) s.devs.size();
        s.devs.emplace_back();
        s.devs[id].buf   = t->buffer;
        s.devs[id].dev   = ggml_backend_buft_get_device(buft);
        s.devs[id].chunk = ring_proc<ggml_backend_cuda_buffer_sparse_chunk_t>(buft, "ggml_backend_cuda_buffer_sparse_chunk")(buft);
    }
    int ig = -1;
    for (size_t i = 0; i < s.groups.size(); ++i) {
        ig = s.groups[i].dev == id && s.groups[i].il == il ? (int) i : ig;
    }
    if (ig < 0) {
        ig = (int) s.groups.size();
        s.groups.emplace_back();
        s.groups[ig].dev = id;
        s.groups[ig].il  = il;
    }
    auto & g = s.groups[ig];
    const int f = path.empty() ? -1 : s.file(path);
    g.in_file = g.in_file && f >= 0 && il >= 0;
    if (f >= 0) {
        g.files[f].push_back({ t, offs });
    }
    s.group_of[t] = ig;
}

bool llama_weight_ring::use(ggml_backend_sched_t sched) {
    auto & s = *pimpl;
    if (s.refused || s.planned) {
        return !s.refused;
    }
    std::vector<int> visits;
    int n = ggml_backend_sched_get_weight_visits(sched, &s.cbs, nullptr, 0);
    if (n >= 0) {
        visits.resize(n);
        ggml_backend_sched_get_weight_visits(sched, &s.cbs, visits.data(), n);
    }
    s.refused = n < 0;
    for (const int g : visits) {
        s.groups[g].used = true;
    }
    return !s.refused;
}

void llama_weight_ring::plan() {
    auto & s = *pimpl;
    if (s.planned) {
        return;
    }
    s.make_plan();
    if (s.refused) {
        LLAMA_LOG_WARN("weight_ring: off, the graphs of this model read the weights of several layers at once\n");
    }
    for (const auto & d : s.devs) {
        LLAMA_LOG_INFO("weight_ring: %s: a large prompt pass can take %.0f MiB of the weights (%.0f MiB)\n",
                ggml_backend_dev_name(d.dev), d.gain/1048576.0, ggml_backend_buffer_get_size(d.buf)/1048576.0);
    }
}

bool llama_weight_ring::planned() const {
    return pimpl->planned;
}

size_t llama_weight_ring::gain(ggml_backend_dev_t dev) const {
    size_t res = 0;
    for (const auto & d : pimpl->devs) {
        res += d.dev == dev ? d.gain : 0;
    }
    return res;
}

size_t llama_weight_ring::missing(ggml_backend_dev_t dev) const {
    size_t res = 0;
    for (const auto & d : pimpl->devs) {
        res += d.dev == dev && d.shared ? d.gain : 0;
    }
    return res;
}

bool llama_weight_ring::on() const {
    return pimpl->on;
}

void llama_weight_ring::start() {
    auto & s = *pimpl;
    const int64_t t0 = ggml_time_us();
    for (auto & d : s.devs) {
        if (d.shared || d.slots.empty()) {
            continue;
        }
        std::vector<size_t> triples;
        for (auto & g : s.groups) {
            if (g.rings && &s.devs[g.dev] == &d && d.slots[g.slot].owner != &g - s.groups.data()) {
                const auto & own = s.groups[d.slots[g.slot].owner];
                triples.insert(triples.end(), { g.chunk*d.chunk, own.chunk*d.chunk, g.n_chunk*d.chunk });
                g.valid = false;
            }
        }
        const auto share = ring_proc<ggml_backend_cuda_buffer_sparse_share_t>(ggml_backend_buffer_get_type(d.buf), "ggml_backend_cuda_buffer_sparse_share");
        if (!share || !share(d.buf, triples.data(), triples.size()/3)) {
            throw std::runtime_error("the weights cannot share their memory");
        }
        for (auto & o : d.slots) {
            o.holds = s.groups[o.owner].valid ? o.owner : -1;
            o.used = o.released = -1;
            s.groups[o.owner].valid = false;
        }
        d.shared = true;
        s.on     = true;
    }
    s.t_start += ggml_time_us() - t0;
}

bool llama_weight_ring::stop() {
    auto & s = *pimpl;
    if (!s.on) {
        return true;
    }
    const int64_t t_start = ggml_time_us();
    s.threads_end();
    for (auto & d : s.devs) {
        if (!d.shared) {
            continue;
        }
        const auto commit = ring_proc<ggml_backend_cuda_buffer_sparse_commit_t>(ggml_backend_buffer_get_type(d.buf), "ggml_backend_cuda_buffer_sparse_commit");
        const size_t all[2] = { 0, ggml_backend_buffer_get_size(d.buf) };
        if (!commit(d.buf, all, 1)) {
            LLAMA_LOG_ERROR("weight_ring: no memory for the weights on %s, %.0f MiB\n", ggml_backend_dev_name(d.dev), d.gain/1048576.0);
            return false;
        }
        d.shared = false;
        for (const auto & o : d.slots) {
            s.groups[o.owner].valid = o.holds == o.owner;
        }
    }
    std::atomic<bool>   ok    { true };
    std::atomic<size_t> bytes { 0 };
    std::vector<std::thread> th;
    for (auto & d : s.devs) {
        th.emplace_back([&s, &d, &ok, &bytes] {
            for (auto & g : s.groups) {
                if (g.rings && !g.valid && &s.devs[g.dev] == &d && ok) {
                    s.host_alloc(d);
                    g.valid = s.load(d, g);
                    ok      = ok && g.valid;
                    for (const auto & r : g.runs) {
                        bytes += r.size;
                    }
                }
            }
        });
    }
    for (auto & t : th) {
        t.join();
    }
    for (auto & d : s.devs) {
        ggml_backend_buffer_free(d.host);
        d.host = nullptr;
    }
    const int64_t took = ggml_time_us() - t_start;
    s.t_stop += took;
    if (!ok) {
        return false;
    }
    s.on = false;
    LLAMA_LOG_INFO("weight_ring: all weights are back, %.1f GiB in %.1f s\n", bytes/1073741824.0, took/1e6);
    return true;
}

const ggml_backend_sched_weights * llama_weight_ring::callbacks() const {
    return &pimpl->cbs;
}

int64_t llama_weight_ring::waited_us() const {
    return pimpl->waited;
}

int64_t llama_weight_ring::start_us() const {
    return pimpl->t_start;
}

int64_t llama_weight_ring::stop_us() const {
    return pimpl->t_stop;
}
