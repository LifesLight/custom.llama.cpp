#include "server-playground.h"

#include "log.h"

#include "llama-playground.h"
#include "llama-vocab.h"

#include "playground-page.hpp"

#include <cpp-httplib/httplib.h>

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <condition_variable>
#include <set>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <optional>
#include <thread>

#include <fcntl.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>

int llama_server(int argc, char ** argv);

//
// the process
//

// no file can be created, changed or removed from here on (Landlock), except devices and /proc
static bool forbid_writes() {
    static constexpr uint64_t WRITE = 1u << 1, REMOVE = 3u << 5, MAKE = 127u << 7, REFER = 1u << 14, TRUNCATE = 1u << 15;
    const long abi = syscall(444 /* landlock_create_ruleset */, nullptr, 0, 1u);
    if (abi < 1) {
        return false;
    }
    const uint64_t access = WRITE | REMOVE | MAKE | (abi >= 2 ? REFER : 0) | (abi >= 3 ? TRUNCATE : 0);
    const int ruleset = (int) syscall(444, &access, sizeof(access), 0u);
    if (ruleset < 0) {
        return false;
    }
    for (const char * path : { "/dev", "/proc" }) {
        struct __attribute__((packed)) {
            uint64_t access;
            int32_t  fd;
        } rule = { access, open(path, O_PATH | O_CLOEXEC) };
        if (rule.fd >= 0) {
            syscall(445 /* landlock_add_rule */, ruleset, 1, &rule, 0u);
            close(rule.fd);
        }
    }
    const bool ok = prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) == 0 && syscall(446 /* landlock_restrict_self */, ruleset, 0u) == 0;
    close(ruleset);
    return ok;
}

static volatile sig_atomic_t g_child     = 0;
static volatile sig_atomic_t g_signalled = 0;

static int run_server(int argc, char ** argv) {
    if (!forbid_writes()) {
        fprintf(stderr, "playground: Landlock is not available, only the server itself keeps from writing files\n");
    }
    return llama_server(argc, argv);
}

int server_playground::run(int argc, char ** argv) {
    const char * env = getenv("LLAMA_PLAYGROUND_RETURN");
    const std::string back = env ? env : "";
    unsetenv("LLAMA_PLAYGROUND_RETURN");
    if (back.empty()) {
        return run_server(argc, argv); // started by hand
    }

    const pid_t child = fork();
    if (child == 0) {
        prctl(PR_SET_PDEATHSIG, SIGKILL);
        return run_server(argc, argv);
    }
    int status = -1;
    if (child > 0) {
        g_child = child;
        struct sigaction sa = {};
        sa.sa_handler = [](int sig) {
            g_signalled = 1;
            kill(g_child, sig);
        };
        sigaction(SIGTERM, &sa, nullptr);
        sigaction(SIGINT,  &sa, nullptr);
        while (waitpid(child, &status, 0) < 0 && errno == EINTR) {
        }
    }
    if (g_signalled) {
        return WIFEXITED(status) ? WEXITSTATUS(status) : 1;
    }
    std::string error;
    if (WIFSIGNALED(status)) {
        error = std::string("The playground crashed (") + strsignal(WTERMSIG(status)) + "), see the server log";
    } else if (status != 0) {
        error = "The playground ended with an error, see the server log";
    }
    fprintf(stderr, "playground: stopped, starting %s%s%s\n", back.c_str(), error.empty() ? "" : ": ", error.c_str());
    setenv("LLAMA_PLAYGROUND_ERROR", error.c_str(), 1);
    signal(SIGTERM, SIG_DFL);
    signal(SIGINT,  SIG_DFL);
    execv(back.c_str(), argv);
    fprintf(stderr, "playground: cannot start %s: %s\n", back.c_str(), strerror(errno));
    return 1;
}

//
// the playground
//

using id_prob = std::pair<llama_token, float>;

// the n most likely of the ids, the best first
static std::vector<id_prob> best_ids(const float * p, int n_ids, size_t n) {
    std::vector<id_prob> res;
    const auto less = [](const id_prob & a, const id_prob & b) { return a.second > b.second; };
    float cut = 0.0f;
    for (int beg = 0; beg < n_ids; beg += 64) {
        const int end = std::min(n_ids, beg + 64);
        float top = 0.0f;
        for (int i = beg; i < end; ++i) {
            top = p[i] > top ? p[i] : top;
        }
        if (top <= cut) {
            continue;
        }
        for (int i = beg; i < end; ++i) {
            if (p[i] > cut) {
                res.emplace_back(i, p[i]);
                std::push_heap(res.begin(), res.end(), less);
                if (res.size() > n) {
                    std::pop_heap(res.begin(), res.end(), less);
                    res.pop_back();
                }
                cut = res.size() == n ? res.front().second : 0.0f;
            }
        }
    }
    std::sort(res.begin(), res.end(), less);
    return res;
}

static std::vector<float> softmax(const float * logits, int n) {
    const float max = *std::max_element(logits, logits + n);
    std::vector<float> p(n);
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        p[i] = expf(logits[i] - max);
        sum += p[i];
    }
    for (auto & x : p) {
        x = (float) (x/sum);
    }
    return p;
}

struct server_playground::impl {
    static constexpr int N_MAX  = 4096; // tokens of an answer
    static constexpr int N_RUNS = 20;   // that a page can still load
    static constexpr int N_LENS = 8;    // tokens after every pass

    enum mode_t { LOADING, ARMED, PREFILL, READY, RUNNING, MEASURING };

    struct sampling {
        float temp  = 1.0f;
        float top_p = 1.0f;
        float min_p = 0.0f;
        int   top_k = 0;
    };

    struct request {
        bool                          measure = false;
        json                          edits;   // as the page sent them
        std::optional<llama_pg_edits> parsed;  // nothing: the model as trained
        bool                          prompt = false; // they apply to the prompt too
        sampling                      smpl;
        uint32_t                      seed  = 0;
        int                           n_max = 0;
        std::string                   start;   // the answer starts with this text...
        llama_tokens                  forced;  // ... or with these tokens
        std::string                   label;
    };

    struct run_state {
        int                id = 0;
        request            req;
        llama_tokens       toks;
        std::string        bytes; // of the text, that are not a whole character yet
        std::mt19937       rng;
        int64_t            t_start = 0;
        bool               checked = false;
        // measuring
        int                i_pass = -1; // -1: nothing skipped
        std::vector<std::vector<float>> base;
        double             dist = 0.0;
    };

    // ---- the main thread

    host                     h;
    const llama_vocab *      vocab = nullptr;
    llama_pg_model           model;
    std::atomic<mode_t>      mode { LOADING };
    std::atomic<bool>        held { false }; // a prompt waits for the model
    int                      id_task = -1;
    llama_token              last_token = LLAMA_TOKEN_NULL; // of the prompt, it is not in the KV
    struct row {
        llama_token                                id;
        const float *                              embd; // of a token of an image, else nullptr
        std::array<llama_pos, GGML_MROPE_SECTIONS> pos;
    };
    std::vector<row>         prompt;    // without it. empty: it cannot be computed again
    std::vector<media>       images;    // of the prompt, in its order
    int                      n_prompt = 0;
    llama_pos                pos = 0;
    bool                     fresh = false; // the prompt is locked, its state is not saved yet
    common_prompt_checkpoint ckpt;      // the parts of its state that cannot be cut back to it
    common_prompt_checkpoint recorded;  // all of its state, while the KV holds the prompt as edited layers computed it
    std::string              kv_edits;  // what computed the prompt in the KV: "" the model as trained, "?" unknown
    std::string              set_edits; // what llama_pg_set() has
    std::optional<run_state> run;
    int                      refill = -1; // tokens of the prompt that are computed again, -1: none are missing
    int64_t                  t_progress = 0;
    int                      n_runs = 0;
    int                      monitor_port = 0;

    // ---- the page

    httplib::Server          svr;
    std::thread              t_listen;
    std::atomic<bool>        stopping { false };
    std::atomic<bool>        cancel   { false };

    std::mutex               mtx;
    std::condition_variable  cv;
    std::vector<std::pair<int, std::string>> events; // run, message. a page gets all of them from the start
    int                      epoch = 0;
    std::optional<request>   next;
    bool                     record = false;
    std::atomic<bool>        drop { false };
    std::vector<bool>        named;     // the ids whose text the page has

    void emit(const std::string & text, int run = -1) {
        {
            std::lock_guard<std::mutex> lk(mtx);
            events.emplace_back(run, text);
        }
        cv.notify_all();
    }

    void emit(const json & data, int run = -1) {
        emit(data.dump_safe(), run);
    }

    void set_mode(mode_t m, const std::string & error = "") {
        static const char * names[] = { "loading", "armed", "prefill", "ready", "running", "measuring" };
        mode = m;
        emit(json {{"e", "mode"}, {"mode", names[m]}, {"error", error}});
    }

    std::string piece(llama_token id) const {
        return common_token_to_piece(vocab, id, true);
    }

    // sends the text of the ids that the page does not know yet
    void send_names(const std::vector<llama_token> & ids) {
        json d = json::object();
        named.resize(llama_vocab_n_tokens(vocab));
        for (const auto id : ids) {
            if (id >= 0 && !named[id]) {
                named[id] = true;
                d[std::to_string(id)] = piece(id);
            }
        }
        if (!d.empty()) {
            emit(json {{"e", "names"}, {"d", d}});
        }
    }

    static void add_num(std::string & out, float p) {
        char buf[24];
        // 1e-5 units
        snprintf(buf, sizeof(buf), "%d", (int) std::lround(std::clamp(std::isfinite(p) ? p : 0.0f, 0.0f, 1.0f)*1e5f));
        out += buf;
    }

    // ---- what the page asks for

    llama_pg_edits parse_edits(const json & data) const {
        llama_pg_edits res;
        const auto pick = [](const std::string & s) {
            return s == "rnd" ? LLAMA_PG_RANDOM : s == "skip" || s == "new" ? LLAMA_PG_OTHER : LLAMA_PG_BEST;
        };
        std::map<int, int> copies;
        for (const auto & r : data.at("rows")) {
            llama_pg_pass p;
            p.visit = r.at("v").get<int>();
            if (p.visit < 0 || p.visit >= (int) model.rows.size()) {
                throw std::runtime_error("no such layer");
            }
            const auto & row = model.rows[p.visit];
            p.round    = r.value("round", row.round);
            p.copy     = copies[p.visit]++;
            p.attn     = std::clamp(r.value("a", 1.0f), 0.0f, 10.0f);
            p.ffn      = std::clamp(r.value("f", 1.0f), 0.0f, 10.0f);
            if (!row.dense) {
                const int x = r.value("x", 0);
                p.n_expert = x == model.n_expert_used ? 0 : std::clamp(x, 0, std::min(32, model.n_expert));
                p.experts  = pick(r.value("w", std::string("best")));
            }
            p.indexer  = r.value("ix", row.indexer);
            p.n_rows   = std::max(0, r.value("k", 0));
            p.engram      = std::clamp(r.value("e", 1.0f), 0.0f, 10.0f);
            p.engram_open = r.value("g", 0) != 0;
            if (!model.full && p.attn != p.ffn) {
                p.attn = p.ffn;
            }
            res.passes.push_back(p);
        }
        if (res.passes.empty() || res.passes.size() > LLAMA_PG_MAX_TIMES*model.rows.size()) {
            throw std::runtime_error(string_format("too many layers, at most %zu times as many as the model has", LLAMA_PG_MAX_TIMES));
        }
        if (!model.full) {
            for (size_t i = 0; i < res.passes.size(); ++i) {
                if (res.passes[i].visit != (int) i || res.passes.size() != model.rows.size()) {
                    throw std::runtime_error("the layers of this model cannot change places");
                }
            }
        }
        for (const auto & q : data.at("ixs")) {
            llama_pg_indexer ix;
            const int l = q.at("l").get<int>();
            const int k = q.value("k", model.n_top_k);
            ix.n_rows     = k == model.n_top_k ? -1 : std::max(0, k);
            ix.pick       = pick(q.value("how", std::string("best")));
            ix.n_blocks   = l == model.block_indexer ? std::max(0, q.value("blk", 0)) : 0;
            ix.n_blocks   = ix.n_blocks == model.n_blocks ? 0 : ix.n_blocks;
            ix.all_blocks = q.value("all", false);
            if (ix.n_rows >= 0 || ix.pick != LLAMA_PG_BEST || ix.n_blocks > 0 || ix.all_blocks) {
                res.indexers[l] = ix;
            }
        }
        res.gate_open = data.value("gate", 0) != 0;
        return res;
    }

    bool as_trained(const llama_pg_edits & e) const {
        if (!e.indexers.empty() || e.gate_open || e.passes.size() != model.rows.size()) {
            return false;
        }
        for (size_t i = 0; i < e.passes.size(); ++i) {
            const auto & p = e.passes[i];
            if (p.visit != (int) i || p.attn != 1.0f || p.ffn != 1.0f || p.n_expert > 0 || p.experts != LLAMA_PG_BEST ||
                    p.indexer != model.rows[i].indexer || p.n_rows > 0 || p.engram != 1.0f || p.engram_open) {
                return false;
            }
        }
        return true;
    }

    request parse_request(const json & data, bool measure) const {
        request r;
        r.measure = measure;
        r.edits   = data.at("edits");
        auto e = parse_edits(r.edits);
        if (!as_trained(e)) {
            r.parsed = std::move(e);
        }
        r.prompt     = r.parsed && !measure && data.value("prompt", false);
        r.smpl.temp  = data.value("temp",  1.0f);
        r.smpl.top_p = data.value("top_p", 1.0f);
        r.smpl.min_p = data.value("min_p", 0.0f);
        r.smpl.top_k = data.value("top_k", 0);
        r.seed       = data.contains("seed") && data.at("seed").is_number() ? data.at("seed").get<uint32_t>() : std::random_device{}();
        r.start      = data.value("start", std::string());
        r.label      = data.value("label", std::string());
        if (data.contains("tokens")) {
            for (const auto & t : data.at("tokens")) {
                const int id = t.get<int>();
                if (id < 0 || id >= llama_vocab_n_tokens(vocab)) {
                    throw std::runtime_error("no such token");
                }
                r.forced.push_back(id);
            }
        }
        r.n_max = std::clamp(data.value("n", 400), r.forced.empty() ? 1 : 0, N_MAX); // (0: only the given tokens)
        return r;
    }

    // ---- the KV

    uint32_t n_cells() const {
        return std::min<uint32_t>(llama_n_ctx_seq(h.ctx), n_prompt + N_MAX + 64);
    }

    static std::string key_of(const request & r) {
        return r.parsed ? r.edits.dump_safe() : "";
    }

    // the sequence ends with the prompt again
    void rewind() {
        if (!ckpt.load_tgt(h.ctx, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY)) {
            throw std::runtime_error("the state of the prompt cannot be restored");
        }
        if (!llama_memory_seq_rm(llama_get_memory(h.ctx), 0, pos, -1)) {
            throw std::runtime_error("the KV cannot go back to the end of the prompt");
        }
    }

    void save_prompt_state() {
        ckpt.clear();
        ckpt.update_pos(n_prompt, llama_memory_seq_pos_min(llama_get_memory(h.ctx), 0), llama_memory_seq_pos_max(llama_get_memory(h.ctx), 0));
        ckpt.update_tgt(h.ctx, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
    }

    // before the prompt is computed again with edits, if there is RAM for it: else it is computed again after them, too
    void keep_recorded() {
        rewind();
        const size_t size = llama_state_seq_get_size_ext(h.ctx, 0, 0);
        size_t avail = 0;
        std::ifstream meminfo("/proc/meminfo");
        for (std::string line; std::getline(meminfo, line); ) {
            if (sscanf(line.c_str(), "MemAvailable: %zu kB", &avail) == 1) {
                break;
            }
        }
        if (size/1024 > avail/2) {
            LOG_WRN("playground: no RAM to keep the recorded prompt (%.0f MiB)\n", size/1048576.0);
            return;
        }
        recorded.update_tgt(h.ctx, 0, 0);
        LOG_INF("playground: keeps the recorded prompt in RAM (%.0f MiB)\n", size/1048576.0);
    }

    // 0, or an error of llama_process()
    int decode(const row * rows, int n, bool output) {
        const size_t n_embd = llama_model_n_embd_inp(llama_get_model(h.ctx));
        common_batch batch(h.ctx, n);
        for (int i = 0; i < n; ++i) {
            const auto & r = rows[i];
            if (r.embd) {
                batch.add_embd({ r.embd, 1, n_embd }, r.pos.data(), 0, output && i + 1 == n);
            } else {
                batch.add(r.id, r.pos[0], 0, output && i + 1 == n);
            }
        }
        return llama_process(h.ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
    }

    // ---- runs

    void start_run(request && req) {
        run_state r;
        r.id  = req.measure ? 0 : ++n_runs;
        r.req = std::move(req);

        if (!r.req.start.empty()) {
            const auto toks = common_tokenize(vocab, r.req.start, false, true);
            r.req.forced.insert(r.req.forced.end(), toks.begin(), toks.end());
        }
        r.req.n_max = std::min<int>({ r.req.n_max + (int) r.req.forced.size(), N_MAX, (int) llama_n_ctx_seq(h.ctx) - n_prompt - 1 });
        r.rng.seed(r.req.seed);
        r.t_start = ggml_time_us();
        run = std::move(r);

        if (run->req.measure) {
            emit(json {{"e", "heat"}, {"n", (int) (run->req.parsed ? run->req.parsed->passes.size() : model.rows.size())}});
        } else {
            // the page can still load the newest runs
            {
                std::lock_guard<std::mutex> lk(mtx);
                for (auto & [id, text] : events) {
                    if (id > 0 && id <= n_runs - N_RUNS) {
                        text.clear();
                    }
                }
            }
            emit(json {{"e", "run"}, {"id", run->id}, {"label", run->req.label}, {"edits", run->req.edits}, {"prompt", run->req.prompt},
                    {"forced", run->req.forced.size()}, {"seed", run->req.seed}}, run->id);
        }
        set_mode(run->req.measure ? MEASURING : RUNNING);

        const std::string want = run->req.prompt ? key_of(run->req) : "";
        // (the repeated layers have a KV of their own, llama_pg_set() starts it empty)
        if (want != kv_edits || (!want.empty() && want != set_edits)) {
            if (prompt.empty()) {
                throw std::runtime_error("this model reads images in a way that cannot be repeated here");
            }
            if (kv_edits.empty()) {
                keep_recorded();
            }
            kv_edits = "?";
            llama_memory_seq_rm(llama_get_memory(h.ctx), 0, -1, -1);
            if (want.empty() && recorded.data_tgt.size() > 0) {
                if (!recorded.load_tgt(h.ctx, 0, 0)) {
                    throw std::runtime_error("the recorded prompt cannot be restored, record it again");
                }
                recorded.clear();
                save_prompt_state();
                kv_edits = "";
                return;
            }
            llama_playground::get().rng.seed(run->req.seed);
            llama_pg_set(h.ctx, run->req.prompt ? &*run->req.parsed : nullptr, false, n_cells());
            set_edits = "?";
            refill = 0;
        }
    }

    void refill_step() {
        int n = std::min<int>(llama_n_batch(h.ctx), (int) prompt.size() - refill);
        for (const auto & m : images) { // one batch per image, if it fits
            const int beg = (int) m.start - refill;
            if (beg > 0 && beg < n && beg + (int) m.pos.size() > n) {
                n = beg;
            }
        }
        const int rc = decode(prompt.data() + refill, n, false);
        if (rc != 0) {
            refill = -1;
            if (cancel) {
                return end_run("cancel");
            }
            throw std::runtime_error("the prompt cannot be computed with these edits, see the server log");
        }
        refill += n;
        emit(json {{"e", "progress"}, {"n", refill}, {"total", prompt.size()}});
        if (refill < (int) prompt.size()) {
            return;
        }
        refill = -1;
        save_prompt_state();
        if (run->req.prompt) {
            llama_pg_own_save(h.ctx);
            set_edits = key_of(run->req);
            llama_pg_lens_set(h.ctx, true);
        }
        kv_edits = run->req.prompt ? key_of(run->req) : "";
    }

    // the KV holds the prompt, the next decodes run the edits
    void begin_answer() {
        rewind();
        const std::string key = key_of(run->req);
        if (set_edits != key) {
            llama_pg_set(h.ctx, run->req.parsed ? &*run->req.parsed : nullptr, true, n_cells());
            set_edits = key;
        }
        if (run->req.prompt) {
            llama_pg_own_load(h.ctx);
        } else {
            llama_pg_own_copy(h.ctx);
        }
        llama_playground::get().rng.seed(run->req.seed);
    }

    llama_token sample(const std::vector<float> & p, const std::vector<id_prob> & best) {
        const auto & s = run->req.smpl;
        if (s.temp <= 0.0f || s.top_k == 1) {
            return best[0].first;
        }
        std::vector<id_prob> cand;
        const float cut = best[0].second*s.min_p;
        for (int i = 0; i < (int) p.size(); ++i) {
            if (p[i] > 0.0f && p[i] >= cut) {
                cand.emplace_back(i, p[i]);
            }
        }
        if (s.top_k > 0 || s.top_p < 1.0f) {
            std::sort(cand.begin(), cand.end(), [](const id_prob & a, const id_prob & b) { return a.second > b.second; });
            if (s.top_k > 0 && (int) cand.size() > s.top_k) {
                cand.resize(s.top_k);
            }
            double sum = 0.0;
            for (size_t i = 0; i < cand.size(); ++i) {
                sum += cand[i].second;
                if (sum >= s.top_p) {
                    cand.resize(i + 1);
                }
            }
        }
        std::vector<double> w;
        for (const auto & c : cand) {
            w.push_back(pow(c.second/best[0].second, 1.0/s.temp));
        }
        return cand[std::discrete_distribution<size_t>(w.begin(), w.end())(run->rng)].first;
    }

    // the next token of the run: its input is the last one of the prompt, or of the answer
    std::vector<float> next_token() {
        const row in = { run->toks.empty() ? last_token : run->toks.back(), nullptr, { pos + (llama_pos) run->toks.size() } };
        const int rc = decode(&in, 1, true);
        if (rc != 0) {
            if (!cancel) {
                throw std::runtime_error("the edited model cannot be computed, see the server log");
            }
            return {};
        }
        const float * logits = llama_get_logits_ith(h.ctx, -1);
        return softmax(logits, llama_vocab_n_tokens(vocab));
    }

    void run_step() {
        if (run->toks.empty()) {
            begin_answer();
        }
        const int  n      = (int) run->toks.size();
        const bool forced = n < (int) run->req.forced.size();
        const std::vector<float> p = next_token();
        if (p.empty() || cancel) { // (without the tokens after every layer, if they were not computed any more)
            return end_run("cancel");
        }
        const auto best = best_ids(p.data(), (int) p.size(), 12);
        if (best.empty()) {
            throw std::runtime_error("the edited model gives no numbers any more (NaN)");
        }
        const llama_token tok = forced ? run->req.forced[n] : sample(p, best);
        run->toks.push_back(tok);
        send_token(n, tok, forced, p, best);
        if (llama_vocab_is_eog(vocab, tok) && !forced) {
            end_run("eog");
        } else if ((int) run->toks.size() >= run->req.n_max) {
            end_run("length");
        }
    }

    void send_token(int n, llama_token tok, bool forced, const std::vector<float> & p, std::vector<id_prob> cand) {
        const auto & lens = llama_playground::get().result;
        const int n_ids = std::min(lens.n_vocab, (int) p.size());
        if (std::none_of(cand.begin(), cand.end(), [&](const id_prob & c) { return c.first == tok; })) {
            cand.back() = { tok, p[tok] };
        }
        std::vector<llama_token> ids;
        const auto pairs = [&](const std::vector<id_prob> & v) {
            std::string s = "[";
            for (const auto & [id, x] : v) {
                s += (s.size() > 1 ? "," : "") + std::to_string(id) + ",";
                add_num(s, x);
                ids.push_back(id);
            }
            return s + "]";
        };

        // whole characters only: the token that completes one shows it
        run->bytes += piece(tok);
        const size_t n_whole = validate_utf8(run->bytes);
        const std::string text = run->bytes.substr(0, n_whole);
        run->bytes.erase(0, n_whole);

        std::string s = "{\"e\":\"tok\",\"r\":" + std::to_string(run->id) + ",\"i\":" + std::to_string(n) + ",\"t\":" + std::to_string(tok) +
            ",\"s\":" + json::make(text).dump_safe() + (forced ? ",\"f\":1" : "") + ",\"c\":" + pairs(cand);

        if (lens.n_pass > 0) {
            // the chosen token and the two best others, through all passes
            std::vector<llama_token> track = { tok };
            for (const auto & c : cand) {
                if (c.first != tok && track.size() < 3) {
                    track.push_back(c.first);
                }
            }
            s += ",\"k\":[";
            for (size_t k = 0; k < track.size(); ++k) {
                s += (k ? ",[" : "[") + std::to_string(track[k]);
                for (int i = 0; i < lens.n_pass; ++i) {
                    s += ",";
                    add_num(s, lens.probs[(size_t) i*lens.n_vocab + track[k]]);
                }
                s += "]";
            }
            s += "],\"l\":[";
            for (int i = 0; i < lens.n_pass; ++i) {
                s += (i ? "," : "") + pairs(best_ids(lens.probs + (size_t) i*lens.n_vocab, n_ids, N_LENS));
            }
            s += "],\"x\":[";
            for (int i = 0; i < lens.n_pass; ++i) {
                s += i ? ",[" : "[";
                for (size_t j = 0; j < lens.experts[i].size(); ++j) {
                    s += (j ? "," : "") + std::to_string(lens.experts[i][j]);
                }
                s += "]";
            }
            s += "]";

            // after the last pass it has to be the real answer
            const float * last = lens.probs + (size_t) (lens.n_pass - 1)*lens.n_vocab;
            if (!run->checked && std::fabs(last[cand[0].first] - p[cand[0].first]) > 0.02f) {
                run->checked = true;
                LOG_WRN("playground: the token after the last layer has p = %.4f, the answer %.4f\n", last[cand[0].first], p[cand[0].first]);
                s += ",\"off\":1";
            }
        }
        send_names(ids);
        emit(s + "}", run->id);
    }

    void end_run(const std::string & why, const std::string & error = "") {
        const double secs = (ggml_time_us() - run->t_start)/1e6;
        if (!run->req.measure) {
            emit(json {{"e", "end"}, {"id", run->id}, {"why", why}, {"error", error}}, run->id);
            LOG_INF("playground: run %d (%s): %zu tokens in %.1f s, %s%s%s\n", run->id, run->req.label.c_str(), run->toks.size(), secs,
                    why.c_str(), error.empty() ? "" : ": ", error.c_str());
        } else {
            LOG_INF("playground: measured the layers in %.1f s, %s%s%s\n", secs, why.c_str(), error.empty() ? "" : ": ", error.c_str());
            set_edits = "?";
        }
        run.reset();
        refill = -1;
        set_mode(READY, error);
    }

    // which layers matter: how far the next tokens move when a pass is skipped, over the first tokens of an answer
    void measure_step() {
        auto & r = *run;
        const int n_tok = (int) r.req.forced.size();
        if (r.toks.empty()) {
            rewind();
            llama_pg_edits e = r.req.parsed ? *r.req.parsed : llama_pg_edits {};
            if (!r.req.parsed) {
                for (const auto & row : model.rows) {
                    llama_pg_pass p;
                    p.visit   = row.visit;
                    p.round   = row.round;
                    p.indexer = row.indexer;
                    e.passes.push_back(p);
                }
            }
            if (r.i_pass >= 0) {
                e.passes[r.i_pass].attn = e.passes[r.i_pass].ffn = 0.0f;
            }
            llama_pg_set(h.ctx, &e, false, n_cells(), r.i_pass < 0);
            llama_pg_own_copy(h.ctx);
            llama_playground::get().rng.seed(r.req.seed);
            set_edits = "?";
            r.dist = 0.0;
        }
        const int n = (int) r.toks.size();
        std::vector<float> p = next_token();
        if (p.empty()) {
            return end_run("cancel");
        }
        if (r.i_pass < 0) {
            r.base.push_back(std::move(p));
        } else {
            double d = 0.0;
            for (size_t i = 0; i < p.size(); ++i) {
                d += std::fabs((double) p[i] - r.base[n][i]);
            }
            r.dist += std::isfinite(d) ? d/2.0 : 1.0;
        }
        r.toks.push_back(n < n_tok ? r.req.forced[n] : 0);
        if ((int) r.toks.size() <= n_tok) {
            return;
        }
        const int n_pass = (int) (r.req.parsed ? r.req.parsed->passes.size() : model.rows.size());
        if (r.i_pass >= 0) {
            emit(json {{"e", "heat"}, {"i", r.i_pass}, {"v", r.dist/(n_tok + 1)}});
        }
        r.toks.clear();
        // a pass that is off already changes nothing
        do {
            ++r.i_pass;
        } while (r.i_pass < n_pass && r.req.parsed && r.req.parsed->passes[r.i_pass].off());
        if (r.i_pass >= n_pass) {
            end_run("done");
        }
    }

    bool step() {
        if (*h.terminating) {
            return false;
        }
        bool rec = false;
        {
            std::lock_guard<std::mutex> lk(mtx);
            rec = std::exchange(record, false);
        }
        if (drop.exchange(false) || rec) {
            fresh = false;
            if (run) {
                end_run("cancel");
            }
            llama_pg_set(h.ctx, nullptr, false, 0);
            h.clear();
            arm();
            return false;
        }
        try {
            if (fresh) {
                fresh = false;
                llama_set_sampler(h.ctx, 0, nullptr);
                save_prompt_state();
                set_mode(READY);
            }
            if (run && cancel) {
                end_run("cancel");
            }
            if (!run) {
                std::optional<request> req;
                {
                    std::lock_guard<std::mutex> lk(mtx);
                    req.swap(next);
                    cancel = false;
                }
                if (!req) {
                    return false;
                }
                start_run(std::move(*req));
            }
            if (refill >= 0) {
                refill_step();
            } else if (run->req.measure) {
                measure_step();
            } else {
                run_step();
            }
        } catch (const std::exception & e) {
            set_edits = "?";
            LOG_ERR("playground: %s\n", e.what());
            if (run) {
                end_run("error", e.what());
            } else {
                set_mode(READY, e.what());
            }
        }
        std::lock_guard<std::mutex> lk(mtx);
        return run || next || record;
    }

    // the next prompt is recorded
    void arm() {
        {
            std::lock_guard<std::mutex> lk(mtx);
            events.clear();
            epoch++;
            next.reset();
        }
        named.clear();
        n_runs    = 0;
        id_task   = -1;
        kv_edits  = "";
        set_edits = "?";
        ckpt.clear();
        recorded.clear();
        emit_model();
        set_mode(ARMED);
    }

    void emit_model() {
        json rows = json::array();
        for (const auto & r : model.rows) {
            const std::string sec = r.round > 0 ? "r" + std::to_string(r.round) : model.block_indexer >= 0 ? r.section == 0 ? "Encoder" : "Decoder" :
                r.section == 0 ? "a" : "z";
            rows.push_back(json {{"v", r.visit}, {"l", r.layer}, {"round", r.round}, {"dense", r.dense}, {"lin", r.linear}, {"win", r.window},
                    {"idx", r.indexer}, {"kv", r.kv}, {"engram", r.engram}, {"sec", sec}});
        }
        emit(json {{"e", "model"}, {"name", model.name}, {"arch", model.arch}, {"full", model.full}, {"rows", rows}, {"exp", model.n_expert_used},
                {"nexp", model.n_expert}, {"k", model.n_top_k}, {"streams", model.n_streams}, {"blkix", model.block_indexer}, {"blk", model.n_blocks},
                {"monitor", monitor_port}});
    }

    // ---- the page

    // the next messages for a page that has seen n of them, false: close the connection
    bool message(int & ep, size_t & n, std::string & out) {
        std::unique_lock<std::mutex> lk(mtx);
        const auto more = [&]() { return stopping || ep != epoch || n < events.size(); };
        if (!cv.wait_for(lk, std::chrono::seconds(5), more)) {
            out = ": ping\n\n";
            return true;
        }
        if (stopping && ep == epoch && n >= events.size()) {
            return false;
        }
        if (ep != epoch) {
            ep = epoch;
            n  = 0;
            out = "data: {\"e\":\"hello\"}\n\n";
        }
        for (; n < events.size() && out.size() < (1u << 20); ++n) {
            if (!events[n].second.empty()) {
                out += "data: " + events[n].second + "\n\n";
            }
        }
        if (out.empty()) {
            out = ": ping\n\n";
        }
        return true;
    }

    void ask(const httplib::Request & req, httplib::Response & res, bool measure) {
        try {
            if (mode < READY) {
                throw std::runtime_error("there is no recorded prompt yet");
            }
            auto r = parse_request(json::parse(req.body), measure);
            {
                std::lock_guard<std::mutex> lk(mtx);
                next   = std::move(r);
                cancel = true; // what runs now
            }
            h.wake();
            res.set_content("{}", "application/json");
        } catch (const std::exception & e) {
            res.status = 400;
            res.set_content(json {{"error", e.what()}}.dump_safe(), "application/json");
        }
    }

    void routes() {
        svr.new_task_queue = [] { return new httplib::ThreadPool(8); };
        svr.set_pre_routing_handler([](const httplib::Request & req, httplib::Response & res) {
            if (req.method == "GET" || req.has_header("X-Playground")) { // see server-playground-switch.cpp
                return httplib::Server::HandlerResponse::Unhandled;
            }
            res.status = 403;
            return httplib::Server::HandlerResponse::Handled;
        });
        svr.Get("/", [](const httplib::Request &, httplib::Response & res) {
            res.set_content((const char *) playground_page, sizeof(playground_page), "text/html; charset=utf-8");
        });
        svr.Get("/api/state", [](const httplib::Request &, httplib::Response & res) {
            res.set_content("{\"mode\":\"on\"}", "application/json");
        });
        svr.Get("/api/events", [this](const httplib::Request &, httplib::Response & res) {
            res.set_header("Cache-Control", "no-cache");
            auto ep = std::make_shared<int>(-1);
            auto n  = std::make_shared<size_t>(0);
            res.set_chunked_content_provider("text/event-stream", [this, ep, n](size_t, httplib::DataSink & sink) {
                std::string out;
                return message(*ep, *n, out) && sink.write(out.data(), out.size());
            });
        });
        svr.Post("/api/run",     [this](const httplib::Request & req, httplib::Response & res) { ask(req, res, false); });
        svr.Post("/api/measure", [this](const httplib::Request & req, httplib::Response & res) { ask(req, res, true); });
        svr.Post("/api/cancel", [this](const httplib::Request &, httplib::Response & res) {
            cancel = true;
            res.set_content("{}", "application/json");
        });
        svr.Post("/api/record", [this](const httplib::Request &, httplib::Response & res) {
            if (mode >= READY) {
                {
                    std::lock_guard<std::mutex> lk(mtx);
                    record = true;
                    cancel = true;
                }
                h.wake();
            } else if (mode == PREFILL) {
                drop = true;
            }
            res.set_content("{}", "application/json");
        });
        svr.Post("/api/stop", [this](const httplib::Request &, httplib::Response & res) {
            LOG_INF("playground: stopped by its page\n");
            res.set_content("{}", "application/json");
            // there is nothing to save, and the main thread can be busy for long
            std::thread([] {
                std::this_thread::sleep_for(std::chrono::milliseconds(300));
                common_log_flush(common_log_main());
                _exit(0);
            }).detach();
        });
    }
};

server_playground::server_playground() : pimpl(new impl) {}
server_playground::~server_playground() = default;

server_playground & server_playground::get() {
    static auto * pg = new server_playground(); // its threads may outlive main()
    return *pg;
}

void server_playground::patch(common_params & params) {
    speculative        = params.speculative;
    params.playground_n_rs_seq = speculative.need_n_rs_seq();
    params.speculative = {};
    params.speculative.draft.adaptive_state = "none";
    params.n_parallel         = 1;
    params.prefill_timing_state.clear();
    params.can_suspend        = false;
    params.resume_hook.clear();
    params.sleep_idle_seconds = -1;
    params.cache_ram_mib      = 0;
    params.cache_idle_slots   = false;
    params.sampling.backend_sampling = false;
    if (!params.cache_disk_path.empty() && access(params.cache_disk_path.c_str(), R_OK) != 0) {
        params.cache_disk_path.clear(); // there is none yet
    }

    // room for the KV of repeated layers, the tokens after every layer and larger graphs
    const char * env = getenv("LLAMA_MOE_HOT_HEADROOM_MIB");
    setenv("LLAMA_MOE_HOT_HEADROOM_MIB", std::to_string((env ? atoi(env) : 256) + 512).c_str(), 1);
}

bool server_playground::start(const common_params & params) {
    auto & p = *pimpl;
    p.monitor_port = params.monitor_port;
    p.set_mode(impl::LOADING);
    p.routes();
    if (!p.svr.bind_to_port(params.playground_host, params.playground_port)) {
        LOG_ERR("playground: failed to bind %s:%d\n", params.playground_host.c_str(), params.playground_port);
        return false;
    }
    p.t_listen = std::thread([&p] { p.svr.listen_after_bind(); });
    LOG_INF("playground: listening on http://%s:%d/\n", params.playground_host.c_str(), params.playground_port);
    return true;
}

void server_playground::stop() {
    auto & p = *pimpl;
    if (!p.stopping) {
        LOG_INF("playground: ended by a signal\n");
        p.emit(json {{"e", "ended"}});
    }
    {
        std::lock_guard<std::mutex> lk(p.mtx);
        p.stopping = true;
    }
    p.cv.notify_all();
    p.svr.stop();
    if (p.t_listen.joinable()) {
        p.t_listen.join();
    }
}

bool server_playground::hold(const std::string & path, const std::atomic<bool> & ready) {
    static const std::set<std::string> prompts = {
        "/completion", "/completions", "/v1/completions", "/chat/completions", "/v1/chat/completions", "/responses", "/v1/responses", "/v1/messages",
    };
    auto & p = *pimpl;
    if (prompts.count(path) == 0 || p.held.exchange(true)) {
        return false;
    }
    LOG_INF("playground: got the prompt, it waits for the model\n");
    if (p.mode == impl::LOADING) {
        p.emit(json {{"e", "mode"}, {"mode", "loading"}, {"error", ""}, {"held", true}});
    }
    std::unique_lock<std::mutex> lk(p.mtx);
    while (!ready && !p.stopping) {
        p.cv.wait_for(lk, std::chrono::milliseconds(50));
    }
    return ready;
}

void server_playground::attach(host h) {
    auto & p = *pimpl;
    p.h     = std::move(h);
    p.vocab = llama_model_get_vocab(llama_get_model(p.h.ctx));
    p.model = llama_pg_describe(llama_get_model(p.h.ctx));
    p.arm();
}

const char * server_playground::take(server_task & task) {
    auto & p = *pimpl;
    switch (task.type) {
        case SERVER_TASK_TYPE_CANCEL:
            if (p.mode == impl::PREFILL && task.id_target == p.id_task) {
                p.set_mode(impl::ARMED); // its sender gave up
            }
            return nullptr;
        case SERVER_TASK_TYPE_CONTROL:
        case SERVER_TASK_TYPE_NEXT_RESPONSE:
        case SERVER_TASK_TYPE_METRICS:
        case SERVER_TASK_TYPE_SLOT_GET:
        case SERVER_TASK_TYPE_GET_LORA:
            return nullptr;
        case SERVER_TASK_TYPE_COMPLETION:
            break;
        default:
            return "The server is busy: it runs the playground";
    }
    if (task.id == p.id_task) {
        return nullptr; // it was deferred
    }
    if (p.mode != impl::ARMED || task.tokens.size() < 2 || task.tokens[task.tokens.size() - 1] == LLAMA_TOKEN_NULL) {
        return "The server is busy: it runs the playground";
    }
    // it runs with the first token of every answer, so that edits apply to it
    p.last_token = task.tokens[task.tokens.size() - 1];
    task.tokens.keep_first(task.tokens.size() - 1);
    p.id_task = task.id;
    const auto & s = task.params.sampling;
    p.emit(json {{"e", "sampling"}, {"temp", s.temp}, {"top_p", s.top_p}, {"min_p", s.min_p}, {"top_k", s.top_k}});
    p.drop = false;
    p.set_mode(impl::PREFILL);
    return nullptr;
}

void server_playground::progress(int n, int n_total) {
    auto & p = *pimpl;
    if (p.mode == impl::PREFILL && ggml_time_us() - p.t_progress > 200000) {
        p.t_progress = ggml_time_us();
        p.emit(json {{"e", "progress"}, {"n", n}, {"total", n_total}});
    }
}

void server_playground::lock(const server_tokens & tokens, std::vector<media> images) {
    auto & p = *pimpl;
    p.images = std::move(images);
    p.prompt.clear();
    if (p.images.size() == tokens.n_media()) {
        const size_t n_embd = llama_model_n_embd_inp(llama_get_model(p.h.ctx));
        p.prompt.reserve(tokens.size());
        auto next = p.images.begin();
        for (llama_pos pos = 0; p.prompt.size() < tokens.size(); ) {
            if (next != p.images.end() && next->start == p.prompt.size()) {
                for (size_t i = 0; i < next->pos.size(); ++i) {
                    p.prompt.push_back({ LLAMA_TOKEN_NULL, next->embd->data() + i*n_embd, next->pos[i] });
                }
                pos = next->pos_end;
                ++next;
            } else {
                p.prompt.push_back({ tokens[p.prompt.size()], nullptr, { pos } });
                ++pos;
            }
        }
    }
    p.n_prompt = (int) tokens.size();
    p.pos      = tokens.pos_next();
    p.kv_edits = "";
    p.fresh    = true;
    llama_set_abort_callback(p.h.ctx, [](void * data) {
        const auto & p = *(const impl *) data;
        return (p.cancel && p.mode >= impl::RUNNING) || *p.h.terminating;
    }, &p);

    // the end of the prompt, for the page
    llama_tokens tail;
    for (size_t i = tokens.size(); i-- > 0 && tail.size() < 60 && tokens[i] != LLAMA_TOKEN_NULL; ) {
        tail.insert(tail.begin(), tokens[i]);
    }
    tail.push_back(p.last_token);
    p.emit(json {{"e", "prompt"}, {"n", p.n_prompt + 1}, {"again", !p.prompt.empty()}, {"tail", common_detokenize(p.vocab, tail, true)}});
    LOG_INF("playground: recorded a prompt of %d tokens\n", p.n_prompt + 1);
}

void server_playground::failed(int id_task, const std::string & error) {
    auto & p = *pimpl;
    if (p.mode == impl::PREFILL && id_task == p.id_task && !p.fresh) {
        p.set_mode(impl::ARMED, p.drop.exchange(false) ? "" : error);
    }
}

bool server_playground::dropped() {
    return pimpl->mode == impl::PREFILL && pimpl->drop;
}

bool server_playground::locked() const {
    return pimpl->mode >= impl::READY || pimpl->fresh;
}

bool server_playground::step() {
    return pimpl->step();
}
