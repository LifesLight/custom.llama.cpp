#include "server-context.h"
#include "../../src/llama-ext.h" // staging API: llama_kv_grow_due
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <unordered_set>
#include "base64.hpp"
#include "server-chat.h"
#include "server-cache.h"
#include "server-common.h"
#include "server-decision.h"
#include "server-http.h"
#include "server-task.h"
#include "server-queue.h"
#include "server-realtime.h"
#include "server-prefill-plan.h"
#include "server-schema.h"
#include "server-slot-sched.h"
#include "server-stream.h"
#ifdef LLAMA_PLAYGROUND
#include "server-playground.h"
#endif

#include "build-info.h"
#include "common.h"
#include "fit.h"
#include "llama.h"
#include "../../src/llama-ext.h" // staging API: llama_get_embeddings_pool_span
#include "log.h"
#include "sampling.h"
#include "speculative.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include "base64.hpp"

#include <algorithm>
#include <cstddef>
#include <cinttypes>
#include <deque>
#include <exception>
#include <list>
#include <memory>
#include <numeric>
#include <filesystem>
#include <random>
#include <utility>
#include <fstream>

#if defined(__linux__)
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstring>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

// fix problem with std::min and std::max
#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#   define NOMINMAX
#endif
#include <windows.h>
#endif

constexpr int HTTP_POLLING_SECONDS = 1;

#if defined(__linux__)
static bool server_run_resume_hook(std::vector<std::string> & args, int timeout_seconds, bool quiet = false) {
    std::vector<char *> argv;
    argv.reserve(args.size() + 1);
    for (auto & arg : args) {
        argv.push_back(arg.data());
    }
    argv.push_back(nullptr);

    posix_spawnattr_t attrs;
    int err = posix_spawnattr_init(&attrs);
    if (err != 0) {
        SRV_ERR("cannot initialize CUDA resume hook: %s\n", strerror(err));
        return false;
    }
    // A separate process group lets a timeout also stop the hook's children.
    err = posix_spawnattr_setflags(&attrs, POSIX_SPAWN_SETPGROUP);
    if (err == 0) {
        err = posix_spawnattr_setpgroup(&attrs, 0);
    }
    pid_t pid = 0;
    if (err == 0) {
        err = posix_spawn(&pid, argv[0], nullptr, &attrs, argv.data(), environ);
    }
    posix_spawnattr_destroy(&attrs);
    if (err != 0) {
        SRV_ERR("cannot start CUDA resume hook '%s': %s\n", args.front().c_str(), strerror(err));
        return false;
    }

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(timeout_seconds);
    int status;
    for (;;) {
        const pid_t result = waitpid(pid, &status, WNOHANG);
        if (result == pid) {
            if (WIFEXITED(status) && WEXITSTATUS(status) == 0) {
                return true;
            }
            if (WIFEXITED(status)) {
                if (quiet) {
                    SRV_DBG("CUDA resume hook exited with status %d\n", WEXITSTATUS(status));
                } else {
                    SRV_WRN("CUDA resume hook exited with status %d\n", WEXITSTATUS(status));
                }
            } else if (WIFSIGNALED(status)) {
                if (quiet) {
                    SRV_DBG("CUDA resume hook stopped by signal %d\n", WTERMSIG(status));
                } else {
                    SRV_WRN("CUDA resume hook stopped by signal %d\n", WTERMSIG(status));
                }
            }
            return false;
        }
        if (result < 0 && errno != EINTR) {
            SRV_ERR("cannot wait for CUDA resume hook: %s\n", strerror(errno));
            return false;
        }
        if (std::chrono::steady_clock::now() >= deadline) {
            kill(-pid, SIGKILL);
            while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {
            }
            SRV_WRN("CUDA resume hook timed out after %d seconds\n", timeout_seconds);
            return false;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
}
#endif

static common_speculative_output_limits server_output_limits(const common_params & params) {
    if (!params.mmproj.path.empty()) {
        const auto mcaps = mtmd_get_cap_from_file(params.mmproj.path.c_str());
        if (mcaps.gen_audio) {
            // some TTS models decode with embeddings output for the whole batch
            return { params.n_batch, params.n_batch };
        }
    }

    if (params.embedding ||
            (params.pooling_type != LLAMA_POOLING_TYPE_UNSPECIFIED && params.pooling_type != LLAMA_POOLING_TYPE_NONE)) {
        return { params.n_batch, 1 };
    }

    auto result = common_speculative_get_output_limits(
            params.n_batch, params.n_parallel, common_speculative_n_max(&params.speculative));

    result.total   = std::max<int32_t>(1, result.total);
    result.per_seq = std::max<int32_t>(1, result.per_seq);
    return result;
}

// a checkpoint restore dropped tokens the target had accepted - re-accept them rather than verify again
static std::vector<llama_token> server_accept_replay(
        common_sampler * smpl,
        llama_context * ctx,
        const std::vector<int32_t> & idxs,
        const llama_tokens & draft) {
    GGML_ASSERT(idxs.size() == draft.size() + 1);

    std::vector<llama_token> result;
    result.reserve(idxs.size());

    for (size_t i = 0; i < draft.size(); ++i) {
        // the token is discarded - the call is what advances the sampler over this position
        common_sampler_sample(smpl, ctx, idxs[i]);
        common_sampler_accept(smpl, draft[i], true);
        result.push_back(draft[i]);
    }

    const llama_token id = common_sampler_sample(smpl, ctx, idxs[draft.size()]);
    common_sampler_accept(smpl, id, true);
    result.push_back(id);

    return result;
}

// synthetic draft verification for benchmarking - accept draft tokens at random instead of by match with the target
// on replay the draft was already accepted before a context checkpoint restore, so repeat the same decisions
static std::vector<llama_token> server_sample_and_accept_synth(
        common_sampler * smpl,
        llama_context * ctx,
        const std::vector<int32_t> & idxs,
        const llama_tokens & draft,
        const std::vector<double> & synth_probs,
        std::mt19937 & rng,
        bool is_replay) {
    GGML_ASSERT(idxs.size() == draft.size() + 1);
    GGML_ASSERT(synth_probs.size() >= draft.size());

    std::vector<llama_token> result;
    result.reserve(idxs.size());

    const llama_vocab * vocab = llama_model_get_vocab(llama_get_model(ctx));
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    for (size_t i = 0; i < draft.size(); ++i) {
        const llama_token id = common_sampler_sample(smpl, ctx, idxs[i]);
        const bool accept = is_replay || dist(rng) < synth_probs[i];
        // do not accept a drafted EOG token - it would end the generation early
        // on replay the last token is from the target and can be EOG, so skip this check
        if (accept && (is_replay || !llama_vocab_is_eog(vocab, draft[i]))) {
            // synthetic draft tokens do not advance grammar or reasoning state
            // the last replay token is from the target and must advance both
            const bool is_replay_target = is_replay && i + 1 == draft.size();
            common_sampler_accept(smpl, draft[i], is_replay_target);
            result.push_back(draft[i]);
            continue;
        }

        common_sampler_accept(smpl, id, true);
        result.push_back(id);
        return result;
    }

    const llama_token id = common_sampler_sample(smpl, ctx, idxs[draft.size()]);
    common_sampler_accept(smpl, id, true);
    result.push_back(id);

    return result;
}

// state diagram: https://github.com/ggml-org/llama.cpp/pull/9283
enum slot_state {
    SLOT_STATE_IDLE,
    SLOT_STATE_WAIT_OTHER, // after assigning a task, but waiting for the parent or donor slot to process prompt
    SLOT_STATE_STARTED,    // after assigning a task and about to process prompt
    SLOT_STATE_PROCESSING_PROMPT,
    SLOT_STATE_DONE_PROMPT,
    SLOT_STATE_GENERATING,
};

struct server_slot; // forward declaration

struct server_batch {
    common_batch view; // the rendered sub-batch [off, off + n_tokens), see render()

    struct token {
        int32_t id_slot;
        llama_token token;
        std::array<llama_pos, GGML_MROPE_SECTIONS> pos; // only pos[0] is used for text tokens
        bool output;
        bool is_prompt; // for stats tracking
        int32_t span = 0;
        int32_t span_type = 0;
        int32_t attn_scope = 0;
        int32_t i_embd = -1; // row in embd, -1 if this is a token
        bool is_swa_replay = false;
    };
    std::vector<token> tokens;
    int32_t n_tokens_alloc = 0;
    int32_t n_embd = 0;

    // track if given slot can be batched with slots already in the batch
    server_slot * slot_batched = nullptr;

    // embedding entries, they can be mixed with tokens if the context supports it
    std::vector<float> embd; // n_embd per row

    float  alora_scale       = -1.0f;
    size_t alora_disabled_id = 0;

    void init(llama_context * ctx, int32_t n_tokens_alloc, int32_t n_embd) {
        this->n_tokens_alloc = n_tokens_alloc;
        this->n_embd = n_embd;
        view = common_batch(ctx);
        tokens.reserve(n_tokens_alloc);
    }

    bool add(int32_t id_slot, llama_token token, llama_pos pos, bool output, bool is_prompt, bool is_swa_replay = false) {
        if ((int32_t)tokens.size() >= n_tokens_alloc) {
            return false;
        }
        tokens.push_back({ id_slot, token, { pos, 0, 0, 0 }, output, is_prompt });
        tokens.back().is_swa_replay = is_swa_replay;
        return true;
    }

    // embd_in has n_embd values, pos has GGML_MROPE_SECTIONS values
    bool add_embd(int32_t id_slot, const float * embd_in, const llama_pos * pos, bool output, bool is_prompt, bool is_swa_replay = false) {
        if ((int32_t)tokens.size() >= n_tokens_alloc) {
            return false;
        }
        tokens.push_back({ id_slot, LLAMA_TOKEN_NULL, { pos[0], pos[1], pos[2], pos[3] }, output, is_prompt });
        tokens.back().i_embd        = (int32_t) (embd.size() / n_embd);
        tokens.back().is_swa_replay = is_swa_replay;
        embd.insert(embd.end(), embd_in, embd_in + n_embd);
        return true;
    }

    bool has_embd() const {
        return !embd.empty();
    }

    void clear() {
        tokens.clear();
        embd.clear();
        view.clear();
        slot_batched      = nullptr;
        alora_scale       = -1.0f;
        alora_disabled_id = 0;
    }

    int32_t size() const {
        return (int32_t)tokens.size();
    }

    // remove the entries after the first n
    void truncate(int32_t n) {
        GGML_ASSERT(n >= 0 && n <= size());
        for (int32_t i = n; i < size(); i++) {
            if (tokens[i].i_embd >= 0) {
                embd.resize((size_t) tokens[i].i_embd * n_embd);
                break;
            }
        }
        tokens.resize(n);
    }

    void set_output(int32_t idx, bool output) {
        GGML_ASSERT(idx >= 0 && idx < (int32_t)tokens.size());
        tokens[idx].output = output;
    }

    void set_span(int32_t idx, int32_t span, int32_t type) {
        GGML_ASSERT(idx >= 0 && idx < (int32_t)tokens.size());
        tokens[idx].span      = span;
        tokens[idx].span_type = type;
    }

    void set_attn_scope(int32_t idx, int32_t scope) {
        GGML_ASSERT(idx >= 0 && idx < (int32_t)tokens.size());
        tokens[idx].attn_scope = scope;
    }

    // render the sub-batch [off, off + n_tokens) into view, index i in view is index off + i here
    void render(int32_t off, int32_t n_tokens) {
        GGML_ASSERT(off >= 0 && off < size());
        GGML_ASSERT(n_tokens > 0 && off + n_tokens <= size());

        view.clear();
        for (int32_t i = off; i < off + n_tokens; i++) {
            const auto & t = tokens[i];
            if (t.i_embd >= 0) {
                view.add_embd({ embd.data() + (size_t) t.i_embd * n_embd, 1, (size_t) n_embd }, t.pos.data(), t.id_slot, t.output);
            } else {
                view.add(t.token, t.pos[0], t.id_slot, t.output);
            }
            view.tokens.back().span       = t.span;
            view.tokens.back().span_type  = t.span_type;
            view.tokens.back().attn_scope = t.attn_scope;
        }
    }
};

struct server_mtmd_embd {
    std::vector<float> data; // [n_tokens * n_embd_inp], immutable once published

    size_t n_bytes() const {
        return data.size() * sizeof(float);
    }
};

struct server_mtmd_key {
    std::array<uint8_t, 16> hash = {};

    bool operator==(const server_mtmd_key & other) const {
        return hash == other.hash;
    }
};

struct server_mtmd_key_hash {
    size_t operator()(const server_mtmd_key & key) const {
        uint64_t lo = 0;
        std::memcpy(&lo, key.hash.data(), sizeof(lo));
        return (size_t) lo;
    }
};

// Bounded LRU + active-slot weak_ptr cache for encoded vision embeddings.
// Accessed only on the main inference thread (never from HTTP or yield_to_queue worker threads).
struct server_mtmd_embd_cache {
    struct lru_node {
        server_mtmd_key key;
        std::shared_ptr<const server_mtmd_embd> val;
    };

    size_t max_bytes = 0;
    size_t cur_bytes = 0;
    std::list<lru_node> lru;
    std::unordered_map<server_mtmd_key, std::list<lru_node>::iterator, server_mtmd_key_hash> lru_map;
    std::unordered_map<server_mtmd_key, std::weak_ptr<const server_mtmd_embd>, server_mtmd_key_hash> active;

    bool enabled() const {
        return max_bytes > 0;
    }

    size_t entry_count() const {
        return lru_map.size();
    }

    void configure(size_t max_bytes_new) {
        clear();
        max_bytes = max_bytes_new;
    }

    void clear() {
        lru.clear();
        lru_map.clear();
        active.clear();
        cur_bytes = 0;
    }

    std::shared_ptr<const server_mtmd_embd> get(const server_mtmd_key & key) {
        if (auto it = lru_map.find(key); it != lru_map.end()) {
            lru.splice(lru.begin(), lru, it->second);
            return it->second->val;
        }
        if (auto ait = active.find(key); ait != active.end()) {
            if (auto sp = ait->second.lock()) {
                return sp;
            }
            active.erase(ait);
        }
        return nullptr;
    }

    // only for a key that get() did not find
    void put(const server_mtmd_key & key, const std::shared_ptr<const server_mtmd_embd> & val) {
        if (active.size() > 64) {
            for (auto it = active.begin(); it != active.end(); ) {
                if (it->second.expired()) {
                    it = active.erase(it);
                } else {
                    ++it;
                }
            }
        }
        active[key] = val;

        const size_t bytes = val->n_bytes();
        if (bytes > max_bytes) {
            return;
        }

        lru.push_front({ key, val });
        lru_map[key] = lru.begin();
        cur_bytes += bytes;

        while (cur_bytes > max_bytes) {
            const server_mtmd_key evict_key = lru.back().key;
            cur_bytes -= lru.back().val->n_bytes();
            lru_map.erase(evict_key);
            lru.pop_back();
            if (auto ait = active.find(evict_key); ait != active.end() && ait->second.expired()) {
                active.erase(ait);
            }
        }
    }
};

struct server_slot {
    int64_t t_mon_start = 0; // the monitor: start of the current task
    int id;

    llama_context * ctx_tgt = nullptr;
    llama_context * ctx_dft = nullptr;

    common_memory mem;

    // multimodal
    mtmd_context * mctx = nullptr;
    std::unordered_map<const mtmd_input_chunk *, std::shared_ptr<const server_mtmd_embd>> media_embds;

    // projector first: whether all media of the prompt after the cached prefix are encoded
    bool media_pre_encoded = false;

    struct tts_ctx {
        mtmd_helper::gen_audio ctx;
        std::vector<float> h_state_prompt; // the first h_state after step_prompt done
        const float * h_state;
        llama_token   sampled;
        int32_t       n_decoded;
        bool          stop;
        bool is_supported() const {
            return ctx.valid();
        }
        void reset() {
            ctx.reset();
            h_state_prompt.clear();
            h_state   = nullptr;
            sampled   = LLAMA_TOKEN_NULL;
            n_decoded = 0;
            stop      = false;
        }
    };
    tts_ctx tts;

    // speculative decoding
    common_speculative * spec;

    llama_tokens spec_draft;

    // draft candidates per token in spec_draft; only draft-simple and draft-mtp fill it
    std::vector<std::vector<llama_token_data>> spec_draft_q;
    llama_tokens spec_prompt;
    std::vector<int32_t> spec_i_batch;
    common_prompt_checkpoint spec_ckpt;
    bool spec_is_replay = false;
    std::mt19937 spec_synth_rng;

    // TODO: move members that belong to the task (such as `generated`, `has_new_line`) to task_results_state
    //       see https://github.com/ggml-org/llama.cpp/pull/18283#issuecomment-3710175837
    std::unique_ptr<const server_task> task;
    std::unique_ptr<const server_task> task_prev; // used for debugging

    // the one-shot kv_append handle of the current state, see take_kv_handle()
    struct {
        std::string id;
        size_t      n_tokens = 0;
        uint64_t    hash     = 0;
    } kv_handle;

    // used to determine the slot that has been used the longest
    int64_t t_last_used = -1;

    // generation props
    int32_t n_ctx   = 0;  // context size per slot
    int32_t n_keep  = 0;
    int32_t i_batch = -1;

    // effective generation limit for the current task, -1 means unlimited
    int32_t n_predict_max = -1;

    size_t last_nl_pos = 0;

    common_chat_input generated;
    std::string  debug_generated_text;
    llama_tokens generated_tokens;
    size_t n_sent_text = 0; // number of sent text character (i.e. handle partial UTF-8 on streaming)

    std::vector<completion_token_output> generated_token_probs;

    bool has_next_token = true;
    bool has_new_line   = false;
    bool truncated      = false;

    stop_type stop;

    std::string stopping_word;

    // state
    slot_state state = SLOT_STATE_IDLE;

    server_prompt prompt;
    std::string disk_cache_key;
    // The input boundary can exceed the cached length while prefill is in progress.
    size_t n_tokens_input = 0;

    // Pending DS4.1 SWA rollback replay token range [swa_replay_idx, swa_replay_end) in task->tokens.
    int32_t swa_replay_idx = 0;
    int32_t swa_replay_end = 0;

    bool has_swa_replay() const {
        return swa_replay_idx < swa_replay_end;
    }

    int32_t n_swa_replay_rem() const {
        return swa_replay_end > swa_replay_idx ? swa_replay_end - swa_replay_idx : 0;
    }

    size_t n_tokens_input_cached() const {
        return std::min(n_tokens_input, prompt.tokens.size());
    }

    // the slot waits for the task of another slot to process the start of the prompt, then copies it
    int     id_slot_donor  = -1;
    int     id_task_donor  = -1;
    int32_t n_tokens_donor = 0;

    // the batch of the prompt ends at this point: a waiting slot copies the state from here, -1 if none
    int32_t n_tokens_split = -1;

    // some cells of the sequence may belong to another slot too, they must not be shifted
    // set on both slots by copy_prefix_to(), stays until the sequence is removed
    bool shares_cells = false;

    bool prompt_save(server_prompt_cache & prompt_cache) const {
        if (prompt.tokens.size() == 0) {
            return false;
        }

        const int64_t t_start = ggml_time_us();

        const size_t cur_size_tgt = llama_state_seq_get_size_ext(ctx_tgt, id, LLAMA_STATE_SEQ_FLAGS_NONE);
        if (!common_speculative_flush_ced(spec, id)) {
            SLT_ERR(*this, "%s", "failed to flush CED speculative state before saving prompt\n");
            return false;
        }
        const size_t cur_size_dft = ctx_dft ? llama_state_seq_get_size_ext(ctx_dft, id, LLAMA_STATE_SEQ_FLAGS_NONE) : 0;

        const size_t cur_size = cur_size_tgt + cur_size_dft;

        SRV_TRC(" - saving prompt with length %d, total state size = %.3f MiB (draft: %.3f MiB)\n",
                (int) prompt.tokens.size(), cur_size / (1024.0 * 1024.0), cur_size_dft / (1024.0 * 1024.0));

        auto * cur = prompt_cache.alloc(prompt, cur_size_tgt, cur_size_dft);
        if (cur == nullptr) {
            return false;
        }

        const int64_t t_save_us = llama_monitor_now_us();
        const size_t n_tgt = llama_state_seq_get_data_ext(ctx_tgt, cur->data.main.data(), cur_size_tgt, id, LLAMA_STATE_SEQ_FLAGS_NONE);
        const size_t n_dft = ctx_dft ? llama_state_seq_get_data_ext(ctx_dft, cur->data.drft.data(), cur_size_dft, id, LLAMA_STATE_SEQ_FLAGS_NONE) : 0;
        {
            llama_monitor_event ev = {};
            ev.type   = LLAMA_MONITOR_EV_STATE;
            ev.kind   = 4;
            ev.flags  = id >= 0 ? (uint16_t) (id + 1) : 0;
            ev.t_us   = t_save_us;
            ev.dur_us = llama_monitor_now_us() - t_save_us;
            ev.n[0]   = (int32_t) prompt.tokens.size();
            ev.x[0]   = (int64_t) cur_size;
            llama_monitor_emit(ctx_tgt, &ev);
        }
        if (n_tgt != cur_size_tgt || n_dft != cur_size_dft) {
            SLT_ERR(*this, "%s", "failed to save complete prompt state\n");
            prompt_cache.states.pop_back();
            return false;
        }

        SLT_TRC(*this, "prompt cache save took %.2f ms\n", (ggml_time_us() - t_start) / 1000.0);

        return true;
    }

    bool prompt_load(server_prompt_cache & prompt_cache, const server_tokens & tokens, const std::vector<common_adapter_lora_info> & lora_new) {
        bool res = prompt_cache.load(prompt, tokens, lora_new, ctx_tgt, ctx_dft, id, n_ctx);
        if (!res) {
            SLT_WRN(*this, "%s", "failed to load prompt from cache\n");
        }

        return res;
    }

    void prompt_clear() {
        SLT_TRC(*this, "clearing prompt with %zu tokens\n", prompt.tokens.size());

        mem.seq_rm(id, -1, -1);

        prompt.clear();
        n_tokens_input = 0;
        swa_replay_idx = 0;
        swa_replay_end = 0;

        shares_cells = false;
    }

    std::vector<common_adapter_lora_info> lora;
    int32_t alora_invocation_start = -1;

    // sampling
    json json_schema;

    common_sampler_ptr smpl;

    llama_token sampled; // in speculative mode, this is the last accepted token

    // for TTS models, this is the embd generated from prev step, decode this to generate next hidden state
    // corresponding to one token position (size = n_embd)
    // for realtime transcription, these are the rows from the last audio stream step (size = n_rows * n_embd)
    std::vector<float> inp_embd;

    // realtime transcription, see SERVER_TASK_TYPE_TRANSCRIBE_RT
    mtmd::audio_stream_ptr audio_stream;
    bool audio_wait = false; // the stream needs more audio before it can produce rows
    std::deque<int64_t> audio_commit_rows; // end row of each non-final commit not yet completed

    // realtime conversation, see SERVER_TASK_TYPE_REALTIME
    std::unique_ptr<server_realtime_slot> rt;

    server_slot_stats stats;
    server_slot_stats stats_done; // the monitor: stats of the last task, reset() clears them on release

    // accepted tokens per draft position
    // not in server_slot_stats to avoid copying to every task result
    std::vector<uint64_t> n_accepted_per_pos;

    std::function<void(int /* id_slot */)>   callback_on_release;
    std::function<void(const server_slot &)> callback_on_reset; // called before reset()

    // this is for printing timings with slot progress, not part of metrics
    int64_t t_print_last = 0;
    int32_t n_gen_last = 0;

    void reset() {
        SLT_DBG(*this, "%s", "\n");

        spec_is_replay = false;

        last_nl_pos    = 0;
        generated      = {};
        has_new_line   = false;
        truncated      = false;
        stop           = STOP_TYPE_NONE;
        stopping_word  = "";
        n_sent_text    = 0;

        id_slot_donor  = -1;
        id_task_donor  = -1;
        n_tokens_donor = 0;
        n_tokens_split = -1;

        if (can_speculate()) {
            spec_draft.clear();
            spec_i_batch.clear();
            spec_ckpt.clear();
        }
        generated_tokens.clear();
        generated_token_probs.clear();
        json_schema = json();

        task_prev = std::move(task);
        task.reset();

        // note: callback_on_reset() must have run before this, see release()
        stats = {};
        n_accepted_per_pos.clear();

        n_predict_max = -1;

        llama_set_sampler(ctx_tgt, id, nullptr);

        // clear alora start
        alora_invocation_start = -1;

        // clear multimodal state
        media_embds.clear();
        media_pre_encoded = false;
        swa_replay_idx = 0;
        swa_replay_end = 0;

        tts.reset();

        audio_stream.reset();
        audio_wait = false;
        audio_commit_rows.clear();
        inp_embd.clear();
        rt.reset();
    }

    void init_sampler() const {
        common_sampler_reset(smpl.get());

        if (!task->need_sampling()) {
            return;
        }

        const int64_t t_start = ggml_time_us();

        int n_text = 0;

        for (int i = 0; i < (int) prompt.tokens.size(); i++) {
            const llama_token id = prompt.tokens[i];

            if (id != LLAMA_TOKEN_NULL) {
                common_sampler_accept(smpl.get(), id, false);
                n_text++;
            }
        }

        SLT_TRC(*this, "init sampler, took %0.2f ms, tokens: text = %d, total = %d\n",
                (ggml_time_us() - t_start) / 1000.0, n_text, (int) prompt.tokens.size());
    }

    bool need_embd() const {
        GGML_ASSERT(task);
        return task->need_embd();
    }

    bool can_split() const {
        GGML_ASSERT(task);
        // a decision over a non-causal context reads the whole prompt in one batch
        if (task->type == SERVER_TASK_TYPE_DECISION && !llama_get_causal_attn(ctx_tgt)) {
            return false;
        }
        // MTP supports splitting - uses task->need_embd() not need_embd()
        if (!task->need_embd()) {
            return true;
        }
        // if the context does not have a memory module then all embeddings have to be computed within a single ubatch
        if (!llama_get_memory(ctx_tgt)) {
            return false;
        }
        // context can be chunked/split if the pooling type is LAST
        const auto pooling = llama_pooling_type(ctx_tgt);
        if (pooling == LLAMA_POOLING_TYPE_LAST) {
            return true;
        }
        // causal rerankers read the last token and have a KV cache, so they can also be chunked/split.
        if (pooling == LLAMA_POOLING_TYPE_RANK && llama_get_causal_attn(ctx_tgt)) {
            return true;
        }
        // a decision task reads its outputs from the last batch
        if (task->type == SERVER_TASK_TYPE_DECISION) {
            return true;
        }
        return false;
    }

    // set the span and attn scope of the last entry from prompt token i
    void set_batch_decision(server_batch & batch, int32_t i) const {
        const auto & decision = task->decision;
        if (!decision.span.empty() && decision.span[i] != 0) {
            batch.set_span(batch.size() - 1, decision.span[i], decision.span_types[decision.span[i] - 1]);
        }
        if (!decision.attn_scope.empty()) {
            batch.set_attn_scope(batch.size() - 1, decision.attn_scope[i]);
        }
    }

    bool can_batch_with(server_slot & other_slot) const {
        GGML_ASSERT(task);

        // a joint decision head reads the whole batch
        if (!task->decision.span.empty() || !other_slot.task->decision.span.empty()) {
            return false;
        }

        // lfm3 d1 has no memory, its prompt is read as one flat ubatch and the short convs would mix the sequences
        // TODO: batch them along the sequence dimension, this needs ubatches of sequences with unequal lengths
        if (task->decision.no_batching || other_slot.task->decision.no_batching) {
            return false;
        }

        return task->type == other_slot.task->type
            && inp_embd.size() == other_slot.inp_embd.size()
            && are_lora_equal(lora, other_slot.lora);
    }

    // returns -1 if the generation is limitless
    int32_t n_remaining() const {
        return n_predict_max == -1 ? -1 : n_predict_max - (int32_t) stats.n_gen;
    }

    bool has_budget() const {
        return n_predict_max == -1 || n_remaining() > 0;
    }

    bool is_processing() const {
        return state != SLOT_STATE_IDLE;
    }

    bool can_speculate() const {
        return !!spec;
    }

    // at temp 0 both p and q are point masses, so rejection is the same as sample-and-match
    bool use_spec_rejection() const {
        return task && task->params.sampling.temp > 0.0f;
    }

    void add_token(const completion_token_output & token) {
        if (!is_processing()) {
            SLT_WRN(*this, "%s", "slot is not processing\n");
            return;
        }

        generated_token_probs.push_back(token);
    }

    int get_n_draft_max() const {
        GGML_ASSERT(task);

        if (!can_speculate()) {
            return 0;
        }

        // determine the max draft that fits the current slot state
        // note: slot.prompt is not yet expanded with the `id` token sampled above
        //       also, need to leave space for 1 extra token to allow context shifts
        int n_draft_max = n_ctx - prompt.n_tokens() - 2;

        if (n_remaining() > 0) {
            n_draft_max = std::min(n_draft_max, n_remaining() - 1);
        }

        SLT_DBG(*this, "max possible draft: %d\n", n_draft_max);

        return n_draft_max;
    }

    // add sampled token of this slot to the batch, optionally add the speculative draft tokens if any
    void handle_last_sampled_token(server_batch & batch) {
        bool add_ok = true;
        // the audio stream has no token before the first step, track the position with a dummy token
        const llama_token tok_track = sampled == LLAMA_TOKEN_NULL ? 0 : sampled;
        if (spec_draft.empty()) {
            // no speculative decoding
            i_batch = batch.size();

            if (!inp_embd.empty()) {
                const int32_t n_rows = (int32_t) inp_embd.size() / batch.n_embd;
                GGML_ASSERT((int32_t) inp_embd.size() == n_rows * batch.n_embd);
                i_batch = batch.size() + n_rows - 1;
                for (int32_t i = 0; i < n_rows; i++) {
                    // text embeddings broadcast the same position across the M-RoPE sections
                    const llama_pos p = prompt.tokens.pos_next();
                    const llama_pos pos[GGML_MROPE_SECTIONS] = { p, p, p, 0 };
                    add_ok &= batch.add_embd(id, inp_embd.data() + (size_t) i * batch.n_embd, pos, i == n_rows - 1, false);
                    if (i < n_rows - 1) {
                        prompt.tokens.push_back(tok_track);
                    }
                }
                if (audio_stream) {
                    inp_embd.clear(); // rows are consumed, the next step produces new ones
                }
            } else {
                add_ok &= batch.add(id, sampled, prompt.tokens.pos_next(), true, false);
            }

            SLT_DBG(*this, "slot decode token, id=%d, n_ctx = %d, n_tokens = %d, truncated = %d\n",
                    sampled, n_ctx, prompt.n_tokens(), truncated);
        } else {
            SLT_DBG(*this, "generate_draft: id=%d, #tokens=%zu, #draft=%zu, pos_next=%d\n",
                    sampled, prompt.tokens.size(), spec_draft.size(), prompt.tokens.pos_next());

            GGML_ASSERT(spec_i_batch.empty());

            spec_i_batch.push_back(batch.size());
            for (size_t i = 0; i < spec_draft.size(); i++) {
                spec_i_batch.push_back(batch.size() + i + 1);
            }

            auto pos0 = prompt.tokens.pos_next();

            add_ok &= batch.add(id, sampled, pos0++, true, false);
            for (auto token : spec_draft) {
                add_ok &= batch.add(this->id, token, pos0++, true, false);
            }
        }

        GGML_ASSERT(add_ok && "batch must be large enough to hold the sampled and draft tokens");

        prompt.tokens.push_back(tok_track);
        prompt.tokens.insert(spec_draft);
    }

    void release() {
        if (is_processing()) {
            GGML_ASSERT(task);

            stats_done = stats;

            // the monitor: close the request span on every completion, cancellation, or error
            if (t_mon_start > 0) {
                llama_monitor_event ev = {};
                ev.type   = LLAMA_MONITOR_EV_REQUEST;
                ev.kind   = 0; // done; kind 1 at its start
                ev.flags  = (uint16_t) id;
                ev.t_us   = t_mon_start;
                ev.dur_us = std::max<int64_t>(0, llama_monitor_now_us() - t_mon_start);
                ev.n[0]   = (int32_t) stats.n_prompt_processed;
                ev.n[1]   = (int32_t) stats.n_prompt_cached;
                ev.n[2]   = (int32_t) stats.n_gen;
                ev.n[3]   = (int32_t) stats.n_draft_accepted;
                ev.x[0]   = (int64_t) stats.n_draft_tokens;
                ev.x[1]   = (int64_t) (stats.t_prompt_ms()*1000.0);
                ev.x[2]   = stats.t_gen_us();
                llama_monitor_emit(ctx_tgt, &ev);
                t_mon_start = 0;
            }

            SLT_INF(*this, "stop processing: n_tokens = %d, truncated = %d\n", prompt.n_tokens(), truncated);

            t_last_used = ggml_time_us();

            state = SLOT_STATE_IDLE;

            // do not keep context of the child slots - the parent's context is enough
            // nor of the stateless slots - no task ever reuses it
            if (task->is_child() || task->is_stateless() || audio_stream || task->type == SERVER_TASK_TYPE_REALTIME) {
                prompt_clear();
            }

            // mtmd_helper always re-eval the whole prompt
            if (task->type == SERVER_TASK_TYPE_TTS) {
                prompt_clear();
            }

            callback_on_reset(*this);

            reset();

            callback_on_release(id);
        }
    }

    size_t find_stopping_strings(const std::string & text, const size_t last_token_size, bool is_full_stop) {
        GGML_ASSERT(task);

        size_t stop_pos = std::string::npos;

        for (const std::string & word : task->params.antiprompt) {
            if (word.empty()) {
                continue;
            }

            size_t pos;

            if (is_full_stop) {
                const size_t tmp      = word.size() + last_token_size;
                const size_t from_pos = text.size() > tmp ? text.size() - tmp : 0;

                pos = text.find(word, from_pos);
            } else {
                // otherwise, partial stop
                pos = string_find_partial_stop(text, word);
            }

            if (pos != std::string::npos && (stop_pos == std::string::npos || pos < stop_pos)) {
                if (is_full_stop) {
                    stop           = STOP_TYPE_WORD;
                    stopping_word  = word;
                    has_next_token = false;
                }
                stop_pos = pos;
            }
        }

        return stop_pos;
    }

    void print_timings_tg() {
        if (stats.n_gen < 100) {
            return;
        }

        const int64_t t_now = ggml_time_us();

        if (t_now - t_print_last < 3*1000*1000) {
            return;
        }

        const double n_gen_second     = stats.n_gen_tps();
        const double n_gen_second_win = 1e6 / (t_now - t_print_last) * (stats.n_gen - n_gen_last);

        t_print_last = t_now;
        n_gen_last = stats.n_gen;

        SLT_INF(*this, "n_gen = %6d, tg = %6.2f t/s, tg_3s = %6.2f t/s\n", (int) stats.n_gen, n_gen_second, n_gen_second_win);
    }

    void print_timings_pp() const {
        const double t_prompt_total = stats.t_prompt_ms();

        if (t_prompt_total < 3000.0) {
            return;
        }

        const double n_prompt_second = stats.n_prompt_tps();
        const double f_progress = task->n_tokens() > 0 ? (double) prompt.n_tokens() / task->n_tokens() : 0.0;

        SLT_INF(*this, "prompt processing, n_tokens = %6d of %d, progress = %.2f, t = %6.2f s / %.2f tokens per second\n",
                (int) stats.n_prompt_processed, (int) (task->n_tokens() - stats.n_prompt_cached), f_progress, t_prompt_total / 1e3, n_prompt_second);
    }

    void print_timings() const {
        const double t_prompt_total = stats.t_prompt_ms();
        const double t_gen_total    = stats.t_gen_ms();

        const double t_prompt        = stats.t_prompt_per_token_ms();
        const double n_prompt_second = stats.n_prompt_tps();

        const double t_gen        = stats.t_gen_per_token_ms();
        const double n_gen_second = stats.n_gen_tps();

        SLT_INF(*this,
                "prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
                t_prompt_total, (int) stats.n_prompt_processed, t_prompt, n_prompt_second);

        SLT_INF(*this,
                "       eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
                t_gen_total, (int) stats.n_gen, t_gen, n_gen_second);

        SLT_INF(*this,
                "      total time = %10.2f ms / %5d tokens\n",
                t_prompt_total + t_gen_total, (int) (stats.n_prompt_processed + stats.n_gen));

        SLT_INF(*this,
                "   graphs reused = %10d\n",
                llama_perf_context(ctx_tgt).n_reused);

        SLT_INF(*this,
                "  graph reallocs = %10d    / %5d        (same size) / (changed size)\n",
                llama_perf_context(ctx_tgt).n_reallocs_same, llama_perf_context(ctx_tgt).n_reallocs_diff);

        const int32_t n_draft_total       = stats.n_draft_tokens;
        const int32_t n_draft_accepted    = stats.n_draft_accepted;
        const int32_t n_draft_verif_steps = stats.n_draft_verif_steps;

        if (n_draft_total > 0) {
            const float  draft_ratio  = (float) n_draft_accepted / n_draft_total;
            const double mean_acc_len = n_draft_verif_steps > 0 ? 1.0 + (double) n_draft_accepted / (double) n_draft_verif_steps : 1.0;

            std::string acceptance_rates_per_pos;
            if (n_draft_verif_steps > 0) {
                for (size_t i = 0; i < n_accepted_per_pos.size(); ++i) {
                    if (i > 0) {
                        acceptance_rates_per_pos += ", ";
                    }
                    acceptance_rates_per_pos += string_format("%.3f", (double) n_accepted_per_pos[i] / (double) n_draft_verif_steps);
                }
            }

            SLT_INF(*this,
                    "draft acceptance = %0.5f (%5d accepted / %5d generated), mean len = %5.2f\n",
                    draft_ratio, n_draft_accepted, n_draft_total, mean_acc_len);
            SLT_TRC(*this,
                    "     acc per pos = (%s)\n", acceptance_rates_per_pos.c_str());
        }

        common_speculative_print_stats(spec);
    }

    json to_json(bool only_metrics = false) const {
        json res;

        res = {
            {"id",            id},
            {"n_ctx",         n_ctx},
            {"speculative",   can_speculate()},
            {"is_processing", is_processing()},
        };

        const auto & ptask = task ? task : task_prev;

        if (ptask) {
            res["id_task"] = ptask->id;
            res["n_prompt_tokens"]           = (int32_t) prompt.tokens.size();
            res["n_prompt_tokens_processed"] = stats.n_prompt_processed;
            res["n_prompt_tokens_cache"]     = stats.n_prompt_cached;
            res["params"] = ptask->params.to_json(only_metrics);
            res["next_token"] = json::array({
                {
                    {"has_next_token", has_next_token},
                    {"has_new_line",   has_new_line},
                    {"n_remain",       n_remaining()},
                    {"n_decoded",      stats.n_gen},
                }
            });

            if (!only_metrics) {
                res["prompt"] = ptask->tokens.detokenize(ctx_tgt, true);
                res["generated"] = generated.empty() ? debug_generated_text : generated.text;
            }
        }

        return res;
    }

    // the other slot continues from the tokens processed so far
    void copy_prompt_to(server_slot & other) const {
        mem.seq_rm(other.id,     -1, -1);
        mem.seq_cp(id, other.id, -1, -1);

        other.prompt = prompt.clone();
        other.n_tokens_input = n_tokens_input;
    }

    // the other slot continues from the first n_tokens tokens, no data is copied: the cells are shared
    // only for a unified KV cache, see can_share_prompt
    void copy_prefix_to(server_slot & other, int32_t n_tokens, bool exact) {
        mem.seq_rm(other.id, -1, -1);

        other.prompt.tokens = prompt.tokens.clone();
        other.prompt.checkpoints = prompt.checkpoints;

        if (exact || n_tokens == prompt.n_tokens()) {
            // the receiving slot restores the checkpoint before trimming the KV
            mem.seq_cp(id, other.id, -1, -1);
        } else {
            other.prompt.tokens.keep_first(n_tokens);
            mem.seq_cp(id, other.id, 0, other.prompt.tokens.pos_next());
        }

        shares_cells       = true;
        other.shares_cells = true;
    }

    void copy_state_to(server_slot & other) const {
        GGML_ASSERT(state == SLOT_STATE_DONE_PROMPT);

        mem.seq_rm(other.id,     -1, -1);
        mem.seq_cp(id, other.id, -1, -1);

        other.i_batch = i_batch;

        other.stats = stats;

        other.prompt = prompt.clone();
        other.n_tokens_input = n_tokens_input;
        other.init_sampler();
    }
};

// decode a single pre-encoded mtmd chunk into slot.ctx_tgt
// returns 0 on success
// caller needs to update prompt.tokens after a successful call to keep track of the processing progress
// note: this is not a member of server_slot because we want to run it inside yield_to_queue
//       slot is passed as const to avoid accidental modification of the slot state
//       some pointers are allowed to be used, they are not used by to_json()
static int decode_mtmd_chunk(const server_slot & slot, const mtmd_input_chunk * chunk, const float * embd, size_t idx, size_t & n_tokens_out) {
    GGML_ASSERT(slot.mctx);
    GGML_ASSERT(chunk);
    GGML_ASSERT(embd);

    struct cb_data_t {
        common_speculative * spec;
        llama_context * ctx;
    } cb_data = { slot.spec, slot.ctx_tgt };

    static auto cb = [](const mtmd_helper_embd_batch * b, void * user_data) {
        const auto * data = static_cast<cb_data_t *>(user_data);

        common_batch batch(data->ctx);
        for (int32_t i = 0; i < b->n_tokens; ++i) {
            llama_pos pos[GGML_MROPE_SECTIONS] = { 0, 0, 0, 0 };
            for (int32_t j = 0; j < b->n_pos; ++j) {
                pos[j] = b->pos[j * b->n_tokens + i];
            }
            batch.add_embd({ b->embd + (size_t) i * b->n_embd, 1, (size_t) b->n_embd }, pos, b->seq_id, false);
        }

        return common_speculative_process(data->spec, batch) ? 0 : 1;
    };

    llama_pos new_n_past; // unused for now
    const int32_t res = mtmd_helper_decode_image_chunk(
        slot.mctx,
        slot.ctx_tgt,
        chunk,
        embd,
        slot.prompt.tokens.pos_next(),
        slot.id,
        llama_n_batch(slot.ctx_tgt),
        &new_n_past,
        cb,
        &cb_data
    );
    if (res != 0) {
        SLT_ERR(slot, "failed to decode mtmd chunk, idx = %zu, res = %d\n", idx, res);
        return -1;
    }
    n_tokens_out = mtmd_input_chunk_get_n_tokens(chunk);
    return 0;
}

// add an encoded mtmd chunk to the batch of the text tokens, instead of decoding it on its own like decode_mtmd_chunk()
// embd is the output of the encoder for this chunk
// returns false if the batch is full
static bool add_mtmd_chunk(const server_slot & slot, const mtmd_input_chunk * chunk, const float * embd, server_batch & batch) {
    // positions are the ones of mtmd_helper_decode_image_chunk()
    const auto * image    = mtmd_input_chunk_get_tokens_image(chunk);
    const bool   is_mrope = mtmd_decode_use_mrope(slot.mctx);
    const size_t n_tokens = mtmd_input_chunk_get_n_tokens(chunk);
    const size_t n_embd   = batch.n_embd;
    const llama_pos pos_0 = slot.prompt.tokens.pos_next();

    for (size_t i = 0; i < n_tokens; i++) {
        const llama_pos p = pos_0 + (llama_pos) i;
        llama_pos pos[GGML_MROPE_SECTIONS] = { p, p, p, p };
        if (is_mrope && image) {
            const mtmd_decoder_pos rel = mtmd_image_tokens_get_decoder_pos(image, pos_0, i);
            pos[0] = rel.t;
            pos[1] = rel.y;
            pos[2] = rel.x;
            pos[3] = rel.z;
        }
        if (!batch.add_embd(slot.id, embd + i * n_embd, pos, slot.need_embd(), /* is_prompt */ true)) {
            return false;
        }
    }
    return true;
}

//
// server_context_impl (private implementation)
//

struct server_context_impl {
    friend struct server_context;

public:
    // only use these pointers outside of this class:
    //  - when not in sleeping state
    //  - and, with thread-safe APIs (e.g., tokenizer calls)
    llama_model * model_tgt = nullptr;

    mtmd_context * mctx = nullptr;
    server_mtmd_embd_cache mtmd_embd_cache;
    mtmd_helper_cap mtmd_cap = {};
    // note: video_params.ffmpeg_bin_dir points into params_base, which outlives this struct
    mtmd_helper_init_opt init_opt = mtmd_helper_init_opt_default();
    const llama_vocab * vocab = nullptr;

    // prompt of the "asr" chat template, for live ASR
    llama_tokens asr_prompt;

    // its cross attention state is not part of the cached prompt, and it is shared by the slots
    bool is_enc_dec = false;

    bool has_cap_tts() const {
        return mtmd_cap.audio_gen;
    }

    bool has_cap_chat() const {
        return mtmd_cap.chat;
    }

    server_decision_context decision;

    server_queue    queue_tasks;
    server_response queue_results;

    // note: chat_params must not be refreshed upon existing sleeping state
    server_chat_params chat_params;

    server_state_callback_t callback_state = [](server_state, json) -> void {};

    server_context_impl() {
        mtmd_helper_log_set(common_log_default_callback, nullptr);
    }

    ~server_context_impl() {
        ckpt_writer_stop();
        if (!sleeping) {
            // destroy() is already called when entering sleeping state
            // we don't call it again here to avoid double free
            destroy();
        }
    }

    server_metrics get_metrics() const {
        return metrics;
    }

    bool is_gpu_suspended() const {
        return gpu_suspended.load();
    }

    void reset_metrics_bucket() {
        metrics.reset_bucket();
    }

private:
    // note: accessing these fields outside of this class is not thread-safe
    // use server_context methods instead

    common_params params_base;

    // note: keep these alive - they determine the lifetime of the model, context, etc.
    common_init_result_ptr llama_init;

    llama_context * ctx_tgt = nullptr;

    std::atomic<bool> terminating  { false };
    std::atomic<bool> abort_decode { false };
    bool              abort_cb_armed = false;

    // populated by the main thread before yield_to_queue() during prefill,
    // read/updated only by the worker thread while yielding (happens-before via queue_tasks mutex)
    std::vector<int>     decode_task_ids;
    std::vector<uint8_t> decode_task_cancelled;

    static bool abort_callback_fn(void * data) {
        auto * impl = static_cast<server_context_impl *>(data);
        return impl->abort_decode.load(std::memory_order_relaxed);
    }

    void on_cancel_while_yielding(int id_target) {
        if (decode_task_ids.empty()) {
            return;
        }
        bool all_cancelled = true;
        for (size_t i = 0; i < decode_task_ids.size(); ++i) {
            if (decode_task_ids[i] == id_target) {
                decode_task_cancelled[i] = 1;
            }
            if (!decode_task_cancelled[i]) {
                all_cancelled = false;
            }
        }
        if (all_cancelled) {
            abort_decode.store(true, std::memory_order_relaxed);
        }
    }

    server_batch batch;

    llama_model   * model_dft = nullptr;
    llama_context * ctx_dft   = nullptr;

    common_speculative_init_result_ptr spec_init;

    common_context_seq_rm_type ctx_tgt_seq_rm_type = COMMON_CONTEXT_SEQ_RM_TYPE_NO;

    common_context_seq_rm_type ctx_dft_seq_rm_type = COMMON_CONTEXT_SEQ_RM_TYPE_NO;

    // a new task can wait for a busy slot with the same prompt prefix and copy it, see find_donor()
    bool can_share_prompt = false;

    // the memory has no partial copy: the donor splits its prompt at the end of the shared tokens, see n_tokens_split
    bool share_prompt_exact = false;

    common_speculative_ptr spec;

    bool add_bos_token = true;

    int32_t n_ctx; // total context for all clients / slots

    // set to llama_model_n_swa(model)
    // if swa_full is enabled, this is set to 0 to simulate a non-SWA model
    int32_t n_swa;

    // n_swa for server_prompt::get_reuse(): 0 with a recurrent state, which holds one position only
    int32_t n_swa_reuse;

    // slots / clients
    std::vector<server_slot> slots;

    int trace = 0;        // env: LLAMA_TRACE
    int slots_debug = 0;  // env: LLAMA_SERVER_SLOTS_DEBUG
    int slots_n_diff = 0; // env: LLAMA_SERVER_SLOTS_N_DIFF

    int n_empty_consecutive = 0;

    std::unique_ptr<server_prompt_cache> prompt_cache;
    std::unique_ptr<server_disk_cache> disk_cache;
    std::string disk_model_key;

    // the context checkpoints go to the disk cache on a thread of their own, the prompt does not wait for them. A
    // checkpoint stays in RAM until it is written, then the slot keeps it as its file (ckpt_drain())
    // an idle slot moved to the disk cache (flush_idle_slots()): its state was copied to RAM and the slot cleared, the
    // same thread writes the snapshot
    struct snap_job {
        int32_t              id_slot = -1;
        std::string          key;
        server_prompt        prompt;
        llama_pos            pos_min  = -1;
        uint32_t             swa_win  = 0;
        std::vector<char>    packed;   // the tokens of the state
        std::unique_ptr<uint8_t[]> state; // llama_state_seq_get_data(): io header + the state of the slot file
        size_t               state_size = 0;
        std::vector<llama_state_run> runs; // the tensor data in it
        std::vector<uint8_t> data_dft;
        std::vector<uint8_t> data_spec;
        int64_t              t_queued = 0;
    };
    // what a lookup has to know of a snapshot that is not written yet
    struct snap_info {
        std::string   key;
        server_prompt prompt;
        llama_pos     pos_min = -1;
    };
    struct ckpt_job {
        std::shared_ptr<const common_prompt_checkpoint> ckpt;
        std::string       key;
        std::vector<char> prefix; // the tokens before the checkpoint, its name on the disk cache
        std::shared_ptr<snap_job> snap; // set: a snapshot instead of a checkpoint
        std::shared_ptr<const snap_info> info;
    };
    std::thread             ckpt_thread;
    std::mutex              ckpt_mtx;
    std::condition_variable ckpt_cv;
    std::deque<ckpt_job>    ckpt_jobs;  // guarded by ckpt_mtx
    std::vector<std::pair<std::shared_ptr<const common_prompt_checkpoint>, std::string>> ckpt_done; // guarded by ckpt_mtx
    int32_t                 ckpt_busy = 0;     // guarded by ckpt_mtx
    std::vector<std::shared_ptr<const snap_info>> snaps; // guarded by ckpt_mtx: the snapshots queued or being written
    bool                    ckpt_stop = false; // guarded by ckpt_mtx
    std::unordered_set<const common_prompt_checkpoint *> ckpt_pending; // main thread

    // kv_append handles whose slot state was moved to the disk cache: the packed tokens of the state, see
    // keep_kv_handle_on_disk(). The newest 64 are kept; a kv_append on one runs as a prompt that the disk cache resumes
    std::map<std::string, std::vector<char>> kv_handles_on_disk;
    std::deque<std::string>                  kv_handles_on_disk_order;

    server_metrics metrics;

    // queued prompt stats - llama_decode() is async, so the timing is only valid after a sync
    // note: kept out of server_metrics, which is copied as-is into the task result
    int64_t  t_decode_start  = 0; // start of the last submitted decode
    int64_t  t_prompt_start  = 0; // start of the oldest queued prompt decode
    uint64_t n_prompt_queued = 0;

    json json_ui_settings = json::object();

    server_slot_sched slot_sched;

    std::string model_name; // name of the loaded model, to be used by API
    std::set<std::string> model_aliases; // additional names for the model
    std::set<std::string> model_tags;    // informational tags

    bool sleeping = false;
    ggml_backend_cuda_suspend_prepare_t gpu_suspend_prepare = nullptr;
    ggml_backend_cuda_suspend_set_t gpu_suspend_set = nullptr;
    ggml_backend_cuda_suspend_target_t gpu_suspend_target = nullptr;
    ggml_backend_cuda_suspend_release_t gpu_suspend_release = nullptr;
    std::atomic<bool> gpu_suspended{false};
    bool gpu_resume_waiting_logged = false;
    int64_t t_gpu_resume_fail_us = 0;
    std::vector<int> gpu_suspend_tasks;

    int64_t t_last_load_progress_ms = 0;

    // the context other threads may use (with_llama_context), and how many there were
    std::mutex      mutex_ctx_pub;
    llama_context * ctx_pub = nullptr;
    uint64_t        ctx_generation = 0;

    void publish_ctx(llama_context * ctx) {
        std::lock_guard<std::mutex> lock(mutex_ctx_pub); // waits for a user of the old one
        ctx_generation += ctx != nullptr;
        ctx_pub = ctx;
    }

    // keeps the prompts for the next start, the idle slots included (--cache-ram-disk)
    void flush_prompt_cache() {
        if (!prompt_cache || !prompt_cache->disk) {
            return;
        }

        for (auto & slot : slots) {
            if (!slot.is_processing()) {
                slot.prompt_save(*prompt_cache);
            }
        }

        prompt_cache->flush_to_disk();
    }

    void destroy() {
        flush_prompt_cache();

        publish_ctx(nullptr);
        spec.reset();
        spec_init.reset();

        ctx_dft   = nullptr;
        model_dft = nullptr;

        llama_init.reset();

        ctx_tgt = nullptr;
        model_tgt = nullptr;
        abort_cb_armed = false;

        mtmd_embd_cache.clear();
        mtmd_free(mctx);
        mctx = nullptr;
    }

    void handle_sleeping_state(bool new_state) {
        GGML_ASSERT(sleeping != new_state);
        if (new_state) {
            if (callback_state) {
                callback_state(SERVER_STATE_SLEEPING, {});
                // note: for sleeping == false, event is emitted by load_model()
            }
            SRV_INF("%s", "server is entering sleeping state\n");
            flush_disk_cache();
            destroy();
        } else {
            SRV_INF("%s", "server is exiting sleeping state\n");
            if (!load_model(params_base)) {
                GGML_ABORT("failed to reload model after sleeping");
            }
        }
        sleeping = new_state;
    }

    struct load_progress_data {
        server_context_impl * ctx;
        std::string stage;
        std::vector<std::string> stages;
        int64_t t_last_load_progress_ms = 0;
        load_progress_data(server_context_impl * ctx, const std::string & stage) : ctx(ctx), stage(stage) {}
    };
    static bool load_progress_callback(float progress, void * user_data) {
        auto * d = static_cast<load_progress_data *>(user_data);
        GGML_ASSERT(d);
        // always emit the first and final sample; throttle the rest to one per 200ms
        {
            auto & t_last = d->t_last_load_progress_ms;
            const int64_t t_now = ggml_time_ms();
            const bool first = t_last == 0;
            const bool done  = progress >= 1.0f;
            const bool throttled = !first && !done && (t_now - t_last) < 200;
            if (throttled) {
                return true;
            }
            t_last = t_now;
        }
        if (d->ctx->callback_state) {
            d->ctx->callback_state(SERVER_STATE_LOADING, {
                {"stages", d->stages},
                {"current", d->stage},
                {"value", progress},
            });
        }
        return true;
    }

    bool configure_gpu_suspend() {
        if (params_base.split_mode != LLAMA_SPLIT_MODE_NONE && params_base.split_mode != LLAMA_SPLIT_MODE_LAYER) {
            SRV_ERR("%s", "--can-suspend requires --split-mode none or layer\n");
            return false;
        }
        const auto reg = ggml_backend_reg_by_name("CUDA");
        if (reg == nullptr) {
            SRV_ERR("%s", "--can-suspend requires a CUDA backend\n");
            return false;
        }
        const auto configure = reinterpret_cast<ggml_backend_cuda_suspend_configure_t>(
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_suspend_configure"));
        gpu_suspend_prepare = reinterpret_cast<ggml_backend_cuda_suspend_prepare_t>(
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_suspend_prepare"));
        gpu_suspend_set = reinterpret_cast<ggml_backend_cuda_suspend_set_t>(
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_suspend_set"));
        if (!configure || !gpu_suspend_prepare || !gpu_suspend_set || !configure(params_base.suspend_devices.c_str())) {
            SRV_ERR("cannot configure CUDA suspend on %s (requires CUDA VMM and physical devices)\n",
                    params_base.suspend_devices.c_str());
            return false;
        }
        if (params_base.suspend_free_ram > 0) {
            // the RAM backups of the suspended buffers only exist while suspended, freed after each restore
            gpu_suspend_release = reinterpret_cast<ggml_backend_cuda_suspend_release_t>(
                ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_suspend_release"));
            if (!gpu_suspend_release) {
                SRV_ERR("%s", "--suspend-free-ram: the CUDA backend cannot release the suspend backups\n");
                return false;
            }
        }
        if (!params_base.resume_hook.empty()) {
#if defined(__linux__)
            if (!std::filesystem::path(params_base.resume_hook).is_absolute() ||
                    access(params_base.resume_hook.c_str(), X_OK) != 0) {
                SRV_ERR("CUDA resume hook must be an executable at an absolute path: '%s'\n",
                        params_base.resume_hook.c_str());
                return false;
            }
            gpu_suspend_target = reinterpret_cast<ggml_backend_cuda_suspend_target_t>(
                ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_suspend_target"));
            if (!gpu_suspend_target) {
                SRV_ERR("%s", "CUDA backend does not support resume hook targets\n");
                return false;
            }
#else
            SRV_ERR("%s", "CUDA resume hooks are supported on Linux only\n");
            return false;
#endif
        }
        if (params_base.sleep_idle_seconds >= 0) {
            SRV_WRN("%s", "--can-suspend disables --sleep-idle-seconds\n");
            params_base.sleep_idle_seconds = -1;
        }
        return true;
    }

    bool run_gpu_resume_hook(bool quiet = false) const {
#if defined(__linux__)
        std::vector<std::string> args = { params_base.resume_hook };
        for (const auto & device : string_split<std::string>(params_base.suspend_devices, ',')) {
            unsigned char uuid[16];
            size_t restore_bytes;
            if (!gpu_suspend_target(device.c_str(), uuid, &restore_bytes)) {
                SRV_ERR("cannot read CUDA resume target for %s\n", device.c_str());
                return false;
            }
            constexpr char hex[] = "0123456789abcdef";
            std::string gpu_uuid = "GPU-";
            for (size_t i = 0; i < sizeof(uuid); ++i) {
                if (i == 4 || i == 6 || i == 8 || i == 10) {
                    gpu_uuid += '-';
                }
                gpu_uuid += hex[uuid[i] >> 4];
                gpu_uuid += hex[uuid[i] & 0xf];
            }
            args.emplace_back("--gpu");
            args.push_back(device + "," + gpu_uuid + "," + std::to_string(restore_bytes));
        }
        return server_run_resume_hook(args, params_base.resume_hook_timeout, quiet);
#else
        GGML_UNUSED(quiet);
        return false;
#endif
    }

    // A failed handoff leaves the model suspended so a later request can retry.
    const char * resume_gpu(bool run_hook = true, bool quiet = false, bool force_hook = false) {
        if (!gpu_suspended) {
            return nullptr;
        }
        if (run_hook && gpu_suspend_target) {
            if (!force_hook && t_gpu_resume_fail_us > 0 && ggml_time_us() - t_gpu_resume_fail_us < 500 * 1000) {
                return "CUDA resume hook failed; model remains suspended";
            }
            if (!run_gpu_resume_hook(quiet)) {
                t_gpu_resume_fail_us = ggml_time_us();
                return "CUDA resume hook failed; model remains suspended";
            }
        }
        if (!gpu_suspend_set(false)) {
            SRV_ERR("%s", "failed to restore GPU buffers; model stays suspended\n");
            t_gpu_resume_fail_us = ggml_time_us();
            return "Failed to restore CUDA buffers";
        }
        gpu_suspended = false;
        gpu_resume_waiting_logged = false;
        t_gpu_resume_fail_us = 0;
        if (params_base.suspend_free_ram > 0) {
            // the backups are not needed once restored; the RAM lent out comes back in the background, the expert
            // misses fill it, and the most used experts fill the rest when idle (on_idle)
            gpu_suspend_release();
            llama_moe_stream_grow(ctx_tgt);
            prefill_ram_cold = true;
        }
        queue_tasks.pop_all_deferred_tasks();
        return nullptr;
    }

    void reply_gpu_suspend(int id, bool success, const char * error) {
        if (!success) {
            send_error(id, error, ERROR_TYPE_UNAVAILABLE);
            return;
        }
        auto res = std::make_unique<server_task_result_control>();
        res->id = id;
        res->success = true;
        queue_results.send(std::move(res));
    }

    // tokens [from, to) hold media (a chunk that starts there, or one that started before and goes on): has_mtmd only
    // says that the server has a projector
    static bool tokens_have_media(const server_tokens & tokens, size_t from, size_t to) {
        if (!tokens.has_mtmd || from >= to || from >= tokens.size()) {
            return false;
        }
        if (tokens[from] == LLAMA_TOKEN_NULL) {
            return true;
        }
        const auto next = tokens.find_next_media_chunk(from);
        return next.first != nullptr && next.second < to;
    }

    // a media chunk of the prompt of the slot is not processed yet, so it may need the projector
    static bool slot_has_media_ahead(const server_slot & slot) {
        if (slot.state == SLOT_STATE_IDLE || slot.state == SLOT_STATE_DONE_PROMPT || slot.state == SLOT_STATE_GENERATING ||
                !slot.task || !slot.task->tokens.has_mtmd || slot.media_pre_encoded) {
            return false;
        }
        // before the prompt is processed, the cached prefix is not known yet
        const auto & tokens = slot.task->tokens;
        return tokens_have_media(tokens, slot.state == SLOT_STATE_PROCESSING_PROMPT ? media_from(slot) : 0, tokens.size());
    }

    // the first token of the prompt that is still to run
    static size_t media_from(const server_slot & slot) {
        return slot.has_swa_replay() ? (size_t) slot.swa_replay_idx : (size_t) slot.prompt.n_tokens();
    }

    // the vision projector is on its device only while it encodes: with the GPU expert tier, or with streamed experts and
    // ubatch_auto, where a prompt needs the memory more (every pass reads the experts again)
    bool mmproj_on_demand() const {
        return llama_moe_hot_enabled(ctx_tgt) || (params_base.ubatch_auto && params_base.moe_stream_threads > 0);
    }

    // with mmproj_on_demand(), the device memory of the vision projector is free while no active slot has a media chunk
    // to process: already before the tail of a prompt, whose small batch builds the tier. it is read again before the
    // next media encode
    void release_mmproj_if_unused() {
        if (mctx == nullptr || mmproj_resident || !mmproj_on_demand() || mtmd_device_memory_released(mctx) ||
                std::any_of(slots.begin(), slots.end(), slot_has_media_ahead)) {
            return;
        }
        if (mtmd_release_device_memory(mctx)) {
            // a tier built while the projector was resident would not use its memory: rebuilt with it by the next small batch
            llama_moe_hot_release(ctx_tgt);
        } else {
            mmproj_resident = true; // host memory, or audio
        }
    }

    // the projector cannot be released, see mtmd_release_device_memory()
    bool mmproj_resident = false;

    // ubatch_auto: the memory of the projector on its devices (weights and compute buffers), and the ubatch an image
    // needs to stay in one ubatch
    std::map<ggml_backend_dev_t, size_t> mmproj_dev_mem;
    uint32_t mmproj_ubatch_min = 0;

    // ubatch_auto: the device memory the projector takes back when it is restored for a media chunk of a prompt. With
    // mtmd_preencode it is gone again before the prompt workspace is reserved
    void update_mmproj_reserve() {
        if (mctx == nullptr || mmproj_resident || mtmd_preencode) {
            return;
        }
        const bool restore_ahead = mtmd_device_memory_released(mctx) && std::any_of(slots.begin(), slots.end(), slot_has_media_ahead);
        for (const auto & [dev, size] : mmproj_dev_mem) {
            llama_set_device_reserve(ctx_tgt, dev, restore_ahead ? size : 0);
        }
    }

    // the prompt of a slot, as llama counts it (llama_ubatch_prepare)
    static llama_prompt_pass_seq prompt_pass_seq(const server_slot & slot) {
        const int32_t n_replay = slot.n_swa_replay_rem();
        const int32_t n_new    = std::max(0, slot.task->n_tokens() - slot.prompt.n_tokens());
        return { slot.id, (uint32_t) slot.prompt.n_tokens(), (uint32_t) n_replay, (uint32_t) (n_replay + n_new) };
    }

    // the time the latest prompt took a slot, and how long a new group of prompts waits after it for more
    // (LLAMA_SERVER_GROUP_WAIT_MS, default 200, 0: off): prompts sent at once reach their slots one after the other
    int64_t t_prompt_started_us = 0;
    const int64_t group_wait_us = []() {
        const char * e = getenv("LLAMA_SERVER_GROUP_WAIT_MS");
        return (int64_t) (e ? atoi(e) : 200) * 1000;
    }();

    // the planned prompt passes (add_planned_prefill_step) are timed: the planner estimates the next ones from them
    // (notes/planner-v2.md)
    server_prefill_timing prefill_timing;
    // the file the pass times are saved to (--prefill-timing-state)
    std::string prefill_timing_path;
    // the monitor reads prefill_timing (prefill_timing_json): the loop changes it under this
    std::mutex prefill_timing_mutex;
    int64_t    prefill_tier_mib = 0; // the tier at the last pass, for the monitor
    // --suspend-free-ram: from a resume until the RAM it took back is full again, by the misses or while idle
    // (llama_moe_stream_refilling), more experts come from the disk: the passes, reservations and decoder flushes then are
    // slower than usual and not samples
    std::atomic<bool> prefill_ram_cold{false};
    struct {
        int64_t t_start_us = -1; // -1: the batch is not a planned pass
        int64_t rows       = 0;
        server_prefill_pass_kind kind = SERVER_PREFILL_PASS_STREAM;
        int64_t tier_mib   = 0;     // the GPU tier there is
        int64_t used_mib   = 0;     // the one the pass computes with (0 in the prompt workspace)
        int64_t res_us0    = 0;     // llama_reserve_us at the start: a reservation inside the decode is not the pass
        bool    media      = false; // a sample only with mixed media (mtmd_mixed_causal)
        bool    ced_end    = false; // not a sample: it runs the second part of the model too
        bool    one_ubatch = true;  // else not a sample either
        // for the monitor: the plan's step, the limits before the pass, its reservation
        server_prefill_pass_kind plan_kind = SERVER_PREFILL_PASS_STREAM;
        int64_t plan_rows  = 0;
        int64_t plan_us    = 0;
        int32_t tier_rows  = 0;
        int32_t cpu_rows   = 0;
        int64_t reserve_us = 0;
        int64_t plan_dec_us = 0; // the CED decoder of plan_us
        std::vector<std::array<int32_t, 2>> slots; // slot id, tokens in the pass
        int64_t cells      = 0;     // of its longest prompt after it
        int64_t gap_us     = -1;    // the time since the pass before it in the run, less what the plan prices on its own
        bool    ring       = false; // it has the memory of the weights
    } prefill_pass;
    // LLAMA_WEIGHT_RING: the times of llama_weight_ring_us that are samples already
    int64_t ring_seen[3] = { 0, 0, 0 };
    int64_t ring_on_us   = 0; // of the weights that are not back yet
    // the gap of the next pass: when the last pass of the run ended (-1: none, or something not planned ran since), the
    // time of the steps since then that the plan prices on their own (CED checkpoint flushes)
    int64_t prefill_gap_t0       = -1;
    int64_t prefill_gap_priced_us = 0;

    // the last prefill runs, for the monitor (--monitor-port; under prefill_timing_mutex): a run is the prompts planned
    // together until none is pending, with its first plan, the greedy plan then and the passes as they ran
    struct prefill_run {
        int64_t t_start_us = 0;
        // slot id, tokens to compute, tokens cached, media tokens and SWA replay rows among those to compute, tokens left, task id
        std::vector<std::array<int32_t, 7>> prompts;
        int32_t n_first = 0;      // the prompts of the first plan (later ones joined the run)
        bool    priced  = false;
        int64_t gap_us  = 0;      // G of the first plan: its time per pass beyond the curve
        server_prefill_plan plan; // the first plan (and its greedy_steps), the slot_idxs of its steps are indices of prompts
        struct pass {
            // offset from t_start_us, time, kind (3: a checkpoint's decoder flush), planned kind, rows, planned rows,
            // planned us, reservation us, event flags, the most rows with the tier, tier MiB, the most rows without it, the CED decoder of the planned us
            std::array<int64_t, 13> v;
            std::vector<std::array<int32_t, 2>> rows; // index of the prompt, tokens (a flush: its decoder rows)
        };
        std::vector<pass> passes;

        // the prompt of a slot: it can have several in a run (one was cancelled), the last of them runs
        int32_t prompt_of(int32_t id_slot) const {
            const auto it = std::find_if(prompts.rbegin(), prompts.rend(), [&](const auto & pr) { return pr[0] == id_slot; });
            return (int32_t) (prompts.rend() - it) - 1;
        }

        // rows: slot id, tokens
        void add_pass(const std::array<int64_t, 13> & v, std::vector<std::array<int32_t, 2>> rows) {
            for (auto & r : rows) {
                r[0] = prompt_of(r[0]);
            }
            passes.push_back({ v, std::move(rows) });
        }
    };
    std::deque<prefill_run> prefill_runs;
    bool prefill_run_open = false;

    // the plan in force, under prefill_timing_mutex: its steps that are not done, the first one runs. the slot_idxs of the steps are
    // slot ids. every solve gets it back (server_prefill_plan_input::rest)
    struct prefill_plan_left {
        std::vector<server_prefill_step> steps;
        int64_t t_step_us = 0; // since when the first one runs
        int64_t gap_us    = 0;
        bool    priced    = false;
    } prefill_left;

    // the plan before the next pass, false if it is what was left of the one before
    bool prefill_left_set(const server_prefill_plan & plan, const std::vector<server_slot *> & active, const server_prefill_costs & costs) {
        std::vector<server_prefill_step> steps = plan.steps;
        for (auto & st : steps) {
            for (auto & idx : st.slot_idxs) {
                idx = active[idx]->id;
            }
            if (st.type == SERVER_PREFILL_STEP_DEDUP_COPY) {
                st.src_slot_idx = active[st.src_slot_idx]->id;
            }
        }
        std::lock_guard<std::mutex> lock(prefill_timing_mutex);
        auto & left = prefill_left;
        const bool same = left.priced == costs.priced && std::equal(steps.begin(), steps.end(), left.steps.begin(), left.steps.end(),
            [](const auto & a, const auto & b) {
                return a.type == b.type && a.kind == b.kind && a.slot_idxs == b.slot_idxs && a.n_tokens_per == b.n_tokens_per;
            });
        left = { std::move(steps), ggml_time_us(), costs.gap_us, costs.priced };
        return !same;
    }

    // what is left of it, for these slots. empty: one of its prompts is gone
    std::vector<server_prefill_step> prefill_left_of(const std::vector<server_slot *> & active) {
        std::lock_guard<std::mutex> lock(prefill_timing_mutex);
        std::vector<server_prefill_step> steps = prefill_left.steps;
        bool all = true;
        const auto to_idx = [&](int32_t & id) {
            const auto it = std::find_if(active.begin(), active.end(), [&](const auto * slot) { return slot->id == id; });
            all = all && it != active.end();
            id  = (int32_t) (it - active.begin());
        };
        for (auto & st : steps) {
            std::for_each(st.slot_idxs.begin(), st.slot_idxs.end(), to_idx);
            if (st.type == SERVER_PREFILL_STEP_DEDUP_COPY) {
                to_idx(st.src_slot_idx);
            }
        }
        return all ? steps : std::vector<server_prefill_step> {};
    }

    void prefill_left_step_done() {
        std::lock_guard<std::mutex> lock(prefill_timing_mutex);
        if (!prefill_left.steps.empty()) {
            prefill_left.steps.erase(prefill_left.steps.begin());
            prefill_left.t_step_us = ggml_time_us();
        }
    }

    // the time until the prompt of a slot is done (ms): as planned, or at its speed so far without a (priced) plan. -1: not known
    int64_t prompt_remaining_ms(const server_slot & slot) {
        const int64_t n_left = (int64_t) slot.task->n_tokens() - slot.prompt.n_tokens();
        if (n_left <= 0) {
            return 0;
        }
        {
            std::lock_guard<std::mutex> lock(prefill_timing_mutex);
            int64_t sum = 0;
            int64_t us  = -1; // with the last step of the slot
            for (size_t i = 0; prefill_left.priced && i < prefill_left.steps.size(); ++i) {
                const auto & st = prefill_left.steps[i];
                const int64_t step_us = st.est_us + st.dec_us + (i > 0 && st.type == SERVER_PREFILL_STEP_BATCH ? prefill_left.gap_us : 0);
                sum += i > 0 ? step_us : std::max<int64_t>(0, step_us - (ggml_time_us() - prefill_left.t_step_us));
                if (std::find(st.slot_idxs.begin(), st.slot_idxs.end(), slot.id) != st.slot_idxs.end()) {
                    us = sum;
                }
            }
            if (us >= 0) {
                return us/1000;
            }
        }
        const int64_t n_done = (int64_t) slot.prompt.n_tokens() - (int64_t) slot.stats.n_prompt_cached;
        return n_done > 0 ? (int64_t) ((double) slot.stats.t_elapsed_us()/1000*n_left/n_done) : -1;
    }

    // prompt processing progress, for the clients that asked for it
    void send_progress(server_slot & slot) {
        if (slot.task->params.stream && slot.task->params.return_progress) {
            send_partial_response(slot, {}, true);
        }
    }

    // no prompt that has started is left: the next one begins a run, without a gap since the last pass
    void prefill_run_end() {
        prefill_gap_t0 = -1;
        {
            std::lock_guard<std::mutex> lock(prefill_timing_mutex);
            prefill_run_open = false;
            prefill_left     = {};
        }
        prefill_timing_save();
    }

    int64_t moe_hot_mib() const {
        return (int64_t) (llama_moe_hot_bytes(ctx_tgt) >> 20);
    }

    // the time the contexts spent on reservations so far (the draft context reserves in the same decodes)
    int64_t reserve_us_all() const {
        return llama_reserve_us(ctx_tgt) + (ctx_dft ? llama_reserve_us(ctx_dft) : 0);
    }

    // LLAMA_WEIGHT_RING, since the last call: the time that a pass waited for weights, and the time that taking and giving back their memory
    // took (a sample when they are back)
    std::array<int64_t, 2> ring_us_new() {
        int64_t now[3];
        if (!llama_weight_ring_us(ctx_tgt, &now[0], &now[1], &now[2])) {
            return { 0, 0 };
        }
        const int64_t wait = now[0] - ring_seen[0], on = now[1] - ring_seen[1], off = now[2] - ring_seen[2];
        std::copy(now, now + 3, ring_seen);
        ring_on_us += on;
        if (off > 0) {
            std::lock_guard<std::mutex> lock(prefill_timing_mutex);
            prefill_timing.add_ring_switch(ring_on_us + off);
            ring_on_us = 0;
        }
        return { wait, on + off };
    }

    // the slots with a prompt to process (new or in progress), in the order of their ids
    std::vector<server_slot *> prompt_slots() {
        std::vector<server_slot *> res;
        for (auto & slot : slots) {
            if (slot.task && slot.task->type != SERVER_TASK_TYPE_TTS && slot.task->type != SERVER_TASK_TYPE_REALTIME &&
                    slot.task->type != SERVER_TASK_TYPE_TRANSCRIBE_RT &&
                    (slot.state == SLOT_STATE_STARTED || slot.state == SLOT_STATE_PROCESSING_PROMPT)) {
                res.push_back(&slot);
            }
        }
        return res;
    }

    // move the sequences of gen (in increasing order) to the streams 0, 1, ..., the others take their streams
    void compact_streams(llama_context * ctx, const std::vector<server_slot *> & gen) {
        llama_memory_t mem = ctx ? llama_get_memory(ctx) : nullptr;
        if (mem == nullptr || llama_memory_seq_stream(mem, gen[0]->id) < 0) {
            return;
        }
        bool consecutive = true;
        for (size_t i = 1; i < gen.size(); ++i) {
            consecutive = consecutive && llama_memory_seq_stream(mem, gen[i]->id) == llama_memory_seq_stream(mem, gen[0]->id) + (int32_t) i;
        }
        if (consecutive) {
            return;
        }
        // the swaps move the KV through host memory: the last decodes (e.g. a draft injection) must be done
        llama_synchronize(ctx_tgt);
        if (ctx_dft) {
            llama_synchronize(ctx_dft);
        }
        const int64_t t_start = ggml_time_us();
        // the sequence in each stream
        std::vector<llama_seq_id> seq_at(slots.size(), -1);
        for (const auto & slot : slots) {
            seq_at[llama_memory_seq_stream(mem, slot.id)] = slot.id;
        }
        for (size_t i = 0; i < gen.size(); ++i) {
            const int32_t s = llama_memory_seq_stream(mem, gen[i]->id);
            if (s != (int32_t) i) {
                const llama_seq_id other = seq_at[i];
                llama_seq_stream_swap(ctx, gen[i]->id, other); // a sparse KV may map more cells: the GPU tier makes room
                seq_at[s] = other;
                seq_at[i] = gen[i]->id;
            }
        }
        SRV_INF("moved %zu sequences to consecutive streams in %.1f ms\n", gen.size(), (ggml_time_us() - t_start)/1000.0);
    }

    // ubatch_auto: the size of the prompt batches, a multiple of the ubatch the prompt runs with. every ubatch costs
    // a pass over the streamed experts, so a batch of -b cut into [ub][rest] would cost two passes for one ub and a
    // remainder. the ubatch is selected here, before the batch is built (after the media of a new prompt are encoded)
    int32_t n_batch_prompt(bool starting) {
        const int32_t n_batch = llama_n_batch(ctx_tgt);
        if (!params_base.ubatch_auto) {
            return n_batch;
        }
        int64_t n_pending = batch.size(); // the sampled and drafted tokens of the generating slots
        bool media = false;
        std::vector<llama_prompt_pass_seq> seqs;
        for (const auto & slot : slots) {
            // a new prompt selects its ubatch once its cached prefix is known and its media are encoded
            if (slot.state == SLOT_STATE_STARTED && !starting) {
                return n_batch;
            }
            if (slot.is_processing() && slot.task && slot.state != SLOT_STATE_GENERATING && slot.state != SLOT_STATE_DONE_PROMPT) {
                n_pending += std::max<int64_t>(0, (int64_t) slot.task->n_tokens() - (int64_t) slot.prompt.n_tokens());
                media     = media || (slot.has_swa_replay() ? slot.task->tokens.has_mtmd // the replay re-reads earlier tokens
                                                                : tokens_have_media(slot.task->tokens, (size_t) slot.prompt.n_tokens(), slot.task->tokens.size()));
                seqs.push_back(prompt_pass_seq(slot));
            }
        }
        // decode only: the context picks the decode workspace per sequence, a prompt plan here would switch every step
        if (seqs.empty()) {
            return n_batch;
        }
        const llama_prompt_pass pass = { seqs.data(), (int32_t) seqs.size(), media, /*tail=*/false, /*ring=*/false };
        const uint32_t n_rows   = (uint32_t) std::min<int64_t>(n_pending, n_batch);
        const uint32_t n_ubatch = n_rows > 0 ? llama_ubatch_prepare(ctx_tgt, &pass, n_rows, 0) : 0;
        if (n_ubatch == 0 || n_ubatch >= n_rows) {
            return n_batch;
        }
        return (n_batch / (int32_t) n_ubatch) * (int32_t) n_ubatch;
    }

    // before a media encode: make room for the projector on its device. Its size is the measured one of the encodes so
    // far (mtmd_device_memory_need), the first of them at load with the largest image
    void restore_mmproj() {
        if (mctx != nullptr && mtmd_device_memory_released(mctx)) {
            ggml_backend_dev_t dev = nullptr;
            const size_t need = mtmd_device_memory_need(mctx, &dev);
            if (need == 0) {
                llama_workspace_shrink(ctx_tgt);
            } else if (!llama_device_room(ctx_tgt, dev, need)) {
                SRV_WRN("no room for the %.0f MiB of the projector\n", need/1048576.0);
            }
            if (!mtmd_restore_device_memory(mctx)) {
                SRV_ERR("%s", "failed to restore the mmproj weights\n");
            }
        }
    }

    // projector first (LLAMA_SERVER_MTMD_PREENCODE, default 1): all media of the prompts after their cached prefixes are
    // encoded, their embeddings wait in host memory, and the projector releases its device memory before the compute
    // buffers of the prompts are reserved, instead of sharing the device with them during the prompts
    bool mtmd_preencode = true;

    // encode the media of all prompts that are not encoded yet. returns whether there were any
    bool preencode_pending() {
        if (mctx == nullptr || !mtmd_preencode) {
            return false;
        }
        bool any = false;
        for (auto & slot : slots) {
            if (slot.state != SLOT_STATE_PROCESSING_PROMPT || !slot_has_media_ahead(slot)) {
                continue;
            }
            any = true;
            if (!preencode_media(slot)) {
                SLT_ERR(slot, "%s", "failed to encode the media of the prompt\n");
                send_error(slot, "failed to process mtmd chunk", ERROR_TYPE_SERVER);
                slot.release();
            }
        }
        if (any && !mmproj_resident && !mtmd_device_memory_released(mctx) &&
                !std::any_of(slots.begin(), slots.end(), slot_has_media_ahead)) {
            mmproj_resident = !mtmd_release_device_memory(mctx); // host memory, or audio
        }
        return any;
    }

    // encode the media chunk at idx, batched with as many following uncached compatible chunks as possible
    // stores per-chunk shared embedding buffers in slot.media_embds and inserts image embeddings into mtmd_embd_cache
    // n_batches and n_cached count the encoded batches and the chunks that needed no encode
    // returns 0 on success
    int encode_mtmd_batch_from(server_slot & slot, size_t idx, int & n_batches, int & n_cached) {
        const auto & input_tokens = slot.task->tokens;
        const auto * first_chunk = input_tokens.find_chunk(idx).get();

        if (slot.media_embds.count(first_chunk) != 0) {
            return 0;
        }

        const bool   use_cache  = mtmd_embd_cache.enabled();
        const size_t n_embd_inp = (size_t) llama_model_n_embd_inp(model_tgt);

        auto take_cached = [&](const mtmd_input_chunk * chunk, const server_mtmd_key & key, size_t idx_chunk) {
            auto cached = mtmd_embd_cache.get(key);
            if (!cached) {
                return false;
            }
            GGML_ASSERT(cached->data.size() == mtmd_input_chunk_get_n_tokens(chunk) * n_embd_inp);
            slot.media_embds[chunk] = std::move(cached);
            n_cached++;
            SLT_DBG(slot, "mtmd embd cache hit at idx = %zu\n", idx_chunk);
            return true;
        };

        server_mtmd_key first_key;
        const bool first_hashable = use_cache && mtmd_input_chunk_encode_hash(first_chunk, first_key.hash.data());
        if (first_hashable && take_cached(first_chunk, first_key, idx)) {
            return 0;
        }

        struct batch_item {
            const mtmd_input_chunk * chunk;
            server_mtmd_key key;
            bool has_key;
        };
        std::vector<batch_item> items;
        std::unordered_map<server_mtmd_key, size_t, server_mtmd_key_hash> in_batch_keys;
        std::vector<std::pair<const mtmd_input_chunk *, size_t>> dup_chunks;

        mtmd::batch_ptr b(mtmd_batch_init(mctx));
        int32_t res = mtmd_batch_add_chunk(b.get(), first_chunk);
        GGML_ASSERT(res == 0); // we should never have an empty batch

        items.push_back({ first_chunk, first_key, first_hashable });
        if (first_hashable) {
            in_batch_keys[first_key] = 0;
        }

        // try batching as many following uncached compatible chunks as possible
        size_t idx_cur = idx;
        while (true) {
            auto [next_chunk_ptr, next_idx] = input_tokens.find_next_media_chunk(idx_cur);
            if (next_chunk_ptr == nullptr) {
                break;
            }
            const auto * next_chunk = next_chunk_ptr->get();
            idx_cur = next_idx;

            if (slot.media_embds.count(next_chunk) != 0) {
                continue;
            }

            server_mtmd_key next_key;
            const bool next_hashable = use_cache && mtmd_input_chunk_encode_hash(next_chunk, next_key.hash.data());
            if (next_hashable) {
                if (take_cached(next_chunk, next_key, next_idx)) {
                    continue;
                }
                if (auto it = in_batch_keys.find(next_key); it != in_batch_keys.end()) {
                    dup_chunks.push_back({ next_chunk, it->second });
                    continue;
                }
            }

            res = mtmd_batch_add_chunk(b.get(), next_chunk);
            SLT_DBG(slot, "try adding media chunk idx = %zu to batch, res = %d\n", next_idx, res);
            if (res != 0) {
                break; // batch is full or chunk is not compatible
            }
            const size_t item_idx = items.size();
            items.push_back({ next_chunk, next_key, next_hashable });
            if (next_hashable) {
                in_batch_keys[next_key] = item_idx;
            }
        }

        const int n_added = (int) items.size();
        SLT_TRC(slot, "encoding mtmd batch from idx = %zu, n_chunks = %d\n", idx, n_added);

        restore_mmproj();

        queue_tasks.yield_to_queue([&]() {
            const int64_t t_enc_us = llama_monitor_now_us();
            res = mtmd_batch_encode(b.get());
            if (res == 0) {
                llama_monitor_event ev = {};
                ev.type   = LLAMA_MONITOR_EV_MEDIA;
                ev.flags  = (uint16_t) slot.id;
                ev.t_us   = t_enc_us;
                ev.dur_us = llama_monitor_now_us() - t_enc_us;
                ev.n[1]   = n_added;
                ev.x[0]   = slot.prompt.tokens.pos_next();
                size_t n_tok = mtmd_input_chunk_get_n_tokens(first_chunk);
                ev.kind   = mtmd_input_chunk_get_type(first_chunk) == MTMD_INPUT_CHUNK_TYPE_AUDIO ? 2 : 0;
                ev.n[0]   = (int32_t) n_tok;
                ev.x[1]   = ev.x[0] + (int64_t) n_tok - 1;
                llama_monitor_emit(slot.ctx_tgt, &ev);
            }
        });

        if (res != 0) {
            SLT_ERR(slot, "failed to encode mtmd batch for chunk idx = %zu, res = %d\n", idx, res);
            return -1;
        }
        n_batches++;

        std::vector<std::shared_ptr<const server_mtmd_embd>> item_embds(items.size());
        for (size_t i = 0; i < items.size(); ++i) {
            const auto & item = items[i];
            const float * embd_ptr = mtmd_batch_get_output_embd(b.get(), item.chunk);
            if (!embd_ptr) {
                SLT_ERR(slot, "missing encoded embedding for chunk %zu in batch from idx = %zu\n", i, idx);
                return -1;
            }
            const size_t n_tok = mtmd_input_chunk_get_n_tokens(item.chunk);
            const size_t n_floats = n_tok * n_embd_inp;
            auto entry = std::make_shared<server_mtmd_embd>();
            entry->data.assign(embd_ptr, embd_ptr + n_floats);
            if (item.has_key) {
                mtmd_embd_cache.put(item.key, entry);
            }
            item_embds[i] = entry;
            slot.media_embds[item.chunk] = std::move(entry);
        }

        for (const auto & [dup_chunk, item_idx] : dup_chunks) {
            slot.media_embds[dup_chunk] = item_embds[item_idx];
            n_cached++;
        }

        if (use_cache) {
            SLT_DBG(slot, "mtmd embd cache updated (%.1f / %.1f MiB, %zu entries)\n",
                    mtmd_embd_cache.cur_bytes / 1048576.0, mtmd_embd_cache.max_bytes / 1048576.0,
                    mtmd_embd_cache.entry_count());
        }
        return 0;
    }

    std::shared_ptr<const server_mtmd_embd> resolve_mtmd_embd(server_slot & slot, size_t idx) {
        const auto * chunk = slot.task->tokens.find_chunk(idx).get();
        if (auto it = slot.media_embds.find(chunk); it != slot.media_embds.end()) {
            return it->second;
        }
        int n_batches = 0;
        int n_cached  = 0;
        if (encode_mtmd_batch_from(slot, idx, n_batches, n_cached) != 0) {
            return nullptr;
        }
        if (n_batches == 0) {
            SLT_INF(slot, "mtmd embd cache hit at idx = %zu (%.1f / %.1f MiB, %zu entries)\n",
                    idx, mtmd_embd_cache.cur_bytes / 1048576.0, mtmd_embd_cache.max_bytes / 1048576.0,
                    mtmd_embd_cache.entry_count());
        }
        auto it = slot.media_embds.find(chunk);
        return it != slot.media_embds.end() ? it->second : nullptr;
    }

    // returns false on error, the caller releases the slot
    bool preencode_media(server_slot & slot) {
        const auto & tokens = slot.task->tokens;
        const size_t n_past = media_from(slot);

        // the first media chunk at or after n_past
        size_t first = 0;
        if (n_past < tokens.size() && tokens[n_past] == LLAMA_TOKEN_NULL) {
            const auto [c, c_start] = tokens.find_chunk_start(n_past);
            first = c ? c_start : n_past;
        } else {
            const auto [c, i] = tokens.find_next_media_chunk(n_past);
            GGML_ASSERT(c != nullptr); // slot_has_media_ahead
            first = i;
        }

        const int64_t t_start = ggml_time_us();

        int n_batches = 0;
        int n_cached  = 0;
        size_t cur = first;
        for (;;) {
            const auto * c = tokens.find_chunk(cur).get();
            if (slot.media_embds.count(c) == 0) {
                if (encode_mtmd_batch_from(slot, cur, n_batches, n_cached) != 0) {
                    return false;
                }
            }
            const auto [next_c, next_i] = tokens.find_next_media_chunk(cur);
            if (next_c == nullptr) {
                break;
            }
            cur = next_i;
        }
        slot.media_pre_encoded = true;
        if (mtmd_embd_cache.enabled()) {
            SLT_INF(slot, "projector first: media encoded in %d batches (%d cached) in %.0f ms (embd cache: %.1f / %.1f MiB, %zu entries)\n",
                    n_batches, n_cached, (ggml_time_us() - t_start)/1000.0,
                    mtmd_embd_cache.cur_bytes / 1048576.0, mtmd_embd_cache.max_bytes / 1048576.0,
                    mtmd_embd_cache.entry_count());
        } else {
            SLT_INF(slot, "projector first: media encoded in %d batches in %.0f ms\n",
                    n_batches, (ggml_time_us() - t_start)/1000.0);
        }
        return true;
    }

#ifdef LLAMA_PLAYGROUND
    // the images of the prompt that is processed now, for the playground to compute it again. the cache has the ones that were
    // encoded for it. the others, whose KV came from the disk cache, are encoded now. nothing if it does not work with this model
    std::vector<server_playground::media> playground_media(server_slot & slot) {
        std::vector<server_playground::media> res;
        const auto & tokens = slot.task->tokens;
        if (!mtmd_mixed_causal || tokens.n_media() == 0) {
            return res;
        }
        for (size_t idx = 0; ; ) {
            const auto next = tokens.find_next_media_chunk(idx);
            if (next.first == nullptr) {
                break;
            }
            const auto * chunk = next.first->get();
            const auto * image = mtmd_input_chunk_get_tokens_image(chunk);
            idx = next.second;
            const auto embd = resolve_mtmd_embd(slot, idx);
            if (!embd) {
                res.clear();
                break;
            }
            server_playground::media m;
            const llama_pos pos_0 = tokens.pos_next(idx);
            m.start   = idx;
            m.pos_end = pos_0 + mtmd_input_chunk_get_n_pos(chunk);
            m.embd    = { embd, &embd->data };
            // the positions of add_mtmd_chunk()
            for (size_t i = 0; i < mtmd_input_chunk_get_n_tokens(chunk); ++i) {
                const llama_pos p = pos_0 + (llama_pos) i;
                m.pos.push_back({ p, p, p, p });
                if (image && mtmd_decode_use_mrope(mctx)) {
                    const auto rel = mtmd_image_tokens_get_decoder_pos(image, pos_0, i);
                    m.pos.back() = { (llama_pos) rel.t, (llama_pos) rel.y, (llama_pos) rel.x, (llama_pos) rel.z };
                }
            }
            res.push_back(std::move(m));
        }
        mtmd_embd_cache.clear();
        release_mmproj_if_unused();
        return res;
    }
#endif

    // Called by the inference loop after all active slots have drained.
    void suspend_gpu_if_idle() {
        if (gpu_suspend_tasks.empty() ||
                std::any_of(slots.begin(), slots.end(), [](const auto & slot) { return slot.is_processing(); })) {
            return;
        }
        // the GPU expert tier is a cache: freed (along with any large prefill workspace) rather than backed up to host memory
        llama_workspace_shrink(ctx_tgt);
        llama_synchronize(ctx_tgt);
        if (ctx_dft) {
            llama_synchronize(ctx_dft);
        }
        // RAM lent out while suspended: released before the backups of the CUDA buffers are allocated in it
        if (params_base.suspend_free_ram > 0) {
            mtmd_embd_cache.clear();
            llama_moe_stream_shrink(ctx_tgt, params_base.suspend_free_ram);
        }
        const bool success = gpu_suspend_set(true);
        gpu_suspended = true;
        if (!success) {
            resume_gpu(false);
        }
        for (const int id : gpu_suspend_tasks) {
            reply_gpu_suspend(id, success, "Failed to release CUDA buffers");
        }
        gpu_suspend_tasks.clear();
    }

    // load the model and initialize llama_context
    // this may also be called to resume from sleeping state
    bool load_model(common_params & params) {
        load_progress_data load_progress_text  (this, "text_model");
        load_progress_data load_progress_mmproj(this, "mmproj_model");
        load_progress_data load_progress_spec  (this, "spec_model");

        const bool is_resume = sleeping;

        params_base = params;
        if (!params_base.resume_hook.empty() && !params_base.can_suspend) {
            SRV_ERR("%s", "--resume-hook requires --can-suspend\n");
            return false;
        }
        if (!is_resume && params_base.can_suspend && !configure_gpu_suspend()) {
            return false;
        }
        const auto output_limits = server_output_limits(params_base);
        params_base.n_outputs_max = output_limits.total;
        params_base.n_outputs_max_per_seq = output_limits.per_seq;

        const bool has_mmproj = !params.mmproj.path.empty();
        const bool has_draft = params.speculative.has_dft();
        const bool spec_mtp = std::find(params_base.speculative.types.begin(),
                                        params_base.speculative.types.end(),
                                        COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params_base.speculative.types.end();
        const bool has_spec = has_draft || spec_mtp;

        if (callback_state) {
            std::vector<std::string> stages = {"text_model"};
            if (has_spec) {
                stages.push_back("spec_model");
            }
            if (has_mmproj) {
                stages.push_back("mmproj_model");
            }
            load_progress_text.stages   = stages;
            load_progress_mmproj.stages = stages;
            load_progress_spec.stages   = stages;

            // trigger 0% progress
            load_progress_callback(0.0f, &load_progress_text);
        }


        SRV_INF("loading model '%s'\n", params.model.get_name().c_str());
        SRV_TRC("local path '%s'\n", params.model.path.c_str());

        std::string & mmproj_path = params_base.mmproj.path;
        const std::string media_marker = get_media_marker();
        mtmd_context_params mparams = mtmd_context_params_default();
        if (has_mmproj) {
            mparams.use_gpu          = params_base.mmproj_use_gpu;
            mparams.device           = params_base.mmproj_device;
            mparams.print_timings    = false;
            mparams.n_threads        = params_base.cpuparams.n_threads;
            mparams.flash_attn_type  = params_base.flash_attn_type;
            mparams.warmup           = params_base.warmup;
            // reserved at load (also for the fit) for the largest image (--image-max-tokens), an image prompt stays
            // within the memory of the load instead of growing the compute buffers of the projector later
            mparams.warmup_max       = true;
            mparams.image_min_tokens = params_base.image_min_tokens;
            mparams.image_max_tokens = params_base.image_max_tokens;
            mparams.video_image_min_tokens = params_base.video_image_min_tokens;
            mparams.video_image_max_tokens = params_base.video_image_max_tokens;
            mparams.batch_max_tokens = params_base.mtmd_batch_max_tokens;
            mparams.media_marker     = media_marker.c_str();
            // progress callback
            mparams.progress_callback           = load_progress_callback;
            mparams.progress_callback_user_data = &load_progress_mmproj;
        }

        // get the memory usage of mmproj, also used to check image_max_tokens against n_ubatch
        mtmd_memory_usage mmproj_usage = {{}, -1, false};
        int64_t mmproj_usage_t_us = 0;
        if (has_mmproj) {
            int64_t t_start = ggml_time_us();
            // the compute buffers of the projector are only measured with the warmup reservation (nothing is allocated)
            mtmd_context_params mparams_usage = mparams;
            mparams_usage.warmup = true;
            mmproj_usage = mtmd_get_memory_usage(mmproj_path.c_str(), mparams_usage);
            mmproj_usage_t_us = ggml_time_us() - t_start;
        }

        // optionally fit mmproj memory usage
        // on resume params_base already holds the margin from the first load
        if (has_mmproj && params_base.fit_params && !is_resume) {
            const auto & mmproj_mem = mmproj_usage.backend_mem_usage;
            const int64_t t_elapsed = mmproj_usage_t_us;
            if (!mmproj_mem.empty()) {
                size_t total = 0;
                for (auto & [dev, size] : mmproj_mem) {
                    total += size;
                }
                SRV_TRC("[mtmd] estimated worst-case memory usage of mmproj is %.2f MiB (took %.2f ms)\n", total / (1024.0 * 1024.0), t_elapsed / 1000.0);
                GGML_ASSERT(!params_base.fit_params_target.empty());
                for (auto & [dev, size] : mmproj_mem) {
                    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
                        if (ggml_backend_dev_get(i) == dev) {
                            if (i < params_base.fit_params_target.size()) {
                                SRV_DBG("[mtmd] adding %.2f MiB to fit_params_target for device %s\n", size / (1024.0 * 1024.0), ggml_backend_dev_name(dev));
                                params_base.fit_params_target[i] += size;
                            }
                            break;
                        }
                    }
                }
            } else {
                SRV_ERR("%s", "[mtmd] failed to get memory usage of mmproj\n");
            }
        }

        // --ts-search: the layer splits measured without loading the model, then exit. with projector first, the
        // projector only has to fit next to the decode state
        if (params_base.ts_search) {
            std::map<ggml_backend_dev_t, size_t> extra_mem;
            if (has_mmproj && !mmproj_usage.backend_mem_usage.empty()) {
                extra_mem = mmproj_usage.backend_mem_usage;
            }
            const bool ok = common_ts_search(params_base, extra_mem);
            common_log_pause(common_log_main());
            exit(ok ? 0 : 1);
        }

        // note: the draft / MTP context is fitted together with the target model, see common_fit_extra_model
        // it is created with the target context as its ctx_other below (common_speculative_init_from_params)
        params_base.speculative.draft.ctx_paired = true;

        // attach a progress callback
        {
            params_base.load_progress_callback = load_progress_callback;
            params_base.load_progress_callback_user_data = &load_progress_text;
        }

        llama_init = common_init_from_params(params_base);

        model_tgt = llama_init->model();
        ctx_tgt   = llama_init->context();
        abort_cb_armed = false;

        if (model_tgt == nullptr) {
            SRV_ERR("failed to load model, '%s'\n", params_base.model.path.c_str());
            return false;
        }

        if (ctx_tgt == nullptr) {
            SRV_ERR("failed to create_context with model '%s'\n", params_base.model.path.c_str());
            return false;
        }

        vocab = llama_model_get_vocab(model_tgt);

        is_enc_dec = llama_model_has_encoder(model_tgt) && llama_model_has_decoder(model_tgt);
        if (is_enc_dec && params_base.n_parallel != 1) {
            SRV_ERR("%s", "encoder-decoder models only support one slot (-np 1)\n");
            return false;
        }

        try {
            decision.init(model_tgt);
            decision.n_spans_max = llama_n_spans_max(ctx_tgt);
        } catch (const std::exception & e) {
            SRV_ERR("failed to init decision model: %s\n", e.what());
            return false;
        }

        n_ctx = llama_n_ctx(ctx_tgt);

        add_bos_token = llama_vocab_get_add_bos(vocab);

        if (has_spec) {
            // spec_mtp doesn't use load a model internally, so we report 0.0 and 1.0 manually
            load_progress_callback(0.0f, &load_progress_spec);
            load_progress_spec.t_last_load_progress_ms = 0;  // reset so internal cbs aren't delayed

            {
                common_params params_dft = common_base_params_to_speculative(params_base);

                // progress callback
                params_dft.load_progress_callback           = load_progress_callback;
                params_dft.load_progress_callback_user_data = &load_progress_spec;

                spec_init = common_speculative_init_from_params(params_dft, model_tgt, ctx_tgt);
                model_dft = spec_init->model();
                ctx_dft   = spec_init->context();

                if (has_draft && model_dft == nullptr) {
                    SRV_ERR("failed to load draft model, '%s'\n", params_dft.model.path.c_str());
                    return false;
                }

                if (ctx_dft == nullptr) {
                    SRV_ERR("%s", "failed to create MTP context\n");
                    return false;
                }

                params_base.speculative.draft.ctx_tgt = ctx_tgt;
                params_base.speculative.draft.ctx_dft = ctx_dft;
            }

            load_progress_callback(1.0f, &load_progress_spec);
        }

        if (has_mmproj) {
            if (!is_resume) {
                mtmd_helper_log_set(common_log_default_callback, nullptr);
            }

            // the image must fit in one ubatch if the model needs non-causal attention on it
            // a non-causal model also has the text of the prompt in that ubatch, leave half of it to the text
            {
                const int n_ubatch = llama_n_ubatch(ctx_tgt);
                const bool is_mixed = use_mixed_batch();
                if (is_mixed || mmproj_usage.use_non_causal) {
                    const int n_max = is_mixed ? n_ubatch / 2 : n_ubatch;
                    if (mmproj_usage.image_max_tokens > n_max) {
                        SRV_WRN("cap image_max_tokens (original=%d) to %d (n_ubatch = %d) because %s\n", mmproj_usage.image_max_tokens, n_max, n_ubatch,
                                is_mixed ? "the model processes the prompt in one ubatch" : "model needs non-causal attention on image");
                        SRV_WRN("%s\n", "increase n_ubatch (-ub) to increase vision token budget");
                        mparams.image_max_tokens = n_max;
                        mparams.image_min_tokens = std::min(mparams.image_min_tokens, n_max);
                    }
                    if (mmproj_usage.video_image_max_tokens > n_max) {
                        SRV_WRN("cap video_image_max_tokens (original=%d) to %d (n_ubatch = %d)\n", mmproj_usage.video_image_max_tokens, n_max, n_ubatch);
                        mparams.video_image_max_tokens = n_max;
                        mparams.video_image_min_tokens = std::min(mparams.video_image_min_tokens > 0 ? mparams.video_image_min_tokens : mparams.image_min_tokens, n_max);
                    }

                    // ubatch_auto: the ubatch of a batch with media stays large enough for the largest image
                    const int n_img = std::min(n_max, std::max(mmproj_usage.image_max_tokens, mmproj_usage.video_image_max_tokens));
                    mmproj_ubatch_min = n_img > 0 ? (uint32_t) (is_mixed ? 2*n_img : n_img) : (uint32_t) n_ubatch;
                }
                llama_set_n_ubatch_min_embd(ctx_tgt, mmproj_ubatch_min);
            }
            mmproj_dev_mem = mmproj_usage.backend_mem_usage;

            mctx = mtmd_init_from_file(mmproj_path.c_str(), model_tgt, mparams);
            if (mctx == nullptr) {
                SRV_ERR("failed to load multimodal model, '%s'\n", mmproj_path.c_str());
                return false;
            }
            SRV_INF("loaded multimodal model, '%s'\n", mmproj_path.c_str());

            // the projector comes and goes: measure what it takes, the tier gives it no more
            if (mmproj_on_demand() && !mtmd_measure_device_memory(mctx)) {
                SRV_INF("%s", "the device memory of the projector is not measured (host memory, or audio)\n");
            }

            if (const char * env = getenv("LLAMA_SERVER_MTMD_PREENCODE")) {
                mtmd_preencode = atoi(env) != 0;
            }

            {
                int n_cache_images = 0;
                if (const char * env = getenv("LLAMA_SERVER_MTMD_CACHE_IMAGES")) {
                    n_cache_images = std::max(0, atoi(env));
                }
                // measured with the token limits of the user
                int max_img_tokens = std::max(mmproj_usage.image_max_tokens, mmproj_usage.video_image_max_tokens);
                if (max_img_tokens <= 0) {
                    max_img_tokens = llama_n_ubatch(ctx_tgt);
                }
                const size_t img_max_bytes = (size_t) max_img_tokens *
                        (size_t) llama_model_n_embd_inp(model_tgt) * sizeof(float);
                const size_t cache_max_bytes = (size_t) n_cache_images * img_max_bytes;
                mtmd_embd_cache.configure(cache_max_bytes);
                if (mtmd_support_vision(mctx)) {
                    if (n_cache_images > 0) {
                        SRV_INF("mmproj image embedding cache: enabled, up to %d worst-case images (%.1f MiB max, %d tokens/img, lazy allocated; LLAMA_SERVER_MTMD_CACHE_IMAGES=%d)\n",
                                n_cache_images, cache_max_bytes / 1048576.0, max_img_tokens, n_cache_images);
                    } else {
                        SRV_INF("mmproj image embedding cache: disabled (LLAMA_SERVER_MTMD_CACHE_IMAGES=0; worst-case %.1f MiB/img, %d tokens/img)\n",
                                img_max_bytes / 1048576.0, max_img_tokens);
                    }
                }
            }

            // causal model with a memory: encoded media chunks can share a batch with the text tokens (see can_mix_mtmd_chunk())
            {
                const char * env = getenv("LLAMA_SERVER_MTMD_MIXED");
                const bool env_on = env == nullptr || atoi(env) != 0;
                // DSpark injects the target features using linear positions.
                const bool dspark_ok = !mtmd_decode_use_mrope(mctx);
                const bool spec_ok = std::all_of(params_base.speculative.types.begin(), params_base.speculative.types.end(), [dspark_ok](common_speculative_type t) {
                    return t == COMMON_SPECULATIVE_TYPE_NONE || t == COMMON_SPECULATIVE_TYPE_DRAFT_MTP ||
                           (t == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK && dspark_ok) ||
                           (t >= COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE && t <= COMMON_SPECULATIVE_TYPE_NGRAM_CACHE);
                });
                const bool arch_ok = llama_model_supports_mixed_batch(model_tgt);
                const bool causal  = !mtmd_decode_use_non_causal(mctx, nullptr);
                mtmd_mixed_causal = env_on && arch_ok && causal && spec_ok && !use_mixed_batch();
                if (mtmd_mixed_causal) {
                    SRV_INF("%s\n", "media chunks are prefilled in the same batch as the text tokens (LLAMA_SERVER_MTMD_MIXED=0 to disable)");
                } else if (env_on && !use_mixed_batch()) {
                    SRV_INF("media chunks are prefilled on their own: %s\n",
                            !arch_ok ? "the model does not support mixed token/embedding batches" :
                            !causal  ? "the model uses non-causal attention on media" :
                                       "the speculative decoding type does not support mixed batches");
                }
            }

            init_opt.video_params.fps_target = params_base.video_fps;
            init_opt.video_params.timestamp_interval_ms = params_base.video_timestamp_interval_ms;
            init_opt.video_params.ffmpeg_bin_dir = params_base.video_ffmpeg_bin_dir.empty()
                                ? nullptr : params_base.video_ffmpeg_bin_dir.c_str();

            if (params_base.ctx_shift) {
                params_base.ctx_shift = false;
                SRV_WRN("%s\n", "ctx_shift is not supported by multimodal, it will be disabled");
            }

            if (params_base.n_cache_reuse) {
                params_base.n_cache_reuse = 0;
                SRV_WRN("%s\n", "cache_reuse is not supported by multimodal, it will be disabled");
            }
        } else {
            mtmd_embd_cache.configure(0);
        }
#ifdef LLAMA_PLAYGROUND
        mtmd_embd_cache.configure((size_t) 64 << 30); // all images of the recorded prompt, see playground_media()
#endif

        mtmd_cap = mtmd_helper_get_capabilities(model_tgt, mctx);
        // the helper only knows about the built-in video decoder
        mtmd_cap.video = mtmd_cap.video || (mtmd_cap.vision && init_opt.video_params.decoder != nullptr);

        if (!llama_memory_can_shift(llama_get_memory(ctx_tgt))) {
            if (params_base.ctx_shift) {
                params_base.ctx_shift = false;
                SRV_WRN("%s\n", "ctx_shift is not supported by this context, it will be disabled");
            }

            if (params_base.n_cache_reuse) {
                params_base.n_cache_reuse = 0;
                SRV_WRN("%s\n", "cache_reuse is not supported by this context, it will be disabled");
            }
        }

        if (llama_model_n_swa(model_tgt) == 0) {
            if (params_base.swa_full) {
                params_base.swa_full = false;
                SRV_WRN("%s\n", "swa_full is not supported by this model, it will be disabled");
            }
        }

        n_swa = params_base.swa_full ? 0 : llama_model_n_swa(model_tgt);

        // the min position of a hybrid memory is the position of its recurrent state, not the start of the SWA window
        n_swa_reuse = llama_model_is_recurrent(model_tgt) || llama_model_is_hybrid(model_tgt) ? 0 : n_swa;

        // Necessary similarity of prompt for slot selection
        slot_sched.slot_prompt_similarity = params_base.slot_prompt_similarity;
        slot_sched.n_swa_reuse            = n_swa_reuse;

        const int n_ctx_train = llama_model_n_ctx_train(model_tgt);

        {
            // note: the capping itself is done in n_ctx_slot(), here we only report it
            const int n_ctx_seq = llama_n_ctx_seq(ctx_tgt);

            if (params_base.kv_unified_per_slot > 0) {
                if (n_ctx_seq > params_base.kv_unified_per_slot) {
                    SRV_INF("capping per-slot context (%d) to --kv-unified-per-slot (%d)\n",
                            n_ctx_seq, params_base.kv_unified_per_slot);
                } else if (params_base.kv_unified_per_slot > n_ctx_seq) {
                    // cap is above the per-slot pool capacity, so it can never bind
                    SRV_WRN(
                        "--kv-unified-per-slot (%d) exceeds the per-slot pool capacity (%d) - cap has no effect, "
                        "slots are limited to %d (raise the KV pool with -c, or unset -c to size it to "
                        "n_parallel * kv_unified_per_slot)\n",
                        params_base.kv_unified_per_slot, n_ctx_seq, n_ctx_seq);
                }
            }

            const int n_ctx_capped = params_base.kv_unified_per_slot > 0 ?
                std::min(n_ctx_seq, params_base.kv_unified_per_slot) : n_ctx_seq;

            if (n_ctx_capped > n_ctx_train) {
                SRV_WRN("the slot context (%d) exceeds the training context of the model (%d) - capping\n",
                        n_ctx_capped, n_ctx_train);
            }
        }

        slots.clear();

        ctx_tgt_seq_rm_type = common_context_can_seq_rm(ctx_tgt);
        if (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_NO) {
            SRV_WRN("%s", "speculative decoding not supported by this context\n");
        }

        if (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL) {
            SRV_TRC("%s", "speculative decoding will use checkpoints\n");
        }

        // setup slots
        SRV_INF("initializing, n_slots = %d, n_ctx_slot = %d, kv_unified = '%s'\n",
                params_base.n_parallel, n_ctx_slot(), params_base.kv_unified ? "true" : "false");

        // initialize slots
        for (int i = 0; i < params_base.n_parallel; i++) {
            slots.emplace_back();
        }

        // try speculative decoding
        if (ctx_tgt_seq_rm_type != COMMON_CONTEXT_SEQ_RM_TYPE_NO) {
            try {
                // a draft without a model file of its own (MTP) keeps its adaptive state next to the target model
                auto & dft = params_base.speculative.draft;
                if (dft.adaptive_state.empty() && !getenv("LLAMA_SPEC_ADAPTIVE_STATE") &&
                        dft.mparams.path.empty() && !params_base.model.path.empty()) {
                    dft.adaptive_state = params_base.model.path + ".spec-adaptive";
                }
                spec.reset(common_speculative_init(params_base.speculative, params_base.n_parallel));
            } catch (const std::exception & e) {
                SRV_ERR("failed to initialize speculative decoding context: %s\n", e.what());
                if (params_base.speculative.has_synth()) {
                    return false;
                }
            }
        }

        if (ctx_dft) {
            ctx_dft_seq_rm_type = common_context_can_seq_rm(ctx_dft);
        }

        if (spec) {
            SRV_TRC("%s", "speculative decoding context initialized\n");
        } else {
            spec_init.reset();
            ctx_dft   = nullptr;
            model_dft = nullptr;
        }

        if (const uint32_t swa_win = llama_dsv4_swa_rollback_window(ctx_tgt); swa_win > 0) {
            slot_sched.swa_rollback_win = swa_win;
            SRV_INF("DeepSeek-V4.1 exact SWA rollback enabled (replay window = %u tokens; mid-prefill checkpoints disabled)\n", swa_win);
        }

        if (!spec && params_base.speculative.has_synth()) {
            SRV_ERR("%s", "synthetic acceptance requires an initialized speculative decoding context\n");
            return false;
        }

        // the copy shares the KV cells between 2 slots, and shifting a shared cell would move it for both
        {
            // a part of a sequence can be copied only if all of its cells are kept
            const auto is_exact = [](common_context_seq_rm_type type) {
                return type != COMMON_CONTEXT_SEQ_RM_TYPE_PART;
            };
            share_prompt_exact = is_exact(ctx_tgt_seq_rm_type) || (ctx_dft && is_exact(ctx_dft_seq_rm_type));

            // TODO: test the memory with a bounded rollback (RS), then enable it
            const auto is_supported = [](common_context_seq_rm_type type) {
                return type == COMMON_CONTEXT_SEQ_RM_TYPE_PART || type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;
            };

            const char * reason = nullptr;
            if (params_base.n_parallel < 2) {
                reason = "single slot";
            } else if (!params_base.kv_unified) {
                reason = "it needs --kv-unified";
            } else if (params_base.ctx_shift) {
                reason = "not compatible with --context-shift";
            } else if (params_base.n_cache_reuse > 0) {
                reason = "not compatible with --cache-reuse";
            } else if (n_swa > 0) {
                // TODO: the SWA cache reuses a cell only if it has 1 sequence, so the shared cells fill it up
                reason = "not supported with a sliding window, it needs --swa-full";
            } else if (!is_supported(ctx_tgt_seq_rm_type)) {
                reason = "not supported by the memory of this model";
            } else if (ctx_dft && !is_supported(ctx_dft_seq_rm_type)) {
                reason = "not supported by the memory of the draft model";
            } else if (!llama_uses_kv_rows(ctx_tgt)) {
                reason = "the model does not use KV rows";
            } else if (ctx_dft && !llama_uses_kv_rows(ctx_dft)) {
                reason = "the draft model does not use KV rows";
            }

            can_share_prompt = reason == nullptr;
            slot_sched.donor_exact = share_prompt_exact;

            if (can_share_prompt) {
                SRV_INF("prompt sharing between slots is enabled%s\n", share_prompt_exact ? " (copy at the end of the shared tokens only)" : "");
            } else {
                SRV_INF("prompt sharing between slots is disabled: %s\n", reason);
            }
        }

        for (int i = 0; i < params_base.n_parallel; i++) {
            server_slot & slot = slots[i];

            slot.id      = i;
            slot.ctx_tgt = ctx_tgt;
            slot.ctx_dft = ctx_dft;
            slot.mem.init(ctx_tgt, ctx_dft);
            slot.spec    = spec.get();
            slot.n_ctx   = n_ctx_slot();

            slot.mctx                   = mctx;
            slot.prompt.tokens.has_mtmd = mctx != nullptr;

            if (has_cap_tts()) {
                slot.tts.ctx.init(ctx_tgt, mctx);
                if (!slot.tts.is_supported()) {
                    SRV_ERR("%s", "the context cannot run the audio generation of this model\n");
                    return false;
                }
            }

            SLT_TRC(slot, "new slot, n_ctx = %d\n", slot.n_ctx);

            slot.callback_on_release = [this](int id_slot) {
                queue_tasks.pop_deferred_task(id_slot);
            };

            slot.callback_on_reset = [this](const server_slot & slot) {
                // flush the generated token stats before reset()
                if (slot.stats.n_gen > 0) {
                    metrics_on_prediction(slot);
                }
            };

            slot.reset();
        }

        {
            const char * LLAMA_TRACE = getenv("LLAMA_TRACE");
            trace = LLAMA_TRACE ? atoi(LLAMA_TRACE) : 0;

            if (trace) {
                SRV_WRN("LLAMA_TRACE = %d\n", trace);
            }
        }

        {
            const char * LLAMA_SERVER_SLOTS_DEBUG = getenv("LLAMA_SERVER_SLOTS_DEBUG");
            slots_debug = LLAMA_SERVER_SLOTS_DEBUG ? atoi(LLAMA_SERVER_SLOTS_DEBUG) : 0;

            if (slots_debug) {
                SRV_WRN("LLAMA_SERVER_SLOTS_DEBUG = %d\n", slots_debug);
            }
        }

        {
            const char * LLAMA_SERVER_SLOTS_N_DIFF = getenv("LLAMA_SERVER_SLOTS_N_DIFF");
            slots_n_diff = LLAMA_SERVER_SLOTS_N_DIFF ? atoi(LLAMA_SERVER_SLOTS_N_DIFF) : 0;

            if (slots_n_diff) {
                SRV_WRN("LLAMA_SERVER_SLOTS_N_DIFF = %d\n", slots_n_diff);
            }
        }

        // the update_slots() logic will always submit a maximum of n_batch or n_parallel tokens
        // note that n_batch can be > n_ctx (e.g. for non-causal attention models such as BERT where the KV cache is not used)
        {
            const int32_t n_batch = llama_n_batch(ctx_tgt);
            const int32_t n_embd  = llama_model_n_embd_inp(model_tgt);
            batch.init(ctx_tgt, std::max(n_batch, params_base.n_parallel), n_embd);
        }

        // decision requests rarely repeat a state, the prompt cache is opt-in for decision models
        if (decision.type != COMMON_DECISION_TYPE_NONE && !params_base.cache_ram_explicit) {
            SRV_INF("%s", "decision model: prompt cache disabled by default, use `--cache-ram N` to enable it\n");
            params_base.cache_ram_mib    = 0;
            params_base.cache_idle_slots = false;
        }

        if (!params_base.cache_disk_path.empty()) {
            // with per-stream sparse KV, flush_idle_slots() moves the idle slots to the disk cache
            if (params_base.n_parallel > 1 && !(llama_memory_is_sparse(llama_get_memory(ctx_tgt)) &&
                    llama_memory_seq_stream(llama_get_memory(ctx_tgt), 0) >= 0)) {
                SRV_WRN("%s", "disk cache with multiple slots: idle slots keep their KV, so a restore can fail for lack of space; -np 1 is recommended\n");
            }
            if (params_base.cache_ram_mib != 0) {
                SRV_INF("%s", "disk cache enabled: disabling the RAM prompt cache\n");
            }
            params_base.cache_ram_mib = 0;
            params_base.cache_idle_slots = false;
            prompt_cache.reset();
            try {
                ckpt_writer_stop();
                disk_cache = std::make_unique<server_disk_cache>(params_base.cache_disk_path, params_base.cache_disk_bytes);
                ckpt_writer_start();
#ifdef LLAMA_PLAYGROUND
                common_params params_key = params_base;
                params_key.speculative = server_playground::get().speculative;
                disk_model_key = server_cache_model_key(params_key, ctx_tgt);
#else
                disk_model_key = server_cache_model_key(params_base, ctx_tgt);
#endif
                disk_cache->prepare(server_cache_adapter_key(disk_model_key, params_base.lora_adapters), mctx != nullptr);
                SRV_INF("disk cache pool: '%s', limit %.3f GiB\n", params_base.cache_disk_path.c_str(), disk_cache->limit() / (1024.0 * 1024.0 * 1024.0));
            } catch (const std::exception & error) {
                SRV_ERR("failed to initialize disk cache: %s\n", error.what());
                return false;
            }
        }

        if (params_base.cache_ram_mib != 0) {
            if (params_base.cache_ram_mib < 0) {
                SRV_TRC("prompt cache is enabled, size limit: %s\n", "no limit");
            } else {
                SRV_TRC("prompt cache is enabled, size limit: %d MiB\n", params_base.cache_ram_mib);
            }
            SRV_TRC("%s", "use `--cache-ram 0` to disable the prompt cache\n");

            prompt_cache = std::make_unique<server_prompt_cache>(params_base.cache_ram_mib, n_ctx);

            if (!params_base.cache_ram_disk_path.empty()) {
                const size_t limit_size = 1024ull*1024ull*(params_base.cache_ram_disk_max_size_mib < 0 ? 0 : params_base.cache_ram_disk_max_size_mib);

                SRV_WRN("%s", "--cache-ram-disk is experimental, its behavior and file format can change in the future\n");

                const auto id_tgt = llama_state_seq_compat_id(ctx_tgt);
                const auto id_dft = ctx_dft ? std::optional<uint64_t>(llama_state_seq_compat_id(ctx_dft)) : std::nullopt;
                prompt_cache->disk = std::make_unique<server_prompt_cache_disk>(
                        params_base.cache_ram_disk_path, server_prompt_cache_disk_compat(params_base, id_tgt, id_dft), limit_size, mctx != nullptr);
                prompt_cache->disk->min_tokens = params_base.cache_ram_disk_min_tokens;
                prompt_cache->disk->lora       = params_base.lora_adapters;
            }
        } else {
            SRV_TRC("%s", "prompt cache is disabled - use `--cache-ram N` to enable it\n");

            if (!params_base.cache_ram_disk_path.empty()) {
                SRV_WRN("%s", "--cache-ram-disk needs the prompt cache, it is ignored\n");
            }
        }
        SRV_TRC("%s", "for more info see https://github.com/ggml-org/llama.cpp/pull/16391\n");

        if (params_base.n_ctx_checkpoints > 0) {
            SRV_TRC("context checkpoints enabled, max = %d, min spacing = %d\n",
                    params_base.n_ctx_checkpoints, params_base.checkpoint_min_step);
        } else {
            SRV_TRC("%s", "context checkpoints disabled\n");
        }

        if (!is_resume) {
            prefill_timing_init();
        }

        model_name = server_get_model_name(params_base);

        model_aliases = params_base.model_alias;
        model_tags    = params_base.model_tags;

        // with --suspend-free-ram the backups are only allocated while suspended
        if (gpu_suspend_prepare && params_base.suspend_free_ram == 0 && !gpu_suspend_prepare()) {
            SRV_ERR("%s", "cannot reserve CUDA suspend backing memory; check RAM and selected GPU placement\n");
            return false;
        }

        // propagate new defaults back to caller
        params = params_base;

        publish_ctx(ctx_tgt);

        if (!is_resume) {
            return init();
        }

        if (callback_state) {
            callback_state(SERVER_STATE_READY, {});
        }

        return true;
    }

    // unlike load_model(), this is only called once during initialization
    bool init() {
        GGML_ASSERT(ctx_tgt   != nullptr);
        GGML_ASSERT(model_tgt != nullptr);

        GGML_ASSERT(!sleeping);

        // wiring up server queues
        queue_tasks.on_new_task([this](server_task && task, bool is_yielding) {
            return process_single_task(std::move(task), is_yielding);
        });
        queue_tasks.on_update_slots([this]() {
            update_slots();
        });
        queue_tasks.on_deferred_tick([this]() {
            return gpu_suspended.load(std::memory_order_relaxed);
        });
        queue_tasks.on_sleeping_state([this](bool sleeping) {
            handle_sleeping_state(sleeping);
        });
        if (params_base.can_suspend && params_base.suspend_free_ram > 0) {
            // the RAM taken back at the resume is filled with the most used experts once the server has been idle
            // for a moment, a chunk at a time, so that a new request waits for one chunk at most, and requests in a
            // row (an automated loop of suspends) do not read what the next suspend releases again
            static constexpr int64_t REGROW_IDLE_MS = 3000;
            static constexpr size_t  REGROW_CHUNK   = 2ull*1024*1024*1024;
            queue_tasks.on_idle([this]() {
                if (gpu_suspended) {
                    return true; // lent out while suspended: the resume is a task, which starts a new idle period
                }
                for (const auto & slot : slots) {
                    if (slot.is_processing()) {
                        return false; // not idle after all: again in a moment
                    }
                }
                return llama_moe_stream_fill(ctx_tgt, REGROW_CHUNK) == 0;
            }, REGROW_IDLE_MS);
        }

#ifdef LLAMA_PLAYGROUND
        const auto wake = [this]() {
            server_task task(SERVER_TASK_TYPE_NEXT_RESPONSE);
            task.id = queue_tasks.get_new_id();
            queue_tasks.post(std::move(task));
        };
        server_playground::get().attach({ ctx_tgt, &terminating, wake, [this]() { slots[0].prompt_clear(); } });
#endif

        metrics.init();

        if (params_base.cache_idle_slots) {
            if (params_base.cache_ram_mib == 0) {
                SRV_WRN("%s", "--cache-idle-slots requires --cache-ram, disabling\n");
                params_base.cache_idle_slots = false;
            } else {
                if (params_base.kv_unified) {
                    SRV_TRC("%s", "idle slots will be saved to prompt cache and cleared upon starting a new task\n");
                } else {
                    // without a unified KV cache, clearing a slot frees no reusable room, so we only
                    // publish a RAM-cache copy of idle slots (their KV stays in VRAM) [TAG_IDLE_SLOT_CLEAR]
                    SRV_TRC("%s", "idle slots will be saved to prompt cache upon starting a new task\n");
                }
                SRV_DBG("%s", "__TEST_TAG_CACHE_IDLE_SLOTS_ENABLED__\n");
            }
        }
        slot_sched.idle_flush = params_base.cache_idle_slots && params_base.kv_unified;

        {
            const std::string & cfg = params_base.ui_config_json;
            if (!cfg.empty()) {
                try {
                    json json_settings = json::parse(cfg);
                    json_ui_settings = json_settings;
                } catch (const std::exception & e) {
                    SRV_ERR("%s: failed to parse UI config: %s\n", __func__, e.what());
                    return false;
                }
            }
        }

        // populate chat template params
        {
            common_chat_templates_ptr chat_templates;
            bool enable_thinking = false;

            try {
                chat_templates = common_chat_templates_init(model_tgt, params_base.chat_template);

                SRV_TRC("%s: chat template, example_format: '%s'\n", __func__,
                    common_chat_format_example(chat_templates.get(), params_base.use_jinja, params_base.default_template_kwargs).c_str());

                // thinking is enabled if:
                // 1. It's not explicitly disabled via --reasoning off
                // 2. The chat template supports it
                const bool template_supports_thinking = params_base.use_jinja && common_chat_templates_support_enable_thinking(chat_templates.get());
                enable_thinking = params_base.enable_reasoning != 0 && template_supports_thinking;
                SRV_TRC("%s: chat template, thinking = %d\n", __func__, enable_thinking);
            } catch (const std::exception & e) {
                SRV_ERR("%s: chat template parsing error: %s\n", __func__, e.what());
                SRV_ERR("%s: please consider disabling jinja via --no-jinja, or use a custom chat template via --chat-template\n", __func__);
                SRV_ERR("%s: for example: --no-jinja --chat-template chatml\n", __func__);
                return false;
            }

            try {
                asr_prompt = server_chat_get_asr_prompt(model_tgt);
            } catch (const std::exception & e) {
                SRV_ERR("%s: \"asr\" chat template error: %s\n", __func__, e.what());
                return false;
            }

            // IMPORTANT: chat_params is reused across sleeping / resuming states,
            //            never store llama_context/llama_model pointers in chat_params,
            //            as they may be invalidated after sleeping
            chat_params = {
                /* use_jinja             */ params_base.use_jinja,
                /* prefill_assistant     */ params_base.prefill_assistant,
                /* reasoning_format      */ params_base.reasoning_format,
                /* chat_template_kwargs  */ params_base.default_template_kwargs,
                /* tmpls                 */ std::move(chat_templates),
                /* allow_image           */ mtmd_cap.vision,
                /* allow_audio           */ mtmd_cap.audio,
                /* allow_video           */ mtmd_cap.video,
                /* enable_thinking       */ enable_thinking,
                /* reasoning_budget      */ params_base.sampling.reasoning_budget_tokens,
                /* reasoning_budget_msg  */ params_base.sampling.reasoning_budget_message,
                /* media_path            */ params_base.media_path,
                /* media_allow_private   */ params_base.media_allow_private_urls,
                /* force_pure_content    */ params_base.force_pure_content_parser,
                /* json_schema           */ params_base.sampling.json_schema
            };

            {
                auto caps = common_chat_templates_get_caps(chat_params.tmpls.get());
                auto it = params_base.default_template_kwargs.find("preserve_reasoning");
                bool supported = caps.at("supports_preserve_reasoning").get<bool>();
                bool specified = params_base.preserve_reasoning_specified;
                // note: the kwarg is enabled by default if not specified explicitly, so check the value
                bool enabled = it != params_base.default_template_kwargs.end() && it->second == "true";
                if (supported) {
                    SRV_TRC("preserve_reasoning kwarg: %s\n",
                            it == params_base.default_template_kwargs.end() ? "unset (template default)" : it->second.c_str());
                } else {
                    SRV_TRC("%s", "preserve_reasoning kwarg: not supported by template\n");
                }
                if (supported && !specified) {
                    SRV_WRN("%s", "chat template supports preserving reasoning, it is enabled by default (may use more tokens, disable via --no-reasoning-preserve)\n");
                }
                if (supported && !enabled) {
                    SRV_INF("%s", "chat template supports preserving reasoning, consider enabling it via --reasoning-preserve\n");
                }
                if (!supported && specified && enabled) {
                    SRV_WRN("%s", "chat template does NOT support preserving reasoning, --reasoning-preserve has no effect\n");
                }
            }
        }

        return true;
    }

    server_slot * get_slot_by_id(int id_slot) {
        // note: allow id_slot to be out of bounds (wrap around)
        id_slot = id_slot % slots.size();

        for (server_slot & slot : slots) {
            if (slot.id == id_slot) {
                return &slot;
            }
        }

        return nullptr;
    }

    server_slot * get_slot_by_cmpl_id(const std::string & cmpl_id) {
        if (cmpl_id.empty()) {
            return nullptr;
        }

        for (server_slot & slot : slots) {
            if (slot.is_processing() && slot.task && slot.task->params.oaicompat_cmpl_id == cmpl_id) {
                return &slot;
            }
        }

        return nullptr;
    }

    std::vector<server_slot_info> get_slot_infos() const {
        std::vector<server_slot_info> res;
        llama_memory_t mem = ctx_tgt ? llama_get_memory(ctx_tgt) : nullptr;
        for (const server_slot & slot : slots) {
            const llama_pos pmin = mem ? llama_memory_seq_pos_min(mem, slot.id) : 0;
            res.push_back({ slot.id, slot.task.get(), slot.is_processing(), slot.t_last_used, pmin, &slot.prompt, slot.n_ctx });
        }
        return res;
    }

    // the tasks that can give or take the start of a prompt
    static bool can_share_task(const server_task & task) {
        return (task.type == SERVER_TASK_TYPE_COMPLETION || task.type == SERVER_TASK_TYPE_INFILL)
            && !task.is_parent()
            && !task.is_child()
            && !task.is_stateless()
            && task.params.cache_prompt
            && task.n_tokens_shared == 0;
    }

    // a busy slot that the task can copy the start of its prompt from, call after the prompt cache update
    server_slot_donor find_donor(const server_slot & slot, const server_task & task) {
        if (!can_share_prompt || !can_share_task(task)) {
            return {};
        }

        // the state is only valid for the same adapters, see launch_slot_with_task()
        const auto task_loras = get_task_lora(task);
        if (lora_all_alora(task_loras)) {
            return {};
        }

        auto infos = get_slot_infos();
        for (size_t i = 0; i < infos.size(); i++) {
            const server_slot & other = slots[i];
            infos[i].can_donate = other.is_processing()
                && other.task->type == task.type
                && can_share_task(*other.task)
                && are_lora_equal(other.lora, task_loras);

            const bool is_started = other.state != SLOT_STATE_IDLE && other.state != SLOT_STATE_WAIT_OTHER && other.state != SLOT_STATE_STARTED;
            infos[i].n_task_done = is_started ? other.prompt.n_tokens() : -1;
        }

        // the cached tokens are kept only if the adapters do not change
        const int32_t n_have = are_lora_equal(slot.lora, task_loras) ? slot.prompt.get_shareable_prefix(task.tokens, share_prompt_exact) : 0;

        return slot_sched.select_donor(infos, task, slot.id, n_have);
    }

    // the state of src could not be copied into dst: its request ends with an error, what was mapped for it is free again
    void fail_copy(server_slot & dst, const server_slot & src, const char * what) {
        SLT_ERR(dst, "cannot copy the state of slot %d: %s\n", src.id, what);
        send_error(dst, std::string("Cannot copy the start of the prompt: ") + what, ERROR_TYPE_SERVER);
        dst.prompt_clear();
        llama_kv_trim(ctx_tgt);
        dst.release();
    }

    // start the slots that wait for a donor, with the start of the prompt copied from it if possible
    // call only when no token is pending in the batch: the copy takes the cells that exist now
    void start_waiting_slots() {
        for (auto & slot : slots) {
            slot.n_tokens_split = -1;
        }

        for (auto & slot : slots) {
            if (slot.state != SLOT_STATE_WAIT_OTHER || slot.id_slot_donor == -1) {
                continue;
            }

            server_slot & donor = *get_slot_by_id(slot.id_slot_donor);

            const bool same_task = donor.is_processing() && donor.task->id == slot.id_task_donor;
            const bool is_pending = same_task &&
                (donor.state == SLOT_STATE_WAIT_OTHER || donor.state == SLOT_STATE_STARTED || donor.state == SLOT_STATE_PROCESSING_PROMPT);

            const int32_t n_donor = same_task && are_lora_equal(donor.lora, slot.lora)
                ? donor.prompt.get_shareable_prefix(slot.task->tokens, share_prompt_exact) : 0;

            const bool past_split = donor.state == SLOT_STATE_PROCESSING_PROMPT && donor.prompt.n_tokens() > slot.n_tokens_donor;
            if (is_pending && n_donor < slot.n_tokens_donor && !past_split) {
                // the nearest split first, the donor goes on to the next one after the copy
                if (share_prompt_exact && (donor.n_tokens_split == -1 || donor.n_tokens_split > slot.n_tokens_donor)) {
                    donor.n_tokens_split = slot.n_tokens_donor;
                }
                continue;
            }

            const int32_t n_have = slot.prompt.get_shareable_prefix(slot.task->tokens, share_prompt_exact);

            if (n_donor > n_have) {
                SLT_INF(slot, "copying the first %d tokens of the prompt from slot %d (n_have = %d, n_wait = %d)\n", n_donor, donor.id, n_have, slot.n_tokens_donor);
                SLT_DBG(slot, "%s", "__TEST_TAG_SHARE_PROMPT__\n");

                try {
                    donor.copy_prefix_to(slot, n_donor, share_prompt_exact);
                } catch (const std::exception & error) {
                    slot.id_slot_donor = -1;
                    slot.id_task_donor = -1;
                    fail_copy(slot, donor, error.what());
                    continue;
                }
            } else {
                SLT_WRN(slot, "nothing to copy from slot %d (n_donor = %d, n_have = %d, n_wait = %d)\n", donor.id, n_donor, n_have, slot.n_tokens_donor);
            }

            slot.id_slot_donor  = -1;
            slot.id_task_donor  = -1;
            slot.n_tokens_donor = 0;

            slot.state = SLOT_STATE_STARTED;
        }
    }

    // save idle slots (except id_slot_keep) to the prompt cache; with a unified KV cache, also clear them
    void cache_idle_slots(int32_t id_slot_keep = -1) {
        if (!params_base.cache_idle_slots) {
            return;
        }

        for (auto & slot : slots) {
            if (slot.id != id_slot_keep && !slot.is_processing()) {
                SLT_TRC(slot, "%s", "saving idle slot to prompt cache\n");

                if (slot.prompt_save(*prompt_cache)) {
                    SLT_DBG(slot, "%s", "__TEST_TAG_CACHE_IDLE_SLOT__\n");
                    prompt_cache->update();
                }

                if (params_base.kv_unified) {
                    // [TAG_IDLE_SLOT_CLEAR]
                    slot.prompt_clear();
                }
            }
        }
    }

    // call only when the task is sure to launch on the slot
    void update_prompt_cache(server_slot & slot, const server_task & task) {
        SRV_TRC("%s", "updating prompt cache\n");

        const int64_t t_start = ggml_time_us();

        slot.prompt_save(*prompt_cache);

        const auto lora = get_task_lora(task);

        if (!slot.prompt_load(*prompt_cache, task.tokens, lora)) {
            slot.prompt_clear();

            // with a unified KV cache, the restore can fail because idle slots still hold the cells it needs
            // the cache entry is kept on failure, so free those slots and retry once
            if (params_base.kv_unified && params_base.cache_idle_slots) {
                cache_idle_slots(slot.id);

                SLT_INF(slot, "%s", "retrying prompt restore after clearing idle slots\n");

                if (!slot.prompt_load(*prompt_cache, task.tokens, lora)) {
                    slot.prompt_clear();
                }
            }
        }

        prompt_cache->update();

        SRV_TRC("prompt cache update took %.2f ms\n", (ggml_time_us() - t_start) / 1000.0);
    }

    // return true if at least one slot has been cleared
    // TODO: improve logic
    //       - smarter decision which slot to clear (LRU or longest prompt?)
    //       - move slot to level 2 cache instead of removing?
    //       - instead of purging, try to store and resume later?
    bool try_clear_idle_slots() {
        bool res = false;

        if (!params_base.kv_unified) {
            return res;
        }

        for (auto & slot : slots) {
            if (slot.is_processing()) {
                continue;
            }

            if (slot.prompt.n_tokens() > 0) {
                SRV_WRN("purging slot %d with %zu tokens\n", slot.id, slot.prompt.tokens.size());

                if (!keep_kv_handle_on_disk(slot) &&
                        should_save(slot, 0)) {
                    save_slot(slot);
                }
                slot.prompt_clear();

                res = true;

                // clear slots one by one
                break;
            }
        }

        return res;
    }

    // -np > 1 with per-stream sparse KV (LLAMA_KV_GROW): a new prompt group, or a decode step that grows the KV, moves
    // the idle slots to the disk cache and clears them, so their streams unmap and the VRAM goes to the workspace and
    // the GPU tier. every slot the disk cache can load again is saved (--cache-disk-min-reuse, not --cache-disk-min-loss:
    // the slot is cleared, so all of it would be lost). An unused kv_append handle goes along (keep_kv_handle_on_disk());
    // a slot whose handle cannot, stays. With a new prompt (and its slot, which stays): only the idle slots that share
    // at least --cache-disk-min-reuse tokens with it, before it looks up the disk cache, see prepare_disk_cache()
    void flush_idle_slots(const server_tokens * prompt = nullptr, int id_slot_keep = -1) {
        bool flushed = false;
        if (slots.size() < 2 || !llama_memory_is_sparse(llama_get_memory(ctx_tgt)) ||
                llama_memory_seq_stream(llama_get_memory(ctx_tgt), 0) < 0) {
            return;
        }
        for (auto & slot : slots) {
            if (slot.is_processing() || slot.prompt.n_tokens() == 0 || slot.id == id_slot_keep) {
                continue;
            }
            if (prompt && slot.prompt.tokens.get_common_prefix(*prompt) < min_reuse(slot.prompt.n_system)) {
                continue;
            }
            const int64_t t_start = ggml_time_us();
            if (!slot.kv_handle.id.empty()) {
                keep_kv_handle_on_disk(slot);
                if (!slot.kv_handle.id.empty()) {
                    continue;
                }
            }
            // the state goes to RAM, the writer thread saves it: the prompt waiting for the memory does not wait for the disk
            const bool saved = disk_cache && slot.n_tokens_input_cached() >= min_reuse(slot.prompt.n_system) && save_slot(slot);
            SLT_INF(slot, "idle slot flushed (%zu tokens, %s) in %.1f ms\n", slot.prompt.tokens.size(), saved ? "saved" : "not saved", (ggml_time_us() - t_start)/1000.0);
            slot.prompt_clear();
            flushed = true;
        }
        if (flushed) {
            llama_kv_trim(ctx_tgt); // (with the cells of its MTP context)
        }
    }

    std::vector<common_adapter_lora_info> construct_lora_list(const std::map<int, float> & config) const {
        std::vector<common_adapter_lora_info> output = params_base.lora_adapters; // copy
        for (size_t i = 0; i < output.size(); ++i) {
            auto it = config.find(i);
            if (it != config.end()) {
                output[i].scale = it->second;
            } else {
                output[i].scale = 0.0f;
            }
        }
        return output;
    }

    // per-request lora if given, otherwise the global config
    std::vector<common_adapter_lora_info> get_task_lora(const server_task & task) const {
        return task.params.lora.empty() ? params_base.lora_adapters : construct_lora_list(task.params.lora);
    }

    bool launch_slot_with_task(server_slot & slot, server_task && task) {
        // another prompt takes the slot of an unused handle: the handle goes to the disk cache with the state. The next
        // turn of the same chat continues the whole state and keeps it: the kv_append that comes with the turn (before
        // or after it) copies the state from this slot, from the end checkpoint of the reply (copy_best_slot())
        if (!slot.kv_handle.id.empty() && task.tokens.get_common_prefix(slot.prompt.tokens) < slot.kv_handle.n_tokens) {
            keep_kv_handle_on_disk(slot);
            slot.kv_handle = {};
        }

        if (disk_cache) {
            if (!task.tokens.validate(ctx_tgt)) {
                send_error(task, "Prompt contains invalid tokens", ERROR_TYPE_INVALID_REQUEST);
                return false;
            }
            // a saved chat has to load, and the state of another slot to copy: processing the prompt again would hide the bug
            try {
                prepare_disk_cache(slot, task);
            } catch (const std::exception & error) {
                slot.prompt_clear();
                llama_kv_trim(ctx_tgt); // what was mapped until then
                send_error(task, std::string("Cannot load the state of the chat: ") + error.what(), ERROR_TYPE_SERVER);
                return false;
            }
        }

        auto task_loras = get_task_lora(task);

        // the state can come from the prompt cache, so it is compared with its own lora config, not with the one of the last task
        if (!are_lora_equal(task_loras, slot.prompt.lora)) {
            // if lora has changed, check to see if the cache should be cleared
            if (lora_should_clear_cache(slot.prompt.lora, task_loras)) {
                SLT_TRC(slot, "clearing cache for lora change. %zu loras -> %zu loras\n", slot.prompt.lora.size(), task_loras.size());
                slot.prompt.clear();
            } else {
                SLT_TRC(slot, "keeping cache for alora. %zu target loras\n", task_loras.size());
            }
        }
        slot.lora = task_loras;

        // if using alora, make sure it's only a single one requested and active
        size_t alora_invocation_start = task.tokens.size();
        if (lora_all_alora(slot.lora)) {
            const auto & enabled_ids = lora_get_enabled_ids(slot.lora);
            // TODO: This will error out if a user requests two aloras, but only
            // provides the activation string for one. We could, instead search
            // for all requested alora activation strings and then either keep
            // only the last one, or reject if multiple are found.
            if (enabled_ids.size() != 1) {
                send_error(task, "Cannot run multiple aLoRAs in a single request", ERROR_TYPE_INVALID_REQUEST);
                return false;
            }
            const auto & lora = slot.lora[enabled_ids[0]].ptr;

            // get the pointer and count for the invocation tokens
            const uint64_t      n_invocation_tokens = llama_adapter_get_alora_n_invocation_tokens(lora);
            const llama_token * invocation_tokens   = llama_adapter_get_alora_invocation_tokens  (lora);

            // scan backwards through the prompt tokens to find the last
            // occurrence of the invocation sequence
            int match_idx = static_cast<int>(n_invocation_tokens) - 1;
            for (int i = task.tokens.size() - 1; i >= 0; --i) {
                // the token in this position matches the next token to find in
                // the invocation sequence
                if (task.tokens[i] == invocation_tokens[match_idx]) {
                    // if it's a full match, we've found the start
                    if (match_idx == 0) {
                        alora_invocation_start = i;
                        break;
                    }
                    // otherwise, check the next token in the sequence
                    --match_idx;
                } else {
                    // no match in this position, so start looking over again
                    match_idx = static_cast<int>(n_invocation_tokens) - 1;
                }
            }

            // if the activation string is not found, disable the alora
            if (alora_invocation_start == task.tokens.size()) {
                SLT_DBG(slot, "alora %zu requested, but not found. deactivating\n", enabled_ids[0]);
                slot.lora[enabled_ids[0]].scale = 0.0f;
            } else {
                SLT_DBG(slot, "alora %zu activated starting at %zu\n", enabled_ids[0], alora_invocation_start);
                slot.alora_invocation_start = alora_invocation_start;
            }
        }

        slot.prompt.lora = slot.lora;

        // (a kv_append goes on behind the prompt of its chat, which keeps them)
        if (task.n_kv_append == 0) {
            slot.prompt.n_system      = system_tokens(task.params.message_spans);
            slot.prompt.last_user_pos = task.params.message_spans.last_user_message_pos();
        }

        if (!task.tokens.validate(ctx_tgt)) {
            send_error(task, "Prompt contains invalid tokens", ERROR_TYPE_INVALID_REQUEST);
            return false;
        }

        SLT_DBG(slot, "launching slot : %s\n", safe_json_to_str(slot.to_json()).c_str());

        if (task.type == SERVER_TASK_TYPE_TTS) {
            GGML_ASSERT(has_cap_tts()); // should already checked in route handler
            if (!slot.tts.is_supported()) {
                slot.tts.ctx.init(ctx_tgt, slot.mctx);
            }
            // mtmd_helper always re-eval the whole prompt
            slot.prompt_clear();
            task.tts_inp.data.seq_id = slot.id;
            const int32_t ret = slot.tts.ctx.set_input(task.tts_inp.get());
            if (ret == 2) {
                send_error(task, "invalid TTS input: the model may not support \"speed\", \"loudness\", \"cfg_scale\" or \"flow_steps\", see the server log", ERROR_TYPE_INVALID_REQUEST);
                return false;
            }
            if (ret != 0) {
                send_error(task, "failed to process TTS prompt", ERROR_TYPE_SERVER);
                return false;
            }
        }

        // realtime transcription: the rows come from the audio stream, the helper may bias some tokens
        if (task.type == SERVER_TASK_TYPE_TRANSCRIBE_RT) {
            auto sparams = mtmd_audio_stream_params_default();
            sparams.prompt   = asr_prompt.data();
            sparams.n_prompt = asr_prompt.size();
            slot.audio_stream.reset(mtmd_audio_stream_init(mctx, sparams));
            if (!slot.audio_stream) {
                send_error(task, "failed to initialize the audio stream", ERROR_TYPE_SERVER);
                return false;
            }
            if (!asr_prompt.empty()) {
                for (const auto & b : mtmd_helper::audio_stream_logit_bias(mctx, model_tgt)) {
                    task.params.sampling.logit_bias.push_back(b);
                }
            }
        }

        // initialize samplers
        if (task.need_sampling()) {
            try {
                slot.smpl.reset(common_sampler_init(model_tgt, task.params.sampling));
            } catch (std::exception & e) {
                std::string err_msg = std::string("Failed to initialize samplers: ") + e.what();
                send_error(task, err_msg, ERROR_TYPE_INVALID_REQUEST);
                return false;
            }

            const bool need_pre_sample_logits = task.params.sampling.n_probs > 0 && !task.params.post_sampling_probs;

            bool use_backend_sampling = task.params.sampling.backend_sampling;

            // TODO: getting pre sampling logits is not yet supported with backend sampling
            use_backend_sampling &= !need_pre_sample_logits;

            // TODO: check verify if this actually works with TTS
            use_backend_sampling &= task.type != SERVER_TASK_TYPE_TTS;

            // TODO: tmp until backend sampling is fully implemented
            if (use_backend_sampling) {
                llama_set_sampler(ctx_tgt, slot.id, common_sampler_get(slot.smpl.get()));
            } else {
                llama_set_sampler(ctx_tgt, slot.id, nullptr);
            }

            SLT_TRC(slot, "sampler chain: %s\n", common_sampler_print(slot.smpl.get()).c_str());
            SLT_TRC(slot, "sampler params: \n%s\n", task.params.sampling.print().c_str());

            if (spec && !common_speculative_get_synth_probs(spec.get()).empty()) {
                const uint32_t seed = task.params.sampling.seed == LLAMA_DEFAULT_SEED
                    ? std::random_device{}()
                    : task.params.sampling.seed;
                slot.spec_synth_rng.seed(seed);
            }
        } else {
            slot.smpl.reset();
        }

        // the per-request limit takes priority over the global one
        slot.n_predict_max = task.params.n_predict != -1 ? task.params.n_predict : params_base.n_predict;

        slot.task = std::make_unique<const server_task>(std::move(task));

        if (slot.task->type == SERVER_TASK_TYPE_TTS) {
            slot.state = SLOT_STATE_PROCESSING_PROMPT;
        } else {
            slot.state = slot.task->is_child()
                ? SLOT_STATE_WAIT_OTHER // wait for the parent to process prompt
                : SLOT_STATE_STARTED;
            t_prompt_started_us = ggml_time_us();
        }

        // no prompt, the rows come from the audio stream, which audio controls reach from now on
        if (slot.task->type == SERVER_TASK_TYPE_TRANSCRIBE_RT) {
            slot.prompt_clear();
            slot.init_sampler();
            slot.sampled = LLAMA_TOKEN_NULL;
            slot.i_batch = -1;
            slot.stats.update_prompt_start();
            slot.state = SLOT_STATE_GENERATING;
            send_partial_response(slot, {}, false, true);
        }

        // no prompt either, the session appends text and audio and asks for responses with its controls
        if (slot.task->type == SERVER_TASK_TYPE_REALTIME) {
            slot.rt = std::make_unique<server_realtime_slot>(ctx_tgt, mctx, slot.id, slot.n_ctx, slot.task->params.sampling,
                                                             queue_results, slot.task->id, slot.task->index);
            slot.prompt_clear();
            slot.stats.update_prompt_start();
            slot.state      = SLOT_STATE_GENERATING;
            slot.audio_wait = true;
            send_partial_response(slot, {}, false, true);
        }

        // reset server kill-switch counter
        n_empty_consecutive = 0;

        SLT_INF(slot, "processing task, is_child = %d\n", slot.task->is_child());

        // the monitor: a task starts (prompt tokens only), so that the work of a running task shows under it
        slot.t_mon_start = llama_monitor_now_us();
        {
            llama_monitor_event ev = {};
            ev.type  = LLAMA_MONITOR_EV_REQUEST;
            ev.kind  = 1;
            ev.flags = (uint16_t) slot.id;
            ev.t_us  = slot.t_mon_start;
            ev.n[0]  = (int32_t) slot.task->n_tokens();
            llama_monitor_emit(slot.ctx_tgt, &ev);
        }
        return true;
    }

    bool process_token(completion_token_output & result, server_slot & slot) {
        // remember which tokens were sampled - used for repetition penalties during sampling
        const std::string token_str = result.text_to_send;
        slot.sampled = result.tok;

        slot.generated.append(token_str, result.tok);
        if (slot.task->params.return_tokens) {
            slot.generated_tokens.push_back(result.tok);
        }
        slot.has_next_token = true;

        // check if there is incomplete UTF-8 character at the end
        bool incomplete = validate_utf8(slot.generated.text) < slot.generated.text.size();

        // search stop word and delete it
        if (!incomplete) {
            size_t pos = std::min(slot.n_sent_text, slot.generated.text.size());

            const std::string str_test = slot.generated.text.substr(pos);
            bool send_text = true;

            size_t stop_pos = slot.find_stopping_strings(str_test, token_str.size(), true);
            if (stop_pos != std::string::npos) {
                slot.generated.truncate(pos + stop_pos);
                pos = std::min(slot.n_sent_text, slot.generated.text.size());
            } else if (slot.has_next_token && !llama_vocab_is_eog(vocab, result.tok) ) {
                stop_pos = slot.find_stopping_strings(str_test, token_str.size(), false);
                send_text = stop_pos == std::string::npos;
            }

            // check if there is any token to predict
            if (send_text) {
                // no send the stop word in the response
                result.text_to_send = slot.generated.text.substr(pos, std::string::npos);
                slot.n_sent_text += result.text_to_send.size();
                // add the token to slot queue and cache
            } else {
                result.text_to_send = "";
            }

            slot.add_token(result);
            if (slot.task->params.stream) {
                send_partial_response(slot, result, false);
            }
        }

        if (incomplete) {
            slot.has_next_token = true;
        }

        // if context shifting is disabled, make sure that we don't run out of context
        if (!params_base.ctx_shift && slot.prompt.n_tokens() + 1 >= slot.n_ctx) {
            slot.truncated      = true;
            slot.stop           = STOP_TYPE_LIMIT_CONTEXT;
            slot.has_next_token = false;

            SLT_DBG(slot, "stopped due to running out of context capacity, prompt.n_tokens() = %d, task.n_tokens = %d, n_gen = %d, n_ctx = %d\n",
                    slot.prompt.n_tokens(), slot.task->n_tokens(), (int) slot.stats.n_gen, slot.n_ctx);
        }

        // check the limits
        if (slot.stats.n_gen > 0 && slot.has_next_token && !slot.has_budget()) {
            slot.stop           = STOP_TYPE_LIMIT_TOKEN;
            slot.has_next_token = false;

            SLT_DBG(slot, "stopped by limit, n_gen = %d, n_predict = %d\n", (int) slot.stats.n_gen, slot.task->params.n_predict);
        }

        const bool hit_token_or_context_limit = slot.stop == STOP_TYPE_LIMIT_TOKEN || slot.stop == STOP_TYPE_LIMIT_CONTEXT;

        if (slot.has_new_line) {
            // require that each new line has a whitespace prefix (i.e. indentation) of at least slot.params.n_indent
            if (slot.task->params.n_indent > 0) {
                // check the current indentation
                // TODO: improve by not doing it more than once for each new line
                if (slot.last_nl_pos > 0) {
                    size_t pos = slot.last_nl_pos;

                    int n_indent = 0;
                    while (pos < slot.generated.text.size() && (slot.generated.text[pos] == ' ' || slot.generated.text[pos] == '\t')) {
                        n_indent++;
                        pos++;
                    }

                    if (pos < slot.generated.text.size() && n_indent < slot.task->params.n_indent) {
                        // Still trim the line if the token or context limit stopped generation.
                        if (!hit_token_or_context_limit) {
                            slot.stop = STOP_TYPE_LIMIT_INDENTATION;
                            SLT_DBG(slot, "stopped by indentation limit, n_gen = %d, n_indent = %d\n", (int) slot.stats.n_gen, n_indent);
                        }
                        slot.has_next_token = false;

                        // cut the last line
                        slot.generated.truncate(pos);
                    }
                }

                // find the next new line
                {
                    const size_t pos = slot.generated.text.find('\n', slot.last_nl_pos);

                    if (pos != std::string::npos) {
                        slot.last_nl_pos = pos + 1;
                    }
                }
            }
        }

        // check if there is a new line in the generated text
        if (result.text_to_send.find('\n') != std::string::npos) {
            slot.has_new_line = true;

            // if we have seen a new line, we stop after a certain time limit, but only upon another new line
            if (slot.stop == STOP_TYPE_NONE && slot.task->params.t_max_predict_ms > 0 && slot.stats.t_gen_ms() > slot.task->params.t_max_predict_ms) {
                slot.stop           = STOP_TYPE_LIMIT_TIME;
                slot.has_next_token = false;

                SLT_DBG(slot, "stopped by time limit, n_gen = %d, t_max_predict_ms = %d ms\n", (int) slot.stats.n_gen, (int) slot.task->params.t_max_predict_ms);
            }
        }

        if (llama_vocab_is_eog(vocab, result.tok)) {
            slot.stop           = STOP_TYPE_EOS;
            slot.has_next_token = false;

            SLT_DBG(slot, "%s", "stopped by EOS\n");
        }

        SLT_DBG(slot, "n_gen = %d, n_remaining = %d, next token: %5d '%s'\n", (int) slot.stats.n_gen, slot.n_remaining(), result.tok, token_str.c_str());

        return slot.has_next_token; // continue
    }

    void populate_token_probs(const server_slot & slot, completion_token_output & result, bool post_sampling, bool special, int idx) const {
        const size_t n_probs_request = slot.task->params.sampling.n_probs;

        if (post_sampling) {
            const auto * cur_p = common_sampler_get_candidates(slot.smpl.get(), true);
            const size_t max_probs = cur_p->size;
            const size_t n_probs = std::min(max_probs, n_probs_request);

            // set probability for sampled token
            for (size_t i = 0; i < max_probs; i++) {
                if (cur_p->data[i].id == result.tok) {
                    result.prob = cur_p->data[i].p;
                    break;
                }
            }

            // set probability for top n_probs tokens
            result.probs.reserve(n_probs);
            for (size_t i = 0; i < n_probs; i++) {
                // Some samplers do return 0.0 probabilities, others don't.
                // Filter 0.0 probailities, to ensure the behavior is consistent.
                if (cur_p->data[i].p == 0.0) {
                    break;
                }

                result.probs.push_back({
                    cur_p->data[i].id,
                    common_token_to_piece(ctx_tgt, cur_p->data[i].id, special),
                    cur_p->data[i].p
                });
            }
        } else {
            std::vector<llama_token_data> cur = get_token_probabilities(ctx_tgt, idx, n_probs_request);
            const size_t max_probs = cur.size();
            const size_t n_probs = std::min(max_probs, n_probs_request);

            // set probability for sampled token
            for (size_t i = 0; i < max_probs; i++) {
                // set probability for sampled token
                if (cur[i].id == result.tok) {
                    result.prob = cur[i].p;
                    break;
                }
            }

            // set probability for top n_probs tokens
            result.probs.reserve(n_probs);
            for (size_t i = 0; i < n_probs; i++) {
                result.probs.push_back({
                    cur[i].id,
                    common_token_to_piece(ctx_tgt, cur[i].id, special),
                    cur[i].p
                });
            }
        }
    }

    void send_error(const server_task & task, const std::string & error, const enum error_type type = ERROR_TYPE_SERVER) {
        send_error(task.id, error, type);
    }

    void send_error(const server_slot & slot, const std::string & error, const enum error_type type = ERROR_TYPE_SERVER) {
        send_error(slot.task->id, error, type, slot.task->n_tokens(), slot.n_ctx);
    }

    void send_error(const int id_task, const std::string & error, const enum error_type type = ERROR_TYPE_SERVER, const int32_t n_prompt_tokens = 0, const int32_t n_ctx = 0) {
        SRV_ERR("task id = %d, error: %s\n", id_task, error.c_str());
#ifdef LLAMA_PLAYGROUND
        server_playground::get().failed(id_task, error);
#endif

        if (type == ERROR_TYPE_EXCEED_CONTEXT_SIZE) {
            GGML_ASSERT(n_ctx > 0 && n_prompt_tokens > 0);
        }

        auto res = std::make_unique<server_task_result_error>();
        res->id              = id_task;
        res->err_type        = type;
        res->err_msg         = error;
        res->n_prompt_tokens = n_prompt_tokens;
        res->n_ctx           = n_ctx;

        queue_results.send(std::move(res));
    }

    void send_partial_response(server_slot & slot, const completion_token_output & tkn, bool is_progress, bool is_begin = false) {
        auto res = std::make_unique<server_task_result_cmpl_partial>();

        res->id    = slot.task->id;
        res->index = slot.task->index;

        if (is_progress) {
            res->is_progress        = true;
            res->progress.total     = slot.task->n_tokens();
            res->progress.cache     = slot.stats.n_prompt_cached;
            res->progress.processed = slot.prompt.tokens.size();
            res->progress.time_ms   = slot.stats.t_elapsed_us() / 1000;
            res->progress.remaining_ms = prompt_remaining_ms(slot);
        }
        if (is_begin) {
            res->is_begin = true;
        } else {
            res->content = slot.generated.substr(slot.n_sent_text - tkn.text_to_send.size(), tkn.text_to_send.size());
            res->tokens.assign(1, tkn.tok);
        }

        res->n_decoded             = slot.stats.n_gen;
        res->n_prompt_tokens       = slot.task->n_tokens();
        res->n_prompt_tokens_cache = slot.stats.n_prompt_cached;
        res->post_sampling_probs   = slot.task->params.post_sampling_probs;

        res->verbose           = slot.task->params.verbose;
        res->res_type          = slot.task->params.res_type;
        res->oaicompat_model   = slot.task->params.oaicompat_model;
        res->oaicompat_cmpl_id = slot.task->params.oaicompat_cmpl_id;

        // populate res.probs_output
        if (slot.task->params.sampling.n_probs > 0) {
            res->prob_output = tkn; // copy the token probs
        }

        // populate timings if this is final response or timings_per_token is enabled
        if (slot.stop != STOP_TYPE_NONE || slot.task->params.timings_per_token) {
            res->stats = slot.stats;
        }

        queue_results.send(std::move(res));
    }

    void send_tts_result(server_slot & slot, int32_t sample_rate, const char * data, size_t data_len, bool final) {
        auto res = std::make_unique<server_task_result_tts>();

        res->id          = slot.task->id;
        res->index       = slot.task->index;
        res->sample_rate = sample_rate;
        res->audio.assign(data, data_len);
        res->final       = final;

        queue_results.send(std::move(res));
    }

    void send_final_response(server_slot & slot) {
        auto res = std::make_unique<server_task_result_cmpl_final>();

        res->id      = slot.task->id;
        res->id_slot = slot.id;

        res->index = slot.task->index;

        // keep copy of last generated text for debugging purposes
        if (slots_debug) {
            slot.debug_generated_text = slot.generated.text;
        }

        // in stream mode, content and tokens are already in last partial chunk
        if (slot.task->params.stream) {
            res->content     = {};
            res->tokens      = llama_tokens{};
        } else {
            res->content     = std::move(slot.generated);
            res->tokens      = std::move(slot.generated_tokens);
        }
        res->stats           = slot.stats;
        res->prompt          = slot.task->tokens.detokenize(ctx_tgt, true);
        res->response_fields = std::move(slot.task->params.response_fields);

        res->truncated             = slot.truncated;
        res->n_decoded             = slot.stats.n_gen;
        res->n_prompt_tokens       = slot.task->n_tokens();
        res->n_prompt_tokens_cache = slot.stats.n_prompt_cached;
        res->n_tokens_cached       = slot.prompt.n_tokens();
        res->has_new_line          = slot.has_new_line;
        res->stopping_word         = slot.stopping_word;
        res->stop                  = slot.stop;
        res->post_sampling_probs   = slot.task->params.post_sampling_probs;

        res->verbose           = slot.task->params.verbose;
        res->stream            = slot.task->params.stream;
        res->include_usage     = slot.task->params.include_usage;
        res->res_type          = slot.task->params.res_type;
        res->oaicompat_model   = slot.task->params.oaicompat_model;
        res->oaicompat_cmpl_id = slot.task->params.oaicompat_cmpl_id;

        // populate res.probs_output
        if (slot.task->params.sampling.n_probs > 0) {
            if (!slot.task->params.stream && slot.stop == STOP_TYPE_WORD) {
                const llama_tokens stop_word_toks = common_tokenize(ctx_tgt, slot.stopping_word, false);

                size_t safe_offset = std::min(slot.generated_token_probs.size(), stop_word_toks.size());
                res->probs_output = std::vector<completion_token_output>(
                        slot.generated_token_probs.begin(),
                        slot.generated_token_probs.end() - safe_offset);
            } else {
                res->probs_output = std::vector<completion_token_output>(
                        slot.generated_token_probs.begin(),
                        slot.generated_token_probs.end());
            }
        }

        res->generation_params = slot.task->params; // copy the parameters

        if (slot.task->params.kv_handle && slot.task->need_sampling()) {
            res->kv_handle = issue_kv_handle(slot);
        }

        queue_results.send(std::move(res));
    }

    void send_embedding(const server_slot & slot, const common_batch & batch) {
        auto res = std::make_unique<server_task_result_embd>();
        res->id        = slot.task->id;
        res->index     = slot.task->index;
        res->n_tokens  = slot.task->n_tokens();
        res->res_type  = slot.task->params.res_type;

        const int n_embd_out = llama_model_n_embd_out(model_tgt);

        std::vector<float> embd_res(n_embd_out, 0.0f);

        for (int i = 0; i < batch.size(); ++i) {
            if (!batch.tokens[i].output || batch.tokens[i].seq_id != slot.id) {
                continue;
            }

            const float * embd = nullptr;
            if (llama_pooling_type(slot.ctx_tgt) == LLAMA_POOLING_TYPE_NONE) {
                embd = llama_get_embeddings_ith(slot.ctx_tgt, i);
            } else {
                embd = llama_get_embeddings_seq(slot.ctx_tgt, batch.tokens[i].seq_id);
            }

            if (embd == nullptr) {
                SLT_ERR(slot, "failed to get embeddings, token = %d, seq_id = %d\n", batch.tokens[i].id, batch.tokens[i].seq_id);

                res->embedding.push_back(std::vector<float>(n_embd_out, 0.0f));
                continue;
            }

            // normalize only when there is pooling
            if (llama_pooling_type(slot.ctx_tgt) != LLAMA_POOLING_TYPE_NONE) {
                common_embd_normalize(embd, embd_res.data(), n_embd_out, slot.task->params.embd_normalize);
                res->embedding.push_back(embd_res);
                break;
            }

            res->embedding.emplace_back(embd, embd + n_embd_out);
        }

        SLT_DBG(slot, "%s", "sending embeddings\n");

        queue_results.send(std::move(res));
    }

    void send_decision(const server_slot & slot, const common_batch & batch, int32_t i_batch) {
        auto res = std::make_unique<server_task_result_decision>();
        res->id       = slot.task->id;
        res->index    = slot.task->index;
        res->n_tokens = slot.task->n_tokens();

        const auto & decision = slot.task->decision;

        if (decision.pooled) {
            const float * embd = llama_get_embeddings_seq(slot.ctx_tgt, slot.id);
            if (embd == nullptr) {
                send_error(slot, "failed to get the class scores", ERROR_TYPE_SERVER);
                return;
            }
            res->scores.assign(embd, embd + llama_model_n_embd_out(model_tgt));
        } else if (!decision.labels.empty()) {
            const int32_t n_vocab = llama_vocab_n_tokens(vocab);
            const size_t  n_out   = decision.label_groups.empty() ? decision.labels.size() : decision.label_groups.size();
            GGML_ASSERT(decision.label_pos.empty() || decision.label_pos.size() == n_out);
            size_t i = 0;
            for (size_t o = 0; o < n_out; o++) {
                const int32_t i_out  = decision.label_pos.empty() ? i_batch : i_batch - (slot.task->n_tokens() - 1 - decision.label_pos[o]);
                const float * logits = llama_get_logits_ith(slot.ctx_tgt, i_out);
                if (logits == nullptr) {
                    send_error(slot, "failed to get logits", ERROR_TYPE_SERVER);
                    return;
                }
                const size_t n = decision.label_groups.empty() ? 1 : decision.label_groups[o];
                GGML_ASSERT(n > 0 && i + n <= decision.labels.size());
                float score = -INFINITY;
                for (size_t j = i; j < i + n; j++) {
                    GGML_ASSERT(decision.labels[j] >= 0 && decision.labels[j] < n_vocab);
                    score = std::max(score, logits[decision.labels[j]]);
                }
                res->scores.push_back(score);
                i += n;
            }
        } else {
            // the outputs of this slot in this batch are the last tokens of the prompt
            std::vector<int32_t> idx;
            for (int i = 0; i < batch.size(); ++i) {
                if (batch.tokens[i].output && batch.tokens[i].seq_id == slot.id) {
                    idx.push_back(i);
                }
            }
            const int32_t pos_first = slot.prompt.n_tokens() - (int32_t) idx.size();
            auto get_embd = [&](int32_t pos) -> const float * {
                const int32_t i = pos - pos_first;
                return i >= 0 && i < (int32_t) idx.size() ? llama_get_embeddings_ith(slot.ctx_tgt, idx[i]) : nullptr;
            };

            // joint head (decision model): one score per option span
            for (size_t i = 0; i < decision.span_types.size(); i++) {
                if (decision.span_types[i] != LLAMA_POOL_SPAN_TYPE_DECISION_OPTION) {
                    continue;
                }
                const float * embd = llama_get_embeddings_pool_span(slot.ctx_tgt, i + 1);
                if (embd == nullptr) {
                    send_error(slot, "failed to get embeddings", ERROR_TYPE_SERVER);
                    return;
                }
                res->scores.push_back(embd[0]);
            }

            const int32_t n_embd_out = llama_model_n_embd_out(model_tgt);
            const int32_t n_pointer  = n_embd_out / 2;
            const float * embd_q = decision.pointer >= 0 ? get_embd(decision.pointer) : nullptr;
            GGML_ASSERT(decision.column >= 0 && decision.column < n_embd_out);

            for (const int32_t marker : decision.markers) {
                const float * embd = get_embd(marker);
                if (embd == nullptr || (decision.pointer >= 0 && embd_q == nullptr)) {
                    send_error(slot, "failed to get embeddings, the question and its options must fit in one batch", ERROR_TYPE_SERVER);
                    return;
                }
                if (decision.pointer < 0) {
                    res->scores.push_back(embd[decision.column]);
                    continue;
                }
                float dot = 0.0f;
                for (int32_t i = 0; i < n_pointer; i++) {
                    dot += embd_q[i] * embd[n_pointer + i];
                }
                res->scores.push_back(dot / sqrtf((float) n_pointer));
            }
        }

        SLT_DBG(slot, "%s", "sending decision result\n");

        queue_results.send(std::move(res));
    }

    void send_rerank(const server_slot & slot, const common_batch & batch) {
        auto res = std::make_unique<server_task_result_rerank>();
        res->id       = slot.task->id;
        res->index    = slot.task->index;
        res->n_tokens = slot.task->n_tokens();

        for (int i = 0; i < batch.size(); ++i) {
            if (!batch.tokens[i].output || batch.tokens[i].seq_id != slot.id) {
                continue;
            }

            const float * embd = llama_get_embeddings_seq(ctx_tgt, batch.tokens[i].seq_id);
            if (embd == NULL) {
                embd = llama_get_embeddings_ith(ctx_tgt, i);
            }

            if (embd == NULL) {
                SLT_ERR(slot, "failed to get embeddings, token = %d, seq_id = %d\n", batch.tokens[i].id, batch.tokens[i].seq_id);

                res->score = -1e6;
                continue;
            }

            res->score = embd[0];
        }

        SLT_DBG(slot, "sending rerank result, res.score = %f\n", res->score);

        queue_results.send(std::move(res));
    }

    //
    // Functions to process the task
    //

    // tokenize the input if it's set by CLI, return false on error
    bool tokenize_cli_input(server_task & task) {
        try {
            auto & prompt = task.cli_prompt;
            if (mctx != nullptr) {
                task.tokens = process_mtmd_prompt(mctx, prompt, task.cli_files, init_opt);
            } else {
                task.tokens = std::move(tokenize_input_prompts(vocab, mctx, prompt, true, true, init_opt)[0]);
            }
            task.cli_prompt.clear();
            task.cli_files.clear();
        } catch (const std::exception & e) {
            send_error(task, std::string("Failed to format input: ") + e.what(), ERROR_TYPE_INVALID_REQUEST);
            return false;
        }
        return true;
    }

    std::vector<server_slot *> get_free_slots(size_t n_slots_needed, int exclude_id_slot) {
        std::vector<server_slot *> free_slots;
        for (int id : slot_sched.get_free_slots(get_slot_infos(), n_slots_needed, exclude_id_slot)) {
            free_slots.push_back(get_slot_by_id(id));
        }
        return free_slots;
    }

    // launch multiple slots for parent + child tasks
    bool launch_slots_with_parent_task(server_slot & parent_slot, std::vector<server_slot *> & child_slots, server_task && parent_task) {
        GGML_ASSERT(!parent_slot.is_processing());
        GGML_ASSERT(parent_task.is_parent());
        GGML_ASSERT(child_slots.size() == parent_task.child_tasks.size());

        int id_parent = parent_task.id;

        SRV_TRC("launching slots for parent task id_task = %d with %zu child tasks\n", id_parent, parent_task.child_tasks.size());

        // to be called in case of failure to release all launched slots
        auto release_slots = [this, id_parent]() {
            for (auto & slot : slots) {
                if (slot.is_processing() && (
                        slot.task->id == id_parent ||
                        slot.task->id_parent == id_parent
                )) {
                    slot.release();
                }
            }
        };

        // launch all child tasks first
        size_t idx = 0;
        GGML_ASSERT(child_slots.size() == parent_task.child_tasks.size());
        for (auto * slot : child_slots) {
            // keep the state that the child task is about to overwrite
            if (prompt_cache && slot->prompt_save(*prompt_cache)) {
                prompt_cache->update();
            }

            int id_child = parent_task.child_tasks[idx].id;
            if (!launch_slot_with_task(*slot, std::move(parent_task.child_tasks[idx]))) {
                SRV_ERR("failed to launch slot with child task, id_task = %d\n", id_child);
                release_slots();
                return false;
            }
            idx++;
        }

        // finally, launch the parent task
        if (!launch_slot_with_task(parent_slot, std::move(parent_task))) {
            SRV_ERR("failed to launch slot with task, id_task = %d\n", id_parent);
            release_slots();
            return false;
        }

        return true;
    }

    // n_tokens_cur: the number of tokens added to the batch for the current slot
    // the monitor: a state save or restore of kind (see LLAMA_MONITOR_EV_STATE) that started at t_us
    void monitor_state(int32_t id_slot, uint8_t kind, int64_t t_us, int32_t n_tokens, size_t bytes) const {
        llama_monitor_event ev = {};
        ev.type   = LLAMA_MONITOR_EV_STATE;
        ev.kind   = kind;
        ev.flags  = id_slot >= 0 ? (uint16_t) (id_slot + 1) : 0;
        ev.t_us   = t_us;
        ev.dur_us = llama_monitor_now_us() - t_us;
        ev.n[0]   = n_tokens;
        ev.x[0]   = (int64_t) bytes;
        llama_monitor_emit(ctx_tgt, &ev);
    }

    void ckpt_writer_start() {
        ckpt_stop = false;
        ckpt_thread = std::thread([this]() {
            while (true) {
                ckpt_job job;
                {
                    std::unique_lock<std::mutex> lock(ckpt_mtx);
                    ckpt_cv.wait(lock, [&]() { return ckpt_stop || !ckpt_jobs.empty(); });
                    if (ckpt_jobs.empty()) {
                        return;
                    }
                    job = std::move(ckpt_jobs.front());
                    ckpt_jobs.pop_front();
                    ++ckpt_busy;
                }
                if (job.snap) {
                    snap_write(*job.snap);
                    job.snap.reset(); // the RAM copy goes now
                    {
                        std::lock_guard<std::mutex> lock(ckpt_mtx);
                        snaps.erase(std::find(snaps.begin(), snaps.end(), job.info));
                        --ckpt_busy;
                    }
                    ckpt_cv.notify_all();
                    continue;
                }
                const std::string file = ckpt_save(job.key, job.prefix, *job.ckpt);
                {
                    std::lock_guard<std::mutex> lock(ckpt_mtx);
                    ckpt_done.emplace_back(std::move(job.ckpt), file);
                    --ckpt_busy;
                }
                ckpt_cv.notify_all();
            }
        });
    }

    void ckpt_writer_stop() {
        if (!ckpt_thread.joinable()) {
            return;
        }
        {
            std::lock_guard<std::mutex> lock(ckpt_mtx);
            ckpt_stop = true;
        }
        ckpt_cv.notify_all();
        ckpt_thread.join();
        ckpt_drain(false);
    }

    // a checkpoint of the slot without a file goes to the disk cache
    void ckpt_queue_write(const server_slot & slot, const std::shared_ptr<const common_prompt_checkpoint> & ckpt) {
        if (!ckpt_thread.joinable() || slot.disk_cache_key.empty() || !ckpt->file.empty() || ckpt->data_tgt.empty() ||
                ckpt_pending.count(ckpt.get())) {
            return;
        }
        ckpt_job job;
        try {
            server_tokens prefix = slot.prompt.tokens.clone();
            prefix.keep_first(ckpt->n_tokens);
            job.prefix = prefix.serialize();
        } catch (const std::exception & error) {
            SLT_WRN(slot, "context checkpoint not saved to the disk cache: %s\n", error.what());
            return;
        }
        job.ckpt = ckpt;
        job.key  = slot.disk_cache_key;
        ckpt_pending.insert(ckpt.get());
        {
            std::lock_guard<std::mutex> lock(ckpt_mtx);
            ckpt_jobs.push_back(std::move(job));
        }
        ckpt_cv.notify_all();
    }

    // copies the state of a slot between two batches to RAM for the disk cache, the writer thread saves it (snap_write()); an idle
    // slot can then be cleared. n_tokens: that the state holds (the prompt may have the next batch already). false: nothing queued
    bool snap_queue(const server_slot & slot, size_t n_tokens) {
        if (!ckpt_thread.joinable() || !disk_cache || slot.disk_cache_key.empty() || n_tokens < min_reuse(slot.prompt.n_system)) {
            return false;
        }
        {
            // (a kv_append handle moves to the disk cache with the state that is saved right after it)
            std::lock_guard<std::mutex> lock(ckpt_mtx);
            if (std::any_of(snaps.begin(), snaps.end(), [&](const auto & s) {
                    return s->key == slot.disk_cache_key && s->prompt.tokens.size() == n_tokens && slot.prompt.tokens.get_common_prefix(s->prompt.tokens) == n_tokens;
                })) {
                return true;
            }
        }
        auto job = std::make_shared<snap_job>();
        try {
            job->id_slot = slot.id;
            job->key     = slot.disk_cache_key;
            job->prompt  = slot.prompt.clone();
            job->prompt.tokens.keep_first(n_tokens);
            job->pos_min = llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.id);
            job->swa_win = llama_dsv4_swa_rollback_window(ctx_tgt);
            job->packed  = job->prompt.tokens.serialize();
            if (job->pos_min < 0 || !common_speculative_flush_ced(spec.get(), slot.id)) {
                return false;
            }
            job->state_size = llama_state_seq_get_size_ext(ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_NONE);
            // (1 GiB stays free for the rest of the system)
            const size_t ram = llama_get_memory_available();
            if (job->state_size < 8 || (ram > 0 && ram < job->state_size + (1ull << 30))) {
                return false;
            }
            job->state.reset(new uint8_t[job->state_size]);
            if (llama_state_seq_get_data_ext(ctx_tgt, job->state.get(), job->state_size, slot.id, LLAMA_STATE_SEQ_FLAGS_NONE) != job->state_size) {
                return false;
            }
            job->runs = llama_state_seq_get_runs(ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_NONE);
            if (ctx_dft != nullptr) {
                job->data_dft.resize(llama_state_seq_get_size_ext(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_NONE));
                llama_state_seq_get_data_ext(ctx_dft, job->data_dft.data(), job->data_dft.size(), slot.id, LLAMA_STATE_SEQ_FLAGS_NONE);
            }
            common_speculative_get_state(spec.get(), slot.id, job->data_spec);
        } catch (const std::exception & error) {
            SLT_WRN(slot, "disk cache snapshot failed: %s\n", error.what());
            return false;
        }
        job->t_queued = ggml_time_us();
        ckpt_job cj;
        cj.info = std::make_shared<snap_info>(snap_info { job->key, job->prompt.clone(), job->pos_min });
        cj.snap = std::move(job);
        {
            std::lock_guard<std::mutex> lock(ckpt_mtx);
            snaps.push_back(cj.info);
            ckpt_jobs.push_back(std::move(cj));
        }
        ckpt_cv.notify_all();
        return true;
    }

    // writer thread: the snapshot as save_disk_slot() writes it (the slot file of save_slot_file() without checkpoints,
    // the checkpoints as entries of their own)
    void snap_write(snap_job & job) {
        // the checkpoints the snapshot lists must be on the disk cache: an equal one already written is found by its name
        std::list<std::shared_ptr<const common_prompt_checkpoint>> ckpts;
        for (const auto & ckpt : job.prompt.checkpoints) {
            std::string file = ckpt->file;
            if (file.empty() && !ckpt->data_tgt.empty()) {
                try {
                    server_tokens prefix = job.prompt.tokens.clone();
                    prefix.keep_first(ckpt->n_tokens);
                    file = ckpt_save(job.key, prefix.serialize(), *ckpt);
                } catch (const std::exception & error) {
                    SRV_WRN("context checkpoint not saved to the disk cache: %s\n", error.what());
                }
            }
            if (file.empty()) {
                continue;
            }
            auto ck = std::make_shared<common_prompt_checkpoint>();
            ck->n_tokens = ckpt->n_tokens;
            ck->id_task  = ckpt->id_task;
            ck->pos_min  = ckpt->pos_min;
            ck->pos_max  = ckpt->pos_max;
            ck->file     = file;
            ckpts.push_back(std::move(ck));
        }
        job.prompt.checkpoints = std::move(ckpts);

        // as llama_state_seq_save_file() writes it: llama_state_seq_get_data() = io magic + seq id + the state behind the tokens
        const int64_t t_start = ggml_time_us();
        const uint32_t n_tokens = (uint32_t) (job.packed.size() / sizeof(llama_token));
        server_cache_blob blob;
        blob.add_value<uint32_t>(LLAMA_STATE_SEQ_MAGIC);
        blob.add_value<uint32_t>(LLAMA_STATE_SEQ_VERSION);
        blob.add_value(n_tokens);
        blob.add(job.packed.data(), job.packed.size());
        for (const auto & run : job.runs) {
            blob.runs.push_back({ blob.size + run.offset - 8, run.size, run.row });
        }
        blob.add(job.state.get() + 8, job.state_size - 8);
        // the draft state, as save_slot_draft() appends it
        if (!job.data_dft.empty() || !job.data_spec.empty()) {
            blob.add_value<uint32_t>(SLOT_DRAFT_MAGIC);
            blob.add_value<uint32_t>(SLOT_DRAFT_VERSION);
            for (const auto * data : { &job.data_dft, &job.data_spec }) {
                blob.add_value<uint64_t>(data->size());
                blob.add(data->data(), data->size());
            }
        }
        const auto     split   = disk_cache->save_parts(blob);
        const uint64_t reserve = (split.parts.empty() ? blob.size : split.size_file) + (1ull << 20);
        const bool ok = disk_cache->save(job.key, job.prompt, job.pos_min, n_swa_reuse, reserve,
            [&](const std::string & path) { return server_disk_cache::write_file(path, blob, split); }, job.swa_win);
        SRV_INF("state of slot %d (%zu tokens) %s the disk cache in %.1f ms (%.1f ms after its copy)\n", job.id_slot, job.prompt.tokens.size(),
                ok ? "written to" : "NOT written to", (ggml_time_us() - t_start)/1000.0, (ggml_time_us() - job.t_queued)/1000.0);
    }

    // before a disk cache lookup for the task: waits for the snapshots still being written that hold more of it than the slot (n_live tokens)
    // and those on the disk
    void snap_wait(const std::string & key, const server_task & task, size_t n_ctx, size_t n_live) {
        const uint32_t swa_win = llama_dsv4_swa_rollback_window(ctx_tgt);
        const size_t   n_most  = std::max({ n_live, min_reuse(system_tokens(task.params.message_spans)) - 1,
            disk_cache->best_reuse(key, task.tokens, n_ctx, mctx != nullptr, n_swa_reuse, swa_win) });
        const int64_t t_start = ggml_time_us();
        bool waited = false;
        {
            std::unique_lock<std::mutex> lock(ckpt_mtx);
            ckpt_cv.wait(lock, [&]() {
                const bool better = std::any_of(snaps.begin(), snaps.end(), [&](const auto & s) {
                    return s->key == key && s->prompt.tokens.size() <= n_ctx &&
                        server_cache_saved_reuse(s->prompt, task.tokens, s->pos_min, n_swa_reuse, swa_win) > n_most;
                });
                waited = waited || better;
                return !better;
            });
        }
        if (waited) {
            SRV_INF("waited %.1f ms for a snapshot to be written\n", (ggml_time_us() - t_start)/1000.0);
        }
    }

    // the written checkpoints leave RAM: the slots keep them as their file. wait: until no write is left
    void ckpt_drain(bool wait) {
        decltype(ckpt_done) done;
        {
            std::unique_lock<std::mutex> lock(ckpt_mtx);
            if (wait) {
                ckpt_cv.wait(lock, [&]() { return ckpt_jobs.empty() && ckpt_busy == 0; });
            }
            done.swap(ckpt_done);
        }
        for (auto & [old, file] : done) {
            ckpt_pending.erase(old.get());
            if (file.empty()) {
                continue;
            }
            auto ck = std::make_shared<common_prompt_checkpoint>();
            ck->n_tokens = old->n_tokens;
            ck->id_task  = old->id_task;
            ck->pos_min  = old->pos_min;
            ck->pos_max  = old->pos_max;
            ck->file     = file;
            for (auto & slot : slots) {
                for (auto & cur : slot.prompt.checkpoints) {
                    if (cur == old) {
                        cur = ck;
                    }
                }
            }
        }
    }

    // a context checkpoint with its data, in tmp if that is on the disk. nullptr if it is not there any more: the disk cache
    // drops its oldest entries
    const common_prompt_checkpoint * ckpt_read(const server_slot & slot, const common_prompt_checkpoint & ckpt, common_prompt_checkpoint & tmp) {
        if (!ckpt.data_tgt.empty()) {
            return &ckpt;
        }
        std::unique_ptr<server_cache_file> file;
        try {
            file = std::make_unique<server_cache_file>(ckpt.file);
        } catch (const std::exception & error) {
            SLT_WRN(slot, "%s\n", error.what());
            return nullptr;
        }
        std::ifstream ifs(file->path(), std::ios::binary | std::ios::ate);
        const size_t n_avail = ifs ? (size_t) ifs.tellg() : 0;
        size_t n_read = 0;
        if (ckpt.file.empty() || !ifs || !ifs.seekg(0) || !ckpt_read_file(ifs, tmp, n_avail, n_read) ||
                tmp.n_tokens != ckpt.n_tokens || tmp.pos_max != ckpt.pos_max || tmp.data_tgt.empty()) {
            SLT_WRN(slot, "cannot read the context checkpoint '%s'\n", ckpt.file.c_str());
            return nullptr;
        }
        return &tmp;
    }

    bool ckpt_load(server_slot & slot, const common_prompt_checkpoint & ckpt) {
        if (!ckpt.load_tgt(ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) ||
            !ckpt.load_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY)) {
            return false;
        }
        common_speculative_set_state(spec.get(), slot.id, ckpt.data_spec);
        return true;
    }

    void create_checkpoint(server_slot & slot, const int64_t n_tokens_cur, llama_pos pos_min, llama_pos pos_max) {
        const int id_task = slot.task->id;

        // a kv_append (a title, tags): the chat goes on from before it, nothing ever resumes here
        if (slot.task->n_kv_append > 0) {
            return;
        }

        // a checkpoint at the same n_tokens holds the same state (e.g. the one the prompt resumed from): keep it
        {
            const int64_t n_tokens_new = slot.prompt.n_tokens() - n_tokens_cur;
            if (std::any_of(slot.prompt.checkpoints.begin(), slot.prompt.checkpoints.end(),
                    [&](const auto & ckpt) { return ckpt->n_tokens == n_tokens_new; })) {
                return;
            }
        }

        // the checkpoints of the current task, of the last min-step tokens and the oldest one are kept
        // before the last min-step tokens, only the newest checkpoint of every min-step span is kept
        {
            const int64_t n_tokens_new = slot.prompt.n_tokens() - n_tokens_cur;

            int64_t next = n_tokens_new;
            for (auto it = slot.prompt.checkpoints.end(); it != slot.prompt.checkpoints.begin(); ) {
                --it;
                const auto & cur = **it;

                const bool keep =
                    cur.id_task == id_task ||
                    it == slot.prompt.checkpoints.begin() ||
                    cur.n_tokens + params_base.checkpoint_min_step >= n_tokens_new ||
                    cur.n_tokens + params_base.checkpoint_min_step <= next;

                if (!keep) {
                    SLT_TRC(slot, "erasing context checkpoint too close to a later one (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", size = %.3f MiB)\n",
                            cur.pos_min, cur.pos_max, cur.n_tokens, (float) cur.size() / 1024 / 1024);

                    it = slot.prompt.checkpoints.erase(it);
                    continue;
                }

                next = cur.n_tokens;
            }
        }

        while (slot.prompt.checkpoints.size() >= (size_t) params_base.n_ctx_checkpoints) {
            // make room for the new checkpoint, if needed; keep the oldest (end of the system prompt) when limit > 1
            auto it = params_base.n_ctx_checkpoints > 1 && slot.prompt.checkpoints.size() > 1
                ? std::next(slot.prompt.checkpoints.begin())
                : slot.prompt.checkpoints.begin();
            const auto & cur = **it;

            SLT_WRN(slot, "erasing old context checkpoint (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", size = %.3f MiB)\n",
                    cur.pos_min, cur.pos_max, cur.n_tokens, (float) cur.size() / 1024 / 1024);

            slot.prompt.checkpoints.erase(it);
        }

        auto ckpt = std::make_shared<common_prompt_checkpoint>();
        auto & cur = *ckpt;

        cur.id_task = id_task;

        // [TAG_CHECKPOINTS_FIX_POS_MIN]
        // TODO: here we incorrectly deterimne that the saved checkpoint data covers the [pos_min, pos_max] range
        //       this is not true for SWA models: https://github.com/ggml-org/llama.cpp/pull/24411#issuecomment-4677983225
        cur.update_pos(slot.prompt.n_tokens() - n_tokens_cur, pos_min, pos_max);

        const int64_t t_ckpt_us = llama_monitor_now_us();
        cur.update_tgt(ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        for (const auto & run : llama_state_seq_get_runs(ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY)) {
            cur.runs_tgt.push_back({ run.offset, run.size, run.row });
        }
        if (!common_speculative_flush_ced(spec.get(), slot.id)) {
            SLT_ERR(slot, "%s", "failed to flush CED speculative state before checkpoint\n");
            throw std::runtime_error("failed to flush CED speculative state before checkpoint");
        }
        cur.update_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        // stash the draft's speculative state with the checkpoint
        common_speculative_get_state(spec.get(), slot.id, cur.data_spec);

        monitor_state(slot.id, 0, t_ckpt_us, (int32_t) cur.n_tokens, cur.size());
        slot.prompt.checkpoints.push_back(std::move(ckpt));
        ckpt_queue_write(slot, slot.prompt.checkpoints.back());

        SLT_TRC(slot,
                "created context checkpoint %d of %d (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", size = %.3f MiB)\n",
                (int) slot.prompt.checkpoints.size(), params_base.n_ctx_checkpoints, cur.pos_min,
                cur.pos_max, cur.n_tokens, (float) cur.size() / 1024 / 1024);

        // the system prompt alone goes to the disk cache at once: another chat with it finds it there, whatever this one does by then
        if (cur.n_tokens == slot.prompt.n_system && cur.pos_max + 1 == slot.prompt.tokens.pos_next(cur.n_tokens)) {
            snap_queue(slot, cur.n_tokens);
        }
    }

    // a model whose state is complete after every batch (recurrent): a checkpoint between batches costs only its copy
    // the tokens of the system prompt, 0: none. its end always gets a checkpoint of its own (a batch cut: a pass over the streamed experts), the
    // same for every model. a request without one has some text of the chat template there: only when that is worth it (--cache-disk-min-reuse)
    int32_t system_tokens(const common_chat_msg_spans & spans) const {
        const int32_t n = spans.first_user_message_pos();
        return n > 0 && (spans.has_system || n >= std::max(17, params_base.cache_disk_min_reuse)) ? n : 0;
    }

    // the state of a slot is lost but for n_reusable tokens: whether to save it first
    bool should_save(const server_slot & slot, size_t n_reusable) const {
        return disk_cache && server_cache_should_save(slot.n_tokens_input_cached(), n_reusable, params_base.cache_disk_min_loss);
    }

    // the least tokens worth saving or resuming a state for: --cache-disk-min-reuse, or a whole system prompt
    size_t min_reuse(int32_t n_system) const {
        const int32_t n = std::max(1, params_base.cache_disk_min_reuse);
        return (size_t) (n_system > 0 ? std::min(n, n_system) : n);
    }

    bool rs_free_checkpoints() const {
        return llama_dsv4_swa_rollback_window(ctx_tgt) == 0 && ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS;
    }

    // the checkpoint near the end of a prompt, for a regenerate: 4 tokens before it, at most as many as the decode workspace takes. a
    // picture that ends the last message has fewer tokens behind it (GLM: 3): then right after the picture
    static int32_t ckpt_tail(const server_tokens & tokens) {
        const int32_t n_tokens = (int32_t) tokens.size();
        int32_t res = n_tokens - 4;
        while (res > 0 && res < n_tokens && tokens[res] == LLAMA_TOKEN_NULL) {
            res++;
        }
        return res < n_tokens ? res : n_tokens - 4;
    }

    // a window cache that still holds the cells of the last pass (GLM-5.4) writes the checkpoints inside of the pass after it. a
    // cut of the batch for each of them would be a pass of its own over the streamed experts
    bool late_checkpoints() const {
        return ctx_dft == nullptr && llama_memory_seq_state_end(llama_get_memory(ctx_tgt), 0, -1);
    }

    // the places where the other models cut the batch: the user messages, 4 tokens before the end of the prompt, and in a long
    // message the end of the last pass
    void create_late_checkpoints(server_slot & slot) {
        if (params_base.n_ctx_checkpoints <= 0 || slot.task->type != SERVER_TASK_TYPE_COMPLETION || !late_checkpoints()) {
            return;
        }

        auto * mem = llama_get_memory(ctx_tgt);
        const auto  & msgs   = slot.task->params.message_spans;
        const auto  & tokens = slot.task->tokens;
        const int32_t n_tail = ckpt_tail(tokens);

        std::vector<int32_t> cuts;
        for (const auto & span : msgs.spans) {
            if (span.role == COMMON_CHAT_ROLE_USER) {
                cuts.push_back((int32_t) span.pos);
            }
        }
        if (slot.prompt.n_tokens() < n_tail) {
            cuts.push_back(slot.prompt.n_tokens());
        }
        cuts.push_back(n_tail);
        std::sort(cuts.begin(), cuts.end());

        for (const int32_t n : cuts) {
            const int64_t last = slot.prompt.checkpoints.empty() ? 0 : slot.prompt.checkpoints.back()->n_tokens;
            const bool    want = n == n_tail || n == msgs.first_user_message_pos() || n == msgs.last_user_message_pos() ||
                                 n > last + params_base.checkpoint_min_step;
            if (!want || n <= last || n <= (n == system_tokens(msgs) ? 0 : 16) || n > slot.prompt.n_tokens() ||
                    n >= slot.task->n_tokens() || tokens[n] == LLAMA_TOKEN_NULL) {
                continue;
            }

            const llama_pos pos = slot.prompt.tokens.pos_next(n);
            if (llama_memory_seq_state_end(mem, slot.id, pos)) {
                create_checkpoint(slot, slot.prompt.n_tokens() - n, llama_memory_seq_pos_min(mem, slot.id), pos - 1);
                llama_memory_seq_state_end(mem, slot.id, -1);
            }
        }
    }

    // how the model runs its prompts, for the planner. it plans any model from this and from what the slots are like
    server_prefill_model prefill_model() const {
        server_prefill_model m;
        m.pads      = llama_memory_pads_prompts(llama_get_memory(ctx_tgt));
        m.two_parts = llama_dsv4_swa_rollback_window(ctx_tgt) > 0;
        m.tail_rows = m.two_parts ? (int32_t) llama_dsv4_ced_tail_cap(ctx_tgt) : 0;
        return m;
    }

    // the passes of the prompts are planned (add_planned_prefill_step). a prompt needs cells of its own for it (a stream per
    // sequence, or the only slot) and checkpoints that the plan knows: DS4.1 CED, recurrent, or written after the pass
    bool planned_prefill() const {
        if (use_mixed_batch()) {
            return false;
        }
        if (llama_dsv4_swa_rollback_window(ctx_tgt) > 0) {
            return true;
        }
        const bool own_cells = slots.size() == 1 || llama_memory_seq_stream(llama_get_memory(ctx_tgt), 0) >= 0;
        return own_cells && (rs_free_checkpoints() || late_checkpoints());
    }

    void create_free_checkpoint(server_slot & slot) {
        if (params_base.n_ctx_checkpoints <= 0 || (llama_dsv4_swa_rollback_window(ctx_tgt) == 0 && !rs_free_checkpoints())) {
            return;
        }
        create_end_checkpoint(slot);
    }

    // a checkpoint of the whole state of the slot
    void create_end_checkpoint(server_slot & slot) {
        if (!slot.task || slot.task->type != SERVER_TASK_TYPE_COMPLETION || slot.prompt.n_tokens() <= 0) {
            return;
        }
        if (!slot.prompt.checkpoints.empty() && slot.prompt.checkpoints.back()->n_tokens == slot.prompt.n_tokens()) {
            return;
        }
        const auto pos_min = llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.id);
        const auto pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id);
        if (pos_min < 0 || pos_max < 0) {
            return;
        }
        if (pos_max + 1 != slot.prompt.tokens.pos_next()) {
            SLT_WRN(slot, "skipping free checkpoint: pos_max (%d) + 1 != pos_next (%d)\n",
                    pos_max, slot.prompt.tokens.pos_next());
            return;
        }
        create_checkpoint(slot, /* n_tokens_cur */ 0, pos_min, pos_max);
    }

    //
    // kv_append: a client continues a reply with more messages (e.g. to name the chat) without sending the
    // conversation again. The handle is a secret that only the client of the reply gets, it is used up once and
    // binds to the exact tokens and media of the slot: if anything else ran on the slot since, the request fails
    // before it processes anything, so it can never run on another conversation or prefill a long prompt
    //

    // of the first n tokens
    static uint64_t kv_state_hash(const server_tokens & tokens, size_t n = SIZE_MAX) {
        uint64_t h = 0xcbf29ce484222325ULL; // FNV-1a
        const auto mix = [&h](const void * data, size_t n) {
            const auto * p = (const uint8_t *) data;
            for (size_t i = 0; i < n; i++) {
                h = (h ^ p[i]) * 0x100000001b3ULL;
            }
        };
        // get_tokens() is only for servers without media: read token by token, a media chunk by its id
        for (size_t i = 0; i < std::min(n, tokens.size()); i++) {
            const llama_token id = tokens[i];
            mix(&id, sizeof(id));
            if (id != LLAMA_TOKEN_NULL) {
                continue;
            }
            const auto [chunk, start] = tokens.find_chunk_start(i);
            if (chunk == nullptr) {
                continue;
            }
            const std::string media = mtmd_input_chunk_get_id(chunk->get());
            mix(media.data(), media.size());
            i = start + mtmd_input_chunk_get_n_tokens(chunk->get()) - 1;
        }
        return h;
    }

    static bool kv_handle_equal(const std::string & a, const std::string & b) {
        if (a.empty() || a.size() != b.size()) {
            return false;
        }
        unsigned char diff = 0;
        for (size_t i = 0; i < a.size(); i++) {
            diff |= (unsigned char) (a[i] ^ b[i]);
        }
        return diff == 0;
    }

    // a handle for the state of the slot after its completion, empty if the state cannot be continued
    std::string issue_kv_handle(server_slot & slot) {
        slot.kv_handle = {};
        if (!slot.task->params.cache_prompt || slot.prompt.n_tokens() == 0 ||
                llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id) + 1 != slot.prompt.tokens.pos_next()) {
            return {};
        }

        // the next turn of the chat continues from the end of the reply: models that cannot roll back keep it
        if (slot.task->params.kv_append.empty() && params_base.n_ctx_checkpoints > 0 && (
                ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
                ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS ||
                n_swa > 0)) {
            create_end_checkpoint(slot);
        }

        std::random_device rd;
        for (int i = 0; i < 4; i++) {
            slot.kv_handle.id += string_format("%08x", (uint32_t) rd());
        }
        slot.kv_handle.n_tokens = slot.prompt.tokens.size();
        slot.kv_handle.hash     = kv_state_hash(slot.prompt.tokens);
        return slot.kv_handle.id;
    }

    // the handle of the slot holds: its state starts with the tokens of the handle (the next turn of the chat keeps it,
    // see launch_slot_with_task())
    bool kv_handle_valid(const server_slot & slot) const {
        const auto & h = slot.kv_handle;
        return !h.id.empty() && h.n_tokens <= slot.prompt.tokens.size() && h.hash == kv_state_hash(slot.prompt.tokens, h.n_tokens);
    }

    // the slot state of an unused handle is saved to the disk cache and the handle moves to kv_handles_on_disk with
    // its tokens; true if it did (the slot can then be cleared)
    bool keep_kv_handle_on_disk(server_slot & slot) {
        const auto issued = slot.kv_handle;
        if (issued.id.empty()) {
            return false;
        }
        if (!kv_handle_valid(slot)) {
            slot.kv_handle = {}; // the state already moved on, the handle is gone
            return false;
        }
        if (!disk_cache || slot.prompt.tokens.size() < min_reuse(slot.prompt.n_system) ||
                !save_slot(slot)) {
            return false;
        }
        slot.kv_handle = {};
        server_tokens tokens = slot.prompt.tokens.clone();
        tokens.keep_first(issued.n_tokens);
        kv_handles_on_disk[issued.id] = tokens.serialize();
        kv_handles_on_disk_order.push_back(issued.id);
        while (kv_handles_on_disk_order.size() > 64) {
            kv_handles_on_disk.erase(kv_handles_on_disk_order.front());
            kv_handles_on_disk_order.pop_front();
        }
        SLT_INF(slot, "kv_append handle moved to the disk cache with the state (%zu tokens)\n", (size_t) issued.n_tokens);
        return true;
    }

    // a handle of kv_handles_on_disk: the task becomes a prompt of the state's tokens and its own, which the disk cache
    // resumes; false if there is no such handle
    bool take_kv_handle_on_disk(server_task & task) {
        std::string key;
        for (const auto & item : kv_handles_on_disk) {
            if (kv_handle_equal(item.first, task.params.kv_append)) {
                key = item.first;
            }
        }
        if (key.empty()) {
            return false;
        }
        const auto packed_chars = std::move(kv_handles_on_disk[key]);
        kv_handles_on_disk.erase(key);
        kv_handles_on_disk_order.erase(std::find(kv_handles_on_disk_order.begin(), kv_handles_on_disk_order.end(), key));

        llama_tokens packed(packed_chars.size() / sizeof(llama_token));
        memcpy(packed.data(), packed_chars.data(), packed.size()*sizeof(llama_token));
        server_tokens tokens = server_tokens::deserialize(packed, mctx != nullptr);
        task.n_kv_append = (int32_t) tokens.size();
        tokens.push_back(task.tokens);
        task.tokens = std::move(tokens);
        task.params.message_spans = {};
        return true;
    }

    // the tokens of the handle are put before the prompt of the task (n_kv_append). It runs on the slot of the handle if
    // that is idle with just the state of the handle (returned); else (the next turn of the chat came first and continues
    // it there) as a prompt that copies it from that slot (copy_best_slot()). nullptr and n_kv_append == 0: no such slot
    server_slot * take_kv_handle(server_task & task) {
        server_slot * res = nullptr;
        for (auto & slot : slots) {
            if (kv_handle_equal(slot.kv_handle.id, task.params.kv_append)) {
                res = &slot;
            }
        }
        if (res == nullptr) {
            return nullptr;
        }

        const bool valid = kv_handle_valid(*res);
        const auto issued = res->kv_handle;
        res->kv_handle = {};
        if (!valid) {
            SLT_WRN(*res, "%s", "kv_append: the slot state changed since the handle was issued\n");
            return nullptr;
        }

        server_tokens tokens = res->prompt.tokens.clone();
        tokens.keep_first(issued.n_tokens);
        task.n_kv_append = (int32_t) tokens.size();
        tokens.push_back(task.tokens);
        task.tokens = std::move(tokens);
        task.params.message_spans = {};
        if (res->is_processing() || issued.n_tokens != res->prompt.tokens.size()) {
            SLT_INF(*res, "kv_append: the slot went on with the state of the handle (%zu tokens), the prompt copies it\n", issued.n_tokens);
            return nullptr;
        }
        task.id_slot = res->id;
        return res;
    }

    // checkpoints are appended to the slot save file, after the llama state payload
    // they cannot be recreated from the final state alone (a recurrent state cannot be rewound)
    static constexpr uint32_t SLOT_CKPT_MAGIC   = 0x504b4353; // "SCKP"
    static constexpr uint32_t SLOT_CKPT_VERSION = 1;

    static bool ckpt_read(std::ifstream & ifs, void * dst, size_t size, size_t & n_read) {
        if (!ifs.read((char *) dst, size)) {
            return false;
        }
        n_read += size;
        return true;
    }

    template <typename Buf>
    static bool ckpt_read_buf(std::ifstream & ifs, Buf & buf, size_t n_avail, size_t & n_read) {
        uint64_t n = 0;
        // check the size against the bytes left in the file before allocating, the size field may be corrupted
        if (!ckpt_read(ifs, &n, sizeof(n), n_read) || n > n_avail - n_read) {
            return false;
        }
        buf.resize(n);
        return n == 0 || ckpt_read(ifs, buf.data(), n, n_read);
    }

    static void ckpt_write(std::ofstream & ofs, const void * src, size_t size, size_t & n_written) {
        ofs.write((const char *) src, size);
        n_written += size;
    }

    template <typename Buf>
    static void ckpt_write_buf(std::ofstream & ofs, const Buf & buf, size_t & n_written) {
        const uint64_t n = buf.size();
        ckpt_write(ofs, &n, sizeof(n), n_written);
        if (n > 0) {
            ckpt_write(ofs, buf.data(), n, n_written);
        }
    }

    // one checkpoint of the appendix (a checkpoint on the disk cache: its data is read from its file)
    static bool ckpt_write_one(std::ofstream & ofs, const common_prompt_checkpoint & ckpt, size_t & n_written) {
        common_prompt_checkpoint tmp;
        const common_prompt_checkpoint * cur = &ckpt;
        if (ckpt.data_tgt.empty() && !ckpt.file.empty()) {
            const server_cache_file file(ckpt.file);
            std::ifstream ifs(file.path(), std::ios::binary | std::ios::ate);
            const size_t n_avail = ifs ? (size_t) ifs.tellg() : 0;
            size_t n_read = 0;
            if (!ifs || !ifs.seekg(0) || !ckpt_read_file(ifs, tmp, n_avail, n_read)) {
                return false;
            }
            cur = &tmp;
        }
        ckpt_write(ofs, &cur->n_tokens, sizeof(cur->n_tokens), n_written);
        ckpt_write(ofs, &cur->pos_min,  sizeof(cur->pos_min),  n_written);
        ckpt_write(ofs, &cur->pos_max,  sizeof(cur->pos_max),  n_written);
        ckpt_write_buf(ofs, cur->data_tgt,  n_written);
        ckpt_write_buf(ofs, cur->data_dft,  n_written);
        ckpt_write_buf(ofs, cur->data_spec, n_written);
        return true;
    }

    static bool ckpt_read_one(std::ifstream & ifs, common_prompt_checkpoint & cur, size_t n_avail, size_t & n_read) {
        return ckpt_read(ifs, &cur.n_tokens, sizeof(cur.n_tokens), n_read) &&
               ckpt_read(ifs, &cur.pos_min,  sizeof(cur.pos_min),  n_read) &&
               ckpt_read(ifs, &cur.pos_max,  sizeof(cur.pos_max),  n_read) &&
               ckpt_read_buf(ifs, cur.data_tgt,  n_avail, n_read) &&
               ckpt_read_buf(ifs, cur.data_dft,  n_avail, n_read) &&
               ckpt_read_buf(ifs, cur.data_spec, n_avail, n_read);
    }

    // the file of a checkpoint on the disk cache: an appendix of one checkpoint
    std::string ckpt_save(const std::string & key, const std::vector<char> & prefix, const common_prompt_checkpoint & cur) const {
        server_cache_blob blob;
        blob.add_value<uint32_t>(SLOT_CKPT_MAGIC);
        blob.add_value<uint32_t>(SLOT_CKPT_VERSION);
        blob.add_value<uint32_t>(1);
        blob.add_value(cur.n_tokens);
        blob.add_value(cur.pos_min);
        blob.add_value(cur.pos_max);
        const auto add = [&](const auto & data) {
            blob.add_value<uint64_t>(data.size());
            blob.add(data.data(), data.size());
        };
        for (const auto & [offset, size, row] : cur.runs_tgt) {
            blob.runs.push_back({ blob.size + sizeof(uint64_t) + offset, size, row });
        }
        add(cur.data_tgt);
        add(cur.data_dft);
        add(cur.data_spec);
        const auto split = disk_cache->save_parts(blob);
        return disk_cache->save_checkpoint(key, prefix, split.parts.empty() ? blob.size : split.size_file,
            [&](const std::string & path) { return server_disk_cache::write_file(path, blob, split); });
    }

    static bool ckpt_read_file(std::ifstream & ifs, common_prompt_checkpoint & cur, size_t n_avail, size_t & n_read) {
        uint32_t magic = 0, version = 0, count = 0;
        return ckpt_read(ifs, &magic, sizeof(magic), n_read) && magic == SLOT_CKPT_MAGIC &&
               ckpt_read(ifs, &version, sizeof(version), n_read) && version == SLOT_CKPT_VERSION &&
               ckpt_read(ifs, &count, sizeof(count), n_read) && count == 1 &&
               ckpt_read_one(ifs, cur, n_avail, n_read);
    }

    // returns false if the appendix could not be written completely
    bool save_slot_checkpoints(const std::string & filepath, const server_slot & slot, size_t & n_written) const {
        n_written = 0;
        if (slot.prompt.checkpoints.empty()) {
            return true;
        }
        std::ofstream ofs(filepath, std::ios::binary | std::ios::app);
        if (!ofs) {
            SLT_WRN(slot, "failed to append context checkpoints to '%s'\n", filepath.c_str());
            return false;
        }
        const uint32_t magic   = SLOT_CKPT_MAGIC;
        const uint32_t version = SLOT_CKPT_VERSION;
        const uint32_t count   = (uint32_t) slot.prompt.checkpoints.size();
        ckpt_write(ofs, &magic,   sizeof(magic),   n_written);
        ckpt_write(ofs, &version, sizeof(version), n_written);
        ckpt_write(ofs, &count,   sizeof(count),   n_written);
        bool ok = true;
        for (const auto & ckpt : slot.prompt.checkpoints) {
            ok = ok && ckpt_write_one(ofs, *ckpt, n_written);
        }
        ofs.flush();
        if (!ok || !ofs) {
            SLT_WRN(slot, "failed to append context checkpoints to '%s' - the appendix is incomplete\n", filepath.c_str());
            return false;
        }
        SLT_INF(slot, "appended %u context checkpoint(s) (%.3f MiB) to '%s'\n",
                count, (float) n_written / 1024 / 1024, filepath.c_str());
        return true;
    }

    // returns the number of bytes consumed, 0 if there is no usable appendix
    size_t load_slot_checkpoints(const std::string & filepath, size_t offset, server_slot & slot) const {
        std::ifstream ifs(filepath, std::ios::binary | std::ios::ate);
        const size_t file_size = ifs ? (size_t) ifs.tellg() : 0;
        if (!ifs || file_size < offset || !ifs.seekg(offset)) {
            return 0;
        }
        const size_t n_avail = file_size - offset; // bytes after the llama state payload
        size_t n_read = 0;
        uint32_t magic   = 0;
        uint32_t version = 0;
        uint32_t count   = 0;
        if (!ckpt_read(ifs, &magic, sizeof(magic), n_read) || magic != SLOT_CKPT_MAGIC) {
            return 0;
        }
        if (!ckpt_read(ifs, &version, sizeof(version), n_read) || version != SLOT_CKPT_VERSION ||
            !ckpt_read(ifs, &count,   sizeof(count),   n_read)) {
            SLT_WRN(slot, "invalid context checkpoint appendix in '%s' - ignored\n", filepath.c_str());
            return 0;
        }
        std::list<std::shared_ptr<common_prompt_checkpoint>> checkpoints;
        for (uint32_t i = 0; i < count; ++i) {
            auto ckpt = std::make_shared<common_prompt_checkpoint>();
            auto & cur = *ckpt;
            cur.id_task = -1; // not created by a task - marks a checkpoint restored from a slot file
            if (!ckpt_read_one(ifs, cur, n_avail, n_read)) {
                SLT_WRN(slot, "truncated context checkpoint appendix in '%s' - ignored\n", filepath.c_str());
                return 0;
            }
            // a saved checkpoint always holds a target state - an empty blob would roll back without restoring anything
            if (cur.data_tgt.empty()) {
                SLT_WRN(slot, "invalid context checkpoint appendix in '%s' - ignored\n", filepath.c_str());
                return 0;
            }
            checkpoints.push_back(std::move(ckpt));
            if (checkpoints.size() > (size_t) params_base.n_ctx_checkpoints) {
                checkpoints.pop_front();
            }
        }
        // the slot file does not check the draft context - test-load one draft checkpoint, drop the draft data if it does not fit
        if (ctx_dft != nullptr && !checkpoints.empty() && !checkpoints.back()->data_dft.empty()) {
            const bool ok = checkpoints.back()->load_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
            llama_memory_seq_rm(llama_get_memory(ctx_dft), slot.id, -1, -1);
            if (!ok) {
                SLT_WRN(slot, "draft context checkpoint data in '%s' does not match the draft context - dropped\n", filepath.c_str());
                for (auto & cur : checkpoints) {
                    cur->clear_dft();
                }
            }
        }
        slot.prompt.checkpoints.assign(checkpoints.begin(), checkpoints.end());
        SLT_INF(slot, "restored %zu context checkpoint(s) from '%s'\n", slot.prompt.checkpoints.size(), filepath.c_str());
        return n_read;
    }

    // the live draft state follows the checkpoints: the full draft context and the speculative state
    // the llama state payload holds the target context only
    static constexpr uint32_t SLOT_DRAFT_MAGIC   = 0x54464453; // "SDFT"
    static constexpr uint32_t SLOT_DRAFT_VERSION = 1;

    // returns false if the draft state could not be written completely
    bool save_slot_draft(const std::string & filepath, const server_slot & slot, size_t & n_written) const {
        n_written = 0;
        std::vector<uint8_t> data_dft;
        std::vector<uint8_t> data_spec;
        if (ctx_dft != nullptr) {
            data_dft.resize(llama_state_seq_get_size_ext(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_NONE));
            llama_state_seq_get_data_ext(ctx_dft, data_dft.data(), data_dft.size(), slot.id, LLAMA_STATE_SEQ_FLAGS_NONE);
        }
        common_speculative_get_state(spec.get(), slot.id, data_spec);
        if (data_dft.empty() && data_spec.empty()) {
            return true;
        }
        std::ofstream ofs(filepath, std::ios::binary | std::ios::app);
        if (!ofs) {
            SLT_WRN(slot, "failed to append the draft state to '%s'\n", filepath.c_str());
            return false;
        }
        const uint32_t magic   = SLOT_DRAFT_MAGIC;
        const uint32_t version = SLOT_DRAFT_VERSION;
        ckpt_write(ofs, &magic,   sizeof(magic),   n_written);
        ckpt_write(ofs, &version, sizeof(version), n_written);
        ckpt_write_buf(ofs, data_dft,  n_written);
        ckpt_write_buf(ofs, data_spec, n_written);
        ofs.flush();
        if (!ofs) {
            SLT_WRN(slot, "failed to append the draft state to '%s' - the draft state is incomplete\n", filepath.c_str());
            return false;
        }
        SLT_INF(slot, "appended the draft state (%.3f MiB) to '%s'\n", (float) n_written / 1024 / 1024, filepath.c_str());
        return true;
    }

    // returns the number of bytes consumed, 0 if there is no usable draft state
    // the draft starts empty unless the file holds a draft state that fits the draft context
    size_t load_slot_draft(const std::string & filepath, size_t offset, server_slot & slot) const {
        if (ctx_dft != nullptr) {
            llama_memory_seq_rm(llama_get_memory(ctx_dft), slot.id, -1, -1);
        }
        std::ifstream ifs(filepath, std::ios::binary | std::ios::ate);
        const size_t file_size = ifs ? (size_t) ifs.tellg() : 0;
        if (!ifs || file_size < offset || !ifs.seekg(offset)) {
            return 0;
        }
        const size_t n_avail = file_size - offset;
        size_t n_read = 0;
        uint32_t magic   = 0;
        uint32_t version = 0;
        if (!ckpt_read(ifs, &magic, sizeof(magic), n_read) || magic != SLOT_DRAFT_MAGIC) {
            return 0;
        }
        std::vector<uint8_t> data_dft;
        std::vector<uint8_t> data_spec;
        if (!ckpt_read(ifs, &version, sizeof(version), n_read) || version != SLOT_DRAFT_VERSION ||
            !ckpt_read_buf(ifs, data_dft,  n_avail, n_read) ||
            !ckpt_read_buf(ifs, data_spec, n_avail, n_read)) {
            SLT_WRN(slot, "invalid draft state in '%s' - ignored\n", filepath.c_str());
            return 0;
        }
        if (!data_dft.empty()) {
            if (ctx_dft == nullptr ||
                llama_state_seq_set_data_ext(ctx_dft, data_dft.data(), data_dft.size(), slot.id, LLAMA_STATE_SEQ_FLAGS_NONE) != data_dft.size()) {
                if (ctx_dft != nullptr) {
                    llama_memory_seq_rm(llama_get_memory(ctx_dft), slot.id, -1, -1);
                }
                SLT_WRN(slot, "draft state in '%s' does not match the draft context - dropped\n", filepath.c_str());
                return n_read;
            }
        }
        if (!data_spec.empty()) {
            common_speculative_set_state(spec.get(), slot.id, data_spec);
        }
        SLT_INF(slot, "restored the draft state (%.3f MiB) from '%s'\n", (float) n_read / 1024 / 1024, filepath.c_str());
        return n_read;
    }

    // with_ckpts: the checkpoints go along (the disk cache keeps them as entries of their own)
    size_t save_slot_file(const server_slot & slot, const std::string & filepath, const std::vector<char> & packed, bool with_ckpts = true) const {
        const int64_t t_mon_us = llama_monitor_now_us();
        GGML_ASSERT(packed.size() % sizeof(llama_token) == 0);
        const size_t nwrite = llama_state_seq_save_file(
            ctx_tgt, filepath.c_str(), slot.id,
            reinterpret_cast<const llama_token *>(packed.data()), packed.size() / sizeof(llama_token));
        if (nwrite == 0) {
            throw std::runtime_error("Unable to save slot");
        }

        size_t nwrite_ckpt = 0;
        if (with_ckpts && !save_slot_checkpoints(filepath, slot, nwrite_ckpt)) {
            throw std::runtime_error("Unable to save slot: incomplete context checkpoints");
        }

        if (!common_speculative_flush_ced(spec.get(), slot.id)) {
            throw std::runtime_error("Unable to save slot: failed to flush CED speculative state");
        }

        size_t nwrite_dft = 0;
        if (!save_slot_draft(filepath, slot, nwrite_dft)) {
            throw std::runtime_error("Unable to save slot: incomplete draft state");
        }

        monitor_state(slot.id, 2, t_mon_us, (int32_t) slot.prompt.tokens.size(), nwrite + nwrite_ckpt + nwrite_dft);
        return nwrite + nwrite_ckpt + nwrite_dft;
    }

    size_t restore_slot_file(server_slot & slot, const std::string & filepath) const {
        const int64_t t_mon_us = llama_monitor_now_us();
        size_t nread = 0;
        size_t n_packed = 0;
        llama_tokens packed;
        nread = llama_state_seq_load_file(ctx_tgt, filepath.c_str(), slot.id, nullptr, 0, &n_packed);
        if (nread != 0) {
            packed.resize(std::max<size_t>(1, n_packed));
            nread = llama_state_seq_load_file(ctx_tgt, filepath.c_str(), slot.id, packed.data(), packed.size(), &n_packed);
        }
        if (nread == 0) {
            throw std::runtime_error("No available space in KV cache or invalid slot save file");
        }
        packed.resize(n_packed);

        server_tokens restored = server_tokens::deserialize(packed, mctx != nullptr);

        if (restored.size() > (size_t) slot.n_ctx) {
            throw std::runtime_error("Restored prompt does not fit in the slot context");
        }

        if (!restored.validate(ctx_tgt)) {
            throw std::runtime_error("Invalid tokens in slot save file");
        }

        slot.prompt.clear();
        slot.prompt.tokens = std::move(restored);
        // The native file does not record the input/generation boundary.
        slot.n_tokens_input = slot.prompt.tokens.size();
        const size_t nread_ckpt = load_slot_checkpoints(filepath, nread, slot);
        const size_t nread_dft  = load_slot_draft(filepath, nread + nread_ckpt, slot);
        slot.disk_cache_key = disk_cache ? server_cache_adapter_key(disk_model_key, slot.lora) : "";
        monitor_state(slot.id, 3, t_mon_us, (int32_t) slot.prompt.tokens.size(), nread + nread_ckpt + nread_dft);
        return nread + nread_ckpt + nread_dft;
    }

    // the state of a slot goes to the disk cache: a copy in RAM is written while the server goes on, without the RAM for it here and now
    bool save_slot(const server_slot & slot) {
        return snap_queue(slot, slot.prompt.tokens.size()) || save_disk_slot(slot);
    }

    bool save_disk_slot(const server_slot & slot) {
        if (!disk_cache || !ctx_tgt || slot.disk_cache_key.empty() ||
                slot.prompt.tokens.size() < min_reuse(slot.prompt.n_system)) {
            return false;
        }
        try {
            // the snapshot names its checkpoints on the disk cache, they are not written again: one that is not there
            // yet (still being written, or restored with an older snapshot) is waited for
            for (const auto & checkpoint : slot.prompt.checkpoints) {
                ckpt_queue_write(slot, checkpoint);
            }
            ckpt_drain(true);
            const auto pos_min = llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.id);
            if (pos_min < 0) {
                return false;
            }
            // Reserve the payload, appendices, and metadata before starting the write.
            uint64_t reserve = llama_state_seq_get_size_ext(ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_NONE);
            if (!common_speculative_flush_ced(spec.get(), slot.id)) {
                return false;
            }
            if (ctx_dft) {
                reserve += llama_state_seq_get_size_ext(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_NONE);
            }
            std::vector<uint8_t> spec_data;
            common_speculative_get_state(spec.get(), slot.id, spec_data);
            reserve += spec_data.size() + (1ull << 20);
            return disk_cache->save(slot.disk_cache_key, slot.prompt, pos_min, n_swa_reuse, reserve, [&](const std::string & filepath) {
                return save_slot_file(slot, filepath, slot.prompt.tokens.serialize(), /* with_ckpts */ false) != 0;
            }, llama_dsv4_swa_rollback_window(ctx_tgt));
        } catch (const std::exception & error) {
            SLT_WRN(slot, "disk cache snapshot failed: %s\n", error.what());
            return false;
        }
    }

    void flush_disk_cache() {
        if (!disk_cache || !ctx_tgt) {
            return;
        }
        SRV_INF("%s", "flushing disk cache before unloading the context\n");
        for (const auto & slot : slots) {
            save_slot(slot);
        }
        ckpt_drain(true);
    }

    // a chat comes back as text. where the model wrote it in other tokens than the tokenizer makes of it, the prompt takes the ones of the
    // state that has the most of its text (of a slot or on the disk cache), or all after the first such place would be computed again
    void take_own_tokens(server_task & task) {
        if (task.type != SERVER_TASK_TYPE_COMPLETION || !task.params.cache_prompt || task.params.message_spans.spans.empty() || task.is_parent()) {
            return;
        }
        const auto text_of = [&](llama_token id) {
            const bool text = (llama_vocab_get_attr(vocab, id) & (LLAMA_TOKEN_ATTR_NORMAL | LLAMA_TOKEN_ATTR_BYTE)) != 0;
            return text ? common_token_to_piece(vocab, id, /*special=*/ false) : std::string();
        };
        const server_tokens *             own    = nullptr;
        size_t                            n_most = 0;
        std::vector<server_tokens::split> most;
        std::vector<server_tokens::split> splits;
        const auto look = [&](const server_prompt & prompt) {
            const size_t n = task.tokens.get_common_text(prompt.tokens, text_of, splits);
            if (n > n_most || (n == n_most && splits.size() < most.size())) {
                own    = &prompt.tokens;
                n_most = n;
                most   = splits;
            }
        };
        for (const auto & slot : slots) {
            look(slot.prompt);
        }
        if (disk_cache) {
            disk_cache->each_prompt(server_cache_adapter_key(disk_model_key, get_task_lora(task)), mctx != nullptr, look);
        }
        if (!most.empty()) {
            const size_t pos = most.front().pos;
            task.tokens.take_splits(*own, most, task.params.message_spans);
            SRV_INF("the text of the prompt has other tokens in the cache at %zu places, the first at %zu: took them, %zu tokens are the same (task %d)\n",
                    most.size(), pos, task.tokens.get_common_prefix(*own), task.id);
        }
    }

    // the slot starts from a copy of another slot, idle or busy, that holds more of the prompt: the chat of a kv_append
    // and its next turn (sent at about the same time, in any order), a system prompt. The prompt restores (or trims) the
    // copy as a state of its own; of a busy slot only to a checkpoint or a cut before its end, which is what the slot
    // itself would come back to. The copy maps the whole state: at least half of it is used. n_live: what the slot
    // reuses of its own state, then of the copy
    void copy_best_slot(server_slot & slot, const server_task & task, size_t & n_live) {
        llama_memory_t  mem     = llama_get_memory(ctx_tgt);
        const uint32_t  swa_win = llama_dsv4_swa_rollback_window(ctx_tgt);
        server_slot *   best    = nullptr;
        size_t          n_best  = std::max(n_live, min_reuse(system_tokens(task.params.message_spans)) - 1);
        size_t          n_mem_best = 0;
        for (auto & src : slots) {
            if (src.id == slot.id || src.prompt.n_tokens() == 0 || src.disk_cache_key != slot.disk_cache_key ||
                    !are_lora_equal(src.prompt.lora, slot.lora)) {
                continue;
            }
            // not started yet: the state the slot had at the end of its last task
            const bool as_idle = src.state == SLOT_STATE_IDLE || src.state == SLOT_STATE_STARTED || src.state == SLOT_STATE_WAIT_OTHER;
            if (!as_idle && swa_win > 0 && src.state == SLOT_STATE_PROCESSING_PROMPT) {
                continue; // a CED prompt defers its decoder
            }
            // a generating slot has not decoded its last token yet
            size_t n_mem = src.prompt.tokens.size();
            const llama_pos pos_max = llama_memory_seq_pos_max(mem, src.id);
            if (pos_max + 1 != src.prompt.tokens.pos_next()) {
                if (as_idle || src.prompt.tokens[n_mem - 1] == LLAMA_TOKEN_NULL || src.prompt.tokens.pos_next(n_mem - 1) != pos_max + 1) {
                    continue;
                }
                n_mem--;
            }
            if (!as_idle && src.prompt.tokens.get_common_prefix(task.tokens) >= n_mem) {
                continue;
            }
            const size_t n = server_cache_effective_reuse(src.prompt, task.tokens, llama_memory_seq_pos_min(mem, src.id), n_swa_reuse, swa_win);
            if (n > n_best && 2*n >= n_mem) {
                best       = &src;
                n_best     = n;
                n_mem_best = n_mem;
            }
        }
        if (best == nullptr) {
            return;
        }

        const int64_t t_start = ggml_time_us();
        // the copy makes room for what it maps (llama_seq_cp)
        best->copy_prompt_to(slot);
        slot.prompt.tokens.keep_first(n_mem_best);
        if (spec) {
            std::vector<uint8_t> spec_state;
            common_speculative_get_state(spec.get(), best->id, spec_state);
            if (!spec_state.empty()) {
                common_speculative_set_state(spec.get(), slot.id, spec_state);
            }
        }
        n_live = n_best;
        SLT_INF(slot, "copied the state of slot %d (%zu tokens, %s) to reuse %zu tokens, in %.1f ms\n", best->id, n_mem_best,
                best->is_processing() ? "busy" : "idle", n_best, (ggml_time_us() - t_start)/1000.0);
    }

    void prepare_disk_cache(server_slot & slot, const server_task & task) {
        const auto adapters = task.params.lora.empty() ? params_base.lora_adapters : construct_lora_list(task.params.lora);
        const bool eligible = task.params.cache_prompt &&
            (task.type == SERVER_TASK_TYPE_COMPLETION || task.type == SERVER_TASK_TYPE_INFILL);
        const auto key = eligible ? server_cache_adapter_key(disk_model_key, adapters) : "";
        size_t n_reusable = 0;
        size_t n_live_eff = 0;
        // A snapshot has no resume point between n_reusable and the divergence: n_reusable already is the
        // slot's highest one below it. Only cached input past the divergence is lost by not saving.
        size_t n_common = 0;
        const uint32_t swa_win = llama_dsv4_swa_rollback_window(ctx_tgt);
        if (eligible && key == slot.disk_cache_key) {
            const llama_pos pos_min = llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.id);
            n_reusable = server_cache_reusable(slot.prompt, task.tokens, pos_min, n_swa_reuse, swa_win);
            n_live_eff = server_cache_effective_reuse(slot.prompt, task.tokens, pos_min, n_swa_reuse, swa_win);
            n_common = slot.prompt.tokens.get_common_prefix(task.tokens);
            if (task.n_tokens_shared > 0) {
                n_reusable = std::min(n_reusable, (size_t) task.n_tokens_shared);
                n_live_eff = std::min(n_live_eff, (size_t) task.n_tokens_shared);
                n_common   = std::min(n_common,   (size_t) task.n_tokens_shared);
            }
        }
        if (should_save(slot, std::max(n_reusable, n_common))) {
            save_slot(slot);
        }
        if (!eligible) {
            slot.disk_cache_key.clear();
            return;
        }
        if (key != slot.disk_cache_key) {
            slot.prompt_clear();
            n_live_eff = 0;
        }
        slot.disk_cache_key = key;
        slot.lora = adapters;
        // a copy in the same KV stream shares its cells, which cannot be shifted
        if (task.n_tokens_shared == 0 && !params_base.ctx_shift && params_base.n_cache_reuse == 0) {
            copy_best_slot(slot, task, n_live_eff);
        }
        // an idle slot with the same start (the system prompt of another chat) is flushed when the prompt group starts,
        // which is after this lookup: flush it now, so its checkpoints are found here instead of cut again
        flush_idle_slots(&task.tokens, slot.id);
        snap_wait(key, task, slot.n_ctx, n_live_eff);
        disk_cache->load(key, task.tokens, slot.n_ctx, mctx != nullptr, n_swa_reuse,
            min_reuse(system_tokens(task.params.message_spans)), n_live_eff, [&](const std::string & filepath, const server_prompt & meta) {
                restore_slot_file(slot, filepath);
                // the checkpoints of the snapshot are entries of the disk cache, the newest n_ctx_checkpoints
                for (const auto & ckpt : meta.checkpoints) {
                    auto ck = std::make_shared<common_prompt_checkpoint>(*ckpt);
                    ck->id_task = -1;
                    slot.prompt.checkpoints.push_back(std::move(ck));
                    if (slot.prompt.checkpoints.size() > (size_t) params_base.n_ctx_checkpoints) {
                        slot.prompt.checkpoints.pop_front();
                    }
                }
                // the restored state was processed with the adapters of its key
                slot.prompt.lora = adapters;
            }, swa_win);
    }

    // returns false to decline the task, it is offered again after the decode is done
    bool process_single_task(server_task && task, bool is_yielding) {
        // while yielding, an encode / decode is running and only reading the server state is safe
        if (is_yielding && task.type != SERVER_TASK_TYPE_METRICS && task.type != SERVER_TASK_TYPE_SLOT_GET) {
            if (task.type == SERVER_TASK_TYPE_CANCEL) {
                on_cancel_while_yielding(task.id_target);
            }
            SRV_DBG("decoding, decline task, id_task = %d\n", task.id);
            return false;
        }

#ifdef LLAMA_PLAYGROUND
        if (const char * error = server_playground::get().take(task)) {
            send_error(task, error, ERROR_TYPE_UNAVAILABLE);
            return true;
        }
#endif

        if ((gpu_suspended || !gpu_suspend_tasks.empty()) &&
                (task.type == SERVER_TASK_TYPE_SLOT_SAVE || task.type == SERVER_TASK_TYPE_SLOT_RESTORE ||
                 task.type == SERVER_TASK_TYPE_SLOT_ERASE || task.type == SERVER_TASK_TYPE_SET_LORA)) {
            send_error(task, "GPU suspension in progress or active", ERROR_TYPE_UNAVAILABLE);
            return true;
        }

        switch (task.type) {
            case SERVER_TASK_TYPE_GPU_SUSPEND:
                if (gpu_suspended) {
                    reply_gpu_suspend(task.id, gpu_suspend_set(true), "Failed to release CUDA buffers");
                } else {
                    gpu_suspend_tasks.push_back(task.id);
                }
                break;
            case SERVER_TASK_TYPE_GPU_RESUME:
                if (!gpu_suspend_tasks.empty()) {
                    send_error(task, "GPU suspension in progress", ERROR_TYPE_UNAVAILABLE);
                } else {
                    const char * error = resume_gpu(true, false, true);
                    reply_gpu_suspend(task.id, error == nullptr, error);
                }
                break;
            case SERVER_TASK_TYPE_COMPLETION:
            case SERVER_TASK_TYPE_INFILL:
            case SERVER_TASK_TYPE_TRANSCRIBE_RT:
            case SERVER_TASK_TYPE_REALTIME:
            case SERVER_TASK_TYPE_EMBEDDING:
            case SERVER_TASK_TYPE_RERANK:
            case SERVER_TASK_TYPE_TTS:
            case SERVER_TASK_TYPE_DECISION:
                {
                    if (!gpu_suspend_tasks.empty()) {
                        send_error(task, "GPU suspension in progress", ERROR_TYPE_UNAVAILABLE);
                        break;
                    }
                    if (const char * error = resume_gpu(true, gpu_resume_waiting_logged)) {
                        if (!gpu_resume_waiting_logged) {
                            SRV_WRN("GPU resume pending (%s); deferring task, id_task = %d\n", error, task.id);
                            gpu_resume_waiting_logged = true;
                        } else {
                            SRV_DBG("GPU resume still pending (%s); deferring task, id_task = %d\n", error, task.id);
                        }
                        queue_tasks.defer(std::move(task));
                        break;
                    }
                    if (task.need_sampling() && !decision.can_generate()) {
                        send_error(task, "This model is a decision model without text generation, use /v1/systemone", ERROR_TYPE_NOT_SUPPORTED);
                        break;
                    }

                    // special case: if input is provided via CLI, tokenize it first
                    // otherwise, no need to tokenize as it's already done inside the HTTP thread
                    if (task.cli) {
                        if (!tokenize_cli_input(task)) {
                            break;
                        }
                    }

                    const int id_task = task.id;

                    // kv_append: the task runs on the slot of the handle, or (its state moved to the disk cache) as a
                    // prompt of that state and its own tokens, which the disk cache resumes, or fails. On the slot it is
                    // never deferred; n_kv_append > 0: already resolved, a deferred one comes back here
                    if (!task.params.kv_append.empty() && task.n_kv_append == 0) {
                        server_slot * slot = take_kv_handle(task);
                        if (slot != nullptr) {
                            if (!launch_slot_with_task(*slot, std::move(task))) {
                                SRV_ERR("failed to launch slot with task, id_task = %d\n", id_task);
                            }
                            break;
                        }
                        bool on_disk = task.n_kv_append > 0;
                        try {
                            on_disk = on_disk || take_kv_handle_on_disk(task);
                        } catch (const std::exception & error) {
                            SRV_WRN("kv_append: cannot read the tokens of the handle: %s\n", error.what());
                        }
                        if (!on_disk) {
                            send_error(task, "kv_append: the slot state of this handle is gone", ERROR_TYPE_INVALID_REQUEST);
                            break;
                        }
                    }

                    take_own_tokens(task);

                    const auto plan = slot_sched.select(get_slot_infos(), task, get_task_lora(task), prompt_cache.get());

                    server_slot * slot = plan.id_slot == -1 ? nullptr : get_slot_by_id(plan.id_slot);

                    //
                    // slot scheduling logic
                    //

                    if (slot == nullptr) {
                        // if no slot is available, we defer this task for processing later
                        SRV_DBG("no slot is available, defer task, id_task = %d\n", id_task);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    if (slot->is_processing()) {
                        // if requested slot is unavailable, we defer this task for processing later
                        SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", id_task);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    std::vector<server_slot *> child_slots;
                    if (task.is_parent()) {
                        // try getting free slots for all child tasks
                        size_t n_child_tasks = task.child_tasks.size();
                        child_slots = get_free_slots(n_child_tasks, slot->id);
                        if (child_slots.size() < n_child_tasks) {
                            SRV_DBG("not enough free slots for child tasks, n_free = %zu, n_children = %zu, defer task, id_task = %d\n", child_slots.size(), n_child_tasks, id_task);
                            queue_tasks.defer(std::move(task));
                            break;
                        }
                    }

                    // the task is not deferred past this point
                    if (plan.update_cache && prompt_cache) {
                        update_prompt_cache(*slot, task);
                    }

                    const auto donor = find_donor(*slot, task);

                    if (task.is_parent()) {
                        if (!launch_slots_with_parent_task(*slot, child_slots, std::move(task))) {
                            SRV_ERR("failed to launch slot with parent task, id_task = %d\n", id_task);
                            break; // drop the task
                        }
                    } else if (!launch_slot_with_task(*slot, std::move(task))) {
                        SRV_ERR("failed to launch slot with task, id_task = %d\n", id_task);
                        break; // drop the task
                    }

                    if (donor.id_slot != -1) {
                        const server_slot & slot_donor = *get_slot_by_id(donor.id_slot);

                        SLT_INF(*slot, "waiting for slot %d to process the first %d tokens of the prompt\n", donor.id_slot, donor.n_tokens);
                        SLT_DBG(*slot, "%s", "__TEST_TAG_WAIT_DONOR_SLOT__\n");

                        slot->id_slot_donor  = donor.id_slot;
                        slot->id_task_donor  = slot_donor.task->id;
                        slot->n_tokens_donor = donor.n_tokens;

                        slot->state = SLOT_STATE_WAIT_OTHER;
                    }

                    cache_idle_slots();
                } break;
            case SERVER_TASK_TYPE_CANCEL:
                {
                    gpu_suspend_tasks.erase(std::remove(gpu_suspend_tasks.begin(), gpu_suspend_tasks.end(), task.id_target),
                                            gpu_suspend_tasks.end());
                    // release slot linked with the task id
                    for (auto & slot : slots) {
                        if (slot.task && slot.task->id == task.id_target) {
                            slot.release();
                            break;
                        }
                    }
                } break;
            case SERVER_TASK_TYPE_CONTROL:
                {
                    auto res = std::make_unique<server_task_result_control>();
                    res->id = task.id;

                    server_slot * slot = get_slot_by_cmpl_id(task.params.control_cmpl_id);
                    if (slot == nullptr) {
                        SRV_WRN("control %d on unknown completion id=%s, no live slot\n",
                                (int) task.params.control_action, task.params.control_cmpl_id.c_str());
                        res->success = false;
                        res->message = "no active completion for this id";
                        queue_results.send(std::move(res));
                        break;
                    }

                    if (task.params.control_action == SERVER_CONTROL_ACTION_REASONING_END) {
                        // the budget sampler only exists when reasoning control was armed
                        if (!slot->task->params.sampling.reasoning_control) {
                            res->success = false;
                            res->message = "reasoning control not enabled for this completion";
                            queue_results.send(std::move(res));
                            break;
                        }
                        // act on the live slot mid generation, never defer
                        common_sampler_reasoning_budget_force(slot->smpl.get());
                        res->success = true;
                    } else if (slot->rt) {
                        // a cancel acts now, everything else runs after what is already queued
                        if (task.params.control_action == SERVER_CONTROL_ACTION_RESPONSE_CANCEL) {
                            slot->rt->cancel();
                        } else {
                            slot->rt->push({
                                task.params.control_action,
                                std::move(task.params.control_text),
                                std::move(task.params.control_audio),
                                task.params.control_response,
                            });
                        }
                        slot->audio_wait = false;
                        res->success = true;
                    } else if (task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_APPEND
                            || task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_COMMIT
                            || task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_END) {
                        if (!slot->audio_stream) {
                            res->success = false;
                            res->message = "not a realtime transcription slot";
                        } else {
                            auto * stream = slot->audio_stream.get();
                            if (task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_APPEND) {
                                mtmd_audio_stream_push(stream, task.params.control_audio.data(), task.params.control_audio.size());
                            } else {
                                const int32_t ret = mtmd_audio_stream_flush(stream, task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_END);
                                // a non-final commit completes its item once the rows of its audio are decoded
                                if (ret == 0 && task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_COMMIT) {
                                    slot->audio_commit_rows.push_back(mtmd_audio_stream_get_n_rows_flushed(stream));
                                }
                            }
                            slot->audio_wait = false;
                            res->success = true;
                        }
                    } else {
                        res->success = false;
                        res->message = "unknown control action";
                    }

                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_NEXT_RESPONSE:
                {
                    // do nothing
                } break;
            case SERVER_TASK_TYPE_METRICS:
                {
                    int n_processing_slots = 0;

                    for (server_slot & slot : slots) {
                        if (slot.is_processing()) {
                            n_processing_slots++;
                        }
                    }
                    SRV_DBG("n_processing_slots = %d\n", n_processing_slots);

                    auto res = std::make_unique<server_task_result_metrics>();
                    res->id                  = task.id;
                    res->n_processing_slots  = n_processing_slots;
                    res->n_tasks_deferred    = queue_tasks.queue_tasks_deferred_size();
                    res->metrics             = metrics;

                    if (prompt_cache && prompt_cache->disk) {
                        res->cache_disk = prompt_cache->disk->get_stats();
                    }

                    if (task.metrics_reset_bucket) {
                        metrics.reset_bucket();
                    }
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SLOT_GET:
                {
                    json slots_data = json::array();

                    int n_idle_slots = 0;

                    for (server_slot & slot : slots) {
                        if (!slot.is_processing()) {
                            n_idle_slots++;
                        }

                        slots_data.push_back(slot.to_json(slots_debug == 0));
                    }
                    SRV_DBG("n_idle_slots = %d\n", n_idle_slots);

                    auto res = std::make_unique<server_task_result_slots>();
                    res->id           = task.id;
                    res->slots_data   = std::move(slots_data);
                    res->n_idle_slots = n_idle_slots;

                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SLOT_SAVE:
                {
                    const int id_slot = task.slot_action.id_slot;
                    server_slot * slot = get_slot_by_id(id_slot);
                    if (slot == nullptr) {
                        send_error(task, "Invalid slot ID", ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }
                    if (slot->is_processing()) {
                        // if requested slot is unavailable, we defer this task for processing later
                        SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", task.id);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    const int64_t t_start = ggml_time_us();

                    std::string filename = task.slot_action.filename;
                    std::string filepath = task.slot_action.filepath;

                    std::vector<char> packed;
                    try {
                        packed = slot->prompt.tokens.serialize();
                    } catch (const std::exception & err) {
                        send_error(task, err.what(), ERROR_TYPE_NOT_SUPPORTED);
                        break;
                    }

                    size_t nwrite = 0;
                    try {
                        nwrite = save_slot_file(*slot, filepath, packed);
                    } catch (const std::exception & err) {
                        send_error(task, err.what(), ERROR_TYPE_SERVER);
                        break;
                    }

                    const int64_t t_end = ggml_time_us();
                    const double t_save_ms = (t_end - t_start) / 1000.0;

                    auto res = std::make_unique<server_task_result_slot_save_load>();
                    res->id       = task.id;
                    res->id_slot  = id_slot;
                    res->filename = filename;
                    res->is_save  = true;
                    res->n_tokens = slot->prompt.tokens.size();
                    res->n_bytes  = nwrite;
                    res->t_ms     = t_save_ms;
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SLOT_RESTORE:
                {
                    const int id_slot = task.slot_action.id_slot;
                    server_slot * slot = get_slot_by_id(id_slot);
                    if (slot == nullptr) {
                        send_error(task, "Invalid slot ID", ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }
                    if (slot->is_processing()) {
                        // if requested slot is unavailable, we defer this task for processing later
                        SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", task.id);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    const int64_t t_start = ggml_time_us();

                    std::string filename = task.slot_action.filename;
                    std::string filepath = task.slot_action.filepath;

                    size_t nread = 0;
                    try {
                        nread = restore_slot_file(*slot, filepath);
                    } catch (const std::exception & err) {
                        slot->prompt_clear();
                        send_error(task, std::string("Unable to restore slot: ") + err.what(), ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }

                    const int64_t t_end = ggml_time_us();
                    const double t_restore_ms = (t_end - t_start) / 1000.0;

                    auto res = std::make_unique<server_task_result_slot_save_load>();
                    res->id       = task.id;
                    res->id_slot  = id_slot;
                    res->filename = filename;
                    res->is_save  = false;
                    res->n_tokens = slot->prompt.tokens.size();
                    res->n_bytes  = nread;
                    res->t_ms     = t_restore_ms;
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SLOT_ERASE:
                {
                    const int id_slot = task.slot_action.id_slot;
                    server_slot * slot = get_slot_by_id(id_slot);
                    if (slot == nullptr) {
                        send_error(task, "Invalid slot ID", ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }
                    if (slot->is_processing()) {
                        // if requested slot is unavailable, we defer this task for processing later
                        SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", task.id);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    // Erase token cache
                    const size_t n_erased = slot->prompt.tokens.size();

                    slot->prompt_clear();

                    auto res = std::make_unique<server_task_result_slot_erase>();
                    res->id       = task.id;
                    res->id_slot  = id_slot;
                    res->n_erased = n_erased;
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_GET_LORA:
                {
                    // TODO @ngxson : make lora_adapters a dedicated member of server_context
                    auto & loras = params_base.lora_adapters;
                    auto res = std::make_unique<server_task_result_get_lora>();
                    res->id = task.id;
                    for (size_t i = 0; i < loras.size(); ++i) {
                        auto & lora = loras[i];
                        std::string alora_invocation_string = "";
                        const uint64_t n_alora_tokens = llama_adapter_get_alora_n_invocation_tokens(lora.ptr);
                        llama_tokens alora_invocation_tokens;
                        if (n_alora_tokens) {
                            const llama_token * alora_tokens = llama_adapter_get_alora_invocation_tokens(lora.ptr);
                            for (uint64_t j = 0; j < n_alora_tokens; ++j) {
                                alora_invocation_string += common_token_to_piece(vocab, alora_tokens[j]);
                                alora_invocation_tokens.push_back(alora_tokens[j]);
                            }
                        }
                        res->loras.push_back(server_task_result_get_lora::lora{
                            lora,
                            alora_invocation_string,
                            alora_invocation_tokens,
                        });
                    }
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SET_LORA:
                {
                    auto new_loras = construct_lora_list(task.set_lora);
                    // logging
                    for (size_t i = 0; i < new_loras.size(); ++i) {
                        SRV_TRC("set lora adapter idx=%zu scale=%f\n", i, new_loras[i].scale);
                    }
                    // TODO @ngxson : make lora_adapters a dedicated member of server_context
                    params_base.lora_adapters = new_loras;
                    auto res = std::make_unique<server_task_result_apply_lora>();
                    res->id = task.id;
                    queue_results.send(std::move(res));
                } break;
        }

        return true;
    }

    void iterate(std::vector<server_slot> & slots, std::function<void(server_slot &)> callback) {
        for (int pass = 0; pass < 2; ++pass) {
            for (auto & slot : slots) {
                const bool is_child = slot.is_processing() && slot.task->is_child();
                if (is_child != (pass == 1)) {
                    continue;
                }
                try {
                    callback(slot);
                } catch (const std::exception & e) {
                    SLT_ERR(slot, "got exception: %s\n", e.what());
                    send_error(slot, std::string("got exception: ") + e.what(), ERROR_TYPE_SERVER);
                    slot.release();
                }
            }
        }
    }

    void iterate(std::vector<server_slot *> & slots, std::function<void(server_slot &)> callback) {
        for (auto & slot : slots) {
            try {
                callback(*slot);
            } catch (const std::exception & e) {
                SLT_ERR(*slot, "got exception: %s\n", e.what());
                send_error(*slot, std::string("got exception: ") + e.what(), ERROR_TYPE_SERVER);
                slot->release();
            }
        }
    }

    void abort_all_slots(const std::string & reason) {
        for (auto & slot : slots) {
            if (slot.is_processing()) {
                send_error(slot, reason, ERROR_TYPE_SERVER);
                slot.release();

                // the failed batch may not have reached the memory, so the cached prompt cannot be trusted
                slot.prompt_clear();
            }
        }
    }

    // @ngxson : for debugging only
    int64_t t_pre_decode  = 0;
    int64_t t_decode      = 0;
    int64_t t_post_decode = 0;
    int64_t t_sampl       = 0;
    int64_t n_pre_decode  = 0;
    int64_t n_decode      = 0;
    int64_t n_post_decode = 0;
    int64_t n_sampl       = 0;
// #define DEBUG_TIMINGS
#ifdef DEBUG_TIMINGS
    struct scoped_timer {
        int64_t & t;
        int64_t & n;
        int64_t t_start;
        scoped_timer(int64_t & t_, int64_t & n_) : t(t_), n(n_) {
            t_start = ggml_time_us();
        }
        ~scoped_timer() {
            t += ggml_time_us() - t_start;
            n++;
        }
    };
#else
    struct scoped_timer {
        scoped_timer(int64_t &, int64_t &) {}
        ~scoped_timer() {}
    };
#endif

    // fill slot.inp_embd with the next rows of the audio stream
    // returns false if the slot has nothing to decode now
    bool slot_audio_step(server_slot & slot) {
        if (!slot.inp_embd.empty()) {
            return true; // rows from a previous step, not decoded yet
        }

        const int32_t n = mtmd_audio_stream_step(slot.audio_stream.get(), slot.sampled);

        // complete the commits whose rows have their text sampled, before the new rows: their text goes to the next item
        const int64_t n_rows = mtmd_audio_stream_get_n_rows(slot.audio_stream.get());
        while (!slot.audio_commit_rows.empty() && slot.audio_commit_rows.front() <= n_rows) {
            slot.audio_commit_rows.pop_front();
            auto res = std::make_unique<server_task_result_cmpl_partial>();
            res->id                   = slot.task->id;
            res->index                = slot.task->index;
            res->n_decoded            = slot.stats.n_gen;
            res->n_prompt_tokens      = slot.task->n_tokens();
            res->res_type             = slot.task->params.res_type;
            res->oaicompat_model      = slot.task->params.oaicompat_model;
            res->oaicompat_cmpl_id    = slot.task->params.oaicompat_cmpl_id;
            res->audio_commit_drained = true;
            queue_results.send(std::move(res));
        }

        if (n > 0) {
            // new sequence (e.g. live ASR restart): drop the old one, the text goes on in a new line
            if (mtmd_audio_stream_is_seq_start(slot.audio_stream.get())) {
                slot.prompt_clear();
                if (slot.n_sent_text > 0) {
                    completion_token_output sep;
                    sep.tok          = LLAMA_TOKEN_NULL;
                    sep.text_to_send = "\n";
                    slot.generated.append(common_chat_input(sep.text_to_send));
                    slot.n_sent_text += sep.text_to_send.size();
                    send_partial_response(slot, sep, false);
                }
            }
            const float * rows = mtmd_audio_stream_get_output_embd(slot.audio_stream.get());
            slot.inp_embd.assign(rows, rows + (size_t) n * batch.n_embd);
            slot.audio_wait = false;
            return true;
        }
        if (n == 0) {
            slot.audio_wait = true;
            return false;
        }
        if (n == -2) {
            send_error(slot, "audio stream error", ERROR_TYPE_SERVER);
            slot.release();
            return false;
        }

        // end of stream
        slot.stop           = STOP_TYPE_EOS;
        slot.has_next_token = false;
        slot.print_timings();
        send_final_response(slot);
        slot.release();
        return false;
    }

    void update_slots() {
        ckpt_drain(false);
        if (prefill_ram_cold && !gpu_suspended && !llama_moe_stream_refilling(ctx_tgt)) {
            prefill_ram_cold = false;
            SRV_INF("%s", "the RAM taken back after the suspend is full, prompt passes are samples again\n");
        }
#ifdef LLAMA_PLAYGROUND
        if (server_playground::get().locked()) {
            if (server_playground::get().step()) {
                server_task task(SERVER_TASK_TYPE_NEXT_RESPONSE);
                task.id = queue_tasks.get_new_id();
                queue_tasks.post(std::move(task));
            }
            return;
        }
        if (slots[0].is_processing() && server_playground::get().dropped()) {
            send_error(slots[0], "The playground records another prompt", ERROR_TYPE_UNAVAILABLE);
            slots[0].release();
        }
#endif
        suspend_gpu_if_idle();
        if (gpu_suspended) {
            return;
        }
        release_mmproj_if_unused();
#ifdef DEBUG_TIMINGS
        static int64_t t_prev = 0;
        int64_t t_start = ggml_time_us();
        if (t_start - t_prev > 5 * 1000 * 1000) { // every 5 seconds
            t_prev = t_start;
            SRV_INF("n_pre_decode      = %" PRId64 "\n", n_pre_decode);
            SRV_INF("avg t_pre_decode  = %f ms\n", (double) t_pre_decode / n_pre_decode / 1000.0);
            SRV_INF("avg t_decode      = %f ms\n", (double) t_decode / n_decode / 1000.0);
            SRV_INF("avg t_post_decode = %f ms\n", (double) t_post_decode / n_post_decode / 1000.0);
            SRV_INF("avg t_sampl       = %f ms\n", (double) t_sampl / n_sampl / 1000.0);
        }
#endif

        // check if all slots are idle
        // a realtime slot waiting for audio has no work, the next audio control task wakes the loop
        {
            bool all_idle = true;

            for (auto & slot : slots) {
                if (slot.is_processing() && !slot.audio_wait) {
                    all_idle = false;
                    break;
                }
            }

            if (all_idle) {
                SRV_TRC("%s", "all slots are idle\n");

                prefill_run_end();
                metrics_flush_idle();

                return; // skip further processing

            } else {
                SRV_DBG("%s", "posting NEXT_RESPONSE\n");

                server_task task(SERVER_TASK_TYPE_NEXT_RESPONSE);
                task.id = queue_tasks.get_new_id();
                queue_tasks.post(std::move(task));
            }
        }

        try {
            scoped_timer t(t_pre_decode, n_pre_decode);
            pre_decode();
        } catch (const std::exception & e) {
            SRV_ERR("pre_decode() failed: %s\n", e.what());
            abort_all_slots("pre_decode() failed: " + std::string(e.what()));

            // the batch is half-built and not rendered, skip now to avoid UB
            return;
        }

        // note: TTS slots bypass the shared batch entirely
        try {
            process_tts_slots();
        } catch (const std::exception & e) {
            SRV_ERR("process_tts_slots() failed: %s\n", e.what());
            abort_all_slots("process_tts_slots() failed: " + std::string(e.what()));
        }

        // so do the realtime conversations
        try {
            process_realtime_slots();
        } catch (const std::exception & e) {
            SRV_ERR("process_realtime_slots() failed: %s\n", e.what());
            abort_all_slots("process_realtime_slots() failed: " + std::string(e.what()));
        }

        GGML_ASSERT(batch.slot_batched || batch.size() == 0);

        if (batch.slot_batched) {
            auto & slot_batched      = batch.slot_batched;
            auto & alora_scale       = batch.alora_scale;
            auto & alora_disabled_id = batch.alora_disabled_id;

            // TODO @ngxson : alora handling is too messy, need to refactor it to be more clear and maintainable
            // apply lora, only need to do it once per batch
            common_set_adapter_lora(ctx_tgt, slot_batched->lora);

            // if the lora is temporarily disabled for an alora, re-enable it
            // for next time
            if (alora_scale > 0.0f) {
                SRV_DBG("re-enabling alora with scale %f\n", alora_scale);
                slot_batched->lora[alora_disabled_id].scale = alora_scale;
            }

            llama_set_embeddings(ctx_tgt, slot_batched->need_embd());
        }

        int32_t off_next = 0;
        int32_t n_batch = llama_n_batch(ctx_tgt);
        for (int32_t off = 0; off < batch.size(); off = off_next) {
            const int32_t n_tokens = std::min(n_batch, batch.size() - off);
            const int64_t t_mon    = llama_monitor_now_us();
            try {
                scoped_timer t(t_decode, n_decode);
                // TODO @ngxson : maybe handle n_batch == 1 here instead of inside decode()

                batch.render(off, n_tokens);
                if (prefill_pass.t_start_us < 0) {
                    prefill_gap_t0 = -1; // a decode that is not a planned pass: the next pass has no gap
                }
                const decode_status status = decode(n_batch, off);
#ifdef DEBUG_TIMINGS
                llama_synchronize(ctx_tgt);
#endif

                if (status == DECODE_OK) {
                    // move the head of the batch forward with the number of tokens we just processed
                    off_next = off + n_tokens;

                    // on successful decode, restore the original batch size
                    n_batch = llama_n_batch(ctx_tgt);

                    if (off_next >= batch.size()) {
                        prefill_pass_done(true);
                    }
                } else if (status == DECODE_ABORTED) {
                    prefill_pass_done(false);
                    break;
                } else {
                    // try again with the updated n_batch
                    prefill_pass_done(false);
                    continue;
                }
            } catch (const std::exception & e) {
                prefill_pass_done(false);
                SRV_ERR("decode() failed: %s\n", e.what());
                abort_all_slots("decode() failed: " + std::string(e.what()));
                break; // stop any further processing
            }

            try {
                scoped_timer t(t_post_decode, n_post_decode);
                post_decode(n_tokens, off);
            } catch (const std::exception & e) {
                SRV_ERR("post_decode() failed: %s\n", e.what());
                abort_all_slots("post_decode() failed: " + std::string(e.what()));
                break; // stop any further processing
            }

            monitor_slots(t_mon, off, n_tokens);
        }
    }

    void prefill_timing_init() {
        {
            std::lock_guard<std::mutex> lock(prefill_timing_mutex);
            prefill_timing.residual_rows = (int32_t) llama_prefill_experts_min(ctx_tgt);
        }
        const std::string & st = params_base.prefill_timing_state;
        if (st == "none" || (st.empty() && params_base.model.path.empty())) {
            return;
        }
        prefill_timing_path = st.empty() ? params_base.model.path + ".prefill-timing" : st;
        std::lock_guard<std::mutex> lock(prefill_timing_mutex);
        if (prefill_timing.load(prefill_timing_path)) {
            SRV_INF("prompt pass times restored from %s: %s\n", prefill_timing_path.c_str(), prefill_timing.describe(moe_hot_mib()).c_str());
        } else {
            SRV_INF("no saved prompt pass times in %s\n", prefill_timing_path.c_str());
        }
    }

    // the prompts are done: the pass times they added are saved
    void prefill_timing_save() {
#ifdef LLAMA_PLAYGROUND
        return;
#endif
        if (prefill_timing_path.empty() || !prefill_timing.dirty) {
            return;
        }
        if (!prefill_timing.save(prefill_timing_path)) {
            SRV_WRN("cannot save the prompt pass times to %s\n", prefill_timing_path.c_str());
            prefill_timing.dirty = false; // warned once per batch of prompts
        }
    }

    // for the monitor (any thread): the samples of each kind with its fit, the reservations and R
    std::string prefill_timing_json() {
        std::lock_guard<std::mutex> lock(prefill_timing_mutex);
        json kinds = json::array();
        for (int k = 0; k < SERVER_PREFILL_PASS_KINDS; ++k) {
            const auto kind = (server_prefill_pass_kind) k;
            // DEC: the curve without a tier. with one of m MiB (up to tier_max) it is that x (1 - tier_saves x m)
            const server_prefill_fit f = prefill_timing.fit(kind, 0);
            json knots = json::array();
            for (const auto & kt : f.cost.knots) {
                knots.push_back(json::array({ kt[0], kt[1] }));
            }
            json samples = json::array(); // rows, us without the part for the length of the prompts (as the curves), the tier (MiB), expert tensors uploaded ahead, that length, us, the wait for weights (0: they were in place)
            bool any_ahead = false;
            for (const auto & pass : prefill_timing.passes[k]) {
                const auto sm = prefill_timing.without_cells(pass);
                samples.push_back(json::array({ sm.rows, sm.us, sm.tier_mib, sm.ahead, sm.cells, pass.us, sm.ring_us }));
                any_ahead = any_ahead || sm.ahead > 0;
            }
            // STREAM with uploads ahead: a curve for each number of tensors that has passes (n, line, knots, ready)
            json ahead = json::array();
            for (int n = 0; any_ahead && n < 3; ++n) {
                const server_prefill_fit fa = prefill_timing.fit_ahead(n);
                if (fa.cost.at(1) <= 0 && fa.cost.at(1024) <= 0) {
                    continue; // no passes
                }
                json kn = json::array();
                for (const auto & kt : fa.cost.knots) {
                    kn.push_back(json::array({ kt[0], kt[1] }));
                }
                ahead.push_back({ { "n", n }, { "fixed_us", fa.cost.fixed_us }, { "row_us", fa.cost.row_us }, { "knots", kn }, { "ready", fa.ready } });
            }
            kinds.push_back({
                { "name",     server_prefill_pass_kind_name(kind) },
                { "fixed_us", f.cost.fixed_us },
                { "row_us",   f.cost.row_us },
                { "knots",    knots },
                { "ready",    f.ready },
                { "samples",  samples },
                { "ahead",    ahead },
            });
        }
        // a plan: its estimate, reservations and steps (type, kind, rows, est us, decoder us, prompts)
        const auto slots_json = [](const std::vector<std::array<int32_t, 2>> & sl) {
            json a = json::array();
            for (const auto & x : sl) {
                a.push_back(json::array({ x[0], x[1] }));
            }
            return a;
        };
        const auto plan_json = [&](const std::vector<server_prefill_step> & steps, const server_prefill_cost & cost) {
            json js = json::array();
            for (const auto & st : steps) {
                std::vector<std::array<int32_t, 2>> sl;
                for (size_t j = 0; j < st.slot_idxs.size(); ++j) {
                    sl.push_back({ st.slot_idxs[j], j < st.n_tokens_per.size() ? st.n_tokens_per[j] : 0 });
                }
                js.push_back(json::array({ st.type, st.kind, st.rows, st.est_us, st.dec_us, slots_json(sl) }));
            }
            return json { { "est_us", cost.est_us }, { "n_res", cost.n_reservations }, { "steps", js } };
        };
        json runs = json::array();
        const int64_t now = ggml_time_us();
        for (auto it = prefill_runs.rbegin(); it != prefill_runs.rend(); ++it) {
            const bool open = prefill_run_open && it == prefill_runs.rbegin();
            std::vector<server_prefill_step> left;
            server_prefill_cost left_cost;
            if (open) {
                left = prefill_left.steps;
                for (auto & st : left) {
                    for (auto & idx : st.slot_idxs) {
                        idx = it->prompt_of(idx);
                    }
                    left_cost.est_us += st.est_us + st.dec_us;
                }
            }
            json prompts = json::array();
            for (const auto & pr : it->prompts) {
                prompts.push_back(json::array({ pr[0], pr[1], pr[2], pr[3], pr[4], pr[5] }));
            }
            json passes = json::array();
            for (const auto & ps : it->passes) {
                json a = json::array();
                for (int64_t v : ps.v) {
                    a.push_back(v);
                }
                a.push_back(slots_json(ps.rows));
                passes.push_back(a);
            }
            runs.push_back({
                { "id",      it->t_start_us },
                { "age_us",  now - it->t_start_us },
                { "open",    open },
                { "priced",  it->priced },
                { "gap_us",  it->gap_us },
                { "n_first", it->n_first },
                { "prompts", prompts },
                { "plan",    plan_json(it->plan.steps, it->plan.cost) },
                { "greedy",  plan_json(it->plan.greedy_steps, it->plan.greedy_cost) },
                { "passes",  passes },
                // the steps of the plan in force that are not done, the first one runs since so many us
                { "left",    plan_json(left, left_cost) },
                { "left_us", left.empty() ? 0 : now - prefill_left.t_step_us },
            });
        }
        return json {
            { "kinds",      kinds },
            { "reserves",   prefill_timing.reserves_us },
            { "reserve_us", prefill_timing.reserve_us() },
            { "dec_factor", prefill_timing.dec_factor() },
            { "dec_n",      prefill_timing.decoders.size() },
            { "gaps",       prefill_timing.gaps_us },
            { "gap_us",     prefill_timing.gap_us() },
            { "cells_us",   prefill_timing.cells.us },
            { "ring_us",    prefill_timing.ring_us() },
            { "tier_mib",   prefill_tier_mib },
            { "tier_max",   prefill_timing.tier_max_mib() },
            { "residual_rows", prefill_timing.residual_rows },
            { "tier_saves", prefill_timing.tier_saves() },
            { "runs",       runs },
        }.dump();
    }

    // the decode of a planned prompt pass is over: its time is a sample of the kind it ran as (ok = it ran in one decode)
    void prefill_pass_done(bool ok) {
        const auto & p = prefill_pass;
        if (p.t_start_us < 0) {
            return;
        }
        if (ok) {
            llama_synchronize(ctx_tgt);
            const int64_t us    = ggml_time_us() - p.t_start_us;
            const int64_t res_us = reserve_us_all() - p.res_us0;
            const auto    ring_us = ring_us_new();
            const int64_t own_us = us - res_us - ring_us[0] - ring_us[1];
            const bool    cold   = prefill_ram_cold;
            const bool    sample = !p.ced_end && p.one_ubatch && (!p.media || mtmd_mixed_causal) && !cold;
            if (p.gap_us >= 0 && !cold) {
                // what the pass took beyond its decode: the gap before it and the reservations inside it (any pass, a
                // CED end or media one too: the plan adds G to each)
                std::lock_guard<std::mutex> lock(prefill_timing_mutex);
                prefill_timing.add_gap(p.gap_us + res_us);
            }
            prefill_gap_t0        = ggml_time_us();
            prefill_gap_priced_us = 0;
            if (sample) {
                const int32_t ahead = p.kind == SERVER_PREFILL_PASS_STREAM ? llama_prefill_ahead(ctx_tgt) : 0;
                {
                    std::lock_guard<std::mutex> lock(prefill_timing_mutex);
                    prefill_timing.add_pass(p.kind, p.rows, own_us, p.used_mib, ahead, p.cells, p.ring ? std::max<int64_t>(1, ring_us[0]) : 0);
                    prefill_tier_mib = p.tier_mib;
                }
                SRV_INF("prompt pass of %lld rows (%s%s%s%s, tier %lld MiB) took %.3f s (+ %.3f s reserving, %s before it): %s\n", (long long) p.rows,
                        server_prefill_pass_kind_name(p.kind), ahead > 0 ? string_format(" %d ahead", ahead).c_str() : "", p.media ? ", media" : "",
                        p.ring ? string_format(", ring: + %.3f s waiting for weights", ring_us[0]/1e6).c_str() : "", (long long) p.used_mib,
                        own_us/1e6, res_us/1e6, p.gap_us >= 0 ? string_format("%.3f s", p.gap_us/1e6).c_str() : "-",
                        prefill_timing.describe(moe_hot_mib()).c_str());
            }

            llama_monitor_event ev = {};
            ev.type   = LLAMA_MONITOR_EV_PASS;
            ev.kind   = (uint8_t) p.kind;
            ev.flags  = (uint16_t) (p.plan_kind | p.media << 3 | p.ced_end << 4 | !sample << 5 | cold << 6);
            ev.t_us   = p.t_start_us;
            ev.dur_us = us;
            ev.n[0]   = (int32_t) p.rows;
            ev.n[1]   = (int32_t) p.plan_rows;
            ev.n[2]   = p.tier_rows;
            ev.n[3]   = p.cpu_rows;
            ev.x[0]   = p.plan_us;
            ev.x[1]   = p.tier_mib;
            ev.x[2]   = p.reserve_us;
            llama_monitor_emit(ctx_tgt, &ev);
            if (prefill_run_open) {
                std::lock_guard<std::mutex> lock(prefill_timing_mutex);
                auto & run = prefill_runs.back();
                run.add_pass({ p.t_start_us - run.t_start_us, us, p.kind, p.plan_kind, p.rows, p.plan_rows, p.plan_us,
                               p.reserve_us, ev.flags, p.tier_rows, p.tier_mib, p.cpu_rows, p.plan_dec_us }, p.slots);
                for (const auto & r : run.passes.back().rows) {
                    run.prompts[r[0]][5] -= r[1];
                }
            }
        }
        if (ok && std::none_of(slots.begin(), slots.end(), [](const server_slot & slot) {
                return slot.state == SLOT_STATE_STARTED || slot.state == SLOT_STATE_PROCESSING_PROMPT; })) {
            // the last prompt: its time, not that of the first decode step
            llama_weight_ring_end(ctx_tgt);
            ring_us_new();
        }
        if (ok) {
            prefill_left_step_done();
        } else {
            prefill_gap_t0 = -1;
        }
        prefill_pass.t_start_us = -1;
    }

    // the monitor: a part of each slot in the sub-batch [off, off + n_tokens)
    void monitor_slots(int64_t t_start, int32_t off, int32_t n_tokens) {
        std::vector<int32_t> n_slot(slots.size(), 0);
        std::vector<int32_t> n_replay(slots.size(), 0);
        std::vector<bool>    prompt(slots.size(), false);
        for (int32_t i = off; i < off + n_tokens; ++i) {
            const auto & tok = batch.tokens[i];
            if (tok.id_slot >= 0 && (size_t) tok.id_slot < slots.size()) {
                n_slot[tok.id_slot]++;
                if (tok.is_swa_replay) {
                    n_replay[tok.id_slot]++;
                }
                prompt[tok.id_slot] = prompt[tok.id_slot] || tok.is_prompt;
            }
        }
        for (const auto & slot : slots) {
            if (n_slot[slot.id] == 0) {
                continue;
            }
            llama_monitor_event ev = {};
            ev.type   = LLAMA_MONITOR_EV_SLOT;
            ev.kind   = prompt[slot.id] ? 0 : 1;
            ev.flags  = (uint16_t) slot.id;
            ev.t_us   = t_start;
            ev.dur_us = llama_monitor_now_us() - t_start;
            ev.n[0]   = n_slot[slot.id];
            // a slot whose task ended in post_decode is released by now: its task and stats moved aside
            const server_task * task = slot.task ? slot.task.get() : slot.task_prev.get();
            const auto & st   = slot.task ? slot.stats : slot.stats_done;
            ev.n[1]   = prompt[slot.id] ? (int32_t) slot.prompt.n_tokens() : (int32_t) st.n_gen;
            ev.n[2]   = prompt[slot.id] && task ? (int32_t) task->n_tokens() : 0;
            ev.n[3]   = prompt[slot.id] ? (int32_t) st.n_prompt_cached : 0;
            ev.x[0]   = prompt[slot.id] ? (int64_t) n_replay[slot.id] : 0;
            llama_monitor_emit(ctx_tgt, &ev);
        }
    }

    // realtime conversations (SERVER_TASK_TYPE_REALTIME) drive their own decode loop, see server_realtime_slot
    void process_realtime_slots() {
        iterate(slots, [&](server_slot & slot) {
            if (!slot.is_processing() || !slot.rt) {
                return;
            }
            if (!slot.rt->update()) {
                send_error(slot, slot.rt->error, slot.rt->error_type);
                slot.release();
                return;
            }
            slot.audio_wait = slot.rt->is_idle();
        });
    }

    void process_tts_slots() {
        iterate(slots, [&](server_slot & slot) {
            if (!slot.is_processing() || slot.task->type != SERVER_TASK_TYPE_TTS) {
                return;
            }

            llama_set_embeddings(ctx_tgt, true);

            if (slot.state == SLOT_STATE_PROCESSING_PROMPT) {
                const int32_t ret = slot.tts.ctx.step_prompt(llama_n_batch(ctx_tgt));
                if (ret < 0) {
                    send_error(slot, "TTS prompt processing failed", ERROR_TYPE_SERVER);
                    slot.release();
                } else if (ret == 0) {
                    // done prompt, do sample and save h_state_prompt
                    slot.tts.sampled = common_sampler_sample(slot.smpl.get(), ctx_tgt, -1);
                    common_sampler_accept(slot.smpl.get(), slot.tts.sampled, true);
                    const float * h_embd = llama_get_embeddings_ith(ctx_tgt, -1);
                    slot.tts.h_state_prompt.assign(h_embd, h_embd + llama_model_n_embd(model_tgt));
                    slot.tts.h_state = slot.tts.h_state_prompt.data();
                    slot.state = SLOT_STATE_GENERATING;
                }
                return;
            }

            const int32_t n_predict = slot.tts.ctx.max_frames(slot.n_predict_max);
            if (slot.tts.stop || slot.tts.n_decoded >= n_predict) {
                int32_t      sample_rate = 0;
                const char * data        = nullptr;
                size_t       data_len    = 0;
                // generation truly ends here: force out any sub-window remainder still buffered
                if (slot.tts.ctx.flush() != 0 || slot.tts.ctx.get_output(&sample_rate, &data, &data_len) != 0) {
                    send_error(slot, "failed to finalize TTS output", ERROR_TYPE_SERVER);
                } else {
                    send_tts_result(slot, sample_rate, data, data_len, true);
                }
                slot.release();
                return;
            }

            const float * h_state_next = nullptr;
            bool          stop         = false;
            if (slot.tts.ctx.step_gen(slot.tts.sampled, slot.tts.h_state, &h_state_next, &stop) != 0) {
                send_error(slot, "TTS generation failed", ERROR_TYPE_SERVER);
                slot.release();
                return;
            }
            if (h_state_next == nullptr) {
                // end-of-speech without a new frame (e.g. pocket-tts eos head)
                slot.tts.stop = true;
                return;
            }
            slot.tts.h_state = h_state_next;
            slot.tts.n_decoded++;
            slot.tts.stop = stop;

            if (!stop) {
                slot.tts.sampled = common_sampler_sample(slot.smpl.get(), ctx_tgt, -1);
                common_sampler_accept(slot.smpl.get(), slot.tts.sampled, true);
            }

            if (slot.task->params.stream) {
                int32_t      sample_rate = 0;
                const char * data        = nullptr;
                size_t       data_len    = 0;
                if (slot.tts.ctx.get_output(&sample_rate, &data, &data_len) != 0) {
                    send_error(slot, "TTS streaming output failed", ERROR_TYPE_SERVER);
                    slot.release();
                } else if (data_len > 0) {
                    send_tts_result(slot, sample_rate, data, data_len, false);
                }
            }
        });
    }

    struct pending_swa_replay_req {
        server_slot * slot       = nullptr;
        llama_pos     target_pos = -1;
        int32_t       idx_start  = 0;
        int32_t       n_target   = 0;
    };

    // Phase 0: prepare a newly started prompt slot (prefix reuse, disk/ckpt match, target SWA rollback
    // range, streaming headers) before the media are encoded and the batch is planned.
    bool prepare_started_slot(
            server_slot & slot,
            int32_t n_batch_hint,
            int32_t n_ubatch_hint,
            std::vector<pending_swa_replay_req> & pending_replays) {
        const auto & input_tokens = slot.task->tokens;

        slot.stats.update_prompt_start();
        slot.state = SLOT_STATE_PROCESSING_PROMPT;

        SLT_TRC(slot, "new prompt, n_ctx_slot = %d, n_keep = %d, task.n_tokens = %d\n",
                slot.n_ctx, slot.task->params.n_keep, slot.task->n_tokens());

        int n_past = 0;
        bool has_pending_replay = false;

        if (input_tokens.empty()) {
            SLT_WRN(slot, "%s", "empty prompt - releasing slot\n");
            slot.print_timings();
            send_final_response(slot);
            slot.release();
            return false;
        }

        if (slot.task->need_logits() && !llama_get_memory(ctx_tgt) && slot.task->type != SERVER_TASK_TYPE_DECISION) {
            send_error(slot, "the current context does not support logits computation. skipping", ERROR_TYPE_SERVER);
            slot.release();
            return false;
        }

        if (!slot.can_split()) {
            if (slot.task->n_tokens() > n_ubatch_hint) {
                send_error(slot,
                           string_format(
                               "input (%d tokens) is too large to process. increase the physical batch "
                               "size (current batch size: %d)",
                               slot.task->n_tokens(), n_ubatch_hint),
                           ERROR_TYPE_INVALID_REQUEST);
                slot.release();
                return false;
            }

            if (slot.task->n_tokens() > slot.n_ctx) {
                send_error(
                    slot,
                    string_format(
                        "input (%d tokens) is larger than the max context size (%d tokens). skipping",
                        slot.task->n_tokens(), slot.n_ctx),
                    ERROR_TYPE_EXCEED_CONTEXT_SIZE);
                slot.release();
                return false;
            }
        } else {
            if (slot.task->n_tokens() >= slot.n_ctx) {
                send_error(slot,
                           string_format("request (%d tokens) exceeds the available context size (%d "
                                         "tokens), try increasing it",
                                         slot.task->n_tokens(), slot.n_ctx),
                           ERROR_TYPE_EXCEED_CONTEXT_SIZE);
                slot.release();
                return false;
            }

            const int32_t n_decision_first = slot.task->type == SERVER_TASK_TYPE_DECISION ? slot.task->decision.pos_first() : -1;
            if (n_decision_first >= 0 && slot.task->n_tokens() - n_decision_first > n_batch_hint) {
                send_error(slot,
                           string_format("the question and its options (%d tokens) are too large to process. "
                                         "increase the batch size (current batch size: %d)",
                                         slot.task->n_tokens() - n_decision_first, n_batch_hint),
                           ERROR_TYPE_INVALID_REQUEST);
                slot.release();
                return false;
            }

            // an encoder-decoder model processes the prompt again, so its media chunks go to the encoder again
            if (slot.task->params.cache_prompt && !slot.task->is_stateless() && !is_enc_dec) {
                n_past = slot.prompt.tokens.get_common_prefix(input_tokens);

                if (slot.task->n_tokens_shared > 0) {
                    n_past = std::min(n_past, slot.task->n_tokens_shared);
                }

                if (n_decision_first >= 0) {
                    n_past = std::min(n_past, n_decision_first);
                }

                if (slot.alora_invocation_start > 0) {
                    SLT_DBG(slot, "only caching to alora invocation start (n_past = %d, alora_invocation_start = %d)\n", n_past, slot.alora_invocation_start);
                    n_past = std::min(n_past, slot.alora_invocation_start - 1);
                }

                const auto n_cache_reuse = slot.task->params.n_cache_reuse;
                // a shared cell cannot be shifted, it would move for the other slot too
                const bool can_cache_reuse =
                    llama_memory_can_shift(llama_get_memory(ctx_tgt)) &&
                    !slot.prompt.tokens.has_mtmd &&
                    !slot.shares_cells;

                if (!can_cache_reuse && n_cache_reuse > 0) {
                    SLT_WRN(slot, "cache reuse is not supported%s - ignoring n_cache_reuse = %d\n",
                            slot.shares_cells ? " for a prompt shared with another slot" : "", n_cache_reuse);
                }

                if (can_cache_reuse && n_cache_reuse > 0) {
                    GGML_ASSERT(!slot.prompt.tokens.has_mtmd);

                    size_t head_c = n_past;
                    size_t head_p = n_past;

                    if (mctx) {
                        GGML_ABORT("not supported by multimodal");
                    }

                    SLT_DBG(slot, "trying to reuse chunks with size > %d, n_past = %d\n", n_cache_reuse, n_past);

                    while (head_c < slot.prompt.tokens.size() &&
                           head_p < input_tokens.size()) {
                        size_t n_match = 0;
                        while (head_c + n_match < slot.prompt.tokens.size() &&
                               head_p + n_match < input_tokens.size()       &&
                               slot.prompt.tokens[head_c + n_match] == input_tokens[head_p + n_match]) {
                            n_match++;
                        }

                        if (n_match >= (size_t) n_cache_reuse) {
                            SLT_TRC(slot, "reusing chunk with size %zu, shifting KV cache [%zu, %zu) -> [%zu, %zu)\n", n_match, head_c, head_c + n_match, head_p, head_p + n_match);
                            const int64_t kv_shift = (int64_t) head_p - (int64_t) head_c;
                            slot.mem.seq_rm (slot.id, head_p, head_c);
                            slot.mem.seq_add(slot.id, head_c, head_c + n_match, kv_shift);
                            for (size_t i = 0; i < n_match; i++) {
                                slot.prompt.tokens.set_token(head_p + i, slot.prompt.tokens[head_c + i]);
                                n_past++;
                            }
                            head_c += n_match;
                            head_p += n_match;
                        } else {
                            head_c += 1;
                        }
                    }

                    SLT_DBG(slot, "after context reuse, new n_past = %d\n", n_past);
                }
            } else {
                n_past = 0;
            }

            llama_pos pos_next = slot.prompt.tokens.pos_next(n_past);
            const int n_prefix = n_past;
            const bool has_new_tokens = (n_past < slot.task->n_tokens());

            if (n_past > 0 && n_past <= slot.prompt.n_tokens()) {
                const auto pos_min = llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.id);
                if (pos_min == -1) {
                    SLT_ERR(slot, "n_past = %d, slot.prompt.tokens.size() = %d, seq_id = %d, pos_min = %d\n", n_past, (int) slot.prompt.tokens.size(), slot.id, pos_min);
                    GGML_ABORT("pos_min == -1, but n_past > 0 - should not happen: https://github.com/ggml-org/llama.cpp/pull/13833#discussion_r2116181237");
                }

                if (slots_debug) {
                    const int np0 = std::max<int>(n_past - slots_n_diff, 0);
                    const int np1 = std::min<int>(n_past + slots_n_diff + 2, std::min(slot.prompt.tokens.size(), slot.task->tokens.size()));
                    std::stringstream ss0, ss1, st0, st1;
                    ss0 << "old: ... ";
                    ss1 << "new: ... ";
                    for (int i = np0; i < np1; i++) {
                        if (i == n_past) {
                            ss0 << " | ";
                            ss1 << " | ";
                        }
                        {
                            const auto token = slot.prompt.tokens[i];
                            const auto piece = token != LLAMA_TOKEN_NULL ? common_token_to_piece(ctx_tgt, token) : "[mtmd]";
                            ss0 << piece;
                            st0 << std::setw(8) << token;
                        }
                        {
                            const auto token = slot.task->tokens[i];
                            const auto piece = token != LLAMA_TOKEN_NULL ? common_token_to_piece(ctx_tgt, token) : "[mtmd]";
                            ss1 << piece;
                            st1 << std::setw(8) << token;
                        }
                    }
                    SLT_WRN(slot, "%s\n", ss0.str().c_str());
                    SLT_WRN(slot, "%s\n", ss1.str().c_str());
                    SLT_WRN(slot, "%s\n", st0.str().c_str());
                    SLT_WRN(slot, "%s\n", st1.str().c_str());
                }

                auto reuse = slot.prompt.get_reuse(n_past, has_new_tokens, n_swa_reuse, pos_min);

                if (const uint32_t swa_win = llama_dsv4_swa_rollback_window(ctx_tgt); swa_win > 0) {
                    int32_t n_target = has_new_tokens ? n_past : (n_past > 0 ? n_past - 1 : 0);
                    const int32_t first_user_pos = system_tokens(slot.task->params.message_spans);
                    if (params_base.n_ctx_checkpoints > 0 && slot.task->type == SERVER_TASK_TYPE_COMPLETION &&
                            first_user_pos > 0 && n_target > first_user_pos &&
                            (int64_t) n_target - first_user_pos <= (int64_t) swa_win &&
                            std::none_of(slot.prompt.checkpoints.begin(), slot.prompt.checkpoints.end(),
                                [&](const auto & ckpt) { return ckpt->n_tokens == first_user_pos; })) {
                        n_target = first_user_pos;
                    }
                    if (n_target > 0 && n_target < (int32_t) input_tokens.size() && input_tokens[n_target] == LLAMA_TOKEN_NULL) {
                        const auto [c_ptr, c_start] = input_tokens.find_chunk_start(n_target);
                        if (c_ptr) {
                            n_target = (int32_t) c_start;
                        }
                    }

                    if (n_target > 0 && (reuse.ckpt || reuse.n_past < n_target)) {
                        const llama_pos target_pos_next = slot.prompt.tokens.pos_next(n_target);
                        if (reuse.ckpt && reuse.n_past >= n_target) {
                            // keep checkpoint reuse: nothing to replay
                        } else if (target_pos_next > 0 && llama_memory_seq_rm(llama_get_memory(ctx_tgt), slot.id, target_pos_next, -1)) {
                            // the live state rolls back in O(1) (a regenerate: the reply and the last prompt token), before
                            // a checkpoint that replays the tokens after it
                            if (ctx_dft != nullptr && !llama_memory_seq_rm(llama_get_memory(ctx_dft), slot.id, target_pos_next, -1)) {
                                llama_memory_seq_rm(llama_get_memory(ctx_dft), slot.id, -1, -1);
                            }
                            reuse.ckpt     = nullptr;
                            reuse.n_past   = n_target;
                            reuse.pos_next = target_pos_next;
                            SLT_TRC(slot, "O(1) rs_max rollback to n_past = %d (pos_next = %d)\n", n_target, target_pos_next);
                        } else if (reuse.ckpt && (int64_t) n_target - reuse.n_past <= (int64_t) swa_win) {
                            // keep checkpoint reuse
                        } else {
                            if (target_pos_next > 0) {
                                const llama_pos target_pos = target_pos_next - 1;
                                const llama_pos p_start    = std::max<llama_pos>(0, target_pos - (llama_pos) swa_win + 1);
                                size_t idx_start = p_start > 0 ? input_tokens.size_up_to_pos(p_start) : 0;
                                if (idx_start > 0 && input_tokens.pos_next(idx_start) > p_start) {
                                    const auto [c_ptr, c_start] = input_tokens.find_chunk_start(idx_start - 1);
                                    idx_start = c_ptr ? c_start : idx_start - 1;
                                }
                                if (idx_start < (size_t) n_target && input_tokens[idx_start] == LLAMA_TOKEN_NULL) {
                                    const auto [c_ptr, c_start] = input_tokens.find_chunk_start(idx_start);
                                    if (c_ptr) {
                                        idx_start = c_start;
                                    }
                                }

                                bool can_swa_replay = (idx_start > (size_t) reuse.n_past &&
                                        idx_start < (size_t) n_target &&
                                        input_tokens.pos_next(idx_start) <= p_start);
                                if (can_swa_replay && input_tokens.has_mtmd) {
                                    if (mctx == nullptr || mtmd_decode_use_mrope(mctx)) {
                                        can_swa_replay = false;
                                    } else {
                                        for (size_t idx = idx_start; idx < (size_t) n_target; ) {
                                            if (input_tokens[idx] != LLAMA_TOKEN_NULL) {
                                                ++idx;
                                                continue;
                                            }
                                            const auto [c_ptr, c_start] = input_tokens.find_chunk_start(idx);
                                            if (!c_ptr || c_start != idx) {
                                                can_swa_replay = false;
                                                break;
                                            }
                                            const auto *    chunk = c_ptr->get();
                                            const size_t    n_tok = mtmd_input_chunk_get_n_tokens(chunk);
                                            const llama_pos n_pos = mtmd_input_chunk_get_n_pos(chunk);
                                            if (mtmd_decode_use_non_causal(mctx, chunk) ||
                                                    n_pos != (llama_pos) n_tok ||
                                                    idx + n_tok > (size_t) n_target) {
                                                can_swa_replay = false;
                                                break;
                                            }
                                            idx += n_tok;
                                        }
                                    }
                                }

                                if (can_swa_replay) {
                                    has_pending_replay = true;
                                    pending_replays.push_back({ &slot, target_pos, (int32_t) idx_start, n_target });
                                    reuse.ckpt     = nullptr;
                                    reuse.n_past   = n_target;
                                    reuse.pos_next = target_pos_next;
                                }
                            }
                        }
                    }
                }

                if (reuse.ckpt) {
                    const auto & cur = *reuse.ckpt;
                    const int64_t t_rest_us = llama_monitor_now_us();
                    common_prompt_checkpoint tmp;
                    const auto * data = ckpt_read(slot, cur, tmp);
                    if (data == nullptr) {
                        reuse = {};
                    } else if (!ckpt_load(slot, *data)) {
                        // as a saved chat that does not load: processing the prompt again would hide the bug
                        SLT_ERR(slot, "failed to restore the context checkpoint at %" PRId64 " tokens\n", cur.n_tokens);
                        send_error(slot, "Cannot restore a context checkpoint of the chat", ERROR_TYPE_SERVER);
                        slot.prompt_clear();
                        llama_kv_trim(ctx_tgt);
                        slot.release();
                        return false;
                    } else {
                        monitor_state(slot.id, 1, t_rest_us, (int32_t) cur.n_tokens, cur.size());
                        SLT_TRC(slot, "restored context checkpoint (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", n_past = %d, size = %.3f MiB)\n",
                                cur.pos_min, cur.pos_max, cur.n_tokens, reuse.n_past, (float) cur.size() / 1024 / 1024);
                    }
                }

                if (reuse.n_past == 0 && !reuse.ckpt) {
                    SLT_TRC(slot, "forcing full prompt re-processing due to lack of cache data (likely due to SWA or hybrid/recurrent memory, see %s)\n",
                            "https://github.com/ggml-org/llama.cpp/pull/13194#issuecomment-2868343055");
                }

                pos_next = reuse.pos_next;
                n_past   = reuse.n_past;
            }

            {
                for (auto it = slot.prompt.checkpoints.begin(); it != slot.prompt.checkpoints.end();) {
                    const auto & cur = **it;
                    if (cur.pos_max > pos_next || cur.n_tokens > n_prefix) {
                        SLT_TRC(slot, "erased invalidated context checkpoint (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", n_swa = %d, pos_next = %d, size = %.3f MiB)\n",
                                cur.pos_min, cur.pos_max, cur.n_tokens, n_swa, pos_next, (float) cur.size() / 1024 / 1024);
                        it = slot.prompt.checkpoints.erase(it);
                    } else {
                        ++it;
                    }
                }
            }
        }

        // [TAG_PROMPT_LOGITS]
        if (n_past == slot.task->n_tokens() && n_past > 0) {
            if (has_pending_replay && !pending_replays.empty() && pending_replays.back().slot == &slot) {
                pending_replays.pop_back();
                has_pending_replay = false;
            }
            SLT_WRN(slot, "need to evaluate at least 1 token for each active slot (n_past = %d, task.n_tokens() = %d)\n", n_past, slot.task->n_tokens());
            n_past--;
            SLT_WRN(slot, "n_past was set to %d\n", n_past);
        }

        if (n_past < slot.task->n_kv_append) {
            if (has_pending_replay && !pending_replays.empty() && pending_replays.back().slot == &slot) {
                pending_replays.pop_back();
            }
            SLT_WRN(slot, "kv_append: %d of the %d tokens of the slot state can be reused\n", n_past, slot.task->n_kv_append);
            send_error(slot, "kv_append: the slot state of this handle is gone", ERROR_TYPE_INVALID_REQUEST);
            slot.prompt_clear();
            slot.release();
            return false;
        }

        slot.stats.n_prompt_cached    = n_past;
        slot.stats.n_prompt_processed = 0;
        metrics.add_prompt_cached(n_past);

        slot.prompt.tokens.keep_first(n_past);
        slot.n_tokens_input = input_tokens.size();

        if (params_base.ubatch_auto && !has_pending_replay) {
            slot.mem.seq_rm(slot.id, slot.prompt.tokens.pos_next(), -1);
        }

        SLT_INF(slot, "new prompt: %d tokens, %d cached, %d to process in batches of up to %d tokens (n_ubatch = %d)\n",
                slot.task->n_tokens(), slot.prompt.n_tokens(), slot.task->n_tokens() - slot.prompt.n_tokens(), n_batch_hint, n_ubatch_hint);

        if (slot.task->params.stream) {
            if (slot.task->params.return_progress) {
                send_partial_response(slot, {}, true);
            } else {
                send_partial_response(slot, {}, false, true);
            }
        }
        return true;
    }

    // Arm fused/multi-stream SWA rollback state, before the media are encoded (from the first replay token on).
    void finalize_pending_swa_replays(std::vector<pending_swa_replay_req> & reqs) {
        for (const auto & req : reqs) {
            server_slot & slot = *req.slot;
            if (!slot.is_processing()) {
                continue;
            }
            llama_pos replay_start = -1;
            const int32_t rc = llama_dsv4_swa_rollback_prepare(ctx_tgt, slot.id, req.target_pos, &replay_start);
            if (rc == 0) {
                if (ctx_dft) {
                    llama_memory_seq_rm(llama_get_memory(ctx_dft), slot.id, -1, -1);
                }
                if (replay_start <= req.target_pos) {
                    slot.swa_replay_idx = req.idx_start;
                    slot.swa_replay_end = req.n_target;
                    SLT_INF(slot, "prepared fused SWA rollback to n_past = %d (pos = %d, replay tokens [%d..%d))\n",
                            req.n_target, req.target_pos, req.idx_start, req.n_target);
                } else {
                    SLT_INF(slot, "prepared SWA rollback to n_past = %d (pos = %d, 0 replay tokens)\n",
                            req.n_target, req.target_pos);
                }
            } else {
                SLT_ERR(slot, "SWA rollback prepare failed (rc = %d)\n", rc);
                send_error(slot, "Cannot roll the state of the chat back", ERROR_TYPE_SERVER);
                slot.prompt_clear();
                llama_kv_trim(ctx_tgt);
                slot.release();
            }
        }
        reqs.clear();
    }

    // Feed up to budget tokens (or all if budget < 0) of pending SWA replay for slot into batch.
    // Returns false if a media encode error released the slot.
    bool feed_swa_replay_tokens(server_slot & slot, int32_t & budget) {
        const auto & input_tokens = slot.task->tokens;
        const size_t n_embd_inp = llama_model_n_embd_inp(model_tgt);
        while (slot.has_swa_replay() && budget > 0) {
            const size_t idx = (size_t) slot.swa_replay_idx;
            if (input_tokens[idx] != LLAMA_TOKEN_NULL) {
                const llama_pos rp = input_tokens.pos_next(idx);
                if (!batch.add(slot.id, input_tokens[idx], rp, false, true, /*is_swa_replay=*/true)) {
                    break;
                }
                slot.swa_replay_idx++;
                budget--;
                continue;
            }
            const auto & chunk = input_tokens.find_chunk(idx);
            const int32_t n_tok = (int32_t) mtmd_input_chunk_get_n_tokens(chunk.get());
            if (n_tok > budget) {
                break;
            }
            auto embd = resolve_mtmd_embd(slot, idx);
            if (!embd) {
                return false;
            }
            llama_pos cur_pos = input_tokens.pos_next(idx);
            for (int32_t k = 0; k < n_tok; ++k) {
                const llama_pos pos_arr[GGML_MROPE_SECTIONS] = { cur_pos++, 0, 0, 0 };
                if (!batch.add_embd(slot.id, embd->data.data() + (size_t) k * n_embd_inp, pos_arr, false, true, /*is_swa_replay=*/true)) {
                    return false;
                }
            }
            slot.media_embds.erase(chunk.get());
            slot.swa_replay_idx += n_tok;
            budget -= n_tok;
        }
        return true;
    }

    // Optimal prefill planner step execution (the models of planned_prefill()).
    // Returns true when handled (caller ends pre_decode for this step), false to use generic path.
    bool add_planned_prefill_step(const std::vector<server_slot *> & prompting_in) {
        if (prompting_in.empty() || !planned_prefill()) {
            return false;
        }
        for (const auto * s : prompting_in) {
            if (!s->task || s->state != SLOT_STATE_PROCESSING_PROMPT ||
                    s->task->type != SERVER_TASK_TYPE_COMPLETION ||
                    s->task->is_parent() || s->task->is_child() ||
                    s->task->n_tokens_shared > 0 || lora_all_alora(s->lora) ||
                    !s->can_batch_with(*prompting_in[0])) {
                return false;
            }
        }

        const server_prefill_model model = prefill_model();
        const int32_t n_batch_max = llama_n_batch(ctx_tgt);
        const bool rs_ckpt = params_base.n_ctx_checkpoints > 0 && rs_free_checkpoints();

        bool flushed   = false; // the idle slots gave their memory back
        bool replanned = false; // for less memory than the plan before it counted on
        // the memory does not take more cells of a prompt: it ends with an error and gives its cells back, the others go on
        const auto give_up = [&](server_slot & slot) {
            SLT_ERR(slot, "the device memory does not take more cells of this prompt (%d of %d tokens done)\n", slot.prompt.n_tokens(), slot.task->n_tokens());
            send_error(slot, "The prompt does not fit in the device memory beside the other conversations.", ERROR_TYPE_SERVER);
            slot.release();
            flush_idle_slots();
        };
        for (int iter = 0; iter < 16; ++iter) {
            std::vector<server_slot *> active;
            for (auto * s : prompting_in) {
                if (s->is_processing() && s->state == SLOT_STATE_PROCESSING_PROMPT && s->task &&
                        (s->has_swa_replay() || s->prompt.n_tokens() < s->task->n_tokens())) {
                    active.push_back(s);
                }
            }
            if (active.empty()) {
                return true;
            }

            server_prefill_plan_input pin;
            pin.n_batch_max  = n_batch_max;
            pin.model        = model;
            if (params_base.ubatch_auto) {
                uint32_t res_seqs = 0;
                pin.res_ubatch = (int32_t) llama_ubatch_reserved(ctx_tgt, &res_seqs);
                pin.res_seqs   = (int32_t) res_seqs;
            }
            const int K = (int) active.size();
            pin.slots.reserve(K);

            for (int i = 0; i < K; ++i) {
                server_slot & slot = *active[i];
                const auto & input_tokens = slot.task->tokens;
                const int32_t cached = slot.prompt.n_tokens();
                if (!slot.has_swa_replay()) {
                    // what the slot held beyond them: the plan counts the cells that are in use
                    slot.mem.seq_rm(slot.id, slot.prompt.tokens.pos_next(), -1);
                }
                const int32_t rp_beg = slot.swa_replay_idx;
                const int32_t rp_end = slot.swa_replay_end;
                const int32_t rp_len = slot.n_swa_replay_rem();
                const int32_t n_system = system_tokens(slot.task->params.message_spans);
                const bool ckpt_on = slot.task->n_kv_append == 0 && (model.two_parts ? params_base.n_ctx_checkpoints > 0 : rs_ckpt && slot.task->params.cache_prompt);
                const bool mix_mtmd = mtmd_mixed_causal && input_tokens.has_mtmd && !slot.need_embd();

                server_prefill_slot_desc d;
                d.slot_idx       = i;
                d.slot_id        = slot.id;
                d.cached_tokens   = cached;
                d.swa_replay_len  = rp_len;
                d.deferred_tokens = model.two_parts ? (int32_t) llama_dsv4_ced_deferred_tokens(ctx_tgt, slot.id) : 0;
                d.total_tokens    = slot.task->n_tokens();
                if (ckpt_on) {
                    const int32_t n_total = slot.task->n_tokens();
                    const auto made = [&](int32_t n) {
                        return std::any_of(slot.prompt.checkpoints.begin(), slot.prompt.checkpoints.end(), [&](const auto & ckpt) { return ckpt->n_tokens == n; });
                    };
                    // at the end of the system prompt, as the prompt passes it: past it (the oldest checkpoint is dropped first at
                    // --ctx-checkpoints) it cannot be made again
                    const int32_t n_sys = n_system > 0 && n_system < n_total && cached <= n_system && !made(n_system) ? n_system : 0;
                    if (n_sys > 0) {
                        d.ckpts.push_back(n_sys);
                    }
                    // and near the end of the prompt, where a regenerate resumes (the reply is too long to roll back). a model in two parts
                    // cuts before the last token: its second part runs and is checkpointed there, the last token runs as a decode step. a
                    // recurrent model cuts 4 tokens before the end, so that the prompt splits as it does with -np 1. the pass of these
                    // tokens makes its checkpoint
                    const int32_t n_end = model.two_parts ? n_total - 1 : ckpt_tail(input_tokens);
                    if (n_end > std::max(16, n_sys) && cached < n_end + (model.two_parts ? 1 : 0) && !made(n_end)) {
                        d.ckpts.push_back(n_end);
                    }
                }
                d.system_tokens   = std::min(n_system, d.total_tokens);
                d.can_split       = slot.can_split();
                d.has_media       = input_tokens.has_mtmd;

                // Collect media spans in work coordinates [0 .. rp_len + (total - cached)).
                if (input_tokens.has_mtmd) {
                    for (int32_t idx = rp_beg; idx < rp_end; ) {
                        if (input_tokens[idx] != LLAMA_TOKEN_NULL) {
                            ++idx;
                            continue;
                        }
                        const auto & chunk = input_tokens.find_chunk(idx);
                        const int32_t n_tok = (int32_t) mtmd_input_chunk_get_n_tokens(chunk.get());
                        d.media_spans.push_back({ idx - rp_beg, n_tok, true });
                        idx += n_tok;
                    }
                    for (int32_t idx = cached; idx < d.total_tokens; ) {
                        if (input_tokens[idx] != LLAMA_TOKEN_NULL) {
                            ++idx;
                            continue;
                        }
                        const auto & chunk = input_tokens.find_chunk(idx);
                        const int32_t n_tok = (int32_t) mtmd_input_chunk_get_n_tokens(chunk.get());
                        const bool is_mix = mix_mtmd && !mtmd_decode_use_non_causal(slot.mctx, chunk.get());
                        d.media_spans.push_back({ rp_len + (idx - cached), n_tok, is_mix });
                        idx += n_tok;
                    }
                }
                pin.slots.push_back(std::move(d));
            }

            pin.shared_prefix.assign(K, std::vector<int32_t>(K, 0));
            for (int i = 0; i < K; ++i) {
                if (pin.slots[i].swa_replay_len != 0 || !pin.slots[i].can_split) {
                    continue;
                }
                const auto & ti = active[i]->task->tokens;
                for (int j = i + 1; j < K; ++j) {
                    if (pin.slots[j].swa_replay_len != 0 || !pin.slots[j].can_split) {
                        continue;
                    }
                    const auto & tj = active[j]->task->tokens;
                    int32_t lcp = (int32_t) ti.get_common_prefix(tj);
                    lcp = std::min(lcp, std::min<int32_t>((int32_t) ti.size(), (int32_t) tj.size()) - 1);
                    // Ensure cut does not land inside a media chunk.
                    if (ti.has_mtmd && lcp > 0 && lcp < (int32_t) ti.size() && ti[lcp] == LLAMA_TOKEN_NULL) {
                        const auto [c_ptr, c_start] = ti.find_chunk_start((size_t) lcp);
                        if (c_ptr && (int32_t) c_start < lcp) {
                            lcp = (int32_t) c_start;
                        }
                    }
                    if (lcp > 0) {
                        pin.shared_prefix[i][j] = lcp;
                        pin.shared_prefix[j][i] = lcp;
                    }
                }
            }

            // the prompts go on with the plan they have
            pin.rest = prefill_left_of(active);

            update_mmproj_reserve();

            // the limits llama reports now: the kind of a pass and its price (server_prefill_pass_kind_of)
            const int32_t tier_rows = (int32_t) llama_short_batch_max(ctx_tgt);
            const int32_t cpu_rows  = (int32_t) llama_cpu_batch_max(ctx_tgt);
            const int64_t tier_mib  = moe_hot_mib();
            int64_t       t_solve   = 0;
            {
                // up to how many rows a pass of these prompts can upload experts ahead now (that changes with the memory)
                t_solve = ggml_time_us();
                std::vector<llama_prompt_pass_seq> sq;
                int64_t n_rows = 0;
                bool    media  = false;
                for (int i = 0; i < K; ++i) {
                    const auto & d = pin.slots[i];
                    sq.push_back({ active[i]->id, (uint32_t) active[i]->prompt.n_tokens(), (uint32_t) d.swa_replay_len, (uint32_t) d.work_len() });
                    n_rows += d.work_len();
                    media   = media || !d.media_spans.empty();
                }
                n_rows = std::min<int64_t>(n_rows, llama_n_batch(ctx_tgt));
                llama_prompt_pass pass = { sq.data(), K, media, false, false };
                llama_ubatch_query_start(ctx_tgt);
                std::lock_guard<std::mutex> lock(prefill_timing_mutex);
                for (int n = 1; n <= 2; ++n) {
                    const int64_t most = llama_ubatch_query_ahead(ctx_tgt, &pass, (uint32_t) n_rows, n);
                    prefill_timing.ahead_rows[n - 1] = most > 0 && most >= n_rows ? INT32_MAX : most;
                }
                pass.ring = true;
                pin.model.tight_ws = prefill_timing.ahead_rows[0] > 0 || llama_ubatch_query_ahead(ctx_tgt, &pass, (uint32_t) n_rows, 1) > 0;
            }
            pin.costs = prefill_timing.costs(tier_rows, cpu_rows, tier_mib);
            {
                int64_t wait, on, off;
                pin.costs.ring = pin.costs.priced && llama_weight_ring_us(ctx_tgt, &wait, &on, &off);
            }

            // what fits, with the memory that is free now (the questions of the planner and their time: a pass of a size that
            // was not measured yet measures its graphs)
            int64_t n_query = 0;
            int64_t t_query = 0;
            std::vector<llama_prompt_pass_seq> seqs;
            const auto oracle = [&](const server_prefill_pass & p) {
                const int64_t t0 = ggml_time_us();
                seqs.clear();
                for (int i = 0; i < K; ++i) {
                    const auto & q = p.slots[i];
                    seqs.push_back({ active[i]->id, (uint32_t) q.n_cells, (uint32_t) q.n_replay, (uint32_t) q.n_left });
                }
                const llama_prompt_pass pass = { seqs.data(), K, p.media, p.tail, p.ring };
                const int32_t rows = (int32_t) (p.ahead > 0 ? llama_ubatch_query_ahead(ctx_tgt, &pass, (uint32_t) p.rows_max, p.ahead) :
                    llama_ubatch_query(ctx_tgt, &pass, (uint32_t) p.rows_max, (uint32_t) p.rows_batch));
                n_query++;
                t_query += ggml_time_us() - t0;
                return rows;
            };
            llama_ubatch_query_start(ctx_tgt);

            const bool monitor_runs = params_base.monitor_port > 0;
            pin.with_greedy = monitor_runs && !prefill_run_open;
            const int64_t t_plan = ggml_time_us();
            const server_prefill_plan plan = server_prefill_plan_solve(pin, oracle);
            prefill_gap_priced_us += ggml_time_us() - t_solve; // planning takes long once for a group of prompts, not for each pass
            if (plan.steps.empty()) {
                SRV_WRN("prefill plan: no step for %d prompts, they run unplanned (a planner bug)\n", K);
                return false;
            }
            if (monitor_runs) {
                std::lock_guard<std::mutex> lock(prefill_timing_mutex);
                if (!prefill_run_open) {
                    if (prefill_runs.size() == 16) {
                        prefill_runs.pop_front();
                    }
                    prefill_runs.push_back({ ggml_time_us(), {}, K, pin.costs.priced, pin.costs.gap_us, plan, {} });
                    prefill_run_open = true;
                }
                auto & prompts = prefill_runs.back().prompts;
                for (int i = 0; i < K; ++i) {
                    const auto & sd = pin.slots[i];
                    const int32_t id_task = active[i]->task->id;
                    auto it = std::find_if(prompts.begin(), prompts.end(), [&](const auto & pr) { return pr[6] == id_task; });
                    if (it == prompts.end()) {
                        int32_t n_media = 0;
                        for (const auto & sp : sd.media_spans) {
                            n_media += sp.len;
                        }
                        it = prompts.insert(it, { sd.slot_id, sd.work_len(), sd.cached_tokens, n_media, sd.swa_replay_len, 0, id_task });
                    }
                    (*it)[5] = sd.work_len();
                }
            }
            {
                // the plan: kind k x tokens per batch pass, the planned estimate
                std::string desc;
                int n_shown = 0;
                for (const auto & st : plan.steps) {
                    if (n_shown++ == 12) {
                        desc += " ...";
                        break;
                    }
                    if (st.type == SERVER_PREFILL_STEP_BATCH) {
                        int32_t most = 0;
                        for (int32_t t : st.n_tokens_per) {
                            most = std::max(most, t);
                        }
                        desc += string_format(" %s%s %zux%d", server_prefill_pass_kind_name(st.kind), st.ring ? "+ring" : "", st.slot_idxs.size(), most);
                    } else {
                        desc += st.type == SERVER_PREFILL_STEP_DEDUP_COPY ? " copy" : " ckpt";
                    }
                }
                SRV_INF("prefill plan: %d prompts,%s, %s (%lld passes, %lld reservations), tier %lld MiB, DEC up to %d rows (%d without the tier), "
                        "planned in %.0f ms (%lld states, %lld tries, %lld queries in %.0f ms)%s\n", K, desc.c_str(),
                        pin.costs.priced ? string_format("est %.1f s", plan.cost.est_us/1e6).c_str() : "not priced (STREAM not ready)",
                        (long long) plan.cost.total_passes(), (long long) plan.cost.n_reservations, (long long) tier_mib,
                        std::max(tier_rows, cpu_rows), cpu_rows, (ggml_time_us() - t_plan)/1000.0,
                        (long long) plan.n_states, (long long) plan.n_tries, (long long) n_query, t_query/1000.0, plan.kept ? ", goes on as planned" : "");
            }

            const auto & step = plan.steps[0];

            if (!step.fits) {
                // the next tokens of this prompt do not fit, not even when it runs alone. first the idle slots give their cells back
                // (a prompt that was cancelled)
                if (!flushed) {
                    flushed = true;
                    flush_idle_slots();
                } else {
                    give_up(*active[step.slot_idxs[0]]);
                }
                continue;
            }

            // the media are encoded before the first pass that takes the memory of the GPU tier anyway: the steps before
            // it (passes in the decode workspace, decoder flushes, copies) still have the whole tier. solved again with
            // what the encode left
            if (step.type == SERVER_PREFILL_STEP_BATCH && step.prompt_ws && preencode_pending()) {
                prefill_gap_t0 = -1;
                continue;
            }

            // another plan than the clients were told the time of (the first one, or a prompt came or went)
            if (prefill_left_set(plan, active, pin.costs) && pin.costs.priced) {
                for (auto * s : active) {
                    send_progress(*s);
                }
            }

            if (step.type == SERVER_PREFILL_STEP_DEDUP_COPY) {
                // each copy makes room for what it maps (llama_seq_cp: a shrinkable GPU tier gives it back)
                server_slot & src = *active[step.src_slot_idx];
                GGML_ASSERT(src.prompt.n_tokens() == step.copy_tokens);
                std::vector<uint8_t> spec_state;
                if (spec) {
                    common_speculative_get_state(spec.get(), src.id, spec_state);
                }
                for (int32_t fol_i : step.slot_idxs) {
                    server_slot & dst = *active[fol_i];
                    const int32_t prev_cached = dst.prompt.n_tokens();
                    try {
                        src.copy_prompt_to(dst);
                    } catch (const std::exception & error) {
                        fail_copy(dst, src, error.what());
                        continue;
                    }
                    if (dst.task && dst.task->tokens.has_mtmd && !dst.media_embds.empty()) {
                        const auto & dt = dst.task->tokens;
                        const size_t covered_end = (size_t) dst.prompt.n_tokens();
                        for (size_t idx = 0; idx < covered_end; ) {
                            if (dt[idx] != LLAMA_TOKEN_NULL) {
                                const auto [next_c, next_i] = dt.find_next_media_chunk(idx);
                                if (!next_c || next_i >= covered_end) {
                                    break;
                                }
                                idx = next_i;
                                continue;
                            }
                            const auto & mchunk = dt.find_chunk(idx);
                            dst.media_embds.erase(mchunk.get());
                            idx += mtmd_input_chunk_get_n_tokens(mchunk.get());
                        }
                    }
                    if (spec && !spec_state.empty()) {
                        common_speculative_set_state(spec.get(), dst.id, spec_state);
                    }
                    dst.n_tokens_input = dst.task->tokens.size();
                    dst.stats.n_prompt_cached    = dst.prompt.n_tokens();
                    dst.stats.n_prompt_processed = 0;
                    if (dst.prompt.n_tokens() > prev_cached) {
                        metrics.add_prompt_cached(dst.prompt.n_tokens() - prev_cached);
                    }
                    SLT_INF(dst, "deduplicated prefix (%d tokens, prev %d) from slot %d via seq_cp\n",
                            step.copy_tokens, prev_cached, src.id);
                }
                prefill_left_step_done();
                continue;
            }

            if (step.type == SERVER_PREFILL_STEP_CKPT) {
                std::vector<server_slot *> flush_slots;
                std::vector<llama_seq_id>  flush_seqs;
                for (int32_t idx : step.slot_idxs) {
                    flush_slots.push_back(active[idx]);
                    flush_seqs.push_back(active[idx]->id);
                }
                if (model.two_parts) {
                    if (flush_slots.size() > 1) {
                        compact_streams(ctx_tgt, flush_slots);
                        if (ctx_dft) {
                            compact_streams(ctx_dft, flush_slots);
                        }
                    }
                    update_mmproj_reserve();

                    if (!abort_cb_armed) {
                        llama_set_abort_callback(ctx_tgt, abort_callback_fn, this);
                        abort_cb_armed = true;
                    }
                    decode_task_ids.clear();
                    for (server_slot * fs : flush_slots) {
                        if (fs->task) {
                            decode_task_ids.push_back(fs->task->id);
                        }
                    }
                    decode_task_cancelled.assign(decode_task_ids.size(), 0);
                    abort_decode.store(terminating.load(std::memory_order_relaxed), std::memory_order_relaxed);
                    // for the monitor: the decoder rows each prompt has deferred
                    std::vector<std::array<int32_t, 2>> flush_rows;
                    if (prefill_run_open) {
                        for (llama_seq_id s : flush_seqs) {
                            flush_rows.push_back({ s, (int32_t) llama_dsv4_ced_deferred_tokens(ctx_tgt, s) });
                        }
                    }
                    int32_t rc_flush = 0;
                    const int64_t t_flush = ggml_time_us();
                    const int64_t res0    = reserve_us_all();
                    queue_tasks.yield_to_queue([&]() {
                        rc_flush = llama_ced_flush_deferred(ctx_tgt, flush_seqs.data(), (int32_t) flush_seqs.size());
                    });
                    // the flush is a sample of the decoder factor (its time against its price at the fits of the passes)
                    const bool dec_sample = rc_flush == 0 && step.dec_fit_us > 0 && !prefill_ram_cold;
                    if (rc_flush == 0) {
                        // (also the gap of the next pass: the flush is not part of it)
                        llama_synchronize(ctx_tgt);
                        const int64_t us = ggml_time_us() - t_flush;
                        const auto    ring_us = ring_us_new();
                        std::lock_guard<std::mutex> lock(prefill_timing_mutex);
                        if (dec_sample) {
                            // a reservation the flush made is not the decoder (as with the passes)
                            const int64_t dec_us = us - (reserve_us_all() - res0) - ring_us[0] - ring_us[1];
                            prefill_timing.add_decoder(dec_us, step.dec_fit_us);
                            SRV_INF("CED decoder flush took %.3f s, priced %.3f s at the pass fits: decoder x%.2f (%zu)\n", dec_us/1e6,
                                    step.dec_fit_us/1e6, prefill_timing.dec_factor(), prefill_timing.decoders.size());
                        }
                        if (prefill_run_open) {
                            auto & run = prefill_runs.back();
                            run.add_pass({ t_flush - run.t_start_us, us, 3, 3, 0, 0, step.dec_us, 0, 0, 0, 0, 0, step.dec_us }, std::move(flush_rows));
                        }
                        prefill_gap_priced_us += us;
                    }
                    decode_task_ids.clear();
                    decode_task_cancelled.clear();
                    abort_decode.store(terminating.load(std::memory_order_relaxed), std::memory_order_relaxed);

                    if (rc_flush == 2) {
                        for (server_slot * fs : flush_slots) {
                            fs->prompt_clear();
                        }
                        return true;
                    }
                    if (rc_flush != 0) {
                        throw std::runtime_error(string_format("CED decoder flush failed for system checkpoint (rc=%d)", rc_flush));
                    }
                }

                for (server_slot * fs : flush_slots) {
                    const llama_pos pmin = llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), fs->id);
                    const llama_pos pmax = llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), fs->id);
                    if (pmin >= 0) {
                        create_checkpoint(*fs, /* n_tokens_cur = */ 0, pmin, pmax);
                    }
                }
                prefill_left_step_done();
                continue;
            }

            // SERVER_PREFILL_STEP_BATCH: assemble exactly this optimal ubatch.
            std::vector<server_slot *> bslots;
            bslots.reserve(step.slot_idxs.size());
            for (int32_t idx : step.slot_idxs) {
                bslots.push_back(active[idx]);
            }

            // Non-causal MTMD chunks run solo via decode_mtmd_chunk.
            if (bslots.size() == 1 && !bslots[0]->has_swa_replay()) {
                server_slot & s0 = *bslots[0];
                const size_t cidx = (size_t) s0.prompt.n_tokens();
                const auto & itok = s0.task->tokens;
                if (cidx < (size_t) s0.task->n_tokens() && itok[cidx] == LLAMA_TOKEN_NULL) {
                    const auto * chunk = itok.find_chunk(cidx).get();
                    const bool is_causal = mtmd_mixed_causal && !mtmd_decode_use_non_causal(s0.mctx, chunk);
                    if (!is_causal) {
                        prefill_gap_t0 = -1; // not a planned pass: the next pass has no gap
                        metrics_pre_decode();
                        auto embd = resolve_mtmd_embd(s0, cidx);
                        if (!embd) {
                            SLT_ERR(s0, "%s", "failed to process mtmd chunk\n");
                            send_error(s0, "failed to process mtmd chunk", ERROR_TYPE_SERVER);
                            s0.release();
                            return true;
                        }
                        size_t n_tok_out = 0;
                        int32_t res = 0;
                        queue_tasks.yield_to_queue([&]() {
                            res = decode_mtmd_chunk(s0, chunk, embd->data.data(), cidx, n_tok_out);
                        });
                        if (res != 0) {
                            SLT_ERR(s0, "%s", "failed to process mtmd chunk\n");
                            send_error(s0, "failed to process mtmd chunk", ERROR_TYPE_SERVER);
                            s0.release();
                            return true;
                        }
                        s0.media_embds.erase(chunk);
                        metrics_queue_prompt(n_tok_out);
                        s0.stats.n_prompt_processed += n_tok_out;
                        s0.stats.update_prompt_last();
                        s0.prompt.tokens.push_back_placeholder(itok.find_chunk(cidx).get());
                        return true;
                    }
                }
            }

            batch.slot_batched = bslots[0];
            if (bslots.size() > 1) {
                compact_streams(ctx_tgt, bslots);
                if (ctx_dft) {
                    compact_streams(ctx_dft, bslots);
                }
            }
            update_mmproj_reserve();

            int32_t max_per = 0;
            std::vector<llama_prompt_pass_seq> pass_seqs;
            bool step_media  = false;
            bool step_replay = false; // llama runs SWA replay rows in the prompt workspace, without the tier
            for (size_t j = 0; j < bslots.size(); ++j) {
                max_per = std::max(max_per, step.n_tokens_per[j]);
                pass_seqs.push_back(prompt_pass_seq(*bslots[j]));
                step_replay = step_replay || bslots[j]->has_swa_replay();
                const size_t from = (size_t) bslots[j]->prompt.n_tokens();
                if (bslots[j]->has_swa_replay() ? bslots[j]->task->tokens.has_mtmd
                                                : tokens_have_media(bslots[j]->task->tokens, from, from + (size_t) step.n_tokens_per[j])) {
                    step_media = true;
                }
            }

            // the limits llama reports at the pass decide its kind (the plan may have expected another one)
            const int32_t pass_tier_rows = (int32_t) llama_short_batch_max(ctx_tgt);
            const int32_t pass_cpu_rows  = (int32_t) llama_cpu_batch_max(ctx_tgt);
            const int64_t pass_tier_mib  = moe_hot_mib();
            bool          pass_ced = false; // it ends a prompt of a model in two parts, so it also runs the second one: not a sample

            // the reservation of the prompt workspace for the pass, when it makes one, is a sample of its own (not a part
            // of the pass)
            int64_t reserve_us = 0;
            const uint32_t n_res = llama_n_reserves(ctx_tgt);
            const int64_t  t_res = ggml_time_us();
            ring_us_new(); // (what was not part of a pass: a cancelled one, a switch for the projector)
            const llama_prompt_pass pass = { pass_seqs.data(), (int32_t) pass_seqs.size(), step_media, /*tail=*/false, step.ring };
            // (a small pass of a system prompt runs in the workspace of a larger one)
            llama_set_prefill_experts(ctx_tgt, step.system);
            const uint32_t n_ubatch = llama_ubatch_prepare(ctx_tgt, &pass, (uint32_t) std::max((int32_t) bslots.size()*max_per, step.system ? step.rows_ws : 0),
                    (uint32_t) step.rows_ws);
            if (n_ubatch > 0 && llama_n_reserves(ctx_tgt) != n_res) {
                const int64_t switch_us = ring_us_new()[1];
                prefill_gap_priced_us += switch_us;
                reserve_us = ggml_time_us() - t_res - switch_us;
                if (!prefill_ram_cold) {
                    std::lock_guard<std::mutex> lock(prefill_timing_mutex);
                    prefill_timing.add_reserve(reserve_us);
                }
            }
            const int32_t per_slot_cap = (int32_t) (n_ubatch / bslots.size());
            if (per_slot_cap < std::min(max_per, step.rows_ws/(int32_t) bslots.size())) {
                // the plan fits the memory that was free when it was made: something else took some of it since
                SRV_WRN("planned %zu x %d tokens, the memory takes %d of each now%s\n", bslots.size(), max_per, per_slot_cap, replanned ? "" : ": planning again");
                if (!replanned) {
                    replanned = true;
                    prefill_gap_t0 = -1;
                    continue;
                }
                if (per_slot_cap == 0) {
                    give_up(**std::max_element(bslots.begin(), bslots.end(), [](const auto * a, const auto * b) {
                        return a->prompt.n_tokens() < b->prompt.n_tokens();
                    }));
                    continue;
                }
            }

            std::vector<int32_t> n_built; // the tokens of each prompt in the pass as built
            std::vector<std::array<int32_t, 2>> pass_slots; // for the monitor
            int64_t pass_cells = 0;
            for (size_t j = 0; j < bslots.size(); ++j) {
                server_slot & slot = *bslots[j];
                const auto & input_tokens = slot.task->tokens;
                const int32_t prev_sz = batch.size();
                slot.print_timings_pp();
                if (!slot.has_swa_replay()) {
                    slot.mem.seq_rm(slot.id, slot.prompt.tokens.pos_next(), -1);
                }
                if (rs_ckpt && slot.task->params.cache_prompt && slot.can_split() && !slot.has_swa_replay() &&
                        slot.prompt.n_tokens() > 0 &&
                        (slot.prompt.checkpoints.empty() ||
                         slot.prompt.n_tokens() > slot.prompt.checkpoints.back()->n_tokens + params_base.checkpoint_min_step ||
                         slot.prompt.n_tokens() == ckpt_tail(input_tokens))) {
                    const llama_pos pmin = llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.id);
                    const llama_pos pmax = llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id);
                    if (pmin >= 0) {
                        create_checkpoint(slot, /* n_tokens_cur = */ 0, pmin, pmax);
                    }
                }
                create_late_checkpoints(slot); // of the passes before this one

                int32_t rem = step.n_tokens_per[j];
                if (per_slot_cap > 0 && rem > per_slot_cap && slot.can_split()) {
                    // less memory than planned, or a picture that is longer than what fits: that runs in several ubatches
                    int32_t min_first = 1;
                    const size_t first_idx = slot.has_swa_replay() ? (size_t) slot.swa_replay_idx : (size_t) slot.prompt.n_tokens();
                    if (first_idx < input_tokens.size() && input_tokens[first_idx] == LLAMA_TOKEN_NULL) {
                        min_first = (int32_t) mtmd_input_chunk_get_n_tokens(input_tokens.find_chunk(first_idx).get());
                    }
                    rem = std::min(rem, std::max(per_slot_cap, min_first));
                }
                if (!feed_swa_replay_tokens(slot, rem)) {
                    batch.truncate(prev_sz);
                    SLT_ERR(slot, "%s", "failed to process SWA replay mtmd chunk\n");
                    send_error(slot, "failed to process mtmd chunk", ERROR_TYPE_SERVER);
                    slot.release();
                    return true;
                }

                while (rem > 0 && slot.prompt.n_tokens() < slot.task->n_tokens()) {
                    const size_t cidx = (size_t) slot.prompt.n_tokens();
                    const llama_token cur_tok = input_tokens[cidx];
                    if (cur_tok == LLAMA_TOKEN_NULL) {
                        const int32_t n_tok = (int32_t) mtmd_input_chunk_get_n_tokens(input_tokens.find_chunk(cidx).get());
                        if (n_tok > rem) {
                            break;
                        }
                        if (!add_mtmd_chunk_causal(slot, cidx)) {
                            batch.truncate(prev_sz);
                            SLT_ERR(slot, "%s", "failed to process mtmd chunk\n");
                            send_error(slot, "failed to process mtmd chunk", ERROR_TYPE_SERVER);
                            slot.release();
                            return true;
                        }
                        rem -= n_tok;
                        continue;
                    }
                    if (!batch.add(slot.id, cur_tok, slot.prompt.tokens.pos_next(), false, true)) {
                        break;
                    }
                    slot.prompt.tokens.push_back(cur_tok);
                    rem--;
                }

                if (slot.prompt.n_tokens() == slot.task->n_tokens() && !slot.has_swa_replay()) {
                    slot.state = SLOT_STATE_DONE_PROMPT;
                    GGML_ASSERT(batch.size() > prev_sz);
                    batch.set_output(batch.size() - 1, true);
                    slot.stats.n_gen = 0;
                    slot.i_batch     = batch.size() - 1;
                    slot.init_sampler();
                    pass_ced = pass_ced || model.two_parts;
                }
                n_built.push_back(batch.size() - prev_sz);
                pass_cells = std::max<int64_t>(pass_cells, slot.prompt.n_tokens());
                pass_slots.push_back({ slot.id, batch.size() - prev_sz });
            }
            // the pass is timed from here to the end of its decode (update_slots), without the reservations inside it: a
            // sample unless it runs more than that ubatch. media as llama sees it: the batch as built has embedding rows
            const bool    pass_media = batch.has_embd();
            const auto    ubatches   = server_prefill_ubatches(n_built, std::max(1, per_slot_cap), model.pads);
            const int64_t pass_rows  = std::accumulate(ubatches.begin(), ubatches.end(), (int64_t) 0);
            const bool    no_tier    = pass_media || step_replay;
            const server_prefill_pass_kind pass_kind = step.system ? SERVER_PREFILL_PASS_STREAM : server_prefill_pass_kind_of(pass_rows, no_tier, pass_tier_rows, pass_cpu_rows);
            // the prompt workspace computes without the tier
            const int64_t used_mib   = no_tier || step.system || pass_rows > pass_tier_rows ? 0 : pass_tier_mib;
            // (a small pass of a system prompt streams the residual, as the other passes of so few rows do not: not a sample)
            const bool    small_sys  = step.system && pass_rows < (int64_t) llama_prefill_experts_min(ctx_tgt);
            const int64_t t_pass = ggml_time_us();
            // the gap: since the last pass of the run, less the reservation of the prompt workspace for this one (R) and
            // the checkpoint flushes in between (priced as decoders)
            const int64_t gap_us = prefill_gap_t0 >= 0 ? t_pass - prefill_gap_t0 - reserve_us - prefill_gap_priced_us : -1;
            prefill_pass = { t_pass, pass_rows, pass_kind, pass_tier_mib, used_mib, reserve_us_all(), pass_media, pass_ced, ubatches.size() == 1 && !small_sys,
                             step.kind, step.rows, step.est_us + step.dec_us, pass_tier_rows, pass_cpu_rows, reserve_us,
                             step.dec_us, std::move(pass_slots), pass_cells, gap_us, step.ring };
            return true;
        }
        // every solve ran a copy or a checkpoint step and none a pass: one of them makes no progress
        SRV_WRN("%s", "prefill plan: 16 solves without a pass, the prompts run unplanned (a planner bug)\n");
        return false;
    }

    void pre_decode() {
        start_waiting_slots();

        // apply context-shift if needed
        // TODO: simplify and improve
        iterate(slots, [&](server_slot & slot) {
            if (slot.task && (slot.task->type == SERVER_TASK_TYPE_TTS || slot.task->type == SERVER_TASK_TYPE_REALTIME)) {
                // TTS and realtime conversation slots drive their own decode loop, never enter the shared batch
                return;
            }
            if (slot.state == SLOT_STATE_GENERATING && slot.prompt.n_tokens() + 1 >= slot.n_ctx) {
                if (!params_base.ctx_shift) {
                    // this check is redundant (for good)
                    // we should never get here, because generation should already stopped in process_token()
                    send_error(slot, "context shift is disabled", ERROR_TYPE_SERVER);
                    slot.release();
                    return;
                }

                if (mctx) {
                    // we should never reach this because params_base.ctx_shift is automatically disabled if mmproj is loaded
                    // we don't support ctx_shift because an image chunk may contains multiple tokens
                    GGML_ABORT("not supported by multimodal");
                }

                if (slot.task->is_parent() || slot.task->is_child()) {
                    send_error(slot, "context shift cannot be used for shared prompt", ERROR_TYPE_SERVER);
                    slot.release();
                    return;
                }

                // Shift context
                int n_keep = slot.task->params.n_keep < 0 ? slot.task->n_tokens() : slot.task->params.n_keep;

                if (add_bos_token) {
                    n_keep += 1;
                }

                n_keep = std::min(slot.n_ctx - 4, n_keep);

                const int n_left    = slot.prompt.n_tokens() - n_keep;
                int       n_discard = slot.task->params.n_discard ? slot.task->params.n_discard : (n_left / 2);

                // ref: https://github.com/ggml-org/llama.cpp/pull/24786
                n_discard = std::clamp(n_discard, 0, std::max(0, n_left - 1));

                SLT_WRN(slot, "slot context shift, n_keep = %d, n_left = %d, n_discard = %d\n", n_keep, n_left, n_discard);

                slot.mem.seq_rm (slot.id, n_keep            , n_keep + n_discard);
                slot.mem.seq_add(slot.id, n_keep + n_discard, slot.prompt.tokens.pos_next(), -n_discard);

                // add generated tokens to cache
                // ref: https://github.com/ggml-org/llama.cpp/pull/16818#discussion_r2473269481
                {
                    GGML_ASSERT(!slot.prompt.tokens.has_mtmd);

                    llama_tokens new_tokens = slot.prompt.tokens.get_tokens(); // copy
                    for (size_t i = n_keep + n_discard; i < new_tokens.size(); i++) {
                        new_tokens[i - n_discard] = new_tokens[i];
                    }

                    new_tokens.resize(slot.prompt.tokens.size() - n_discard);

                    const size_t n_input = slot.n_tokens_input_cached();
                    const size_t n_input_discard = std::min((size_t) n_discard, n_input - std::min(n_input, (size_t) n_keep));
                    slot.prompt.clear();
                    slot.prompt.tokens.insert(new_tokens);
                    slot.n_tokens_input = n_input - n_input_discard;
                }

                slot.truncated = true;
            }
        });

        // start populating the batch for this iteration
        batch.clear();

        // track if given slot can be batched with slots already in the batch
        auto & slot_batched = batch.slot_batched;

        std::vector<server_slot *> generating;
        std::vector<server_slot *> drafting;

        // the prompts run together, each with an equal share of the batch, and before the generating slots: their
        // decode waits until no prompt is left (a mixed batch would take the prompt workspace for the decode steps). a
        // prompt that comes later joins at the next batch
        const bool prompt_alone = !use_mixed_batch();
        std::vector<server_slot *> prompting = prompt_alone ? prompt_slots() : std::vector<server_slot *>();
        const bool prompt_pending = !prompting.empty();

        // no prompt of the last group is left. after a cancel or an answer of one token the next prompt can come without a
        // step in between that has none
        const bool fresh = std::all_of(prompting.begin(), prompting.end(), [](const server_slot * p) { return p->state == SLOT_STATE_STARTED; });
        if (fresh) {
            prefill_run_end();
        }

        // a new group (no prompt of it has started) waits for prompts sent with it, while a slot is free. a kv_append
        // waits too: the next turn of its chat often comes with it and copies the chat from its slot in the same plan
        if (prompt_pending && group_wait_us > 0 && ggml_time_us() - t_prompt_started_us < group_wait_us) {
            bool free_slot = false;
            for (const auto & slot : slots) {
                free_slot = free_slot || slot.state == SLOT_STATE_IDLE;
            }
            if (fresh && free_slot) {
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
                return; // the next response task brings it back here, the queue hands the new prompts to slots
            }
        }

        if (prompt_pending) {
            flush_idle_slots();
        } else {
            // the decode steps that follow do not need what the workspace grew to for short prompt batches: the tier
            // takes it back
            llama_short_workspace_release(ctx_tgt);
        }

        // the paused slots: their next step does not count the prompt in the time of the adaptive drafts
        if (prompt_pending && spec) {
            for (auto & slot : slots) {
                if (slot.state == SLOT_STATE_GENERATING) {
                    common_speculative_reset_step(spec.get(), slot.id);
                }
            }
        }

        // the prompts of a batch share its ubatches from consecutive streams
        if (prompting.size() > 1) {
            compact_streams(ctx_tgt, prompting);
            if (ctx_dft) {
                compact_streams(ctx_dft, prompting);
            }
        }

        // determine which slots are generating and drafting
        iterate(slots, [&](server_slot & slot) {
            if (prompt_pending) {
                return;
            }
            if (slot.state != SLOT_STATE_GENERATING || slot.task->type == SERVER_TASK_TYPE_TTS || slot.task->type == SERVER_TASK_TYPE_REALTIME) {
                return;
            }

            if (slot.audio_stream && !slot_audio_step(slot)) {
                return; // waiting for audio, or the stream ended
            }

            // check if we can batch this slot with the previous one
            if (!slot_batched) {
                slot_batched = &slot;
            } else if (!slot_batched->can_batch_with(slot)) {
                return;
            }

            generating.push_back(&slot);

            if (spec) {
                common_speculative_get_draft_params(spec.get(), slot.id).drafting = false;

                const bool use_ckpt_tgt = ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;
                const bool use_ckpt_dft = ctx_dft_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;

                const int n_draft_max = slot.get_n_draft_max();

                if (n_draft_max > 0) {
                    GGML_ASSERT(slot.can_speculate());

                    // stale candidates: a replay never reads them, a new draft refills them
                    slot.spec_draft_q.clear();

                    if (!slot.spec_draft.empty()) {
                        // we have a previous (partial) draft to reuse
                        if (use_ckpt_tgt) {
                            GGML_ASSERT(!slot.spec_ckpt.empty());
                        }
                    } else {
                        GGML_ASSERT(slot.spec_i_batch.empty());

                        slot.spec_ckpt.update_pos(
                                slot.prompt.n_tokens(),
                                llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.id),
                                llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id));

                        if (use_ckpt_dft) {
                            slot.spec_ckpt.update_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                        }

                        slot.spec_prompt = slot.prompt.tokens.get_text_tokens();

                        const bool spec_reject = slot.use_spec_rejection();

                        common_speculative_get_draft_params(spec.get(), slot.id) = {
                            /* .drafting = */ true,
                            /* .n_max    = */ n_draft_max,
                            /* .pos0     = */ slot.prompt.tokens.pos_next(),
                            /* .id_last  = */ slot.sampled,
                            /* .prompt   = */ &slot.spec_prompt,
                            /* .result   = */ &slot.spec_draft,
                            /* .result_q = */ spec_reject ? &slot.spec_draft_q : nullptr,
                            /* .temp     = */ slot.task->params.sampling.temp,
                            /* .seed     = */ slot.task->params.sampling.seed,
                            /* .min_p    = */ slot.task->params.sampling.min_p,
                        };

                        drafting.push_back(&slot);
                    }
                }
            }
        });

        // a decode step that maps more KV cells rebuilds the GPU tier: the idle slots go to the disk cache first, so
        // the tier gets their memory, as at a new prompt
        for (const auto * slot : generating) {
            if (llama_kv_grow_due(ctx_tgt, slot->id)) {
                flush_idle_slots();
                break;
            }
        }

        // a memory with a stream per sequence decodes several sequences in one ubatch only from consecutive streams:
        // the generating slots take the first ones, in the order of their ids
        if (generating.size() > 1) {
            compact_streams(ctx_tgt, generating);
            if (ctx_dft) {
                compact_streams(ctx_dft, generating);
            }
        }

        // generate the actual drafts (if any)
        if (!drafting.empty()) {
            queue_tasks.yield_to_queue([&]() {
                common_speculative_draft(spec.get());
            });
        }

        // make checkpoints if needed
        iterate(drafting, [&](server_slot & slot) {
            auto & draft = slot.spec_draft;
            auto & ckpt  = slot.spec_ckpt;

            slot.stats.n_draft_tokens += draft.size();

            // TODO: avoid restoring the draft context and re-evaluating the drafted tokens when not needed [TAG_SPEC_AVOID_DRAFT_REEVAL]
            const bool use_ckpt_dft = ctx_dft_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;

            if (ctx_dft) {
                if (use_ckpt_dft) {
                    GGML_ASSERT(ckpt.load_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
                }

                if (!llama_memory_seq_rm(llama_get_memory(ctx_dft), slot.id, ckpt.pos_max + 1, -1)) {
                    GGML_ABORT("failed to remove sequence %d\n", slot.id);
                }
            }

            if (!draft.empty()) {
                const bool use_ckpt_tgt =
                    ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
                   (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS && draft.size() > llama_n_rs_seq(ctx_tgt));

                const bool use_ckpt_dft =
                   (ctx_dft_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS && draft.size() > llama_n_rs_seq(ctx_dft));

                if (use_ckpt_tgt) {
                    //const int64_t t_start = ggml_time_us();

                    ckpt.update_tgt(ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);

                    //const int64_t t_total = ggml_time_us() - t_start;
                    //printf("checkpoint total: %f ms\n", t_total / 1000.0);

                    SLT_DBG(slot, "created speculative checkpoint (pos_min = %d, pos_max = %d, n_tokens = %d, size = %.3f MiB, draft = %.3f MiB)\n",
                            ckpt.pos_min, ckpt.pos_max, slot.prompt.n_tokens(),
                            (float) ckpt.size() / 1024 / 1024,
                            (float) ckpt.data_dft.size() / 1024 / 1024);
                }

                if (use_ckpt_dft) {
                    ckpt.update_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                }
            }
        });

        // update the batch with the sampled/drafted tokens
        iterate(generating, [&](server_slot & slot) {
            slot.handle_last_sampled_token(batch);
        });

        const bool use_planned_prefill = planned_prefill();
        const bool skip_pre_reserve  = use_planned_prefill && !prompting.empty();
        if (!skip_pre_reserve) {
            update_mmproj_reserve();
        }

        // process in chunks of params.n_batch (with ubatch_auto, of the multiple of the prompt ubatch)
        int32_t n_batch  = skip_pre_reserve ? llama_n_batch(ctx_tgt) : n_batch_prompt(false);
        int32_t n_ubatch = params_base.ubatch_auto ? llama_n_ubatch_cur(ctx_tgt) : llama_n_ubatch(ctx_tgt);

        auto & alora_scale       = batch.alora_scale;
        auto & alora_disabled_id = batch.alora_disabled_id;

        // next, batch any pending prompts without exceeding n_batch
        if (params_base.cont_batching || batch.size() == 0) {
            // Phase 0: prepare all starting prompts (prefix/disk/ckpt) before the SWA rollback prepare, the media
            // encode, or optimal planner invocation.
            std::vector<pending_swa_replay_req> pending_swa_replays;
            bool had_started = false;
            for (auto & slot : slots) {
                if (!slot.is_processing() || slot.state != SLOT_STATE_STARTED || !slot.task) {
                    continue;
                }
                if (slot.task->type == SERVER_TASK_TYPE_TTS || slot.task->type == SERVER_TASK_TYPE_REALTIME ||
                        slot.task->type == SERVER_TASK_TYPE_TRANSCRIBE_RT) {
                    continue;
                }
                had_started = true;
                prepare_started_slot(slot, n_batch, n_ubatch, pending_swa_replays);
            }
            if (had_started) {
                release_mmproj_if_unused();
                finalize_pending_swa_replays(pending_swa_replays);
                prompting = prompt_alone ? prompt_slots() : std::vector<server_slot *>();
                if (prompting.size() > 1) {
                    compact_streams(ctx_tgt, prompting);
                    if (ctx_dft) {
                        compact_streams(ctx_dft, prompting);
                    }
                }
                if (!(use_planned_prefill && !prompting.empty())) {
                    preencode_pending();
                    update_mmproj_reserve();
                    n_batch  = n_batch_prompt(true);
                    n_ubatch = params_base.ubatch_auto ? llama_n_ubatch_cur(ctx_tgt) : llama_n_ubatch(ctx_tgt);
                }
            }

            if (add_planned_prefill_step(prompting)) {
                return;
            }
            if (skip_pre_reserve || (use_planned_prefill && !prompting.empty())) {
                preencode_pending();
                update_mmproj_reserve();
                n_batch  = n_batch_prompt(had_started);
                n_ubatch = params_base.ubatch_auto ? llama_n_ubatch_cur(ctx_tgt) : llama_n_ubatch(ctx_tgt);
            }

            bool add_ok = true; // false means the batch is full, skip remaining slots

            std::vector<server_slot *> order;
            for (int pass = 0; pass < 4; ++pass) {
                for (auto & slot : slots) {
                    const bool is_child = slot.is_processing() && slot.task->is_child();
                    const bool later    = !prompt_alone || slot.state != SLOT_STATE_STARTED;
                    if ((is_child ? 2 : 0) + (later ? 1 : 0) == pass) {
                        order.push_back(&slot);
                    }
                }
            }
            const int32_t n_prompting = std::max<int32_t>(1, (int32_t) prompting.size());

            iterate(order, [&](server_slot & slot) {
                if (!add_ok || batch.size() >= n_batch) {
                    return; // batch is full, skip remaining slots
                }

                if (!slot.is_processing() || slot.task->type == SERVER_TASK_TYPE_TTS || slot.task->type == SERVER_TASK_TYPE_REALTIME) {
                    return;
                }

                // check if we can batch this slot with the previous one
                if (slot_batched && !slot_batched->can_batch_with(slot)) {
                    return;
                }

                // check if this is a child slot, or a slot that waits for a donor
                if (slot.state == SLOT_STATE_WAIT_OTHER) {
                    if (slot.id_slot_donor == -1) {
                        SLT_DBG(slot, "%s", "waiting for parent slot to complete\n");
                        SLT_DBG(slot, "%s", "__TEST_TAG_WAIT_PARENT_SLOT__\n");
                    }
                    return;
                }

                // no prompt, the rows come from the audio stream
                if (slot.task->type == SERVER_TASK_TYPE_TRANSCRIBE_RT) {
                    return;
                }

                // this slot still has a prompt to be processed
                if (slot.state == SLOT_STATE_PROCESSING_PROMPT || slot.state == SLOT_STATE_STARTED) {
                    const auto & input_tokens = slot.task->tokens;

                    // used to determine the number of tokens added to the batch for the current slot
                    const auto n_tokens_prev = batch.size();
                    const int32_t n_end      = slot.task->n_tokens();

                    if (!slot.can_split()) {
                        // cannot fit the prompt in the current batch - will try next iter
                        // with non-causal attention the whole batch must fit in one ubatch, see llama_decode
                        const int32_t n_batch_max = llama_get_causal_attn(ctx_tgt) ? n_batch : std::min(n_batch, n_ubatch);
                        if (batch.size() + slot.task->n_tokens() > n_batch_max) {
                            return;
                        }
                    }

                    // note: the prompt timing is advanced in post_decode(), so it does not cover
                    //       the tokens added to the batch below
                    slot.print_timings_pp();

                    if (!slot.has_swa_replay()) {
                        const llama_pos p0 = slot.prompt.tokens.pos_next();
                        SLT_TRC(slot, "cached n_tokens = %d, memory_seq_rm [%d, end)\n", slot.prompt.n_tokens(), p0);
                        slot.mem.seq_rm(slot.id, p0, -1);

                        if (p0 == 0) {
                            slot.shares_cells = false;
                        }
                    }

                    const int32_t n_active = n_prompting;
                    if (slot.has_swa_replay()) {
                        int32_t rp_budget = prompt_alone ? (n_batch / n_active) : (n_batch - batch.size());
                        if (!feed_swa_replay_tokens(slot, rp_budget)) {
                            batch.truncate(n_tokens_prev);
                            SLT_ERR(slot, "%s", "failed to process SWA replay mtmd chunk\n");
                            send_error(slot, "failed to process mtmd chunk", ERROR_TYPE_SERVER);
                            slot.release();
                            return;
                        }
                        if (slot.has_swa_replay()) {
                            if (!slot_batched) {
                                slot_batched = &slot;
                            }
                            return;
                        }
                    }

                    // shared prompt prefix: once it is processed, the children continue from it with their own prompt
                    bool wait_shared = false;
                    if (slot.task->n_tokens_shared > 0) {
                        const bool is_shared_done = slot.prompt.n_tokens() == slot.task->n_tokens_shared;
                        for (auto & other : slots) {
                            if (other.state != SLOT_STATE_WAIT_OTHER || other.task->id_parent != slot.task->id) {
                                continue;
                            }
                            if (is_shared_done) {
                                SLT_TRC(slot, " - copying shared prompt (%d tokens) to child %d\n", slot.prompt.n_tokens(), other.id);
                                slot.copy_prompt_to(other);
                                other.state = SLOT_STATE_STARTED;
                            } else {
                                wait_shared = true;
                            }
                        }
                    }

                    // If using an alora, there may be uncached tokens that come
                    // before the invocation sequence. When this happens, the
                    // tokens before the invocation sequence need to be
                    // processed without the adapter in a separate batch, then
                    // the adapter needs to be enabled for the remaining tokens.
                    if (lora_all_alora(slot.lora) && slot.alora_invocation_start - 1 > slot.prompt.n_tokens()) {
                        SLT_DBG(slot, "processing pre-alora tokens without the adapter (n_tokens = %d, alora_invocation_start = %d)\n", slot.prompt.n_tokens(), slot.alora_invocation_start);
                        const auto & enabled_loras = lora_get_enabled_ids(slot.lora);
                        GGML_ASSERT(enabled_loras.size() == 1);
                        alora_scale = slot.lora[enabled_loras[0]].scale;
                        slot.lora[enabled_loras[0]].scale = 0.0f;
                        alora_disabled_id = enabled_loras[0];
                    }

                    bool do_checkpoint = params_base.n_ctx_checkpoints > 0 && slot.task->n_kv_append == 0;

                    // make checkpoints only for completion tasks
                    do_checkpoint = do_checkpoint && slot.task->type == SERVER_TASK_TYPE_COMPLETION;

                    // make a checkpoint of the parts of the memory that cannot be rolled back.
                    // checkpoints are created only if:
                    // - the model does not support partial sequence removal
                    // - the model uses SWA (and we are not using `swa_full`)
                    // - the model supports partial sequence removal but only up to a fixed bound
                    do_checkpoint = do_checkpoint && (
                            ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
                            ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS ||
                            n_swa > 0);
                    if (do_checkpoint && late_checkpoints()) {
                        create_late_checkpoints(slot); // of the passes before this one
                        do_checkpoint = false;
                    }
                    const bool dsv4_swa = llama_dsv4_swa_rollback_window(ctx_tgt) > 0;

                    // TODO: do the same for all models, then remove decode_mtmd_chunk()
                    if (use_mixed_batch() && !slot.can_split() && input_tokens.has_mtmd) {
                        if (!add_prompt_mixed(slot)) {
                            return;
                        }
                    }

                    bool processed_mtmd_inline = false;

                    // add the media chunks to the batch below, next to the text tokens, instead of decoding them on its own here
                    // (plain completions only: embedding/rerank/decision tasks, shared prefixes and aLoRA keep the old path)
                    const bool mix_mtmd = mtmd_mixed_causal && input_tokens.has_mtmd && !wait_shared && alora_scale <= 0 &&
                                          slot.task->type != SERVER_TASK_TYPE_DECISION && !slot.need_embd();

                    const int32_t n_share = prompt_alone ? n_batch/n_active : n_batch;

                    // check if we should process the mtmd chunk
                    while (true) {
                        auto cur_token_idx = slot.prompt.n_tokens();
                        if (
                            cur_token_idx >= slot.task->n_tokens() ||
                            input_tokens[cur_token_idx] != LLAMA_TOKEN_NULL || // encountered a text token
                            cur_token_idx == slot.n_tokens_split
                        ) {
                            break;
                        }

                        const auto * cur_chunk = input_tokens.find_chunk(cur_token_idx).get();
                        const int32_t n_free_slot = std::min<int32_t>(n_batch - batch.size(), n_share - (int32_t) (batch.size() - n_tokens_prev));
                        if (mix_mtmd && can_mix_mtmd_chunk(slot, cur_chunk, n_free_slot)) {
                            break; // added to the batch below
                        }
                        if (mix_mtmd && can_mix_mtmd_chunk(slot, cur_chunk, n_share)) {
                            // Causal chunk fits in a batch share, just not the remainder of this batch: wait instead of running solo.
                            return;
                        }

                        // process the mtmd chunk
                        // note: it submits its own decode, potentially be async
                        //       so the timing is queued and flushed on the next sync
                        metrics_pre_decode();

                        // decode on the worker thread, so we can still handle metrics tasks
                        auto embd = resolve_mtmd_embd(slot, cur_token_idx);
                        if (!embd) {
                            SLT_ERR(slot, "%s", "failed to process mtmd chunk\n");
                            send_error(slot, "failed to process mtmd chunk", ERROR_TYPE_SERVER);
                            slot.release();
                            return; // the slot is done, skip it entirely
                        }
                        size_t n_tokens_out = 0;
                        int32_t res = 0;
                        queue_tasks.yield_to_queue([&]() {
                            res = decode_mtmd_chunk(slot, cur_chunk, embd->data.data(), cur_token_idx, n_tokens_out);
                        });

                        if (res != 0) {
                            SLT_ERR(slot, "failed to process mtmd chunk, res = %d\n", res);
                            send_error(slot, "failed to process mtmd chunk", ERROR_TYPE_SERVER);
                            slot.release();
                            return; // the slot is done, skip it entirely
                        }
                        slot.media_embds.erase(cur_chunk);

                        metrics_queue_prompt(n_tokens_out);
                        slot.stats.n_prompt_processed += n_tokens_out;
                        slot.stats.update_prompt_last();

                        // add the mtmd chunk to cache
                        {
                            const auto & chunk = input_tokens.find_chunk(cur_token_idx);
                            // the chunk is already in the KV cache at this point, so we don't need to keep its data around
                            slot.prompt.tokens.push_back_placeholder(chunk.get());
                        }

                        processed_mtmd_inline = true;
                    }

                    const auto & spans = slot.task->params.message_spans;
                    const auto last_user_pos = spans.last_user_message_pos();
                    const int32_t first_user_pos = system_tokens(spans) > 0 ? system_tokens(spans) : -1; // the end of the system prompt
                    const bool dsv4_sys_ckpt  = dsv4_swa && do_checkpoint && first_user_pos > 0;
                    const int32_t n_tail_start   = ckpt_tail(input_tokens);

                    // recurrent models checkpoint at the start of the prompt batches, where it is free, and break a batch
                    // for it only at the end of the system prompt (as DS4.1), once: the next chat resumes there
                    const bool rs_ckpt = !dsv4_swa && do_checkpoint && rs_free_checkpoints();
                    int32_t rs_sys_break = -1;
                    if (rs_ckpt && first_user_pos > 0 && std::none_of(slot.prompt.checkpoints.begin(), slot.prompt.checkpoints.end(),
                            [&](const auto & ckpt) { return ckpt->n_tokens == first_user_pos; })) {
                        rs_sys_break = first_user_pos;
                    }

                    const int32_t n_decision_first = slot.task->type == SERVER_TASK_TYPE_DECISION ? slot.task->decision.pos_first() : -1;

                    // the last checkpoint for the spacing of the breaks below: the checkpoint at the start of this batch is
                    // created only after the batch is filled, but counts already (otherwise every checkpointed user message
                    // is followed by a break at the next user message, a short batch without a checkpoint)
                    int64_t ckpt_last = -1;
                    if (!dsv4_swa && !rs_ckpt) {
                        const int32_t start = slot.prompt.n_tokens();
                        const auto & checkpoints = slot.prompt.checkpoints;
                        const int64_t back = checkpoints.empty() ? -1 : checkpoints.back()->n_tokens;
                        const bool at_user = spans.is_user_start(start) &&
                            (back < 0 || start == last_user_pos || start > back + params_base.checkpoint_min_step);
                        const bool at_end = slot.task->n_tokens() - start <= 4 + n_ubatch;
                        ckpt_last = do_checkpoint && start > 0 && (at_user || at_end) ? start : back;
                    }

                    // a user message where the server breaks a batch to checkpoint its start
                    const auto ckpt_break = [&](int32_t pos, int64_t last) {
                        return (params_base.checkpoint_user_split && (pos == last_user_pos || last < 0)) ||
                               pos > std::max<int64_t>(last, 0) + params_base.checkpoint_min_step;
                    };

                    // add prompt tokens for processing in the current batch (its share with the prompts together)
                    while (slot.prompt.n_tokens() < n_end && batch.size() < n_batch &&
                            (int32_t) (batch.size() - n_tokens_prev) < n_share) {
                        // get next token to process
                        llama_token cur_tok = input_tokens[slot.prompt.n_tokens()];
                        if (cur_tok == LLAMA_TOKEN_NULL) {
                            // end of text chunk; a media chunk that fits in the remaining share continues the batch
                            const int32_t n_free_slot = std::min<int32_t>(n_batch - batch.size(), n_share - (int32_t) (batch.size() - n_tokens_prev));
                            if (!mix_mtmd || !can_mix_mtmd_chunk(slot, input_tokens.find_chunk(slot.prompt.n_tokens()).get(), n_free_slot)) {
                                break;
                            }
                            if (!add_mtmd_chunk_causal(slot, slot.prompt.n_tokens())) {
                                SLT_ERR(slot, "%s", "failed to process mtmd chunk\n");
                                // the batch must not keep the entries of a released slot
                                batch.truncate(n_tokens_prev);
                                send_error(slot, "failed to process mtmd chunk", ERROR_TYPE_SERVER);
                                slot.release();
                                return; // the slot is done, skip it entirely
                            }
                            if (rs_ckpt && slot.prompt.n_tokens() == n_tail_start) {
                                break;
                            }
                            continue;
                        }

                        // stop at the end of the shared prefix, the children are started from this state
                        if (wait_shared && slot.prompt.n_tokens() == slot.task->n_tokens_shared) {
                            break;
                        }

                        // a waiting slot copies the state from here in the next iteration
                        if (slot.prompt.n_tokens() == slot.n_tokens_split) {
                            break;
                        }

                        // the outputs of a decision are read from one batch, do not split them
                        if (slot.prompt.n_tokens() == n_decision_first && batch.size() + slot.task->n_tokens() - n_decision_first > n_batch) {
                            break;
                        }

                        // if this is an alora request with pre-invocation
                        // tokens that are not cached, we need to stop filling
                        // this batch at those pre-invocation tokens.
                        if (alora_scale > 0 && slot.prompt.n_tokens() == slot.alora_invocation_start - 1) {
                            SLT_DBG(slot, "stop prompt batch filling at (n_tokens = %d, alora_invocation_start = %d)\n", slot.prompt.n_tokens(), slot.alora_invocation_start);
                            break;
                        }

                        // embedding requires all tokens in the batch to be output;
                        // MTP also wants logits at every prompt position so the
                        // streaming hook can mirror t_h_nextn into ctx_dft.
                        add_ok &= batch.add(slot.id,
                            cur_tok,
                            /* pos       = */ slot.prompt.tokens.pos_next(),
                            /* output    = */ slot.need_embd(),
                            /* is_prompt = */ true);
                        slot.set_batch_decision(batch, slot.prompt.n_tokens());
                        slot.prompt.tokens.push_back(cur_tok);

                        // break at the last user message, or at user messages at least min step past the last checkpoint
                        // (for DeepSeek-V4.1 SWA rollback, only break once at the end of the system/tool prefix)
                        if (dsv4_swa) {
                            if (dsv4_sys_ckpt && slot.prompt.n_tokens() == first_user_pos && slot.prompt.checkpoints.empty()) {
                                // an output at the cut: the CED decoder of these rows runs in the flush of the
                                // batch, with the other slots, not on its own when the checkpoint reads the state
                                batch.set_output(batch.size() - 1, true);
                                break;
                            }
                        } else if (rs_ckpt) {
                            // and 4 tokens before the end: a regenerate resumes there (the 4 tokens run as a decode step)
                            if (slot.prompt.n_tokens() == rs_sys_break || slot.prompt.n_tokens() == n_tail_start) {
                                break;
                            }
                        } else {
                            if (do_checkpoint && spans.is_user_start(slot.prompt.n_tokens()) && ckpt_break(slot.prompt.n_tokens(), ckpt_last)) {
                                break;
                            }

                            // process the last few tokens of the prompt separately in order to allow for a checkpoint to be created.
                            // create checkpoints that many tokens before the end of the prompt:
                            //  - 4 + n_ubatch
                            //  - 4
                            // ref: https://github.com/ggml-org/llama.cpp/pull/20288
                            if (do_checkpoint) {
                                const int checkpoint_offsets[] = {4 + n_ubatch, 4}; // not static: ubatch_auto changes it

                                bool should_break = false;
                                for (int offset : checkpoint_offsets) {
                                    const int n_last = std::min(n_batch, offset);
                                    if (slot.task->n_tokens() == slot.prompt.n_tokens() + n_last) {
                                        should_break = true;
                                        break;
                                    }
                                }
                                if (should_break) {
                                    break;
                                }
                            }
                        }
                    }

                    // the number of tokens added to the batch for the current slot
                    const auto n_tokens_cur = batch.size() - n_tokens_prev;

                    const auto n_tokens_start = slot.prompt.n_tokens() - n_tokens_cur;

                    const bool near_prompt_end = slot.task->n_tokens() < slot.prompt.n_tokens() + n_ubatch;

                    const bool is_user_start = spans.is_user_start(n_tokens_start);
                    const bool is_last_user_message = n_tokens_start == last_user_pos;

                    // entire prompt has been processed
                    if (slot.prompt.n_tokens() == slot.task->n_tokens()) {
                        slot.state = SLOT_STATE_DONE_PROMPT;

                        GGML_ASSERT(batch.size() > 0);

                        // extract the logits only for the last token
                        batch.set_output(batch.size() - 1, true);

                        // and at the answer of each packed question
                        for (const int32_t pos : slot.task->decision.label_pos) {
                            batch.set_output(batch.size() - slot.task->n_tokens() + pos, true);
                        }

                        slot.stats.n_gen = 0;
                        slot.i_batch     = batch.size() - 1;

                        slot.init_sampler();
                    } else {
                        // skip ordinary mid-prompt checkpoints, unless the batch starts a user
                        // message or we are near the end of the prompt
                        if (dsv4_swa) {
                            do_checkpoint = dsv4_sys_ckpt && n_tokens_start == first_user_pos;
                        } else if (!rs_ckpt && !is_user_start && !near_prompt_end) {
                            do_checkpoint = false;
                        }
                    }

                    if (dsv4_swa) {
                        do_checkpoint = dsv4_sys_ckpt && n_tokens_start == first_user_pos;
                    }

                    const auto pos_min = llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.id);
                    const auto pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id);

                    // nothing to checkpoint yet
                    // TODO: is this check needed?
                    if (do_checkpoint && pos_min < 0) {
                        do_checkpoint = false;
                    }

                    // do not checkpoint after standalone non-causal inline mtmd decodes
                    do_checkpoint = do_checkpoint && !processed_mtmd_inline;

                    // no need to create checkpoints that are too close together, unless it's the last user message
                    do_checkpoint = do_checkpoint && (
                            slot.prompt.checkpoints.empty() ||
                            is_last_user_message || near_prompt_end ||
                            (rs_ckpt && n_tokens_start == first_user_pos) ||
                            n_tokens_start > slot.prompt.checkpoints.back()->n_tokens + params_base.checkpoint_min_step);
                    SLT_DBG(slot, "main/do_checkpoint = %s, pos_min = %d, pos_max = %d\n", do_checkpoint ? "yes" : "no", pos_min, pos_max);

                    // note: we create the checkpoint before calling llama_decode(), so the current batch is not
                    //       yet processed and therefore it is not part of the checkpoint.
                    if (do_checkpoint) {
                        create_checkpoint(slot, n_tokens_cur, pos_min, pos_max);
                    }
                }

                if (!slot_batched) {
                    slot_batched = &slot;
                }
            });
        }
    }

    // see https://github.com/ggml-org/llama.cpp/pull/29969
    // TODO @ngxson : maybe remove this once we use "mixed" batch everywhere
    bool use_mixed_batch() const {
        return !llama_get_memory(ctx_tgt) || !llama_get_causal_attn(ctx_tgt);
    }

    // set at load time, see the mmproj loading
    bool mtmd_mixed_causal = false;

    // a media chunk joins the batch of the text tokens if the model is causal on it and the whole chunk fits,
    // otherwise decode_mtmd_chunk() decodes it on its own as before
    bool can_mix_mtmd_chunk(const server_slot & slot, const mtmd_input_chunk * chunk, int32_t n_free) const {
        return mtmd_mixed_causal &&
               !mtmd_decode_use_non_causal(slot.mctx, chunk) &&
               (int32_t) mtmd_input_chunk_get_n_tokens(chunk) <= n_free;
    }

    // encode the media chunk at idx (with the following ones, if not done yet) and add its embeddings to the batch
    // returns false on error, the caller releases the slot
    bool add_mtmd_chunk_causal(server_slot & slot, size_t idx) {
        const auto & chunk = slot.task->tokens.find_chunk(idx);

        auto embd = resolve_mtmd_embd(slot, idx);
        if (!embd || !add_mtmd_chunk(slot, chunk.get(), embd->data.data(), batch)) {
            return false;
        }
        slot.media_embds.erase(chunk.get());

        SLT_DBG(slot, "media chunk at %zu (%zu tokens) added to the batch, batch size = %d\n",
                idx, mtmd_input_chunk_get_n_tokens(chunk.get()), batch.size());

        slot.prompt.tokens.push_back_placeholder(chunk.get());
        return true;
    }

    // add the rest of the prompt to the batch, the mtmd chunks are added as embeddings next to the text tokens
    // the caller makes sure that it fits in the batch
    // returns false on error, the slot is then released
    bool add_prompt_mixed(server_slot & slot) {
        const auto & input_tokens = slot.task->tokens;
        const auto n_tokens_prev = batch.size();

        while (slot.prompt.n_tokens() < slot.task->n_tokens()) {
            const auto cur_token_idx = slot.prompt.n_tokens();
            const llama_token cur_tok = input_tokens[cur_token_idx];

            if (cur_tok != LLAMA_TOKEN_NULL) {
                const bool add_ok = batch.add(slot.id,
                    cur_tok,
                    /* pos       = */ slot.prompt.tokens.pos_next(),
                    /* output    = */ slot.need_embd(),
                    /* is_prompt = */ true);
                GGML_ASSERT(add_ok);
                slot.set_batch_decision(batch, cur_token_idx);
                slot.prompt.tokens.push_back(cur_tok);
                continue;
            }

            const auto & chunk = input_tokens.find_chunk(cur_token_idx);

            auto embd = resolve_mtmd_embd(slot, cur_token_idx);
            const int32_t n_batch_before = batch.size();
            if (!embd || !add_mtmd_chunk(slot, chunk.get(), embd->data.data(), batch)) {
                SLT_ERR(slot, "%s", "failed to process mtmd chunk\n");
                // the batch must not keep the entries of a released slot
                batch.truncate(n_tokens_prev);
                send_error(slot, "failed to process mtmd chunk", ERROR_TYPE_SERVER);
                slot.release();
                return false;
            }
            // lfm3-d1: a spoken question is in the attention scope of its question
            if (!slot.task->decision.attn_scope.empty()) {
                for (int32_t i = n_batch_before; i < batch.size(); i++) {
                    batch.set_attn_scope(i, slot.task->decision.attn_scope[cur_token_idx + i - n_batch_before]);
                }
            }
            slot.media_embds.erase(chunk.get());

            slot.prompt.tokens.push_back_placeholder(chunk.get());
        }

        return true;
    }

    enum decode_status {
        DECODE_OK,
        DECODE_RETRY,
        DECODE_ABORTED,
    };

    // returns DECODE_OK = success ; DECODE_RETRY = retry with smaller batch size ; DECODE_ABORTED = aborted
    // throw std::runtime_error on fatal error
    decode_status decode(int32_t & n_batch, int32_t off) {
        SRV_DBG("n_batch (effective) = %d, off = %d\n", n_batch, off);

        metrics_pre_decode();

        if (batch.size() == 0) {
            SRV_WRN("%s", "no tokens to decode\n");

            if (++n_empty_consecutive > 3) {
                GGML_ABORT("fatal error - please provide logs and repro in %s\n", "https://github.com/ggml-org/llama.cpp/pull/20277");
            }

            return DECODE_OK; // nothing to decode
        } else {
            n_empty_consecutive = 0;
        }

        // TODO @ngxson : dft model may have different n_embd than the tgt model, so we check & reject if that's the case
        // this case is not currently used by any models, but may need to be supported in the future
        if (spec && batch.has_embd()) {
            // MTP has no separate draft model (model_dft == nullptr), it runs on the target model
            if (model_dft && llama_model_n_embd_inp(model_dft) != llama_model_n_embd_inp(model_tgt)) {
                SRV_ERR("%s", "unsupported batch.has_embd + spec case\n");
                throw std::runtime_error("unsupported batch.has_embd + spec case");
            }
        }

        bool has_output = false;
        bool has_prompt = false;
        for (int i = off; i < off + batch.view.size(); ++i) {
            has_output |= batch.tokens[i].output;
            has_prompt |= batch.tokens[i].is_prompt;
        }

        if (has_prompt != abort_cb_armed) {
            llama_set_abort_callback(ctx_tgt, has_prompt ? abort_callback_fn : nullptr, has_prompt ? this : nullptr);
            abort_cb_armed = has_prompt;
        }

        if (has_prompt) {
            decode_task_ids.clear();
            for (int i = off; i < batch.size(); ++i) {
                const auto & slot = slots[batch.tokens[i].id_slot];
                if (slot.task) {
                    const int id_task = slot.task->id;
                    if (std::find(decode_task_ids.begin(), decode_task_ids.end(), id_task) == decode_task_ids.end()) {
                        decode_task_ids.push_back(id_task);
                    }
                }
            }
            decode_task_cancelled.assign(decode_task_ids.size(), 0);
            abort_decode.store(terminating.load(std::memory_order_relaxed), std::memory_order_relaxed);
        }

        // yield to the queue, so we can still handle metrics tasks while decoding
        // note: the sync is done here too, so that the wait is also covered by the yield
        int ret = 0;
        queue_tasks.yield_to_queue([&]() {
            ret = llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch.view.get());
            if (ret == 0 && has_output) {
                llama_synchronize(ctx_tgt);
            }
        });

        decode_task_ids.clear();
        decode_task_cancelled.clear();
        abort_decode.store(terminating.load(std::memory_order_relaxed), std::memory_order_relaxed);

        if (ret != 0) {
            if (ret == 2) {
                SRV_INF("decode aborted, off = %d, n_batch = %d\n", off, n_batch);
                const bool kv_only_rollback = (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_PART && n_swa == 0);
                std::vector<int32_t> seen_slots;
                for (int i = off; i < batch.size(); ++i) {
                    const int32_t id_slot = batch.tokens[i].id_slot;
                    if (std::find(seen_slots.begin(), seen_slots.end(), id_slot) != seen_slots.end()) {
                        continue;
                    }
                    seen_slots.push_back(id_slot);
                    auto & slot = slots[id_slot];
                    const llama_pos pos_abort = batch.tokens[i].pos[0];
                    if (pos_abort <= 0) {
                        slot.prompt_clear();
                        continue;
                    }
                    if (kv_only_rollback) {
                        slot.swa_replay_idx = 0;
                        slot.swa_replay_end = 0;
                        if (!llama_memory_seq_rm(llama_get_memory(ctx_tgt), slot.id, pos_abort, -1)) {
                            slot.prompt_clear();
                            continue;
                        }
                        size_t n_unprocessed = 0;
                        for (int j = off; j < batch.size(); ++j) {
                            if (batch.tokens[j].id_slot == id_slot) {
                                ++n_unprocessed;
                            }
                        }
                        if (n_unprocessed <= slot.prompt.tokens.size()) {
                            slot.prompt.tokens.keep_first(slot.prompt.tokens.size() - n_unprocessed);
                        }
                        if (slot.prompt.tokens.pos_next() != pos_abort) {
                            slot.prompt_clear();
                        }
                        continue;
                    }

                    // recurrent / hybrid / SWA: live state is fried by the mid-ubatch abort, so restore a checkpoint or clear
                    slot.swa_replay_idx = 0;
                    slot.swa_replay_end = 0;
                    bool restored = false;
                    for (auto it = slot.prompt.checkpoints.rbegin(); it != slot.prompt.checkpoints.rend(); ++it) {
                        const auto & cur = **it;
                        if (cur.pos_max >= pos_abort || cur.n_tokens > (int64_t) slot.prompt.tokens.size()) {
                            continue;
                        }
                        common_prompt_checkpoint tmp;
                        const auto * data = ckpt_read(slot, cur, tmp);
                        if (data != nullptr && ckpt_load(slot, *data) &&
                                llama_memory_seq_rm(llama_get_memory(ctx_tgt), slot.id, cur.pos_max + 1, -1) &&
                                (ctx_dft == nullptr || llama_memory_seq_rm(llama_get_memory(ctx_dft), slot.id, cur.pos_max + 1, -1))) {
                            slot.prompt.tokens.keep_first(cur.n_tokens);
                            const llama_pos ckpt_pos_max = cur.pos_max;
                            for (auto cit = slot.prompt.checkpoints.begin(); cit != slot.prompt.checkpoints.end(); ) {
                                if ((*cit)->pos_max > ckpt_pos_max) {
                                    cit = slot.prompt.checkpoints.erase(cit);
                                } else {
                                    ++cit;
                                }
                            }
                            SLT_INF(slot, "restored context checkpoint after abort (pos_max = %d, n_tokens = %" PRId64 ")\n",
                                    ckpt_pos_max, (int64_t) slot.prompt.tokens.size());
                            restored = true;
                            break;
                        }
                    }
                    if (!restored) {
                        slot.prompt_clear();
                    }
                }
                return DECODE_ABORTED;
            }

            {
                std::string err;

                if (n_batch == 1 && ret == 1) {
                    // TODO: try to terminate only the largest active slot/sequence and continue with the rest
                    //       need to remove the tokens from the current batch too
                    err = "Context size has been exceeded.";
                }

                if (ret == -1) {
                    err = "Invalid input batch.";
                }

                if (ret < -1) {
                    // TODO: update slot state based on llama_memory_seq_pos_min() and llama_memory_seq_pos_max()
                    err = "Compute error.";
                }

                if (!err.empty()) {
                    SRV_ERR("%s off = %d, n_batch = %d, ret = %d\n", err.c_str(), off, n_batch, ret);

                    for (auto & slot : slots) {
                        if (slot.is_processing()) {
                            send_error(slot, err);
                            slot.release();

                            // note: it's complicated to keep track of how much of the current batch has been
                            //       processed before the error occurred, so we simply clear the entire context
                            slot.prompt_clear();
                        }
                    }

                    // stop, do not retry with smaller batch size
                    throw std::runtime_error(err);
                }
            }

            // retry with half the batch size to try to find a free slot in the KV cache
            if (!try_clear_idle_slots()) {
                n_batch /= 2;
            }

            SRV_WRN("failed to find free space in the KV cache, retrying with smaller batch size, off = %d, n_batch = %d, ret = %d\n", off, n_batch, ret);

            return DECODE_RETRY; // retry with the updated n_batch
        } else {
            // success, apply batch metrics
            metrics_post_decode(off, batch.view.size(), has_output);
        }

        // TODO: avoid restoring the draft context and re-evaluating the drafted tokens when not needed [TAG_SPEC_AVOID_DRAFT_REEVAL]
        //       for now, always re-evaluate for simplicity
        //       ref: https://github.com/ggml-org/llama.cpp/pull/22728#issuecomment-4400925384
        if (spec) {
            bool ok = true;
            queue_tasks.yield_to_queue([&]() {
                ok = common_speculative_process(spec.get(), batch.view);
            });

            if (!ok) {
                SRV_ERR("%s", "failed to process speculative batch\n");

                // TODO: handle error
                throw std::runtime_error("failed to process speculative batch");
            }
        }

        // handle `n_cmpl > 1` tasks - when the main prompt is processed, activate all child tasks too
        for (auto & slot : slots) {
            if (slot.state == SLOT_STATE_DONE_PROMPT && slot.task->is_parent()) {
                std::vector<server_slot *> children;
                for (auto & other : slots) {
                    if (other.state == SLOT_STATE_WAIT_OTHER && slot.task->id == other.task->id_parent) {
                        children.push_back(&other);
                    }
                }

                // all children slots should already launched by launch_slots_with_parent_task()
                // copy state to the child slots
                for (auto & child : children) {
                    SLT_TRC(slot, " - copying state to child %d\n", child->id);

                    GGML_ASSERT(child->state == SLOT_STATE_WAIT_OTHER);
                    // children with their own prompt are started at the end of the shared prefix
                    GGML_ASSERT(slot.task->n_tokens_shared == 0);

                    try {
                        slot.copy_state_to(*child);
                    } catch (const std::exception & error) {
                        // without memory for it only this answer ends, not every chat
                        fail_copy(*child, slot, error.what());
                        continue;
                    }
                    child->state = SLOT_STATE_DONE_PROMPT;
                }
            }
        }

        return DECODE_OK;
    }

    void post_decode(int32_t n_batch_tokens, int32_t off) {
        // for checking if a given batch index is inside the current sub-batch
        auto is_inside_view = [&](int32_t idx) {
            return idx >= off && idx < off + n_batch_tokens;
        };

        // TODO @ngxson : it's tricky to make sub-batch compatible with common_sampler_sample_and_accept_n,
        // so for now we will throw an error in this case: https://github.com/ggml-org/llama.cpp/issues/24840
        iterate(slots, [&](server_slot & slot) {
            for (auto & i : slot.spec_i_batch) {
                if (!is_inside_view(i)) {
                    throw std::runtime_error(string_format("speculative batch index %d is not inside the current sub-batch [%d, %d)", i, off, off + n_batch_tokens));
                }
            }
        });

        auto accept_special_token = [&](server_slot & slot, llama_token token) {
            return params_base.special ||
                slot.task->params.sampling.preserved_tokens.find(token) != slot.task->params.sampling.preserved_tokens.end();
        };

        iterate(slots, [&](server_slot & slot) {
            // optionally send prompt processing progress
            if (slot.state == SLOT_STATE_PROCESSING_PROMPT || slot.state == SLOT_STATE_DONE_PROMPT) {
                send_progress(slot);
#ifdef LLAMA_PLAYGROUND
                server_playground::get().progress(slot.prompt.n_tokens(), slot.task->n_tokens());
#endif
            }

            if (!is_inside_view(slot.i_batch)) {
                // the required token not in this sub-batch, skip
                return;
            }

            if (slot.state == SLOT_STATE_DONE_PROMPT) {
                if (slot.task->type == SERVER_TASK_TYPE_EMBEDDING) {
                    // prompt evaluated for embedding
                    send_embedding(slot, batch.view);
                    slot.release();
                    slot.i_batch = -1;
                    return;
                }

                if (slot.task->type == SERVER_TASK_TYPE_RERANK) {
                    send_rerank(slot, batch.view);
                    slot.release();
                    slot.i_batch = -1;
                    return;
                }

                if (slot.task->type == SERVER_TASK_TYPE_DECISION) {
                    send_decision(slot, batch.view, slot.i_batch - off);
                    slot.release();
                    slot.i_batch = -1;
                    return;
                }

                GGML_ASSERT(slot.task->need_sampling());

#ifdef LLAMA_PLAYGROUND
                server_playground::get().lock(slot.prompt.tokens, playground_media(slot));
                send_error(slot, "The prompt was recorded in the playground", ERROR_TYPE_UNAVAILABLE);
                slot.release();
                slot.i_batch = -1;
                return;
#endif

                // prompt evaluated for next-token prediction
                slot.state = SLOT_STATE_GENERATING;

                if (slot.can_speculate()) {
                    common_speculative_begin(spec.get(), slot.id, slot.prompt.tokens.get_text_tokens());
                }

                create_late_checkpoints(slot);

                // the end of the prompt, unless the checkpoint before its last tokens is there (a prompt that
                // continues other than the reply resumes there, the few tokens run as a decode step)
                if (std::none_of(slot.prompt.checkpoints.begin(), slot.prompt.checkpoints.end(),
                        [&](const auto & ckpt) { return slot.prompt.n_tokens() - ckpt->n_tokens <= 4; })) {
                    create_free_checkpoint(slot);
                }
            } else if (slot.state != SLOT_STATE_GENERATING) {
                return;
            }

            if (slot.can_speculate() && !slot.spec_draft.empty()) {
                return; // sample using speculative decoding
            }

            // shifted according to the current sub-batch
            const int tok_idx = slot.i_batch - off;

            llama_token id;
            {
                scoped_timer timer(t_sampl, n_sampl);
                id = common_sampler_sample(slot.smpl.get(), slot.ctx_tgt, tok_idx);
            }

            slot.i_batch = -1;

            common_sampler_accept(slot.smpl.get(), id, true);

            // here we have synchronized the llama_context (due to the sampling above), so we can do time measurement
            const int64_t t_now = ggml_time_us();

            slot.stats.n_gen += 1;

            if (slot.stats.n_gen == 1) {
                slot.stats.update_prompt_last();
                slot.t_print_last = t_now;
                slot.n_gen_last = 0;
            }

            slot.stats.update_gen_last();

            completion_token_output result;
            result.tok          = id;
            result.text_to_send = common_token_to_piece(slot.ctx_tgt, result.tok, accept_special_token(slot, result.tok));
            result.prob         = 1.0f; // TODO: set it here instead of doing inside populate_token_probs

            if (slot.task->params.sampling.n_probs > 0) {
                populate_token_probs(slot, result, slot.task->params.post_sampling_probs, params_base.special, tok_idx);
            }

            if (!process_token(result, slot)) {
                // release slot because of stop condition
                create_free_checkpoint(slot);
                slot.print_timings();
                send_final_response(slot);
                slot.release();

                return;
            }

            slot.print_timings_tg();
        });

        // speculative decoding - main model sample and accept
        iterate(slots, [&](server_slot & slot) {
            if (slot.state != SLOT_STATE_GENERATING || !slot.can_speculate() ||
                    slot.spec_draft.empty() || slot.spec_i_batch.empty()) {
                return;
            }

            // save the original draft size
            const size_t n_draft = slot.spec_draft.size();

            GGML_ASSERT(n_draft > 0);

            // batch indices of the draft tokens, used to get the token probabilities below
            auto spec_i_batch = std::move(slot.spec_i_batch);
            for (auto & idx : spec_i_batch) {
                idx -= off;
            }

            // verify and try to accept the draft
            {
                common_sampler_ptr smpl_save(common_sampler_clone(slot.smpl.get()));

                GGML_ASSERT(spec_i_batch.size() == n_draft + 1);
                GGML_ASSERT(slot.spec_draft_q.empty() || (slot.spec_draft_q.size() == slot.spec_draft.size()));
                const auto & synth_probs = common_speculative_get_synth_probs(spec.get());

                // drafters that fill no distribution fall back here
                const bool use_rejection = slot.use_spec_rejection() && !slot.spec_draft_q.empty();

                std::vector<llama_token> accepted;
                if (!synth_probs.empty()) {
                    // synthetic acceptance replaces verification entirely, so it comes first
                    accepted = server_sample_and_accept_synth(
                            slot.smpl.get(), slot.ctx_tgt, spec_i_batch, slot.spec_draft,
                            synth_probs, slot.spec_synth_rng, slot.spec_is_replay);
                } else if (slot.spec_is_replay) {
                    accepted = server_accept_replay(slot.smpl.get(), slot.ctx_tgt, spec_i_batch, slot.spec_draft);
                } else if (use_rejection) {
                    accepted = common_sampler_sample_and_accept_n_rejection(slot.smpl.get(), slot.ctx_tgt, spec_i_batch, slot.spec_draft, slot.spec_draft_q);
                } else {
                    accepted = common_sampler_sample_and_accept_n(slot.smpl.get(), slot.ctx_tgt, spec_i_batch, slot.spec_draft);
                }

                GGML_ASSERT(accepted.size() >= 1);

                const uint32_t n_rollback = slot.spec_draft.size() + 1 - accepted.size();

                // the recurrent snapshots are only guaranteed for batches of up to n_rs_seq + 1 tokens, so a longer draft uses its checkpoint
                const bool use_ckpt_tgt =
                    ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
                    (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS && n_draft > llama_n_rs_seq(ctx_tgt));

                // check for partial draft acceptance
                if (n_rollback > 0) {
                    if (use_ckpt_tgt) {
                        if (trace > 0) {
                            SLT_INF(slot, "accepted %2zu/%2zu draft tokens (restore checkpoint)\n", accepted.size() - 1, slot.spec_draft.size());
                        }

                        // partial acceptance is not supported by the context -> truncate the draft and restore the state
                        slot.spec_is_replay = true;
                        slot.spec_draft = std::move(accepted);

                        const auto & ckpt = slot.spec_ckpt;

                        SLT_DBG(slot, "restoring speculative checkpoint (pos_min = %d, pos_max = %d, size = %zu)\n", ckpt.pos_min, ckpt.pos_max, ckpt.size());

                        GGML_ASSERT(ckpt.load_tgt(slot.ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));

                        if (slot.ctx_dft) {
                            GGML_ASSERT(ckpt.load_dft(slot.ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
                        }

                        slot.mem.seq_rm(slot.id, ckpt.pos_max + 1, -1);

                        slot.prompt.tokens.keep_first(ckpt.n_tokens);
                        common_sampler_copy(smpl_save.get(), slot.smpl.get());

                        return;
                    }
                }

                if (trace > 0) {
                    SLT_INF(slot, "accepted %2zu/%2zu draft tokens\n", accepted.size() - 1, n_draft);
                }

                common_speculative_accept(spec.get(), slot.id, accepted.size() - 1);

                slot.spec_draft = std::move(accepted);
            }

            const auto ids = std::move(slot.spec_draft);

            size_t n_accepted = ids.size() - 1;
            if (slot.spec_is_replay && n_accepted > 0) {
                n_accepted--;
            }
            slot.spec_is_replay = false;

            {
                llama_monitor_event ev = {};
                ev.type  = LLAMA_MONITOR_EV_DRAFT;
                ev.flags = (uint16_t) slot.id;
                ev.t_us  = llama_monitor_now_us();
                ev.n[0]  = (int32_t) n_draft;
                ev.n[1]  = (int32_t) n_accepted;
                llama_monitor_emit(slot.ctx_tgt, &ev);
            }

            slot.stats.update_gen_last();

            // update how many tokens out of those tested were accepted
            slot.stats.n_draft_accepted += n_accepted;
            slot.stats.n_draft_verif_steps += 1;

            auto & n_accepted_per_pos = slot.n_accepted_per_pos;
            if (n_accepted_per_pos.empty()) {
                n_accepted_per_pos.resize(common_speculative_n_max(spec.get()), 0);
            }
            for (size_t i = 0; i < n_accepted && i < n_accepted_per_pos.size(); ++i) {
                n_accepted_per_pos[i]++;
            }

            // add accepted tokens to the prompt
            slot.prompt.tokens.keep_first(slot.prompt.n_tokens() - n_draft);
            slot.prompt.tokens.insert({ids.begin(), ids.end() - 1});

            slot.sampled = ids.back(); // last accepted token
            SLT_DBG(slot, "add accepted tokens: sampled=%d, ids.size=%zu, n_draft=%zu\n", slot.sampled, ids.size(), n_draft);

            slot.mem.seq_rm(slot.id, slot.prompt.tokens.pos_next(), -1);

            for (size_t i = 0; i < ids.size(); ++i) {
                completion_token_output result;

                result.tok          = ids[i];
                result.text_to_send = common_token_to_piece(slot.ctx_tgt, result.tok, accept_special_token(slot, result.tok));
                result.prob         = 1.0f; // set later

                // post_sampling_probs is not supported with speculative decoding
                if (slot.task->params.sampling.n_probs > 0 && !slot.task->params.post_sampling_probs) {
                    populate_token_probs(slot, result, false, params_base.special, spec_i_batch[i]);
                }

                slot.stats.n_gen += 1;

                if (!process_token(result, slot)) {
                    create_free_checkpoint(slot);
                    slot.print_timings();
                    send_final_response(slot);
                    slot.release();

                    return;
                }
            }

            slot.print_timings_tg();

            SLT_DBG(slot, "accepted %d/%d draft tokens, new n_tokens = %d\n", (int) n_accepted, (int) n_draft, slot.prompt.n_tokens());
        });
    }

    // context size of a single slot, capped by --kv-unified-per-slot and by the training context of the model
    int n_ctx_slot() const {
        int res = llama_n_ctx_seq(ctx_tgt);

        if (params_base.kv_unified_per_slot > 0) {
            res = std::min(res, params_base.kv_unified_per_slot);
        }

        return std::min(res, llama_model_n_ctx_train(model_tgt));
    }

    server_response_reader get_response_reader() {
        return server_response_reader(queue_tasks, queue_results, HTTP_POLLING_SECONDS);
    }

    //
    // metrics helpers
    //

    // call before submitting a decode, so that the queued prompt stats can be timed
    void metrics_pre_decode() {
        t_decode_start = ggml_time_us();
    }

    // the batch is submitted, but its compute may not be done yet
    void metrics_queue_prompt(uint64_t n_tokens) {
        if (n_tokens == 0) {
            return;
        }
        if (n_prompt_queued == 0) {
            t_prompt_start = t_decode_start;
        }
        n_prompt_queued += n_tokens;
    }

    // call only after the context is synchronized, otherwise the time is meaningless
    void metrics_flush_prompt() {
        if (n_prompt_queued == 0) {
            return;
        }
        metrics.add_prompt(n_prompt_queued, ggml_time_us() - t_prompt_start);
        n_prompt_queued = 0;
    }

    // has_output is computed by the caller, which also already synchronized the context if it is set
    void metrics_post_decode(int32_t off, int32_t n_tokens, bool has_output) {
        metrics.n_decode++;
        for (const auto & slot : slots) {
            if (slot.is_processing()) {
                metrics.n_busy_slots++;
            }
            metrics.n_tokens_max = std::max(metrics.n_tokens_max, (uint64_t) slot.prompt.n_tokens());
        }

        // apply enqueued prompt tokens stats
        // note: a slot can be released before we get here, which clears its stats
        //       the tokens were still computed, counted in the global metrics, not in slot
        uint64_t n_prompt_tokens = 0;

        for (int i = off; i < off + n_tokens; ++i) {
            const auto & t = batch.tokens[i];

            if (!t.is_prompt || t.is_swa_replay) {
                continue; // generated and SWA replay tokens are not new prompt progress
            }

            n_prompt_tokens++;

            auto & slot = slots[t.id_slot];
            if (slot.stats.is_set()) {
                slot.stats.n_prompt_processed++;
            }
        }

        metrics_queue_prompt(n_prompt_tokens);

        if (has_output) {
            // the context is already synchronized, so the timings are correct
            metrics_flush_prompt();
        }

        // advance the prompt timing of the slots that had tokens in this batch
        // note: a second pass, it must run after the sync to reflect the compute
        const int64_t t_now = ggml_time_us();
        for (int i = off; i < off + n_tokens; ++i) {
            const auto & t = batch.tokens[i];
            auto & slot = slots[t.id_slot];
            if (t.is_prompt && slot.stats.is_set()) {
                slot.stats.set_prompt_last(t_now);
            }
        }
    }

    // flush any queued prompt metrics if all slots are now idle
    void metrics_flush_idle() {
        if (n_prompt_queued == 0) {
            return;
        }

        llama_synchronize(ctx_tgt);
        metrics_flush_prompt();
    }

    void metrics_on_prediction(const server_slot & slot) {
        const uint64_t t_us    = slot.stats.t_gen_us();
        const uint64_t n       = slot.stats.n_gen;
        const uint64_t n_steps = slot.stats.n_gen_steps();

        metrics.predict       .add(n, n_steps, t_us);
        metrics.predict_bucket.add(n, n_steps, t_us);

        metrics.n_draft_tokens      += slot.stats.n_draft_tokens;
        metrics.n_draft_accepted    += slot.stats.n_draft_accepted;
        metrics.n_draft_verif_steps += slot.stats.n_draft_verif_steps;

        auto & dst = metrics.n_accepted_per_pos;
        const auto & src = slot.n_accepted_per_pos;

        if (dst.size() < src.size()) {
            dst.resize(src.size(), 0);
        }
        for (size_t i = 0; i < src.size(); i++) {
            dst[i] += src[i];
        }
    }
};

//
// server_context (public API)
//

server_context::server_context() : impl(new server_context_impl()) {}
server_context::~server_context() = default;

bool server_context::load_model(common_params & params) {
    return impl->load_model(params);
}

void server_context::start_loop() {
    auto & params = impl->params_base;
    impl->queue_tasks.start_loop(params.sleep_idle_seconds * 1000);
    impl->flush_disk_cache();
}

void server_context::terminate() {
    impl->terminating.store(true, std::memory_order_relaxed);
    impl->abort_decode.store(true, std::memory_order_relaxed);
    impl->queue_tasks.terminate();
    impl->queue_results.terminate();
}

llama_context * server_context::get_llama_context() const {
    return impl->ctx_tgt;
}

std::string server_context::prefill_timing_json() {
    return impl->prefill_timing_json();
}

bool server_context::with_llama_context(const std::function<void(llama_context *, uint64_t, bool)> & fn) {
    std::lock_guard<std::mutex> lock(impl->mutex_ctx_pub);
    if (!impl->ctx_pub) {
        return false;
    }
    fn(impl->ctx_pub, impl->ctx_generation, impl->is_gpu_suspended());
    return true;
}

server_response_reader server_context::get_response_reader() {
    return impl->get_response_reader();
}

server_context_meta server_context::get_meta() const {
    auto bos_id = llama_vocab_bos(impl->vocab);
    auto eos_id = llama_vocab_eos(impl->vocab);
    auto bos_token_str = bos_id != LLAMA_TOKEN_NULL ? common_token_to_piece(impl->ctx_tgt, bos_id, true) : "";
    auto eos_token_str = eos_id != LLAMA_TOKEN_NULL ? common_token_to_piece(impl->ctx_tgt, eos_id, true) : "";

    const char * ftype_name = llama_ftype_name(llama_model_ftype(impl->model_tgt));

    std::vector<std::string> tts_voices;
    if (impl->mctx) {
        for (int32_t i = 0; i < mtmd_gen_audio_get_info(impl->mctx).n_voices; i++) {
            tts_voices.push_back(mtmd_gen_audio_voice_name(impl->mctx, i));
        }
    }

    return server_context_meta {
        /* build_info              */ std::string(llama_build_info()),
        /* model_name              */ impl->model_name,
        /* model_aliases           */ impl->model_aliases,
        /* model_tags              */ impl->model_tags,
        /* model_path              */ impl->params_base.model.path,
        /* model_output_modalities */ server_model_output_modalities(impl->model_tgt, impl->has_cap_chat(), impl->has_cap_tts()),
        /* has_mtmd                */ impl->mctx != nullptr,
        /* has_inp_image           */ impl->chat_params.allow_image,
        /* has_inp_audio           */ impl->chat_params.allow_audio,
        /* has_inp_video           */ impl->chat_params.allow_video,
        /* has_cap_chat            */ impl->has_cap_chat(),
        /* has_cap_tts             */ impl->has_cap_tts(),
        /* has_audio_stream        */ impl->mtmd_cap.audio_stream,
        /* tts_voices              */ std::move(tts_voices),
        /* json_ui_settings        */ impl->json_ui_settings,
        /* slot_n_ctx              */ impl->n_ctx_slot(),
        /* n_ubatch                */ (int) llama_n_ubatch(impl->ctx_tgt),
        /* pooling_type            */ llama_pooling_type(impl->ctx_tgt),

        /* chat_params             */ impl->chat_params,
        /* chat_template_caps      */ common_chat_templates_get_caps(impl->chat_params.tmpls.get()),

        /* bos_token_str           */ bos_token_str,
        /* eos_token_str           */ eos_token_str,
        /* fim_pre_token           */ llama_vocab_fim_pre(impl->vocab),
        /* fim_sub_token           */ llama_vocab_fim_suf(impl->vocab),
        /* fim_mid_token           */ llama_vocab_fim_mid(impl->vocab),
        /* fim_pad_token           */ llama_vocab_fim_pad(impl->vocab),
        /* fim_rep_token           */ llama_vocab_fim_rep(impl->vocab),
        /* fim_sep_token           */ llama_vocab_fim_sep(impl->vocab),

        /* logit_bias_eog          */ impl->params_base.sampling.logit_bias_eog,

        /* model_vocab_type        */ llama_vocab_type(impl->vocab),
        /* model_vocab_n_tokens    */ llama_vocab_n_tokens(impl->vocab),
        /* model_n_ctx_train       */ llama_model_n_ctx_train(impl->model_tgt),
        /* model_n_embd_inp        */ llama_model_n_embd(impl->model_tgt),
        /* model_n_params          */ llama_model_n_params(impl->model_tgt),
        /* model_size              */ llama_model_size(impl->model_tgt),
        /* model_ftype             */ ftype_name,
    };
}

// generator-like API for HTTP response generation
// may have bypass_sleep = true if the task does not use ctx_server
struct server_res_generator : server_res_spipe {
    server_response_reader rd;
    server_queue * queue_awake = nullptr; // set while this response keeps the server awake
    server_res_generator(server_queue & queue_tasks, server_response & queue_results, int sleep_idle_seconds, bool bypass_sleep = false)
            : rd(queue_tasks, queue_results, HTTP_POLLING_SECONDS) {
        // fast path in case sleeping is disabled
        bypass_sleep |= sleep_idle_seconds < 0;
        if (!bypass_sleep) {
            queue_tasks.wait_until_no_sleep();
            queue_awake = &queue_tasks;
        }
    }
    ~server_res_generator() {
        if (queue_awake) {
            queue_awake->release_inflight();
        }
    }
    void ok(const json & response_data) {
        status = 200;
        data = safe_json_to_str(response_data);
    }
    void error(const json & error_data) {
        status = json_value(error_data, "code", 500);
        data = safe_json_to_str({{ "error", error_data }});
    }
};

void server_context::set_state_callback(server_state_callback_t callback) {
    impl->callback_state = std::move(callback);
}

void server_context::set_video_decoder(const mtmd_helper_video_decoder * decoder) {
    impl->init_opt.video_params.decoder = decoder;
}

//
// server_routes
//

std::unique_ptr<server_res_generator> server_routes::handle_completions_impl(
            const server_http_req & req,
            server_task_type type,
            const json & data,
            const std::vector<raw_buffer> & files,
            task_response_type res_type,
            const common_chat_session & chat_session) {
    GGML_ASSERT(type == SERVER_TASK_TYPE_COMPLETION || type == SERVER_TASK_TYPE_INFILL);

    auto res = create_response();
    auto completion_id = gen_chatcmplid();
    auto & rd = res->rd;
    auto & params = this->params;

    res->set_req(&req); // will also set spipe if needed

    if (!ctx_server.has_cap_chat()) {
        res->error(format_error_response("this server does not support chat/completions", ERROR_TYPE_NOT_SUPPORTED));
        return res;
    }

    int32_t sse_ping_interval = params.sse_ping_interval;

    try {
        std::vector<server_task> tasks;

        const auto & prompt = data.at("prompt");
        // TODO: this log can become very long, put it behind a flag or think about a more compact format
        //SRV_DBG("Prompt: %s\n", prompt.is_string() ? prompt.get<std::string>().c_str() : prompt.dump(2).c_str());

        if (!params.path_prompts_log_dir.empty()) {
            const auto file_path = std::filesystem::path(params.path_prompts_log_dir) / string_format("%012" PRId64 ".txt", ggml_time_ms());
            std::ofstream f(file_path);
            if (f) {
                f << (prompt.is_string() ? prompt.get<std::string>().c_str() : prompt.dump(2).c_str());
            } else {
                SRV_ERR("failed to create %s\n", file_path.string().c_str());
            }
        }

        // process prompt
        std::vector<server_tokens> inputs;

        if (data.contains("kv_append")) {
            // appended to the state of a slot, so without BOS; the prompt is the part after the reply marker
            inputs = tokenize_input_prompts(ctx_server.vocab, ctx_server.mctx, prompt, false, true, ctx_server.init_opt);
        } else if (chat_session.has_template()) {
            // OAI compatible chat path, the session holds the rendered prompt split into template and user input parts
            inputs.push_back(tokenize_chat_prompt(ctx_server.vocab, ctx_server.mctx, chat_session, files, params.chat_input_special, ctx_server.init_opt));
        } else if (res_type != TASK_RESPONSE_TYPE_NONE && ctx_server.mctx != nullptr) {
            // OAI compatible path with MTMD and a raw prompt string. TODO It can be moved to the path below.
            inputs.push_back(process_mtmd_prompt(ctx_server.mctx, prompt.get<std::string>(), files, ctx_server.init_opt));
        } else {
            // Everything else, including multimodal completions.
            inputs = tokenize_input_prompts(ctx_server.vocab, ctx_server.mctx, prompt, true, true, ctx_server.init_opt);
        }

        // tasks.reserve(inputs.size()); // TODO: this is inaccurate due to child tasks

        for (size_t i = 0; i < inputs.size(); i++) {
            // the cross attention reads the output of one encode, a long audio gives one media chunk per segment
            // TODO: one task per media chunk, then join the transcripts
            if (ctx_server.is_enc_dec && inputs[i].n_media() > 1) {
                throw std::invalid_argument("this encoder-decoder model takes a single media chunk, the audio may be too long");
            }

            server_task task = server_task(type);

            task.id = rd.get_new_id();

            task.tokens = std::move(inputs[i]);
            task.params = server_schema::eval_llama_cmpl_schema(
                    ctx_server.vocab,
                    params,
                    meta->logit_bias_eog,
                    data);

            if (!data.contains("kv_append")) { // kv_append: raw content, see oaicompat_chat_params_parse()
                task.apply_chat_session(chat_session);
            }

            task.id_slot = json_value(data, "id_slot", -1);
            sse_ping_interval = task.params.sse_ping_interval;

            if (!task.params.kv_append.empty() && (task.params.n_cmpl > 1 || inputs.size() > 1)) {
                throw std::invalid_argument("kv_append continues one slot state, it takes one prompt and one completion");
            }

            // OAI-compat
            task.params.res_type          = res_type;
            task.params.oaicompat_cmpl_id = completion_id;
            task.params.oaicompat_model   = meta->model_name;

            // prepare child tasks
            if (task.params.n_cmpl > 1) {
                int n_children = task.params.n_cmpl - 1;
                for (int j = 0; j < n_children; j++) {
                    task.add_child(task.id, rd.get_new_id());
                }
            }

            tasks.push_back(std::move(task));
        }

        // kv_append: raw content, the template's parser would read the reply from its own generation prompt
        rd.post_tasks(std::move(tasks), data.contains("kv_append") ? common_chat_session() : chat_session);
    } catch (const std::exception & e) {
        res->error(format_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    bool stream = json_value(data, "stream", false);

    if (!stream) {
        // non-stream, wait for the results
        auto all_results = rd.wait_for_all(req.should_stop);
        if (all_results.is_terminated) {
            return res; // connection is closed
        } else if (all_results.error) {
            res->error(all_results.error->to_json());
            return res;
        } else {
            json arr = json::array();
            for (auto & res : all_results.results) {
                GGML_ASSERT(dynamic_cast<server_task_result_cmpl_final*>(res.get()) != nullptr);
                arr.push_back(res->to_json());
            }
            GGML_ASSERT(!arr.empty() && "empty results");
            if (arr.size() == 1) {
                // if single request, return single object instead of array
                res->ok(arr[0]);
            } else if (res_type == TASK_RESPONSE_TYPE_OAI_CHAT || res_type == TASK_RESPONSE_TYPE_OAI_CMPL) {
                // if multiple results in OAI format, we need to re-format them
                json & usage   = arr[0]["usage"];
                json & choices = arr[0]["choices"];
                for (size_t i = 1; i < arr.size(); i++) {
                    choices.push_back(std::move(arr[i]["choices"][0]));
                }

                // OAI counts generated tokens across all choices
                int64_t n_completion_tokens = 0;
                for (auto & item : arr) {
                    n_completion_tokens += item["usage"]["completion_tokens"].get<int64_t>();
                }
                usage["completion_tokens"] = n_completion_tokens;
                usage["total_tokens"]      = usage["prompt_tokens"].get<int64_t>() + n_completion_tokens;

                res->ok(arr[0]);
            } else {
                // multi-results, non-OAI compat
                res->ok(arr);
            }
        }
    } else {
        // in streaming mode, the first error must be treated as non-stream response
        // this is to match the OAI API behavior
        // ref: https://github.com/ggml-org/llama.cpp/pull/16486#discussion_r2419657309
        auto first_result = rd.next(req.should_stop);
        if (first_result == nullptr) {
            GGML_ASSERT(req.should_stop());
            return res; // connection is closed
        }

        if (first_result->is_error()) {
            res->error(first_result->to_json());
            return res;
        }

        GGML_ASSERT(
            dynamic_cast<server_task_result_cmpl_partial*>(first_result.get()) != nullptr ||
            dynamic_cast<server_task_result_cmpl_final*>  (first_result.get()) != nullptr
        );

        // next responses are streamed
        // to be sent immediately
        json first_result_json = first_result->to_json();
        if (first_result_json == nullptr) {
            res->data = ""; // simply send HTTP headers and status code
        } else if (res_type == TASK_RESPONSE_TYPE_ANTHROPIC) {
            res->data = format_anthropic_sse(first_result_json);
        } else if (res_type == TASK_RESPONSE_TYPE_OAI_RESP) {
            res->data = format_oai_resp_sse(first_result_json);
        } else {
            res->data = format_oai_sse(first_result_json);
        }
        res->status = 200;
        res->content_type = "text/event-stream";
        res->set_next([res_this = res.get(), res_type, sse_ping_interval](std::string & output) -> bool {
            static auto format_error = [](task_response_type res_type, const json & res_json) {
                if (res_type == TASK_RESPONSE_TYPE_ANTHROPIC) {
                    return format_anthropic_sse({
                        {"event", "error"},
                        {"data", res_json},
                    });
                } else {
                    return format_oai_sse(json {{ "error", res_json }});
                }
            };

            auto effective_should_stop = [&res_this]() {
                return res_this->should_stop();
            };

            try {
                if (effective_should_stop()) {
                    SRV_DBG("%s", "stopping streaming due to should_stop condition\n");
                    return false; // should_stop condition met
                }

                if (!res_this->data.empty()) {
                    // flush the first chunk
                    output = std::move(res_this->data);
                    res_this->data.clear();
                    return true;
                }

                server_response_reader & rd = res_this->rd;

                // check if there is more data
                if (!rd.has_next()) {
                    switch (res_type) {
                        case TASK_RESPONSE_TYPE_NONE:
                        case TASK_RESPONSE_TYPE_OAI_RESP:
                        case TASK_RESPONSE_TYPE_ANTHROPIC:
                            output = "";
                            break;

                        default:
                            output = "data: [DONE]\n\n";
                            break;
                    }
                    SRV_DBG("%s", "all results received, terminating stream\n");
                    return false; // no more data, terminate
                }

                // receive subsequent results
                bool timeout = false;
                int64_t start_time = ggml_time_ms();
                auto result = rd.next([&timeout, &start_time, sse_ping_interval, &effective_should_stop]() {
                    if (effective_should_stop()) {
                        return true; // should_stop condition met
                    } else if (sse_ping_interval > 0 && ggml_time_ms() - start_time > (int64_t)sse_ping_interval * 1000) {
                        timeout = true;
                        return true; // timeout
                    }
                    return false;
                });

                if (timeout) {
                    // some clients may time out (e.g. undici) will time out if no data is received for a while, so we need to send a ping to keep the connection alive
                    SRV_DBG("%s", "sending SSE ping\n");
                    output = ":\n\n";
                    return true;
                }

                if (result == nullptr) {
                    SRV_DBG("%s", "stopping streaming due to should_stop condition\n");
                    GGML_ASSERT(effective_should_stop());
                    return false; // should_stop condition met
                }

                // send the results
                if (result->is_error()) {
                    json res_json = result->to_json();
                    output = format_error(res_type, res_json);
                    SRV_DBG("%s", "error received during streaming, terminating stream\n");
                    return false; // terminate on error
                } else {
                    GGML_ASSERT(
                        dynamic_cast<server_task_result_cmpl_partial*>(result.get()) != nullptr
                        || dynamic_cast<server_task_result_cmpl_final*>(result.get()) != nullptr
                    );
                    json res_json = result->to_json();
                    if (res_type == TASK_RESPONSE_TYPE_ANTHROPIC) {
                        output = format_anthropic_sse(res_json);
                    } else if (res_type == TASK_RESPONSE_TYPE_OAI_RESP) {
                        output = format_oai_resp_sse(res_json);
                    } else {
                        output = format_oai_sse(res_json);
                    }
                }

                // has next data, continue
                return true;

            } catch (const std::exception & e) {
                json error_json = format_error_response(e.what(), ERROR_TYPE_SERVER);
                output = format_error(res_type, error_json);

                // terminate on exception
                return false;
            }
        });
    }

    return res;
}

std::unique_ptr<server_res_generator> server_routes::create_response(bool bypass_sleep) {
    return std::make_unique<server_res_generator>(queue_tasks, queue_results, params.sleep_idle_seconds, bypass_sleep);
}

server_routes::server_routes(const common_params & params, server_context & ctx_server)
        : params(params),
          ctx_server(*ctx_server.impl),
          queue_tasks(ctx_server.impl->queue_tasks),
          queue_results(ctx_server.impl->queue_results) {
    init_routes();

    // note: this must be registered before load_model()
    //       so that on sleep phase, the callback is called before ctx is destroyed
    queue_tasks.on_sleeping_state([this](bool is_sleeping) {
        update_cached_responses(is_sleeping);
    });
}

static json get_res_model_info(const server_context_meta & meta) {
    // note: do NOT use ctx_server here, otherwise it's not possible to use this during sleep

    return {
        {"id",       meta.model_name},
        {"aliases",  meta.model_aliases},
        {"tags",     meta.model_tags},
        {"object",   "model"},
        {"architecture", server_model_architecture_json(
            meta.has_inp_image,
            meta.has_inp_audio,
            meta.has_inp_video,
            meta.model_output_modalities)},
        {"created",  std::time(0)},
        {"owned_by", "llamacpp"},
        {"meta",     {
            {"vocab_type",  meta.model_vocab_type},
            {"n_vocab",     meta.model_vocab_n_tokens},
            {"n_ctx",       meta.slot_n_ctx},
            {"n_ctx_train", meta.model_n_ctx_train},
            {"n_embd",      meta.model_n_embd_inp},
            {"n_params",    meta.model_n_params},
            {"size",        meta.model_size},
            {"ftype",       meta.model_ftype},
        }},
    };
}

static json get_res_models(const server_context_meta & meta) {
    // note: do NOT use ctx_server here, otherwise it's not possible to use this during sleep

    return json{
        {"models", json::array({
            {
                {"name",  meta.model_name},
                {"model", meta.model_name},
                {"modified_at", ""},
                {"size", ""},
                {"digest", ""}, // dummy value, llama.cpp does not support managing model file's hash
                {"type", "model"},
                {"description", ""},
                {"tags", json::array({""})},
                {"capabilities", meta.has_mtmd ? json::array({"completion","multimodal"}) : json::array({"completion"})},
                {"parameters", ""},
                {"details", {
                    {"parent_model", ""},
                    {"format", "gguf"},
                    {"family", ""},
                    {"families", json::array({""})},
                    {"parameter_size", ""},
                    {"quantization_level", ""}
                }}
            }
        })},
        {"object", "list"},
        {"data", json::array({
            get_res_model_info(meta),
        })}
    };
}

static json get_res_props(const server_context_meta & meta, const common_params & params, bool is_sleeping) {
    // note: do NOT use ctx_server here, otherwise it's not possible to use this during sleep

    task_params tparams;
    tparams.sampling = params.sampling;
    json default_generation_settings_for_props = json {
        { "params", tparams.to_json(true) },
        { "n_ctx",  meta.slot_n_ctx },
    };

    std::string tmpl_default = common_chat_templates_source(meta.chat_params.tmpls.get(), "");
    std::string tmpl_tools   = common_chat_templates_source(meta.chat_params.tmpls.get(), "tool_use");

    json props = {
        { "default_generation_settings", default_generation_settings_for_props },
        { "total_slots",                 params.n_parallel },
        { "model_alias",                 meta.model_name },
        { "model_ftype",                 meta.model_ftype },
        { "model_path",                  meta.model_path },
        { "modalities",                  json {
            {"vision", meta.has_inp_image},
            {"video",  meta.has_inp_video},
            {"audio",  meta.has_inp_audio},
        } },
        { "media_marker",                get_media_marker() },
        { "endpoint_slots",              params.endpoint_slots },
        { "endpoint_props",              params.endpoint_props },
        { "endpoint_metrics",            params.endpoint_metrics },
        { "ui",                          params.ui },
        { "ui_settings",                 meta.json_ui_settings },
        { "chat_template",               tmpl_default },
        { "chat_template_caps",          meta.chat_template_caps },
        { "bos_token",                   meta.bos_token_str },
        { "eos_token",                   meta.eos_token_str },
        { "build_info",                  meta.build_info },
        { "is_sleeping",                 is_sleeping },
        { "cors_proxy_enabled",          params.ui_mcp_proxy },
    };

    if (!params.server_connect_code.empty()) {
        props["connect_code"] = params.server_connect_code;
    }
    if (!meta.tts_voices.empty()) {
        props["voices"] = meta.tts_voices;
    }
    if (params.use_jinja) {
        if (!tmpl_tools.empty()) {
            props["chat_template_tool_use"] = tmpl_tools;
        }
    }

    return props;
}

json server_routes::get_model_info() const {
    return get_res_model_info(*meta);
}

// body of /tts and /v1/audio/speech; multipart form fields arrive as strings, the numeric and boolean params get their types back
static json parse_tts_body(const server_http_req & req) {
    json body = json::parse(req.body);
    for (const char * k : { "top_k", "n_predict", "max_tokens", "seed", "flow_steps" }) {
        if (body.contains(k) && body[k].is_string()) {
            body[k] = std::stoll(body[k].get<std::string>());
        }
    }
    for (const char * k : { "top_p", "temperature", "repeat_penalty", "repetition_penalty", "speed", "loudness", "cfg_scale" }) {
        if (body.contains(k) && body[k].is_string()) {
            body[k] = std::stof(body[k].get<std::string>());
        }
    }
    if (body.contains("stream") && body["stream"].is_string()) {
        body["stream"] = body["stream"] == "true";
    }
    return body;
}

void server_routes::init_routes() {
    // IMPORTANT: all lambda functions must start with create_response()
    // this is to ensure that the server_res_generator can handle sleeping case correctly

    this->get_health = [this](const server_http_req &) {
        // error and loading states are handled by middleware
        auto res = create_response(true);

        // this endpoint can be accessed during sleeping
        // the next LOC is to avoid someone accidentally use ctx_server
        bool ctx_server; // do NOT delete this line
        GGML_UNUSED(ctx_server);

        res->ok({{"status", "ok"}});
        return res;
    };

    this->get_metrics = [this](const server_http_req & req) {
        auto res = create_response(true);
        if (!params.endpoint_metrics) {
            res->error(format_error_response("This server does not support metrics endpoint. Start it with `--metrics`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // render response using cached_metrics
        auto use_cached_metrics = [&]() {
            std::unique_lock<std::mutex> lock(mutex_cache);
            res->headers["Process-Start-Time-Unix"] = std::to_string(cached_metrics.t_start);
            server_task_result_metrics tmp;
            tmp.metrics = cached_metrics;
            res->content_type = "text/plain; version=0.0.4";
            res->status = 200;
            res->data = tmp.to_metrics();
            // the gauges are averaged over the window between two scrapes
            cached_metrics.reset_bucket();
            should_reset_buckets = true;
        };

        if (queue_tasks.is_sleeping()) {
            use_cached_metrics();

        } else {
            // request slots data using task queue
            {
                server_task task(SERVER_TASK_TYPE_METRICS);
                task.id = res->rd.get_new_id();
                // the gauges are averaged over the window between two scrapes
                task.metrics_reset_bucket = true;
                res->rd.post_task(std::move(task), true); // high-priority task
            }

            // a task posted right before sleeping is never processed, do not wait for it
            auto result = res->rd.next([&]{
                return req.should_stop() || queue_tasks.is_sleeping();
            });
            if (!result) {
                if (!req.should_stop()) {
                    use_cached_metrics();
                }
                return res;
            }

            if (result->is_error()) {
                res->error(result->to_json());
                return res;
            }

            auto res_task = dynamic_cast<server_task_result_metrics*>(result.get());
            GGML_ASSERT(res_task != nullptr);

            res->headers["Process-Start-Time-Unix"] = std::to_string(res_task->metrics.t_start);
            res->content_type = "text/plain; version=0.0.4";
            res->status = 200;
            res->data = res_task->to_metrics();
        }

        return res;
    };

    this->get_slots = [this](const server_http_req & req) {
        auto res = create_response();
        if (!params.endpoint_slots) {
            res->error(format_error_response("This server does not support slots endpoint. Start it with `--slots`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // request slots data using task queue
        {
            server_task task(SERVER_TASK_TYPE_SLOT_GET);
            task.id = res->rd.get_new_id();
            res->rd.post_task(std::move(task), true); // high-priority task
        }

        // get the result
        auto result = res->rd.next(req.should_stop);
        if (!result) {
            // connection was closed
            GGML_ASSERT(req.should_stop());
            return res;
        }

        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }

        auto * res_task = dynamic_cast<server_task_result_slots*>(result.get());
        GGML_ASSERT(res_task != nullptr);

        // optionally return "fail_on_no_slot" error
        if (!req.get_param("fail_on_no_slot").empty()) {
            if (res_task->n_idle_slots == 0) {
                res->error(format_error_response("no slot available", ERROR_TYPE_UNAVAILABLE));
                return res;
            }
        }

        res->ok(res_task->to_json());
        return res;
    };

    auto gpu_control = [this](const server_http_req & req, server_task_type type) {
        auto res = create_response(true);
        if (!params.can_suspend) {
            res->error(format_error_response("GPU suspend is disabled", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        server_task task(type);
        task.id = res->rd.get_new_id();
        res->rd.post_task(std::move(task));
        if (auto result = res->rd.next(req.should_stop)) {
            if (result->is_error()) {
                res->error(result->to_json());
            } else {
                res->ok(result->to_json());
            }
        }
        return res;
    };
    this->post_suspend = [gpu_control](const server_http_req & req) {
        return gpu_control(req, SERVER_TASK_TYPE_GPU_SUSPEND);
    };
    this->post_resume = [gpu_control](const server_http_req & req) {
        return gpu_control(req, SERVER_TASK_TYPE_GPU_RESUME);
    };

    this->post_slots = [this](const server_http_req & req) {
        auto res = create_response();
        if (params.slot_save_path.empty()) {
            res->error(format_error_response("This server does not support slots action. Start it with `--slot-save-path`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        std::string id_slot_str = req.get_param("id_slot");

        int id_slot;
        try {
            id_slot = std::stoi(id_slot_str);
        } catch (const std::exception &) {
            res->error(format_error_response("Invalid slot ID", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        std::string action = req.get_param("action");

        if (action == "save") {
            return handle_slots_save(req, id_slot);
        }
        if (action == "restore") {
            return handle_slots_restore(req, id_slot);
        }
        if (action == "erase") {
            return handle_slots_erase(req, id_slot);
        }

        res->error(format_error_response("Invalid action", ERROR_TYPE_INVALID_REQUEST));
        return res;
    };

    this->get_props = [this](const server_http_req &) {
        auto res = create_response(true);
        // note: do NOT use ctx_server here, this endpoint must be accessible during sleep
        if (queue_tasks.is_sleeping()) {
            std::unique_lock<std::mutex> lock(mutex_cache);
            res->ok(cached_props);
        } else {
            auto props = get_res_props(*meta, params, false);
            if (params.can_suspend) {
                props["gpu_suspended"] = ctx_server.is_gpu_suspended();
                props["suspend_devices"] = params.suspend_devices;
            }
            res->ok(props);
        }
        return res;
    };

    this->post_props = [this](const server_http_req &) {
        auto res = create_response();
        if (!params.endpoint_props) {
            res->error(format_error_response("This server does not support changing global properties. Start it with `--props`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }
        // update any props here

        res->ok({{ "success", true }});
        return res;
    };

    this->post_infill = [this](const server_http_req & req) {
        auto res = create_response();
        // check model compatibility
        std::string err;
        if (llama_vocab_fim_pre(ctx_server.vocab) == LLAMA_TOKEN_NULL) {
            err += "prefix token is missing. ";
        }
        if (llama_vocab_fim_suf(ctx_server.vocab) == LLAMA_TOKEN_NULL) {
            err += "suffix token is missing. ";
        }
        if (llama_vocab_fim_mid(ctx_server.vocab) == LLAMA_TOKEN_NULL) {
            err += "middle token is missing. ";
        }
        if (!err.empty()) {
            res->error(format_error_response(string_format("Infill is not supported by this model: %s", err.c_str()), ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // validate input
        json data = json::parse(req.body);
        if (data.contains("prompt") && !data.at("prompt").is_string()) {
            // prompt is optional
            res->error(format_error_response("\"prompt\" must be a string", ERROR_TYPE_INVALID_REQUEST));
        }

        if (!data.contains("input_prefix")) {
            res->error(format_error_response("\"input_prefix\" is required", ERROR_TYPE_INVALID_REQUEST));
        }

        if (!data.contains("input_suffix")) {
            res->error(format_error_response("\"input_suffix\" is required", ERROR_TYPE_INVALID_REQUEST));
        }

        if (data.contains("input_extra") && !data.at("input_extra").is_array()) {
            // input_extra is optional
            res->error(format_error_response("\"input_extra\" must be an array of {\"filename\": string, \"text\": string}", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        json input_extra = json_value(data, "input_extra", json::array());
        for (const auto & chunk : input_extra) {
            // { "text": string, "filename": string }
            if (!chunk.contains("text") || !chunk.at("text").is_string()) {
                res->error(format_error_response("extra_context chunk must contain a \"text\" field with a string value", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
            // filename is optional
            if (chunk.contains("filename") && !chunk.at("filename").is_string()) {
                res->error(format_error_response("extra_context chunk's \"filename\" field must be a string", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
        }
        data["input_extra"] = input_extra; // default to empty array if it's not exist

        std::string prompt = json_value(data, "prompt", std::string());
        std::vector<server_tokens> tokenized_prompts = tokenize_input_prompts(ctx_server.vocab, ctx_server.mctx, prompt, false, true, ctx_server.init_opt);
        SRV_DBG("creating infill tasks, n_prompts = %d\n", (int) tokenized_prompts.size());
        data["prompt"] = format_prompt_infill(
            ctx_server.vocab,
            data.at("input_prefix"),
            data.at("input_suffix"),
            data.at("input_extra"),
            params.n_batch,
            params.n_predict,
            meta->slot_n_ctx,
            params.spm_infill,
            tokenized_prompts[0].get_tokens() // TODO: this could maybe be multimodal.
        );

        std::vector<raw_buffer> files; // dummy
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_INFILL,
            data,
            files,
            TASK_RESPONSE_TYPE_NONE); // infill is not OAI compatible
    };

    this->post_completions = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files; // dummy
        const json body = json::parse(req.body);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body,
            files,
            TASK_RESPONSE_TYPE_NONE);
    };

    this->post_completions_oai = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files; // dummy
        const json body = json::parse(req.body);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body,
            files,
            TASK_RESPONSE_TYPE_OAI_CMPL);
    };

    this->post_chat_completions = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files;
        json body = json::parse(req.body);
        common_chat_session session;
        json body_parsed = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_OAI_CHAT,
            session);
    };

    this->post_chat_completions_tok = [this](const server_http_req & req) {
        return handle_count_tokens(req, TASK_RESPONSE_TYPE_OAI_CHAT);
    };

    this->post_control = [this](const server_http_req & req) {
        auto res = create_response();
        const json body = json::parse(req.body);

        const std::string cmpl_id = json_value(body, "id", std::string());
        const std::string action  = json_value(body, "action", std::string());
        if (cmpl_id.empty()) {
            res->error(format_error_response("missing completion id", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        if (action != "reasoning_end") {
            res->error(format_error_response("unknown control action", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_CONTROL);
            task.id              = rd.get_new_id();
            task.params.control_cmpl_id = cmpl_id;
            task.params.control_action  = SERVER_CONTROL_ACTION_REASONING_END;
            rd.post_task(std::move(task));
        }

        auto result = rd.next(req.should_stop);
        if (!result) {
            GGML_ASSERT(req.should_stop());
            return res;
        }
        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }
        res->ok(result->to_json());
        return res;
    };

    this->post_responses_oai = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files;
        json body = server_chat_convert_responses_to_chatcmpl(json::parse(req.body));
        SRV_DBG("%s\n", "Request converted: OpenAI Responses -> OpenAI Chat Completions");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        common_chat_session session;
        json body_parsed = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_OAI_RESP,
            session);
    };

    this->post_responses_tok_oai = [this](const server_http_req & req) {
        return handle_count_tokens(req, TASK_RESPONSE_TYPE_OAI_RESP);
    };

    this->post_transcriptions_oai = [this](const server_http_req & req) {
        auto res = create_response();

        if (!meta->has_mtmd || !meta->chat_params.allow_audio) {
            res->error(format_error_response("The current model does not support audio input.", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        std::vector<raw_buffer> files;
        json body = convert_transcriptions_to_chatcmpl(
            json::parse(req.body),
            meta->chat_params.tmpls.get(),
            req.files,
            files);
        SRV_DBG("%s\n", "Request converted: OpenAI Transcriptions -> OpenAI Chat Completions");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        common_chat_session session;
        json body_parsed = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session,
            /* allow_media_marker_parts */ true);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_OAI_ASR,
            session);
    };

    // realtime transcription over websocket, modeled after the OpenAI realtime API
    // audio is PCM16 mono at the model sample rate, sent as base64 in input_audio_buffer.append events
    // input_audio_buffer.commit with "final": true ends the input, closing the socket also ends it
    this->ws_realtime = [this](const server_http_req & req, server_http_context::ws_conn & conn) {
        // make sure sleep state is handled by create_response()
        auto res = create_response();

        auto send_event = [&conn](json ev) {
            ev["event_id"] = "event_" + random_string();
            conn.send(safe_json_to_str(ev));
        };
        auto send_error_event = [&send_event](const std::string & message, const std::string & type) {
            send_event(json {
                {"type", "error"},
                {"error", {
                    {"type",    type},
                    {"code",    nullptr},
                    {"message", message},
                    {"param",   nullptr},
                }},
            });
        };

        // models that answer after the audio hold a conversation, see server-realtime.h
        // live transcription: Voxtral Realtime (no chat), or an "asr" model in a session opened with ?intent=transcription
        const bool live_asr = !ctx_server.asr_prompt.empty() && req.get_param("intent") == "transcription";
        if (ctx_server.mtmd_cap.audio_duplex || (ctx_server.mtmd_cap.audio_stream && ctx_server.mtmd_cap.chat && !live_asr)) {
            server_realtime_conversation({queue_tasks, queue_results, *meta, params, ctx_server.mctx, ctx_server.mtmd_cap, ctx_server.vocab}, conn);
            return;
        }

        if (!meta->has_audio_stream) {
            send_error_event("The current model does not support realtime transcription.", "invalid_request_error");
            conn.close();
            return;
        }

        const std::string session_id = "sess_" + random_string();
        const int model_rate = mtmd_get_audio_sample_rate(ctx_server.mctx);
        json session_config = json {
            {"id",     session_id},
            {"object", "realtime.transcription_session"},
            {"type",   "transcription"},
            {"audio",  {{"input", {
                {"format",          {{"type", "audio/pcm"}, {"rate", model_rate}}},
                {"transcription",   {{"model", meta->model_name}}},
                {"turn_detection",  nullptr},
                {"noise_reduction", nullptr},
            }}}},
        };

        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_TRANSCRIBE_RT);
            task.id = rd.get_new_id();
            task.params.sampling          = params.sampling;
            task.params.stream            = true;
            task.params.oaicompat_cmpl_id = session_id;
            task.params.oaicompat_model   = meta->model_name;
            rd.post_task(std::move(task));
        }

        // the slot answers once its audio stream is live, the session starts there
        {
            auto result = rd.next([&conn]() { return !conn.is_open(); });
            if (!result || result->is_error()) {
                if (result) {
                    send_error_event(json_value(result->to_json(), "message", std::string("server error")), "server_error");
                }
                conn.close();
                return;
            }
        }
        send_event(json {{"type", "session.created"}, {"session", session_config}});

        // one item per committed audio buffer, deltas are attributed to the current item
        std::mutex  mutex_item;
        std::string item_id = "item_" + random_string();
        std::string item_prev; // the committed item before item_id, empty for the first one
        std::string item_text;

        // called with mutex_item held
        auto send_completed = [&]() {
            send_event(json {
                {"type",          "conversation.item.input_audio_transcription.completed"},
                {"item_id",       item_id},
                {"content_index", 0},
                {"transcript",    item_text},
            });
            item_text.clear();
        };

        auto post_control = [&](server_control_action action, std::vector<float> && audio) {
            server_response_reader ctl(queue_tasks, queue_results, HTTP_POLLING_SECONDS);
            server_task task(SERVER_TASK_TYPE_CONTROL);
            task.id                     = ctl.get_new_id();
            task.params.control_action  = action;
            task.params.control_cmpl_id = session_id;
            task.params.control_audio   = std::move(audio);
            ctl.post_task(std::move(task));
            auto result = ctl.next([&conn]() { return !conn.is_open(); });
            auto * control = result ? dynamic_cast<server_task_result_control *>(result.get()) : nullptr;
            return control && control->success;
        };

        // client events are read on this thread, the transcript is sent from the thread below
        std::atomic<bool> input_ended{false};
        std::thread reader([&]() {
            int                        input_rate = model_rate;
            mtmd_helper::resampler_ptr resampler; // input_rate -> model_rate
            std::string msg;
            while (conn.read(msg) != 0) {
                json ev;
                try {
                    ev = json::parse(msg);
                } catch (const std::exception &) {
                    send_error_event("invalid JSON", "invalid_request_error");
                    continue;
                }
                const std::string type = json_value(ev, "type", std::string());
                if (type == "session.update" || type == "transcription_session.update") {
                    const json session = json_value(ev, "session", json::object());
                    const json audio   = session.is_object() ? session.value("audio", json::object()) : json::object();
                    const json in      = audio.is_object() ? audio.value("input", json::object()) : json::object();
                    if (in.is_object() && in.contains("format") && in["format"].is_object()) {
                        const int rate = json_value(in["format"], "rate", input_rate);
                        if (rate < 8000 || rate > 192000) {
                            send_error_event("session.update: the input audio rate must be between 8000 and 192000 Hz", "invalid_request_error");
                            continue;
                        }
                        if (rate != input_rate) {
                            input_rate = rate;
                            resampler.reset();
                            session_config["audio"]["input"]["format"]["rate"] = rate;
                        }
                    }
                    send_event(json {{"type", "session.updated"}, {"session", session_config}});
                } else if (type == "input_audio_buffer.append") {
                    std::string pcm;
                    try {
                        pcm = base64::decode(json_value(ev, "audio", std::string()));
                    } catch (const std::exception &) {
                        send_error_event("invalid base64 audio", "invalid_request_error");
                        continue;
                    }
                    std::vector<float> samples(pcm.size() / 2);
                    for (size_t i = 0; i < samples.size(); i++) {
                        int16_t v;
                        memcpy(&v, pcm.data() + 2 * i, sizeof(v));
                        samples[i] = v / 32768.0f;
                    }
                    if (!resampler) {
                        resampler.reset(mtmd_helper_resampler_init(input_rate, model_rate));
                        if (!resampler) {
                            send_error_event("failed to initialize the audio resampler", "server_error");
                            break;
                        }
                    }
                    const float * out = nullptr;
                    const int64_t n   = mtmd_helper_resampler_process(resampler.get(), samples.data(), samples.size(), &out);
                    if (n < 0) {
                        send_error_event("failed to resample the audio", "server_error");
                        break;
                    }
                    if (n == 0) {
                        continue;
                    }
                    if (out != samples.data()) {
                        samples.assign(out, out + n);
                    }
                    if (!post_control(SERVER_CONTROL_ACTION_AUDIO_APPEND, std::move(samples))) {
                        break;
                    }
                } else if (type == "input_audio_buffer.commit") {
                    // "final": true ends the input, the last item is completed when the stream drains
                    if (json_value(ev, "final", false)) {
                        input_ended = true;
                        post_control(SERVER_CONTROL_ACTION_AUDIO_END, {});
                        continue;
                    }
                    if (!post_control(SERVER_CONTROL_ACTION_AUDIO_COMMIT, {})) {
                        break;
                    }
                    // completed is sent once the rows of the committed audio are decoded (audio_commit_drained below)
                    std::lock_guard<std::mutex> lock(mutex_item);
                    send_event(json {
                        {"type",             "input_audio_buffer.committed"},
                        {"previous_item_id", item_prev.empty() ? json(nullptr) : json(item_prev)},
                        {"item_id",          item_id},
                    });
                } else if (type == "input_audio_buffer.clear") {
                    send_event(json {{"type", "input_audio_buffer.cleared"}});
                } else {
                    send_error_event("unknown event type: " + type, "invalid_request_error");
                }
            }
            if (!input_ended.exchange(true)) {
                post_control(SERVER_CONTROL_ACTION_AUDIO_END, {});
            }
            // the result loop waits on the socket, nobody reads it from here on
            conn.close();
        });

        while (true) {
            auto result = rd.next([&conn]() { return !conn.is_open(); });
            if (!result) {
                break; // connection closed
            }
            if (result->is_error()) {
                send_error_event(json_value(result->to_json(), "message", std::string("server error")), "server_error");
                break;
            }
            if (auto * partial = dynamic_cast<server_task_result_cmpl_partial *>(result.get())) {
                if (partial->audio_commit_drained) {
                    // complete the committed item and open the next one
                    std::lock_guard<std::mutex> lock(mutex_item);
                    send_completed();
                    item_prev = item_id;
                    item_id   = "item_" + random_string();
                } else if (!partial->content.text.empty()) {
                    std::lock_guard<std::mutex> lock(mutex_item);
                    item_text += partial->content.text;
                    send_event(json {
                        {"type",          "conversation.item.input_audio_transcription.delta"},
                        {"item_id",       item_id},
                        {"content_index", 0},
                        {"delta",         partial->content.text},
                    });
                }
            } else if (result->is_stop()) {
                std::lock_guard<std::mutex> lock(mutex_item);
                send_completed();
                break;
            }
        }

        input_ended = true;
        conn.close();
        reader.join();
    };

    this->post_anthropic_messages = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files;
        json body = server_chat_convert_anthropic_to_oai(json::parse(req.body));
        SRV_DBG("%s\n", "Request converted: Anthropic -> OpenAI Chat Completions");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        common_chat_session session;
        json body_parsed = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_ANTHROPIC,
            session);
    };

    this->post_anthropic_count_tokens = [this](const server_http_req & req) {
        return handle_count_tokens(req, TASK_RESPONSE_TYPE_ANTHROPIC);
    };

    // same with handle_chat_completions, but without inference part
    this->post_apply_template = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files; // dummy, unused
        common_chat_session session;   // dummy, unused
        json body = json::parse(req.body);
        json data = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);
        res->ok({{ "prompt", std::move(data.at("prompt")) }});
        return res;
    };

    this->get_models = [this](const server_http_req &) {
        auto res = create_response(true);
        // note: do NOT use ctx_server here, this endpoint must be accessible during sleep
        if (queue_tasks.is_sleeping()) {
            std::unique_lock<std::mutex> lock(mutex_cache);
            res->ok(cached_models);
        } else {
            res->ok(get_res_models(*meta));
        }
        return res;
    };

    this->post_tokenize = [this](const server_http_req & req) {
        auto res = create_response();
        const json body = json::parse(req.body);
        json tokens_response = json::array();
        if (body.count("content") != 0) {
            const bool add_special = json_value(body, "add_special", false);
            const bool parse_special = json_value(body, "parse_special", true);
            const bool with_pieces = json_value(body, "with_pieces", false);

            llama_tokens tokens = tokenize_mixed(ctx_server.vocab, body.at("content"), add_special, parse_special);

            if (with_pieces) {
                for (const auto& token : tokens) {
                    std::string piece = common_token_to_piece(ctx_server.vocab, token);
                    json piece_json;

                    // Check if the piece is valid UTF-8
                    if (is_valid_utf8(piece)) {
                        piece_json = piece;
                    } else {
                        // If not valid UTF-8, store as array of byte values
                        piece_json = json::array();
                        for (unsigned char c : piece) {
                            piece_json.push_back(static_cast<int>(c));
                        }
                    }

                    tokens_response.push_back({
                        {"id", token},
                        {"piece", piece_json}
                    });
                }
            } else {
                tokens_response = tokens;
            }
        }

        res->ok(json{{"tokens", std::move(tokens_response)}});
        return res;
    };

    this->post_detokenize = [this](const server_http_req & req) {
        auto res = create_response();
        const json body = json::parse(req.body);

        std::string content;
        if (body.count("tokens") != 0) {
            const llama_tokens tokens = body.at("tokens").get<llama_tokens>();
            content = tokens_to_str(ctx_server.vocab, tokens);
        }

        res->ok(json{{"content", std::move(content)}});
        return res;
    };

    this->post_embeddings = [this](const server_http_req & req) {
        return handle_embeddings_impl(req, TASK_RESPONSE_TYPE_NONE);
    };

    this->post_embeddings_oai = [this](const server_http_req & req) {
        return handle_embeddings_impl(req, TASK_RESPONSE_TYPE_OAI_EMBD);
    };

    this->post_rerank = [this](const server_http_req & req) {
        return handle_rerank_impl(req);
    };

    this->post_tts = [this](const server_http_req & req) {
        return handle_tts_impl(req, parse_tts_body(req));
    };

    this->post_speech_oai = [this](const server_http_req & req) {
        json body = convert_speech_to_tts(parse_tts_body(req));
        SRV_DBG("%s\n", "Request converted: OpenAI Speech -> TTS");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        return handle_tts_impl(req, std::move(body));
    };

    this->post_systemone = [this](const server_http_req & req) {
        auto res = create_response();
        const auto & decision = ctx_server.decision;
        if (decision.type == COMMON_DECISION_TYPE_NONE) {
            res->error(format_error_response("This model is not a decision model", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        const json body = json::parse(req.body);
        const auto questions = decision.parse_questions(body, meta->has_inp_audio);
        const auto dparams = decision.parse_params(body);
        auto set_ends = decision.split_sets(questions, dparams);

        std::vector<raw_buffer> files;
        const json state = decision.prepare_state(decision.parse_state(body, files));
        if (!files.empty() && (!decision.can_use_images() || !meta->has_inp_image)) {
            res->error(format_error_response("This server does not support image input for decisions. For a model that supports it, start it with `--mmproj`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // one task per variant of each question, or one task for all the questions, or per packed set
        const bool is_packed = decision.is_joint() || !set_ends.empty();
        auto & rd = res->rd;
        {
            std::vector<server_task> tasks;
            if (decision.is_joint()) {
                server_task task = server_task(SERVER_TASK_TYPE_DECISION);
                task.id = rd.get_new_id();
                decision.fill_task_joint(state, questions, files, ctx_server.mctx, ctx_server.init_opt, task);
                tasks.push_back(std::move(task));
            } else if (!set_ends.empty()) {
                auto fill_sets = [&]() {
                    tasks.clear();
                    for (size_t i = 0; i < set_ends.size(); i++) {
                        const std::vector<server_decision_question> set(questions.begin() + (i == 0 ? 0 : set_ends[i - 1]), questions.begin() + set_ends[i]);
                        server_task task = server_task(SERVER_TASK_TYPE_DECISION);
                        task.id = rd.get_new_id();
                        decision.fill_task_set(state, set, files, ctx_server.mctx, ctx_server.init_opt, task);
                        tasks.push_back(std::move(task));
                    }
                };
                fill_sets();
                // the sizes are only known once tokenized, use smaller sets if one does not fit in a ubatch
                const auto set_ends_fit = decision.split_sets(questions, dparams, server_decision_set_tokens(tasks), meta->n_ubatch);
                if (set_ends_fit != set_ends) {
                    set_ends = set_ends_fit;
                    fill_sets();
                }
            } else {
                for (const auto & question : questions) {
                    for (size_t variant = 0; variant < decision.n_variants(question); variant++) {
                        server_task task = server_task(SERVER_TASK_TYPE_DECISION);
                        task.id = rd.get_new_id();
                        decision.fill_task(state, questions, question, variant, files, ctx_server.mctx, ctx_server.init_opt, task);
                        tasks.push_back(std::move(task));
                    }
                }
            }
            if (decision.can_share_prompt()) {
                tasks = server_decision_group_tasks(std::move(tasks), params.n_parallel);
            }
            rd.post_tasks(std::move(tasks));
        }

        auto all_results = rd.wait_for_all(req.should_stop);

        if (all_results.is_terminated) {
            return res; // connection is closed
        } else if (all_results.error) {
            res->error(all_results.error->to_json());
            return res;
        }

        json answers = json::object();
        int32_t n_tokens = 0;
        size_t i_result = 0;
        size_t i_score  = 0;
        for (const auto & question : questions) {
            std::vector<std::vector<float>> scores;
            if (is_packed) {
                auto * result = dynamic_cast<server_task_result_decision *>(all_results.results[i_result].get());
                const size_t n_scores = decision.n_outputs(question);
                GGML_ASSERT(result != nullptr && i_score + n_scores <= result->scores.size());
                scores.emplace_back(result->scores.begin() + i_score, result->scores.begin() + i_score + n_scores);
                if (i_score == 0) {
                    n_tokens += result->n_tokens;
                }
                i_score += n_scores;
                if (i_score == result->scores.size()) {
                    i_result++;
                    i_score = 0;
                }
            }
            for (size_t variant = 0; !is_packed && variant < decision.n_variants(question); variant++) {
                auto * result = dynamic_cast<server_task_result_decision *>(all_results.results[i_result++].get());
                GGML_ASSERT(result != nullptr);
                scores.push_back(result->scores);
                n_tokens += result->n_tokens;
            }
            answers[question.id] = decision.format_answer(question, scores, !files.empty(), dparams);
        }

        res->ok(json{
            {"model",   meta->model_name},
            {"answers", answers},
            {"usage",   {
                {"input_tokens",  n_tokens},
                {"output_tokens", 0},
            }},
        });
        return res;
    };

    this->get_lora_adapters = [this](const server_http_req & req) {
        auto res = create_response();

        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_GET_LORA);
            task.id = rd.get_new_id();
            rd.post_task(std::move(task));
        }

        // get the result
        auto result = rd.next(req.should_stop);
        if (!result) {
            // connection was closed
            GGML_ASSERT(req.should_stop());
            return res;
        }

        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }

        GGML_ASSERT(dynamic_cast<server_task_result_get_lora*>(result.get()) != nullptr);
        res->ok(result->to_json());
        return res;
    };

    this->post_lora_adapters = [this](const server_http_req & req) {
        auto res = create_response();
        const json body = json::parse(req.body);
        if (!body.is_array()) {
            res->error(format_error_response("Request body must be an array", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_SET_LORA);
            task.id = rd.get_new_id();
            task.set_lora = parse_lora_request(body);
            rd.post_task(std::move(task));
        }

        // get the result
        auto result = rd.next(req.should_stop);
        if (!result) {
            // connection was closed
            GGML_ASSERT(req.should_stop());
            return res;
        }

        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }

        GGML_ASSERT(dynamic_cast<server_task_result_apply_lora*>(result.get()) != nullptr);
        res->ok(result->to_json());
        return res;
    };
}

std::unique_ptr<server_res_generator> server_routes::handle_slots_save(const server_http_req & req, int id_slot) {
    auto res = create_response();
    const json request_data = json::parse(req.body);
    std::string filename = request_data.at("filename");
    if (!fs_validate_filename(filename)) {
        res->error(format_error_response("Invalid filename", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }
    std::string filepath = params.slot_save_path + filename;

    auto & rd = res->rd;
    {
        server_task task(SERVER_TASK_TYPE_SLOT_SAVE);
        task.id = rd.get_new_id();
        task.slot_action.id_slot  = id_slot;
        task.slot_action.filename = filename;
        task.slot_action.filepath = filepath;
        rd.post_task(std::move(task));
    }

    auto result = rd.next(req.should_stop);
    if (!result) {
        // connection was closed
        GGML_ASSERT(req.should_stop());
        return res;
    }

    if (result->is_error()) {
        res->error(result->to_json());
        return res;
    }

    res->ok(result->to_json());
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_slots_restore(const server_http_req & req, int id_slot) {
    auto res = create_response();
    const json request_data = json::parse(req.body);
    std::string filename = request_data.at("filename");
    if (!fs_validate_filename(filename)) {
        res->error(format_error_response("Invalid filename", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }
    std::string filepath = params.slot_save_path + filename;

    auto & rd = res->rd;
    {
        server_task task(SERVER_TASK_TYPE_SLOT_RESTORE);
        task.id = rd.get_new_id();
        task.slot_action.id_slot  = id_slot;
        task.slot_action.filename = filename;
        task.slot_action.filepath = filepath;
        rd.post_task(std::move(task));
    }

    auto result = rd.next(req.should_stop);
    if (!result) {
        // connection was closed
        GGML_ASSERT(req.should_stop());
        return res;
    }

    if (result->is_error()) {
        res->error(result->to_json());
        return res;
    }

    GGML_ASSERT(dynamic_cast<server_task_result_slot_save_load*>(result.get()) != nullptr);
    res->ok(result->to_json());
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_slots_erase(const server_http_req & req, int id_slot) {
    auto res = create_response();
    auto & rd = res->rd;
    {
        server_task task(SERVER_TASK_TYPE_SLOT_ERASE);
        task.id = rd.get_new_id();
        task.slot_action.id_slot = id_slot;
        rd.post_task(std::move(task));
    }

    auto result = rd.next(req.should_stop);
    if (!result) {
        // connection was closed
        GGML_ASSERT(req.should_stop());
        return res;
    }

    if (result->is_error()) {
        res->error(result->to_json());
        return res;
    }

    GGML_ASSERT(dynamic_cast<server_task_result_slot_erase*>(result.get()) != nullptr);
    res->ok(result->to_json());
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_embeddings_impl(const server_http_req & req, task_response_type res_type) {
    auto res = create_response();
    if (!params.embedding) {
        res->error(format_error_response("This server does not support embeddings. Start it with `--embeddings`", ERROR_TYPE_NOT_SUPPORTED));
        return res;
    }

    if (res_type != TASK_RESPONSE_TYPE_NONE && meta->pooling_type == LLAMA_POOLING_TYPE_NONE) {
        res->error(format_error_response("Pooling type 'none' is not OAI compatible. Please use a different pooling type", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    // RANK pooling yields n_cls_out scores per sequence, not an n_embd_out embedding
    if (meta->pooling_type == LLAMA_POOLING_TYPE_RANK) {
        res->error(format_error_response("Pooling type 'rank' does not produce embeddings. Please use the /rerank endpoint instead", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    const json body = json::parse(req.body);

    // for the shape of input/content, see tokenize_input_prompts()
    json prompt;
    if (body.count("input") != 0) {
        prompt = body.at("input");
    } else if (body.contains("content")) {
        res_type = TASK_RESPONSE_TYPE_NONE; // "content" field is not OAI compatible
        prompt = body.at("content");
    } else {
        res->error(format_error_response("\"input\" or \"content\" must be provided", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    bool use_base64 = false;
    if (body.count("encoding_format") != 0) {
        const std::string & format = body.at("encoding_format");
        if (format == "base64") {
            use_base64 = true;
        } else if (format != "float") {
            res->error(format_error_response("The format to return the embeddings in. Can be either float or base64", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    }

    // same shapes as tokenize_input_prompts(), plus OAI content: { "content": [ { "type": "text"|"image_url"|"input_audio"|"input_video", ... } ] }
    auto tokenize_entry = [&](const json & p) {
        if (p.is_object() && p.contains("content")) {
            return tokenize_oai_content_array(ctx_server.vocab, ctx_server.mctx, meta->chat_params, p.at("content"), true, true, ctx_server.init_opt);
        }
        return tokenize_input_subprompt(ctx_server.vocab, ctx_server.mctx, p, true, true, ctx_server.init_opt);
    };

    // dispatch to the appropriate tokenizer based on the shape of the input
    std::vector<server_tokens> tokenized_prompts;
    if (prompt.is_array() && !json_is_array_and_contains_numbers(prompt)) {
        for (const auto & p : prompt) {
            tokenized_prompts.push_back(tokenize_entry(p));
        }
    } else {
        tokenized_prompts.push_back(tokenize_entry(prompt));
    }
    if (tokenized_prompts.empty()) {
        res->error(format_error_response("\"input\" must not be empty", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    for (const auto & tokens : tokenized_prompts) {
        // this check is necessary for models that do not add BOS token to the input
        if (tokens.empty()) {
            res->error(format_error_response("Input content cannot be empty", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    }

    int embd_normalize = params.embd_normalize;
    if (body.count("embd_normalize") != 0) {
        embd_normalize = body.at("embd_normalize").get<int>();
        if (meta->pooling_type == LLAMA_POOLING_TYPE_NONE) {
            SRV_DBG("embd_normalize is not supported by pooling type %d, ignoring it\n", meta->pooling_type);
        }
    }

    // create and queue the task
    json responses = json::array();
    auto & rd = res->rd;
    {
        std::vector<server_task> tasks;
        for (size_t i = 0; i < tokenized_prompts.size(); i++) {
            server_task task = server_task(SERVER_TASK_TYPE_EMBEDDING);

            task.id     = rd.get_new_id();
            task.tokens = std::move(tokenized_prompts[i]);

            // OAI-compat
            task.params.res_type = res_type;
            task.params.embd_normalize = embd_normalize;

            tasks.push_back(std::move(task));
        }
        rd.post_tasks(std::move(tasks));
    }

    // wait for the results
    auto all_results = rd.wait_for_all(req.should_stop);

    // collect results
    if (all_results.is_terminated) {
        return res; // connection is closed
    } else if (all_results.error) {
        res->error(all_results.error->to_json());
        return res;
    } else {
        for (auto & res : all_results.results) {
            GGML_ASSERT(dynamic_cast<server_task_result_embd*>(res.get()) != nullptr);
            responses.push_back(res->to_json());
        }
    }

    // write JSON response
    json root = res_type == TASK_RESPONSE_TYPE_OAI_EMBD
        ? format_embeddings_response_oaicompat(body, meta->model_name, responses, use_base64)
        : json(responses);
    res->ok(root);
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_rerank_impl(const server_http_req & req) {
    auto res = create_response();
    if (!params.embedding || params.pooling_type != LLAMA_POOLING_TYPE_RANK) {
        res->error(format_error_response("This server does not support reranking. Start it with `--reranking`", ERROR_TYPE_NOT_SUPPORTED));
        return res;
    }

    const json body = json::parse(req.body);

    // if true, use TEI API format, otherwise use Jina API format
    // Jina: https://jina.ai/reranker/
    // TEI: https://huggingface.github.io/text-embeddings-inference/#/Text%20Embeddings%20Inference/rerank
    bool is_tei_format = body.contains("texts");

    // expand one rerank input item: plain string or {"text": str|[str], "image": url|data-uri|raw-base64|[urls]}
    auto parse_item = [&](const json & item, std::string & out_text, std::vector<raw_buffer> & out_files) {
        if (item.is_string()) {
            out_text = item.get<std::string>();
            return;
        }
        if (!item.is_object()) {
            throw std::invalid_argument("rerank input must be a string or an object of the form {\"text\": ..., \"image\": ...}");
        }
        if (item.contains("video") || item.contains("fps") || item.contains("max_frames")) {
            throw std::invalid_argument("video/fps/max_frames are not supported for rerank input");
        }
        json text = item.value("text", json());
        if (text.is_string()) {
            out_text += text.get<std::string>();
        } else if (text.is_array()) {
            for (const auto & t : text) {
                if (!t.is_string()) {
                    throw std::invalid_argument("\"text\" array elements must be strings");
                }
                out_text += t.get<std::string>();
            }
        } else if (!text.is_null()) {
            throw std::invalid_argument("\"text\" must be a string or an array of strings");
        }
        json image = item.value("image", json());
        auto add_image = [&](const std::string & url) {
            // marker is appended by format_prompt_rerank, one per decoded file
            try {
                handle_media(out_files, url, params.media_path, params.media_allow_private_urls);
            } catch (const std::runtime_error & e) {
                throw std::invalid_argument(e.what());
            }
        };
        if (image.is_string()) {
            add_image(image.get<std::string>());
        } else if (image.is_array()) {
            for (const auto & u : image) {
                if (!u.is_string()) {
                    throw std::invalid_argument("\"image\" array elements must be strings");
                }
                add_image(u.get<std::string>());
            }
        } else if (!image.is_null()) {
            throw std::invalid_argument("\"image\" must be a string or an array of strings");
        }
    };

    // Parse query
    std::string query_str;
    std::vector<raw_buffer> query_files;
    if (body.count("query") == 1) {
        try {
            parse_item(body.at("query"), query_str, query_files);
        } catch (const std::invalid_argument & e) {
            res->error(format_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    } else {
        res->error(format_error_response("\"query\" must be provided", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    // Resolve Jina/TEI format ambiguity
    json documents_json = json_value(body, "documents",
        json_value(body, "texts", json::array()));
    if (!documents_json.is_array() || documents_json.empty()) {
        res->error(format_error_response("\"documents\" must be a non-empty array of strings or objects", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    // Parse documents
    std::vector<std::string>          documents(documents_json.size());
    std::vector<std::vector<raw_buffer>> document_files(documents_json.size());
    for (size_t i = 0; i < documents_json.size(); i++) {
        try {
            parse_item(documents_json[i], documents[i], document_files[i]);
        } catch (const std::invalid_argument & e) {
            res->error(format_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    }

    int top_n = json_value(body, "top_n", (int)documents.size());
    if (top_n < 0) {
        res->error(format_error_response("\"top_n\" must be >= 0", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    // create and queue the task
    json responses = json::array();
    auto & rd = res->rd;
    {
        std::vector<server_task> tasks;
        tasks.reserve(documents.size());
        for (size_t i = 0; i < documents.size(); i++) {
            auto tmp = format_prompt_rerank(ctx_server.model_tgt, ctx_server.vocab, ctx_server.mctx, query_str, documents[i], query_files, document_files[i], ctx_server.init_opt);
            server_task task = server_task(SERVER_TASK_TYPE_RERANK);
            task.id     = rd.get_new_id();
            task.tokens = std::move(tmp);
            tasks.push_back(std::move(task));
        }
        rd.post_tasks(std::move(tasks));
    }

    // wait for the results
    auto all_results = rd.wait_for_all(req.should_stop);

    // collect results
    if (all_results.is_terminated) {
        return res; // connection is closed
    } else if (all_results.error) {
        res->error(all_results.error->to_json());
        return res;
    } else {
        for (auto & res : all_results.results) {
            GGML_ASSERT(dynamic_cast<server_task_result_rerank*>(res.get()) != nullptr);
            responses.push_back(res->to_json());
        }
    }

    // write JSON response
    json root = format_response_rerank(
        body,
        meta->model_name,
        responses,
        is_tei_format,
        documents,
        top_n);

    res->ok(root);
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_tts_impl(const server_http_req & req, json body) {
    auto res = create_response();
    res->set_req(&req); // will also set spipe if needed

    if (!ctx_server.has_cap_tts()) {
        res->error(format_error_response("this server does not support audio generation", ERROR_TYPE_NOT_SUPPORTED));
        return res;
    }

    const auto info = mtmd_gen_audio_get_info(ctx_server.mctx);

    std::string prompt = json_value(body, "input", json_value(body, "prompt", std::string()));
    if (prompt.empty()) {
        res->error(format_error_response("\"input\" must be a non-empty string", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    const std::string response_format = json_value(body, "response_format", std::string("wav"));
    const bool pcm16 = response_format == "pcm16";

    server_task task(SERVER_TASK_TYPE_TTS);
    server_schema::eval_tts_schema(params, task, body);
    const bool stream = task.params.stream;
    // a model with a "tts" chat template (e.g. LFM3-Audio) speaks the prompt rendered from it
    const std::string lang       = json_value(body, "lang", params.tts_lang);
    // speaker_ref in the request overrides the default voice
    const bool has_speaker_ref   = req.files.count("speaker_ref") > 0 || !json_value(body, "speaker_ref_b64", std::string()).empty();
    const std::string voice      = json_value(body, "voice", has_speaker_ref ? std::string() : params.tts_voice);
    // raw_prompt: the input goes to the model as is (e.g. phonemes), the "tts" chat template is skipped
    const bool raw_prompt        = json_value(body, "raw_prompt", false);
    const auto g2p = [this](const std::string & word) {
        char buf[512];
        return mtmd_gen_audio_g2p(ctx_server.mctx, word.c_str(), buf, sizeof(buf)) > 0 ? std::string(buf) : std::string();
    };
    const std::string tts_prompt = raw_prompt ? std::string() : common_chat_get_tts_prompt(meta->chat_params.tmpls.get(), prompt, lang, voice, g2p);
    // a model with predefined voices only speaks with one of them
    mtmd::bitmap_ptr voice_ref;
    if (!voice.empty() && info.n_voices > 0) {
        voice_ref.reset(mtmd_gen_audio_get_voice(ctx_server.mctx, voice.c_str()));
        if (!voice_ref) {
            res->error(format_error_response("unknown voice \"" + voice + "\", see \"voices\" in GET /props", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    }
    task.tts_inp.set_prompt(tts_prompt.empty() ? prompt : tts_prompt);
    task.tts_inp.set_lang(lang);
    task.tts_inp.set_speaker_ref_text(json_value(body, "speaker_ref_text", std::string()));
    task.tts_inp.data.stream    = stream;
    task.tts_inp.data.out_type  = response_format == "pcm" || pcm16
        ? MTMD_HELPER_GEN_AUDIO_OUTTYPE_PCM
        : MTMD_HELPER_GEN_AUDIO_OUTTYPE_WAV;
    // note: -1 is clamped to 0 by the sampler, it will disable the penalty
    task.params.sampling.penalty_last_n = task.params.n_predict > 0 ? task.params.n_predict : 512;
    task.params.sampling.seed = task.tts_inp.data.seed; // same seed for the codec/vocoder RNG
    if (task.tts_inp.data.top_k > 0) {
        task.params.sampling.top_k = task.tts_inp.data.top_k;
    }
    if (task.tts_inp.data.top_p > 0) {
        task.params.sampling.top_p = task.tts_inp.data.top_p;
    }
    if (task.tts_inp.data.temp >= 0) {
        task.params.sampling.temp = task.tts_inp.data.temp;
    }

    // speaker reference: either an uploaded form file ("speaker_ref") or a base64 JSON field ("speaker_ref_b64")
    const unsigned char * speaker_ref_data = nullptr;
    size_t speaker_ref_len  = 0;
    std::string speaker_ref_b64_decoded;

    auto speaker_ref_file = req.files.find("speaker_ref");
    if (speaker_ref_file != req.files.end()) {
        speaker_ref_data = speaker_ref_file->second.data.data();
        speaker_ref_len  = speaker_ref_file->second.data.size();
    } else {
        std::string speaker_ref_b64 = json_value(body, "speaker_ref_b64", std::string());
        if (!speaker_ref_b64.empty()) {
            try {
                speaker_ref_b64_decoded = base64::decode(speaker_ref_b64);
            } catch (const std::exception &) {
                res->error(format_error_response("\"speaker_ref_b64\" is not valid base64", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
            speaker_ref_data = (const unsigned char *) speaker_ref_b64_decoded.data();
            speaker_ref_len  = speaker_ref_b64_decoded.size();
        }
    }

    if (speaker_ref_len > 0) {
        if (voice_ref) {
            res->error(format_error_response("\"voice\" and \"speaker_ref\" cannot be used together", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        if (!mtmd_support_audio(ctx_server.mctx)) {
            res->error(format_error_response("this model has no voice encoder, \"speaker_ref\" cannot be used", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        auto wrapper = mtmd_helper_bitmap_init_from_buf(ctx_server.mctx, speaker_ref_data, speaker_ref_len, false, ctx_server.init_opt);
        if (!wrapper.bitmap) {
            res->error(format_error_response("failed to decode \"speaker_ref\"", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        task.tts_inp.set_speaker_ref(mtmd::bitmap_ptr(wrapper.bitmap));
    } else if (voice_ref) {
        task.tts_inp.set_speaker_ref(std::move(voice_ref));
    } else if (info.n_voices > 0) {
        // without a voice prompt the model produces near silence: the first voice is the default
        const char * first = mtmd_gen_audio_voice_name(ctx_server.mctx, 0);
        SRV_WRN("no voice given, speaking with \"%s\"\n", first);
        task.tts_inp.set_speaker_ref(mtmd::bitmap_ptr(mtmd_gen_audio_get_voice(ctx_server.mctx, first)));
    } else {
        SRV_WRN("%s", "no speaker reference provided, the model may behave randomly\n");
    }

    auto & rd = res->rd;
    task.id = rd.get_new_id();
    rd.post_task(std::move(task));

    // raw LE samples, channels interleaved; audio/L16 would imply 16-bit big-endian (RFC 2586)
    const std::string pcm_type = "audio/pcm;rate=" + std::to_string(info.sample_rate) +
        (info.n_channels > 1 ? ";channels=" + std::to_string(info.n_channels) : "");
    const std::string content_type = pcm16 ? pcm_type + ";encoding=signed-int;bits=16"
        : response_format == "pcm" ? pcm_type + ";encoding=float;bits=32"
        : "audio/wav";

    // the pipeline outputs float32 samples
    auto take_audio = [pcm16](server_task_result_tts * tts_res) {
        const std::string & audio = tts_res->audio;
        return pcm16 ? pcm_f32_to_s16((const float *) audio.data(), audio.size() / sizeof(float)) : std::move(tts_res->audio);
    };

    if (!stream) {
        auto result = rd.next(req.should_stop);
        if (!result) {
            GGML_ASSERT(req.should_stop());
            return res; // connection is closed
        }
        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }
        auto * tts_res = dynamic_cast<server_task_result_tts *>(result.get());
        GGML_ASSERT(tts_res != nullptr);
        res->status       = 200;
        res->content_type = content_type;
        res->data         = take_audio(tts_res);
        return res;
    } else {
        auto first_result = rd.next(req.should_stop);
        if (!first_result) {
            GGML_ASSERT(req.should_stop());
            return res; // connection is closed
        }
        if (first_result->is_error()) {
            res->error(first_result->to_json());
            return res;
        }
        auto * first_tts_res = dynamic_cast<server_task_result_tts *>(first_result.get());
        GGML_ASSERT(first_tts_res != nullptr);

        res->status       = 200;
        res->content_type = content_type;
        res->data          = take_audio(first_tts_res);
        bool is_done       = first_tts_res->final;

        res->set_next([res_this = res.get(), is_done, take_audio](std::string & output) mutable -> bool {
            // flush buffered audio before is_done - the first result can already be final
            if (!res_this->data.empty()) {
                output = std::move(res_this->data);
                res_this->data.clear();
                return true;
            }
            if (is_done) {
                return false;
            }
            if (res_this->should_stop()) {
                return false;
            }

            server_response_reader & rd = res_this->rd;
            if (!rd.has_next()) {
                return false;
            }
            auto result = rd.next([&res_this]() { return res_this->should_stop(); });
            if (!result || result->is_error()) {
                return false;
            }
            auto * tts_res = dynamic_cast<server_task_result_tts *>(result.get());
            GGML_ASSERT(tts_res != nullptr);
            output  = take_audio(tts_res);
            is_done = tts_res->final;
            return true;
        });
    }

    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_count_tokens(const server_http_req & req, task_response_type res_type) {
    auto res = create_response();
    std::vector<raw_buffer> files;
    json body = json::parse(req.body);
    bool is_oai = false;

    switch (res_type) {
        case TASK_RESPONSE_TYPE_OAI_CHAT:
            {
                is_oai = true;
            } break;
        case TASK_RESPONSE_TYPE_OAI_RESP:
            {
                is_oai = true;
                body = server_chat_convert_responses_to_chatcmpl(body);
            } break;
        case TASK_RESPONSE_TYPE_ANTHROPIC:
            {
                body = server_chat_convert_anthropic_to_oai(body);
            } break;
        default:
            res->error(format_error_response("invalid res_type", ERROR_TYPE_INVALID_REQUEST));
            return res;
    }

    common_chat_session session;
    oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);

    size_t n_tokens = tokenize_chat_prompt(ctx_server.vocab, ctx_server.mctx, session, files, params.chat_input_special, ctx_server.init_opt, /* is_placeholder */ true).size();

    json response = {{"input_tokens", static_cast<int64_t>(n_tokens)}};
    if (is_oai) {
        response["object"] = "response.input_tokens";
    }
    res->ok(response);
    return res;
}

void server_routes::update_cached_responses(bool is_sleeping) {
    // caller is task_queue, so ctx_server can be accessed without holding locks
    std::unique_lock<std::mutex> lock(mutex_cache);

    if (is_sleeping) {
        cached_models  = get_res_models(*meta);
        cached_props   = get_res_props(*meta, params, true);
        cached_metrics = ctx_server.get_metrics();

        should_reset_buckets = false;

        SRV_DBG("%s\n", "cached responses updated");

    } else if (should_reset_buckets) {
        // a scrape during sleep already reported these buckets
        ctx_server.reset_metrics_bucket();

        should_reset_buckets = false;
    }
}
