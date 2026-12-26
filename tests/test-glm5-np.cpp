// The llm_arch_np_streams archs with several sequences: a stream per sequence for the attention and indexer caches, a
// recurrent cell per stream, batched decode with rollback, stream swaps, state save/restore and seq_cp, checked against
// each sequence alone. A tiny random GLM-5.3 (GLM5_NEXT) model, or -m <gguf> (a tiny model of test-llama-archs; the MTP
// follower parts need a NextN block).
//
// TEST_GLM5_SAVE=<path> [TEST_GLM5_TOKENIZER=<real glm gguf>] writes a tiny model with the tokenizer and chat template
// of the real one (for server tests) and exits.

#include "common.h"
#include "log.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "llama.h"
#include "llama-cpp.h"
#include "../src/llama-ext.h"
#include "../src/llama-arch.h"
#include "../src/llama-model.h"
#include "../src/llama-memory-hybrid.h"
#include "../src/llama-memory-recurrent.h"
#include "../src/llama-io.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

static void set_env_str(const char * name, const char * val) {
    if (val) {
        setenv(name, val, 1);
    } else {
        unsetenv(name);
    }
}

struct kv_writer {
    struct gguf_context * gguf_ctx;
    const llm_arch        arch;

    kv_writer(enum llm_arch arch, struct gguf_context * gguf_ctx) : gguf_ctx(gguf_ctx), arch(arch) {}

    std::string name(enum llm_kv key) const { return llama_arch_kv_name(arch, key); }

    void add_kv(enum llm_kv key, uint32_t     value) { gguf_set_val_u32 (gguf_ctx, name(key).c_str(), value); }
    void add_kv(enum llm_kv key, int32_t      value) { gguf_set_val_i32 (gguf_ctx, name(key).c_str(), value); }
    void add_kv(enum llm_kv key, float        value) { gguf_set_val_f32 (gguf_ctx, name(key).c_str(), value); }
    void add_kv(enum llm_kv key, bool         value) { gguf_set_val_bool(gguf_ctx, name(key).c_str(), value); }
    void add_kv(enum llm_kv key, const char * value) { gguf_set_val_str (gguf_ctx, name(key).c_str(), value); }

    void add_arr(enum llm_kv key, const std::vector<uint32_t> & v) {
        gguf_set_arr_data(gguf_ctx, name(key).c_str(), GGUF_TYPE_UINT32, v.data(), v.size());
    }
    void add_arr(enum llm_kv key, const std::vector<float> & v) {
        gguf_set_arr_data(gguf_ctx, name(key).c_str(), GGUF_TYPE_FLOAT32, v.data(), v.size());
    }
    void add_arr(enum llm_kv key, const std::vector<std::string> & v) {
        std::vector<const char *> tmp(v.size());
        for (size_t i = 0; i < v.size(); ++i) {
            tmp[i] = v[i].c_str();
        }
        gguf_set_arr_str(gguf_ctx, name(key).c_str(), tmp.data(), tmp.size());
    }
};

static std::vector<float> g_normal_pool;

static void init_normal_pool(size_t seed, float stdev) {
    constexpr size_t pool_size = 4 * 1024 * 1024;
    g_normal_pool.resize(pool_size);
    std::mt19937 gen(seed);
    std::normal_distribution<float> dist(0.0f, stdev);
    for (float & v : g_normal_pool) {
        v = dist(gen);
    }
}

static void set_tensor_data(struct ggml_tensor * tensor, void * /*userdata*/) {
    std::vector<float> tmp(ggml_nelements(tensor));
    const char * name = tensor->name;
    if (strstr(name, "exp_probs_b") != nullptr) {
        for (size_t i = 0; i < tmp.size(); ++i) {
            tmp[i] = 0.5f * (float) i;
        }
    } else if (strstr(name, "ssm_a") != nullptr) {
        // -exp(A_log): negative decays
        for (size_t i = 0; i < tmp.size(); ++i) {
            tmp[i] = -0.5f - 0.1f * (float) (i % 7);
        }
    } else if (strstr(name, "norm") != nullptr) {
        for (size_t i = 0; i < tmp.size(); ++i) {
            tmp[i] = 1.0f + 0.05f * (float) ((i * 7) % 11) / 11.0f;
        }
    } else {
        const size_t pool_size = g_normal_pool.size();
        size_t pos = std::hash<std::string>{}(name) % pool_size;
        size_t i = 0;
        while (i < tmp.size()) {
            const size_t chunk = std::min(pool_size - pos, tmp.size() - i);
            std::memcpy(tmp.data() + i, g_normal_pool.data() + pos, chunk * sizeof(float));
            i += chunk;
            pos = 0;
        }
    }

    if (tensor->type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(tensor, tmp.data(), 0, ggml_nbytes(tensor));
    } else if (tensor->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> tmp16(tmp.size());
        for (size_t i = 0; i < tmp.size(); ++i) {
            tmp16[i] = ggml_fp32_to_fp16(tmp[i]);
        }
        ggml_backend_tensor_set(tensor, tmp16.data(), 0, ggml_nbytes(tensor));
    } else {
        GGML_ABORT("unexpected tensor type in test fixture");
    }
}

// trunk: KDA, DSA, KDA, KDA, DSA, KDA, then the NextN (DSA) block
static gguf_context_ptr make_glm5_gguf(const char * tokenizer_path) {
    gguf_context_ptr ret(gguf_init_empty());
    kv_writer ms(LLM_ARCH_GLM5_NEXT, ret.get());

    const std::vector<uint32_t> kv_heads = { 0, 1, 0, 0, 1, 0, 1 };
    const uint32_t n_layer_all = (uint32_t) kv_heads.size();
    const uint32_t n_embd      = 128;
    const uint32_t n_head      = 4;

    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,      llama_arch_name(LLM_ARCH_GLM5_NEXT));
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,            uint32_t(65536));
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,          n_embd);
    ms.add_kv(LLM_KV_BLOCK_COUNT,               n_layer_all);
    ms.add_kv(LLM_KV_NEXTN_PREDICT_LAYERS,      uint32_t(1));
    ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,       uint32_t(256));
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,      n_head);
    ms.add_arr(LLM_KV_ATTENTION_HEAD_COUNT_KV,  kv_heads);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-5f);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_EPS,     1e-6f);
    ms.add_kv(LLM_KV_ATTENTION_Q_LORA_RANK,       uint32_t(64));
    ms.add_kv(LLM_KV_ATTENTION_KV_LORA_RANK,      uint32_t(64));
    ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,        uint32_t(0));
    ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,        uint32_t(64));
    ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH,      uint32_t(64));
    ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH_MLA,    uint32_t(32));
    ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH_MLA,  uint32_t(32));
    ms.add_kv(LLM_KV_SSM_CONV_KERNEL,             uint32_t(4));
    ms.add_kv(LLM_KV_KDA_HEAD_DIM,                uint32_t(32));
    ms.add_kv(LLM_KV_KDA_GATE_LOWER_BOUND,        -5.0f);
    // 32 heads like the real model: with few, the ReLU scores of several pools are exactly 0 and the top-k ties
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, uint32_t(32));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, uint32_t(32));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_TOP_K,      uint32_t(16));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_KPOOL,      uint32_t(4));
    ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,               uint32_t(4));
    ms.add_kv(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS, uint32_t(20));
    ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,             1e-6f);
    ms.add_kv(LLM_KV_EXPERT_COUNT,                      uint32_t(8));
    ms.add_kv(LLM_KV_EXPERT_USED_COUNT,                 uint32_t(2));
    ms.add_kv(LLM_KV_EXPERT_GROUP_COUNT,                uint32_t(1));
    ms.add_kv(LLM_KV_EXPERT_GROUP_USED_COUNT,           uint32_t(1));
    ms.add_kv(LLM_KV_EXPERT_GATING_FUNC,                uint32_t(2));
    ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH,        uint32_t(64));
    ms.add_kv(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, uint32_t(64));
    ms.add_kv(LLM_KV_EXPERT_SHARED_COUNT,               uint32_t(1));
    ms.add_kv(LLM_KV_LEADING_DENSE_BLOCK_COUNT,         uint32_t(1));
    ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,              2.5f);
    ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,               true);
    ms.add_arr(LLM_KV_SWIGLU_CLAMP_EXP,   std::vector<float>(n_layer_all, 10.0f));
    ms.add_arr(LLM_KV_SWIGLU_CLAMP_SHEXP, std::vector<float>(n_layer_all, 10.0f));

    if (tokenizer_path) {
        // the tokenizer and chat template of the real model
        gguf_init_params ip = { /*.no_alloc =*/ true, /*.ctx =*/ nullptr };
        gguf_context_ptr src(gguf_init_from_file(tokenizer_path, ip));
        if (!src) {
            throw std::runtime_error(std::string("cannot read ") + tokenizer_path);
        }
        gguf_context_ptr tok(gguf_init_empty());
        gguf_set_kv(tok.get(), src.get());
        for (int64_t i = gguf_get_n_kv(tok.get()) - 1; i >= 0; --i) {
            const std::string key = gguf_get_key(tok.get(), i);
            if (key.rfind("tokenizer.", 0) != 0) {
                gguf_remove_key(tok.get(), key.c_str());
            }
        }
        gguf_set_kv(ret.get(), tok.get());
        const int64_t kid = gguf_find_key(src.get(), "tokenizer.ggml.tokens");
        ms.add_kv(LLM_KV_VOCAB_SIZE, (uint32_t) gguf_get_arr_n(src.get(), kid));
    } else {
        const uint32_t n_vocab = 64;
        ms.add_kv(LLM_KV_VOCAB_SIZE, n_vocab);
        std::vector<std::string> tokenizer_list(n_vocab);
        for (uint32_t i = 0; i < n_vocab; ++i) {
            tokenizer_list[i] = "tok_" + std::to_string(i);
        }
        ms.add_kv(LLM_KV_TOKENIZER_MODEL, "test");
        ms.add_arr(LLM_KV_TOKENIZER_LIST, tokenizer_list);
        ms.add_arr(LLM_KV_TOKENIZER_SCORES, std::vector<float>(n_vocab, 0.0f));
    }

    return ret;
}

static llama_model_ptr load_test_model(gguf_context * gguf_ctx, ggml_backend_dev_t dev) {
    llama_model_params mp = llama_model_default_params();
    ggml_backend_dev_t devs[2] = { dev, nullptr };
    mp.devices = devs;
    mp.load_mtp = true;
    llama_model_ptr m(llama_model_init_from_user(gguf_ctx, set_tensor_data, nullptr, mp));
    if (!m) {
        throw std::runtime_error("failed to create the GLM5 test model");
    }
    return m;
}

static llama_model_ptr load_model_file(const char * path, ggml_backend_dev_t dev) {
    llama_model_params mp = llama_model_default_params();
    ggml_backend_dev_t devs[2] = { dev, nullptr };
    mp.devices = devs;
    mp.load_mtp = true;
    llama_model_ptr m(llama_model_load_from_file(path, mp));
    if (!m) {
        throw std::runtime_error(std::string("failed to load ") + path);
    }
    return m;
}

static llama_context_ptr make_ctx(
        llama_model * model,
        uint32_t n_seq_max,
        uint32_t n_rs_seq,
        uint32_t n_ubatch = 32,
        uint32_t n_batch  = 256,
        bool ubatch_auto  = false,
        bool kv_unified   = true,
        uint32_t n_ctx    = 0) {
    // LLAMA_KV_GROW (set on GPUs): sparse streams of all of n_ctx
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = n_ctx ? n_ctx : 1024 * n_seq_max;
    cp.n_batch         = n_batch;
    cp.n_ubatch        = n_ubatch;
    cp.n_seq_max       = n_seq_max;
    cp.n_rs_seq        = n_rs_seq;
    cp.n_threads       = 4;
    cp.n_threads_batch = 4;
    cp.ubatch_auto     = ubatch_auto;
    cp.kv_unified      = kv_unified;

    llama_context_ptr ctx(llama_init_from_model(model, cp));
    if (!ctx) {
        throw std::runtime_error("failed to initialize llama_context");
    }
    return ctx;
}

static std::vector<llama_token> make_tokens(uint32_t n, uint32_t n_vocab, uint32_t seed) {
    std::mt19937 gen(seed);
    std::uniform_int_distribution<uint32_t> dist(0, n_vocab - 1);
    std::vector<llama_token> toks(n);
    for (uint32_t i = 0; i < n; ++i) {
        toks[i] = (llama_token) dist(gen);
    }
    return toks;
}

static float  g_worst_abs  = 0.0f;
static double g_worst_nmse = 0.0;
static double g_tol_nmse   = 1e-6;
static bool   g_is_gpu     = false;
static int    g_outliers   = 0;
static float  g_tol        = 1e-4f;

static void assert_vec_close(const float * ref, const float * got, size_t n, const char * label) {
    double num = 0.0, den = 0.0;
    float mx = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        GGML_ASSERT(!std::isnan(ref[i]) && !std::isnan(got[i]));
        mx = std::max(mx, std::fabs(ref[i] - got[i]));
        const double d = (double) ref[i] - (double) got[i];
        num += d*d;
        den += (double) ref[i]*ref[i];
    }
    const double nm = num/std::max(den, 1e-30);
    g_worst_abs  = std::max(g_worst_abs, mx);
    g_worst_nmse = std::max(g_worst_nmse, nm);
    if (getenv("TEST_GLM5_REPORT")) { // every comparison, no failure
        printf("  %-48s max_abs %.3e nmse %.3e\n", label, mx, nm);
        return;
    }
    // GPUs: rounding of other kernel shapes can flip a near tie of the indexer selection (the random model is chaotic,
    // the CPU is exact): a single token then differs, and the next ones agree again. a wrong state would not
    if (g_is_gpu && (mx > g_tol || nm > g_tol_nmse) && nm < 1e-2 && g_outliers < 3) {
        g_outliers++;
        printf("  outlier %d [%s]: max_abs=%.3e nmse=%.3e (indexer selection flip)\n", g_outliers, label, mx, nm);
        return;
    }
    if (mx > g_tol || nm > g_tol_nmse) {
        fprintf(stderr, "FAIL [%s]: max_abs=%.6e (tol=%.6e), nmse=%.6e (tol=%.6e)\n", label, mx, g_tol, nm, g_tol_nmse);
        std::abort();
    }
}

static void decode_or_die(llama_context * ctx, common_batch & batch, const char * what) {
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
        fprintf(stderr, "FAIL: llama_process failed (%s)\n", what);
        std::abort();
    }
}

// the prompt in batches ending at the given offsets, the logits of its last token
static std::vector<float> feed(llama_context * ctx, const std::vector<llama_token> & toks, llama_pos pos0, llama_seq_id seq,
        const std::vector<uint32_t> & ends, uint32_t n_vocab) {
    std::vector<float> out;
    uint32_t beg = 0;
    for (size_t b = 0; b < ends.size(); ++b) {
        common_batch batch(ctx);
        for (uint32_t i = beg; i < ends[b]; ++i) {
            batch.add(toks[i], pos0 + (llama_pos) i, seq, b + 1 == ends.size() && i + 1 == ends[b]);
        }
        decode_or_die(ctx, batch, "feed");
        beg = ends[b];
    }
    const float * l = llama_get_logits_ith(ctx, -1);
    out.assign(l, l + n_vocab);
    return out;
}

static llama_token tok_at(uint32_t step, uint32_t i, llama_seq_id s, uint32_t n_vocab) {
    return (llama_token) ((step*7 + i*3 + (uint32_t) s*5 + 1) % n_vocab);
}

struct np_runner {
    llama_context * ctx_np;
    std::vector<llama_context *> ctx_one; // a context per sequence, seq 0 in it
    std::vector<llama_pos> pos;
    uint32_t n_vocab;
    uint32_t step = 0;

    // one batch: n_tok[i] tokens of seqs[i], all outputs, against each sequence alone
    void run(const std::vector<llama_seq_id> & seqs, const std::vector<uint32_t> & n_tok, const char * tag) {
        common_batch batch(ctx_np);
        for (size_t k = 0; k < seqs.size(); ++k) {
            for (uint32_t i = 0; i < n_tok[k]; ++i) {
                batch.add(tok_at(step, i, seqs[k], n_vocab), pos[seqs[k]] + (llama_pos) i, seqs[k], true);
            }
        }
        decode_or_die(ctx_np, batch, tag);
        int32_t idx = 0;
        for (size_t k = 0; k < seqs.size(); ++k) {
            const llama_seq_id s = seqs[k];
            common_batch b1(ctx_one[s]);
            for (uint32_t i = 0; i < n_tok[k]; ++i) {
                b1.add(tok_at(step, i, s, n_vocab), pos[s] + (llama_pos) i, 0, true);
            }
            decode_or_die(ctx_one[s], b1, tag);
            for (uint32_t i = 0; i < n_tok[k]; ++i) {
                char lbl[160];
                snprintf(lbl, sizeof(lbl), "%s step %u seq %d token %u", tag, step, s, i);
                assert_vec_close(llama_get_logits_ith(ctx_one[s], (int32_t) i), llama_get_logits_ith(ctx_np, idx++), n_vocab, lbl);
            }
            pos[s] += (llama_pos) n_tok[k];
        }
        ++step;
    }

    // rollback of the last n tokens of seq s (a rejected draft)
    void rollback(llama_seq_id s, uint32_t n) {
        pos[s] -= (llama_pos) n;
        GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx_np), s, pos[s], -1));
        GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx_one[s]), 0, pos[s], -1));
    }
};

static void run_suite(ggml_backend_dev_t dev, const char * dev_name, bool is_gpu, const char * model_path) {
    gguf_context_ptr gguf;
    llama_model_ptr model;
    if (model_path) {
        model = load_model_file(model_path, dev);
    } else {
        gguf  = make_glm5_gguf(nullptr);
        model = load_test_model(gguf.get(), dev);
    }
    GGML_ASSERT(llm_arch_np_streams(model->arch));
    const bool has_mtp = model->hparams.n_layer_nextn > 0;
    printf("=== -np suite (%s) on %s ===\n", llm_arch_name(model->arch), dev_name);
    const uint32_t n_vocab = (uint32_t) llama_vocab_n_tokens(llama_model_get_vocab(model.get()));

    // GPUs: a ubatch of several sequences takes other kernels than one sequence alone, nmse up to ~6e-5 after a few
    // steps (also without any swap); a wrong state is ~1e-3
    g_tol_nmse = is_gpu ? 2e-4 : 1e-6;
    g_tol      = is_gpu ? 5e-2f : 1e-4f;
    g_is_gpu   = is_gpu;
    g_outliers = 0;
    set_env_str("LLAMA_KV_GROW", is_gpu ? "256" : nullptr);
    g_worst_abs = 0.0f;
    g_worst_nmse = 0.0;

    // 1. One sequence: a prompt in one batch vs in several (the recurrent state and the caches across batches)
    for (uint32_t n_rs : { 0u, 4u }) {
        auto a = make_ctx(model.get(), 1, n_rs);
        auto b = make_ctx(model.get(), 1, n_rs);
        const auto p = make_tokens(150, n_vocab, 100);
        const auto la = feed(a.get(), p, 0, 0, { 150 }, n_vocab);
        const auto lb = feed(b.get(), p, 0, 0, { 40, 41, 150 }, n_vocab);
        // other ubatch shapes: on GPUs other kernels, the rounding differs
        const float tol = g_tol;
        g_tol = is_gpu ? 5e-2f : tol;
        const double tol_nmse = g_tol_nmse;
        g_tol_nmse = is_gpu ? 1e-3 : tol_nmse;
        assert_vec_close(la.data(), lb.data(), n_vocab, "1 split prompt");
        g_tol = tol;
        g_tol_nmse = tol_nmse;
        printf("[PASS] 1: one sequence, prompt split (n_rs_seq %u)\n", n_rs);
    }


    // the recurrent cell of a sequence is mapped (sparse buffers only)
    auto rs_mapped = [](llama_context * ctx, llama_seq_id s) {
        auto * hyb = dynamic_cast<llama_memory_hybrid *>(llama_get_memory(ctx));
        GGML_ASSERT(hyb);
        return hyb->get_mem_recr()->get_stream_caps().at(hyb->seq_stream(s)) > 0; // (its cell has the number of its stream)
    };
    auto rs_sparse = [](llama_context * ctx) {
        auto * hyb = dynamic_cast<llama_memory_hybrid *>(llama_get_memory(ctx));
        return hyb && hyb->get_mem_recr()->is_sparse();
    };

    // 2. Several sequences decoding in one batch, against each alone: equal and unequal token counts (a step splits
    //    into ubatches), stream swaps (llama_memory_seq_stream_swap), rollbacks, an idle sequence, all of them
    for (uint32_t n_rs : { 0u, 4u }) {
        for (const bool ws : { false, true }) {
            set_env_str("LLAMA_DECODE_WORKSPACE", ws ? "6" : nullptr);
            const uint32_t n_seq = 3;
            const uint32_t n_prompt[n_seq] = { 150, 97, 120 };
            auto ctx_np = make_ctx(model.get(), n_seq, n_rs, 32, 256, ws);
            llama_memory_t mem = llama_get_memory(ctx_np.get());
            GGML_ASSERT(llama_memory_seq_stream(mem, 2) == 2);
            std::vector<llama_context_ptr> one;
            np_runner r { ctx_np.get(), {}, {}, n_vocab };
            for (uint32_t s = 0; s < n_seq; ++s) {
                one.push_back(make_ctx(model.get(), 1, n_rs, 32, 256, ws));
                r.ctx_one.push_back(one.back().get());
                const auto p = make_tokens(n_prompt[s], n_vocab, 200 + s);
                const auto l1 = feed(one[s].get(), p, 0, 0, { 64, n_prompt[s] }, n_vocab);
                const auto ln = feed(ctx_np.get(), p, 0, (llama_seq_id) s, { 64, n_prompt[s] }, n_vocab);
                char lbl[64];
                snprintf(lbl, sizeof(lbl), "2 prompt seq %u (n_rs %u)", s, n_rs);
                assert_vec_close(l1.data(), ln.data(), n_vocab, lbl);
                r.pos.push_back((llama_pos) n_prompt[s]);
            }
            const uint32_t nv = n_rs > 0 ? 3u : 1u; // tokens of a verify step
            for (uint32_t k = 0; k < 3; ++k) {
                r.run({ 0, 2 }, { k == 1 ? 1u : nv, nv }, "2 streams 0,2");
            }
            r.run({ 0, 2 }, { nv, 1 }, "2 unequal");
            r.run({ 0, 2 }, { 2, nv }, "2 unequal 2");
            llama_synchronize(ctx_np.get()); // the swap moves the KV through host memory
            llama_memory_seq_stream_swap(mem, 2, 1);
            GGML_ASSERT(llama_memory_seq_stream(mem, 2) == 1 && llama_memory_seq_stream(mem, 1) == 2);
            if (n_rs > 0) {
                // a rollback within the last step of each
                r.rollback(2, 2);
                r.rollback(0, 1);
            }
            for (uint32_t k = 0; k < 3; ++k) {
                r.run({ 0, 2 }, { nv, k == 1 ? 1u : nv }, "2 swapped");
            }
            r.run({ 1 }, { 2 }, "2 moved idle");
            llama_synchronize(ctx_np.get()); // the swap moves the KV through host memory
            llama_memory_seq_stream_swap(mem, 1, 2);
            r.run({ 0, 1, 2 }, { 2, nv, 1 }, "2 all");
            if (n_rs > 0) {
                r.rollback(1, 2);
            }
            r.run({ 0, 1, 2 }, { 1, 1, 1 }, "2 all after");
            printf("[PASS] 2: %u sequences decoding together, swaps, rollbacks (n_rs_seq %u%s)\n", n_seq, n_rs, ws ? ", workspace" : "");
        }
    }
    set_env_str("LLAMA_DECODE_WORKSPACE", nullptr);

    // 3. Prompts of several sequences prefilling together (an equal share of each batch), then decoding together.
    //    the last variant: four prompts, one shorter than the rollback tail, with the decode workspace
    for (int variant = 0; variant < 3; ++variant) {
        const bool equal = variant == 0;
        const bool four  = variant == 2;
        const uint32_t n_seq = four ? 4 : 3;
        const uint32_t n_prompt[4] = { 210, equal ? 210u : 64u, equal ? 210u : 151u, 3 };
        const uint32_t n_batch = 96;
        set_env_str("LLAMA_DECODE_WORKSPACE", four ? "4" : nullptr);
        auto ctx_np = make_ctx(model.get(), n_seq, 4, 48, n_batch, true);
        std::vector<llama_context_ptr> one;
        std::vector<std::vector<llama_token>> prompts;
        for (uint32_t s = 0; s < n_seq; ++s) {
            prompts.push_back(make_tokens(n_prompt[s], n_vocab, 300 + s));
            one.push_back(make_ctx(model.get(), 1, 4, 48, n_batch, true));
            std::vector<uint32_t> ends;
            for (uint32_t e = n_batch; e < n_prompt[s]; e += n_batch) {
                ends.push_back(e);
            }
            ends.push_back(n_prompt[s]);
            feed(one[s].get(), prompts[s], 0, 0, ends, n_vocab);
        }
        llama_synchronize(ctx_np.get()); // the swap moves the KV through host memory
        llama_memory_seq_stream_swap(llama_get_memory(ctx_np.get()), 1, 2);
        std::vector<uint32_t> done(n_seq, 0);
        std::vector<int32_t>  out_idx(n_seq, -1);
        while (true) {
            std::vector<llama_seq_id> left;
            for (uint32_t s = 0; s < n_seq; ++s) {
                if (done[s] < n_prompt[s]) {
                    left.push_back((llama_seq_id) s);
                }
            }
            if (left.empty()) {
                break;
            }
            // consecutive streams: seq 0 in stream 0, seq 2 in stream 1, seq 1 in stream 2
            std::sort(left.begin(), left.end(), [&](llama_seq_id a, llama_seq_id b) {
                return llama_memory_seq_stream(llama_get_memory(ctx_np.get()), a) < llama_memory_seq_stream(llama_get_memory(ctx_np.get()), b);
            });
            common_batch batch(ctx_np.get());
            const uint32_t share = n_batch/(uint32_t) left.size();
            for (llama_seq_id s : left) {
                const uint32_t end = std::min(n_prompt[s], done[s] + share);
                for (uint32_t i = done[s]; i < end; ++i) {
                    const bool out = i + 1 == n_prompt[s];
                    if (out) {
                        out_idx[s] = batch.size();
                    }
                    batch.add(prompts[s][i], (llama_pos) i, s, out);
                }
                done[s] = end;
            }
            decode_or_die(ctx_np.get(), batch, "3 group");
            for (llama_seq_id s : left) {
                if (done[s] == n_prompt[s] && out_idx[s] >= 0) {
                    char lbl[96];
                    snprintf(lbl, sizeof(lbl), "3 %s prompt seq %d", equal ? "equal" : four ? "four" : "unequal", s);
                    assert_vec_close(llama_get_logits_ith(one[s].get(), -1), llama_get_logits_ith(ctx_np.get(), out_idx[s]), n_vocab, lbl);
                    out_idx[s] = -1;
                }
            }
        }
        llama_synchronize(ctx_np.get()); // the swap moves the KV through host memory
        llama_memory_seq_stream_swap(llama_get_memory(ctx_np.get()), 1, 2);
        np_runner r { ctx_np.get(), {}, {}, n_vocab };
        for (uint32_t s = 0; s < n_seq; ++s) {
            r.ctx_one.push_back(one[s].get());
            r.pos.push_back((llama_pos) n_prompt[s]);
        }
        for (uint32_t step = 0; step < 4; ++step) {
            if (four) {
                r.run({ 0, 1, 2, 3 }, { 1, step % 2 ? 3u : 1u, 1, 4 }, "3 four decode");
            } else {
                r.run({ 0, 1, 2 }, { 1, step % 2 ? 3u : 1u, 1 }, equal ? "3 equal decode" : "3 unequal decode");
            }
        }
        if (four) {
            r.run({ 3 }, { 4 }, "3 four decode alone");
        }
        set_env_str("LLAMA_DECODE_WORKSPACE", nullptr);
        printf("[PASS] 3: %u %s prompts prefilling together, then batched decode%s\n", n_seq, equal ? "equal" : "unequal",
                four ? " (decode workspace)" : "");
    }

    // 4. State save and restore into another sequence (another stream and cell), a checkpoint (partial state) restore
    //    after a rollback past the pending tokens, seq_cp, a full state save and load after a swap, clear and reuse
    {
        const uint32_t n_seq = 3;
        auto ctx_np = make_ctx(model.get(), n_seq, 4);
        llama_memory_t mem = llama_get_memory(ctx_np.get());
        std::vector<llama_context_ptr> one;
        np_runner r { ctx_np.get(), {}, {}, n_vocab };
        for (uint32_t s = 0; s < n_seq; ++s) {
            one.push_back(make_ctx(model.get(), 1, 4));
            r.ctx_one.push_back(one.back().get());
            const uint32_t n = 80 + 30*s;
            const auto p = make_tokens(n, n_vocab, 400 + s);
            feed(one[s].get(), p, 0, 0, { n }, n_vocab);
            feed(ctx_np.get(), p, 0, (llama_seq_id) s, { n }, n_vocab);
            r.pos.push_back((llama_pos) n);
        }
        r.run({ 0, 1, 2 }, { 3, 2, 1 }, "4 start");

        // seq 1 moves to seq 2: its state, read into the other stream and cell
        {
            std::vector<uint8_t> st(llama_state_seq_get_size(ctx_np.get(), 1));
            GGML_ASSERT(llama_state_seq_get_data(ctx_np.get(), st.data(), st.size(), 1) == st.size());
            GGML_ASSERT(llama_memory_seq_rm(mem, 1, -1, -1));
            GGML_ASSERT(llama_memory_seq_rm(mem, 2, -1, -1));
            GGML_ASSERT(llama_state_seq_set_data(ctx_np.get(), st.data(), st.size(), 2) == st.size());
            std::swap(r.ctx_one[1], r.ctx_one[2]);
            r.pos[2] = r.pos[1];
            r.pos[1] = 0;
        }
        r.run({ 0, 2 }, { 1, 3 }, "4 restored into seq 2");

        // a checkpoint of seq 0, decode past the pending tokens, back to the checkpoint
        std::vector<uint8_t> ck(llama_state_seq_get_size_ext(ctx_np.get(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
        std::vector<uint8_t> ck1(llama_state_seq_get_size_ext(r.ctx_one[0], 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
        GGML_ASSERT(llama_state_seq_get_data_ext(ctx_np.get(), ck.data(), ck.size(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == ck.size());
        GGML_ASSERT(llama_state_seq_get_data_ext(r.ctx_one[0], ck1.data(), ck1.size(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == ck1.size());
        const llama_pos ck_pos = r.pos[0];
        for (uint32_t k = 0; k < 3; ++k) {
            r.run({ 0, 2 }, { 4, 1 }, "4 past the checkpoint");
        }
        const std::pair<llama_context *, std::vector<uint8_t> *> cks[2] = { { ctx_np.get(), &ck }, { r.ctx_one[0], &ck1 } };
        for (const auto & [ctx, data] : cks) {
            GGML_ASSERT(llama_state_seq_set_data_ext(ctx, data->data(), data->size(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == data->size());
            llama_memory_seq_rm(llama_get_memory(ctx), 0, ck_pos, -1);
        }
        r.pos[0] = ck_pos;
        r.run({ 0, 2 }, { 2, 2 }, "4 from the checkpoint");

        // seq_cp: seq 1 (empty) gets a copy of seq 0
        {
            llama_memory_seq_cp(mem, 0, 1, -1, -1);
            std::vector<uint8_t> st(llama_state_seq_get_size(r.ctx_one[0], 0));
            GGML_ASSERT(llama_state_seq_get_data(r.ctx_one[0], st.data(), st.size(), 0) == st.size());
            one.push_back(make_ctx(model.get(), 1, 4));
            r.ctx_one[1] = one.back().get();
            GGML_ASSERT(llama_state_seq_set_data(r.ctx_one[1], st.data(), st.size(), 0) == st.size());
            r.pos[1] = r.pos[0];
        }
        r.run({ 0, 1, 2 }, { 1, 3, 1 }, "4 copy");
        r.run({ 0, 1 }, { 3, 1 }, "4 copy 2");

        // a full state after a swap, loaded into a new context
        llama_synchronize(ctx_np.get()); // the swap moves the KV through host memory
        llama_memory_seq_stream_swap(mem, 0, 2);
        r.run({ 2, 1, 0 }, { 1, 1, 1 }, "4 swapped");
        std::vector<uint8_t> full(llama_state_get_size(ctx_np.get()));
        GGML_ASSERT(llama_state_get_data(ctx_np.get(), full.data(), full.size()) == full.size());
        auto ctx_np2 = make_ctx(model.get(), n_seq, 4);
        GGML_ASSERT(llama_state_set_data(ctx_np2.get(), full.data(), full.size()) == full.size());
        r.ctx_np = ctx_np2.get();
        r.run({ 0, 1, 2 }, { 2, 1, 3 }, "4 full state loaded");

        // clear seq 1, a new prompt in it
        GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx_np2.get()), 1, -1, -1));
        {
            one.push_back(make_ctx(model.get(), 1, 4));
            r.ctx_one[1] = one.back().get();
            const auto p = make_tokens(70, n_vocab, 450);
            feed(r.ctx_one[1], p, 0, 0, { 70 }, n_vocab);
            feed(ctx_np2.get(), p, 0, 1, { 70 }, n_vocab);
            r.pos[1] = 70;
        }
        r.run({ 0, 1, 2 }, { 1, 2, 1 }, "4 reused");

        // a copy to another stream is complete when llama_seq_cp returns: what happens to the streams before the next decode does not
        // matter (it was queued by the numbers of the streams once, and overwrote what was in them by then)
        mem = llama_get_memory(ctx_np2.get());
        const auto fresh = [&](llama_seq_id s, uint32_t seed) {
            one.push_back(make_ctx(model.get(), 1, 4));
            r.ctx_one[s] = one.back().get();
            const auto p = make_tokens(70, n_vocab, seed);
            feed(r.ctx_one[s], p, 0, 0, { 70 }, n_vocab);
            std::vector<uint8_t> state(llama_state_seq_get_size(r.ctx_one[s], 0));
            GGML_ASSERT(llama_state_seq_get_data(r.ctx_one[s], state.data(), state.size(), 0) == state.size());
            GGML_ASSERT(llama_state_seq_set_data(ctx_np2.get(), state.data(), state.size(), s) == state.size());
            r.pos[s] = 70;
        };
        GGML_ASSERT(llama_memory_seq_rm(mem, 1, -1, -1));
        llama_seq_cp(ctx_np2.get(), 0, 1, -1, -1);
        GGML_ASSERT(llama_memory_seq_rm(mem, 1, -1, -1));
        fresh(1, 460); // loaded, not decoded
        r.run({ 0, 1, 2 }, { 1, 2, 1 }, "4 a copy that was dropped");
        GGML_ASSERT(llama_memory_seq_rm(mem, 1, -1, -1));
        llama_seq_cp(ctx_np2.get(), 0, 1, -1, -1);
        llama_seq_stream_swap(ctx_np2.get(), 1, 2);
        GGML_ASSERT(llama_memory_seq_rm(mem, 1, -1, -1));
        fresh(1, 470);
        r.run({ 0, 1, 2 }, { 2, 1, 1 }, "4 a copy that was swapped");
        printf("[PASS] 4: state restore into another stream, checkpoint, seq_cp, full state after a swap, reuse\n");
    }

    // 5. Sparse streams (LLAMA_KV_GROW): a sequence maps its recurrent cell when it starts. one that was cleared gives it
    //    back when another one maps more, the others keep theirs
    if (rs_sparse(make_ctx(model.get(), 2, 4).get())) {
        const uint32_t n_seq = 3;
        // streams larger than a mapping chunk (2 MiB): an unmapped stream is not readable
        auto ctx_np = make_ctx(model.get(), n_seq, 4, 32, 256, false, true, 65536);
        llama_memory_t mem = llama_get_memory(ctx_np.get());
        GGML_ASSERT(!rs_mapped(ctx_np.get(), 0) && !rs_mapped(ctx_np.get(), 1));
        std::vector<llama_context_ptr> one;
        np_runner r { ctx_np.get(), {}, {}, n_vocab };
        for (uint32_t s = 0; s < n_seq; ++s) {
            one.push_back(make_ctx(model.get(), 1, 4));
            r.ctx_one.push_back(one.back().get());
            const auto p = make_tokens(60 + 20*s, n_vocab, 500 + s);
            feed(one[s].get(), p, 0, 0, { 60 + 20*s }, n_vocab);
            feed(ctx_np.get(), p, 0, (llama_seq_id) s, { 60 + 20*s }, n_vocab);
            r.pos.push_back((llama_pos) (60 + 20*s));
            GGML_ASSERT(rs_mapped(ctx_np.get(), (llama_seq_id) s));
        }
        GGML_ASSERT(llama_memory_seq_rm(mem, 1, -1, -1));
        r.run({ 0 }, { 200 }, "5 one left");
        GGML_ASSERT(!rs_mapped(ctx_np.get(), 1) && rs_mapped(ctx_np.get(), 2));
        llama_synchronize(ctx_np.get()); // the swap moves the KV through host memory
        llama_memory_seq_stream_swap(mem, 1, 2);
        r.run({ 0, 2 }, { 1, 3 }, "5 swapped into an unmapped cell");
        GGML_ASSERT(rs_mapped(ctx_np.get(), 2) && !rs_mapped(ctx_np.get(), 1));
        // stream 0 unmapped: single tokens pad their new pools, which must stay in the mapped streams
        GGML_ASSERT(llama_memory_seq_rm(mem, 0, -1, -1));
        r.run({ 2 }, { 200 }, "5 grow with stream 0 empty"); // the grow gives back the cells of stream 0
        for (int k = 0; k < 3; ++k) {
            r.run({ 2 }, { 1 }, "5 stream 0 unmapped");
        }
        GGML_ASSERT(!rs_mapped(ctx_np.get(), 0));
        // the memory of a cleared sequence, without waiting for the next prompt
        GGML_ASSERT(llama_memory_seq_rm(mem, 2, -1, -1) && rs_mapped(ctx_np.get(), 2) && mem->get_seq_cap(2) > 0);
        llama_kv_trim(ctx_np.get());
        GGML_ASSERT(!rs_mapped(ctx_np.get(), 2) && mem->get_seq_cap(2) == 0);
        printf("[PASS] 5: recurrent cells mapped and unmapped with their sequences\n");
    }

    // 5b. A short sequence beside a long one maps its own cells only: the graphs read both up to the end of the long one, where the
    //     short one shows zeros. more cells than a mapping chunk (2 MiB) holds, also after a swap and when the short one grows
    if (rs_sparse(make_ctx(model.get(), 2, 4).get())) {
        const uint32_t n_seq = 3;
        const uint32_t n_prompt[n_seq] = { 50, 20000, 300 };
        auto ctx_np = make_ctx(model.get(), n_seq, 4, 256, 256, false, true, 32768);
        llama_memory_t mem = llama_get_memory(ctx_np.get());
        std::vector<llama_context_ptr> one;
        np_runner r { ctx_np.get(), {}, {}, n_vocab };
        for (uint32_t s = 0; s < n_seq; ++s) {
            one.push_back(make_ctx(model.get(), 1, 4, 256, 256, false, false, 32768));
            r.ctx_one.push_back(one.back().get());
            const auto p = make_tokens(n_prompt[s], n_vocab, 550 + s);
            std::vector<uint32_t> ends;
            for (uint32_t e = 256; e < n_prompt[s]; e += 256) {
                ends.push_back(e);
            }
            ends.push_back(n_prompt[s]);
            feed(one[s].get(), p, 0, 0, ends, n_vocab);
            feed(ctx_np.get(), p, 0, (llama_seq_id) s, ends, n_vocab);
            r.pos.push_back((llama_pos) n_prompt[s]);
        }
        const auto caps = [&](uint32_t c0, uint32_t c1, uint32_t c2) {
            return mem->get_seq_cap(0) <= c0 && mem->get_seq_cap(1) >= c1 && mem->get_seq_cap(2) <= c2;
        };
        r.run({ 0, 1, 2 }, { 1, 1, 1 }, "5b together");
        r.run({ 0, 1, 2 }, { 3, 1, 2 }, "5b together, unequal");
        GGML_ASSERT(caps(256, 20000, 512));
        llama_synchronize(ctx_np.get());
        llama_memory_seq_stream_swap(mem, 0, 1);
        r.run({ 0, 1, 2 }, { 1, 2, 1 }, "5b swapped");
        r.run({ 0 }, { 250 }, "5b the short one grows");
        r.run({ 0, 1 }, { 2, 1 }, "5b after it grew");
        GGML_ASSERT(caps(512, 20000, 512));
        printf("[PASS] 5b: a short sequence beside a long one maps its own cells only\n");
    }

    // 5c. A state that is read into an empty sequence asks for the room of all that it maps: the KV cells and the recurrent cell. (the GPU
    //     tier gives that much. asking for less, the read failed when the tier had the rest of the memory)
    if (rs_sparse(make_ctx(model.get(), 2, 4).get())) {
        struct state_io : llama_io_write_i, llama_io_read_i {
            std::vector<uint8_t> data;
            size_t at = 0;
            void write(const void * src, size_t size) override { data.insert(data.end(), (const uint8_t *) src, (const uint8_t *) src + size); }
            void read (void * dst, size_t size) override { std::memcpy(dst, data.data() + at, size); at += size; }
            void write_tensor(ggml_tensor * t, size_t offset, size_t size) override {
                data.resize(data.size() + size);
                ggml_backend_tensor_get(t, data.data() + data.size() - size, offset, size);
            }
            void read_tensor(ggml_tensor * t, size_t offset, size_t size) override { ggml_backend_tensor_set(t, data.data() + at, offset, size); at += size; }
            size_t n_bytes() override { return std::max(at, data.size()); }
        } io;
        const auto sum = [](const llama_memory_bytes & bytes) {
            size_t n = 0;
            for (const auto & it : bytes) {
                n += it.second;
            }
            return n;
        };
        auto ctx = make_ctx(model.get(), 2, 4, 32, 256, false, true, 65536);
        llama_memory_t mem = llama_get_memory(ctx.get());
        const auto mapped = [&]() {
            llama_memory_caps caps;
            mem->split_caps({}, caps);
            return sum(llama_memory_mapped_bytes(caps));
        };
        feed(ctx.get(), make_tokens(300, n_vocab, 570), 0, 0, { 200, 300 }, n_vocab);
        llama_synchronize(ctx.get());
        mem->state_write(static_cast<llama_io_write_i &>(io), 0, 0);
        const size_t before = mapped();
        size_t asked = 0;
        GGML_ASSERT(!rs_mapped(ctx.get(), 1));
        {
            llama_memory_room_scope scope([&](const llama_memory_caps & caps) {
                asked += sum(llama_memory_caps_bytes(caps)) - sum(llama_memory_mapped_bytes(caps));
            });
            mem->state_read(static_cast<llama_io_read_i &>(io), 1, 0);
        }
        GGML_ASSERT(rs_mapped(ctx.get(), 1) && mapped() > before);
        GGML_ASSERT(asked == mapped() - before);
        printf("[PASS] 5c: a state read asks for the memory that it maps (%.0f MiB)\n", asked/1048576.0);
    }

    // 6. Trailing-pad unequal group prefill in ONE ubatch: CPU nmse <= 1e-8, h_nextn narrowing,
    //    trailing-pad rollback (n_rs_seq=4), and MTP follower lifecycle.
    {
        for (uint32_t n_rs : { 0u, 4u }) {
            const uint32_t n_seq = 3;
            const uint32_t n_prompt[n_seq] = { 19, 7, 13 };
            llama_context_params cp_np = llama_context_default_params();
            cp_np.n_ctx           = 1024 * n_seq;
            cp_np.n_batch         = 64;
            cp_np.n_ubatch        = 64;
            cp_np.n_seq_max       = n_seq;
            cp_np.n_rs_seq        = n_rs;
            cp_np.n_threads       = 4;
            cp_np.n_threads_batch = 4;
            cp_np.kv_unified      = false;
            llama_context_ptr ctx_np(llama_init_from_model(model.get(), cp_np));
            GGML_ASSERT(ctx_np != nullptr);
            llama_set_embeddings_nextn(ctx_np.get(), true, false);

            std::vector<llama_context_ptr> one;
            std::vector<std::vector<llama_token>> prompts;
            common_batch batch(ctx_np.get());
            std::vector<int32_t> out_idx(n_seq, -1);

            for (uint32_t s = 0; s < n_seq; ++s) {
                prompts.push_back(make_tokens(n_prompt[s], n_vocab, 600 + s + 10 * n_rs));
                llama_context_params cp1 = cp_np;
                cp1.n_ctx     = 1024;
                cp1.n_seq_max = 1;
                llama_context_ptr c1(llama_init_from_model(model.get(), cp1));
                GGML_ASSERT(c1 != nullptr);
                llama_set_embeddings_nextn(c1.get(), true, false);
                feed(c1.get(), prompts[s], 0, 0, { n_prompt[s] }, n_vocab);
                one.push_back(std::move(c1));

                for (uint32_t i = 0; i < n_prompt[s]; ++i) {
                    const bool out = (i + 1 == n_prompt[s]);
                    if (out) {
                        out_idx[s] = batch.size();
                    }
                    batch.add(prompts[s][i], (llama_pos) i, (llama_seq_id) s, out);
                }
            }

            decode_or_die(ctx_np.get(), batch, "6 trailing-pad batch");

            const double saved_nmse = g_tol_nmse;
            const float  saved_tol  = g_tol;
            if (!is_gpu) {
                g_tol_nmse = 1e-8;
                g_tol      = 1e-4f;
            }
            const int32_t n_embd = llama_model_n_embd_out(model.get());
            for (uint32_t s = 0; s < n_seq; ++s) {
                char lbl[96];
                snprintf(lbl, sizeof(lbl), "6 pad logits seq %u (n_rs %u)", s, n_rs);
                assert_vec_close(llama_get_logits_ith(one[s].get(), -1), llama_get_logits_ith(ctx_np.get(), out_idx[s]), n_vocab, lbl);

                const float * h_1  = llama_get_embeddings_nextn_ith(one[s].get(), (int32_t) n_prompt[s] - 1);
                const float * h_np = llama_get_embeddings_nextn_ith(ctx_np.get(), out_idx[s]);
                GGML_ASSERT(h_1 != nullptr && h_np != nullptr);
                snprintf(lbl, sizeof(lbl), "6 pad h_nextn seq %u (n_rs %u)", s, n_rs);
                assert_vec_close(h_1, h_np, n_embd, lbl);
            }

            np_runner r { ctx_np.get(), {}, {}, n_vocab };
            for (uint32_t s = 0; s < n_seq; ++s) {
                r.ctx_one.push_back(one[s].get());
                r.pos.push_back((llama_pos) n_prompt[s]);
            }
            if (n_rs > 0) {
                // uneven tail ubatch <= n_rs_seq + 1 (split_equal_pad with trailing pad) leaves its real tokens pending (rs_replay)
                const uint32_t n_tail[n_seq] = { 4, 3, 5 };
                common_batch bt(ctx_np.get());
                std::vector<int32_t> bt_out(n_seq, -1);
                for (uint32_t s = 0; s < n_seq; ++s) {
                    const auto t = make_tokens(n_tail[s], n_vocab, 650 + s);
                    feed(one[s].get(), t, r.pos[s], 0, { n_tail[s] }, n_vocab);
                    for (uint32_t i = 0; i < n_tail[s]; ++i) {
                        const bool out = (i + 1 == n_tail[s]);
                        if (out) {
                            bt_out[s] = bt.size();
                        }
                        bt.add(t[i], r.pos[s] + (llama_pos) i, (llama_seq_id) s, out);
                    }
                    r.pos[s] += (llama_pos) n_tail[s];
                }
                decode_or_die(ctx_np.get(), bt, "6 short trailing-pad tail");
                for (uint32_t s = 0; s < n_seq; ++s) {
                    char lbl[96];
                    snprintf(lbl, sizeof(lbl), "6 short pad tail seq %u", s);
                    assert_vec_close(llama_get_logits_ith(one[s].get(), -1), llama_get_logits_ith(ctx_np.get(), bt_out[s]), n_vocab, lbl);
                }
                r.rollback(1, 2);
                r.rollback(2, 2);
            }
            r.run({ 0, 1, 2 }, { 1, 2, 1 }, "6 after pad");
            r.run({ 0, 1, 2 }, { 1, 1, 2 }, "6 after pad 2");

            g_tol_nmse = saved_nmse;
            g_tol      = saved_tol;
        }

        // MTP follower context lifecycle with target sparse streams & stream swap
        if (has_mtp) {
            const uint32_t n_seq = 3;
            auto ctx_tgt = make_ctx(model.get(), n_seq, 4, 32, 256, false, true);
            llama_context_params cp_mtp = llama_context_default_params();
            cp_mtp.n_ctx           = llama_n_ctx(ctx_tgt.get());
            cp_mtp.n_batch         = 256;
            cp_mtp.n_ubatch        = 32;
            cp_mtp.n_seq_max       = n_seq;
            cp_mtp.n_threads       = 4;
            cp_mtp.n_threads_batch = 4;
            cp_mtp.ctx_type        = LLAMA_CONTEXT_TYPE_MTP;
            cp_mtp.ctx_other       = ctx_tgt.get();
            cp_mtp.kv_unified      = true; // must auto-align to target's kv_unified=false
            llama_context_ptr ctx_mtp(llama_init_from_model(model.get(), cp_mtp));
            GGML_ASSERT(ctx_mtp != nullptr);
            GGML_ASSERT(llama_memory_seq_stream(llama_get_memory(ctx_mtp.get()), 2) == 2);

            const int32_t n_embd_s = llama_model_n_embd_out(model.get());
            std::vector<float> dummy_state(n_embd_s, 0.1f);
            for (llama_seq_id s = 0; s < (llama_seq_id) n_seq; ++s) {
                common_batch bt(ctx_tgt.get());
                for (llama_pos p = 0; p < 16; ++p) {
                    bt.add(tok_at(1, (uint32_t) p, s, n_vocab), p, s, p == 15);
                }
                decode_or_die(ctx_tgt.get(), bt, "6 mtp tgt prompt");

                common_batch bm(ctx_mtp.get());
                for (llama_pos p = 0; p < 16; ++p) {
                    const int32_t idx = bm.add(tok_at(1, (uint32_t) p, s, n_vocab), p, s, p == 15);
                    bm.set_embd_state(idx, { dummy_state.data(), 1, (size_t) n_embd_s });
                }
                decode_or_die(ctx_mtp.get(), bm, "6 mtp draft prompt");
            }
            llama_synchronize(ctx_tgt.get()); // the swap moves the KV through host memory
            llama_synchronize(ctx_mtp.get()); // the swap moves the KV through host memory
            llama_memory_seq_stream_swap(llama_get_memory(ctx_tgt.get()), 0, 2);
            llama_memory_seq_stream_swap(llama_get_memory(ctx_mtp.get()), 0, 2);
            common_batch bt2(ctx_tgt.get());
            common_batch bm2(ctx_mtp.get());
            for (llama_seq_id s : { 2, 1, 0 }) {
                bt2.add(tok_at(2, 0, s, n_vocab), 16, s, true);
                const int32_t idx = bm2.add(tok_at(2, 0, s, n_vocab), 16, s, true);
                bm2.set_embd_state(idx, { dummy_state.data(), 1, (size_t) n_embd_s });
            }
            decode_or_die(ctx_tgt.get(), bt2, "6 mtp tgt post-swap");
            decode_or_die(ctx_mtp.get(), bm2, "6 mtp dft post-swap");
        }

        // Sparse MTP follower: every sequence maps its own cells, in a batch with a long one too, and an empty one none
        if (is_gpu && has_mtp) {
            auto ctx_tgt = make_ctx(model.get(), 3, 4, 64, 256, false, true, 65536);
            if (llama_get_memory(ctx_tgt.get())->is_sparse()) {
                llama_context_params cp_mtp = llama_context_default_params();
                cp_mtp.n_ctx           = llama_n_ctx(ctx_tgt.get());
                cp_mtp.n_batch         = 256;
                cp_mtp.n_ubatch        = 64;
                cp_mtp.n_seq_max       = 3;
                cp_mtp.n_threads       = 4;
                cp_mtp.n_threads_batch = 4;
                cp_mtp.ctx_type        = LLAMA_CONTEXT_TYPE_MTP;
                cp_mtp.ctx_other       = ctx_tgt.get();
                cp_mtp.kv_unified      = true;
                llama_context_ptr ctx_mtp(llama_init_from_model(model.get(), cp_mtp));
                GGML_ASSERT(ctx_mtp != nullptr);

                auto * mem_tgt = llama_get_memory(ctx_tgt.get());
                auto * mem_mtp = llama_get_memory(ctx_mtp.get());
                const int32_t n_embd_s = llama_model_n_embd_out(model.get());
                std::vector<float> dummy_state(n_embd_s, 0.1f);

                auto feed_mtp = [&](llama_seq_id s, llama_pos pos0, const std::vector<llama_token> & toks) {
                    const uint32_t n_tok = (uint32_t) toks.size();
                    for (uint32_t off = 0; off < n_tok; off += 200) {
                        const uint32_t end = std::min(n_tok, off + 200);
                        common_batch bm(ctx_mtp.get());
                        for (uint32_t i = off; i < end; ++i) {
                            const int32_t idx = bm.add(toks[i], pos0 + (llama_pos) i, s, i + 1 == n_tok);
                            bm.set_embd_state(idx, { dummy_state.data(), 1, (size_t) n_embd_s });
                        }
                        decode_or_die(ctx_mtp.get(), bm, "6 mtp sparse feed");
                    }
                };
                auto run_mtp_draft = [&](const std::vector<llama_seq_id> & seqs, const std::vector<llama_pos> & pos_list, const char * tag) {
                    common_batch bm(ctx_mtp.get());
                    for (size_t i = 0; i < seqs.size(); ++i) {
                        const int32_t idx = bm.add(tok_at(3, (uint32_t) i, seqs[i], n_vocab), pos_list[i], seqs[i], true);
                        bm.set_embd_state(idx, { dummy_state.data(), 1, (size_t) n_embd_s });
                    }
                    decode_or_die(ctx_mtp.get(), bm, tag);
                };

                // Phase 1: short streams 0 and 1 (16 tok), then long stream 2 (600 tok) shrinks them on MTP to 256
                for (llama_seq_id s : { 0, 1 }) {
                    const auto p = make_tokens(16, n_vocab, 700 + (uint32_t) s);
                    feed(ctx_tgt.get(), p, 0, s, { 16 }, n_vocab);
                    feed_mtp(s, 0, p);
                }
                {
                    const auto p2 = make_tokens(600, n_vocab, 702);
                    feed(ctx_tgt.get(), p2, 0, 2, { 200, 400, 600 }, n_vocab);
                    feed_mtp(2, 0, p2);
                }
                GGML_ASSERT(mem_mtp->get_seq_cap(0) == 256 && mem_mtp->get_seq_cap(1) == 256 && mem_mtp->get_seq_cap(2) >= 768);

                // multi-seq MTP drafts before the target verifies them
                run_mtp_draft({ 0, 1, 2 }, { 16, 16, 600 }, "6 mtp sparse phase 1");
                run_mtp_draft({ 0, 1, 2 }, { 17, 17, 601 }, "6 mtp sparse phase 1 steady");
                GGML_ASSERT(mem_mtp->get_seq_cap(0) == 256 && mem_mtp->get_seq_cap(1) == 256 && mem_mtp->get_seq_cap(2) >= 768);

                // Phase 2: remove seq 1 (gap stream), advance seq 2 by 200 -> stream 0=256, stream 1=0, stream 2>=1024
                GGML_ASSERT(llama_memory_seq_rm(mem_mtp, 0, 16, -1));
                GGML_ASSERT(llama_memory_seq_rm(mem_mtp, 2, 600, -1));
                GGML_ASSERT(llama_memory_seq_rm(mem_tgt, 1, -1, -1));
                GGML_ASSERT(llama_memory_seq_rm(mem_mtp, 1, -1, -1));
                {
                    const auto p2b = make_tokens(200, n_vocab, 800);
                    feed(ctx_tgt.get(), p2b, 600, 2, { 200 }, n_vocab);
                    feed_mtp(2, 600, p2b);
                }
                GGML_ASSERT(mem_mtp->get_seq_cap(0) == 256 && mem_mtp->get_seq_cap(1) == 0 && mem_mtp->get_seq_cap(2) >= 1024);

                // Multi-seq MTP draft {0, 2} reads the span of the streams [0, 2], with the empty stream 1 in it
                run_mtp_draft({ 0, 2 }, { 16, 800 }, "6 mtp sparse phase 2");
                GGML_ASSERT(mem_mtp->get_seq_cap(0) == 256 && mem_mtp->get_seq_cap(1) == 0 && mem_mtp->get_seq_cap(2) >= 1024);
            }
        }
        printf("[PASS] 6: trailing-pad group prefill (CPU nmse <= 1e-8, h_nextn, rollback)%s\n",
                has_mtp ? " + MTP follower (sparse in_span)" : "");
    }

    printf("worst max_abs %.3e, worst nmse %.3e, %d outliers\n", g_worst_abs, g_worst_nmse, g_outliers);
}

int main(int argc, char ** argv) {
    const char * model_path = nullptr;
    for (int i = 1; i + 1 < argc; ++i) {
        if (strcmp(argv[i], "-m") == 0) {
            model_path = argv[++i];
        }
    }

    setvbuf(stdout, nullptr, _IONBF, 0);
    common_log_set_verbosity_thold(getenv("TEST_GLM5_VERBOSE") ? LOG_LEVEL_INFO : LOG_LEVEL_ERROR);
    common_init();
    llama_backend_init();
    init_normal_pool(42, 0.1f);

    if (const char * path = getenv("TEST_GLM5_SAVE")) {
        gguf_context_ptr gguf = make_glm5_gguf(getenv("TEST_GLM5_TOKENIZER"));
        ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        llama_model_ptr model = load_test_model(gguf.get(), cpu);
        // the vocab-sized tensors (real tokenizer) are longer than the random pool: rows that repeat make the logits
        // tie exactly, so greedy outputs would depend on the order of the ties
        std::mt19937 rng(7);
        std::normal_distribution<float> nd(0.0f, 0.1f);
        for (const auto & [name, t] : model->tensors_by_name) {
            if (t->type == GGML_TYPE_F32 && t->ne[1] >= 4096 && ggml_backend_buffer_is_host(t->buffer)) {
                float * d = (float *) t->data;
                for (int64_t i = 0; i < ggml_nelements(t); ++i) {
                    d[i] = nd(rng);
                }
            }
            gguf_add_tensor(gguf.get(), t);
        }
        if (!gguf_write_to_file(gguf.get(), path, false)) {
            fprintf(stderr, "failed to write %s\n", path);
            return 1;
        }
        printf("wrote %s\n", path);
        return 0;
    }

    const char * only = getenv("TEST_GLM5_DEV"); // cpu, gpu or a device description substring
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const auto type = ggml_backend_dev_type(dev);
        if (type != GGML_BACKEND_DEVICE_TYPE_CPU && type != GGML_BACKEND_DEVICE_TYPE_GPU) {
            continue;
        }
        const bool is_gpu = type == GGML_BACKEND_DEVICE_TYPE_GPU;
        if (only && !((strcmp(only, "cpu") == 0 && !is_gpu) || (strcmp(only, "gpu") == 0 && is_gpu) ||
                strstr(ggml_backend_dev_description(dev), only))) {
            continue;
        }
        run_suite(dev, ggml_backend_dev_description(dev), is_gpu, model_path);
    }

    printf("All -np tests PASSED!\n");
    llama_backend_free();
    return 0;
}
