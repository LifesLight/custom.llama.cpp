#include "common.h"
#include "log.h"
#include "speculative.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "ggml-cpp.h"
#include "llama.h"
#include "llama-cpp.h"
#include "../src/llama-ext.h"
#include "../src/llama-arch.h"

#include <algorithm>
#include <cfloat>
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
#ifdef _WIN32
    _putenv_s(name, val ? val : "");
#else
    if (val) {
        setenv(name, val, 1);
    } else {
        unsetenv(name);
    }
#endif
}

struct kv_writer {
    struct gguf_context * gguf_ctx;
    const llm_arch        arch;

    kv_writer(enum llm_arch arch, struct gguf_context * gguf_ctx) : gguf_ctx(gguf_ctx), arch(arch) {}

    void add_kv(enum llm_kv key, uint32_t     value) { gguf_set_val_u32 (gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }
    void add_kv(enum llm_kv key, int32_t      value) { gguf_set_val_i32 (gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }
    void add_kv(enum llm_kv key, uint64_t     value) { gguf_set_val_u64 (gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }
    void add_kv(enum llm_kv key, float        value) { gguf_set_val_f32 (gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }
    void add_kv(enum llm_kv key, bool         value) { gguf_set_val_bool(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }
    void add_kv(enum llm_kv key, const char * value) { gguf_set_val_str (gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }

    template <typename T>
    void add_kv(enum llm_kv key, const std::vector<T> & value) {
        if (value.empty()) {
            return;
        }
        if (std::is_same<T, uint32_t>::value) {
            gguf_set_arr_data(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), GGUF_TYPE_UINT32, value.data(), value.size());
        } else if (std::is_same<T, int32_t>::value) {
            gguf_set_arr_data(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), GGUF_TYPE_INT32, value.data(), value.size());
        } else if (std::is_same<T, uint64_t>::value) {
            gguf_set_arr_data(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), GGUF_TYPE_UINT64, value.data(), value.size());
        } else if (std::is_same<T, float>::value) {
            gguf_set_arr_data(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), GGUF_TYPE_FLOAT32, value.data(), value.size());
        } else {
            GGML_ABORT("unsupported vector type");
        }
    }

    void add_kv(enum llm_kv key, const std::vector<std::string> & value) {
        std::vector<const char *> tmp(value.size());
        for (size_t i = 0; i < value.size(); ++i) {
            tmp[i] = value[i].c_str();
        }
        gguf_set_arr_str(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), tmp.data(), tmp.size());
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
    if (strstr(tensor->name, "exp_probs_b") != nullptr) {
        const float step = strstr(tensor->name, "exp_probs_b_vl") ? -2.0f : 2.0f;
        for (size_t i = 0; i < tmp.size(); ++i) {
            tmp[i] = step * (float) i;
        }
    } else {
        const size_t pool_size = g_normal_pool.size();
        size_t pos = std::hash<std::string>{}(tensor->name) % pool_size;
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

static gguf_context_ptr make_dsv41_ced_gguf(uint32_t indexer_top_k) {
    gguf_context_ptr ret(gguf_init_empty());
    kv_writer ms(LLM_ARCH_DEEPSEEK41, ret.get());

    const uint32_t n_vocab     = 64;
    const uint32_t n_ctx       = 512;
    const uint32_t n_embd      = 512;
    const uint32_t n_head      = 8;
    const uint32_t n_embd_head = n_embd / n_head; // 64
    const uint32_t n_ff        = 512;
    const uint32_t n_layer     = 10; // L_enc: 0..3, L_dec: 4..9

    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,      llama_arch_name(LLM_ARCH_DEEPSEEK41));
    ms.add_kv(LLM_KV_VOCAB_SIZE,                n_vocab);
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,            n_ctx);
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,          n_embd);
    ms.add_kv(LLM_KV_FEATURES_LENGTH,           n_embd);
    ms.add_kv(LLM_KV_BLOCK_COUNT,               n_layer);
    ms.add_kv(LLM_KV_LEADING_DENSE_BLOCK_COUNT, uint32_t(1));
    ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,       n_ff);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,      n_head);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,   uint32_t(1));
    ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,      n_embd_head);
    ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH,    n_embd_head);
    ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,      n_embd_head / 2);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_EPS,     1e-5f);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-5f);
    ms.add_kv(LLM_KV_ATTENTION_GROUPNORM_EPS,     1e-5f);
    ms.add_kv(LLM_KV_ATTENTION_GROUPNORM_GROUPS,  uint32_t(8));
    ms.add_kv(LLM_KV_ATTENTION_Q_LORA_RANK,       uint32_t(64));
    ms.add_kv(LLM_KV_ATTENTION_KV_LORA_RANK,      uint32_t(512));
    ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW,    uint32_t(8));
    ms.add_kv(LLM_KV_ROPE_DIMENSION_SECTIONS,     std::vector<uint32_t>({n_embd_head/4, n_embd_head/4, n_embd_head/4, n_embd_head/4}));

    ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH,        n_ff);
    ms.add_kv(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, n_ff / 2);
    ms.add_kv(LLM_KV_EXPERT_LATENT_LENGTH,              n_ff);
    ms.add_kv(LLM_KV_INTERLEAVE_MOE_LAYER_STEP,         uint32_t(2));
    ms.add_kv(LLM_KV_EXPERT_COUNT,                      uint32_t(4));
    ms.add_kv(LLM_KV_EXPERT_USED_COUNT,                 uint32_t(2));
    ms.add_kv(LLM_KV_EXPERT_SHARED_COUNT,               uint32_t(1));
    ms.add_kv(LLM_KV_EXPERT_GATING_FUNC,                uint32_t(4));
    ms.add_kv(LLM_KV_EXPERT_GROUP_SCALE,                1.0f);
    ms.add_kv(LLM_KV_EXPERTS_PER_GROUP,                 uint32_t(1));

    ms.add_kv(LLM_KV_ATTENTION_OUTPUT_GROUP_COUNT,            uint32_t(8));
    ms.add_kv(LLM_KV_ATTENTION_OUTPUT_LORA_RANK,              uint32_t(32));
    ms.add_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS,               std::vector<uint32_t>({0, 0, 2, 2, 1, 1, 1, 1, 1, 1}));
    ms.add_kv(LLM_KV_ATTENTION_COMPRESS_ROPE_FREQ_BASE,       160000.0f);
    ms.add_kv(LLM_KV_ATTENTION_KV_SOURCE_LAYERS,              std::vector<uint32_t>({2, 4}));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_SOURCE_LAYERS,         std::vector<uint32_t>({2, 4, 6, 8}));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_CANDIDATE_SOURCE_LAYER, int32_t(4));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_CANDIDATE_TOP_K_BLOCKS, uint32_t(4096));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_CANDIDATE_BLOCK_SIZE,   uint32_t(4));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT,            uint32_t(16));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH,            uint32_t(128));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_TOP_K,                 indexer_top_k);
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_BLOCK_SIZE,            uint32_t(4));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_KPOOL,                 uint32_t(4));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_KPOOL_SELECT_TAIL,     true);
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_LOCAL_BLOCKS,          uint32_t(1));

    ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,               uint32_t(4));
    ms.add_kv(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS, uint32_t(2));
    ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,             1e-6f);
    ms.add_kv(LLM_KV_HASH_LAYER_COUNT,                     uint32_t(0));
    ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP,                     10.0f);
    ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,                 1.0f);
    ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,                  true);

    std::vector<int32_t> token_map(n_vocab);
    for (uint32_t i = 0; i < n_vocab; ++i) {
        token_map[i] = (int32_t) (i % 61);
    }
    ms.add_kv(LLM_KV_PLE_LAYERS,                 std::vector<uint32_t>({1, 3}));
    ms.add_kv(LLM_KV_PLE_NGRAM_SIZE,             uint32_t(3));
    ms.add_kv(LLM_KV_PLE_HEADS_PER_NGRAM,        uint32_t(2));
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH_PER_LAYER, uint32_t(64));
    ms.add_kv(LLM_KV_PLE_LAYER_MULTIPLIERS,      std::vector<uint64_t>({
        76632096046245ull, 4839876093313ull, 35959672319349ull,
        67716810739261ull, 51510806800915ull, 30921347202721ull }));
    ms.add_kv(LLM_KV_PLE_HEAD_OFFSETS,           std::vector<uint64_t>({0, 101, 204, 311, 420, 533, 660, 791}));
    ms.add_kv(LLM_KV_PLE_HEAD_VOCAB_SIZES,       std::vector<uint64_t>({101, 103, 107, 109, 113, 127, 131, 137}));
    ms.add_kv(LLM_KV_ENGRAM_PAD_TOKEN_ID,        uint32_t(2));
    ms.add_kv(LLM_KV_ENGRAM_TOKEN_MAP,           token_map);

    std::vector<std::string> tokenizer_list(n_vocab);
    std::vector<float>       tokenizer_scores(n_vocab, 0.0f);
    ms.add_kv(LLM_KV_TOKENIZER_MODEL, "test");
    for (uint32_t i = 0; i < n_vocab; ++i) {
        tokenizer_list[i] = "tok_" + std::to_string(i);
    }
    ms.add_kv(LLM_KV_TOKENIZER_LIST,   tokenizer_list);
    ms.add_kv(LLM_KV_TOKENIZER_SCORES, tokenizer_scores);

    return ret;
}

static gguf_context_ptr make_dflash_swa_gguf() {
    gguf_context_ptr ret(gguf_init_empty());
    kv_writer ms(LLM_ARCH_DFLASH, ret.get());

    const uint32_t n_vocab     = 64;
    const uint32_t n_ctx       = 512;
    const uint32_t n_embd      = 512;
    const uint32_t n_head      = 8;
    const uint32_t n_head_kv   = 2;
    const uint32_t n_embd_head = n_embd / n_head; // 64
    const uint32_t n_ff        = 512;
    const uint32_t n_layer     = 2;

    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,       llama_arch_name(LLM_ARCH_DFLASH));
    ms.add_kv(LLM_KV_VOCAB_SIZE,                 n_vocab);
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,             n_ctx);
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,           n_embd);
    ms.add_kv(LLM_KV_FEATURES_LENGTH,            n_embd);
    ms.add_kv(LLM_KV_BLOCK_COUNT,                n_layer);
    ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,        n_ff);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,       n_head);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,    n_head_kv);
    ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,       n_embd_head);
    ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH,     n_embd_head);
    ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,       n_embd_head);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-5f);
    ms.add_kv(LLM_KV_DFLASH_BLOCK_SIZE,          uint32_t(4));
    ms.add_kv(LLM_KV_TARGET_LAYERS,              std::vector<uint32_t>({5, 8}));
    ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW,   uint32_t(8));
    {
        const uint8_t pattern[2] = { 1, 1 };
        gguf_set_arr_data(ret.get(), llama_arch_kv_name(LLM_ARCH_DFLASH, LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN).c_str(),
                GGUF_TYPE_BOOL, pattern, 2);
    }

    std::vector<std::string> tokenizer_list(n_vocab);
    std::vector<float>       tokenizer_scores(n_vocab, 0.0f);
    ms.add_kv(LLM_KV_TOKENIZER_MODEL, "test");
    ms.add_kv(LLM_KV_TOKENIZER_MASK_ID, uint32_t(0));
    for (uint32_t i = 0; i < n_vocab; ++i) {
        tokenizer_list[i] = "tok_" + std::to_string(i);
    }
    ms.add_kv(LLM_KV_TOKENIZER_LIST,   tokenizer_list);
    ms.add_kv(LLM_KV_TOKENIZER_SCORES, tokenizer_scores);

    return ret;
}

static llama_model_ptr load_test_model(gguf_context * gguf_ctx, ggml_backend_dev_t dev) {
    llama_model_params mp = llama_model_default_params();
    ggml_backend_dev_t devs[2] = { dev, nullptr };
    mp.devices = devs;
    llama_model_ptr m(llama_model_init_from_user(gguf_ctx, set_tensor_data, nullptr, mp));
    if (!m) {
        throw std::runtime_error("failed to create DSV41 CED test model");
    }
    return m;
}

static llama_context_ptr make_ctx(
        llama_model * model,
        bool ced_enabled,
        uint32_t n_ubatch,
        uint32_t n_batch = 256,
        uint32_t n_seq_max = 1,
        uint32_t n_rs_seq = 0,
        bool ubatch_auto = false,
        ggml_type type_k = GGML_TYPE_F16,
        bool embeddings = false,
        bool causal_attn = true,
        ggml_backend_sched_eval_callback cb_eval = nullptr,
        void * cb_eval_user_data = nullptr) {
    set_env_str("LLAMA_DSV41_CED", ced_enabled ? "1" : "0");
    // TEST_DSV41_TYPE_K=deepseek runs every scenario with the reference KV formats
    if (const char * tk = getenv("TEST_DSV41_TYPE_K"); tk && type_k == GGML_TYPE_F16 && std::string(tk) == "deepseek") {
        type_k = GGML_TYPE_MXFP8;
    }
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = 512 * n_seq_max;
    cp.n_batch         = n_batch;
    cp.n_ubatch        = n_ubatch;
    cp.n_seq_max       = n_seq_max;
    cp.n_rs_seq        = n_rs_seq;
    cp.n_threads       = 4;
    cp.n_threads_batch = 4;
    cp.ubatch_auto     = ubatch_auto;
    cp.type_k          = type_k;
    cp.type_v          = type_k;
    cp.embeddings      = embeddings;
    cp.cb_eval         = cb_eval;
    cp.cb_eval_user_data = cb_eval_user_data;

    llama_context_ptr ctx(llama_init_from_model(model, cp));
    if (!ctx) {
        throw std::runtime_error("failed to initialize llama_context");
    }
    if (!causal_attn) {
        llama_set_causal_attn(ctx.get(), false);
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

static std::vector<float> make_embd(uint32_t n_rows, uint32_t n_embd, uint32_t seed) {
    std::mt19937 gen(seed);
    std::normal_distribution<float> dist(0.0f, 0.2f);
    std::vector<float> v((size_t) n_rows * n_embd);
    for (float & x : v) {
        x = dist(gen);
    }
    return v;
}

static float  g_worst_abs  = 0.0f;
static double g_worst_nmse = 0.0;
static double g_tol_nmse   = 1e-6;

static float max_abs_diff(const float * a, const float * b, size_t n) {
    float mx = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        GGML_ASSERT(!std::isnan(a[i]) && !std::isnan(b[i]));
        mx = std::max(mx, std::fabs(a[i] - b[i]));
    }
    return mx;
}

static double calc_nmse(const float * a, const float * b, size_t n) {
    double num = 0.0;
    double den = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double d = (double) a[i] - (double) b[i];
        num += d * d;
        den += (double) a[i] * (double) a[i];
    }
    return num / std::max(den, 1e-30);
}

static int argmax(const float * a, size_t n) {
    return (int) (std::max_element(a, a + n) - a);
}

static void assert_vec_close(const float * ref, const float * got, size_t n, float tol, const char * label) {
    const float  d  = max_abs_diff(ref, got, n);
    const double nm = calc_nmse(ref, got, n);
    g_worst_abs  = std::max(g_worst_abs, d);
    g_worst_nmse = std::max(g_worst_nmse, nm);
    if (d > tol || nm > g_tol_nmse) {
        fprintf(stderr, "FAIL [%s]: max_abs=%.6e (tol=%.6e), nmse=%.6e (tol=%.6e), argmax ref=%d vs got=%d\n",
                label, d, tol, nm, g_tol_nmse, argmax(ref, n), argmax(got, n));
        std::abort();
    }
}

static void feed_tokens_split(
        llama_context * ctx,
        const std::vector<llama_token> & toks,
        llama_pos pos0,
        llama_seq_id seq_id,
        const std::vector<uint32_t> & batch_ends,
        bool output_last,
        std::vector<float> & out_logits,
        uint32_t n_vocab) {
    uint32_t beg = 0;
    for (size_t b = 0; b < batch_ends.size(); ++b) {
        const uint32_t end = batch_ends[b];
        common_batch batch(ctx);
        int32_t out_idx = -1;
        for (uint32_t i = beg; i < end; ++i) {
            const bool out = output_last && (b + 1 == batch_ends.size()) && (i + 1 == end);
            batch.add(toks[i], pos0 + (llama_pos) i, seq_id, out);
            if (out) {
                out_idx = (int32_t) (i - beg);
            }
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            throw std::runtime_error("feed_tokens_split llama_process failed");
        }
        if (out_idx >= 0) {
            const float * l = llama_get_logits_ith(ctx, out_idx);
            GGML_ASSERT(l != nullptr);
            out_logits.assign(l, l + n_vocab);
        }
        beg = end;
    }
}

static void check_decode_steps(
        llama_context * ctx_ref,
        llama_context * ctx_ced,
        llama_pos start_pos,
        uint32_t n_steps,
        llama_seq_id seq_id,
        uint32_t n_vocab,
        float tol,
        const char * tag) {
    for (uint32_t step = 0; step < n_steps; ++step) {
        const llama_token tok = (llama_token) ((step * 13 + 7 + seq_id) % n_vocab);
        const llama_pos   pos = start_pos + (llama_pos) step;
        for (auto * ctx : { ctx_ref, ctx_ced }) {
            common_batch batch(ctx);
            batch.add(tok, pos, seq_id, true);
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                throw std::runtime_error("decode step failed");
            }
        }
        const float * l_ref = llama_get_logits_ith(ctx_ref, 0);
        const float * l_ced = llama_get_logits_ith(ctx_ced, 0);
        char lbl[128];
        snprintf(lbl, sizeof(lbl), "%s step %u", tag, step);
        assert_vec_close(l_ref, l_ced, n_vocab, tol, lbl);
    }
}

struct eval_counter {
    int32_t enc_tokens = 0;
    int32_t dec_tokens = 0;
};

static bool count_decoder_eval_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    if (!ask) {
        return true;
    }
    auto * ec = (eval_counter *) user_data;
    const char * name = ggml_get_name(t);
    int il = -1;
    if (sscanf(name, "attn_out-%d", &il) == 1) {
        if (il < 4) {
            ec->enc_tokens += (int32_t) t->ne[1];
        } else {
            ec->dec_tokens += (int32_t) t->ne[1];
        }
    }
    return false;
}

// counts the encoder (layer 0) and decoder (layer 4) passes: one per ubatch that computes the layer
struct pass_counter {
    int enc = 0;
    int dec = 0;
};

static bool count_passes(struct ggml_tensor * t, bool ask, void * user_data) {
    const bool enc = strcmp(t->name, "attn_norm-0") == 0;
    const bool dec = strcmp(t->name, "attn_norm-4") == 0;
    if (ask) {
        return enc || dec;
    }
    auto * pc = (pass_counter *) user_data;
    pc->enc += enc;
    pc->dec += dec;
    return true;
}

static void run_suite_for_device(ggml_backend_dev_t dev, const char * dev_name, bool is_gpu) {
    printf("=== Running DSV41 CED Exactness Suite on %s ===\n", dev_name);
    gguf_context_ptr gguf = make_dsv41_ced_gguf(is_gpu ? 131072u : 16u);
    llama_model_ptr model = load_test_model(gguf.get(), dev);

    const uint32_t n_vocab = (uint32_t) llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    const uint32_t n_embd  = (uint32_t) llama_model_n_embd(model.get());
    g_worst_abs  = 0.0f;
    g_worst_nmse = 0.0;
    // TEST_DSV41_TOL_MUL scales both tolerances: FP4 KV rows round at boundaries, so two exact paths whose floats
    // differ in the last bits can store different codes
    const float tol_mul = getenv("TEST_DSV41_TOL_MUL") ? (float) atof(getenv("TEST_DSV41_TOL_MUL")) : 1.0f;
    g_tol_nmse   = (is_gpu ? 2e-5 : 1e-6) * tol_mul;
    const float tol = (is_gpu ? 2e-3f : 1e-4f) * tol_mul;

    // 1. Long prompt P=200, n_ubatch=16 (< 43): multi-chunk ENC_ONLY + multi-chunk DEC_ONLY (single batch & split batch)
    {
        auto toks = make_tokens(200, n_vocab, 101);
        auto ctx_ref = make_ctx(model.get(), false, 16, 256);
        auto ctx_ced = make_ctx(model.get(), true,  16, 256);
        std::vector<float> l_ref, l_ced;
        feed_tokens_split(ctx_ref.get(), toks, 0, 0, { 200 }, true, l_ref, n_vocab);
        feed_tokens_split(ctx_ced.get(), toks, 0, 0, { 200 }, true, l_ced, n_vocab);
        assert_vec_close(l_ref.data(), l_ced.data(), n_vocab, tol, "1a P=200 ub=16 single batch");
        check_decode_steps(ctx_ref.get(), ctx_ced.get(), 200, 16, 0, n_vocab, tol, "1a P=200 ub=16");
        printf("[PASS] Scenario 1: P=200, n_ubatch=16 multi-chunk DEC_ONLY\n");
    }

    // 2. Long prompt P=200, n_ubatch=64 (> 43): tail_keep_max truncation in ENC_ONLY + single-chunk DEC_ONLY
    {
        auto toks = make_tokens(200, n_vocab, 202);
        auto ctx_ref = make_ctx(model.get(), false, 64, 256);
        auto ctx_ced = make_ctx(model.get(), true,  64, 256);
        std::vector<float> l_ref, l_ced;
        feed_tokens_split(ctx_ref.get(), toks, 0, 0, { 128, 200 }, true, l_ref, n_vocab);
        feed_tokens_split(ctx_ced.get(), toks, 0, 0, { 128, 200 }, true, l_ced, n_vocab);
        assert_vec_close(l_ref.data(), l_ced.data(), n_vocab, tol, "2 P=200 ub=64");
        check_decode_steps(ctx_ref.get(), ctx_ced.get(), 200, 16, 0, n_vocab, tol, "2 P=200 ub=64");
        printf("[PASS] Scenario 2: P=200, n_ubatch=64 tail_keep_max truncation\n");
    }

    // 3. Final 4-token batch after deferred ENC_ONLY prefill
    {
        auto toks = make_tokens(200, n_vocab, 303);
        auto ctx_ref = make_ctx(model.get(), false, 32, 256);
        auto ctx_ced = make_ctx(model.get(), true,  32, 256);
        std::vector<float> l_ref, l_ced;
        feed_tokens_split(ctx_ref.get(), toks, 0, 0, { 96, 196, 200 }, true, l_ref, n_vocab);
        feed_tokens_split(ctx_ced.get(), toks, 0, 0, { 96, 196, 200 }, true, l_ced, n_vocab);
        assert_vec_close(l_ref.data(), l_ced.data(), n_vocab, tol, "3 final 4-token batch");
        check_decode_steps(ctx_ref.get(), ctx_ced.get(), 200, 16, 0, n_vocab, tol, "3 final 4-token batch");
        printf("[PASS] Scenario 3: Final 4-token batch after deferred ENC_ONLY\n");
    }

    // 4. Short prompt P=25 <= n_ubatch=64 (split, the decoder pruned to the output's rows)
    {
        auto toks = make_tokens(25, n_vocab, 404);
        eval_counter ec_ref, ec_ced;
        auto ctx_ref = make_ctx(model.get(), false, 64, 256, 1, 0, false, GGML_TYPE_F16, false, true, count_decoder_eval_cb, &ec_ref);
        auto ctx_ced = make_ctx(model.get(), true,  64, 256, 1, 0, false, GGML_TYPE_F16, false, true, count_decoder_eval_cb, &ec_ced);
        std::vector<float> l_ref, l_ced;
        feed_tokens_split(ctx_ref.get(), toks, 0, 0, { 25 }, true, l_ref, n_vocab);
        feed_tokens_split(ctx_ced.get(), toks, 0, 0, { 25 }, true, l_ced, n_vocab);
        assert_vec_close(l_ref.data(), l_ced.data(), n_vocab, tol, "4 short split");
        GGML_ASSERT(ec_ced.dec_tokens < ec_ref.dec_tokens);
        check_decode_steps(ctx_ref.get(), ctx_ced.get(), 25, 16, 0, n_vocab, tol, "4 short split");
        printf("[PASS] Scenario 4: Short prompt P=25 split (dec ops %d vs ref %d)\n", ec_ced.dec_tokens, ec_ref.dec_tokens);
    }

    // 5. MIXED MTMD (token + embd interleaved with distinct exp_probs_b vs exp_probs_b_vl)
    {
        auto toks = make_tokens(120, n_vocab, 505);
        auto embd = make_embd(120, n_embd, 506);
        auto ctx_ref = make_ctx(model.get(), false, 32, 256);
        auto ctx_ced = make_ctx(model.get(), true,  32, 256);
        auto run_mixed = [&](llama_context * ctx) {
            llama_batch_ext_ptr batch(llama_batch_ext_init(ctx));
            // 0..39 text, 40..84 embd (spans decoder tail boundary), 85..119 text
            for (int32_t i = 0; i < 120; ++i) {
                const bool is_emb = (i >= 40 && i < 85);
                const int32_t idx = is_emb
                    ? llama_batch_ext_add_embd(batch.get(), 0, { embd.data() + (size_t) i * n_embd, 1, n_embd })
                    : llama_batch_ext_add_token(batch.get(), 0, toks[i]);
                GGML_ASSERT(idx >= 0);
                const llama_pos p[4] = { (llama_pos) i, (llama_pos) i, (llama_pos) i, 0 };
                llama_batch_ext_set_pos(batch.get(), idx, p);
                llama_batch_ext_set_output_logits(batch.get(), idx, i == 119);
            }
            GGML_ASSERT(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
            const float * l = llama_get_logits_ith(ctx, 119);
            return std::vector<float>(l, l + n_vocab);
        };
        auto l_ref = run_mixed(ctx_ref.get());
        auto l_ced = run_mixed(ctx_ced.get());
        assert_vec_close(l_ref.data(), l_ced.data(), n_vocab, tol, "5 mixed MTMD");
        check_decode_steps(ctx_ref.get(), ctx_ced.get(), 120, 16, 0, n_vocab, tol, "5 mixed MTMD");
        printf("[PASS] Scenario 5: MIXED MTMD with distinct exp_probs_b_vl\n");
    }

    // 6. Prefix caching (short suffix reusing kv_raw_dec + long suffix resetting kv_raw_dec)
    {
        auto toks = make_tokens(200, n_vocab, 606);
        // 6a: prefix 0..99, then short suffix 100..109
        {
            auto ctx_ref = make_ctx(model.get(), false, 32, 256);
            auto ctx_ced = make_ctx(model.get(), true,  32, 256);
            std::vector<float> l_ref, l_ced;
            feed_tokens_split(ctx_ref.get(), std::vector<llama_token>(toks.begin(), toks.begin() + 100), 0, 0, { 100 }, true, l_ref, n_vocab);
            feed_tokens_split(ctx_ced.get(), std::vector<llama_token>(toks.begin(), toks.begin() + 100), 0, 0, { 100 }, true, l_ced, n_vocab);
            assert_vec_close(l_ref.data(), l_ced.data(), n_vocab, tol, "6a prefix");
            std::vector<llama_token> suf(toks.begin() + 100, toks.begin() + 110);
            feed_tokens_split(ctx_ref.get(), suf, 100, 0, { 10 }, true, l_ref, n_vocab);
            feed_tokens_split(ctx_ced.get(), suf, 100, 0, { 10 }, true, l_ced, n_vocab);
            assert_vec_close(l_ref.data(), l_ced.data(), n_vocab, tol, "6a short suffix");
            check_decode_steps(ctx_ref.get(), ctx_ced.get(), 110, 16, 0, n_vocab, tol, "6a short suffix");
        }
        // 6b: prefix 0..99, then long suffix 100..199 (resets kv_raw_dec cleanly)
        {
            auto ctx_ref = make_ctx(model.get(), false, 32, 256);
            auto ctx_ced = make_ctx(model.get(), true,  32, 256);
            std::vector<float> l_ref, l_ced;
            feed_tokens_split(ctx_ref.get(), std::vector<llama_token>(toks.begin(), toks.begin() + 100), 0, 0, { 100 }, true, l_ref, n_vocab);
            feed_tokens_split(ctx_ced.get(), std::vector<llama_token>(toks.begin(), toks.begin() + 100), 0, 0, { 100 }, true, l_ced, n_vocab);
            std::vector<llama_token> suf(toks.begin() + 100, toks.end());
            feed_tokens_split(ctx_ref.get(), suf, 100, 0, { 100 }, true, l_ref, n_vocab);
            feed_tokens_split(ctx_ced.get(), suf, 100, 0, { 100 }, true, l_ced, n_vocab);
            assert_vec_close(l_ref.data(), l_ced.data(), n_vocab, tol, "6b long suffix");
            check_decode_steps(ctx_ref.get(), ctx_ced.get(), 200, 16, 0, n_vocab, tol, "6b long suffix");
        }
        printf("[PASS] Scenario 6: Prefix caching (short reuse + long reset)\n");
    }

    // 7. Checkpoints & state_seq_get/set_data (both full and PARTIAL_ONLY) mid-deferred-prefill + global state
    {
        auto toks = make_tokens(200, n_vocab, 707);
        auto ctx_ref = make_ctx(model.get(), false, 32, 256);
        auto ctx_ced = make_ctx(model.get(), true,  32, 256);
        std::vector<float> l_ref, l_ced;
        feed_tokens_split(ctx_ref.get(), toks, 0, 0, { 200 }, true, l_ref, n_vocab);
        // deferred up to 179
        feed_tokens_split(ctx_ced.get(), std::vector<llama_token>(toks.begin(), toks.begin() + 180), 0, 0, { 180 }, false, l_ced, n_vocab);

        for (llama_state_seq_flags flags : { (llama_state_seq_flags) 0, (llama_state_seq_flags) LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY }) {
            const size_t sz = llama_state_seq_get_size_ext(ctx_ced.get(), 0, flags);
            std::vector<uint8_t> buf(sz);
            const size_t nw = llama_state_seq_get_data_ext(ctx_ced.get(), buf.data(), buf.size(), 0, flags);
            GGML_ASSERT(nw == sz);

            if (flags == 0) {
                auto ctx_restored = make_ctx(model.get(), true, 32, 256);
                const size_t nr = llama_state_seq_set_data_ext(ctx_restored.get(), buf.data(), buf.size(), 0, flags);
                GGML_ASSERT(nr == nw);

                if (const char * tk = getenv("TEST_DSV41_TYPE_K"); tk && std::string(tk) == "deepseek") {
                    // Old NVFP4 saved states (version <= 2) must be rejected now that indexer keys use E8M0
                    std::vector<uint8_t> buf_old = buf;
                    const uint32_t pat[4] = { 3u, 1u, 2u, (uint32_t) GGML_TYPE_NVFP4 };
                    bool patched = false;
                    for (size_t off = 0; off + 28 <= buf_old.size(); off += 4) {
                        uint32_t w[7];
                        memcpy(w, buf_old.data() + off, sizeof(w));
                        if (w[0] == pat[0] && w[1] > 0 && w[2] == pat[1] && w[3] == pat[1] &&
                                w[4] == pat[2] && w[5] == pat[3] && w[6] == 192u) {
                            const uint32_t old_ver = 2u;
                            memcpy(buf_old.data() + off, &old_ver, sizeof(old_ver));
                            patched = true;
                            break;
                        }
                    }
                    GGML_ASSERT(patched);
                    auto ctx_bad = make_ctx(model.get(), true, 32, 256);
                    GGML_ASSERT(llama_state_seq_set_data_ext(ctx_bad.get(), buf_old.data(), buf_old.size(), 0, flags) == 0);
                }

                std::vector<llama_token> suf(toks.begin() + 180, toks.end());
                feed_tokens_split(ctx_restored.get(), suf, 180, 0, { 20 }, true, l_ced, n_vocab);
                assert_vec_close(l_ref.data(), l_ced.data(), n_vocab, tol, "7 state_seq FULL");

                auto ctx_ref2 = make_ctx(model.get(), false, 32, 256);
                std::vector<float> l_ref2;
                feed_tokens_split(ctx_ref2.get(), toks, 0, 0, { 200 }, true, l_ref2, n_vocab);
                check_decode_steps(ctx_ref2.get(), ctx_restored.get(), 200, 16, 0, n_vocab, tol, "7 state_seq FULL decode");
            } else {
                // PARTIAL_ONLY omits global compressed KV (kv_csa/hca/lid) and rewinds the active sequence in-place.
                std::vector<llama_token> suf(toks.begin() + 180, toks.end());
                feed_tokens_split(ctx_ced.get(), suf, 180, 0, { 20 }, true, l_ced, n_vocab);
                assert_vec_close(l_ref.data(), l_ced.data(), n_vocab, tol, "7 pre-restore");

                const size_t nr = llama_state_seq_set_data_ext(ctx_ced.get(), buf.data(), buf.size(), 0, flags);
                GGML_ASSERT(nr == nw);

                feed_tokens_split(ctx_ced.get(), suf, 180, 0, { 20 }, true, l_ced, n_vocab);
                assert_vec_close(l_ref.data(), l_ced.data(), n_vocab, tol, "7 state_seq PARTIAL_ONLY");

                auto ctx_ref2 = make_ctx(model.get(), false, 32, 256);
                std::vector<float> l_ref2;
                feed_tokens_split(ctx_ref2.get(), toks, 0, 0, { 200 }, true, l_ref2, n_vocab);
                check_decode_steps(ctx_ref2.get(), ctx_ced.get(), 200, 16, 0, n_vocab, tol, "7 state_seq PARTIAL_ONLY decode");
            }
        }

        // Global state save/load mid-deferred prefill
        auto ctx_g_src = make_ctx(model.get(), true, 32, 256);
        feed_tokens_split(ctx_g_src.get(), std::vector<llama_token>(toks.begin(), toks.begin() + 180), 0, 0, { 180 }, false, l_ced, n_vocab);
        const size_t gsz = llama_state_get_size(ctx_g_src.get());
        std::vector<uint8_t> gbuf(gsz);
        const size_t gnw = llama_state_get_data(ctx_g_src.get(), gbuf.data(), gbuf.size());
        GGML_ASSERT(gnw == gsz);
        auto ctx_g_dst = make_ctx(model.get(), true, 32, 256);
        GGML_ASSERT(llama_state_set_data(ctx_g_dst.get(), gbuf.data(), gbuf.size()) == gnw);
        feed_tokens_split(ctx_g_dst.get(), std::vector<llama_token>(toks.begin() + 180, toks.end()), 180, 0, { 20 }, true, l_ced, n_vocab);
        assert_vec_close(l_ref.data(), l_ced.data(), n_vocab, tol, "7 global state");
        printf("[PASS] Scenario 7: State save/load (full, PARTIAL_ONLY, global) mid-deferred prefill\n");
    }

    // 8. Speculative rollback (n_rs_seq=4) pre-flush (+ immediate checkpoint!) & post-flush
    {
        auto toks = make_tokens(180, n_vocab, 808);
        auto ctx_ref = make_ctx(model.get(), false, 32, 256, 1, 4);
        auto ctx_ced = make_ctx(model.get(), true,  32, 256, 1, 4);
        std::vector<float> l_ref, l_ced;

        // Pre-flush rollback on [0..123] -> rollback pos >= 121
        for (auto * ctx : { ctx_ref.get(), ctx_ced.get() }) {
            std::vector<float> dummy;
            feed_tokens_split(ctx, std::vector<llama_token>(toks.begin(), toks.begin() + 124), 0, 0, { 120, 124 }, false, dummy, n_vocab);
            GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx), 0, 121, -1));
        }

        // Immediate checkpoint (PARTIAL_ONLY) right after pre-flush rollback!
        {
            const size_t sz = llama_state_seq_get_size_ext(ctx_ced.get(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
            std::vector<uint8_t> buf(sz);
            GGML_ASSERT(llama_state_seq_get_data_ext(ctx_ced.get(), buf.data(), buf.size(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == sz);
        }

        // Continue after pre-flush rollback to 160 with output, then do post-flush rollback at 161..164 -> keep 160
        std::vector<llama_token> cont(toks.begin() + 121, toks.begin() + 160);
        feed_tokens_split(ctx_ref.get(), cont, 121, 0, { (uint32_t) cont.size() }, true, l_ref, n_vocab);
        feed_tokens_split(ctx_ced.get(), cont, 121, 0, { (uint32_t) cont.size() }, true, l_ced, n_vocab);
        assert_vec_close(l_ref.data(), l_ced.data(), n_vocab, tol, "8a pre-flush rollback");

        for (auto * ctx : { ctx_ref.get(), ctx_ced.get() }) {
            common_batch batch(ctx);
            for (int i = 0; i < 4; ++i) {
                batch.add(toks[160 + i], 160 + i, 0, i == 3);
            }
            GGML_ASSERT(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
            GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx), 0, 161, -1));
        }
        check_decode_steps(ctx_ref.get(), ctx_ced.get(), 161, 12, 0, n_vocab, tol, "8b post-flush rollback");
        printf("[PASS] Scenario 8: Speculative rollback pre-flush (+checkpoint) & post-flush\n");
    }

    // 9. Multi-seq + seq_cp mid-deferred prefill + divergent suffixes
    {
        auto toks0 = make_tokens(180, n_vocab, 909);
        auto toks1 = make_tokens(190, n_vocab, 910);
        // shared prefix 0..149
        std::copy(toks0.begin(), toks0.begin() + 150, toks1.begin());

        auto ctx_ref = make_ctx(model.get(), false, 32, 256, 2, 0);
        auto ctx_ced = make_ctx(model.get(), true,  32, 256, 2, 0);

        for (auto * ctx : { ctx_ref.get(), ctx_ced.get() }) {
            std::vector<float> dummy;
            feed_tokens_split(ctx, std::vector<llama_token>(toks0.begin(), toks0.begin() + 150), 0, 0, { 150 }, false, dummy, n_vocab);
            llama_memory_seq_cp(llama_get_memory(ctx), 0, 1, -1, -1);

            common_batch batch(ctx);
            for (int i = 150; i < 180; ++i) {
                batch.add(toks0[i], i, 0, i == 179);
            }
            for (int i = 150; i < 190; ++i) {
                batch.add(toks1[i], i, 1, i == 189);
            }
            GGML_ASSERT(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
        }
        // seq 0 out idx is 29, seq 1 out idx is 30 + 39 = 69
        assert_vec_close(llama_get_logits_ith(ctx_ref.get(), 29), llama_get_logits_ith(ctx_ced.get(), 29), n_vocab, tol, "9 seq0");
        assert_vec_close(llama_get_logits_ith(ctx_ref.get(), 69), llama_get_logits_ith(ctx_ced.get(), 69), n_vocab, tol, "9 seq1");
        check_decode_steps(ctx_ref.get(), ctx_ced.get(), 180, 8, 0, n_vocab, tol, "9 seq0 decode");
        check_decode_steps(ctx_ref.get(), ctx_ced.get(), 190, 8, 1, n_vocab, tol, "9 seq1 decode");
        printf("[PASS] Scenario 9: Multi-seq + seq_cp mid-deferred prefill\n");
    }

    // 9b. seq_cp of a sequence with a pending rollback (rejected draft tokens): the copy continues after the tokens kept,
    //     wherever these end in a compression block
    for (int n_kept = 120; n_kept < 124; ++n_kept) {
        const auto toks = make_tokens(n_kept + 12, n_vocab, 990 + n_kept);
        const auto rej  = make_tokens(4, n_vocab, 995);

        auto ctx_ref = make_ctx(model.get(), true, 64, 256, 2, 4);
        auto ctx_cp  = make_ctx(model.get(), true, 64, 256, 2, 4);

        for (auto * ctx : { ctx_ref.get(), ctx_cp.get() }) {
            std::vector<float> dummy;
            feed_tokens_split(ctx, std::vector<llama_token>(toks.begin(), toks.begin() + n_kept - 1), 0, 0, { (uint32_t) n_kept - 1 }, true, dummy, n_vocab);
            // the last token kept, in the copied context with a draft of which nothing is accepted
            common_batch batch(ctx);
            batch.add(toks[n_kept - 1], n_kept - 1, 0, true);
            if (ctx == ctx_cp.get()) {
                for (int i = 0; i < 4; ++i) {
                    batch.add(rej[i], n_kept + i, 0, true);
                }
            }
            GGML_ASSERT(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
        }
        GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx_cp.get()), 0, n_kept, -1));
        llama_memory_seq_cp(llama_get_memory(ctx_cp.get()), 0, 1, -1, -1);

        for (int s = 1; s >= 0; --s) { // the copy, then the source, which still has its rollback pending
            llama_context * ctxs[2] = { ctx_ref.get(), ctx_cp.get() };
            for (int c = 0; c < 2; ++c) {
                if (c == 0 && s == 0) {
                    continue; // the reference ran already
                }
                common_batch batch(ctxs[c]);
                for (int i = 0; i < 12; ++i) {
                    batch.add(toks[n_kept + i], n_kept + i, c == 0 ? 0 : s, i == 11);
                }
                GGML_ASSERT(llama_process(ctxs[c], LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
            }
            assert_vec_close(llama_get_logits_ith(ctxs[0], 11), llama_get_logits_ith(ctxs[1], 11), n_vocab, tol, s == 1 ? "9b copy" : "9b source");
        }
    }
    printf("[PASS] Scenario 9b: seq_cp with a pending rollback\n");

    // 10. ubatch_auto + LLAMA_DECODE_WORKSPACE=4 + Q8_0 K-cache (Hadamard k_rot check)
    {
        set_env_str("LLAMA_DECODE_WORKSPACE", "4");
        auto toks = make_tokens(200, n_vocab, 1010);
        auto ctx_ref = make_ctx(model.get(), false, 32, 256, 1, 0, true, GGML_TYPE_Q8_0);
        auto ctx_ced = make_ctx(model.get(), true,  32, 256, 1, 0, true, GGML_TYPE_Q8_0);
        std::vector<float> l_ref, l_ced;
        feed_tokens_split(ctx_ref.get(), toks, 0, 0, { 196, 200 }, true, l_ref, n_vocab);
        feed_tokens_split(ctx_ced.get(), toks, 0, 0, { 196, 200 }, true, l_ced, n_vocab);
        assert_vec_close(l_ref.data(), l_ced.data(), n_vocab, tol, "10 ubatch_auto + workspace=4 + q8_0");
        check_decode_steps(ctx_ref.get(), ctx_ced.get(), 200, 16, 0, n_vocab, tol, "10 ubatch_auto + q8_0");
        set_env_str("LLAMA_DECODE_WORKSPACE", nullptr);
        printf("[PASS] Scenario 10: ubatch_auto + LLAMA_DECODE_WORKSPACE=4 + Q8_0 K-cache\n");
    }

    // 11. Fallbacks & DSpark layer_inp
    {
        auto toks = make_tokens(120, n_vocab, 1111);

        // 11a: Multi-output batch
        {
            auto ctx_ref = make_ctx(model.get(), false, 32, 256);
            auto ctx_ced = make_ctx(model.get(), true,  32, 256);
            for (auto * ctx : { ctx_ref.get(), ctx_ced.get() }) {
                common_batch batch(ctx);
                for (int i = 0; i < 120; ++i) {
                    batch.add(toks[i], i, 0, i == 60 || i == 119);
                }
                GGML_ASSERT(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
            }
            assert_vec_close(llama_get_logits_ith(ctx_ref.get(), 60),  llama_get_logits_ith(ctx_ced.get(), 60),  n_vocab, tol, "11a multi-out 60");
            assert_vec_close(llama_get_logits_ith(ctx_ref.get(), 119), llama_get_logits_ith(ctx_ced.get(), 119), n_vocab, tol, "11a multi-out 119");
        }

        // 11b: embeddings=true fallback
        {
            auto ctx_ref = make_ctx(model.get(), false, 32, 256, 1, 0, false, GGML_TYPE_F16, true);
            auto ctx_ced = make_ctx(model.get(), true,  32, 256, 1, 0, false, GGML_TYPE_F16, true);
            for (auto * ctx : { ctx_ref.get(), ctx_ced.get() }) {
                common_batch batch(ctx);
                for (int i = 0; i < 80; ++i) {
                    batch.add(toks[i], i, 0, true);
                }
                GGML_ASSERT(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
            }
            assert_vec_close(llama_get_embeddings_ith(ctx_ref.get(), 79), llama_get_embeddings_ith(ctx_ced.get(), 79), n_embd, tol, "11b embeddings");
        }

        // 11c: !causal_attn fallback
        {
            auto ctx_ref = make_ctx(model.get(), false, 256, 256, 1, 0, false, GGML_TYPE_F16, false, false);
            auto ctx_ced = make_ctx(model.get(), true,  256, 256, 1, 0, false, GGML_TYPE_F16, false, false);
            std::vector<float> l_ref, l_ced;
            feed_tokens_split(ctx_ref.get(), std::vector<llama_token>(toks.begin(), toks.begin() + 64), 0, 0, { 64 }, true, l_ref, n_vocab);
            feed_tokens_split(ctx_ced.get(), std::vector<llama_token>(toks.begin(), toks.begin() + 64), 0, 0, { 64 }, true, l_ced, n_vocab);
            assert_vec_close(l_ref.data(), l_ced.data(), n_vocab, tol, "11c non-causal");
        }

        // 11d: DSpark decoder layer_inp (layer 9, tail=8)
        {
            auto toks200 = make_tokens(200, n_vocab, 1112);
            auto ctx_ref = make_ctx(model.get(), false, 32, 256);
            auto ctx_ced = make_ctx(model.get(), true,  32, 256);
            llama_set_embeddings_layer_inp(ctx_ref.get(), 9, true);
            llama_set_embeddings_layer_inp(ctx_ced.get(), 9, true);
            llama_set_embeddings_layer_inp_tail(ctx_ced.get(), 8);

            // Feed identical split {128, 200}; host embd_layer_inp on ref holds [128..199]
            std::vector<float> l_ref, l_ced;
            feed_tokens_split(ctx_ref.get(), toks200, 0, 0, { 128, 200 }, true, l_ref, n_vocab);
            feed_tokens_split(ctx_ced.get(), toks200, 0, 0, { 128, 200 }, true, l_ced, n_vocab);

            assert_vec_close(l_ref.data(), l_ced.data(), n_vocab, tol, "11d dspark logits");
            llama_pos pos_beg = -1;
            int32_t   row_beg = -1;
            int32_t   n_rows  = -1;
            GGML_ASSERT(llama_ced_layer_inp_status(ctx_ced.get(), 0, &pos_beg, &row_beg, &n_rows) == 1);
            GGML_ASSERT(pos_beg == 192 && row_beg == 0 && n_rows == 8);

            const float * li_ref = llama_get_embeddings_layer_inp(ctx_ref.get(), 9);
            const float * li_ced = llama_get_embeddings_layer_inp(ctx_ced.get(), 9);
            assert_vec_close(li_ref + (size_t) (192 - 128) * n_embd, li_ced + (size_t) row_beg * n_embd, (size_t) n_rows * n_embd, tol, "11d dspark layer_inp rows");
            llama_ced_clear_layer_inp_status(ctx_ced.get(), 0);
            GGML_ASSERT(llama_ced_layer_inp_status(ctx_ced.get(), 0, nullptr, nullptr, nullptr) == -1);
        }

        // 11e: Encoder layer_inp fallback (layer 2)
        {
            auto ctx_ref = make_ctx(model.get(), false, 32, 256);
            auto ctx_ced = make_ctx(model.get(), true,  32, 256);
            llama_set_embeddings_layer_inp(ctx_ref.get(), 2, true);
            llama_set_embeddings_layer_inp(ctx_ced.get(), 2, true);
            std::vector<float> l_ref, l_ced;
            feed_tokens_split(ctx_ref.get(), std::vector<llama_token>(toks.begin(), toks.begin() + 64), 0, 0, { 64 }, true, l_ref, n_vocab);
            feed_tokens_split(ctx_ced.get(), std::vector<llama_token>(toks.begin(), toks.begin() + 64), 0, 0, { 64 }, true, l_ced, n_vocab);
            assert_vec_close(l_ref.data(), l_ced.data(), n_vocab, tol, "11e enc layer_inp fallback");
            assert_vec_close(llama_get_embeddings_layer_inp(ctx_ref.get(), 2),
                             llama_get_embeddings_layer_inp(ctx_ced.get(), 2), 64 * (size_t) n_embd, tol, "11e enc layer_inp rows");
        }
        printf("[PASS] Scenario 11: Fallbacks (multi-out, embeddings, !causal) & DSpark layer_inp\n");
    }

    // 12. Verify decoder compute skip via cb_eval on P=200
    {
        auto toks = make_tokens(200, n_vocab, 1212);
        eval_counter ec_ref, ec_ced;
        auto ctx_ref = make_ctx(model.get(), false, 32, 256, 1, 0, false, GGML_TYPE_F16, false, true, count_decoder_eval_cb, &ec_ref);
        auto ctx_ced = make_ctx(model.get(), true,  32, 256, 1, 0, false, GGML_TYPE_F16, false, true, count_decoder_eval_cb, &ec_ced);
        std::vector<float> l_ref, l_ced;
        feed_tokens_split(ctx_ref.get(), toks, 0, 0, { 200 }, true, l_ref, n_vocab);
        feed_tokens_split(ctx_ced.get(), toks, 0, 0, { 200 }, true, l_ced, n_vocab);
        GGML_ASSERT(ec_ref.enc_tokens == ec_ced.enc_tokens);
        GGML_ASSERT(ec_ced.dec_tokens < ec_ref.dec_tokens / 4);
        printf("[PASS] Scenario 12: Decoder compute skip (CED=%d vs naive=%d decoder token-ops, enc=%d)\n",
                ec_ced.dec_tokens, ec_ref.dec_tokens, ec_ced.enc_tokens);
    }

    // 13. Uniform-SWA DFlash/DSpark draft flow under CED: mid-prompt checkpoints, deferred prefill, and context reverts
    {
        gguf_context_ptr gguf_dft = make_dflash_swa_gguf();
        llama_model_ptr  model_dft = load_test_model(gguf_dft.get(), dev);
        GGML_ASSERT(llama_model_is_swa_all(model_dft.get()));
        GGML_ASSERT(llama_model_n_swa(model_dft.get()) == 8);

        auto make_dft_ctx = [&](llama_context * ctx_tgt) -> llama_context_ptr {
            llama_context_params cp = llama_context_default_params();
            cp.n_ctx           = 512;
            cp.n_batch         = 256;
            cp.n_ubatch        = 32;
            cp.n_seq_max       = 1;
            cp.n_threads       = 4;
            cp.n_threads_batch = 4;
            cp.type_k          = GGML_TYPE_F16;
            cp.type_v          = GGML_TYPE_F16;
            cp.ctx_other       = ctx_tgt;
            llama_context_ptr ctx(llama_init_from_model(model_dft.get(), cp));
            if (!ctx) {
                throw std::runtime_error("failed to initialize uniform-SWA DFlash draft context");
            }
            return ctx;
        };

        auto make_spec = [&](llama_context * ctx_tgt, llama_context * ctx_dft) -> common_speculative_ptr {
            common_params_speculative sp;
            sp.types               = { COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH };
            sp.draft.ctx_tgt       = ctx_tgt;
            sp.draft.ctx_dft       = ctx_dft;
            sp.draft.n_max         = 3;
            sp.draft.n_min         = 0;
            sp.draft.p_min         = 0.0f;
            sp.draft.n_ubatch      = 32;
            common_speculative_ptr s(common_speculative_init(sp, 1));
            GGML_ASSERT(s != nullptr);
            return s;
        };

        auto feed_with_spec = [&](
                llama_context * ctx_tgt,
                common_speculative * spec,
                const std::vector<llama_token> & toks,
                llama_pos pos0,
                const std::vector<uint32_t> & ends,
                bool output_last,
                std::vector<float> & out_logits) {
            uint32_t beg = 0;
            for (size_t b = 0; b < ends.size(); ++b) {
                const uint32_t end = ends[b];
                common_batch batch(ctx_tgt);
                int32_t out_idx = -1;
                for (uint32_t i = beg; i < end; ++i) {
                    const bool out = output_last && (b + 1 == ends.size()) && (i + 1 == end);
                    batch.add(toks[i], pos0 + (llama_pos) i, 0, out);
                    if (out) {
                        out_idx = (int32_t) (i - beg);
                    }
                }
                GGML_ASSERT(llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
                if (out_idx >= 0) {
                    const float * l = llama_get_logits_ith(ctx_tgt, out_idx);
                    GGML_ASSERT(l != nullptr);
                    out_logits.assign(l, l + n_vocab);
                }
                GGML_ASSERT(common_speculative_process(spec, batch));
                beg = end;
            }
        };

        auto probe_dft_logits = [&](llama_context * ctx_dft, llama_pos pos0, llama_token tok_last) -> std::vector<float> {
            common_batch b(ctx_dft);
            for (int32_t i = 0; i < 4; ++i) {
                b.add(i == 0 ? tok_last : 0, pos0 + i, 0, i == 1);
            }
            GGML_ASSERT(llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
            const float * l = llama_get_logits_ith(ctx_dft, 1);
            GGML_ASSERT(l != nullptr);
            std::vector<float> res(l, l + n_vocab);
            GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx_dft), 0, pos0, -1));
            return res;
        };

        for (int dev_feat : { 1, 0 }) {
            set_env_str("LLAMA_DFLASH_DEV", dev_feat ? "1" : "0");
            const auto base_toks  = make_tokens(200, n_vocab, 1300 + dev_feat);
            const auto alt_long   = make_tokens(80,  n_vocab, 1320 + dev_feat);
            const auto alt_short  = make_tokens(4,   n_vocab, 1340 + dev_feat);
            const auto alt_mid    = make_tokens(20,  n_vocab, 1360 + dev_feat);

            auto ctx_tgt_ref = make_ctx(model.get(), false, 24, 256);
            auto ctx_dft_ref = make_dft_ctx(ctx_tgt_ref.get());
            auto spec_ref    = make_spec(ctx_tgt_ref.get(), ctx_dft_ref.get());

            auto ctx_tgt_ced = make_ctx(model.get(), true,  24, 256);
            auto ctx_dft_ced = make_dft_ctx(ctx_tgt_ced.get());
            auto spec_ced    = make_spec(ctx_tgt_ced.get(), ctx_dft_ced.get());

            // 13a: Mid-prompt PARTIAL_ONLY checkpoint at pos=119, then long deferred prefill [120..199]
            std::vector<float> l_ref, l_ced;
            feed_with_spec(ctx_tgt_ref.get(), spec_ref.get(), std::vector<llama_token>(base_toks.begin(), base_toks.begin() + 120), 0, { 120 }, false, l_ref);
            feed_with_spec(ctx_tgt_ced.get(), spec_ced.get(), std::vector<llama_token>(base_toks.begin(), base_toks.begin() + 120), 0, { 120 }, false, l_ced);

            common_prompt_checkpoint ckpt_ced;
            ckpt_ced.update_pos(120, 0, 119);
            ckpt_ced.update_tgt(ctx_tgt_ced.get(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
            GGML_ASSERT(common_speculative_flush_ced(spec_ced.get(), 0));
            ckpt_ced.update_dft(ctx_dft_ced.get(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
            GGML_ASSERT(llama_memory_seq_pos_max(llama_get_memory(ctx_dft_ced.get()), 0) == 119);

            std::vector<llama_token> suf13a(base_toks.begin() + 120, base_toks.end());
            feed_with_spec(ctx_tgt_ref.get(), spec_ref.get(), suf13a, 120, { 40, 80 }, true, l_ref);
            feed_with_spec(ctx_tgt_ced.get(), spec_ced.get(), suf13a, 120, { 40, 80 }, true, l_ced);
            assert_vec_close(l_ref.data(), l_ced.data(), n_vocab, tol, dev_feat ? "13a dev tgt" : "13a host tgt");
            auto d_ref_a = probe_dft_logits(ctx_dft_ref.get(), 200, base_toks.back());
            auto d_ced_a = probe_dft_logits(ctx_dft_ced.get(), 200, base_toks.back());
            assert_vec_close(d_ref_a.data(), d_ced_a.data(), n_vocab, tol, dev_feat ? "13a dev dft" : "13a host dft");

            // 13b: Restore PARTIAL_ONLY checkpoint pos=119 on ctx_tgt + ctx_dft, then long different continuation [120..199]
            GGML_ASSERT(ckpt_ced.load_tgt(ctx_tgt_ced.get(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
            GGML_ASSERT(ckpt_ced.load_dft(ctx_dft_ced.get(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
            GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx_tgt_ced.get()), 0, 120, -1));
            GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx_dft_ced.get()), 0, 120, -1));
            GGML_ASSERT(llama_ced_layer_inp_status(ctx_tgt_ced.get(), 0, nullptr, nullptr, nullptr) == -1);
            feed_with_spec(ctx_tgt_ced.get(), spec_ced.get(), alt_long, 120, { 40, 80 }, true, l_ced);
            {
                auto ctx_t2 = make_ctx(model.get(), false, 24, 256);
                auto ctx_d2 = make_dft_ctx(ctx_t2.get());
                auto spec2  = make_spec(ctx_t2.get(), ctx_d2.get());
                std::vector<llama_token> full_b(base_toks.begin(), base_toks.begin() + 120);
                full_b.insert(full_b.end(), alt_long.begin(), alt_long.end());
                feed_with_spec(ctx_t2.get(), spec2.get(), full_b, 0, { 120, 160, 200 }, true, l_ref);
                assert_vec_close(l_ref.data(), l_ced.data(), n_vocab, tol, dev_feat ? "13b dev tgt" : "13b host tgt");
                auto d_ref_b = probe_dft_logits(ctx_d2.get(), 200, alt_long.back());
                auto d_ced_b = probe_dft_logits(ctx_dft_ced.get(), 200, alt_long.back());
                assert_vec_close(d_ref_b.data(), d_ced_b.data(), n_vocab, tol, dev_feat ? "13b dev dft" : "13b host dft");
            }

            // 13c: Restore PARTIAL_ONLY checkpoint pos=119 on ctx_tgt + ctx_dft, then short consecutive continuation [120..123]
            GGML_ASSERT(ckpt_ced.load_tgt(ctx_tgt_ced.get(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
            GGML_ASSERT(ckpt_ced.load_dft(ctx_dft_ced.get(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
            GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx_tgt_ced.get()), 0, 120, -1));
            GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx_dft_ced.get()), 0, 120, -1));
            feed_with_spec(ctx_tgt_ced.get(), spec_ced.get(), alt_short, 120, { 4 }, true, l_ced);
            {
                auto ctx_t2 = make_ctx(model.get(), false, 24, 256);
                auto ctx_d2 = make_dft_ctx(ctx_t2.get());
                auto spec2  = make_spec(ctx_t2.get(), ctx_d2.get());
                std::vector<llama_token> full_c(base_toks.begin(), base_toks.begin() + 120);
                full_c.insert(full_c.end(), alt_short.begin(), alt_short.end());
                feed_with_spec(ctx_t2.get(), spec2.get(), full_c, 0, { 120, 124 }, true, l_ref);
                assert_vec_close(l_ref.data(), l_ced.data(), n_vocab, tol, dev_feat ? "13c dev tgt" : "13c host tgt");
                auto d_ref_c = probe_dft_logits(ctx_d2.get(), 124, alt_short.back());
                auto d_ced_c = probe_dft_logits(ctx_dft_ced.get(), 124, alt_short.back());
                assert_vec_close(d_ref_c.data(), d_ced_c.data(), n_vocab, tol, dev_feat ? "13c dev dft" : "13c host dft");
            }

            // 13d: Context revert mid-deferred prefill (defer [120..159], restore pos=119 without flush, then alt_mid [120..139])
            GGML_ASSERT(ckpt_ced.load_tgt(ctx_tgt_ced.get(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
            GGML_ASSERT(ckpt_ced.load_dft(ctx_dft_ced.get(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
            GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx_tgt_ced.get()), 0, 120, -1));
            GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx_dft_ced.get()), 0, 120, -1));
            feed_with_spec(ctx_tgt_ced.get(), spec_ced.get(), std::vector<llama_token>(alt_long.begin(), alt_long.begin() + 40), 120, { 40 }, false, l_ced);
            GGML_ASSERT(llama_ced_layer_inp_status(ctx_tgt_ced.get(), 0, nullptr, nullptr, nullptr) == 0);

            GGML_ASSERT(ckpt_ced.load_tgt(ctx_tgt_ced.get(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
            GGML_ASSERT(ckpt_ced.load_dft(ctx_dft_ced.get(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
            GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx_tgt_ced.get()), 0, 120, -1));
            GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx_dft_ced.get()), 0, 120, -1));
            GGML_ASSERT(llama_ced_layer_inp_status(ctx_tgt_ced.get(), 0, nullptr, nullptr, nullptr) == -1);
            feed_with_spec(ctx_tgt_ced.get(), spec_ced.get(), alt_mid, 120, { 20 }, true, l_ced);
            {
                auto ctx_t2 = make_ctx(model.get(), false, 24, 256);
                auto ctx_d2 = make_dft_ctx(ctx_t2.get());
                auto spec2  = make_spec(ctx_t2.get(), ctx_d2.get());
                std::vector<llama_token> full_d(base_toks.begin(), base_toks.begin() + 120);
                full_d.insert(full_d.end(), alt_mid.begin(), alt_mid.end());
                feed_with_spec(ctx_t2.get(), spec2.get(), full_d, 0, { 120, 140 }, true, l_ref);
                assert_vec_close(l_ref.data(), l_ced.data(), n_vocab, tol, dev_feat ? "13d dev tgt" : "13d host tgt");
                auto d_ref_d = probe_dft_logits(ctx_d2.get(), 140, alt_mid.back());
                auto d_ced_d = probe_dft_logits(ctx_dft_ced.get(), 140, alt_mid.back());
                assert_vec_close(d_ref_d.data(), d_ced_d.data(), n_vocab, tol, dev_feat ? "13d dev dft" : "13d host dft");
            }
        }
        set_env_str("LLAMA_DFLASH_DEV", nullptr);
        printf("[PASS] Scenario 13: Uniform-SWA DFlash/DSpark checkpoints, deferred prefill & context reverts\n");
    }

    // 14. Split CED reserve (n_ubatch=128 > ced_tail_cap=44, ubatch_auto=true):
    //     deferred prompt, single-call prompt, short follow-up, multi-out fallback,
    //     DSpark tail layer_inp, non-causal toggle, and llama_ubatch_measure
    {
        auto toks200 = make_tokens(200, n_vocab, 1401);
        auto toks100 = make_tokens(100, n_vocab, 1402);
        auto toks16  = make_tokens(16,  n_vocab, 1403);
        auto toks32  = make_tokens(32,  n_vocab, 1404);

        // 14a: Deferred prompt P=200 with llama_ubatch_prepare
        {
            auto ctx_ref = make_ctx(model.get(), false, 128, 256, 1, 0, true);
            auto ctx_ced = make_ctx(model.get(), true,  128, 256, 1, 0, true);
            const llama_prompt_pass_seq seq  = { 0, 0, 0, 200 };
            const llama_prompt_pass     pass = { &seq, 1, false, false, false };
            llama_ubatch_prepare(ctx_ref.get(), &pass, 128, 0);
            llama_ubatch_prepare(ctx_ced.get(), &pass, 128, 0);
            std::vector<float> l_ref, l_ced;
            feed_tokens_split(ctx_ref.get(), toks200, 0, 0, { 128, 200 }, true, l_ref, n_vocab);
            feed_tokens_split(ctx_ced.get(), toks200, 0, 0, { 128, 200 }, true, l_ced, n_vocab);
            assert_vec_close(l_ref.data(), l_ced.data(), n_vocab, tol, "14a deferred split");
        }

        // 14b & 14c: Single-call P=100 (> ced_tail_cap) + short follow-up 16 + decode steps
        {
            auto ctx_ref = make_ctx(model.get(), false, 128, 256, 1, 0, true);
            auto ctx_ced = make_ctx(model.get(), true,  128, 256, 1, 0, true);
            std::vector<float> l_ref, l_ced;
            feed_tokens_split(ctx_ref.get(), toks100, 0, 0, { 100 }, true, l_ref, n_vocab);
            feed_tokens_split(ctx_ced.get(), toks100, 0, 0, { 100 }, true, l_ced, n_vocab);
            assert_vec_close(l_ref.data(), l_ced.data(), n_vocab, tol, "14b single-call P=100");

            feed_tokens_split(ctx_ref.get(), toks16, 100, 0, { 16 }, true, l_ref, n_vocab);
            feed_tokens_split(ctx_ced.get(), toks16, 100, 0, { 16 }, true, l_ced, n_vocab);
            assert_vec_close(l_ref.data(), l_ced.data(), n_vocab, tol, "14c short follow-up");
            check_decode_steps(ctx_ref.get(), ctx_ced.get(), 116, 8, 0, n_vocab, tol, "14c decode");
        }

        // 14d: Multi-output Branch-3 fallback (n_tokens=100 > ced_full_n_ubatch)
        {
            auto ctx_ref = make_ctx(model.get(), false, 128, 256, 1, 0, true);
            auto ctx_ced = make_ctx(model.get(), true,  128, 256, 1, 0, true);
            for (auto * ctx : { ctx_ref.get(), ctx_ced.get() }) {
                common_batch batch(ctx);
                for (int i = 0; i < 100; ++i) {
                    batch.add(toks100[i], i, 0, i == 10 || i == 50 || i == 99);
                }
                GGML_ASSERT(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
            }
            assert_vec_close(llama_get_logits_ith(ctx_ref.get(), 10), llama_get_logits_ith(ctx_ced.get(), 10), n_vocab, tol, "14d multi-out 10");
            assert_vec_close(llama_get_logits_ith(ctx_ref.get(), 50), llama_get_logits_ith(ctx_ced.get(), 50), n_vocab, tol, "14d multi-out 50");
            assert_vec_close(llama_get_logits_ith(ctx_ref.get(), 99), llama_get_logits_ith(ctx_ced.get(), 99), n_vocab, tol, "14d multi-out 99");
        }

        // 14e: DSpark tail layer_inp + split reserve + llama_ubatch_measure
        {
            auto ctx_ref = make_ctx(model.get(), false, 128, 256, 1, 0, true);
            auto ctx_ced = make_ctx(model.get(), true,  128, 256, 1, 0, true);
            llama_set_embeddings_layer_inp(ctx_ref.get(), 9, true);
            llama_set_embeddings_layer_inp(ctx_ced.get(), 9, true);
            llama_set_embeddings_layer_inp_tail(ctx_ced.get(), 8);

            ggml_backend_dev_t mdevs[8] = {};
            size_t msizes[8] = {};
            const int32_t nm = llama_ubatch_measure(ctx_ced.get(), 256, 128, mdevs, msizes, 8);
            GGML_ASSERT(nm > 0);

            std::vector<float> l_ref, l_ced;
            feed_tokens_split(ctx_ref.get(), toks200, 0, 0, { 128, 200 }, true, l_ref, n_vocab);
            feed_tokens_split(ctx_ced.get(), toks200, 0, 0, { 128, 200 }, true, l_ced, n_vocab);
            assert_vec_close(l_ref.data(), l_ced.data(), n_vocab, tol, "14e dspark logits");
            llama_pos pos_beg = -1;
            int32_t   row_beg = -1;
            int32_t   n_rows  = -1;
            GGML_ASSERT(llama_ced_layer_inp_status(ctx_ced.get(), 0, &pos_beg, &row_beg, &n_rows) == 1);
            GGML_ASSERT(pos_beg == 192 && row_beg == 0 && n_rows == 8);
            const float * li_ref = llama_get_embeddings_layer_inp(ctx_ref.get(), 9);
            const float * li_ced = llama_get_embeddings_layer_inp(ctx_ced.get(), 9);
            assert_vec_close(li_ref + (size_t) (192 - 128) * n_embd, li_ced + (size_t) row_beg * n_embd, (size_t) n_rows * n_embd, tol, "14e dspark layer_inp rows");
        }

        // 14f: Non-causal toggle (causal -> non-causal -> causal)
        {
            auto ctx_ref = make_ctx(model.get(), false, 128, 256, 1, 0, true);
            auto ctx_ced = make_ctx(model.get(), true,  128, 256, 1, 0, true);
            llama_set_causal_attn(ctx_ref.get(), false);
            llama_set_causal_attn(ctx_ced.get(), false);
            std::vector<float> l_ref, l_ced;
            feed_tokens_split(ctx_ref.get(), toks32, 0, 0, { 32 }, true, l_ref, n_vocab);
            feed_tokens_split(ctx_ced.get(), toks32, 0, 0, { 32 }, true, l_ced, n_vocab);
            assert_vec_close(l_ref.data(), l_ced.data(), n_vocab, tol, "14f non-causal");

            llama_set_causal_attn(ctx_ref.get(), true);
            llama_set_causal_attn(ctx_ced.get(), true);
            feed_tokens_split(ctx_ref.get(), toks16, 32, 0, { 16 }, true, l_ref, n_vocab);
            feed_tokens_split(ctx_ced.get(), toks16, 32, 0, { 16 }, true, l_ced, n_vocab);
            assert_vec_close(l_ref.data(), l_ced.data(), n_vocab, tol, "14f back to causal");
        }

        // 14g: llama_ubatch_query tells what fits whatever is reserved, llama_ubatch_prepare reserves it
        {
            const char * prev_dw = getenv("LLAMA_DECODE_WORKSPACE");
            const std::string saved_dw = prev_dw ? prev_dw : "";
            set_env_str("LLAMA_DECODE_WORKSPACE", "4");

            auto ctx_q = make_ctx(model.get(), true, 128, 256, 1, 0, true);
            const auto with = [](uint32_t n_cells, uint32_t n_left, bool tail, const auto & fn) {
                const llama_prompt_pass_seq seq  = { 0, n_cells, 0, n_left };
                const llama_prompt_pass     pass = { &seq, 1, false, tail, false };
                return fn(&pass);
            };
            const auto query = [&](const llama_prompt_pass * p) { return llama_ubatch_query(ctx_q.get(), p, 1024, 0); };

            // the workspace of the start holds a short prompt
            GGML_ASSERT(with(0, 32, false, [&](const auto * p) { return llama_ubatch_prepare(ctx_q.get(), p, 32, 0); }) == 128);
            GGML_ASSERT(llama_n_ubatch_cur(ctx_q.get()) == 128 && llama_ubatch_reserved(ctx_q.get(), nullptr) == 128);
            GGML_ASSERT(with(0, 200, false, query) == 128);
            GGML_ASSERT(with(0, 200, false, [&](const auto * p) { return llama_ubatch_prepare(ctx_q.get(), p, 128, 0); }) == 128);
            GGML_ASSERT(with(0, 200, false, query) == 128);
            GGML_ASSERT(with(128, 44, true, query) > 0);
            // a batch that the workspace in place holds keeps it, one of the decode workspace reserves nothing
            const uint32_t n_res = llama_n_reserves(ctx_q.get());
            GGML_ASSERT(with(128, 72, false, [&](const auto * p) { return llama_ubatch_prepare(ctx_q.get(), p, 72, 0); }) == 128);
            GGML_ASSERT(with(200, 3, false, [&](const auto * p) { return llama_ubatch_prepare(ctx_q.get(), p, 3, 0); }) == 3);
            GGML_ASSERT(llama_n_reserves(ctx_q.get()) == n_res);

            set_env_str("LLAMA_DECODE_WORKSPACE", prev_dw ? saved_dw.c_str() : nullptr);
        }

        printf("[PASS] Scenario 14: Split CED reserve (enc_ub > dec_ub), fallbacks, non-causal toggle & ubatch_measure\n");
    }

    // 15. Exact SWA rollback via read-only global KV encoder replay (even/odd P, past window, multi-chunk, mixed MTMD, DSpark)
    {
        set_env_str("LLAMA_DSV41_SWA_ROLLBACK", "1");

        // 15a: Past-window rollback at even (P=140) and odd (P=141) positions with M = 0, 1, 20
        {
            auto toks = make_tokens(220, n_vocab, 1501);
            auto alt  = make_tokens(64,  n_vocab, 1502);
            auto ctx_ref = make_ctx(model.get(), false, 128, 256);
            auto ctx_ced = make_ctx(model.get(), true,  128, 256);
            const uint32_t win = llama_dsv4_swa_rollback_window(ctx_ced.get());
            GGML_ASSERT(win > 0 && win < 140);

            for (int32_t P : { 140, 141 }) {
                for (int32_t M : { 0, 1, 20 }) {
                    llama_memory_clear(llama_get_memory(ctx_ref.get()), true);
                    llama_memory_clear(llama_get_memory(ctx_ced.get()), true);

                    std::vector<float> l_ref, l_ced;
                    std::vector<llama_token> ref_toks(toks.begin(), toks.begin() + P);
                    ref_toks.insert(ref_toks.end(), alt.begin(), alt.begin() + M);
                    const std::vector<uint32_t> ref_ends = M > 0
                        ? std::vector<uint32_t>{ (uint32_t) P, (uint32_t) (P + M) }
                        : std::vector<uint32_t>{ (uint32_t) P };
                    feed_tokens_split(ctx_ref.get(), ref_toks, 0, 0, ref_ends, M > 0, l_ref, n_vocab);

                    feed_tokens_split(ctx_ced.get(), toks, 0, 0, { 220 }, false, l_ced, n_vocab);
                    const int32_t idx0 = P - (int32_t) win;
                    GGML_ASSERT(idx0 > 0);
                    common_batch rb(ctx_ced.get(), P - idx0);
                    for (int32_t k = idx0; k < P; ++k) {
                        rb.add(toks[k], (llama_pos) k, 0, false);
                    }
                    GGML_ASSERT(llama_dsv4_swa_rollback_replay(ctx_ced.get(), 0, (llama_pos) (P - 1), rb.get()) == 0);

                    if (M > 0) {
                        std::vector<llama_token> suf(alt.begin(), alt.begin() + M);
                        feed_tokens_split(ctx_ced.get(), suf, (llama_pos) P, 0, { (uint32_t) M }, true, l_ced, n_vocab);
                        assert_vec_close(l_ref.data(), l_ced.data(), n_vocab, tol, "15a rollback logits");
                    }
                    check_decode_steps(ctx_ref.get(), ctx_ced.get(), (llama_pos) (P + M), 8, 0, n_vocab, tol, "15a decode steps");
                }
            }
        }

        // 15b: Multi-chunk replay (n_ubatch=32 < win=73) at even (P=140) and odd (P=141)
        {
            auto toks = make_tokens(220, n_vocab, 1511);
            auto alt  = make_tokens(32,  n_vocab, 1512);
            auto ctx_ref = make_ctx(model.get(), false, 32, 256);
            auto ctx_ced = make_ctx(model.get(), true,  32, 256);
            const uint32_t win = llama_dsv4_swa_rollback_window(ctx_ced.get());

            for (int32_t P : { 140, 141 }) {
                llama_memory_clear(llama_get_memory(ctx_ref.get()), true);
                llama_memory_clear(llama_get_memory(ctx_ced.get()), true);

                std::vector<float> l_ref, l_ced;
                std::vector<llama_token> ref_toks(toks.begin(), toks.begin() + P);
                ref_toks.insert(ref_toks.end(), alt.begin(), alt.begin() + 16);
                feed_tokens_split(ctx_ref.get(), ref_toks, 0, 0, { (uint32_t) P, (uint32_t) (P + 16) }, true, l_ref, n_vocab);

                feed_tokens_split(ctx_ced.get(), toks, 0, 0, { 220 }, false, l_ced, n_vocab);
                const int32_t idx0 = P - (int32_t) win;
                common_batch rb(ctx_ced.get(), P - idx0);
                for (int32_t k = idx0; k < P; ++k) {
                    rb.add(toks[k], (llama_pos) k, 0, false);
                }
                GGML_ASSERT(llama_dsv4_swa_rollback_replay(ctx_ced.get(), 0, (llama_pos) (P - 1), rb.get()) == 0);

                std::vector<llama_token> suf(alt.begin(), alt.begin() + 16);
                feed_tokens_split(ctx_ced.get(), suf, (llama_pos) P, 0, { 16 }, true, l_ced, n_vocab);
                assert_vec_close(l_ref.data(), l_ced.data(), n_vocab, tol, "15b multi-chunk logits");
                check_decode_steps(ctx_ref.get(), ctx_ced.get(), (llama_pos) (P + 16), 8, 0, n_vocab, tol, "15b multi-chunk decode");
            }
        }

        // 15c: Mixed text + embedding span inside replay window
        {
            auto toks = make_tokens(180, n_vocab, 1521);
            auto alt  = make_tokens(20,  n_vocab, 1522);
            auto embd = make_embd(180, n_embd, 1523);
            auto ctx_ref = make_ctx(model.get(), false, 128, 256);
            auto ctx_ced = make_ctx(model.get(), true,  128, 256);
            const uint32_t win = llama_dsv4_swa_rollback_window(ctx_ced.get());
            const int32_t P = 130; // embd span [80..100) sits inside [P - win = 57 .. 130)

            auto add_mixed_range = [&](llama_batch_ext * batch, int32_t beg, int32_t end, int32_t out_pos) {
                for (int32_t i = beg; i < end; ++i) {
                    const bool is_emb = (i >= 80 && i < 100);
                    const int32_t idx = is_emb
                        ? llama_batch_ext_add_embd(batch, 0, { embd.data() + (size_t) i * n_embd, 1, n_embd })
                        : llama_batch_ext_add_token(batch, 0, toks[i]);
                    GGML_ASSERT(idx >= 0);
                    const llama_pos p[4] = { (llama_pos) i, (llama_pos) i, (llama_pos) i, 0 };
                    llama_batch_ext_set_pos(batch, idx, p);
                    llama_batch_ext_set_output_logits(batch, idx, i == out_pos);
                }
            };

            std::vector<float> l_ref, l_ced;
            {
                llama_batch_ext_ptr b(llama_batch_ext_init(ctx_ref.get()));
                add_mixed_range(b.get(), 0, P, -1);
                GGML_ASSERT(llama_process(ctx_ref.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
                feed_tokens_split(ctx_ref.get(), std::vector<llama_token>(alt.begin(), alt.begin() + 10), (llama_pos) P, 0, { 10 }, true, l_ref, n_vocab);
            }
            {
                llama_batch_ext_ptr b(llama_batch_ext_init(ctx_ced.get()));
                add_mixed_range(b.get(), 0, 180, -1);
                GGML_ASSERT(llama_process(ctx_ced.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);

                const int32_t idx0 = P - (int32_t) win;
                llama_batch_ext_ptr rb(llama_batch_ext_init_max(ctx_ced.get(), (size_t) (P - idx0)));
                add_mixed_range(rb.get(), idx0, P, -1);
                GGML_ASSERT(llama_dsv4_swa_rollback_replay(ctx_ced.get(), 0, (llama_pos) (P - 1), rb.get()) == 0);

                feed_tokens_split(ctx_ced.get(), std::vector<llama_token>(alt.begin(), alt.begin() + 10), (llama_pos) P, 0, { 10 }, true, l_ced, n_vocab);
            }
            assert_vec_close(l_ref.data(), l_ced.data(), n_vocab, tol, "15c mixed MTMD rollback logits");
            check_decode_steps(ctx_ref.get(), ctx_ced.get(), (llama_pos) (P + 10), 8, 0, n_vocab, tol, "15c mixed MTMD rollback decode");
        }

        // 15d: DSpark ctx_dft recovery after SWA rollback (host & dev target features, M=1 and M=20)
        {
            gguf_context_ptr gguf_dft = make_dflash_swa_gguf();
            llama_model_ptr  model_dft = load_test_model(gguf_dft.get(), dev);

            auto make_dft_ctx = [&](llama_context * ctx_tgt) -> llama_context_ptr {
                llama_context_params cp = llama_context_default_params();
                cp.n_ctx           = 512;
                cp.n_batch         = 256;
                cp.n_ubatch        = 32;
                cp.n_seq_max       = 1;
                cp.n_threads       = 4;
                cp.n_threads_batch = 4;
                cp.type_k          = GGML_TYPE_F16;
                cp.type_v          = GGML_TYPE_F16;
                cp.ctx_other       = ctx_tgt;
                llama_context_ptr ctx(llama_init_from_model(model_dft.get(), cp));
                GGML_ASSERT(ctx != nullptr);
                return ctx;
            };

            auto make_spec = [&](llama_context * ctx_tgt, llama_context * ctx_dft) -> common_speculative_ptr {
                common_params_speculative sp;
                sp.types          = { COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH };
                sp.draft.ctx_tgt  = ctx_tgt;
                sp.draft.ctx_dft  = ctx_dft;
                sp.draft.n_max    = 3;
                sp.draft.n_min    = 0;
                sp.draft.p_min    = 0.0f;
                sp.draft.n_ubatch = 32;
                common_speculative_ptr s(common_speculative_init(sp, 1));
                GGML_ASSERT(s != nullptr);
                return s;
            };

            auto feed_with_spec = [&](
                    llama_context * ctx_tgt,
                    common_speculative * spec,
                    const std::vector<llama_token> & toks,
                    llama_pos pos0,
                    const std::vector<uint32_t> & ends,
                    bool output_last,
                    std::vector<float> & out_logits) {
                uint32_t beg = 0;
                for (size_t b = 0; b < ends.size(); ++b) {
                    const uint32_t end = ends[b];
                    common_batch batch(ctx_tgt);
                    int32_t out_idx = -1;
                    for (uint32_t i = beg; i < end; ++i) {
                        const bool out = output_last && (b + 1 == ends.size()) && (i + 1 == end);
                        batch.add(toks[i], pos0 + (llama_pos) i, 0, out);
                        if (out) {
                            out_idx = (int32_t) (i - beg);
                        }
                    }
                    GGML_ASSERT(llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
                    if (out_idx >= 0) {
                        const float * l = llama_get_logits_ith(ctx_tgt, out_idx);
                        GGML_ASSERT(l != nullptr);
                        out_logits.assign(l, l + n_vocab);
                    }
                    GGML_ASSERT(common_speculative_process(spec, batch));
                    beg = end;
                }
            };

            auto probe_dft_logits = [&](llama_context * ctx_dft, llama_pos pos0, llama_token tok_last) -> std::vector<float> {
                common_batch b(ctx_dft);
                for (int32_t i = 0; i < 4; ++i) {
                    b.add(i == 0 ? tok_last : 0, pos0 + i, 0, i == 1);
                }
                GGML_ASSERT(llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
                const float * l = llama_get_logits_ith(ctx_dft, 1);
                GGML_ASSERT(l != nullptr);
                std::vector<float> res(l, l + n_vocab);
                GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx_dft), 0, pos0, -1));
                return res;
            };

            const int32_t P = 120;
            for (int dev_feat : { 1, 0 }) {
                set_env_str("LLAMA_DFLASH_DEV", dev_feat ? "1" : "0");
                const auto base_toks = make_tokens(180, n_vocab, 1530 + dev_feat);
                const auto alt_toks  = make_tokens(32,  n_vocab, 1540 + dev_feat);

                for (int32_t M : { 1, 20 }) {
                    auto ctx_tgt_ref = make_ctx(model.get(), false, 128, 256);
                    auto ctx_dft_ref = make_dft_ctx(ctx_tgt_ref.get());
                    auto spec_ref    = make_spec(ctx_tgt_ref.get(), ctx_dft_ref.get());

                    auto ctx_tgt_ced = make_ctx(model.get(), true,  128, 256);
                    auto ctx_dft_ced = make_dft_ctx(ctx_tgt_ced.get());
                    auto spec_ced    = make_spec(ctx_tgt_ced.get(), ctx_dft_ced.get());

                    std::vector<float> l_ref, l_ced;
                    std::vector<llama_token> ref_seq(base_toks.begin(), base_toks.begin() + P);
                    ref_seq.insert(ref_seq.end(), alt_toks.begin(), alt_toks.begin() + M);
                    feed_with_spec(ctx_tgt_ref.get(), spec_ref.get(), ref_seq, 0, { (uint32_t) P, (uint32_t) (P + M) }, true, l_ref);

                    feed_with_spec(ctx_tgt_ced.get(), spec_ced.get(), base_toks, 0, { 180 }, false, l_ced);
                    const uint32_t win = llama_dsv4_swa_rollback_window(ctx_tgt_ced.get());
                    const int32_t idx0 = std::max<int32_t>(0, P - (int32_t) win);
                    common_batch rb(ctx_tgt_ced.get(), P - idx0);
                    for (int32_t k = idx0; k < P; ++k) {
                        rb.add(base_toks[k], (llama_pos) k, 0, false);
                    }
                    GGML_ASSERT(llama_dsv4_swa_rollback_replay(ctx_tgt_ced.get(), 0, (llama_pos) (P - 1), rb.get()) == 0);
                    GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx_dft_ced.get()), 0, -1, -1));

                    std::vector<llama_token> suf(alt_toks.begin(), alt_toks.begin() + M);
                    feed_with_spec(ctx_tgt_ced.get(), spec_ced.get(), suf, (llama_pos) P, { (uint32_t) M }, true, l_ced);
                    GGML_ASSERT(llama_memory_seq_pos_max(llama_get_memory(ctx_dft_ced.get()), 0) == P + M - 1);

                    assert_vec_close(l_ref.data(), l_ced.data(), n_vocab, tol, dev_feat ? "15d dev tgt" : "15d host tgt");
                    auto d_ref = probe_dft_logits(ctx_dft_ref.get(), P + M, suf.back());
                    auto d_ced = probe_dft_logits(ctx_dft_ced.get(), P + M, suf.back());
                    assert_vec_close(d_ref.data(), d_ced.data(), n_vocab, tol, dev_feat ? "15d dev dft" : "15d host dft");
                }
            }
            set_env_str("LLAMA_DFLASH_DEV", nullptr);
        }

        printf("[PASS] Scenario 15: Exact SWA rollback (past-window even/odd, multi-chunk, mixed MTMD, DSpark recovery)\n");
    }

    // 16. Several sequences decoding in one batch (server -np > 1), before and after their streams are swapped
    //     (llama_memory_seq_stream_swap), against each sequence alone
    //     with workspace switching (prompts reserve graphs of one sequence) and ubatch_auto, like the server
    set_env_str("LLAMA_DECODE_WORKSPACE", "6");
    for (uint32_t n_rs : { 0u, 4u }) {
        const uint32_t n_seq = 3;
        const uint32_t n_prompt[n_seq] = { 150, 97, 120 };
        std::vector<std::vector<llama_token>> prompts;
        std::vector<llama_context_ptr> ctx_one;
        auto ctx_np = make_ctx(model.get(), true, 32, 256, n_seq, n_rs, true);
        llama_memory_t mem = llama_get_memory(ctx_np.get());
        for (uint32_t s = 0; s < n_seq; ++s) {
            prompts.push_back(make_tokens(n_prompt[s], n_vocab, 1500 + s));
            ctx_one.push_back(make_ctx(model.get(), true, 32, 256, 1, n_rs, true));
            std::vector<float> l_one, l_np;
            feed_tokens_split(ctx_one[s].get(), prompts[s], 0, 0, { n_prompt[s] }, true, l_one, n_vocab);
            feed_tokens_split(ctx_np.get(), prompts[s], 0, (llama_seq_id) s, { 64, n_prompt[s] }, true, l_np, n_vocab);
            assert_vec_close(l_one.data(), l_np.data(), n_vocab, tol, "16 prompt");
        }
        std::vector<llama_pos> pos(n_prompt, n_prompt + n_seq);

        uint32_t step = 0;
        auto run_step = [&](const std::vector<llama_seq_id> & seqs, uint32_t n_tok, const char * tag) {
            common_batch batch(ctx_np.get());
            for (llama_seq_id s : seqs) {
                for (uint32_t i = 0; i < n_tok; ++i) {
                    batch.add((llama_token) ((step*7 + i*3 + s*5 + 1) % n_vocab), pos[s] + (llama_pos) i, s, true);
                }
            }
            GGML_ASSERT(llama_process(ctx_np.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
            int32_t idx = 0;
            for (llama_seq_id s : seqs) {
                common_batch b1(ctx_one[s].get());
                for (uint32_t i = 0; i < n_tok; ++i) {
                    b1.add((llama_token) ((step*7 + i*3 + s*5 + 1) % n_vocab), pos[s] + (llama_pos) i, 0, true);
                }
                GGML_ASSERT(llama_process(ctx_one[s].get(), LLAMA_PROCESS_TYPE_DECODE, b1.get()) == 0);
                for (uint32_t i = 0; i < n_tok; ++i) {
                    char lbl[128];
                    snprintf(lbl, sizeof(lbl), "16 rs=%u %s step %u seq %d token %u", n_rs, tag, step, s, i);
                    assert_vec_close(llama_get_logits_ith(ctx_one[s].get(), (int32_t) i),
                                     llama_get_logits_ith(ctx_np.get(), idx++), n_vocab, tol, lbl);
                }
                pos[s] += (llama_pos) n_tok;
            }
            ++step;
        };

        for (uint32_t k = 0; k < 3; ++k) {
            run_step({ 0, 2 }, k == 1 ? 1 : 3, "streams 0,2");
        }
        llama_synchronize(ctx_np.get()); // the swap moves the KV through host memory
        llama_memory_seq_stream_swap(mem, 2, 1);
        GGML_ASSERT(llama_memory_seq_stream(mem, 2) == 1 && llama_memory_seq_stream(mem, 1) == 2);
        if (n_rs > 0) {
            pos[2] -= 2;
            GGML_ASSERT(llama_memory_seq_rm(mem, 2, pos[2], -1));
            GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx_one[2].get()), 0, pos[2], -1));
        }
        for (uint32_t k = 0; k < 3; ++k) {
            run_step({ 0, 2 }, k == 1 ? 3 : 1, "swapped");
        }
        run_step({ 1 }, 2, "moved idle");
        llama_synchronize(ctx_np.get()); // the swap moves the KV through host memory
        llama_memory_seq_stream_swap(mem, 1, 2);
        run_step({ 0, 1, 2 }, 2, "all");
        printf("[PASS] Scenario 16: %u sequences decoding together, stream swaps (n_rs_seq %u)\n", n_seq, n_rs);
    }

    // 17. Prompts of several sequences prefilling together (server -np > 1 starting several prompts at once)
    set_env_str("LLAMA_DECODE_WORKSPACE", "6");
    for (const bool equal : { true, false }) {
        const uint32_t n_seq = 3;
        const uint32_t n_prompt[n_seq] = { 210, equal ? 210u : 64u, equal ? 210u : 151u };
        const uint32_t n_batch = 96;
        auto ctx_np = make_ctx(model.get(), true, 48, n_batch, n_seq, 4, true);
        std::vector<llama_context_ptr> ctx_one;
        std::vector<std::vector<llama_token>> prompts;
        for (uint32_t s = 0; s < n_seq; ++s) {
            prompts.push_back(make_tokens(n_prompt[s], n_vocab, 1600 + s));
            ctx_one.push_back(make_ctx(model.get(), true, 48, n_batch, 1, 4, true));
            std::vector<float> l_one;
            std::vector<uint32_t> ends;
            for (uint32_t e = n_batch; e < n_prompt[s]; e += n_batch) {
                ends.push_back(e);
            }
            ends.push_back(n_prompt[s]);
            feed_tokens_split(ctx_one[s].get(), prompts[s], 0, 0, ends, true, l_one, n_vocab);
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
            GGML_ASSERT(llama_process(ctx_np.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
            for (llama_seq_id s : left) {
                if (done[s] == n_prompt[s]) {
                    char lbl[96];
                    snprintf(lbl, sizeof(lbl), "17 %s prompt seq %d", equal ? "equal" : "unequal", s);
                    assert_vec_close(llama_get_logits_ith(ctx_one[s].get(), -1), llama_get_logits_ith(ctx_np.get(), out_idx[s]), n_vocab, tol, lbl);
                }
            }
        }
        llama_synchronize(ctx_np.get()); // the swap moves the KV through host memory
        llama_memory_seq_stream_swap(llama_get_memory(ctx_np.get()), 1, 2);
        for (uint32_t step = 0; step < 4; ++step) {
            common_batch batch(ctx_np.get());
            for (uint32_t s = 0; s < n_seq; ++s) {
                batch.add((llama_token) ((step*11 + s*3 + 2) % n_vocab), (llama_pos) (n_prompt[s] + step), (llama_seq_id) s, true);
            }
            GGML_ASSERT(llama_process(ctx_np.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
            for (uint32_t s = 0; s < n_seq; ++s) {
                common_batch b1(ctx_one[s].get());
                b1.add((llama_token) ((step*11 + s*3 + 2) % n_vocab), (llama_pos) (n_prompt[s] + step), 0, true);
                GGML_ASSERT(llama_process(ctx_one[s].get(), LLAMA_PROCESS_TYPE_DECODE, b1.get()) == 0);
                char lbl[96];
                snprintf(lbl, sizeof(lbl), "17 %s decode step %u seq %u", equal ? "equal" : "unequal", step, s);
                assert_vec_close(llama_get_logits_ith(ctx_one[s].get(), 0), llama_get_logits_ith(ctx_np.get(), (int32_t) s), n_vocab, tol, lbl);
            }
        }
        printf("[PASS] Scenario 17: %u %s prompts prefilling together, then batched decode\n", n_seq, equal ? "equal" : "unequal");
    }

    // 18. Padded group prefill + merged CED decoder flushes vs unpadded and vs each sequence alone
    set_env_str("LLAMA_DECODE_WORKSPACE", "6");
    {
        struct case_t { const char * name; std::vector<uint32_t> lens; };
        const std::vector<case_t> cases = {
            { "short", { 30, 80 } },
            { "long",  { 60, 180, 110 } },
            { "four",  { 20, 70, 45, 130 } },
        };
        for (const auto & [name, lens] : cases) {
          for (const uint32_t n_ub : { 1024u, 96u }) {
            for (const bool padded : { true, false }) {
                set_env_str("LLAMA_DSV4_PAD",       padded ? "1" : "0");
                set_env_str("LLAMA_DSV4_CED_MERGE", padded ? "1" : "0");
                const uint32_t n_seq   = (uint32_t) lens.size();
                const uint32_t n_batch = n_ub == 1024u ? 1024u : 2*n_ub;
                const uint32_t n_rs    = 4;
                pass_counter pc_np;
                auto ctx_np = make_ctx(model.get(), true, n_ub, n_batch, n_seq, n_rs, false, GGML_TYPE_F16, false, true, count_passes, &pc_np);
                std::vector<llama_context_ptr> ctx_one;
                std::vector<std::vector<llama_token>> prompts;
                std::vector<std::vector<float>> l_one(n_seq);
                uint32_t n_max = 0;
                int enc_longest = 0;
                for (uint32_t s = 0; s < n_seq; ++s) {
                    prompts.push_back(make_tokens(lens[s], n_vocab, 1700 + s));
                    pass_counter pc_one;
                    ctx_one.push_back(make_ctx(model.get(), true, n_ub, n_batch, 1, n_rs, false, GGML_TYPE_F16, false, true, count_passes, &pc_one));
                    std::vector<uint32_t> ends;
                    for (uint32_t e = n_batch; e < lens[s]; e += n_batch) {
                        ends.push_back(e);
                    }
                    ends.push_back(lens[s]);
                    feed_tokens_split(ctx_one[s].get(), prompts[s], 0, 0, ends, true, l_one[s], n_vocab);
                    if (lens[s] >= n_max) {
                        n_max = lens[s];
                        enc_longest = pc_one.enc;
                    }
                }

                std::vector<uint32_t> done(n_seq, 0);
                std::vector<int32_t>  out_idx(n_seq, -1);
                int n_batches = 0;
                while (true) {
                    std::vector<llama_seq_id> left;
                    for (uint32_t s = 0; s < n_seq; ++s) {
                        if (done[s] < lens[s]) {
                            left.push_back((llama_seq_id) s);
                        }
                    }
                    if (left.empty()) {
                        break;
                    }
                    common_batch batch(ctx_np.get());
                    const uint32_t share = n_batch/(uint32_t) left.size();
                    for (llama_seq_id s : left) {
                        const uint32_t end = std::min(lens[s], done[s] + share);
                        for (uint32_t i = done[s]; i < end; ++i) {
                            const bool out = i + 1 == lens[s];
                            if (out) {
                                out_idx[s] = batch.size();
                            }
                            batch.add(prompts[s][i], (llama_pos) i, s, out);
                        }
                        done[s] = end;
                    }
                    GGML_ASSERT(llama_process(ctx_np.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
                    ++n_batches;
                    for (llama_seq_id s : left) {
                        if (done[s] == lens[s]) {
                            char lbl[96];
                            snprintf(lbl, sizeof(lbl), "18 %s ub=%u prompt seq %d", name, n_ub, s);
                            assert_vec_close(l_one[s].data(), llama_get_logits_ith(ctx_np.get(), out_idx[s]), n_vocab, tol, lbl);
                        }
                    }
                }
                const int enc_group = pc_np.enc;
                const int dec_group = pc_np.dec;
                if (n_batches == 1 && padded && n_seq * n_max <= n_ub) {
                    GGML_ASSERT(enc_group == enc_longest);
                }

                auto ctx_rt = make_ctx(model.get(), true, n_ub, n_batch, n_seq, n_rs, false);
                for (uint32_t s = 0; s < n_seq; ++s) {
                    const size_t sz = llama_state_seq_get_size(ctx_np.get(), (llama_seq_id) s);
                    std::vector<uint8_t> buf(sz);
                    GGML_ASSERT(llama_state_seq_get_data(ctx_np.get(), buf.data(), buf.size(), (llama_seq_id) s) == sz);
                    GGML_ASSERT(llama_state_seq_set_data(ctx_rt.get(), buf.data(), buf.size(), (llama_seq_id) s) == sz);
                }

                // a single sequence state restores under another stream count: 1 stream -> n_seq streams and back
                auto ctx_x = make_ctx(model.get(), true, n_ub, n_batch, n_seq, n_rs, false);
                std::vector<decltype(ctx_x)> ctx_y;
                for (uint32_t s = 0; s < n_seq; ++s) {
                    {
                        const size_t sz = llama_state_seq_get_size(ctx_one[s].get(), 0);
                        std::vector<uint8_t> buf(sz);
                        GGML_ASSERT(llama_state_seq_get_data(ctx_one[s].get(), buf.data(), buf.size(), 0) == sz);
                        GGML_ASSERT(llama_state_seq_set_data(ctx_x.get(), buf.data(), buf.size(), (llama_seq_id) s) == sz);
                    }
                    ctx_y.push_back(make_ctx(model.get(), true, n_ub, n_batch, 1, n_rs, false));
                    const size_t sz = llama_state_seq_get_size(ctx_np.get(), (llama_seq_id) s);
                    std::vector<uint8_t> buf(sz);
                    GGML_ASSERT(llama_state_seq_get_data(ctx_np.get(), buf.data(), buf.size(), (llama_seq_id) s) == sz);
                    GGML_ASSERT(llama_state_seq_set_data(ctx_y[s].get(), buf.data(), buf.size(), 0) == sz);
                }

                for (uint32_t step = 0; step < 3; ++step) {
                    for (llama_context * c : { ctx_np.get(), ctx_rt.get(), ctx_x.get() }) {
                        common_batch batch(c);
                        for (uint32_t s = 0; s < n_seq; ++s) {
                            batch.add((llama_token) ((step*13 + s*5 + 3) % n_vocab), (llama_pos) (lens[s] + step), (llama_seq_id) s, true);
                        }
                        GGML_ASSERT(llama_process(c, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
                    }
                    for (uint32_t s = 0; s < n_seq; ++s) {
                        common_batch by(ctx_y[s].get());
                        by.add((llama_token) ((step*13 + s*5 + 3) % n_vocab), (llama_pos) (lens[s] + step), 0, true);
                        GGML_ASSERT(llama_process(ctx_y[s].get(), LLAMA_PROCESS_TYPE_DECODE, by.get()) == 0);
                    }
                    for (uint32_t s = 0; s < n_seq; ++s) {
                        common_batch b1(ctx_one[s].get());
                        b1.add((llama_token) ((step*13 + s*5 + 3) % n_vocab), (llama_pos) (lens[s] + step), 0, true);
                        GGML_ASSERT(llama_process(ctx_one[s].get(), LLAMA_PROCESS_TYPE_DECODE, b1.get()) == 0);
                        char lbl[96];
                        snprintf(lbl, sizeof(lbl), "18 %s ub=%u decode step %u seq %u", name, n_ub, step, s);
                        assert_vec_close(llama_get_logits_ith(ctx_one[s].get(), 0), llama_get_logits_ith(ctx_np.get(), (int32_t) s), n_vocab, tol, lbl);
                        snprintf(lbl, sizeof(lbl), "18 %s ub=%u round trip step %u seq %u", name, n_ub, step, s);
                        assert_vec_close(llama_get_logits_ith(ctx_one[s].get(), 0), llama_get_logits_ith(ctx_rt.get(), (int32_t) s), n_vocab, tol, lbl);
                        snprintf(lbl, sizeof(lbl), "18 %s ub=%u 1->n streams step %u seq %u", name, n_ub, step, s);
                        assert_vec_close(llama_get_logits_ith(ctx_one[s].get(), 0), llama_get_logits_ith(ctx_x.get(), (int32_t) s), n_vocab, tol, lbl);
                        snprintf(lbl, sizeof(lbl), "18 %s ub=%u n->1 streams step %u seq %u", name, n_ub, step, s);
                        assert_vec_close(llama_get_logits_ith(ctx_one[s].get(), 0), llama_get_logits_ith(ctx_y[s].get(), 0), n_vocab, tol, lbl);
                    }
                }
                printf("[PASS] Scenario 18: %s prompts %s ub %u (%d batches, %d enc + %d dec)\n",
                        name, padded ? "padded+merged" : "unpadded", n_ub, n_batches, enc_group, dec_group);
            }
          }
        }
    }

    // 19. Exact SWA rollback replay after seq_stream_swap (tests seq_map in init_enc_replay & clear_compressed)
    {
        set_env_str("LLAMA_DSV41_SWA_ROLLBACK", "1");
        set_env_str("LLAMA_DECODE_WORKSPACE", "6");
        const uint32_t n_seq = 2;
        const int32_t P = 90;
        const int32_t E = 160;
        const int32_t M = 18;
        auto base0 = make_tokens(E, n_vocab, 1900);
        auto base1 = make_tokens(110, n_vocab, 1901);
        auto suf0  = make_tokens(M, n_vocab, 1902);

        auto ctx_ref = make_ctx(model.get(), true, 32, 256, 1, 4, true);
        std::vector<float> l_ref;
        {
            std::vector<llama_token> ref_seq(base0.begin(), base0.begin() + P);
            ref_seq.insert(ref_seq.end(), suf0.begin(), suf0.end());
            feed_tokens_split(ctx_ref.get(), ref_seq, 0, 0, { (uint32_t) P, (uint32_t) (P + M) }, true, l_ref, n_vocab);
        }

        auto ctx_np = make_ctx(model.get(), true, 32, 256, n_seq, 4, true);
        llama_memory_t mem = llama_get_memory(ctx_np.get());
        std::vector<float> l_tmp;
        feed_tokens_split(ctx_np.get(), base0, 0, 0, { (uint32_t) E }, true, l_tmp, n_vocab);
        feed_tokens_split(ctx_np.get(), base1, 0, 1, { 110u }, true, l_tmp, n_vocab);

        // Swap seq 0 -> physical stream 1, seq 1 -> physical stream 0, then SWA rollback seq 0 to pos P - 1
        llama_synchronize(ctx_np.get()); // the swap moves the KV through host memory
        llama_memory_seq_stream_swap(mem, 0, 1);
        GGML_ASSERT(llama_memory_seq_stream(mem, 0) == 1 && llama_memory_seq_stream(mem, 1) == 0);

        const uint32_t win = llama_dsv4_swa_rollback_window(ctx_np.get());
        const int32_t idx0 = std::max<int32_t>(0, P - (int32_t) win);
        common_batch rb(ctx_np.get(), P - idx0);
        for (int32_t k = idx0; k < P; ++k) {
            rb.add(base0[k], (llama_pos) k, 0, false);
        }
        GGML_ASSERT(llama_dsv4_swa_rollback_replay(ctx_np.get(), 0, (llama_pos) (P - 1), rb.get()) == 0);

        std::vector<float> l_np;
        feed_tokens_split(ctx_np.get(), suf0, (llama_pos) P, 0, { (uint32_t) M }, true, l_np, n_vocab);
        assert_vec_close(l_ref.data(), l_np.data(), n_vocab, tol, "19 SWA rollback after stream swap");

        // Verify seq 1 (on physical stream 0) is completely intact
        auto ctx_ref1 = make_ctx(model.get(), true, 32, 256, 1, 4, true);
        std::vector<float> l_ref1;
        feed_tokens_split(ctx_ref1.get(), base1, 0, 0, { 110u }, true, l_ref1, n_vocab);
        common_batch b1_ref(ctx_ref1.get()), b1_np(ctx_np.get());
        b1_ref.add(42, 110, 0, true);
        b1_np .add(42, 110, 1, true);
        GGML_ASSERT(llama_process(ctx_ref1.get(), LLAMA_PROCESS_TYPE_DECODE, b1_ref.get()) == 0);
        GGML_ASSERT(llama_process(ctx_np.get(),   LLAMA_PROCESS_TYPE_DECODE, b1_np.get())  == 0);
        assert_vec_close(llama_get_logits_ith(ctx_ref1.get(), 0), llama_get_logits_ith(ctx_np.get(), 0), n_vocab, tol, "19 sibling seq intact");
        printf("[PASS] Scenario 19: Exact SWA rollback replay after seq_stream_swap\n");
    }

    // 20. Full-context state save/load (seq_id < 0) after seq_stream_swap
    {
        set_env_str("LLAMA_DECODE_WORKSPACE", "6");
        const uint32_t n_seq = 2;
        auto p0 = make_tokens(95, n_vocab, 2000);
        auto p1 = make_tokens(123, n_vocab, 2001);
        auto ctx_a = make_ctx(model.get(), true, 32, 256, n_seq, 4, true);
        std::vector<float> tmp;
        feed_tokens_split(ctx_a.get(), p0, 0, 0, { 95u }, true, tmp, n_vocab);
        feed_tokens_split(ctx_a.get(), p1, 0, 1, { 123u }, true, tmp, n_vocab);
        llama_synchronize(ctx_a.get()); // the swap moves the KV through host memory
        llama_memory_seq_stream_swap(llama_get_memory(ctx_a.get()), 0, 1);

        const size_t full_sz = llama_state_get_size(ctx_a.get());
        std::vector<uint8_t> full_buf(full_sz);
        GGML_ASSERT(llama_state_get_data(ctx_a.get(), full_buf.data(), full_buf.size()) == full_sz);

        auto ctx_b = make_ctx(model.get(), true, 32, 256, n_seq, 4, true);
        GGML_ASSERT(llama_state_set_data(ctx_b.get(), full_buf.data(), full_buf.size()) == full_sz);

        for (uint32_t step = 0; step < 3; ++step) {
            common_batch ba(ctx_a.get()), bb(ctx_b.get());
            ba.add((llama_token) ((step*9 + 7) % n_vocab), 95 + (llama_pos) step, 0, true);
            ba.add((llama_token) ((step*9 + 8) % n_vocab), 123 + (llama_pos) step, 1, true);
            bb.add((llama_token) ((step*9 + 7) % n_vocab), 95 + (llama_pos) step, 0, true);
            bb.add((llama_token) ((step*9 + 8) % n_vocab), 123 + (llama_pos) step, 1, true);
            GGML_ASSERT(llama_process(ctx_a.get(), LLAMA_PROCESS_TYPE_DECODE, ba.get()) == 0);
            GGML_ASSERT(llama_process(ctx_b.get(), LLAMA_PROCESS_TYPE_DECODE, bb.get()) == 0);
            assert_vec_close(llama_get_logits_ith(ctx_a.get(), 0), llama_get_logits_ith(ctx_b.get(), 0), n_vocab, tol, "20 full state seq 0");
            assert_vec_close(llama_get_logits_ith(ctx_a.get(), 1), llama_get_logits_ith(ctx_b.get(), 1), n_vocab, tol, "20 full state seq 1");
        }
        printf("[PASS] Scenario 20: Full-context state save/load after seq_stream_swap\n");
    }

    // 21. Padded group prefill + merged CED flush -> SWA rollback on one sequence -> batched decode together
    {
        set_env_str("LLAMA_DSV41_SWA_ROLLBACK", "1");
        set_env_str("LLAMA_DSV4_PAD", "1");
        set_env_str("LLAMA_DSV4_CED_MERGE", "1");
        set_env_str("LLAMA_DECODE_WORKSPACE", "6");

        const uint32_t L0 = 150, L1 = 90;
        const int32_t P0 = 80;
        const int32_t M0 = 20;
        auto p0  = make_tokens(L0, n_vocab, 2100);
        auto p1  = make_tokens(L1, n_vocab, 2101);
        auto suf = make_tokens(M0, n_vocab, 2102);

        auto ctx_one0 = make_ctx(model.get(), true, 48, 256, 1, 4, true);
        auto ctx_one1 = make_ctx(model.get(), true, 48, 256, 1, 4, true);
        std::vector<float> l_tmp;
        {
            std::vector<llama_token> r0(p0.begin(), p0.begin() + P0);
            r0.insert(r0.end(), suf.begin(), suf.end());
            feed_tokens_split(ctx_one0.get(), r0, 0, 0, { (uint32_t) P0, (uint32_t) (P0 + M0) }, true, l_tmp, n_vocab);
            feed_tokens_split(ctx_one1.get(), p1, 0, 0, { L1 }, true, l_tmp, n_vocab);
        }

        auto ctx_np = make_ctx(model.get(), true, 48, 256, 2, 4, true);
        {
            common_batch b(ctx_np.get());
            for (uint32_t i = 0; i < L0; ++i) {
                b.add(p0[i], (llama_pos) i, 0, i + 1 == L0);
            }
            for (uint32_t i = 0; i < L1; ++i) {
                b.add(p1[i], (llama_pos) i, 1, i + 1 == L1);
            }
            GGML_ASSERT(llama_process(ctx_np.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
        }

        // SWA rollback seq 0 to P0 - 1, append suf, then batched decode both seqs
        const uint32_t win = llama_dsv4_swa_rollback_window(ctx_np.get());
        const int32_t idx0 = std::max<int32_t>(0, P0 - (int32_t) win);
        common_batch rb(ctx_np.get(), P0 - idx0);
        for (int32_t k = idx0; k < P0; ++k) {
            rb.add(p0[k], (llama_pos) k, 0, false);
        }
        GGML_ASSERT(llama_dsv4_swa_rollback_replay(ctx_np.get(), 0, (llama_pos) (P0 - 1), rb.get()) == 0);
        feed_tokens_split(ctx_np.get(), suf, (llama_pos) P0, 0, { (uint32_t) M0 }, true, l_tmp, n_vocab);

        for (uint32_t step = 0; step < 3; ++step) {
            common_batch b_np(ctx_np.get()), b0(ctx_one0.get()), b1(ctx_one1.get());
            const llama_token t0 = (llama_token) ((step*17 + 1) % n_vocab);
            const llama_token t1 = (llama_token) ((step*17 + 2) % n_vocab);
            b_np.add(t0, P0 + M0 + (llama_pos) step, 0, true);
            b_np.add(t1, (llama_pos) (L1 + step),     1, true);
            b0.add(t0, P0 + M0 + (llama_pos) step, 0, true);
            b1.add(t1, (llama_pos) (L1 + step),     0, true);
            GGML_ASSERT(llama_process(ctx_np.get(),   LLAMA_PROCESS_TYPE_DECODE, b_np.get()) == 0);
            GGML_ASSERT(llama_process(ctx_one0.get(), LLAMA_PROCESS_TYPE_DECODE, b0.get())   == 0);
            GGML_ASSERT(llama_process(ctx_one1.get(), LLAMA_PROCESS_TYPE_DECODE, b1.get())   == 0);
            assert_vec_close(llama_get_logits_ith(ctx_one0.get(), 0), llama_get_logits_ith(ctx_np.get(), 0), n_vocab, tol, "21 seq 0 after SWA rollback");
            assert_vec_close(llama_get_logits_ith(ctx_one1.get(), 0), llama_get_logits_ith(ctx_np.get(), 1), n_vocab, tol, "21 seq 1 batched decode");
        }
        printf("[PASS] Scenario 21: Padded group prefill + merged CED -> SWA rollback -> batched decode\n");
    }

    // 22. Multi-sequence multi-token sparse gather decode (DSpark-style nt = K*4 > n_stream) + asymmetric seq_rm + stream swap
    {
        set_env_str("LLAMA_DSV4_PAD", "1");
        set_env_str("LLAMA_DSV4_CED_MERGE", "1");
        set_env_str("LLAMA_DECODE_WORKSPACE", "6");

        const int32_t K = 4;
        const uint32_t L[4] = { 120, 128, 136, 144 };
        std::vector<std::vector<llama_token>> prompts(K);
        std::vector<llama_context_ptr> ref_ctxs;
        std::vector<float> l_tmp;
        for (int s = 0; s < K; ++s) {
            prompts[s] = make_tokens(L[s], n_vocab, 2200 + s);
            auto ctx_r = make_ctx(model.get(), true, 48, 256, 1, 4, true);
            feed_tokens_split(ctx_r.get(), prompts[s], 0, 0, { L[s] }, true, l_tmp, n_vocab);
            ref_ctxs.push_back(std::move(ctx_r));
        }

        auto ctx_np = make_ctx(model.get(), true, 48, 1024, K, 4, true);
        {
            common_batch b(ctx_np.get());
            for (int s = 0; s < K; ++s) {
                for (uint32_t i = 0; i < L[s]; ++i) {
                    b.add(prompts[s][i], (llama_pos) i, s, i + 1 == L[s]);
                }
            }
            GGML_ASSERT(llama_process(ctx_np.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
        }

        // Swap streams so seqs are permuted before batched multi-token decode
        llama_memory_t mem_np = llama_get_memory(ctx_np.get());
        llama_synchronize(ctx_np.get()); // the swap moves the KV through host memory
        llama_memory_seq_stream_swap(mem_np, 0, 3);
        llama_memory_seq_stream_swap(mem_np, 1, 2);

        // 2 rounds of K*4 multi-token batched decode (nt = 16, n_stream = 4 -> gather=true, fused_idx=true)
        // with asymmetric draft acceptance + seq_rm after round 0
        std::vector<llama_pos> pos(K);
        for (int s = 0; s < K; ++s) {
            pos[s] = (llama_pos) L[s];
        }
        const int32_t keep[4] = { 2, 4, 1, 3 };
        for (int round = 0; round < 2; ++round) {
            common_batch b_np(ctx_np.get());
            std::vector<common_batch> b_refs;
            for (int s = 0; s < K; ++s) {
                b_refs.emplace_back(ref_ctxs[s].get());
            }
            for (int s = 0; s < K; ++s) {
                for (int32_t t = 0; t < 4; ++t) {
                    const llama_token tok = (llama_token) ((round * 100 + s * 17 + t * 5 + 3) % n_vocab);
                    b_np.add(tok, pos[s] + t, s, true);
                    b_refs[s].add(tok, pos[s] + t, 0, true);
                }
            }
            GGML_ASSERT(llama_process(ctx_np.get(), LLAMA_PROCESS_TYPE_DECODE, b_np.get()) == 0);
            for (int s = 0; s < K; ++s) {
                GGML_ASSERT(llama_process(ref_ctxs[s].get(), LLAMA_PROCESS_TYPE_DECODE, b_refs[s].get()) == 0);
                for (int32_t t = 0; t < 4; ++t) {
                    const int32_t idx_np = s * 4 + t;
                    char label[64];
                    snprintf(label, sizeof(label), "22 round %d seq %d tok %d", round, s, t);
                    assert_vec_close(llama_get_logits_ith(ref_ctxs[s].get(), t), llama_get_logits_ith(ctx_np.get(), idx_np), n_vocab, tol, label);
                }
            }
            if (round == 0) {
                for (int s = 0; s < K; ++s) {
                    const llama_pos p_rm = pos[s] + keep[s];
                    GGML_ASSERT(llama_memory_seq_rm(mem_np, s, p_rm, -1));
                    GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ref_ctxs[s].get()), 0, p_rm, -1));
                    pos[s] = p_rm;
                }
            } else {
                for (int s = 0; s < K; ++s) {
                    pos[s] += 4;
                }
            }
        }
        // Unequal-length decode step (e.g. [2, 1, 2, 2] all output=true) with LLAMA_DSV4_PAD=1
        {
            const int32_t n_step[4] = { 2, 1, 2, 2 };
            common_batch b_np(ctx_np.get());
            std::vector<common_batch> b_refs;
            for (int s = 0; s < K; ++s) {
                b_refs.emplace_back(ref_ctxs[s].get());
                for (int32_t t = 0; t < n_step[s]; ++t) {
                    const llama_token tok = (llama_token) ((300 + s * 13 + t * 7) % n_vocab);
                    b_np.add(tok, pos[s] + t, s, true);
                    b_refs[s].add(tok, pos[s] + t, 0, true);
                }
            }
            GGML_ASSERT(llama_process(ctx_np.get(), LLAMA_PROCESS_TYPE_DECODE, b_np.get()) == 0);
            int32_t out_off = 0;
            for (int s = 0; s < K; ++s) {
                GGML_ASSERT(llama_process(ref_ctxs[s].get(), LLAMA_PROCESS_TYPE_DECODE, b_refs[s].get()) == 0);
                for (int32_t t = 0; t < n_step[s]; ++t) {
                    char label[64];
                    snprintf(label, sizeof(label), "22 unequal decode seq %d tok %d", s, t);
                    assert_vec_close(llama_get_logits_ith(ref_ctxs[s].get(), t), llama_get_logits_ith(ctx_np.get(), out_off + t), n_vocab, tol, label);
                }
                out_off += n_step[s];
            }
        }
        printf("[PASS] Scenario 22: Multi-seq multi-token sparse gather decode + asymmetric seq_rm + stream swap\n");
    }

    // 23. The server flow of a slot that takes over another slot's chat (prod log, -np 8): seq 0 holds a chat that a
    //     short prompt replaces after an SWA rollback to its first tokens, while the chat moves to seq 1 through its
    //     state (saved from a 1-stream context) and continues with text + media rows, both prompts in shared batches,
    //     then decode together
    {
        set_env_str("LLAMA_DSV41_SWA_ROLLBACK", "1");
        set_env_str("LLAMA_DSV4_PAD", "1");
        set_env_str("LLAMA_DSV4_CED_MERGE", "1");
        set_env_str("LLAMA_DECODE_WORKSPACE", "6");

        const uint32_t L  = 170;  // the chat
        const int32_t  P0 = 8;    // seq 0 keeps the first tokens of the chat
        const uint32_t M0 = 37;   // and adds a short prompt
        const uint32_t T1 = 30, E1 = 40, U1 = 25; // the chat continues: text, media rows, text
        const uint32_t n_batch = 96;
        auto chat = make_tokens(L, n_vocab, 2300);
        auto suf0 = make_tokens(M0, n_vocab, 2301);
        auto txt1 = make_tokens(T1 + U1, n_vocab, 2302);
        auto emb1 = make_embd(E1, n_embd, 2303);
        const uint32_t n1 = T1 + E1 + U1;

        // the rows of the continuation: (is_embd, index)
        std::vector<std::pair<bool, uint32_t>> rows1;
        for (uint32_t i = 0; i < T1; ++i) rows1.push_back({ false, i });
        for (uint32_t i = 0; i < E1; ++i) rows1.push_back({ true,  i });
        for (uint32_t i = 0; i < U1; ++i) rows1.push_back({ false, T1 + i });

        const auto add_row1 = [&](llama_batch_ext * b, llama_seq_id s, uint32_t i, bool out) {
            const auto [is_emb, j] = rows1[i];
            const int32_t idx = is_emb ? llama_batch_ext_add_embd(b, s, { emb1.data() + (size_t) j * n_embd, 1, n_embd })
                                       : llama_batch_ext_add_token(b, s, txt1[j]);
            GGML_ASSERT(idx >= 0);
            const llama_pos p = (llama_pos) (L + i);
            const llama_pos pp[4] = { p, p, p, 0 };
            llama_batch_ext_set_pos(b, idx, pp);
            llama_batch_ext_set_output_logits(b, idx, out);
            return idx;
        };

        // references, each sequence alone
        auto ctx_c = make_ctx(model.get(), true, 48, n_batch, 1, 4, true); // the chat at -np 1
        std::vector<float> l_tmp;
        feed_tokens_split(ctx_c.get(), chat, 0, 0, { 96u, L }, true, l_tmp, n_vocab);
        const size_t sz_c = llama_state_seq_get_size(ctx_c.get(), 0);
        std::vector<uint8_t> st_c(sz_c);
        GGML_ASSERT(llama_state_seq_get_data(ctx_c.get(), st_c.data(), st_c.size(), 0) == sz_c);

        auto ref1 = make_ctx(model.get(), true, 48, n_batch, 1, 4, true);
        GGML_ASSERT(llama_state_seq_set_data(ref1.get(), st_c.data(), st_c.size(), 0) == sz_c);
        std::vector<float> l_ref1;
        for (uint32_t beg = 0; beg < n1; beg += n_batch/2) {
            const uint32_t end = std::min(n1, beg + n_batch/2);
            llama_batch_ext_ptr b(llama_batch_ext_init(ref1.get()));
            int32_t out = -1;
            for (uint32_t i = beg; i < end; ++i) {
                const int32_t idx = add_row1(b.get(), 0, i, i + 1 == n1);
                if (i + 1 == n1) out = idx;
            }
            GGML_ASSERT(llama_process(ref1.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
            if (out >= 0) {
                l_ref1.assign(llama_get_logits_ith(ref1.get(), out), llama_get_logits_ith(ref1.get(), out) + n_vocab);
            }
        }

        auto ref0 = make_ctx(model.get(), true, 48, n_batch, 1, 4, true);
        std::vector<float> l_ref0;
        {
            std::vector<llama_token> r0(chat.begin(), chat.begin() + P0);
            r0.insert(r0.end(), suf0.begin(), suf0.end());
            feed_tokens_split(ref0.get(), r0, 0, 0, { (uint32_t) P0, (uint32_t) (P0 + M0) }, true, l_ref0, n_vocab);
        }

        // the server: seq 0 holds the chat, seq 1 gets it from the 1-stream state
        auto ctx_np = make_ctx(model.get(), true, 48, n_batch, 3, 4, true);
        feed_tokens_split(ctx_np.get(), chat, 0, 0, { 96u, L }, true, l_tmp, n_vocab);
        GGML_ASSERT(llama_state_seq_set_data(ctx_np.get(), st_c.data(), st_c.size(), 1) == sz_c);

        const uint32_t win = llama_dsv4_swa_rollback_window(ctx_np.get());
        const int32_t idx0 = std::max<int32_t>(0, P0 - (int32_t) win);
        common_batch rb(ctx_np.get(), P0 - idx0);
        for (int32_t k = idx0; k < P0; ++k) {
            rb.add(chat[k], (llama_pos) k, 0, false);
        }
        GGML_ASSERT(llama_dsv4_swa_rollback_replay(ctx_np.get(), 0, (llama_pos) (P0 - 1), rb.get()) == 0);
        GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx_np.get()), 0, P0, -1));

        // the prompts together, an equal share of each batch
        uint32_t done0 = 0, done1 = 0;
        int32_t out0 = -1, out1 = -1;
        while (done0 < M0 || done1 < n1) {
            const uint32_t n_left = (done0 < M0) + (done1 < n1);
            const uint32_t share  = n_batch/n_left;
            llama_batch_ext_ptr b(llama_batch_ext_init(ctx_np.get()));
            int32_t o0 = -1, o1 = -1;
            for (uint32_t i = done0; i < std::min(M0, done0 + share); ++i) {
                const int32_t idx = llama_batch_ext_add_token(b.get(), 0, suf0[i]);
                const llama_pos p = (llama_pos) (P0 + i);
                const llama_pos pp[4] = { p, p, p, 0 };
                llama_batch_ext_set_pos(b.get(), idx, pp);
                llama_batch_ext_set_output_logits(b.get(), idx, i + 1 == M0);
                if (i + 1 == M0) o0 = idx;
            }
            done0 = std::min(M0, done0 + share);
            for (uint32_t i = done1; i < std::min(n1, done1 + share); ++i) {
                const int32_t idx = add_row1(b.get(), 1, i, i + 1 == n1);
                if (i + 1 == n1) o1 = idx;
            }
            done1 = std::min(n1, done1 + share);
            GGML_ASSERT(llama_process(ctx_np.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
            if (o0 >= 0) {
                out0 = o0;
                assert_vec_close(l_ref0.data(), llama_get_logits_ith(ctx_np.get(), o0), n_vocab, tol, "23 short prompt after SWA rollback");
            }
            if (o1 >= 0) {
                out1 = o1;
                assert_vec_close(l_ref1.data(), llama_get_logits_ith(ctx_np.get(), o1), n_vocab, tol, "23 restored chat + media");
            }
        }
        GGML_ASSERT(out0 >= 0 && out1 >= 0);

        // decode together, the chat with drafts of unequal lengths
        llama_pos pos0 = P0 + (llama_pos) M0, pos1 = (llama_pos) (L + n1);
        for (uint32_t step = 0; step < 4; ++step) {
            const uint32_t k1 = step % 2 ? 3 : 1;
            common_batch b_np(ctx_np.get()), b0(ref0.get()), b1(ref1.get());
            const llama_token t0 = (llama_token) ((step*19 + 5) % n_vocab);
            b_np.add(t0, pos0, 0, true);
            b0.add(t0, pos0, 0, true);
            for (uint32_t i = 0; i < k1; ++i) {
                const llama_token t1 = (llama_token) ((step*23 + i*7 + 9) % n_vocab);
                b_np.add(t1, pos1 + (llama_pos) i, 1, true);
                b1.add(t1, pos1 + (llama_pos) i, 0, true);
            }
            GGML_ASSERT(llama_process(ctx_np.get(), LLAMA_PROCESS_TYPE_DECODE, b_np.get()) == 0);
            GGML_ASSERT(llama_process(ref0.get(),   LLAMA_PROCESS_TYPE_DECODE, b0.get())   == 0);
            GGML_ASSERT(llama_process(ref1.get(),   LLAMA_PROCESS_TYPE_DECODE, b1.get())   == 0);
            char lbl[96];
            snprintf(lbl, sizeof(lbl), "23 decode step %u seq 0", step);
            assert_vec_close(llama_get_logits_ith(ref0.get(), 0), llama_get_logits_ith(ctx_np.get(), 0), n_vocab, tol, lbl);
            for (uint32_t i = 0; i < k1; ++i) {
                snprintf(lbl, sizeof(lbl), "23 decode step %u seq 1 token %u", step, i);
                assert_vec_close(llama_get_logits_ith(ref1.get(), (int32_t) i), llama_get_logits_ith(ctx_np.get(), (int32_t) (1 + i)), n_vocab, tol, lbl);
            }
            pos0 += 1;
            pos1 += (llama_pos) k1;
        }
        printf("[PASS] Scenario 23: chat moved by state to another seq + media, short prompt after SWA rollback, together\n");
    }

    // 24. Fused SWA replay + new prompt tokens in a single llama_decode (even/odd, 1-ubatch & multi-ubatch, Branch 1 & Branch 2)
    {
        set_env_str("LLAMA_DSV41_SWA_ROLLBACK", "1");
        auto toks = make_tokens(220, n_vocab, 2401);
        auto alt  = make_tokens(64,  n_vocab, 2402);

        for (uint32_t n_ub : { 32u, 256u }) {
            auto ctx_ref = make_ctx(model.get(), false, n_ub, 256);
            auto ctx_unf = make_ctx(model.get(), true,  n_ub, 256);
            auto ctx_fus = make_ctx(model.get(), true,  n_ub, 256);
            const uint32_t win = llama_dsv4_swa_rollback_window(ctx_fus.get());
            GGML_ASSERT(win > 0 && win < 140);

            for (int32_t P : { 140, 141 }) {
                for (int32_t M : { 1, 24 }) {
                    for (int mode = 0; mode < 2; ++mode) {
                        llama_memory_clear(llama_get_memory(ctx_ref.get()), true);
                        llama_memory_clear(llama_get_memory(ctx_unf.get()), true);
                        llama_memory_clear(llama_get_memory(ctx_fus.get()), true);

                        std::vector<float> l_ref, l_unf, l_fus;
                        std::vector<llama_token> ref_toks(toks.begin(), toks.begin() + P);
                        ref_toks.insert(ref_toks.end(), alt.begin(), alt.begin() + M);
                        feed_tokens_split(ctx_ref.get(), ref_toks, 0, 0, { (uint32_t) P, (uint32_t) (P + M) }, true, l_ref, n_vocab);

                        // Pre-populate full 220 tokens on both unfused and fused contexts
                        feed_tokens_split(ctx_unf.get(), toks, 0, 0, { 220 }, false, l_unf, n_vocab);
                        feed_tokens_split(ctx_fus.get(), toks, 0, 0, { 220 }, false, l_fus, n_vocab);

                        // Unfused reference
                        const int32_t idx0_u = P - (int32_t) win;
                        common_batch rb_u(ctx_unf.get(), P - idx0_u);
                        for (int32_t k = idx0_u; k < P; ++k) {
                            rb_u.add(toks[k], (llama_pos) k, 0, false);
                        }
                        GGML_ASSERT(llama_dsv4_swa_rollback_replay(ctx_unf.get(), 0, (llama_pos) (P - 1), rb_u.get()) == 0);
                        feed_tokens_split(ctx_unf.get(), std::vector<llama_token>(alt.begin(), alt.begin() + M), (llama_pos) P, 0, { (uint32_t) M }, true, l_unf, n_vocab);

                        // Fused: [replay_start..P-1 | P..P+M-1] in a single batch
                        llama_pos r_start = -1;
                        GGML_ASSERT(llama_dsv4_swa_rollback_prepare(ctx_fus.get(), 0, (llama_pos) (P - 1), &r_start) == 0);
                        GGML_ASSERT(r_start == (llama_pos) (P - (int32_t) win));
                        const int32_t n_rep = P - (int32_t) r_start;
                        common_batch b_f(ctx_fus.get(), n_rep + M);
                        for (int32_t k = (int32_t) r_start; k < P; ++k) {
                            b_f.add(toks[k], (llama_pos) k, 0, false);
                        }
                        for (int32_t j = 0; j < M; ++j) {
                            const bool out = (mode == 0) && (j + 1 == M);
                            b_f.add(alt[j], (llama_pos) (P + j), 0, out);
                        }
                        GGML_ASSERT(llama_process(ctx_fus.get(), LLAMA_PROCESS_TYPE_DECODE, b_f.get()) == 0);
                        if (mode == 0) {
                            assert_vec_close(l_ref.data(), llama_get_logits_ith(ctx_fus.get(), n_rep + M - 1), n_vocab, tol, "24 fused Branch2 vs fresh");
                            assert_vec_close(l_unf.data(), llama_get_logits_ith(ctx_fus.get(), n_rep + M - 1), n_vocab, tol, "24 fused Branch2 vs unfused");
                        } else {
                            // Branch 1 (no outputs) + explicit flush, then verify next decode step
                            GGML_ASSERT(llama_ced_flush_deferred(ctx_fus.get(), nullptr, 0) == 0);
                        }
                        for (int step = 0; step < 6; ++step) {
                            const llama_token tok_s = (llama_token) ((step * 17 + P + M + 3) % n_vocab);
                            const llama_pos   pos_s = (llama_pos) (P + M + step);
                            for (llama_context * c : { ctx_ref.get(), ctx_unf.get(), ctx_fus.get() }) {
                                common_batch bs(c);
                                bs.add(tok_s, pos_s, 0, true);
                                GGML_ASSERT(llama_process(c, LLAMA_PROCESS_TYPE_DECODE, bs.get()) == 0);
                            }
                            assert_vec_close(llama_get_logits_ith(ctx_ref.get(), 0), llama_get_logits_ith(ctx_fus.get(), 0), n_vocab, tol, "24 fused decode vs fresh");
                            assert_vec_close(llama_get_logits_ith(ctx_unf.get(), 0), llama_get_logits_ith(ctx_fus.get(), 0), n_vocab, tol, "24 fused decode vs unfused");
                        }
                    }
                }
            }
        }
        printf("[PASS] Scenario 24: Fused SWA replay + new prompt tokens (even/odd, 1-ub & multi-ub, Branch 1/2)\n");
    }

    // 25. Fused SWA replay across Engram PLE + mixed MTMD (is_embd) boundary
    {
        set_env_str("LLAMA_DSV41_SWA_ROLLBACK", "1");
        auto toks = make_tokens(200, n_vocab, 2501);
        auto alt  = make_tokens(30,  n_vocab, 2502);
        auto embd = make_embd(200, n_embd, 2503);
        auto embd_new = make_embd(10, n_embd, 2504);

        auto ctx_ref = make_ctx(model.get(), false, 128, 256);
        auto ctx_fus = make_ctx(model.get(), true,  64,  256);
        const int32_t P = 130; // boundary at pos 129; embd inside replay [115..129] and right at new [130..136)

        auto add_orig = [&](llama_batch_ext * batch, int32_t beg, int32_t end) {
            for (int32_t i = beg; i < end; ++i) {
                const bool is_emb = (i >= 115 && i < 130);
                const int32_t idx = is_emb
                    ? llama_batch_ext_add_embd(batch, 0, { embd.data() + (size_t) i * n_embd, 1, n_embd })
                    : llama_batch_ext_add_token(batch, 0, toks[i]);
                GGML_ASSERT(idx >= 0);
                const llama_pos p[4] = { (llama_pos) i, (llama_pos) i, (llama_pos) i, 0 };
                llama_batch_ext_set_pos(batch, idx, p);
                llama_batch_ext_set_output_logits(batch, idx, false);
            }
        };
        auto add_suf = [&](llama_batch_ext * batch, int32_t beg, int32_t end, int32_t out_i) {
            for (int32_t j = beg; j < end; ++j) {
                const bool is_emb = (j < 6);
                const int32_t idx = is_emb
                    ? llama_batch_ext_add_embd(batch, 0, { embd_new.data() + (size_t) j * n_embd, 1, n_embd })
                    : llama_batch_ext_add_token(batch, 0, alt[j]);
                GGML_ASSERT(idx >= 0);
                const llama_pos p[4] = { (llama_pos) (P + j), (llama_pos) (P + j), (llama_pos) (P + j), 0 };
                llama_batch_ext_set_pos(batch, idx, p);
                llama_batch_ext_set_output_logits(batch, idx, j == out_i);
            }
        };

        {
            llama_batch_ext_ptr b(llama_batch_ext_init(ctx_ref.get()));
            add_orig(b.get(), 0, P);
            GGML_ASSERT(llama_process(ctx_ref.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
            llama_batch_ext_ptr b2(llama_batch_ext_init(ctx_ref.get()));
            add_suf(b2.get(), 0, 20, 19);
            GGML_ASSERT(llama_process(ctx_ref.get(), LLAMA_PROCESS_TYPE_DECODE, b2.get()) == 0);
        }
        std::vector<float> l_ref(llama_get_logits_ith(ctx_ref.get(), 19), llama_get_logits_ith(ctx_ref.get(), 19) + n_vocab);

        int32_t out_idx = -1;
        {
            llama_batch_ext_ptr b(llama_batch_ext_init(ctx_fus.get()));
            add_orig(b.get(), 0, 190);
            GGML_ASSERT(llama_process(ctx_fus.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);

            llama_pos r_start = -1;
            GGML_ASSERT(llama_dsv4_swa_rollback_prepare(ctx_fus.get(), 0, (llama_pos) (P - 1), &r_start) == 0);
            const int32_t n_tot = (P - (int32_t) r_start) + 20;
            llama_batch_ext_ptr bf(llama_batch_ext_init_max(ctx_fus.get(), (size_t) n_tot));
            add_orig(bf.get(), (int32_t) r_start, P);
            add_suf(bf.get(), 0, 20, 19);
            out_idx = n_tot - 1;
            GGML_ASSERT(llama_process(ctx_fus.get(), LLAMA_PROCESS_TYPE_DECODE, bf.get()) == 0);
        }
        assert_vec_close(l_ref.data(), llama_get_logits_ith(ctx_fus.get(), out_idx), n_vocab, tol, "25 fused mixed MTMD boundary");
        check_decode_steps(ctx_ref.get(), ctx_fus.get(), (llama_pos) (P + 20), 6, 0, n_vocab, tol, "25 fused mixed MTMD decode");
        printf("[PASS] Scenario 25: Fused SWA replay across Engram PLE + mixed MTMD boundary\n");
    }

    // 26. Multi-stream fused SWA replay + right-aligned pruned merged decoder flush + llama_ced_flush_deferred + DSpark
    {
        set_env_str("LLAMA_DSV41_SWA_ROLLBACK", "1");
        set_env_str("LLAMA_DECODE_WORKSPACE", "6");
        const uint32_t n_seq = 3;
        const int32_t P0 = 89;  // odd boundary
        const int32_t P1 = 74;  // even boundary
        const int32_t M0 = 31;
        const int32_t M1 = 19;
        const int32_t M2 = 42;  // seq 2: fresh (no rollback)

        auto base0 = make_tokens(150, n_vocab, 2601);
        auto base1 = make_tokens(150, n_vocab, 2602);
        auto suf0  = make_tokens(M0 + 1, n_vocab, 2603);
        auto suf1  = make_tokens(M1 + 1, n_vocab, 2604);
        auto fresh2 = make_tokens(M2 + 1, n_vocab, 2605);

        auto ctx_grp = make_ctx(model.get(), true, 96, 256, n_seq, 4, true);
        llama_set_embeddings_layer_inp(ctx_grp.get(), 9, true);
        llama_set_embeddings_layer_inp_tail(ctx_grp.get(), 6);

        std::vector<llama_context_ptr> refs;
        for (uint32_t s = 0; s < n_seq; ++s) {
            refs.push_back(make_ctx(model.get(), false, 128, 256, 1, 4, true));
            llama_set_embeddings_layer_inp(refs[s].get(), 9, true);
        }

        // Populate prefixes on ctx_grp seq 0 and seq 1, and full reference sequences
        {
            std::vector<float> dummy;
            feed_tokens_split(ctx_grp.get(), base0, 0, 0, { 150 }, false, dummy, n_vocab);
            feed_tokens_split(ctx_grp.get(), base1, 0, 1, { 150 }, false, dummy, n_vocab);
            GGML_ASSERT(llama_ced_flush_deferred(ctx_grp.get(), nullptr, 0) == 0);

            std::vector<llama_token> r0(base0.begin(), base0.begin() + P0);
            r0.insert(r0.end(), suf0.begin(), suf0.begin() + M0);
            feed_tokens_split(refs[0].get(), r0, 0, 0, { (uint32_t) (P0 + M0) }, false, dummy, n_vocab);

            std::vector<llama_token> r1(base1.begin(), base1.begin() + P1);
            r1.insert(r1.end(), suf1.begin(), suf1.begin() + M1);
            feed_tokens_split(refs[1].get(), r1, 0, 0, { (uint32_t) (P1 + M1) }, false, dummy, n_vocab);

            feed_tokens_split(refs[2].get(), std::vector<llama_token>(fresh2.begin(), fresh2.begin() + M2), 0, 0, { (uint32_t) M2 }, false, dummy, n_vocab);
        }

        // Prepare fused rollback on seq 0 and seq 1 (leaving seq 2 fresh)
        llama_pos rs0 = -1, rs1 = -1;
        GGML_ASSERT(llama_dsv4_swa_rollback_prepare(ctx_grp.get(), 0, (llama_pos) (P0 - 1), &rs0) == 0);
        GGML_ASSERT(llama_dsv4_swa_rollback_prepare(ctx_grp.get(), 1, (llama_pos) (P1 - 1), &rs1) == 0);

        // Feed all 3 sequences together (seq0: replay+new, seq1: replay+new, seq2: fresh) with n_outputs=0
        {
            common_batch b(ctx_grp.get());
            for (int32_t k = (int32_t) rs0; k < P0; ++k) {
                b.add(base0[k], (llama_pos) k, 0, false);
            }
            for (int32_t j = 0; j < M0; ++j) {
                b.add(suf0[j], (llama_pos) (P0 + j), 0, false);
            }
            for (int32_t k = (int32_t) rs1; k < P1; ++k) {
                b.add(base1[k], (llama_pos) k, 1, false);
            }
            for (int32_t j = 0; j < M1; ++j) {
                b.add(suf1[j], (llama_pos) (P1 + j), 1, false);
            }
            for (int32_t j = 0; j < M2; ++j) {
                b.add(fresh2[j], (llama_pos) j, 2, false);
            }
            GGML_ASSERT(llama_process(ctx_grp.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
        }

        // Explicit merged flush (tests dynamic active-stream chunking + right-aligned pruned merged decoder + DSpark layer_inp)
        GGML_ASSERT(llama_ced_flush_deferred(ctx_grp.get(), nullptr, 0) == 0);
        for (uint32_t s = 0; s < n_seq; ++s) {
            llama_pos pb = -1;
            int32_t rb = -1, nr = -1;
            GGML_ASSERT(llama_ced_layer_inp_status(ctx_grp.get(), (llama_seq_id) s, &pb, &rb, &nr) == 1);
            GGML_ASSERT(nr == 6 && rb >= 0);
            const int32_t len_s = s == 0 ? P0 + M0 : (s == 1 ? P1 + M1 : M2);
            GGML_ASSERT(pb == len_s - 6);
            const float * li_ref = llama_get_embeddings_layer_inp(refs[s].get(), 9);
            const float * li_grp = llama_get_embeddings_layer_inp(ctx_grp.get(), 9);
            char lbl[96];
            snprintf(lbl, sizeof(lbl), "26 multi-stream dspark layer_inp seq %u", s);
            assert_vec_close(li_ref + (size_t) pb * n_embd, li_grp + (size_t) rb * n_embd, (size_t) nr * n_embd, tol, lbl);
            llama_ced_clear_layer_inp_status(ctx_grp.get(), (llama_seq_id) s);
        }

        // Decode 1 output token per stream, then verify post-fused rollback snapshot (seq 0) + 4 steps
        {
            const int32_t lens[3] = { P0 + M0, P1 + M1, M2 };
            const llama_token t_next[3] = { suf0[M0], suf1[M1], fresh2[M2] };
            common_batch bg(ctx_grp.get());
            for (uint32_t s = 0; s < n_seq; ++s) {
                bg.add(t_next[s], (llama_pos) lens[s], (llama_seq_id) s, true);
                common_batch br(refs[s].get());
                br.add(t_next[s], (llama_pos) lens[s], 0, true);
                GGML_ASSERT(llama_process(refs[s].get(), LLAMA_PROCESS_TYPE_DECODE, br.get()) == 0);
            }
            GGML_ASSERT(llama_process(ctx_grp.get(), LLAMA_PROCESS_TYPE_DECODE, bg.get()) == 0);
            for (uint32_t s = 0; s < n_seq; ++s) {
                char lbl[96];
                snprintf(lbl, sizeof(lbl), "26 multi-stream fused logit seq %u", s);
                assert_vec_close(llama_get_logits_ith(refs[s].get(), 0), llama_get_logits_ith(ctx_grp.get(), (int32_t) s), n_vocab, tol, lbl);
            }
            // Also verify snapshot rollback after fused replay on seq 0
            GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx_grp.get()), 0, lens[0], -1));
            GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(refs[0].get()), 0, lens[0], -1));
            for (uint32_t step = 0; step < 4; ++step) {
                common_batch bg2(ctx_grp.get());
                for (uint32_t s = 0; s < n_seq; ++s) {
                    const llama_token tok = (llama_token) ((step * 13 + 7 + s) % n_vocab);
                    const llama_pos   pos = (llama_pos) (lens[s] + (s == 0 ? 0 : 1) + step);
                    bg2.add(tok, pos, (llama_seq_id) s, true);
                    common_batch br2(refs[s].get());
                    br2.add(tok, pos, 0, true);
                    GGML_ASSERT(llama_process(refs[s].get(), LLAMA_PROCESS_TYPE_DECODE, br2.get()) == 0);
                }
                GGML_ASSERT(llama_process(ctx_grp.get(), LLAMA_PROCESS_TYPE_DECODE, bg2.get()) == 0);
                for (uint32_t s = 0; s < n_seq; ++s) {
                    char lbl[96];
                    snprintf(lbl, sizeof(lbl), "26 decode step %u seq %u", step, s);
                    assert_vec_close(llama_get_logits_ith(refs[s].get(), 0), llama_get_logits_ith(ctx_grp.get(), (int32_t) s), n_vocab, tol, lbl);
                }
            }
        }
        printf("[PASS] Scenario 26: Multi-stream fused SWA replay + pruned merged decoder + DSpark\n");
    }

    set_env_str("LLAMA_DSV4_PAD", nullptr);
    set_env_str("LLAMA_DSV4_CED_MERGE", nullptr);
    set_env_str("LLAMA_DECODE_WORKSPACE", nullptr);

    printf("  [%s summary] worst max_abs=%.3e, worst NMSE=%.3e\n", dev_name, g_worst_abs, g_worst_nmse);
}

static uint8_t scalar_e2m1_rne(float x) {
    const float c = std::fmin(std::fmax(x, -6.0f), 6.0f);
    const float a = std::fabs(c);
    static const float vals[8] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f };
    int best = 0;
    float best_d = std::fabs(a - vals[0]);
    for (int k = 1; k < 8; ++k) {
        const float d = std::fabs(a - vals[k]);
        if (d < best_d || (d == best_d && (k & 1) == 0)) {
            best_d = d;
            best = k;
        }
    }
    return (uint8_t) (best | (x < 0.0f ? 0x8 : 0x0));
}

static void scalar_nvfp4_e8m0_encode(const float * src, uint8_t * dst_bytes, int64_t n) {
    GGML_ASSERT(n % 64 == 0);
    for (int64_t b = 0; b < n / 64; ++b) {
        uint8_t * blk = dst_bytes + b * 36;
        for (int g = 0; g < 2; ++g) {
            const float * xg = src + b * 64 + g * 32;
            float amax = 6.0f / 512.0f;
            bool has_nan = false;
            for (int j = 0; j < 32; ++j) {
                if (std::isnan(xg[j])) {
                    has_nan = true;
                } else {
                    amax = std::fmax(amax, std::fabs(xg[j]));
                }
            }
            if (has_nan) {
                blk[2*g + 0] = 0x7F;
                blk[2*g + 1] = 0x7F;
                memset(blk + 4 + g * 16, 0, 16);
                continue;
            }
            const float t = amax * (1.0f / 6.0f);
            int e = std::isinf(t) ? 8 : (int) std::ceil(std::log2((double) t));
            if (e > 8) {
                e = 8;
            }
            const uint8_t sc = e < -6 ? (uint8_t) (1u << (e + 9)) : (uint8_t) ((e + 7) << 3);
            const float inv = std::ldexp(1.0f, -e);
            blk[2*g + 0] = sc;
            blk[2*g + 1] = sc;
            for (int h = 0; h < 2; ++h) {
                const float * xh = xg + h * 16;
                for (int j = 0; j < 8; ++j) {
                    const uint8_t q0 = scalar_e2m1_rne(xh[j] * inv);
                    const uint8_t q1 = scalar_e2m1_rne(xh[j + 8] * inv);
                    blk[4 + (2*g + h) * 8 + j] = (uint8_t) (q0 | (q1 << 4));
                }
            }
        }
    }
}

static void scalar_fp4_e8m0_round(const float * src, float * dst, int64_t n) {
    GGML_ASSERT(n % 32 == 0);
    static const float vals[8] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f };
    for (int64_t g = 0; g < n / 32; ++g) {
        const float * xg = src + g * 32;
        float       * yg = dst + g * 32;
        float amax = 6.0f * FLT_MIN;
        bool has_nan = false;
        for (int j = 0; j < 32; ++j) {
            if (std::isnan(xg[j])) {
                has_nan = true;
            } else {
                amax = std::fmax(amax, std::fabs(xg[j]));
            }
        }
        if (has_nan) {
            for (int j = 0; j < 32; ++j) {
                yg[j] = NAN;
            }
            continue;
        }
        const float t = amax * (1.0f / 6.0f);
        if (std::isinf(t)) {
            for (int j = 0; j < 32; ++j) {
                yg[j] = NAN;
            }
            continue;
        }
        const int e = (int) std::ceil(std::log2((double) t));
        const float scale = std::ldexp(1.0f, e);
        const float inv   = std::ldexp(1.0f, -e);
        for (int j = 0; j < 32; ++j) {
            const uint8_t c = scalar_e2m1_rne(xg[j] * inv);
            const uint8_t q = c & 0x7;
            const float mag = vals[q];
            const float sq = (q != 0 && (c & 0x8) != 0) ? -mag : mag;
            yg[j] = sq * scale;
        }
    }
}

static void test_fp4_e8m0_reference_ops(const std::vector<std::pair<ggml_backend_dev_t, std::string>> & devs) {
    constexpr int64_t n_col  = 640;
    constexpr int64_t k_col  = 512;
    constexpr int64_t n_rows = 16;

    std::vector<float> src_data(n_rows * n_col, 0.0f);
    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    for (float & v : src_data) {
        v = dist(rng);
    }

    const auto set_group = [&](int row, int col_off, float val) {
        for (int j = 0; j < 32; ++j) {
            src_data[row * n_col + col_off + j] = val;
        }
    };
    // Row 0 tail [512..543]: prompt example (one 3.9 + 31x 0.3 -> scale 1.0, 3.9->4.0, 0.3->0.5)
    set_group(0, 512, 0.3f);
    src_data[0 * n_col + 512] = 3.9f;
    // Row 1 tail [512..575]: exact E2M1 ties (+ and -), zeros, subnormals
    {
        const float ties[16] = {
             0.25f, -0.25f, 0.75f, -0.75f, 1.25f, -1.25f, 1.75f, -1.75f,
             2.5f,  -2.5f,  3.5f,  -3.5f,  5.0f,  -5.0f,  0.0f,  -0.0f,
        };
        for (int j = 0; j < 16; ++j) {
            src_data[1 * n_col + 512 + j] = ties[j];
            src_data[1 * n_col + 512 + 16 + j] = 6.0f * (j == 0 ? 1.0f : 0.0f);
        }
        // Scaled ties (scale = 0.25)
        for (int j = 0; j < 16; ++j) {
            src_data[1 * n_col + 544 + j] = ties[j] * 0.25f;
            src_data[1 * n_col + 544 + 16 + j] = 1.5f * (j == 0 ? 1.0f : 0.0f);
        }
    }
    // Row 2 tail: key floor 6/512, tiny subnormal, negative subnormal, key cap > 256*6, +Inf/-Inf
    set_group(2, 512, 1e-42f);
    src_data[2 * n_col + 512 + 1] = -1e-42f;
    set_group(2, 544, 5000.0f);
    src_data[2 * n_col + 544 + 1] = -INFINITY;
    src_data[2 * n_col + 544 + 2] =  INFINITY;
    // Row 3 tail: query floor 6*2^-126, huge finite 1e37, subnormal 2^-127
    set_group(3, 512, std::ldexp(1.0f, -127));
    set_group(3, 544, 1e37f);
    // Row 4 tail: NaN propagation
    set_group(4, 512, 1.0f);
    src_data[4 * n_col + 512 + 7] = NAN;

    std::vector<uint8_t> ref_tail_nvfp4(n_rows * ggml_row_size(GGML_TYPE_NVFP4, n_col - k_col));
    for (int64_t r = 0; r < n_rows; ++r) {
        scalar_nvfp4_e8m0_encode(
            src_data.data() + r * n_col + k_col,
            ref_tail_nvfp4.data() + r * ggml_row_size(GGML_TYPE_NVFP4, n_col - k_col),
            n_col - k_col);
    }

    // Verify prompt example bytes in ref_tail_nvfp4: row 0 group 0 scale == 0x38 (1.0f), qs[0] lo == 0x6 (4.0), rest 0x1 (0.5)
    GGML_ASSERT(ref_tail_nvfp4[0] == 0x38 && ref_tail_nvfp4[1] == 0x38);
    GGML_ASSERT((ref_tail_nvfp4[4] & 0x0F) == 0x6 && (ref_tail_nvfp4[4] >> 4) == 0x1);

    std::vector<float> ref_iq(n_rows * n_col);
    scalar_fp4_e8m0_round(src_data.data(), ref_iq.data(), n_rows * n_col);
    // Verify prompt example in ref_iq: 3.9 -> 4.0, 0.3 -> 0.5
    GGML_ASSERT(ref_iq[0 * n_col + 512] == 4.0f && ref_iq[0 * n_col + 513] == 0.5f);

    std::vector<uint8_t> cpu_kv_bytes;
    std::vector<uint8_t> cpu_iq_bytes;

    for (const auto & [dev, name] : devs) {
        ggml_backend_ptr backend(ggml_backend_dev_init(dev, nullptr));
        GGML_ASSERT(backend);

        const size_t ctx_size = ggml_tensor_overhead() * 16 + ggml_graph_overhead();
        ggml_init_params gp = { ctx_size, nullptr, true };
        ggml_context_ptr ctx(ggml_init(gp));

        ggml_tensor * src  = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32,   n_col, n_rows);
        ggml_tensor * idx  = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I64,   n_rows);
        ggml_tensor * dst0 = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_NVFP4, n_col, n_rows);
        ggml_tensor * dst1 = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_NVFP4, n_col, n_rows);

        ggml_tensor * out0 = ggml_set_rows(ctx.get(), dst0, src, idx);
        ggml_tensor * out1 = ggml_set_rows_nvfp4_e8m0_from(ggml_set_rows(ctx.get(), dst1, src, idx), k_col);
        ggml_tensor * args[] = { src };
        ggml_tensor * outq = ggml_custom_4d(ctx.get(), GGML_TYPE_F32, n_col, n_rows, 1, 1,
                args, 1, nullptr, GGML_N_TASKS_MAX, const_cast<char *>("ggml_internal_fp4_e8m0"));

        ggml_cgraph * gf = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(gf, out0);
        ggml_build_forward_expand(gf, out1);
        ggml_build_forward_expand(gf, outq);

        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend.get()));
        GGML_ASSERT(buf);

        std::vector<int64_t> idxs(n_rows);
        for (int64_t r = 0; r < n_rows; ++r) {
            idxs[r] = r;
        }
        ggml_backend_tensor_set(src, src_data.data(), 0, ggml_nbytes(src));
        ggml_backend_tensor_set(idx, idxs.data(), 0, ggml_nbytes(idx));
        GGML_ASSERT(ggml_backend_graph_compute(backend.get(), gf) == GGML_STATUS_SUCCESS);

        std::vector<uint8_t> b0(ggml_nbytes(dst0));
        std::vector<uint8_t> b1(ggml_nbytes(dst1));
        std::vector<uint8_t> bq(ggml_nbytes(outq));
        ggml_backend_tensor_get(dst0, b0.data(), 0, b0.size());
        ggml_backend_tensor_get(dst1, b1.data(), 0, b1.size());
        ggml_backend_tensor_get(outq, bq.data(), 0, bq.size());

        const size_t row_bytes  = ggml_row_size(GGML_TYPE_NVFP4, n_col);
        const size_t head_bytes = ggml_row_size(GGML_TYPE_NVFP4, k_col);
        const size_t tail_bytes = ggml_row_size(GGML_TYPE_NVFP4, n_col - k_col);
        for (int64_t r = 0; r < n_rows; ++r) {
            // First 512 columns must be byte-identical to default NVFP4 set_rows
            GGML_ASSERT(memcmp(b0.data() + r * row_bytes, b1.data() + r * row_bytes, head_bytes) == 0);
            // Tail [512..639] must match scalar reference byte-for-byte
            GGML_ASSERT(memcmp(b1.data() + r * row_bytes + head_bytes, ref_tail_nvfp4.data() + r * tail_bytes, tail_bytes) == 0);
        }

        // Verify query rounding against scalar reference (including NaN positions and exact bits elsewhere)
        const float * qf = (const float *) bq.data();
        for (size_t i = 0; i < ref_iq.size(); ++i) {
            if (std::isnan(ref_iq[i])) {
                GGML_ASSERT(std::isnan(qf[i]));
            } else {
                uint32_t u0, u1;
                memcpy(&u0, &ref_iq[i], 4);
                memcpy(&u1, &qf[i], 4);
                GGML_ASSERT(u0 == u1);
            }
        }

        if (cpu_kv_bytes.empty()) {
            cpu_kv_bytes = std::move(b1);
            cpu_iq_bytes = std::move(bq);
        } else {
            // CUDA must be byte-identical to CPU
            GGML_ASSERT(cpu_kv_bytes == b1);
            const float * q_cpu = (const float *) cpu_iq_bytes.data();
            for (size_t i = 0; i < ref_iq.size(); ++i) {
                if (std::isnan(q_cpu[i])) {
                    GGML_ASSERT(std::isnan(qf[i]));
                } else {
                    GGML_ASSERT(memcmp(&q_cpu[i], &qf[i], 4) == 0);
                }
            }
        }
        printf("[PASS] FP4 E8M0 key/query scalar reference & byte-identity (%s)\n", name.c_str());
    }
}

int main(int argc, char ** argv) {
    GGML_UNUSED(argc);
    GGML_UNUSED(argv);

    setvbuf(stdout, nullptr, _IONBF, 0);
    common_log_set_verbosity_thold(LOG_LEVEL_ERROR);
    common_init();
    llama_backend_init();
    init_normal_pool(42, 0.1f);

    std::vector<std::pair<ggml_backend_dev_t, std::string>> devs;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const auto type = ggml_backend_dev_type(dev);
        if (type == GGML_BACKEND_DEVICE_TYPE_CPU || type == GGML_BACKEND_DEVICE_TYPE_GPU) {
            devs.emplace_back(dev, ggml_backend_dev_description(dev));
        }
    }

    // Verify standalone FP4 E8M0 key/query ops against scalar reference and CPU/GPU byte identity
    test_fp4_e8m0_reference_ops(devs);

    // Run CPU first, plus CUDA/GPU if present
    for (const auto & [dev, name] : devs) {
        const bool is_gpu = ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU;
        run_suite_for_device(dev, name.c_str(), is_gpu);
    }

    printf("All DeepSeek-V4.1 CED exactness tests PASSED!\n");
    llama_backend_free();
    return 0;
}
