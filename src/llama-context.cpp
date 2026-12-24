#include "llama-context.h"

#include "ggml.h"
#include "llama-arch.h"
#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-batch.h"
#include "llama-io.h"
#include "llama-kv-cache-dsv4.h"
#include "llama-memory.h"
#include "llama-mmap.h"
#include "llama-model.h"
#include "llama-moe-cache.h"
#include "llama-ext.h"
#include "llama-sampler.h"
#include "llama.h"

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>

//
// llama_context
//

static constexpr uint64_t MiB = 1024*1024;

// check that each folded weight in the graph gets its Hadamard transform, and each latent lookup gets the inverse
// without this check, an arch that skips the transform helpers loads and computes wrong results
static void llama_verify_hadamard_graph(
        ggml_cgraph * gf,
        const llama_hadamard_rotations & rotations,
        const llama_hadamard_rotations & inverses,
        const llama_moe_cache * moe_cache,
        const llama_moe_stream * moe_stream) {
    // the MoE cache gives the matmul a copy of the expert weights, so the copy also needs the transform of its source
    llama_hadamard_rotations forward = rotations;
    for (const auto & [w, t] : rotations) {
        if (moe_cache != nullptr) {
            for (const ggml_tensor * cached : moe_cache->get_experts_all(w)) {
                forward.emplace(cached, t);
            }
        }
        if (const ggml_tensor * cached = moe_stream ? moe_stream->get_bank(w) : nullptr) {
            forward.emplace(cached, t);
        }
    }

    auto unwrap = [](const ggml_tensor * t) {
        while (t && (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW)) {
            t = t->src[0];
        }
        return t;
    };

    std::map<const ggml_tensor *, bool> lookups; // get_rows results of latent tables

    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        const ggml_tensor * node = ggml_graph_node(gf, i);

        if (node->op == GGML_OP_GET_ROWS && inverses.count(node->src[0])) {
            lookups.emplace(node, false);
            continue;
        }

        if (node->op != GGML_OP_MUL_MAT && node->op != GGML_OP_MUL_MAT_ID) {
            continue;
        }

        if (node->op == GGML_OP_MUL_MAT && ((const int32_t *) node->op_params)[1] == GGML_HINT_SRC0_IS_HADAMARD) {
            const auto lk = lookups.find(unwrap(node->src[1]));
            if (lk != lookups.end()) {
                lk->second = true;
            }
            continue;
        }

        const auto it = forward.find(node->src[0]);
        if (it == forward.end()) {
            if (inverses.count(node->src[0])) {
                throw std::runtime_error(format(
                    "Hadamard-latent table '%s' is used as a head without a forward transform", node->src[0]->name));
            }
            continue;
        }
        const ggml_tensor * src = unwrap(node->src[1]);
        const bool transformed = src && src->op == GGML_OP_MUL_MAT &&
            ((const int32_t *) src->op_params)[1] == GGML_HINT_SRC0_IS_HADAMARD &&
            src->src[0] == it->second.rot;
        if (!transformed) {
            throw std::runtime_error(format(
                "Hadamard-folded weight '%s' is consumed without its activation transform; "
                "this graph's matmul path does not support prism.hadamard folding",
                node->src[0]->name));
        }
    }

    for (const auto & [node, ok] : lookups) {
        if (!ok) {
            for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
                const ggml_tensor * n2 = ggml_graph_node(gf, i);
                for (int s = 0; s < GGML_MAX_SRC && n2->src[s]; ++s) {
                    if (unwrap(n2->src[s]) == node) {
                        LLAMA_LOG_WARN("%s: latent lookup '%s' consumed by op=%s name='%s' src%d hint=%d\n",
                                __func__, node->name, ggml_op_name(n2->op), n2->name, s,
                                ((const int32_t *) n2->op_params)[1]);
                    }
                }
            }
            throw std::runtime_error(format(
                "Hadamard-latent table '%s' is read without the inverse transform",
                node->src[0]->name));
        }
    }
}

static llm_graph_type ctx_type_to_graph_type(llama_context_type ctx_type) {
    switch (ctx_type) {
        case LLAMA_CONTEXT_TYPE_DEFAULT: return LLM_GRAPH_TYPE_DEFAULT;
        case LLAMA_CONTEXT_TYPE_MTP    : return LLM_GRAPH_TYPE_DECODER_MTP;
    }
    throw std::runtime_error("Unsupported ctx type");
}

struct llm_fused_op_probe {
    llm_fused_op op;
    const char * name;
    uint32_t n_tokens_per_seq;
};

static const llm_fused_op_probe llm_fused_op_flash_attn_probe = {
    /*.op               =*/ LLM_FUSED_OP_FLASH_ATTN,
    /*.name             =*/ "Flash Attention",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_flash_attn_kv_rows_probe = {
    /*.op               =*/ LLM_FUSED_OP_FLASH_ATTN_KV_ROWS,
    /*.name             =*/ "Flash Attention over K/V rows",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_pre_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_PRE,
    /*.name             =*/ "fused DeepSeek V4 HC pre",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_comb_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_COMB,
    /*.name             =*/ "fused DeepSeek V4 HC comb",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_post_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_POST,
    /*.name             =*/ "fused DeepSeek V4 HC post",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_top_k_mask_probe = {
    /*.op               =*/ LLM_FUSED_OP_TOP_K_MASK,
    /*.name             =*/ "fused top-k mask",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_conv_2d_dw_probe = {
    /*.op               =*/ LLM_FUSED_OP_CONV_2D_DW,
    /*.name             =*/ "direct depthwise conv",
    /*.n_tokens_per_seq =*/ 1,
};

llama_context::llama_context(
        const llama_model & model,
              llama_context_params params) :
    model(model),
    cvec(std::make_unique<llama_adapter_cvec>()),
    loras(std::make_unique<llama_adapter_loras>()),
    // MTP uses the embd input for the hidden state
    balloc(std::make_unique<llama_batch_allocr>(model.hparams.n_pos_per_embd(),
                llm_arch_supports_mixed_batch(model.arch) && params.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT)) {
    // TODO warning when creating llama_context with awkward ctx size that is not a power of 2,
    //     may need to be backend-dependent
    LLAMA_LOG_INFO("%s: constructing llama_context\n", __func__);
    monitor = std::make_unique<llama_monitor>((int32_t) (model.hparams.n_layer() - model.layer_reuse.size()), (int32_t) model.hparams.n_expert, (int32_t) model.hparams.n_expert_used_max());

    t_start_us = model.t_start_us;
    t_load_us  = model.t_load_us;

    const auto & hparams = model.hparams;

    cparams.n_seq_max = std::max(1u, params.n_seq_max);
    if (cparams.n_seq_max > LLAMA_MAX_SEQ) {
        throw std::runtime_error("n_seq_max must be <= " + std::to_string(LLAMA_MAX_SEQ));
    }

    cparams.n_rs_seq = params.n_rs_seq;
    if (cparams.n_rs_seq > 0 && (!llm_arch_supports_rs_rollback(model.arch) || !hparams.causal_attn)) {
        LLAMA_LOG_DEBUG("%s: n_rs_seq=%u requested but model does not support recurrent partial rollback; clamping to 0\n",
                        __func__, cparams.n_rs_seq);
        cparams.n_rs_seq = 0;
    }

    // delta-net rollback keeps one state and the inputs of the last ubatch; the gdn op replays the kept tokens before the new ones
    cparams.rs_replay = cparams.n_rs_seq > 0 && (
            model.arch == LLM_ARCH_QWEN35 || model.arch == LLM_ARCH_QWEN35MOE || model.arch == LLM_ARCH_QWEN4EXP ||
            model.arch == LLM_ARCH_CLOVER_MOE ||
            // delta product: several gdn steps per token
            model.arch == LLM_ARCH_NEMOCHONK ||
            // KDA
            model.arch == LLM_ARCH_KIMI_K3 || model.arch == LLM_ARCH_KIMI_K31 || model.arch == LLM_ARCH_GLM5_NEXT ||
            model.arch == LLM_ARCH_BAILINGMOE3 || model.arch == LLM_ARCH_RAON1_MINI);

    cparams.n_threads               = params.n_threads;
    cparams.n_threads_batch         = params.n_threads_batch;
    cparams.yarn_ext_factor         = params.yarn_ext_factor  >= 0.0f ? params.yarn_ext_factor  : hparams.yarn_ext_factor;
    cparams.yarn_attn_factor        = params.yarn_attn_factor >= 0.0f ? params.yarn_attn_factor : hparams.yarn_attn_factor;
    cparams.yarn_beta_fast          = params.yarn_beta_fast   >= 0.0f ? params.yarn_beta_fast   : hparams.yarn_beta_fast;
    cparams.yarn_beta_slow          = params.yarn_beta_slow   >= 0.0f ? params.yarn_beta_slow   : hparams.yarn_beta_slow;
    cparams.embeddings              = params.embeddings;
    cparams.embeddings_nextn        = false;
    cparams.embeddings_nextn_masked = false;
    cparams.offload_kqv             = params.offload_kqv;
    cparams.no_perf                 = params.no_perf;

    // +1: id n_layer() taps the output of the last layer ("input" of the head)
    cparams.embeddings_layer_inp.resize(hparams.n_layer() + 1, false);
    cparams.embeddings_layer_inp_dev  = false;
    cparams.embeddings_layer_inp_attn = false;
    cparams.embeddings_nextn_dev      = false;
    cparams.ctx_state_src             = nullptr;
    embd_layer_inp.resize(hparams.n_layer() + 1);
    ced_li_status.resize(LLAMA_MAX_SEQ);

    cparams.ctx_type          = params.ctx_type;
    cparams.rope_scaling_type = params.rope_scaling_type;
    cparams.pooling_type      = params.pooling_type;

    cparams.n_ctx            = params.n_ctx           == 0    ? hparams.n_ctx_train           : params.n_ctx;
    cparams.rope_freq_base   = params.rope_freq_base  == 0.0f ? hparams.rope_freq_base_train  : params.rope_freq_base;
    cparams.rope_freq_scale  = params.rope_freq_scale == 0.0f ? hparams.rope_freq_scale_train : params.rope_freq_scale;

    cparams.n_ctx_orig_yarn  = params.yarn_orig_ctx    != 0 ? params.yarn_orig_ctx    :
                               hparams.n_ctx_orig_yarn != 0 ? hparams.n_ctx_orig_yarn :
                                                              hparams.n_ctx_train;

    cparams.cb_eval           = params.cb_eval;
    cparams.cb_eval_user_data = params.cb_eval_user_data;

    cparams.ctx_other = nullptr;

    // kept for every architecture, cparams.ctx_other only for the ones that read the parent's state
    ctx_parent = params.ctx_other;

    // TODO: more generic
    if (model.arch == LLM_ARCH_GEMMA4_ASSISTANT) {
        if (params.ctx_other == nullptr) {
            // TODO: change from runtime_error to llama_exception to avoid printing error message
            throw std::runtime_error("Gemma4Assistant requires ctx_other to be set (this warning is normal during memory fitting)");
        }

        cparams.ctx_other = params.ctx_other;
    }

    if (model.arch == LLM_ARCH_EAGLE3 || model.arch == LLM_ARCH_DFLASH) {
        if (model.tok_embd == nullptr || model.output == nullptr) {
            if (params.ctx_other == nullptr) {
                throw std::runtime_error(model.arch_name() + " requires ctx_other to be set (this warning is normal during memory fitting)");
            }
            cparams.ctx_other = params.ctx_other;
        } else if (model.arch == LLM_ARCH_DFLASH) {
            // used to read the target's layer input device buffer
            cparams.ctx_other = params.ctx_other;
        }

        // draft reads the concatenated target layer features
        if (params.ctx_other) {
            const auto & hparams_tgt = llama_get_model(params.ctx_other)->hparams;

            for (const auto id : model.target_layer_ids) {
                if (id < 0 || (uint32_t) id > hparams_tgt.n_layer()) {
                    throw std::runtime_error(format("%s target layer id %d is out of range [0, %u]",
                                                    model.arch_name().c_str(), id, hparams_tgt.n_layer()));
                }
            }

            const uint64_t n_embd_inp_enc = (uint64_t) model.target_layer_ids.size() * hparams_tgt.n_embd;
            if (n_embd_inp_enc != hparams.n_embd_inp_enc()) {
                throw std::runtime_error(model.arch_name() + " encoder width mismatch: draft " +
                                         std::to_string(hparams.n_embd_inp_enc()) + " != target " + std::to_string(n_embd_inp_enc));
            }
        }
    }

    // older DFlash GGUFs for M-RoPE targets have no rope sections
    // NeoX rope == degenerate M-RoPE [n_rot/2, 0, 0, 0], so switch the draft to M-RoPE to follow the target positions
    if (model.arch == LLM_ARCH_DFLASH && params.ctx_other != nullptr &&
            params.ctx_other->get_model().hparams.n_pos_per_embd() > 1 &&
            hparams.rope_type == LLAMA_ROPE_TYPE_NEOX && model.layers[0].rope_freqs == nullptr) {
        LLAMA_LOG_WARN("%s: DFlash draft has no rope sections but the target uses M-RoPE, using [%u, 0, 0, 0]\n", __func__, hparams.n_rot_full / 2);
        auto & hparams_mut = const_cast<llama_model &>(model).hparams;
        hparams_mut.rope_sections = { (int) hparams.n_rot_full / 2, 0, 0, 0 };
        hparams_mut.rope_type     = llama_model_rope_type(&model);
        GGML_ASSERT(hparams.rope_type == LLAMA_ROPE_TYPE_MROPE);
        balloc = std::make_unique<llama_batch_allocr>(hparams.n_pos_per_embd(), llm_arch_supports_mixed_batch(model.arch) && params.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT);
    }

    if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED) {
        cparams.rope_scaling_type = hparams.rope_scaling_type_train;
    }

    if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_NONE) {
        cparams.rope_freq_scale = 1.0f; // never scale if scaling type is none
    }

    if (cparams.yarn_ext_factor < 0.0f) { // negative indicates 'not set'
        cparams.yarn_ext_factor = cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_YARN ? 1.0f : 0.0f;
    }

    cparams.yarn_attn_factor = model.get_yarn_attn_factor(cparams);
    if (cparams.yarn_ext_factor != 0) {
        const float factor = 1.0f / cparams.rope_freq_scale;
        // ggml re-applies mscale * (1 + 0.1f * logf(1.0f / freq_scale)) when ext_factor != 0, so cancel it here
        // ref: https://github.com/ggml-org/llama.cpp/discussions/7416
        cparams.yarn_attn_factor *= 1.0f / (1.0f + 0.1f * logf(factor));
    }
    cparams.yarn_attn_factor *= hparams.rope_attn_factor;

    if (cparams.pooling_type == LLAMA_POOLING_TYPE_UNSPECIFIED) {
        if (hparams.pooling_type == LLAMA_POOLING_TYPE_UNSPECIFIED) {
            cparams.pooling_type = LLAMA_POOLING_TYPE_NONE;
        } else {
            cparams.pooling_type = hparams.pooling_type;
        }
    }

    if (params.attention_type == LLAMA_ATTENTION_TYPE_UNSPECIFIED) {
        cparams.causal_attn = hparams.causal_attn;
    } else {
        cparams.causal_attn = params.attention_type == LLAMA_ATTENTION_TYPE_CAUSAL;
    }

    cparams.flash_attn = params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cparams.auto_fa    = params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO;

    // the KV cache is shared with ctx_other, so follow its flash attention setting instead of resolving it here:
    // the probe disables it when the layers and the shared KV are on different devices, which breaks a quantized V cache
    if (model.arch == LLM_ARCH_GEMMA4_ASSISTANT) {
        const bool flash_attn_other = cparams.ctx_other->get_cparams().flash_attn;
        if (!cparams.auto_fa && cparams.flash_attn != flash_attn_other) {
            LLAMA_LOG_WARN("%s: flash_attn = %d does not match the context the KV cache is shared with, using %d\n",
                    __func__, cparams.flash_attn, flash_attn_other);
        }
        cparams.flash_attn = flash_attn_other;
        cparams.auto_fa    = false;
    }

    cparams.fused_dsv4_hc_pre  = true;
    cparams.fused_dsv4_hc_comb = true;
    cparams.fused_dsv4_hc_post = true;
    cparams.auto_fhc           = true;

    // only the indexer models build this mask, skip the probe for the others
    cparams.fused_top_k_mask = true;
    cparams.auto_ftkm        = hparams.indexer_top_k > 0;

    // only the PLE conv uses it, skip the probe for the other models
    cparams.fused_conv_2d_dw = true;
    cparams.auto_fcdw        = hparams.ple_conv_kernel > 0;

    // with causal attention, the batch size is limited by the context size
    cparams.n_batch = cparams.causal_attn ? std::min(cparams.n_ctx, params.n_batch) : params.n_batch;

    cparams.n_ubatch = std::min(cparams.n_batch, params.n_ubatch == 0 ? params.n_batch : params.n_ubatch);

    // the ubatch of the prompts adapts to the free device memory, n_ubatch is its maximum. not for the contexts that
    // depend on another one (MTP, draft models), they keep their small fixed ubatch
    ubatch_auto   = params.ubatch_auto && cparams.causal_attn && params.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT &&
                    params.ctx_other == nullptr;
    ubatch_max    = cparams.n_ubatch;
    ubatch_margin = params.ubatch_auto_margin;

    cparams.n_outputs_max = params.n_outputs_max == 0 || llama_model_has_encoder(&model) ? cparams.n_batch : params.n_outputs_max;
    cparams.n_outputs_max_per_seq = params.n_outputs_max_per_seq == 0 ?
            cparams.n_outputs_max : std::min(params.n_outputs_max_per_seq, cparams.n_outputs_max);

    // Initialize backend samplers here so they are part of the sampling graph
    // before the reserve passes run later in this function. This avoids a later
    // re-reserve when graph nodes change.
    if (params.samplers != nullptr && params.n_samplers > 0) {
        for (size_t i = 0; i < params.n_samplers; ++i) {
            const auto & config = params.samplers[i];

            if (llama_sampler_chain_get(config.sampler, -1) == nullptr) {
                throw std::runtime_error("the backend samplers must be of type llama_sampler_chain");
            }

            if (set_sampler(config.seq_id, config.sampler)) {
                const int n_samplers = llama_sampler_chain_n(config.sampler);

                LLAMA_LOG_INFO("%s: setting backend sampler for seq_id %d (n = %d)\n", __func__, config.seq_id, n_samplers);
            }
        }
    }

    cparams.op_offload     = params.op_offload;
    cparams.kv_unified     = params.kv_unified;
    // Check LLAMA_KV_GROW early so DSV4/4.1 with sparse VMM can keep kv_unified = true
    const bool has_sparse_vmm = [&]() {
        if (cparams.ctx_type != LLAMA_CONTEXT_TYPE_DEFAULT || params.ctx_other || model.no_alloc()) {
            return false;
        }
        for (const auto & ldev : model.devices) {
            ggml_backend_dev_t dev = ldev.dev;
            const auto t = ggml_backend_dev_type(dev);
            if (t == GGML_BACKEND_DEVICE_TYPE_GPU || t == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
                if (reg && ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_buffer_sparse_commit") != nullptr) {
                    return true;
                }
            }
        }
        return false;
    }();
    const bool dsv4_arch = model.arch == LLM_ARCH_DEEPSEEK4 || model.arch == LLM_ARCH_DEEPSEEK41;
    const bool np_per_seq_arch = dsv4_arch || llm_arch_np_streams(model.arch);
    uint32_t dsv4_kv_grow_default = 0;
    if (dsv4_arch && cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && !params.ctx_other && !model.no_alloc()) {
        if (getenv("LLAMA_KV_GROW")) {
            dsv4_kv_grow_default = GGML_PAD((uint32_t) llama_env_uint("LLAMA_KV_GROW", 0, 0, UINT32_MAX/2), 256u);
        } else if (has_sparse_vmm) {
            dsv4_kv_grow_default = 8192;
        }
    }

    if (cparams.kv_unified && cparams.n_seq_max > 1 && np_per_seq_arch) {
        const bool sparse = !dsv4_arch
            ? (params.ctx_other ? params.ctx_other->get_cparams().kv_unified :
                has_sparse_vmm && llama_env_uint("LLAMA_KV_GROW", 0, 0, UINT32_MAX/2) > 0)
            : dsv4_kv_grow_default > 0;
        if (!sparse) {
            LLAMA_LOG_WARN("%s: %s uses per-sequence KV streams; disabling kv_unified and dividing n_ctx (%u) across %u sequences\n",
                    __func__, llm_arch_name(model.arch), cparams.n_ctx, cparams.n_seq_max);
            cparams.kv_unified = false;
        }
    }
    if (cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP && params.ctx_other) {
        cparams.kv_unified = params.ctx_other->get_cparams().kv_unified;
    }
    cparams.kv_quantized   = ggml_is_quantized(params.type_k) || ggml_is_quantized(params.type_v);

    // the Hy4 flash pools gather their members from a single KV stream
    if (model.arch == LLM_ARCH_HY_V4_FLASH && !cparams.kv_unified && cparams.n_seq_max > 1) {
        LLAMA_LOG_WARN("%s: %s needs a unified KV cache, the sequences share n_ctx\n", __func__, llm_arch_name(model.arch));
        cparams.kv_unified = true;
    }

    cparams.moe_cache_size      = params.moe_cache_size;
    cparams.moe_cache_cpu_share = params.moe_cache_cpu_share;
    cparams.moe_stream_threads  = params.moe_stream_threads;
    cparams.moe_stream_resident = params.moe_stream_resident;
    cparams.moe_stream_reserve  = params.moe_stream_reserve;
    cparams.moe_stream_policy   = params.moe_stream_policy;
    cparams.moe_stream_state    = params.moe_stream_state ? params.moe_stream_state : "";
    cparams.moe_stream_pool     = params.moe_stream_pool;

    // resolved after flash attention, see resolve_fused_ops()
    {
        cparams.fused_kv_rows = false;

        const char * LLAMA_KV_ROWS_DISABLE = getenv("LLAMA_KV_ROWS_DISABLE");
        if (!LLAMA_KV_ROWS_DISABLE) {
            // a unified cache attends to the cells of each sequence only
            // the k-pool (QSA) selection attends through row lists whenever the cache has a single stream
            cparams.auto_fkvr = (cparams.kv_unified && model.arch != LLM_ARCH_NEMOCHONK) ||
                                (hparams.indexer_kpool > 0 && cparams.n_seq_max == 1);
        } else {
            LLAMA_LOG_INFO("%s: LLAMA_KV_ROWS_DISABLE set, disabling kv_rows\n", __func__);
            cparams.auto_fkvr = false;
        }
    }

    // initialized later
    cparams.pipeline_parallel = false;
    cparams.training = false;

    {
        const char * LLAMA_GRAPH_REUSE_DISABLE = getenv("LLAMA_GRAPH_REUSE_DISABLE");
        graph_reuse_disable = LLAMA_GRAPH_REUSE_DISABLE ? (atoi(LLAMA_GRAPH_REUSE_DISABLE) != 0) : graph_reuse_disable;

        if (graph_reuse_disable) {
            LLAMA_LOG_WARN("%s: graph reuse disabled\n", __func__);
        }
    }

    {
        const char * LLAMA_MOE_RANDOM_ROUTING = getenv("LLAMA_MOE_RANDOM_ROUTING");
        cparams.moe_random_routing = LLAMA_MOE_RANDOM_ROUTING ? (atoi(LLAMA_MOE_RANDOM_ROUTING) != 0) : false;

        if (cparams.moe_random_routing && hparams.n_expert > 0) {
            LLAMA_LOG_WARN("%s: MoE random routing enabled - the output is not valid, use for benchmarks only\n", __func__);
        }
    }

    // ref: https://github.com/ggml-org/llama.cpp/pull/17046#discussion_r2503085732
    cparams.n_ctx = GGML_PAD(cparams.n_ctx, 256);

    if (cparams.kv_unified) {
        cparams.n_ctx_seq = cparams.n_ctx;
    } else {
        cparams.n_ctx_seq = cparams.n_ctx / cparams.n_seq_max;
        cparams.n_ctx_seq = GGML_PAD(cparams.n_ctx_seq, 256);

        if (cparams.n_ctx_seq == 0) {
            throw std::runtime_error("n_ctx_seq == 0");
        }

        if (cparams.n_ctx != cparams.n_ctx_seq * cparams.n_seq_max) {
            cparams.n_ctx =  cparams.n_ctx_seq * cparams.n_seq_max;
            LLAMA_LOG_WARN("%s: n_ctx is not divisible by n_seq_max - rounding down to %u\n", __func__, cparams.n_ctx);
        }
    }

    LLAMA_LOG_INFO("%s: n_seq_max             = %u\n",   __func__, cparams.n_seq_max);
    LLAMA_LOG_INFO("%s: n_ctx                 = %u\n",   __func__, cparams.n_ctx);
    LLAMA_LOG_INFO("%s: n_ctx_seq             = %u\n",   __func__, cparams.n_ctx_seq);
    LLAMA_LOG_INFO("%s: n_batch               = %u\n",   __func__, cparams.n_batch);
    LLAMA_LOG_INFO("%s: n_ubatch              = %u%s\n", __func__, cparams.n_ubatch, ubatch_auto ? " (maximum, ubatch_auto)" : "");
    LLAMA_LOG_INFO("%s: causal_attn           = %d\n",   __func__, cparams.causal_attn);
    LLAMA_LOG_INFO("%s: flash_attn            = %s\n",   __func__, llama_flash_attn_type_name(params.flash_attn_type));
    LLAMA_LOG_INFO("%s: kv_unified            = %s\n",   __func__, cparams.kv_unified ? "true" : "false");
    LLAMA_LOG_INFO("%s: freq_base             = %.1f\n", __func__, cparams.rope_freq_base);
    LLAMA_LOG_INFO("%s: freq_scale            = %g\n",   __func__, cparams.rope_freq_scale);
    LLAMA_LOG_INFO("%s: n_rs_seq              = %u\n",   __func__, cparams.n_rs_seq);
    LLAMA_LOG_INFO("%s: rs_replay             = %s\n",   __func__, cparams.rs_replay ? "true" : "false");
    LLAMA_LOG_INFO("%s: n_outputs_max         = %u\n",   __func__, cparams.n_outputs_max);
    LLAMA_LOG_INFO("%s: n_outputs_max_per_seq = %u\n",   __func__, cparams.n_outputs_max_per_seq);

    if (cparams.n_ctx_seq < hparams.n_ctx_train) {
        LLAMA_LOG_INFO("%s: n_ctx_seq (%u) < n_ctx_train (%u) -- the full capacity of the model will not be utilized\n",
                __func__, cparams.n_ctx_seq, hparams.n_ctx_train);
    }

    if (cparams.n_ctx_seq > hparams.n_ctx_train) {
        LLAMA_LOG_WARN("%s: n_ctx_seq (%u) > n_ctx_train (%u) -- possible training context overflow\n",
                __func__, cparams.n_ctx_seq, hparams.n_ctx_train);
    }

    {
        const int64_t max_nodes = graph_max_nodes();

        gf_res_reserve = std::make_unique<llm_graph_result>(max_nodes);
        for (auto & res : gf_res_prev) {
            res = std::make_unique<llm_graph_result>(max_nodes);
        }
    }

    if (!hparams.vocab_only) {
        // GPU backends
        for (const auto & dev : model.devices) {
            ggml_backend_t backend = ggml_backend_dev_init(dev.dev, nullptr);
            if (backend == nullptr) {
                throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev.dev)));
            }
            backends.emplace_back(backend);
        }

        // tensors of ctx_other (e.g. a shared KV cache) can be on devices that this model does not use
        if (cparams.ctx_other) {
            for (const auto & dev_other : llama_get_model(cparams.ctx_other)->devices) {
                const bool found = std::any_of(model.devices.begin(), model.devices.end(),
                        [&](const llama_device & dev) { return dev.dev == dev_other.dev; });
                if (found) {
                    continue;
                }
                ggml_backend_t backend = ggml_backend_dev_init(dev_other.dev, nullptr);
                if (backend == nullptr) {
                    throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev_other.dev)));
                }
                backends.emplace_back(backend);
            }
        }

        // add ACCEL backends (such as BLAS)
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_ACCEL) {
                ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
                if (backend == nullptr) {
                    throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev)));
                }
                backends.emplace_back(backend);
            }
        }

        // add CPU backend
        backend_cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        if (backend_cpu == nullptr) {
            throw std::runtime_error("failed to initialize CPU backend");
        }
        backends.emplace_back(backend_cpu);

        // create a list of the set_n_threads functions in the backends
        for (auto & backend : backends) {
            ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
            ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
            if (reg) {
                auto ggml_backend_set_n_threads_fn = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
                if (ggml_backend_set_n_threads_fn) {
                    set_n_threads_fns.emplace_back(backend.get(), ggml_backend_set_n_threads_fn);
                }
            }
        }

        llama_set_abort_callback(this, params.abort_callback, params.abort_callback_data);

        // graph outputs buffer
        {
            if (output_reserve(params.n_seq_max) < params.n_seq_max) {
                throw std::runtime_error("failed to reserve initial output buffer");
            }

            LLAMA_LOG_INFO("%s: %10s  output buffer size = %8.2f MiB\n", __func__,
                    ggml_backend_buffer_name    (buf_output.get()),
                    ggml_backend_buffer_get_size(buf_output.get()) / 1024.0 / 1024.0);
        }
    }

    // init the memory module
    if (!hparams.vocab_only) {
        llama_memory_params params_mem = {
            /*.type_k    =*/ params.type_k,
            /*.type_v    =*/ params.type_v,
            /*.swa_full  =*/ params.swa_full,
            /*.ctx_type  =*/ cparams.ctx_type,
            /*.mem_other =*/ llama_get_memory(cparams.ctx_other),
            /*.no_alloc  =*/ model.no_alloc(),
        };

        // LLAMA_KV_GROW: the KV caches of a target context allocate sparse buffers, mapped in steps of this many cells
        // (not a draft that reads the target, a DFlash/DSpark decoder: its cache is small)
        if (cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && !params.ctx_other && !model.no_alloc()) {
            kv_grow_step = dsv4_arch ? dsv4_kv_grow_default : GGML_PAD((uint32_t) llama_env_uint("LLAMA_KV_GROW", 0, 0, UINT32_MAX/2), 256u);
        }
        const bool kv_follow = cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP && params.ctx_other &&
            params.ctx_other->kv_grow_step > 0 && !model.no_alloc();
        llama_memory_sparse_scope sparse_scope(kv_grow_step > 0 || kv_follow);

        memory.reset(model.create_memory(params_mem, cparams));

        if (kv_grow_step > 0 && (!memory || !memory->is_sparse())) {
            LLAMA_LOG_WARN("%s: LLAMA_KV_GROW: the memory of this model cannot grow, it is allocated in full\n", __func__);
            kv_grow_step = 0;
        }
        if (kv_grow_step > 0) {
            if (cparams.n_seq_max > 1 && memory->seq_stream(0) >= 0) {
                kv_used_last_seqs.assign(cparams.n_seq_max, 0);
                // multi-stream sparse caches start unmapped (0 MiB) and map per stream on demand
            } else if (!kv_set_cap(kv_grow_step)) {
                throw std::runtime_error("failed to allocate the sparse KV cache buffers");
            }
        }
        if (kv_follow && memory && memory->is_sparse()) {
            bool ok = false;
            if (cparams.n_seq_max > 1 && memory->seq_stream(0) >= 0) {
                std::vector<uint32_t> follow_caps(cparams.n_seq_max, 0);
                for (uint32_t s = 0; s < cparams.n_seq_max; ++s) {
                    follow_caps[s] = params.ctx_other->memory->get_seq_cap((llama_seq_id) s);
                }
                ok = memory->set_caps(follow_caps);
            } else {
                ok = memory->set_cap(params.ctx_other->memory->get_cap());
            }
            if (!ok) {
                throw std::runtime_error("failed to allocate the sparse KV cache buffers");
            }
            kv_lead = params.ctx_other;
            kv_lead->kv_followers.push_back(this);
        }
    }

    // init backends
    if (!hparams.vocab_only) {
        LLAMA_LOG_DEBUG("%s: enumerating backends\n", __func__);

        backend_buft.clear();
        backend_ptrs.clear();
        backend_buf_exp_size.clear();

        for (auto & backend : backends) {
            auto * buft = ggml_backend_get_default_buffer_type(backend.get());
            auto backend_type = ggml_backend_dev_type(ggml_backend_get_device(backend.get()));

            if (backend_type == GGML_BACKEND_DEVICE_TYPE_CPU && !model.devices.empty()) {
                // use the host buffer of the first device CPU for faster transfer of the intermediate state
                const auto & dev = model.devices[0];
                auto * host_buft = ggml_backend_dev_host_buffer_type(dev.dev);
                if (host_buft) {
                    buft = host_buft;
                }
            }

            backend_buft.push_back(buft);
            backend_ptrs.push_back(backend.get());
            backend_buf_exp_size.push_back(0);
        }

        LLAMA_LOG_DEBUG("%s: backend_ptrs.size() = %zu\n", __func__, backend_ptrs.size());

        // TODO: move these checks to ggml_backend_sched
        // enabling pipeline parallelism in the scheduler increases memory usage, so it is only done when necessary
        bool pipeline_parallel =
            model.n_devices() > 1 &&
            model.n_gpu_layers() > llama_model_n_layer_offload(&model) &&
            model.split_mode() == LLAMA_SPLIT_MODE_LAYER &&
            cparams.offload_kqv &&
            !model.has_tensor_overrides() &&
            cparams.moe_cache_size == 0; // not supported by the MoE cache

        // pipeline parallelism requires support for async compute and events in all devices
        if (pipeline_parallel) {
            for (auto & backend : backends) {
                auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backend.get()));
                if (dev_type == GGML_BACKEND_DEVICE_TYPE_CPU) {
                    // ignore CPU backend
                    // TODO: should we ignore ACCEL types too?
                    continue;
                }
                auto * dev = ggml_backend_get_device(backend.get());
                ggml_backend_dev_props props;
                ggml_backend_dev_get_props(dev, &props);
                if (!props.caps.async || !props.caps.events) {
                    // device does not support async compute or events
                    pipeline_parallel = false;
                    break;
                }
            }
        }

        cparams.pipeline_parallel = pipeline_parallel;

        if (cparams.pipeline_parallel) {
            LLAMA_LOG_INFO("%s: pipeline parallelism enabled\n", __func__);
        }

        if (cparams.moe_cache_size > 0) {
            moe_cache = std::make_unique<llama_moe_cache>(model, model.no_alloc(), backend_ptrs, backend_buft, cparams.moe_cache_size, cparams.moe_cache_cpu_share);
        } else if (llama_moe_cache::required(model)) {
            throw std::runtime_error("the experts that are not in host memory need a MoE cache (moe_cache_size > 0)");
        }

        if (cparams.moe_stream_threads > 0) {
            if (moe_cache) {
                LLAMA_LOG_WARN("%s: MoE streaming is not supported together with the MoE cache, disabled\n", __func__);
            } else if (!cparams.op_offload) {
                LLAMA_LOG_WARN("%s: MoE streaming requires op offload, disabled\n", __func__);
            } else {
                llama_moe_stream_params sparams;
                sparams.n_threads = cparams.moe_stream_threads;
                sparams.resident  = cparams.moe_stream_resident;
                sparams.reserve   = cparams.moe_stream_reserve;
                sparams.policy    = cparams.moe_stream_policy;
                sparams.state     = cparams.moe_stream_state;
                sparams.pool      = cparams.moe_stream_pool;
                moe_stream = std::make_unique<llama_moe_stream>(model, backend_ptrs, sparams);
                if (!moe_stream->active()) {
                    moe_stream.reset();
                } else {
                    moe_stream->set_monitor(monitor.get());
                }
            }
        }

        // the GPU expert tier of the MoE stream (LLAMA_MOE_HOT=1), in the VRAM that decode workspace switching frees
        const bool hot_requested = moe_stream && cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && llama_env_uint("LLAMA_MOE_HOT", 0, 0, 1) != 0;
        {
            uint64_t value = llama_env_uint("LLAMA_DECODE_WORKSPACE", hot_requested ? 32 : 0, 0, UINT32_MAX);
            // a small ubatch holds the rollback tail of a sequence (n_rs_seq + 1 tokens) and more (split_equal)
            if (value > 0 && cparams.n_rs_seq > 0 && value < cparams.n_rs_seq + 2) {
                LLAMA_LOG_WARN("workspace_switch: small workspace raised from %" PRIu64 " to %u tokens (n_rs_seq = %u)\n",
                        value, cparams.n_rs_seq + 2, cparams.n_rs_seq);
                value = cparams.n_rs_seq + 2;
            }
            const uint32_t full  = std::min(cparams.n_ctx, cparams.n_ubatch);
            if (value > 0) {
                if (!cparams.causal_attn || !memory || llama_model_has_encoder(&model) || model.no_alloc()) {
                    LLAMA_LOG_WARN("workspace_switch: disabled: requires causal decoder-only inference with memory\n");
                } else if (value >= full) {
                    LLAMA_LOG_WARN("workspace_switch: disabled: limit %" PRIu64 " is not smaller than the ubatch %u\n", value, full);
                } else {
                    sched_decode_workspace = (uint32_t) value;
                    LLAMA_LOG_INFO("workspace_switch: small <= %u tokens per sequence (%u sequences), large <= %u tokens\n",
                            sched_decode_workspace, cparams.n_seq_max, full);
                }
            }
        }
        if (hot_requested && sched_decode_workspace > 0) {
            if (!model.hdmd.rot.empty() || !model.hdmd.inv.empty()) {
                LLAMA_LOG_WARN("moe_hot: disabled: rotated experts\n");
            } else {
                moe_hot_enabled = true;
                moe_hot_params.headroom        = llama_env_uint("LLAMA_MOE_HOT_HEADROOM_MIB", 256, 0, SIZE_MAX/MiB)*MiB;
                moe_hot_params.update_interval = llama_env_uint("LLAMA_MOE_HOT_UPDATE",       16, 0, UINT32_MAX);
                moe_hot_params.update_bytes    = llama_env_uint("LLAMA_MOE_HOT_UPDATE_MIB",   SIZE_MAX/MiB, 0, SIZE_MAX/MiB)*MiB;
                moe_hot_params.inflight_bytes  = llama_env_uint("LLAMA_MOE_HOT_INFLIGHT_MIB", 2048, 0, SIZE_MAX/MiB)*MiB;
                moe_hot_params.verify          = llama_env_uint("LLAMA_MOE_HOT_VERIFY",       0, 0, 1) != 0;
                moe_hot_params.spill           = llama_env_uint("LLAMA_MOE_HOT_SPILL",        1, 0, 1) != 0;
                moe_hot_params.layers          = llama_env_uint("LLAMA_MOE_HOT_LAYERS",       0, 0, 1) != 0;
                moe_hot_params.max_bytes       = llama_env_uint("LLAMA_MOE_HOT_MAX_MIB",      0, 0, SIZE_MAX/MiB)*MiB;
                // a prompt keeps the tier beside its workspace and reads its experts from it (0: released per prompt)
                moe_hot_params.shrinkable      = llama_env_uint("LLAMA_MOE_HOT_PREFILL",      1, 0, 1) != 0;
                LLAMA_LOG_INFO("moe_hot: placement: %s, %s%s; prompts %s\n", moe_hot_params.layers ? "whole layers first" : "most used experts",
                        moe_hot_params.spill ? "any GPU" : "the GPU of the layer only",
                        moe_hot_params.max_bytes ? format(", at most %zu MiB per GPU", moe_hot_params.max_bytes/MiB).c_str() : "",
                        moe_hot_params.shrinkable ? "keep the tier" : "release the tier");
            }
        } else if (hot_requested) {
            LLAMA_LOG_WARN("moe_hot: disabled: requires decode workspace switching\n");
        }

        ubatch_startup = ubatch_auto;
        ubatch_need    = ubatch_auto ? std::min<uint32_t>(cparams.n_ctx, 4096) : 0;
        ubatch_need_end = ubatch_need;
        sched_reserve();
        ubatch_startup = false;

        if (!cparams.flash_attn) {
            if (ggml_is_quantized(params.type_v)) {
                throw std::runtime_error("quantized V cache was requested, but this requires Flash Attention");
            }
        }
    }

    // Initialize the full vocabulary token ids for backend samplers.
    {
        const int n_vocab = model.vocab.n_tokens();

        sampling.token_ids_full_vocab.resize(n_vocab);
        for (int i = 0; i < n_vocab; ++i) {
            sampling.token_ids_full_vocab[i] = i;
        }
    }

    // registered last, so that a constructor that throws leaves no dangling child in the parent
    if (sched_child) {
        ctx_parent->ctx_children.push_back(this);
    }
}

llama_context::~llama_context() {
    // wait for any pending asynchronous copies into the output buffers before they are freed
    synchronize();

    if (kv_lead) {
        auto & f = kv_lead->kv_followers;
        f.erase(std::remove(f.begin(), f.end(), this), f.end());
    }
    for (auto * follower : kv_followers) {
        follower->kv_lead = nullptr;
    }

    // the MoE cache reads its counters from the devices
    moe_cache.reset();

    // the children allocate their graphs in the compute buffers of this context, they must be freed first
    GGML_ASSERT(ctx_children.empty());

    if (sched_child) {
        auto & children = ctx_parent->ctx_children;
        children.erase(std::remove(children.begin(), children.end(), this), children.end());
    }

    // when training, ggml_opt allocates extra buffers through the scheduler, so the sizes no longer match the expectation
    if (!model.no_alloc() && !opt_ctx) {
        for (size_t i = 0; i < backend_ptrs.size(); ++i) {
            ggml_backend_t             backend = backend_ptrs[i];
            ggml_backend_buffer_type_t buft    = backend_buft[i];

            const size_t size_exp = backend_buf_exp_size[i];
            const size_t size_act = ggml_backend_sched_get_buffer_size(sched.get(), backend);
            if (size_exp == size_act) {
                LLAMA_LOG_DEBUG("%s: %10s compute buffer size is %8.4f MiB, matches expectation of %8.4f MiB\n",
                    __func__, ggml_backend_buft_name(buft), size_act / (1024.0*1024.0), size_exp / (1024.0*1024.0));
            } else if ((sched_child || !ctx_children.empty()) && size_act > size_exp) {
                // shared compute buffers also fit the graphs of the parent or child contexts
                LLAMA_LOG_DEBUG("%s: %10s compute buffer size is %8.4f MiB, shared with the parent or child contexts, expectation %8.4f MiB\n",
                    __func__, ggml_backend_buft_name(buft), size_act / (1024.0*1024.0), size_exp / (1024.0*1024.0));
            } else {
                LLAMA_LOG_WARN("%s: %10s compute buffer size of %8.4f MiB, does not match expectation of %8.4f MiB\n",
                    __func__, ggml_backend_buft_name(buft), size_act / (1024.0*1024.0), size_exp / (1024.0*1024.0));
            }
        }
    }
    ggml_opt_free(opt_ctx);

    // the GGUF backs the experts of the GPU tier, no demotion; the state file still lists them
    if (moe_stream) {
        if (moe_hot) {
            moe_stream->save_state();
        }
        moe_stream->set_hot_observer(nullptr);
    }
    moe_hot.reset();
}

void llama_context::resolve_fused_ops(const llama_memory_context_i * mctx, uint32_t n_seqs) {
    const char * func = __func__;
    auto resolve = [&](const llm_fused_op_probe & probe, bool & enabled) {
        if (!enabled) {
            return;
        }

        const uint32_t n_tokens_probe = probe.n_tokens_per_seq*n_seqs;

        auto * gf = graph_reserve(n_tokens_probe, n_seqs, n_tokens_probe, mctx, true);
        if (!gf) {
            throw std::runtime_error(std::string("failed to reserve graph for ") + probe.name + " check");
        }

        bool device_mismatch = false;
        for (const auto & node : get_gf_res_reserve()->get_fused_nodes()) {
            if (node.op != probe.op) {
                continue;
            }

            GGML_ASSERT(node.il >= 0);

            ggml_backend_t backend_fused = ggml_backend_sched_get_tensor_backend(sched.get(), node.tensor);
            ggml_backend_dev_t device_fused = backend_fused ? ggml_backend_get_device(backend_fused) : nullptr;

            // TODO: make this descriptor-specific; model.dev_layer() preserves the current behavior,
            // but is still wrong for cases like --no-kv-offload.
            ggml_backend_dev_t device_layer = model.dev_layer(node.il);

            if (device_fused != device_layer) {
                LLAMA_LOG_WARN("%s: layer %d is assigned to device %s but %s "
                        "is assigned to device %s (usually due to missing support)\n",
                        func, node.il,
                        device_layer ? ggml_backend_dev_name(device_layer) : "none",
                        probe.name,
                        device_fused ? ggml_backend_dev_name(device_fused) : "none");
                device_mismatch = true;
                break;
            }
        }

        if (device_mismatch) {
            enabled = false;
            LLAMA_LOG_WARN("%s: %s not supported, set to disabled\n", func, probe.name);
        } else {
            enabled = true;
            LLAMA_LOG_INFO("%s: %s enabled\n", func, probe.name);
        }
    };

    if (cparams.auto_fa) {
        resolve(llm_fused_op_flash_attn_probe, cparams.flash_attn);
        cparams.auto_fa = false;
    }

    // the fallback attends to the whole unified cache with a dense mask
    if (cparams.auto_fkvr) {
        cparams.fused_kv_rows = cparams.flash_attn;
        resolve(llm_fused_op_flash_attn_kv_rows_probe, cparams.fused_kv_rows);
        if (cparams.fused_kv_rows && cparams.kv_unified) {
            for (const auto & node : get_gf_res_reserve()->get_fused_nodes()) {
                if (node.op == LLM_FUSED_OP_FLASH_ATTN) {
                    kv_rows_active = false;
                    break;
                }
                if (node.op == LLM_FUSED_OP_FLASH_ATTN_KV_ROWS) {
                    kv_rows_active = true;
                }
            }
        }
        cparams.auto_fkvr = false;
    }

    if (cparams.auto_fhc) {
        LLAMA_LOG_INFO("%s: resolving fused DeepSeek V4 HC support:\n", func);
        resolve(llm_fused_op_dsv4_hc_pre_probe,  cparams.fused_dsv4_hc_pre);
        resolve(llm_fused_op_dsv4_hc_comb_probe, cparams.fused_dsv4_hc_comb);
        resolve(llm_fused_op_dsv4_hc_post_probe, cparams.fused_dsv4_hc_post);
        cparams.auto_fhc = false;
    }

    if (cparams.auto_ftkm) {
        LLAMA_LOG_INFO("%s: resolving fused top-k mask support:\n", func);
        resolve(llm_fused_op_top_k_mask_probe, cparams.fused_top_k_mask);
        cparams.auto_ftkm = false;
    }

    if (cparams.auto_fcdw) {
        resolve(llm_fused_op_conv_2d_dw_probe, cparams.fused_conv_2d_dw);
        cparams.auto_fcdw = false;
    }
}

static int llama_graph_n_input_tensors(ggml_cgraph * gf) {
    std::unordered_map<const ggml_tensor *, std::vector<ggml_tensor *>> users;
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        ggml_tensor * node = ggml_graph_node(gf, i);
        if (node->flags & GGML_TENSOR_FLAG_INPUT) {
            users[node].push_back(node);
        }
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            ggml_tensor * src = node->src[j];
            if (!src) {
                break;
            }
            if (src->flags & GGML_TENSOR_FLAG_INPUT) {
                users[src].push_back(node);
            }
        }
    }

    for (const auto & [tensor, nodes] : users) {
        GGML_ASSERT(tensor->op == GGML_OP_NONE);
        for (const ggml_tensor * node : nodes) {
            LLAMA_LOG_DEBUG("%s: input tensor '%32s' [%s, ne = { %5" PRId64 ", %5" PRId64 ", %5" PRId64 ", %5" PRId64 " }] is used by node '%s' (%s)\n",
                    __func__, tensor->name, ggml_type_name(tensor->type),
                    tensor->ne[0], tensor->ne[1], tensor->ne[2], tensor->ne[3],
                    node->name, ggml_op_name(node->op));
        }
    }

    return (int) users.size();
}

void llama_context::sched_new(const sched_params & params) {
    // reusing the scheduler avoids reallocating its buffers (incl. the compute buffers)
    if (sched && params.can_reuse(sched_params_cur)) {
        LLAMA_LOG_DEBUG("%s: reusing scheduler: max_nodes = %zu (current max_nodes = %zu)\n",
                __func__, params.max_nodes, sched_params_cur.max_nodes);
        return;
    }

    // a draft context becomes a child of its parent when its first scheduler is created
    llama_context * parent = sched == nullptr ? sched_shared_parent() : nullptr;

    // the children allocate their graphs in the compute buffers of this scheduler, and a child in the ones of its parent:
    // neither is replaced (only a pipeline parallelism fallback replaces a scheduler, and both run without it)
    GGML_ASSERT(!sched || (ctx_children.empty() && !sched_child));

    ggml_backend_sched_t sched_next = parent != nullptr
        ? ggml_backend_sched_new_child(parent->sched.get(),
                backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), params.max_nodes, params.parallel, params.op_offload)
        : ggml_backend_sched_new(
                backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), params.max_nodes, params.parallel, params.op_offload);

    sched.reset(sched_next);

    ggml_backend_sched_set_copy_callback(sched.get(), sched_copy_experts, this);
    ggml_backend_sched_set_realloc_callback(sched.get(), sched_graph_realloc, this);

    if (parent != nullptr) {
        sched_child = true;

        LLAMA_LOG_INFO("%s: sharing the compute buffers of the parent context\n", __func__);

        // the first reservation can grow the shared compute buffers
        sched_sync_family();
    }

    sched_params_cur = params;
}

std::vector<std::pair<ggml_backend_t, size_t>> llama_context::moe_cache_borrow_reserve(const llama_memory_context_i * mctx) {
    std::vector<std::pair<ggml_backend_t, size_t>> res;

    const std::vector<ggml_backend_t> backends = moe_cache->borrow_backends();
    if (backends.empty()) {
        return res;
    }

    // a decode step (one token per sequence) must be a small ubatch
    const uint32_t n_tokens = moe_cache->borrow_n_tokens();
    if (n_tokens == 0) {
        LLAMA_LOG_INFO("%s: the MoE cache does not use the compute buffer: every ubatch copies the host experts to the device\n", __func__);
        return res;
    }
    if (std::min(cparams.n_ctx, cparams.n_ubatch) <= n_tokens || cparams.n_seq_max > n_tokens) {
        LLAMA_LOG_INFO("%s: the MoE cache does not use the compute buffer: needs n_ubatch > %u and n_seq_max <= %u\n", __func__, n_tokens, n_tokens);
        return res;
    }

    // the buffers of the new scheduler are still empty, so this reserve gives the size that the small ubatches need
    // a ubatch of all the sequences works with a unified KV cache and with a stream per sequence, the size grows about linearly with its tokens
    const uint32_t n_seqs     = cparams.n_seq_max;
    const uint32_t n_measured = n_tokens/n_seqs*n_seqs;
    // without allocations, the reserve gives the sizes that the buffers would have
    std::vector<size_t> sizes(backend_ptrs.size(), 0);
    if (!graph_reserve(n_measured, n_seqs, std::min(n_measured, cparams.n_outputs_max), mctx, model.no_alloc(), model.no_alloc() ? sizes.data() : nullptr)) {
        LLAMA_LOG_WARN("%s: the MoE cache does not use the compute buffer: failed to reserve a small ubatch graph\n", __func__);
        return res;
    }
    for (ggml_backend_t backend : backends) {
        const size_t ib   = std::find(backend_ptrs.begin(), backend_ptrs.end(), backend) - backend_ptrs.begin();
        const size_t size = model.no_alloc() ? sizes[ib] : ggml_backend_sched_get_buffer_size(sched.get(), backend);
        res.emplace_back(backend, (size_t) ((uint64_t) size*n_tokens/n_measured));
    }
    return res;
}

// what sched_shared_parent needs of each of the two contexts
bool llama_context::sched_shareable() const {
    // also without allocations, where the MoE cache only tells what it would keep in the compute buffers
    if (moe_cache && moe_cache->borrow_size(nullptr) > 0) {
        return false;
    }

    {
        const char * env = getenv("LLAMA_SHARE_COMPUTE_BUFFERS");
        if (env && atoi(env) == 0) {
            return false;
        }
    }

    // pipeline parallelism keeps several copies of the split inputs in flight
    return !cparams.pipeline_parallel;
}

// a context with a parent (the target of a draft context: MTP, DFlash, Eagle3, a draft model) never computes at the same
// time as it, so it can allocate its graphs in the compute buffers of the parent
llama_context * llama_context::sched_shared_parent() const {
    llama_context * parent = ctx_parent;
    if (parent == nullptr) {
        return nullptr;
    }

    // a draft graph can overwrite the experts that the parent keeps between decode steps
    if (parent->moe_cache && parent->moe_cache->borrow_active()) {
        LLAMA_LOG_INFO("%s: the MoE cache uses the parent compute buffers, not sharing them\n", __func__);
        return nullptr;
    }

    // workspace switching and ubatch_auto replace the scheduler of a context, which a shared one cannot survive
    if (sched_decode_workspace > 0 || parent->sched_decode_workspace > 0 || ubatch_auto || parent->ubatch_auto) {
        return nullptr;
    }

    if (!sched_shareable() || !parent->sched_shareable()) {
        return nullptr;
    }

    bool ok = parent->sched != nullptr && parent->backend_ptrs.size() == backend_ptrs.size();

    for (size_t i = 0; ok && i < backend_ptrs.size(); i++) {
        ok = ggml_backend_get_device(backend_ptrs[i]) == ggml_backend_get_device(parent->backend_ptrs[i]) &&
            backend_buft[i] == parent->backend_buft[i];
    }

    if (!ok) {
        LLAMA_LOG_INFO("%s: the parent context uses other backends, not sharing its compute buffers\n", __func__);
        return nullptr;
    }

    return parent;
}

void llama_context::sched_sync_family() {
    llama_context * root = sched_child ? ctx_parent : this;
    if (root != this) {
        ggml_backend_sched_synchronize(root->sched.get());
    }
    for (llama_context * child : root->ctx_children) {
        if (child != this) {
            ggml_backend_sched_synchronize(child->sched.get());
        }
    }
}

int32_t llama_context::ubatch_measure(uint32_t n_cells, uint32_t n_ubatch, ggml_backend_dev_t * devs, size_t * sizes, int32_t n_max) {
    if (!memory || !sched) {
        return -1;
    }
    const uint32_t n_ub = std::max<uint32_t>(1, std::min(n_ubatch, cparams.n_ctx));
    std::vector<size_t> sz;
    {
        llama_memory_reserve_scope scope(n_cells >= cparams.n_ctx ? 0 : n_cells);
        llama_memory_reserve_streams_scope streams_scope(sched_decode_workspace > 0 && cparams.n_seq_max > 1 ? 1 : 0);
        const auto mctx = memory->init_full();
        if (!mctx) {
            return -1;
        }
        // a prompt: of one sequence with workspace switching, see n_seqs_reserve()
        ubatch_sizes(mctx.get(), sched_decode_workspace > 0 ? 1 : cparams.n_seq_max, n_ub, sz);
        if (ced_use_split_reserve()) {
            auto * kv_dsv4 = get_kv_dsv4();
            auto mctx_dec = kv_dsv4->init_full_dec_only();
            if (!mctx_dec) {
                return -1;
            }
            const uint32_t ns_dec     = sched_decode_workspace > 0 ? 1 : std::max<uint32_t>(1, cparams.n_seq_max);
            const uint32_t dec_kv_cap = kv_dsv4->get_ced_dec_ubatch_cap();
            const uint64_t dec_tail_t = (uint64_t) kv_dsv4->get_ced_tail_cap() * ns_dec;
            const uint64_t dec_kv_t   = dec_kv_cap > 0 ? (uint64_t) dec_kv_cap * ns_dec : UINT64_MAX;
            const uint32_t dec_ub     = std::max<uint32_t>(ns_dec, (uint32_t) (std::min<uint64_t>({
                (uint64_t) n_ub, dec_tail_t, dec_kv_t }) / ns_dec) * ns_dec);
            std::vector<size_t> dec_sz(backend_ptrs.size(), 0);
            ggml_cgraph * gf_dec = graph_reserve(dec_ub, ns_dec, 1, mctx_dec.get(), true, dec_sz.data());
            if (!gf_dec) {
                return -1;
            }
            ubatch_add_cuda_scratch(gf_dec, dec_sz);
            for (size_t i = 0; i < sz.size(); ++i) {
                sz[i] = std::max(sz[i], dec_sz[i]);
            }
        }
    }
    int32_t n = 0;
    for (size_t i = 0; i < backend_ptrs.size() && n < n_max; ++i, ++n) {
        devs[n]  = ggml_backend_get_device(backend_ptrs[i]);
        sizes[n] = sz[i];
    }
    return n;
}

uint32_t llama_context::ubatch_prepare(uint32_t n_tokens, bool media, bool pass) {
    const uint32_t ns = n_seqs_reserve();
    // a batch of the decode workspace has no prompt ubatch, and must not count as a small batch of the GPU tier; nor
    // has a short batch, which runs in the decode workspace with the tier (short_batch)
    if (!ubatch_auto || cparams.training || n_tokens == 0 || (sched_decode_workspace > 0 && n_tokens <= sched_decode_workspace * ns)) {
        return 0;
    }
    n_tokens = std::min(n_tokens, cparams.n_batch);
    if (short_batch(n_tokens, media)) {
        return 0;
    }
    struct probe_scope {
        llama_context & ctx;
        probe_scope(llama_context & ctx, uint32_t rows) : ctx(ctx) { ctx.ubatch_probe = true; ctx.ubatch_pass_rows = rows; }
        ~probe_scope() { ctx.ubatch_probe = false; ctx.ubatch_pass_rows = 0; }
    } scope(*this, pass ? n_tokens : 0);
    if (!sched_reserve_for_batch(n_tokens, media, false, false, ns)) {
        return 0;
    }
    return cparams.n_ubatch;
}

uint32_t llama_context::ubatch_reserved(uint32_t * n_seqs) const {
    const bool held = ubatch_auto && !cparams.training && ubatch_res_valid && !ubatch_startup && !sched_workspace_small &&
        !sched_need_reserve;
    if (n_seqs) {
        *n_seqs = held ? ubatch_res_seqs : 0;
    }
    return held ? cparams.n_ubatch : 0;
}

bool llama_context::kv_set_cap(uint32_t n_cells) {
    const int64_t t_start_us = ggml_time_us();
    const uint32_t cap = memory->get_cap();
    if (!memory->set_cap(n_cells)) {
        return false;
    }
    const uint32_t res = memory->get_cap();
    // the followers map the same cells, back to the old cells (which only unmaps) when one cannot
    for (size_t i = 0; i < kv_followers.size(); ++i) {
        llama_memory_i * mem = kv_followers[i]->memory.get();
        if (!mem->set_cap(std::max(res, mem->get_cells_end()))) {
            for (size_t j = 0; j < i; ++j) {
                kv_followers[j]->memory->set_cap(cap);
            }
            memory->set_cap(cap);
            return false;
        }
    }
    kv_log_cap(cap, res, t_start_us, true, "");
    ubatch_cache_epoch++;
    ubatch_query_budget_changed();
    return true;
}

bool llama_context::kv_set_caps(const std::vector<uint32_t> & seq_caps) {
    const int64_t t_start_us = ggml_time_us();
    const uint32_t cap = memory->get_cap();
    std::vector<uint32_t> old_caps(cparams.n_seq_max, 0);
    for (uint32_t s = 0; s < cparams.n_seq_max; ++s) {
        old_caps[s] = memory->get_seq_cap((llama_seq_id) s);
    }
    if (!memory->set_caps(seq_caps)) {
        return false;
    }
    const uint32_t res = memory->get_cap();
    for (size_t i = 0; i < kv_followers.size(); ++i) {
        llama_memory_i * mem = kv_followers[i]->memory.get();
        if (!mem->set_caps(seq_caps)) {
            for (size_t j = 0; j < i; ++j) {
                kv_followers[j]->memory->set_caps(old_caps);
            }
            memory->set_caps(old_caps);
            return false;
        }
    }
    kv_log_cap(cap, res, t_start_us, true, "");
    ubatch_cache_epoch++;
    ubatch_query_budget_changed();
    return true;
}

void llama_context::kv_log_cap(uint32_t from, uint32_t to, int64_t t_start_us, bool followers, const char * what) const {
    if (from == to) {
        return;
    }
    std::string mem;
    for (const auto & [buft, bytes] : kv_bytes(std::min(from, to), std::max(from, to), followers)) {
        mem += format("%s%s %c%.0f MiB", mem.empty() ? "" : ", ", ggml_backend_buft_name(buft), to > from ? '+' : '-', bytes/1048576.0);
    }
    if (t_start_us > 0) {
        mem += format("%s%.0f ms", mem.empty() ? "" : ", ", (ggml_time_us() - t_start_us)/1000.0);
    }
    monitor_kv();
    if (monitor->on(LLAMA_MONITOR_TOPIC_TIMELINE)) {
        const int64_t now = ggml_time_us();
        monitor->emit(LLAMA_MONITOR_EV_KV_GROW, to < from ? 1 : 0, t_start_us > 0 ? t_start_us : now, t_start_us > 0 ? now - t_start_us : 0, (int32_t) from, (int32_t) to);
    }
    LLAMA_LOG_INFO("kv_grow: %s%s%u -> %u of %u cells mapped%s (%s)\n", kv_lead ? log_name() : "", kv_lead ? ": " : "",
            from, to, cparams.n_ctx_seq, what, mem.c_str());
}

std::map<ggml_backend_buffer_type_t, int64_t> llama_context::kv_bytes(uint64_t from, uint64_t to, bool followers) const {
    std::map<ggml_backend_buffer_type_t, int64_t> res;
    if (!memory || to <= from) {
        return res;
    }
    std::map<ggml_backend_buffer_type_t, size_t> cell_bytes;
    memory->get_cell_bytes(cell_bytes);
    for (const auto * follower : kv_followers) {
        if (followers) {
            follower->memory->get_cell_bytes(cell_bytes);
        }
    }
    for (const auto & [buft, n] : cell_bytes) {
        res[buft] = (int64_t) ((to - from)*n);
    }
    return res;
}

void llama_context::kv_grow(uint32_t n_tokens, bool small) {
    const uint32_t step  = kv_lead ? kv_lead->kv_grow_step  : kv_grow_step;
    const uint32_t ahead = kv_lead ? kv_lead->kv_grow_ahead : kv_grow_ahead;
    if (step == 0 || cparams.training || !memory) {
        return;
    }
    if (cparams.n_seq_max > 1 && memory->seq_stream(0) >= 0) {
        const uint32_t n_seq = cparams.n_seq_max;
        if (!kv_lead && kv_used_last_seqs.size() != n_seq) {
            kv_used_last_seqs.assign(n_seq, 0);
        }
        std::vector<uint32_t> used(n_seq, 0);
        std::vector<uint32_t> cur_cap(n_seq, 0);
        std::vector<uint32_t> add(n_seq, 0);
        std::vector<bool>     active(n_seq, false);
        bool any_active = false;
        for (uint32_t s = 0; s < n_seq; ++s) {
            used[s]    = memory->get_seq_cells_end((llama_seq_id) s);
            cur_cap[s] = memory->get_seq_cap((llama_seq_id) s);
            if (kv_seq_tok && s < kv_seq_tok->size() && (*kv_seq_tok)[s] > 0) {
                active[s]  = true;
                add[s]     = (*kv_seq_tok)[s];
                any_active = true;
            }
        }
        if (!any_active && !ubatch_seqs.empty()) {
            // ubatch_prepare(): n_tokens are the rows of the pass, each prompt takes its share (with its padding, which
            // takes cells too: split_equal_pad)
            const uint32_t n_per = (n_tokens + (uint32_t) ubatch_seqs.size() - 1)/(uint32_t) ubatch_seqs.size();
            for (const llama_seq_id s : ubatch_seqs) {
                if (s >= 0 && (uint32_t) s < n_seq) {
                    active[s]  = true;
                    add[s]     = n_per;
                    any_active = true;
                }
            }
        }
        if (!any_active) {
            active[0] = true;
            add[0]    = n_tokens;
        }
        int32_t min_strm = INT32_MAX;
        int32_t max_strm = -1;
        uint64_t active_max = 0;
        bool active_fewer = false;
        for (uint32_t s = 0; s < n_seq; ++s) {
            if (!active[s]) {
                continue;
            }
            const int32_t strm = memory->seq_stream((llama_seq_id) s);
            min_strm = std::min(min_strm, strm);
            max_strm = std::max(max_strm, strm);
            active_max = std::max<uint64_t>(active_max, (uint64_t) used[s] + add[s]);
            if (!kv_lead) {
                active_fewer = active_fewer || used[s] < kv_used_last_seqs[s];
            }
        }
        // Attention views every stream in [min_strm, max_strm] up to get_n_kv (256-padded active_max).
        const uint32_t active_need = (uint32_t) std::min<uint64_t>(
                cparams.n_ctx_seq, std::max<uint64_t>(256u, GGML_PAD(active_max, 256u)));
        const uint32_t active_target = (uint32_t) std::min<uint64_t>(
                cparams.n_ctx_seq, std::max<uint64_t>(step, GGML_PAD(active_max + ahead, (uint64_t) step)));

        if (kv_lead) {
            bool need_grow = false;
            std::vector<uint32_t> want(n_seq, 0);
            for (uint32_t s = 0; s < n_seq; ++s) {
                const int32_t strm = memory->seq_stream((llama_seq_id) s);
                const bool in_span = strm >= min_strm && strm <= max_strm;
                if (in_span && cur_cap[s] < active_need) {
                    need_grow = true;
                }
                want[s] = in_span ? std::max(cur_cap[s], active_target) : cur_cap[s];
            }
            if (!need_grow) {
                return;
            }
            if (hot_ctx()) {
                std::map<ggml_backend_buffer_type_t, size_t> cell_bytes;
                memory->get_cell_bytes(cell_bytes);
                int64_t d_cells = 0;
                for (uint32_t s = 0; s < n_seq; ++s) {
                    d_cells += want[s] - cur_cap[s];
                }
                std::map<ggml_backend_buffer_type_t, int64_t> kv;
                for (const auto & [buft, n] : cell_bytes) {
                    kv[buft] = d_cells*(int64_t) n;
                }
                moe_hot_room(kv);
            } else {
                kv_lead->moe_hot_release();
            }
            const int64_t t_start_us = ggml_time_us();
            const uint32_t cap = memory->get_cap();
            if (!memory->set_caps(want)) {
                LLAMA_LOG_WARN("%s: kv_grow: cannot map cells of the %s context\n", __func__, log_name());
            }
            kv_log_cap(cap, memory->get_cap(), t_start_us, false, "");
            return;
        }

        std::vector<uint32_t> want(n_seq, 0);
        uint64_t cur_tot = 0, want_tot = 0;
        for (uint32_t s = 0; s < n_seq; ++s) {
            const int32_t strm = memory->seq_stream((llama_seq_id) s);
            const bool in_span = strm >= min_strm && strm <= max_strm;
            if (in_span) {
                want[s] = (!small && active_fewer) ? active_target : std::max(cur_cap[s], active_target);
            } else if (used[s] == 0) {
                want[s] = 0;
            } else {
                const uint32_t keep = (uint32_t) std::min<uint64_t>(cparams.n_ctx_seq, GGML_PAD((uint64_t) used[s], 256u));
                want[s] = small ? std::max(cur_cap[s], keep) : keep;
            }
            cur_tot  += cur_cap[s];
            want_tot += want[s];
        }
        bool grows = false;
        for (uint32_t s = 0; s < n_seq; ++s) {
            grows = grows || want[s] > cur_cap[s];
        }
        kv_used_last_seqs = used;
        if (want == cur_cap) {
            return;
        }
        // a shrinkable GPU tier gives back what the new cells need, else it is rebuilt after the cells are mapped:
        // they do not take its headroom
        const bool keep = moe_hot && moe_hot_params.shrinkable;
        if (grows && keep) {
            std::map<ggml_backend_buffer_type_t, size_t> cell_bytes, seq_bytes;
            memory->get_cell_bytes(cell_bytes);
            for (const auto * follower : kv_followers) {
                follower->memory->get_cell_bytes(cell_bytes);
            }
            memory->get_seq_bytes(seq_bytes);
            int64_t d_cells = 0, d_seqs = 0;
            for (uint32_t s = 0; s < n_seq; ++s) {
                if (want[s] > cur_cap[s]) {
                    d_cells += want[s] - cur_cap[s];
                    d_seqs  += !memory->get_seq_mapped((llama_seq_id) s);
                }
            }
            std::map<ggml_backend_buffer_type_t, int64_t> kv;
            for (const auto & [buft, n] : cell_bytes) {
                kv[buft] += d_cells*(int64_t) n;
            }
            for (const auto & [buft, n] : seq_bytes) {
                kv[buft] += d_seqs*(int64_t) n;
            }
            moe_hot_room(kv);
        }
        if ((grows && moe_hot && !keep) || (!kv_set_caps(want) && want_tot > cur_tot)) {
            kv_cap_pending_seqs = std::move(want);
            if (moe_hot && !keep) {
                moe_hot_drop = true;
            }
            sched_workspace_recreate = true;
            sched_need_reserve = true;
        }
        return;
    }
    const uint32_t cap  = memory->get_cap();
    const uint32_t used = memory->get_cells_end();
    if (kv_lead) {
        const uint32_t need = (uint32_t) std::min<uint64_t>(
                cparams.n_ctx_seq, std::max<uint64_t>(256u, GGML_PAD((uint64_t) used + n_tokens, 256u)));
        if (need <= cap) {
            return;
        }
        const uint32_t target = (uint32_t) std::min<uint64_t>(
                cparams.n_ctx_seq, std::max<uint64_t>(step, GGML_PAD((uint64_t) used + n_tokens + ahead, (uint64_t) step)));
        if (hot_ctx()) {
            moe_hot_room(kv_bytes(cap, target, false));
        } else {
            kv_lead->moe_hot_release();
        }
        const int64_t t_start_us = ggml_time_us();
        if (!memory->set_cap(target)) {
            LLAMA_LOG_WARN("%s: kv_grow: cannot map %u cells of the %s context\n", __func__, target, log_name());
        }
        kv_log_cap(cap, memory->get_cap(), t_start_us, false, "");
        return;
    }
    // fewer cells in use than at the previous batch: a new prompt (or a shorter one), which may give back cells
    const bool fewer = used < kv_used_last;
    kv_used_last = used;
    // a prompt maps the cells of each batch as it reaches them: ubatch_auto plans the memory of its later batches
    const uint64_t want = (uint64_t) used + n_tokens + ahead;
    const uint32_t target = (uint32_t) std::min<uint64_t>(cparams.n_ctx_seq, GGML_PAD(want, (uint64_t) step));
    // within a prompt or a generation the cells only grow: a short batch (the server cuts one before a checkpoint)
    // does not give back the cells of the next one
    if (target == cap || (target < cap && (small || !fewer))) {
        return;
    }
    // the workspace, and the GPU tier with it, make room: a shrinkable tier gives back what the cells need, else it
    // is rebuilt after the cells are mapped
    const bool keep = moe_hot && moe_hot_params.shrinkable;
    if (target > cap && keep) {
        moe_hot_room(kv_bytes(cap, target));
    }
    if ((target > cap && moe_hot && !keep) || (!kv_set_cap(target) && target > cap)) {
        kv_cap_pending = target;
        if (moe_hot && !keep) {
            moe_hot_drop = true;
        }
        sched_workspace_recreate = true;
        sched_need_reserve = true;
    }
}

bool llama_context::kv_grow_due(llama_seq_id seq_id) const {
    if (kv_grow_step == 0 || cparams.training || !memory || seq_id < 0 || (uint32_t) seq_id >= cparams.n_seq_max) {
        return false;
    }
    const uint64_t end    = (uint64_t) memory->get_seq_cells_end(seq_id) + std::max(1u, sched_decode_workspace) + kv_grow_ahead;
    const uint64_t target = std::min<uint64_t>(cparams.n_ctx_seq, std::max<uint64_t>(kv_grow_step, GGML_PAD(end, (uint64_t) kv_grow_step)));
    return target > memory->get_seq_cap(seq_id);
}

uint64_t llama_context::cells_used(bool prompt) const {
    if (!memory) {
        return 0;
    }
    // the cells up to the last position: the first position of a memory can be that of a part that keeps fewer
    // cells (the recurrent part of a hybrid memory, the raw window of DSV4)
    // a prompt attends to the cells of its own sequence, and to all cells in use of a unified KV cache (cells end). with
    // a stream per sequence only to those of its own stream: the other slots do not count, however long they are
    uint64_t used = 0;
    if (prompt && cparams.n_seq_max > 1 && !ubatch_seqs.empty()) {
        for (const llama_seq_id s : ubatch_seqs) {
            used = std::max<uint64_t>(used, (uint64_t) (memory->seq_pos_max(s) + 1));
        }
        if (memory->seq_stream(ubatch_seqs[0]) >= 0) {
            return used;
        }
    } else {
        for (uint32_t s = 0; s < cparams.n_seq_max; ++s) {
            const llama_pos p1 = memory->seq_pos_max(s);
            if (p1 >= 0) {
                used += (uint64_t) p1 + 1;
            }
        }
    }
    return std::max<uint64_t>(used, memory->get_cells_end());
}

const char * llama_context::log_name() const {
    return cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP ? "mtp" : cparams.ctx_other ? "draft" : "main";
}

void llama_context::prefill_end() {
    if (!prefill.active) {
        return;
    }
    prefill.active = false;
    uint64_t n_tokens = 0;
    uint32_t n_ubatch = 0;
    std::string ubs;
    for (const auto & [n, k] : prefill.ubatches) {
        n_tokens += (uint64_t) n*k;
        n_ubatch += k;
        ubs += format("%s%u%s", ubs.empty() ? "" : ", ", n, k > 1 ? format(" x%u", k).c_str() : "");
    }
    if (n_ubatch == 0) {
        return;
    }
    std::string kv;
    if (kv_grow_step > 0 && memory) {
        kv = format(", KV %u of %u cells mapped", memory->get_cap(), cparams.n_ctx_seq);
    }
    LLAMA_LOG_INFO("%s: prefill: %llu tokens from cell %llu in %u ubatches (%s), %d reservations in %.1f s%s, %.1f s\n",
            __func__, (unsigned long long) n_tokens, (unsigned long long) prefill.n_from, n_ubatch, ubs.c_str(),
            prefill.n_res, prefill.t_res/1000.0, kv.c_str(), (ggml_time_us() - prefill.t_start)/1e6);
    if (monitor->on(LLAMA_MONITOR_TOPIC_TIMELINE)) {
        monitor->emit(LLAMA_MONITOR_EV_PREFILL, 1, prefill.t_start, ggml_time_us() - prefill.t_start, (int32_t) n_tokens, (int32_t) n_ubatch, 0, 0, (int64_t) prefill.n_from);
    }
    prefill.ubatches.clear();

}

// the rows of the ubatches the rest of the prompt needs: its tokens, but DSV4 and the llm_arch_np_streams archs run the
// prompts of sequences in streams of their own side by side, each padded to the longest (llama_batch_allocr::split_equal_pad)
uint64_t llama_context::rows_left(uint64_t used) const {
    const uint64_t left = ubatch_need_tok > used ? ubatch_need_tok - used : 0;
    if ((!get_kv_dsv4() && !llm_arch_np_streams(model.arch)) || ubatch_seq_ends.size() < 2 || ubatch_seqs.empty() || memory->seq_stream(ubatch_seqs[0]) < 0) {
        return left;
    }
    uint64_t n = 0;
    uint64_t longest = 0;
    for (size_t i = 0; i < ubatch_seqs.size(); ++i) {
        const uint64_t pos = (uint64_t) (memory->seq_pos_max(ubatch_seqs[i]) + 1);
        if (ubatch_seq_ends[i] > pos) {
            n++;
            longest = std::max<uint64_t>(longest, ubatch_seq_ends[i] - pos);
        }
    }
    return n > 1 ? std::max(left, n*longest) : left;
}

bool llama_context::sched_reserve_for_batch(uint32_t n_tokens, bool media, bool startup_probe, bool force_large, uint32_t n_seqs, uint32_t n_tokens_grow, uint32_t max_seq_tok) {
    const uint32_t n_grow = n_tokens_grow == UINT32_MAX ? n_tokens : n_tokens_grow;
    const uint32_t ns_eff = std::max(1u, n_seqs);
    const uint32_t eff_seq_tok = max_seq_tok > 0 ? max_seq_tok : (n_tokens + ns_eff - 1) / ns_eff;
    const bool small_ws = !force_large && !startup_probe && sched_decode_workspace > 0 && !cparams.training &&
        n_tokens <= sched_decode_workspace*ns_eff && eff_seq_tok <= sched_decode_workspace;
    // a short batch beyond it, on the CPU path of the stream with a kept tier, runs there too (the workspace grows)
    const uint32_t short_rows = std::max(n_tokens, ns_eff*eff_seq_tok);
    const bool short_b = !small_ws && !force_large && !startup_probe && short_batch(short_rows, media);
    const bool small = small_ws || short_b;
    const bool probe_maps = startup_probe && !get_kv_dsv4() && memory && cparams.n_seq_max > 1 &&
        (kv_grow_step > 0 || kv_lead) && memory->seq_stream(0) >= 0;
    if (!startup_probe || probe_maps) {
        kv_grow(n_grow, small);
        // the graphs were reserved for fewer mapped cells than the batch can attend to now
        if (sched_res_cap > 0 && memory && memory->get_max_stream_cap() > sched_res_cap) {
            sched_need_reserve = true;
        }
    }
    if (!small) {
        moe_hot_attempted = false;
    }
    // the prefill log: a prompt runs until the first small batch, or until a prompt that starts on fewer cells
    if (ubatch_auto && sched_decode_workspace > 0 && !startup_probe && !cparams.training) {
        const uint64_t used = cells_used(true);
        if (small || (prefill.active && used < prefill.n_last)) {
            prefill_end();
        }
        if (!small && !prefill.active) {
            prefill = {};
            prefill.active  = true;
            prefill.t_start = ggml_time_us();
            prefill.n_from  = used;
            if (monitor->on(LLAMA_MONITOR_TOPIC_TIMELINE)) {
                monitor->emit(LLAMA_MONITOR_EV_PREFILL, 0, prefill.t_start, 0, 0, 0, 0, 0, (int64_t) used);
            }
        }
        prefill.n_last = used;
    }
    // a batch with media embeddings is a prompt, also when small: the projector may still hold its memory
    moe_hot_n_small = small && !media ? moe_hot_n_small + (moe_hot_n_small < 2) : 0;

    // with the GPU tier, the small batches (draft verification) take the CPU path of the stream
    // built from the second small batch in a row
    const bool hot = small && !media && moe_hot_enabled && loras->empty() &&
        (moe_hot || (!moe_hot_attempted && moe_hot_n_small >= 2));
    if (moe_stream && moe_stream->set_hot_cpu_max(hot ? sched_decode_workspace * cparams.n_seq_max : 0)) {
        sched_workspace_recreate = true;
        sched_need_reserve = true;
    }
    // a prompt keeps a shrinkable tier: it computes without it (its batches copy the experts the tier holds), and
    // the tier gives back the memory of the prompt workspace (moe_hot_fit)
    if (moe_hot && hot != moe_hot_graph) {
        if (!hot && !moe_hot_params.shrinkable) {
            moe_hot_drop = true;
        }
        sched_workspace_recreate = true;
        sched_need_reserve = true;
    }
    moe_hot_graph = hot;
    if (small != sched_workspace_small) {
        sched_workspace_small = small;
        sched_workspace_recreate = true;
        sched_need_reserve = true;
        ubatch_query_cache_clear();
        if (small) {
            sched_small_seqs = std::min(cparams.n_seq_max, std::max(1u, n_seqs));
            if (short_b) {
                sched_small_tokens = std::max(sched_small_tokens, GGML_PAD(short_rows, 64u));
            }
        } else if (ubatch_seqs.empty() && !get_kv_dsv4()) {
            const uint32_t new_large = std::min(cparams.n_seq_max, std::max(1u, n_seqs));
            if (new_large > sched_large_seqs) {
                sched_large_seqs = new_large;
            }
        }
    } else if (small) {
        small_seqs_grow(n_seqs);
        if (short_b) {
            small_tokens_grow(short_rows);
        }
    } else if (sched_decode_workspace > 0 && ubatch_seqs.empty() && !get_kv_dsv4()) {
        const uint32_t new_large = std::min(cparams.n_seq_max, std::max(1u, n_seqs));
        if (new_large > sched_large_seqs) {
            sched_large_seqs = new_large;
            sched_workspace_recreate = true;
            sched_need_reserve = true;
        }
    }

    // ubatch_auto: the prompt workspace plans for the cells after this batch, rounded up, and covers the next batches
    // of the prompt (up to the hint of the whole prompt) as long as the same ubatch fits: the early batches of a long
    // prompt attend to fewer cells and get a larger ubatch than its end allows. reserved again when it no longer
    // covers the batch, or when the cells in use went down (a new prompt)
    if (ubatch_auto && !small && !cparams.training) {
        uint32_t need     = ubatch_hint;
        uint32_t need_end = ubatch_hint;
        uint64_t used     = 0;
        if (memory) {
            used = cells_used(true);
            // with several positions per embedding (M-RoPE), the positions can count fewer cells than the tokens: only
            // the hint of the whole prompt bounds them. of one sequence, cells_used() counts the cells
            const bool pos_cells = model.hparams.n_pos_per_embd() == 1 || cparams.n_seq_max == 1;
            const uint32_t ns_b  = std::max<uint32_t>(1, std::max(n_seqs, n_seqs_reserve()));
            const uint32_t n_step = (cparams.n_seq_max > 1 && memory->seq_stream(0) >= 0)
                ? (n_grow + ns_b - 1) / ns_b
                : n_grow;
            uint64_t now = (ubatch_hint > 0 && used <= ubatch_hint)
                ? std::min<uint64_t>(used + n_step, ubatch_hint)
                : (used + n_step);
            if (n_grow > 0 && !ubatch_seqs.empty() && ubatch_seq_ends.size() == ubatch_seqs.size() && memory->seq_stream(ubatch_seqs[0]) >= 0) {
                // each prompt up to its own end, as the server asks llama_ubatch_query() for a pass: the padding of a
                // short one is not attended to
                now = used;
                for (size_t i = 0; i < ubatch_seqs.size(); ++i) {
                    const uint64_t pos = (uint64_t) (memory->seq_pos_max(ubatch_seqs[i]) + 1);
                    now = std::max(now, std::min<uint64_t>(pos + std::max(n_step, max_seq_tok), ubatch_seq_ends[i]));
                }
            }
            const uint64_t end   = std::max<uint64_t>(ubatch_hint, now);
            ubatch_need_tok = end;
            if (pos_cells) {
                need     = (uint32_t) std::min<uint64_t>(now, UINT32_MAX);
                need_end = (uint32_t) std::min<uint64_t>(end, UINT32_MAX);
            } else {
                need     = ubatch_hint > 0 ? (uint32_t) std::min<uint64_t>(end, UINT32_MAX) : UINT32_MAX;
                need_end = need;
            }
        }
        const uint32_t need_kv = model.arch == LLM_ARCH_GLM_LOOP ? std::min<uint32_t>(need, cparams.n_ctx) : 0;
        const uint32_t step = 4096;
        auto pad_cells = [&](uint32_t n) {
            return n >= cparams.n_ctx || GGML_PAD(n, step) >= cparams.n_ctx ? 0 : GGML_PAD(n, step);
        };
        need     = pad_cells(need);
        need_end = need == 0 ? 0 : pad_cells(need_end);

        // a non-causal batch must stay in one ubatch
        uint32_t need_min = media ? ubatch_min_embd : 0;
        if (!cparams.causal_attn) {
            need_min = std::max(need_min, n_tokens);
        }

        // the last two batches of a prompt: the server cuts the first one an ubatch before the end (a checkpoint), so a
        // reservation that does not reach the end plans for it before that cut. a smaller ubatch of the end after the
        // cut would leave a short batch
        const bool tail = dsv4_swa_rollback_window() == 0 && ubatch_res_valid && ubatch_res_cells != 0 &&
            (need_end == 0 || need_end > ubatch_res_cells) &&
            ubatch_need_tok <= used + 2*(uint64_t) cparams.n_ubatch;
        const bool covered = ubatch_res_valid && used >= ubatch_res_used && !tail && ubatch_res_seqs == n_seqs_reserve() &&
            (ubatch_res_cells == 0 || (need > 0 && need <= ubatch_res_cells)) &&
            (ubatch_res_kv == 0 || (need_kv > 0 && kv_step_cells(need_kv) <= kv_step_cells(ubatch_res_kv))) &&
            cparams.n_ubatch >= std::min(need_min, ubatch_max) &&
            (!ubatch_res_short || std::max<uint64_t>(rows_left(used), n_tokens) <= cparams.n_ubatch);
        if (sched_need_reserve || !covered) {
            if (!sched_need_reserve) {
                LLAMA_LOG_DEBUG("%s: ubatch_auto: the prompt needs %s cells (reserved: %s), reserving again\n", __func__,
                        need > 0 ? std::to_string(need).c_str() : "all",
                        ubatch_res_cells > 0 ? std::to_string(ubatch_res_cells).c_str() : "all");
                // with workspace switching, the old buffers are freed first, so that the new ones can take their memory
                sched_workspace_recreate = sched_workspace_recreate || sched_decode_workspace > 0;
                sched_need_reserve = true;
            }
            ubatch_need      = need;
            ubatch_need_kv   = need_kv;
            ubatch_need_end  = need_end;
            ubatch_need_min  = need_min;
            ubatch_need_plan = !ubatch_res_valid || used < ubatch_res_used;
            ubatch_need_used = used;
            // at least n_tokens (e.g. CED decoder flush or SWA replay whose tokens are already counted in used)
            ubatch_need_left = memory && n_tokens > 0 ? std::max<uint64_t>(rows_left(used), n_tokens) : 0;
        }
    }

    // falls back to the streamed experts: the tier is released with the workspace
    auto drop_hot = [&](const char * what, const std::exception & e) {
        LLAMA_LOG_WARN("moe_hot: %s failed (%s), using the streamed experts\n", what, e.what());
        moe_stream->set_hot_cpu_max(0);
        moe_hot_drop = true;
        sched_workspace_recreate = true;
        sched_need_reserve = true;
        sched_reserve();
    };

    // release leader GPU tier before a follower allocates or expands its workspace (a shrinkable one gives back what
    // the workspace needs, moe_hot_fit)
    if (kv_lead && sched_need_reserve && !hot_ctx()) {
        kv_lead->moe_hot_release();
    }

    try {
        sched_reserve();

        if (hot && !moe_hot && moe_stream->cpu_batch(n_tokens)) {
            moe_hot_attempted = true;
            synchronize();
            try {
                auto tier = std::make_unique<llama_moe_hot>(model, backend_ptrs, *moe_stream, moe_hot_params);
                if (tier->empty()) {
                    tier.reset();
                    moe_stream->set_hot_cpu_max(0);
                }
                {
                    std::lock_guard<std::mutex> lk(mon_hot_mtx);
                    moe_hot = std::move(tier);
                }
                std::fill(std::begin(mon_hot_prev), std::end(mon_hot_prev), 0); // a new tier counts from zero
                mon_hot_epoch = monitor->epoch();
                sched_workspace_recreate = true;
                sched_need_reserve = true;
                sched_reserve();
                if (moe_hot) {
                    moe_stream->set_hot_observer(moe_hot.get());
                }
            } catch (const std::exception & e) {
                drop_hot("activation", e);
            }
        }

        // the transfers of the tier run in the background, between batches only their results are published. none
        // starts in a prompt: the tier is not the observer of its batches, whose CPU path would cache the experts that
        // a transfer is moving out of the tier
        if (moe_hot && moe_hot_graph && moe_stream->cpu_batch(n_tokens)) {
            synchronize();
            try {
                if (moe_hot->update_due()) {
                    moe_hot->update(*moe_stream);
                }
                if (moe_hot->tick(*moe_stream)) {
                    sched_need_reserve = true;
                    sched_reserve();
                }
                monitor_hot();
            } catch (const std::exception & e) {
                drop_hot("update", e);
            }
        }
        return true;
    } catch (const std::exception & e) {
        // the old workspace was released: retry the reservation before any later graph
        sched_need_reserve = true;
        sched_workspace_recreate = true;
        LLAMA_LOG_ERROR("workspace_switch: reservation failed: %s\n", e.what());
        return false;
    }
}

size_t llama_context::moe_stream_shrink(size_t bytes) {
    synchronize();
    if (moe_hot && moe_stream && moe_hot->drain(*moe_stream)) {
        sched_need_reserve = true;
    }
    return moe_stream ? moe_stream->shrink_cache(bytes) : 0;
}

size_t llama_context::moe_stream_grow() {
    return moe_stream ? moe_stream->grow_cache() : 0;
}

size_t llama_context::moe_stream_fill(size_t bytes) {
    if (!moe_stream) {
        return 0;
    }
    synchronize();
    if (moe_hot && moe_hot->drain(*moe_stream)) {
        sched_need_reserve = true;
    }
    return moe_stream->fill_free(bytes);
}

void llama_context::moe_hot_release() {
    moe_hot_attempted = false;
    if (!moe_hot) {
        return;
    }
    synchronize();
    moe_hot_drop = true;
    sched_workspace_recreate = true;
    sched_need_reserve = true;
    // release leader GPU tier before a follower allocates or expands its workspace
    if (kv_lead && sched_need_reserve) {
        kv_lead->moe_hot_release();
    }

    try {
        sched_reserve();
    } catch (const std::exception & e) {
        sched_need_reserve = true;
        sched_workspace_recreate = true;
        LLAMA_LOG_ERROR("workspace_switch: reservation failed: %s\n", e.what());
    }
}

size_t llama_context::moe_hot_bytes() const {
    size_t n = 0;
    for (ggml_backend_t backend : backend_ptrs) {
        n += moe_hot ? moe_hot->device_bytes(ggml_backend_get_device(backend)) : 0;
    }
    return n;
}

bool llama_context::moe_hot_is_warming() const {
    if (!moe_hot_enabled) {
        return false;
    }
    if (!moe_hot) {
        return !moe_hot_attempted;
    }
    return moe_hot->warming();
}

bool llama_context::small_seqs_grow(uint32_t n_seqs) {
    n_seqs = std::min(cparams.n_seq_max, std::max(1u, n_seqs));
    if (sched_decode_workspace == 0 || !sched_workspace_small || n_seqs <= sched_small_seqs) {
        return false;
    }
    LLAMA_LOG_INFO("workspace_switch: the decode workspace grows from %u to %u sequences\n", sched_small_seqs, n_seqs);
    sched_small_seqs = n_seqs;
    // the tier holds the free memory the larger workspace needs: a kept one gives it back (moe_hot_fit)
    if (moe_hot && !moe_hot_params.shrinkable) {
        moe_hot_drop = true;
    }
    sched_small_fit = true;
    sched_workspace_recreate = true;
    sched_need_reserve = true;
    return true;
}

bool llama_context::short_batch(uint32_t n_rows, bool media) const {
    return n_rows > 0 && !media && n_rows <= short_batch_max();
}

uint32_t llama_context::short_batch_max() const {
    if (sched_decode_workspace == 0 || cparams.training || !moe_hot || !moe_hot_params.shrinkable || !loras->empty() || !moe_stream) {
        return 0;
    }
    // the limit such a batch runs with (sched_reserve_for_batch), also while a prompt workspace without it is in place
    return (uint32_t) std::min<int64_t>(moe_stream->cpu_batch_max(sched_decode_workspace * cparams.n_seq_max), cparams.n_batch);
}

uint32_t llama_context::cpu_batch_max() const {
    if (!moe_stream || cparams.training) {
        return 0;
    }
    return (uint32_t) std::min<int64_t>(moe_stream->cpu_batch_max(0), cparams.n_batch);
}

void llama_context::seq_stream_swap(llama_seq_id seq_id_a, llama_seq_id seq_id_b) {
    if (!memory || seq_id_a == seq_id_b) {
        return;
    }
    // the rows move through host memory: the last decode must be done
    synchronize();
    int64_t d_cells = 0;
    if (memory->is_sparse() && memory->seq_stream(seq_id_a) >= 0) {
        // at most each stream maps the cells in use of both (the swap copies the rows in use of the longer one)
        const uint32_t used = std::max(memory->get_seq_cells_end(seq_id_a), memory->get_seq_cells_end(seq_id_b));
        const int64_t  need = (int64_t) std::min<uint64_t>(cparams.n_ctx_seq, GGML_PAD((uint64_t) used, 256u));
        for (const llama_seq_id s : { seq_id_a, seq_id_b }) {
            d_cells += std::max<int64_t>(0, need - (int64_t) memory->get_seq_cap(s));
        }
    }
    // the states (recurrent cells) of both are mapped while their contents change places
    int64_t d_seqs = 0;
    if (memory->seq_pos_max(seq_id_a) >= 0 || memory->seq_pos_max(seq_id_b) >= 0) {
        d_seqs = !memory->get_seq_mapped(seq_id_a) + !memory->get_seq_mapped(seq_id_b);
    }
    seq_map_room(__func__, seq_id_a, seq_id_b, d_cells, d_seqs);
    memory->seq_stream_swap(seq_id_a, seq_id_b);
}

void llama_context::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    if (!memory) {
        return;
    }
    if (seq_id_src != seq_id_dst && memory->seq_pos_max(seq_id_src) >= 0) {
        // a copy to another stream maps the cells in use of the source in the stream of the destination
        int64_t d_cells = 0;
        const int32_t strm_src = memory->seq_stream(seq_id_src);
        const int32_t strm_dst = memory->seq_stream(seq_id_dst);
        if (memory->is_sparse() && strm_src >= 0 && strm_dst >= 0 && strm_src != strm_dst) {
            const int64_t need = (int64_t) std::min<uint64_t>(cparams.n_ctx_seq,
                    GGML_PAD((uint64_t) memory->get_seq_cells_end(seq_id_src) + 1, 256u));
            d_cells = std::max<int64_t>(0, need - (int64_t) memory->get_seq_cap(seq_id_dst));
        }
        // and the state of the destination (a recurrent cell per sequence)
        const int64_t d_seqs = memory->get_seq_mapped(seq_id_dst) ? 0 : 1;
        seq_map_room(__func__, seq_id_src, seq_id_dst, d_cells, d_seqs);
    }
    memory->seq_cp(seq_id_src, seq_id_dst, p0, p1);
}

void llama_context::seq_map_room(const char * op, llama_seq_id seq_id_a, llama_seq_id seq_id_b, int64_t d_cells, int64_t d_seqs) {
    if (d_cells <= 0 && d_seqs <= 0) {
        return;
    }
    std::map<ggml_backend_buffer_type_t, size_t> cell_bytes, seq_bytes;
    memory->get_cell_bytes(cell_bytes);
    memory->get_seq_bytes(seq_bytes);
    std::map<ggml_backend_buffer_type_t, int64_t> kv;
    int64_t total = 0;
    for (const auto & [buft, n] : cell_bytes) {
        kv[buft] += d_cells*(int64_t) n;
        total    += d_cells*(int64_t) n;
    }
    for (const auto & [buft, n] : seq_bytes) {
        kv[buft] += d_seqs*(int64_t) n;
        total    += d_seqs*(int64_t) n;
    }
    llama_context * owner = kv_lead ? kv_lead : this; // the context whose tier takes the memory
    bool short_mem = !hot_ctx();
    if (!short_mem) {
        moe_hot_room(kv);
        // a tier that cannot give back enough (other allocations): released, as without a shrinkable one
        for (auto * backend : backend_ptrs) {
            ggml_backend_dev_t dev = ggml_backend_get_device(backend);
            const auto it = kv.find(ggml_backend_dev_buffer_type(dev));
            size_t free = 0, total_dev = 0;
            ggml_backend_dev_memory(dev, &free, &total_dev);
            short_mem = short_mem || (it != kv.end() && it->second > 0 && it->second + 32*1024*1024 > (int64_t) free);
        }
    }
    LLAMA_LOG_INFO("%s: sequences %d and %d may map %" PRId64 " more cells and %" PRId64 " recurrent state%s (%.0f MiB) of the %s context: %s\n",
            op, seq_id_a, seq_id_b, d_cells, d_seqs, d_seqs == 1 ? "" : "s",
            total/1048576.0, log_name(),
            !owner->moe_hot ? "no GPU tier" : short_mem ? "the GPU tier is released" : "the GPU tier made room");
    if (short_mem) {
        owner->moe_hot_release();
    }
}

uint32_t llama_context::small_tokens(uint32_t n_seqs) const {
    const uint32_t ns = std::max(1u, n_seqs);
    return std::max(sched_decode_workspace*ns, (sched_small_tokens + ns - 1)/ns*ns);
}

bool llama_context::small_tokens_grow(uint32_t n_rows) {
    const uint32_t cur = small_tokens(n_seqs_reserve());
    if (sched_decode_workspace == 0 || !sched_workspace_small || n_rows <= cur) {
        return false;
    }
    // in steps of 64 tokens: a conversation of short prompts grows it a few times only
    sched_small_tokens = GGML_PAD(n_rows, 64u);
    sched_small_fit = true;
    LLAMA_LOG_INFO("workspace_switch: the decode workspace grows from %u to %u tokens for a short batch\n", cur, small_tokens(n_seqs_reserve()));
    sched_workspace_recreate = true;
    sched_need_reserve = true;
    return true;
}

void llama_context::short_workspace_release() {
    if (sched_small_tokens == 0) {
        return;
    }
    // reserved again at the next decode, whose end gives the memory back to the tier (moe_hot_regrow)
    LLAMA_LOG_INFO("workspace_switch: the decode workspace goes back from %u to %u tokens\n",
            small_tokens(n_seqs_reserve()), sched_decode_workspace*std::max(1u, n_seqs_reserve()));
    sched_small_tokens = 0;
    if (sched_workspace_small) {
        sched_workspace_recreate = true;
        sched_need_reserve = true;
    }
}

void llama_context::workspace_shrink() {
    moe_hot_attempted = false;
    moe_hot_n_small = 0;
    const bool need_shrink = sched_decode_workspace > 0 && !sched_workspace_small && !cparams.training;
    if (!moe_hot && !need_shrink) {
        return;
    }
    synchronize();
    if (prefill.active) {
        prefill_end();
    }
    if (moe_stream) {
        moe_stream->set_hot_cpu_max(0);
    }
    if (moe_hot) {
        moe_hot_drop = true;
    }
    if (need_shrink) {
        sched_workspace_small = true;
    }
    sched_small_seqs = 1;
    sched_small_tokens = 0;
    sched_large_seqs = 1;
    sched_workspace_recreate = true;
    sched_need_reserve = true;
    // release leader GPU tier before a follower allocates or expands its workspace
    if (kv_lead && sched_need_reserve) {
        kv_lead->moe_hot_release();
    }

    try {
        sched_reserve();
    } catch (const std::exception & e) {
        sched_need_reserve = true;
        sched_workspace_recreate = true;
        LLAMA_LOG_ERROR("workspace_switch: reservation failed: %s\n", e.what());
    }
}

void llama_context::prompt_workspace_release() {
    if (sched_decode_workspace == 0 || sched_workspace_small || cparams.training) {
        return;
    }
    synchronize();
    prefill_end();
    sched_workspace_small    = true;
    sched_small_seqs         = 1;
    sched_small_tokens       = 0;
    sched_large_seqs         = 1;
    sched_workspace_recreate = true;
    sched_need_reserve       = true;
    ubatch_query_cache_clear();
    try {
        sched_reserve();
    } catch (const std::exception & e) {
        sched_need_reserve       = true;
        sched_workspace_recreate = true;
        LLAMA_LOG_ERROR("workspace_switch: reservation failed: %s\n", e.what());
    }
}

bool llama_context::device_room(ggml_backend_dev_t dev, size_t bytes) {
    ubatch_query_mem.reset();
    const auto fits = [&]() {
        size_t free = 0, total = 0;
        ggml_backend_dev_memory(dev, &free, &total);
        return bytes <= free;
    };
    if (fits()) {
        return true;
    }
    if (hot_ctx() && !cparams.training) {
        // the prompt workspace first. its tier is not in use (moe_hot_graph), so this reservation does not let it grow
        prompt_workspace_release();
        const size_t before = moe_hot_bytes();
        moe_hot_room({ { ggml_backend_dev_buffer_type(dev), (int64_t) bytes } });
        if (fits()) {
            LLAMA_LOG_INFO("moe_hot: the tier gives %.0f MiB for %.0f MiB on %s\n", (before - moe_hot_bytes())/1048576.0,
                    bytes/1048576.0, ggml_backend_dev_name(dev));
            return true;
        }
    }
    workspace_shrink();
    return fits();
}

void llama_context::sched_reserve() {
    // the contexts that share the compute buffers must be done with them, before this context uses or grows them
    sched_sync_family();

    if (!sched_need_reserve) {
        return;
    }

    sched_need_reserve = false;
    n_sched_reserve++;

    // the time of the reservation (llama_reserve_us), also of one that fails
    struct reserve_timer {
        int64_t & total;
        const int64_t t_start = ggml_time_us();
        ~reserve_timer() { total += ggml_time_us() - t_start; }
    } timer { t_sched_reserve_us };

    // the first reservation of the context at info, the later ones at debug: with workspace switching, ubatch_auto
    // and the GPU tier they repeat several times per prompt, and the workspace_switch lines already show them
    const ggml_log_level log_lvl = sched_reserved ? GGML_LOG_LEVEL_DEBUG : GGML_LOG_LEVEL_INFO;
    llama_log_internal(log_lvl, "%s: reserving ...\n", __func__);

    synchronize();

    const int64_t t_start_us = ggml_time_us();

    const uint32_t n_seqs = n_seqs_reserve();
    llama_memory_reserve_streams_scope streams_scope(n_seqs < cparams.n_seq_max ? n_seqs : 0);

    // ubatch_auto: the prompt workspace takes the largest ubatch that fits, for the cells the prompt needs
    const bool ub_sel = ubatch_auto && !sched_workspace_small && !cparams.training;

    uint32_t n_tokens = std::min(cparams.n_ctx,
            sched_workspace_small && !cparams.training ? small_tokens(n_seqs) : (ub_sel ? ubatch_max : cparams.n_ubatch));

    const bool switching = sched_workspace_recreate;
    std::vector<size_t> old_sizes;
    std::vector<size_t> free_before;
    if (switching) {
        for (auto * backend : backend_ptrs) {
            old_sizes.push_back(sched ? ggml_backend_sched_get_buffer_size(sched.get(), backend) : 0);
            size_t available = 0, total = 0;
            ggml_backend_dev_memory(ggml_backend_get_device(backend), &available, &total);
            free_before.push_back(available);
        }
    }

    const size_t max_nodes = this->graph_max_nodes();

    LLAMA_LOG_DEBUG("%s: max_nodes = %zu\n", __func__, max_nodes);

    gf_res_prev_active = nullptr;

    gf_res_reserve->set_max_nodes(max_nodes);
    gf_res_reserve->reset();
    for (auto & res : gf_res_prev) {
        res->set_max_nodes(max_nodes);
        res->reset();
    }

    if (switching) {
        // switching the workspace: free the old scheduler (and the GPU tier) before allocating the new one, the
        // synchronization and graph invalidation above precede freeing their tensor storage
        copy_experts.reset();
        sched.reset();
        if (moe_hot_drop) {
            if (moe_hot) {
                // no copies: the model file backs the experts, and the RAM cache keeps what decode missed
                moe_stream->set_hot_observer(nullptr);
                monitor_hot();
                {
                    std::lock_guard<std::mutex> lk(mon_hot_mtx);
                    moe_hot.reset();
                }
                ubatch_cache_epoch++;
                ubatch_query_cache_clear();
                LLAMA_LOG_INFO("moe_hot: released\n");
            }
            moe_hot_drop = false;
        }
        sched_workspace_recreate = false;
    }

    // a prompt keeps the GPU tier (LLAMA_MOE_HOT_PREFILL): its ubatch is selected as if the tier were released, the
    // tier then gives back what the workspace of that ubatch needs (moe_hot_fit)
    ubatch_hot_free = !model.no_alloc() && ((moe_hot && !moe_hot_graph) || (!moe_hot && hot_ctx()));
    if (moe_hot && !moe_hot_graph) {
        // no transfer of the tier runs during a prompt: they share the RAM cache of the stream with its batches
        moe_hot->drain(*moe_stream);
    }

    // the cells that a kept tier could not make room for: the tier is released for them
    if (!kv_cap_pending_seqs.empty()) {
        auto caps = std::move(kv_cap_pending_seqs);
        kv_cap_pending_seqs.clear();
        if (!kv_set_caps(caps) && !(moe_hot && (moe_hot_free("the KV cells"), kv_set_caps(caps)))) {
            throw std::runtime_error("kv_grow: cannot map per-sequence cells of the KV cache");
        }
    }

    if (kv_cap_pending > 0) {
        const uint32_t n_cells = kv_cap_pending;
        kv_cap_pending = 0;
        if (!kv_set_cap(n_cells) && !(moe_hot && (moe_hot_free("the KV cells"), kv_set_cap(n_cells)))) {
            throw std::runtime_error(format("kv_grow: cannot map %u cells of the KV cache", n_cells));
        }
    }
    // with the MoE cache only the first reserve creates the scheduler (no pipeline parallelism), the later ones reuse it
    const bool sched_created = !sched;

    sched_new({
        /*.max_nodes  =*/ max_nodes,
        /*.parallel   =*/ cparams.pipeline_parallel,
        /*.op_offload =*/ cparams.op_offload,
    });

    // ubatch_auto: the graphs of the prompt workspace attend to the cells the prompt needs, not to the full context
    uint32_t n_cells_res = ub_sel ? ubatch_need : 0;
    uint32_t n_cells_kv_res = (ub_sel && model.arch == LLM_ARCH_GLM_LOOP && ubatch_need_kv > 0) ? ubatch_need_kv : 0;
    // the other workspaces (decode, a draft context) attend to the cells a sparse KV cache maps (LLAMA_KV_GROW), and
    // are reserved again when it maps more: -c costs them nothing until the context is used.
    // never pass 0 to reserve_scope at startup when multi-stream sparse caches have max_cap == 0 (0 means full -c)
    sched_res_cap = 0;
    if (!ub_sel && memory && memory->is_sparse()) {
        const uint32_t max_cap = memory->get_max_stream_cap();
        if (max_cap < cparams.n_ctx_seq) {
            n_cells_res = sched_res_cap = std::max<uint32_t>(256u, max_cap);
        }
    }
    std::optional<llama_memory_reserve_scope> reserve_scope;
    reserve_scope.emplace(n_cells_res);

    llama_memory_context_ptr mctx;
    if (memory) {
        LLAMA_LOG_DEBUG("%s: reserving full memory module\n", __func__);
        mctx = memory->init_full();
        if (!mctx) {
            throw std::runtime_error("failed to initialize memory module");
        }
    }

    // avoid reserving graphs with zero outputs - assume one output per sequence
    const int n_outputs = n_seqs;

    resolve_fused_ops(mctx.get(), n_seqs);

    // DS4.1: a small workspace of more tokens per sequence than the attention gathers keys for (grown for short batches)
    // runs the batches of fewer tokens on the gather path (LLAMA_DSV4_GATHER_SEQ_TOKENS), which its graphs of n_full
    // tokens (the dense path) do not hold: the window in view after a prompt pass, repeated per query, took 410 MiB
    // more on CUDA0 than the 107 MiB reserved for a 27-row tail. So the full, encoder-only (the CED branches of short
    // batches) and decoder graphs are measured into need (max), or reserved, at that size too
    auto small_gather = [&](uint32_t n_full, uint32_t n_dec, std::vector<size_t> * need) {
        auto * kv_dsv4 = get_kv_dsv4();
        const uint32_t n_g = LLAMA_DSV4_GATHER_SEQ_TOKENS*n_seqs;
        if (!sched_workspace_small || cparams.training || !kv_dsv4 || !memory || model.no_alloc()) {
            return;
        }
        const bool ced = kv_dsv4->ced_enabled() && cparams.causal_attn;
        std::vector<size_t> sz(backend_ptrs.size(), 0);
        auto one = [&](uint32_t n_tok, uint32_t n_out, const llama_memory_context_i * mc, const char * what) {
            if (need) {
                std::fill(sz.begin(), sz.end(), 0);
                if (auto * gf = graph_reserve(n_tok, n_seqs, n_out, mc, true, sz.data())) {
                    ubatch_add_cuda_scratch(gf, sz);
                }
                for (size_t i = 0; i < need->size(); ++i) {
                    (*need)[i] = std::max((*need)[i], sz[i]);
                }
            } else if (!graph_reserve(n_tok, n_seqs, n_out, mc)) {
                throw std::runtime_error(format("failed to allocate compute %s buffers (gather path)", what));
            }
        };
        if (n_full > n_g) {
            one(n_g, std::min(n_g, cparams.n_outputs_max), mctx.get(), "pp");
            if (ced) {
                auto mctx_enc = kv_dsv4->init_full_enc_only();
                if (!mctx_enc) {
                    throw std::runtime_error("failed to initialize compute enc_only memory context");
                }
                one(n_g, 1, mctx_enc.get(), "enc_only");
            }
        }
        if (ced && n_dec > n_g) {
            auto mctx_dec = kv_dsv4->init_full_dec_only();
            if (!mctx_dec) {
                throw std::runtime_error("failed to initialize compute dec_only memory context");
            }
            one(n_g, 1, mctx_dec.get(), "dec_only");
        }
    };

    // a small workspace that grew (more sequences, short batches) or is larger than the decode steps of its sequences,
    // reserved anew: the kept tier gives back what its buffers need
    if (switching && sched_workspace_small && moe_hot && moe_hot_graph && moe_hot_params.shrinkable && memory &&
            (sched_small_fit || n_tokens > sched_decode_workspace*n_seqs)) {
        // sched_reserve never splits CED in the small workspace, so measure the full graph and dec_only (capped) that it reserves
        auto * kv_dsv4 = get_kv_dsv4();
        const uint32_t dec_kv_cap   = (kv_dsv4 && kv_dsv4->ced_enabled() && cparams.causal_attn) ? kv_dsv4->get_ced_dec_ubatch_cap() : 0;
        const uint32_t n_tokens_pp  = dec_kv_cap > 0 ? std::min(n_tokens, dec_kv_cap) : n_tokens;
        const uint32_t n_outputs_pp = std::min(n_tokens_pp, cparams.n_outputs_max);
        std::vector<size_t> need(backend_ptrs.size(), 0);
        if (auto * gf = graph_reserve(n_tokens_pp, n_seqs, n_outputs_pp, mctx.get(), true, need.data())) {
            ubatch_add_cuda_scratch(gf, need);
        }
        if (!cparams.training && kv_dsv4 && kv_dsv4->ced_enabled()) {
            auto mctx_dec = kv_dsv4->init_full_dec_only();
            const uint64_t dec_tail_tot = (uint64_t) kv_dsv4->get_ced_tail_cap() * n_seqs;
            const uint64_t dec_kv_tot   = dec_kv_cap > 0 ? (uint64_t) dec_kv_cap * n_seqs : UINT64_MAX;
            const uint64_t dec_cap_f    = std::min<uint64_t>({ (uint64_t) n_tokens_pp, dec_tail_tot, dec_kv_tot });
            const uint32_t dec_max      = std::max<uint32_t>(n_seqs, (uint32_t) (dec_cap_f / n_seqs) * n_seqs);
            std::vector<size_t> dec_need(backend_ptrs.size(), 0);
            if (mctx_dec) {
                if (auto * gf_dec = graph_reserve(dec_max, n_seqs, 1, mctx_dec.get(), true, dec_need.data())) {
                    ubatch_add_cuda_scratch(gf_dec, dec_need);
                }
            }
            for (size_t i = 0; i < need.size(); ++i) {
                need[i] = std::max(need[i], dec_need[i]);
            }
            small_gather(n_tokens_pp, dec_max, &need);
        } else {
            small_gather(n_tokens_pp, 0, &need);
        }
        moe_hot_fit(need, (uint32_t) std::min<uint64_t>(cparams.n_ctx_seq, cells_used(true) + n_tokens));
    }
    sched_small_fit = false;

    // debug: the compute buffer sizes of a grid of cells and ubatches, once (LLAMA_UBATCH_AUTO_PROBE=c1,c2,..:u1,u2,..)
    static bool probed = false;
    if (ub_sel && !ubatch_startup && !probed && memory && getenv("LLAMA_UBATCH_AUTO_PROBE")) {
        probed = true;
        const std::string spec = getenv("LLAMA_UBATCH_AUTO_PROBE");
        auto parse = [](const std::string & str) {
            std::vector<uint32_t> v;
            size_t p = 0;
            while (p < str.size()) {
                const size_t q = std::min(str.find(',', p), str.size());
                v.push_back((uint32_t) std::stoul(str.substr(p, q - p)));
                p = q + 1;
            }
            return v;
        };
        const size_t colon = spec.find(':');
        for (const uint32_t c : parse(spec.substr(0, colon))) {
            llama_memory_reserve_scope scope_probe(c >= cparams.n_ctx ? 0 : c);
            const auto mctx_probe = memory->init_full();
            for (const uint32_t u : parse(colon == std::string::npos ? "" : spec.substr(colon + 1))) {
                const int64_t t0 = ggml_time_us();
                std::vector<size_t> sz;
                ubatch_sizes(mctx_probe.get(), n_seqs, std::min(u, cparams.n_ctx), sz);
                std::string str;
                for (size_t i = 0; i < backend_ptrs.size(); ++i) {
                    str += format(" %s=%.2f", ggml_backend_name(backend_ptrs[i]), sz[i]/1048576.0);
                }
                LLAMA_LOG_INFO("%s: ubatch_auto probe: cells=%u ubatch=%u MiB:%s (%.0f ms)\n", __func__, c, u, str.c_str(), (ggml_time_us() - t0)/1000.0);
            }
        }
    }

    // the last n_rs_seq + 1 tokens of a sequence stay in one ubatch (rollback of the recurrent state)
    const uint32_t ns_step = (memory && cparams.n_seq_max > 1 && memory->seq_stream(0) >= 0) ? n_seqs : 1u;
    const uint32_t ub_rs_min = (cparams.n_rs_seq > 0 ? cparams.n_rs_seq + 2 : 1u) * ns_step;
    const uint32_t ub_min = std::min(n_tokens, std::max<uint32_t>(ubatch_need_min, ub_rs_min));
    // ubatch_auto: with fewer tokens left than the maximum ubatch, the buffers are those of these tokens (the pinned
    // host buffer costs about 0.6 ms per MiB to allocate and free). only with workspace switching, where generation
    // runs in a workspace of its own
    uint32_t ub_max = std::min(ubatch_max, cparams.n_ctx);
    const bool ub_short = ub_sel && !ubatch_startup && sched_decode_workspace > 0 && ubatch_need_left > 0 &&
        std::max<uint64_t>(ubatch_need_left, ub_min) < ub_max;
    if (ub_short) {
        ub_max = (uint32_t) std::max<uint64_t>(ubatch_need_left, ub_min);
    }
    if (ub_sel && ubatch_startup) {
        // at load, before the other allocations of the device memory (draft contexts, projector, ...): a small
        // provisional workspace, the first prompt reserves its own
        n_tokens = std::min(n_tokens, 512u);
    } else if (ub_sel) {
        n_tokens = ubatch_select(mctx.get(), n_seqs, ub_min, ub_max);
        const uint32_t n_pass = std::min(n_tokens, ubatch_pass_rows);
        const uint32_t n_sel  = n_tokens;
        uint32_t n_cells_new = n_cells_res;
        const uint32_t n_ctx_c = cparams.n_ctx;
        const uint32_t step_c  = 4096;
        auto pad_c = [&](uint64_t n) { return (uint32_t) std::min<uint64_t>(n_ctx_c, GGML_PAD(n, (uint64_t) step_c)); };
        const uint32_t u_per_seq_0 = std::max<uint32_t>(1u, n_tokens / ns_step);
        // GLM-5.4: more rows can fit with more cells. a reservation for the next passes too would hold them to the rows of this one: a
        // pass more (73 s and up) to save a reservation (0.5 s)
        const bool this_pass = model.arch == LLM_ARCH_GLM_LOOP;
        // nothing to plan when one ubatch takes all that is left
        if (memory && n_cells_res > 0 && ubatch_need_min <= 1 && ubatch_need_tok > ubatch_need_used && !(ub_short && n_tokens >= ub_max)) {
            int n_tries = 0;
            const int64_t t0 = ggml_time_us();
            const uint64_t used = ubatch_need_used;
            const uint64_t end  = ubatch_need_tok;
            const uint32_t c_batch = pad_c(std::min<uint64_t>(end, used + u_per_seq_0));
            if (ubatch_probe && c_batch < n_cells_res) {
                const uint32_t cap_step = GGML_PAD(256u, ns_step);
                const uint32_t u = std::min<uint32_t>(ubatch_fit(n_seqs, c_batch, ubatch_max, n_tries),
                        (uint32_t) ((((c_batch - used) * ns_step) / cap_step) * cap_step));
                if (u > n_tokens && 2*u > cparams.n_batch) {
                    n_tokens    = u;
                    n_cells_new = c_batch;
                    if (n_cells_kv_res > 0) {
                        n_cells_kv_res = c_batch;
                    }
                }
            }
            const uint32_t u_per_seq = std::max<uint32_t>(1u, n_tokens / ns_step);
            // exact 1D plateau DP over cell buckets [c_start .. c_end] minimizing (n_ubatches, n_reservations)
            if (end > used + u_per_seq && !this_pass) {
                const uint32_t c_end   = pad_c(end);
                const uint32_t c_start = std::min(c_end, pad_c(std::min<uint64_t>(end, used + u_per_seq)));
                std::map<uint32_t, uint32_t> fit_at;
                auto get_fit = [&](uint32_t cb) -> uint32_t {
                    auto it = fit_at.find(cb);
                    if (it == fit_at.end()) {
                        it = fit_at.emplace(cb, ubatch_fit(n_seqs, cb, n_tokens, n_tries)).first;
                    }
                    return it->second;
                };
                const uint32_t u_end = get_fit(c_end);
                const uint32_t L_end = std::max<uint32_t>(1u, u_end / ns_step);
                const uint64_t n_flat = u_end > 0 ? (end - used + L_end - 1) / L_end : UINT64_MAX;
                const bool is_ds41 = dsv4_swa_rollback_window() > 0;
                bool flat = (u_end >= n_tokens) || (!is_ds41 && u_end > 0 && end - used <= 2*(uint64_t) L_end);
                if (!flat && u_end > 0 && ubatch_need_plan) {
                    // Build sorted 4096-cell buckets in [c_start .. c_end]
                    std::vector<uint32_t> grid;
                    for (uint32_t c = c_start; c < c_end; ) {
                        grid.push_back(c);
                        uint32_t nxt = c + step_c;
                        c = nxt > c_end ? c_end : nxt;
                    }
                    if (grid.empty() || grid.back() != c_end) {
                        grid.push_back(c_end);
                    }
                    struct plateau_t {
                        uint32_t u;
                        uint32_t L;
                        uint32_t b_max;
                    };
                    std::vector<plateau_t> plateaus;
                    size_t idx = 0;
                    while (idx < grid.size()) {
                        const uint32_t u_cur = get_fit(grid[idx]);
                        if (u_cur == 0) {
                            break;
                        }
                        if (u_cur == u_end) {
                            plateaus.push_back({ u_end, L_end, c_end });
                            break;
                        }
                        size_t lo = idx, hi = grid.size() - 1;
                        while (lo < hi) {
                            const size_t mid = lo + (hi - lo + 1) / 2;
                            if (get_fit(grid[mid]) == u_cur) {
                                lo = mid;
                            } else {
                                hi = mid - 1;
                            }
                        }
                        plateaus.push_back({ u_cur, std::max<uint32_t>(1u, u_cur / ns_step), grid[lo] });
                        idx = lo + 1;
                    }
                    struct dp_state {
                        uint64_t pos;
                        uint64_t ub;
                        uint32_t res;
                        uint32_t first_u;
                        uint32_t first_b;
                    };
                    dp_state best = { end, n_flat, 1u, u_end, c_end };
                    std::vector<dp_state> frontier = { { used, 0, 0, 0, 0 } };
                    for (const auto & pl : plateaus) {
                        std::vector<dp_state> next_f = frontier;
                        for (const auto & st : frontier) {
                            if (st.pos >= end) {
                                continue;
                            }
                            const uint32_t fu = st.first_u ? st.first_u : pl.u;
                            const uint32_t fb = st.first_b ? st.first_b : pl.b_max;
                            if (pl.b_max >= end) {
                                const uint64_t ex = (end - st.pos + pl.L - 1) / pl.L;
                                const uint64_t tot_u = st.ub + ex;
                                const uint32_t tot_r = st.res + 1u;
                                if (tot_u < best.ub || (tot_u == best.ub && tot_r < best.res)) {
                                    best = { end, tot_u, tot_r, fu, fb };
                                }
                            } else if (st.pos + pl.L <= pl.b_max) {
                                const uint64_t k_take = (pl.b_max - st.pos) / pl.L;
                                const uint64_t p_next = st.pos + k_take * pl.L;
                                next_f.push_back({ p_next, st.ub + k_take, st.res + 1u, fu, fb });
                            }
                        }
                        std::sort(next_f.begin(), next_f.end(), [](const dp_state & a, const dp_state & b) {
                            if (a.ub != b.ub)   return a.ub < b.ub;
                            if (a.res != b.res) return a.res < b.res;
                            return a.pos > b.pos;
                        });
                        frontier.clear();
                        uint64_t best_pos = 0;
                        for (const auto & st : next_f) {
                            if (frontier.empty() || st.pos > best_pos) {
                                best_pos = st.pos;
                                frontier.push_back(st);
                            }
                        }
                    }
                    flat = best.res <= 1 && best.first_b == c_end;
                    if (!flat && best.first_u > 0) {
                        n_tokens    = best.first_u;
                        n_cells_new = best.first_b >= n_ctx_c ? 0 : best.first_b;
                    }
                    LLAMA_LOG_INFO("%s: prefill: plan for %llu tokens from cell %llu (%u stream(s)): dp=(%llu ubatches, %u res, first=%u@%u) vs flat=%llu x %u@%u -> %s (%d graphs in %.0f ms)\n",
                            __func__, (unsigned long long) (end - used), (unsigned long long) used, ns_step,
                            (unsigned long long) best.ub, best.res, best.first_u, best.first_b,
                            (unsigned long long) n_flat, u_end, c_end,
                            flat ? "at once" : "staged", n_tries, (ggml_time_us() - t0)/1000.0);
                }
                if (flat) {
                    n_tokens    = u_end;
                    n_cells_new = c_end >= n_ctx_c ? 0 : c_end;
                }
            }
        }
        if (n_tokens < n_pass) {
            n_tokens    = n_sel;
            n_cells_new = n_cells_res;
        }
        // the reservation covers the next batches of the prompt as long as this ubatch fits their cells
        if (memory && n_cells_new != 0 && !this_pass) {
            n_cells_new = ubatch_extend(n_seqs, n_tokens, n_cells_new, ubatch_need_end);
        }
        if (n_cells_new != n_cells_res) {
            n_cells_res = n_cells_new;
            reserve_scope.reset();
            reserve_scope.emplace(n_cells_res);
            mctx = memory->init_full();
            if (!mctx) {
                throw std::runtime_error("failed to initialize memory module");
            }
        }
    }
    if (ub_sel || (ubatch_auto && sched_workspace_small && !cparams.training)) {
        cparams.n_ubatch = n_tokens;
    }

    LLAMA_LOG_DEBUG("%s: worst-case: n_tokens = %d, n_seqs = %d, n_outputs = %d\n", __func__, n_tokens, n_seqs, n_outputs);

    // the MoE cache borrows the part of the compute buffer that only the large ubatches use
    // only the main decoder uses the borrowed layers
    // without allocations nothing is borrowed, the cache only tells what it would borrow (see llama_get_moe_cache_borrow_size)
    std::vector<std::pair<ggml_backend_t, size_t>> borrow_need;
    if (sched_created && !sched_child && moe_cache && memory && cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && !cparams.training) {
        borrow_need = moe_cache_borrow_reserve(mctx.get());
    }

    // reserve worst-case graph
    int n_splits_pp        = -1;
    int n_nodes_pp         = -1;
    int n_inputs_pp        = -1;
    int n_input_tensors_pp = -1;

    int n_splits_tg        = -1;
    int n_nodes_tg         = -1;
    int n_inputs_tg        = -1;
    int n_input_tensors_tg = -1;

    auto * kv_dsv4 = get_kv_dsv4();
    const bool ced_split = !sched_workspace_small && ced_use_split_reserve();

    ced_dec_n_ubatch  = n_tokens;
    ced_full_n_ubatch = n_tokens;

    if (ced_split) {
        auto mctx_enc = kv_dsv4->init_full_enc_only();
        auto mctx_dec = kv_dsv4->init_full_dec_only();
        if (!mctx_enc || !mctx_dec) {
            throw std::runtime_error("failed to initialize CED split memory contexts");
        }

        const uint32_t dec_kv_cap   = kv_dsv4->get_ced_dec_ubatch_cap();
        const uint32_t dec_pending  = kv_dsv4->get_ced_pending_tail_tokens();
        const uint32_t dec_want     = n_tokens + dec_pending;
        const uint64_t dec_tail_tot = (uint64_t) kv_dsv4->get_ced_tail_cap() * n_seqs;
        const uint64_t dec_kv_tot   = dec_kv_cap > 0 ? (uint64_t) dec_kv_cap * n_seqs : UINT64_MAX;
        uint64_t dec_cap            = ub_sel
            ? std::min<uint64_t>({ dec_tail_tot, dec_kv_tot, (uint64_t) cparams.n_ctx })
            : std::min<uint64_t>({ dec_want, dec_tail_tot, dec_kv_tot, std::max(n_tokens, ubatch_max) });
        if (ub_sel && ub_short) {
            const uint64_t dec_rem   = ubatch_need_tok > ubatch_need_used ? rows_left(ubatch_need_used) : 0;
            const uint64_t dec_short = std::max<uint64_t>(ub_max, dec_rem + (uint64_t) dec_pending * n_seqs);
            dec_cap = std::min<uint64_t>(dec_cap, std::max<uint64_t>(n_seqs, GGML_PAD(dec_short, (uint64_t) n_seqs)));
        }
        const uint32_t dec_max      = std::max<uint32_t>(n_seqs, (uint32_t) (std::min<uint64_t>(dec_cap, UINT32_MAX) / n_seqs) * n_seqs);
        const uint32_t dec_min      = std::max<uint32_t>(n_seqs, (std::min(dec_max, std::max(n_seqs, 256u)) / n_seqs) * n_seqs);

        auto is_gpu_dev = [](ggml_backend_t b) {
            const auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(b));
            return dev_type == GGML_BACKEND_DEVICE_TYPE_GPU || dev_type == GGML_BACKEND_DEVICE_TYPE_IGPU;
        };

        if (model.no_alloc()) {
            std::vector<size_t> enc_sizes(backend_ptrs.size(), 0);
            auto * gf_enc = graph_reserve(n_tokens, n_seqs, 1, mctx_enc.get(), true, enc_sizes.data());
            if (!gf_enc) {
                throw std::runtime_error("failed to reserve CED encoder graph");
            }
            n_splits_pp        = ggml_backend_sched_get_n_splits(sched.get());
            n_nodes_pp         = ggml_graph_n_nodes(gf_enc);
            n_inputs_pp        = get_gf_res_reserve()->inputs.size();
            n_input_tensors_pp = this->n_input_tensors;

            auto * gf_tg = graph_reserve(n_seqs, n_seqs, n_seqs, mctx.get(), true);
            if (!gf_tg) {
                throw std::runtime_error("failed to reserve tg graph");
            }
            n_splits_tg        = ggml_backend_sched_get_n_splits(sched.get());
            n_nodes_tg         = ggml_graph_n_nodes(gf_tg);
            n_inputs_tg        = get_gf_res_reserve()->inputs.size();
            n_input_tensors_tg = this->n_input_tensors;
            graph_has_logits   = get_gf_res_reserve()->get_logits() != nullptr;

            std::vector<size_t> dec_sizes(backend_ptrs.size(), 0);
            if (!graph_reserve(dec_max, n_seqs, n_seqs, mctx_dec.get(), true, dec_sizes.data())) {
                throw std::runtime_error("failed to reserve CED decoder graph");
            }
            for (size_t i = 0; i < backend_ptrs.size(); ++i) {
                backend_buf_exp_size[i] = std::max(enc_sizes[i], dec_sizes[i]);
            }
            ced_dec_n_ubatch  = dec_max;
            ced_full_n_ubatch = ub_sel ? std::min(ubatch_max, dec_max) : dec_max;
        } else {
            // Phase 1: run all split_only size probes before any real allocation.
            std::vector<size_t> enc_sizes(backend_ptrs.size(), 0);
            if (!graph_reserve(n_tokens, n_seqs, 1, mctx_enc.get(), true, enc_sizes.data())) {
                throw std::runtime_error("failed to measure CED encoder graph");
            }

            const std::vector<int64_t> budget_dec = ubatch_budget(n_cells_res > 0 ? n_cells_res : cparams.n_ctx_seq);
            std::vector<size_t> dec_sizes(backend_ptrs.size(), 0);
            auto dec_fits = [&](uint32_t u, std::vector<size_t> & raw_sz) -> bool {
                raw_sz.assign(backend_ptrs.size(), 0);
                ggml_cgraph * gf_d = graph_reserve(u, n_seqs, n_seqs, mctx_dec.get(), true, raw_sz.data());
                if (!gf_d) {
                    return false;
                }
                std::vector<size_t> chk = raw_sz;
                ubatch_add_cuda_scratch(gf_d, chk);
                for (size_t i = 0; i < chk.size(); ++i) {
                    if ((int64_t) chk[i] > budget_dec[i]) {
                        return false;
                    }
                }
                return true;
            };

            uint32_t dec_ub = dec_max;
            if (!dec_fits(dec_max, dec_sizes)) {
                const uint32_t step = GGML_PAD(256u, n_seqs);
                uint32_t lo = 1;
                uint32_t hi = dec_max > step ? (dec_max - 1)/step : 0;
                uint32_t best = 0;
                std::vector<size_t> best_sz;
                while (lo <= hi) {
                    const uint32_t mid = (lo + hi)/2;
                    std::vector<size_t> cur_sz;
                    if (dec_fits(mid * step, cur_sz)) {
                        best    = mid * step;
                        best_sz = std::move(cur_sz);
                        lo      = mid + 1;
                    } else {
                        hi = mid - 1;
                    }
                }
                if (best > 0) {
                    dec_ub    = best;
                    dec_sizes = std::move(best_sz);
                } else if (dec_fits(dec_min, dec_sizes)) {
                    dec_ub = dec_min;
                } else {
                    dec_ub = n_seqs;
                    dec_sizes.assign(backend_ptrs.size(), 0);
                    graph_reserve(dec_ub, n_seqs, n_seqs, mctx_dec.get(), true, dec_sizes.data());
                }
            }

            std::vector<size_t> peak_gpu_sizes(backend_ptrs.size(), 0);
            for (size_t i = 0; i < backend_ptrs.size(); ++i) {
                peak_gpu_sizes[i] = std::max(enc_sizes[i], dec_sizes[i]);
            }

            const uint32_t full_max = ub_sel
                ? std::min(ubatch_max, std::max(n_seqs, (dec_ub / n_seqs) * n_seqs))
                : std::max(n_seqs, (dec_ub / n_seqs) * n_seqs);
            uint32_t full_ub = full_max;
            std::vector<size_t> full_sizes(backend_ptrs.size(), 0);
            if (full_max > n_seqs) {
                // measured with one output, as the enc and dec workspaces: the logit rows of a batch that wants them
                // all are memory of their own (the real reservation below includes them), not workspace to fit
                // into the split peak, where the output device holds almost nothing
                auto full_fits = [&](uint32_t u, std::vector<size_t> & out_sz) -> bool {
                    std::vector<size_t> full_sz(backend_ptrs.size(), 0);
                    ggml_cgraph * gf_f = graph_reserve(u, n_seqs, 1, mctx.get(), true, full_sz.data());
                    if (!gf_f) {
                        return false;
                    }
                    for (size_t i = 0; i < backend_ptrs.size(); ++i) {
                        if (is_gpu_dev(backend_ptrs[i]) && full_sz[i] > peak_gpu_sizes[i]) {
                            return false;
                        }
                    }
                    out_sz = std::move(full_sz);
                    return true;
                };

                if (!full_fits(full_max, full_sizes)) {
                    const uint32_t step_f = GGML_PAD(256u, n_seqs);
                    uint32_t lo = 1;
                    uint32_t hi = full_max > step_f ? (full_max - 1)/step_f : 0;
                    uint32_t best = 0;
                    std::vector<size_t> best_full_sz;
                    while (lo <= hi) {
                        const uint32_t mid = (lo + hi)/2;
                        std::vector<size_t> cur_sz;
                        if (full_fits(mid * step_f, cur_sz)) {
                            best         = mid * step_f;
                            best_full_sz = std::move(cur_sz);
                            lo           = mid + 1;
                        } else {
                            hi = mid - 1;
                        }
                    }
                    if (best > 0) {
                        full_ub    = best;
                        full_sizes = std::move(best_full_sz);
                    } else {
                        full_ub = n_seqs;
                        for (uint32_t u = (std::min(full_max, step_f)/2/n_seqs)*n_seqs; u > n_seqs; u = (u/2/n_seqs)*n_seqs) {
                            std::vector<size_t> cur_sz;
                            if (full_fits(u, cur_sz)) {
                                full_ub    = u;
                                full_sizes = std::move(cur_sz);
                                break;
                            }
                        }
                    }
                    // not below the trailing n_rs_seq + 1 tokens of the sequences, which stay in one ubatch
                    const uint32_t clamped_full = std::max(full_ub, std::min(full_max, ub_rs_min));
                    if (clamped_full != full_ub) {
                        full_ub = clamped_full;
                        if (full_ub > n_seqs) {
                            full_sizes.assign(backend_ptrs.size(), 0);
                            graph_reserve(full_ub, n_seqs, 1, mctx.get(), true, full_sizes.data());
                        }
                    }
                }
            }

            if (ubatch_hot_free) {
                // the peak of the workspace, with the scratch of the matrix multiplications as the selection counted it:
                // with the graphs of the selection and with the ones that compute the complete layers of the tier
                std::vector<size_t> need(backend_ptrs.size(), 0);
                for (int pass = 0; pass < 2; ++pass) {
                    ubatch_hot_free = pass == 0;
                    std::vector<size_t> enc_need, dec_need(backend_ptrs.size(), 0);
                    ubatch_sizes(mctx.get(), n_seqs, n_tokens, enc_need);
                    ubatch_add_cuda_scratch(graph_reserve(dec_ub, n_seqs, n_seqs, mctx_dec.get(), true, dec_need.data()), dec_need);
                    for (size_t i = 0; i < need.size(); ++i) {
                        need[i] = std::max({ need[i], enc_need[i], dec_need[i] });
                    }
                }
                moe_hot_fit(need, ubatch_need > 0 ? ubatch_need : cparams.n_ctx_seq);
            }

            // Phase 2: real buffer allocations only (no split_only probes).
            // Allocate the graph with the largest host buffer first so pinned host memory is allocated once.
            auto host_bytes = [&](const std::vector<size_t> & sz) -> size_t {
                size_t total = 0;
                for (size_t i = 0; i < backend_buft.size() && i < sz.size(); ++i) {
                    if (ggml_backend_buft_is_host(backend_buft[i])) {
                        total += sz[i];
                    }
                }
                return total;
            };

            auto reserve_enc = [&]() {
                auto * gf = graph_reserve(n_tokens, n_seqs, 1, mctx_enc.get(), false);
                while (!gf && ub_sel && n_tokens > ub_min) {
                    const uint32_t n_prev = n_tokens;
                    n_tokens = std::max(ub_min, n_tokens > 256 ? (n_tokens - 1)/256*256 : ub_min);
                    cparams.n_ubatch = n_tokens;
                    LLAMA_LOG_WARN("%s: ubatch_auto: the compute buffers of enc n_ubatch = %u failed to allocate, trying %u\n", __func__, n_prev, n_tokens);
                    gf = graph_reserve(n_tokens, n_seqs, 1, mctx_enc.get(), false);
                }
                if (!gf) {
                    if (cparams.pipeline_parallel) {
                        LLAMA_LOG_WARN("%s: compute buffer allocation failed, retrying without pipeline parallelism\n", __func__);
                        cparams.pipeline_parallel = false;
                        sched_new({
                            /*.max_nodes  =*/ max_nodes,
                            /*.parallel   =*/ false,
                            /*.op_offload =*/ cparams.op_offload,
                        });
                        gf = graph_reserve(n_tokens, n_seqs, 1, mctx_enc.get(), false);
                    }
                    if (!gf) {
                        throw std::runtime_error("failed to allocate compute enc_only buffers");
                    }
                }

                n_splits_pp        = ggml_backend_sched_get_n_splits(sched.get());
                n_nodes_pp         = ggml_graph_n_nodes(gf);
                n_inputs_pp        = get_gf_res_reserve()->inputs.size();
                n_input_tensors_pp = this->n_input_tensors;
            };

            auto reserve_tg = [&]() {
                auto * gf_tg = graph_reserve(n_seqs, n_seqs, n_seqs, mctx.get(), false);
                if (!gf_tg) {
                    throw std::runtime_error("failed to allocate compute tg buffers");
                }
                n_splits_tg        = ggml_backend_sched_get_n_splits(sched.get());
                n_nodes_tg         = ggml_graph_n_nodes(gf_tg);
                n_inputs_tg        = get_gf_res_reserve()->inputs.size();
                n_input_tensors_tg = this->n_input_tensors;
                graph_has_logits   = get_gf_res_reserve()->get_logits() != nullptr;
            };

            auto reserve_dec = [&]() {
                const uint32_t step_d = GGML_PAD(256u, n_seqs);
                dec_ub = std::max<uint32_t>(n_seqs, (std::min(dec_ub, dec_max) / n_seqs) * n_seqs);
                ggml_cgraph * gf_dec = graph_reserve(dec_ub, n_seqs, n_seqs, mctx_dec.get(), false);
                while (!gf_dec && dec_ub > n_seqs) {
                    dec_ub = dec_ub > step_d ? (dec_ub - 1)/step_d*step_d : std::max<uint32_t>(n_seqs, (dec_ub/2/n_seqs)*n_seqs);
                    gf_dec = graph_reserve(dec_ub, n_seqs, n_seqs, mctx_dec.get(), false);
                }
                if (!gf_dec) {
                    throw std::runtime_error("failed to allocate compute dec_only buffers");
                }
                ced_dec_n_ubatch = dec_ub;
            };

            auto reserve_full = [&]() {
                const uint32_t step_f = GGML_PAD(256u, n_seqs);
                full_ub = std::min(full_ub, dec_ub);
                full_ub = std::max(n_seqs, (full_ub / n_seqs) * n_seqs);
                if (full_ub > n_seqs) {
                    ggml_cgraph * gf_full = graph_reserve(full_ub, n_seqs, std::min(full_ub, cparams.n_outputs_max), mctx.get(), false);
                    while (!gf_full && full_ub > n_seqs) {
                        full_ub = full_ub > step_f ? (full_ub - 1)/step_f*step_f : std::max(n_seqs, (full_ub/2/n_seqs)*n_seqs);
                        if (full_ub > n_seqs) {
                            gf_full = graph_reserve(full_ub, n_seqs, std::min(full_ub, cparams.n_outputs_max), mctx.get(), false);
                        }
                    }
                }
                ced_full_n_ubatch = full_ub;
            };

            const size_t host_enc  = host_bytes(enc_sizes);
            const size_t host_dec  = host_bytes(dec_sizes);
            const size_t host_full = full_ub > n_seqs ? host_bytes(full_sizes) : 0;

            if (!cparams.pipeline_parallel && host_full >= host_enc && host_full >= host_dec && full_ub > n_seqs) {
                reserve_full();
                reserve_tg();
                reserve_dec();
                ced_full_n_ubatch = std::min(ced_full_n_ubatch, ced_dec_n_ubatch);
                reserve_enc();
            } else if (!cparams.pipeline_parallel && host_dec > host_enc) {
                reserve_dec();
                reserve_tg();
                reserve_full();
                reserve_enc();
            } else {
                reserve_enc();
                reserve_tg();
                reserve_dec();
                reserve_full();
                if (!graph_reserve(n_tokens, n_seqs, 1, mctx_enc.get(), false)) {
                    throw std::runtime_error("failed to allocate compute enc_only buffers");
                }
            }
        }

        llama_log_internal((ub_sel && !ubatch_startup) || !sched_reserved ? GGML_LOG_LEVEL_INFO : GGML_LOG_LEVEL_DEBUG,
                "%s: CED split workspace: enc_ub = %u, dec_ub = %u, full_ub = %u\n",
                __func__, n_tokens, ced_dec_n_ubatch, ced_full_n_ubatch);
    } else {
        const uint32_t dec_kv_cap = (kv_dsv4 && kv_dsv4->ced_enabled() && cparams.causal_attn) ? kv_dsv4->get_ced_dec_ubatch_cap() : 0;
        uint32_t n_tokens_pp = dec_kv_cap > 0 ? std::min(n_tokens, dec_kv_cap) : n_tokens;
        uint32_t n_outputs_pp = std::min(n_tokens_pp, cparams.n_outputs_max);

        if (ubatch_hot_free) {
            // with the graphs of the selection and with the ones that compute the complete layers of the tier
            std::vector<size_t> need(backend_ptrs.size(), 0);
            for (int pass = 0; pass < 2; ++pass) {
                ubatch_hot_free = pass == 0;
                std::vector<size_t> sz;
                ubatch_sizes(mctx.get(), n_seqs, n_tokens_pp, sz);
                for (size_t i = 0; i < need.size(); ++i) {
                    need[i] = std::max(need[i], sz[i]);
                }
            }
            ubatch_hot_free = true;
            moe_hot_fit(need, n_cells_kv_res > 0 ? n_cells_kv_res : (ubatch_need > 0 ? ubatch_need : cparams.n_ctx_seq));
        }

        // reserve pp (prompt processing) graph first so that buffers are only allocated once
        {
            auto * gf = graph_reserve(n_tokens_pp, n_seqs, n_outputs_pp, mctx.get(),
                    model.no_alloc(), model.no_alloc() ? backend_buf_exp_size.data() : nullptr);
            // ubatch_auto: the free memory was not enough after all (fragmentation, another process), a smaller ubatch
            while (!gf && ub_sel && n_tokens_pp > ub_min) {
                const uint32_t n_prev = n_tokens_pp;
                n_tokens_pp = std::max(ub_min, n_tokens_pp > 256 ? (n_tokens_pp - 1)/256*256 : ub_min);
                n_tokens = n_tokens_pp;
                n_outputs_pp = std::min(n_tokens_pp, cparams.n_outputs_max);
                cparams.n_ubatch = n_tokens_pp;
                LLAMA_LOG_WARN("%s: ubatch_auto: the compute buffers of n_ubatch = %u failed to allocate, trying %u\n", __func__, n_prev, n_tokens_pp);
                gf = graph_reserve(n_tokens_pp, n_seqs, n_outputs_pp, mctx.get());
            }
            if (!gf) {
                if (cparams.pipeline_parallel) {
                    LLAMA_LOG_WARN("%s: compute buffer allocation failed, retrying without pipeline parallelism\n", __func__);
                    cparams.pipeline_parallel = false;
                    sched_new({
                        /*.max_nodes  =*/ max_nodes,
                        /*.parallel   =*/ false,
                        /*.op_offload =*/ cparams.op_offload,
                    });
                    gf = graph_reserve(n_tokens_pp, n_seqs, n_outputs_pp, mctx.get());
                }
                if (!gf) {
                    throw std::runtime_error("failed to allocate compute pp buffers");
                }
            }

            n_splits_pp        = ggml_backend_sched_get_n_splits(sched.get());
            n_nodes_pp         = ggml_graph_n_nodes(gf);
            n_inputs_pp        = get_gf_res_reserve()->inputs.size();
            n_input_tensors_pp = this->n_input_tensors;

            graph_has_logits = get_gf_res_reserve()->get_logits() != nullptr;
        }

        std::vector<size_t> full_gpu_sizes(backend_ptrs.size(), 0);
        if (!model.no_alloc()) {
            for (size_t i = 0; i < backend_ptrs.size(); ++i) {
                full_gpu_sizes[i] = ggml_backend_sched_get_buffer_size(sched.get(), backend_ptrs[i]);
            }
        }

        // reserve with tg (token generation) graph to get the number of splits and nodes
        if (cparams.training) {
            // no tg graph for training
            n_splits_tg = n_splits_pp;
            n_nodes_tg  = n_nodes_pp;
        } else {
            auto * gf = graph_reserve(n_seqs, n_seqs, n_seqs, mctx.get(), model.no_alloc());
            if (!gf) {
                throw std::runtime_error("failed to allocate compute tg buffers");
            }

            n_splits_tg        = ggml_backend_sched_get_n_splits(sched.get());
            n_nodes_tg         = ggml_graph_n_nodes(gf);
            n_inputs_tg        = get_gf_res_reserve()->inputs.size();
            n_input_tensors_tg = this->n_input_tensors;
        }

        ced_dec_n_ubatch  = n_tokens_pp;
        ced_full_n_ubatch = n_tokens_pp;
        if (!cparams.training && kv_dsv4 && kv_dsv4->ced_enabled()) {
            auto mctx_dec = kv_dsv4->init_full_dec_only();
            if (!mctx_dec) {
                throw std::runtime_error("failed to initialize compute dec_only memory context");
            }
            const uint64_t dec_tail_tot = (uint64_t) kv_dsv4->get_ced_tail_cap() * n_seqs;
            const uint64_t dec_kv_tot   = dec_kv_cap > 0 ? (uint64_t) dec_kv_cap * n_seqs : UINT64_MAX;
            const uint64_t dec_cap_f    = std::min<uint64_t>({ (uint64_t) n_tokens_pp, dec_tail_tot, dec_kv_tot });
            const uint32_t dec_max = std::max<uint32_t>(n_seqs, (uint32_t) (dec_cap_f / n_seqs) * n_seqs);
            const uint32_t dec_min = std::max<uint32_t>(n_seqs, (std::min(dec_max, std::max(n_seqs, 256u)) / n_seqs) * n_seqs);
            uint32_t dec_ub = dec_max;
            // the prompt workspace: decoder chunks no larger than the full graph's buffers hold. not in the small
            // workspace: its search steps by 256 rows, so below that it fell to one row per chunk (a 52-row flush ran as
            // 52 decode-sized steps); the decoder graph of its rows is a little larger there (DS4.1: on CUDA1), and a
            // small workspace grown for short batches has the tier give back what that graph needs (moe_hot_fit)
            if (!model.no_alloc() && !sched_workspace_small) {
                auto dec_fits_full = [&](uint32_t u) -> bool {
                    std::vector<size_t> dec_sizes(backend_ptrs.size(), 0);
                    ggml_cgraph * gf_dec = graph_reserve(u, n_seqs, 1, mctx_dec.get(), true, dec_sizes.data());
                    if (!gf_dec) {
                        return false;
                    }
                    for (size_t i = 0; i < backend_ptrs.size(); ++i) {
                        const auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backend_ptrs[i]));
                        if ((dev_type == GGML_BACKEND_DEVICE_TYPE_GPU || dev_type == GGML_BACKEND_DEVICE_TYPE_IGPU) &&
                                dec_sizes[i] > full_gpu_sizes[i]) {
                            return false;
                        }
                    }
                    return true;
                };
                if (!dec_fits_full(dec_max)) {
                    const uint32_t step = GGML_PAD(256u, n_seqs);
                    uint32_t lo = 1;
                    uint32_t hi = dec_max > step ? (dec_max - 1)/step : 0;
                    uint32_t best = 0;
                    while (lo <= hi) {
                        const uint32_t mid = (lo + hi)/2;
                        if (dec_fits_full(mid * step)) {
                            best = mid * step;
                            lo   = mid + 1;
                        } else {
                            hi = mid - 1;
                        }
                    }
                    dec_ub = best > 0 ? best : (dec_fits_full(dec_min) ? dec_min : n_seqs);
                }
            }
            const uint32_t step_fd = GGML_PAD(256u, n_seqs);
            ggml_cgraph * gf_dec = graph_reserve(dec_ub, n_seqs, 1, mctx_dec.get(), model.no_alloc());
            while (!gf_dec && dec_ub > n_seqs) {
                dec_ub = dec_ub > step_fd ? (dec_ub - 1)/step_fd*step_fd : std::max<uint32_t>(n_seqs, (dec_ub/2/n_seqs)*n_seqs);
                gf_dec = graph_reserve(dec_ub, n_seqs, 1, mctx_dec.get(), model.no_alloc());
            }
            if (!gf_dec) {
                throw std::runtime_error("failed to allocate compute dec_only buffers");
            }
            ced_dec_n_ubatch = dec_ub;
        }

        small_gather(n_tokens_pp, ced_dec_n_ubatch, nullptr);

        // reserve again with pp graph to avoid ggml-alloc reallocations during inference
        {
            // TODO: the worst case graph is not always reached for `n_seqs > 1`
            //       need to implement a more robust mechanism that tries a few different inputs and analyzes the results
            ggml_cgraph * gf = nullptr;
            switch (model.arch) {
                case LLM_ARCH_KIMI_LINEAR:
                case LLM_ARCH_MINIMAX_01:
                    // [TAG_RESERVE_DIAG_DECAY]
                    // the `inp_diag_decay` tensor size scales with `n_seq_tokens^2` which
                    // makes `n_seqs == 1` use more memory for the compute graph compared to `n_seqs > 1`
                    gf = graph_reserve(n_tokens_pp, 1,      n_outputs_pp, mctx.get(), model.no_alloc());
                    break;
                default:
                    gf = graph_reserve(n_tokens_pp, n_seqs, n_outputs_pp, mctx.get(), model.no_alloc());
            };

            if (!gf) {
                throw std::runtime_error("failed to allocate compute pp buffers");
            }
        }
    }

    ubatch_res_cells = n_cells_res;
    ubatch_res_kv    = n_cells_kv_res;
    ubatch_res_seqs  = n_seqs;
    ubatch_res_used  = ubatch_need_used;
    ubatch_res_valid = ub_sel && !ubatch_startup;
    ubatch_res_short = ub_short && n_tokens >= ub_max;

    // the margin covers the small graphs that need more than the measured one, and the alignment and padding of the banks
    for (const auto & [backend, need] : borrow_need) {
        const size_t ib     = std::find(backend_ptrs.begin(), backend_ptrs.end(), backend) - backend_ptrs.begin();
        const size_t have   = model.no_alloc() ? backend_buf_exp_size[ib] : ggml_backend_sched_get_buffer_size(sched.get(), backend);
        const size_t margin = need/4;
        LLAMA_LOG_INFO("%s: %s compute buffer = %.2f MiB, the small ubatches need %.2f MiB + %.2f MiB margin\n", __func__,
                ggml_backend_name(backend), have/1024.0/1024.0, need/1024.0/1024.0, margin/1024.0/1024.0);
        moe_cache->borrow(backend, have > need + margin ? have - need - margin : 0, model.no_alloc());
    }

    for (size_t i = 0; i < backend_ptrs.size(); ++i) {
        ggml_backend_t             backend = backend_ptrs[i];
        ggml_backend_buffer_type_t buft    = backend_buft[i];
        if (!model.no_alloc()) {
            backend_buf_exp_size[i] = ggml_backend_sched_get_buffer_size(sched.get(), backend);
        }
        if (backend_buf_exp_size[i] > 1) {
            llama_log_internal(log_lvl, "%s: %10s compute buffer size = %8.2f MiB\n", __func__,
                    ggml_backend_buft_name(buft),
                    backend_buf_exp_size[i] / 1024.0 / 1024.0);
        }
    }

    {
        const bool diff = n_nodes_pp != n_nodes_tg || n_splits_pp != n_splits_tg ||
                          n_inputs_pp != n_inputs_tg || n_input_tensors_pp != n_input_tensors_tg;

        const auto val = [diff](int v_pp, int v_tg) -> std::string {
            return diff ? format("%d / %d", v_pp, v_tg) : format("%d", v_pp);
        };

        llama_log_internal(log_lvl, "%s: graph%s: nodes = %s, splits = %s, input objects = %s, input tensors = %s\n",
                __func__,
                diff ? format(" (pp bs=%d, tg bs=%d)", n_tokens, n_seqs).c_str() : "",
                val(n_nodes_pp, n_nodes_tg).c_str(),
                val(n_splits_pp, n_splits_tg).c_str(),
                val(n_inputs_pp, n_inputs_tg).c_str(),
                val(n_input_tensors_pp, n_input_tensors_tg).c_str());
    }

    ubatch_hot_free = false;
    if (moe_hot && moe_hot_graph) {
        moe_hot_regrow();
    }
    if (moe_stream) {
        // a prompt computes without the kept tier: the stream treats its experts as its own (the CPU path of a short
        // batch computes them), the batches on the GPU copy the ones it holds on their device from its banks
        llama_moe_hot * obs = moe_hot && moe_hot_graph ? moe_hot.get() : nullptr;
        if (moe_stream->get_hot_observer() != obs) {
            moe_stream->set_hot_observer(obs);
        }
        moe_stream->set_hot_source(moe_hot && !moe_hot_graph ? moe_hot.get() : nullptr);
    }

    const int64_t t_end_us = ggml_time_us();

    llama_log_internal(log_lvl, "%s: reserve took %.2f ms, sched copies = %d\n",
            __func__, (t_end_us - t_start_us)/1000.0, ggml_backend_sched_get_n_copies(sched.get()));
    sched_reserved = true;

    // one line per reservation of a prompt (ubatch_auto) or workspace switch: the compute buffers (old -> new), the
    // budget of ubatch_auto (after the KV cells it plans to map) and the free memory after it
    const bool log_prefill = ub_sel && !ubatch_startup;
    if (log_prefill || switching) {
        const uint32_t n_cells_kv = n_cells_kv_res > 0 ? n_cells_kv_res : (n_cells_res > 0 ? n_cells_res : cparams.n_ctx_seq);
        const std::vector<int64_t> budget = log_prefill ? ubatch_budget(n_cells_kv) : std::vector<int64_t>();
        std::map<ggml_backend_buffer_type_t, int64_t> kv;
        if (log_prefill && kv_grow_step > 0 && memory) {
            const uint64_t need = std::min<uint64_t>(cparams.n_ctx_seq, GGML_PAD((uint64_t) n_cells_kv + kv_grow_ahead, (uint64_t) kv_grow_step));
            kv = kv_bytes(memory->get_cap(), need);
        }
        std::string mem;
        int64_t d_max = 0;
        for (size_t i = 0; i < backend_ptrs.size(); ++i) {
            const int64_t cur = (int64_t) backend_buf_exp_size[i];
            const int64_t old = switching ? (int64_t) old_sizes[i] : cur;
            if (cur <= 1 && old <= 1) {
                continue;
            }
            d_max = std::max<int64_t>(d_max, std::abs(cur - old));
            mem += format("%s%s ", mem.empty() ? "" : ", ", ggml_backend_name(backend_ptrs[i]));
            if (switching) {
                mem += format("%.0f -> ", old/1048576.0);
            }
            mem += format("%.0f", cur/1048576.0);
            if (log_prefill && budget[i] != INT64_MAX) {
                mem += format(" of %.0f", budget[i]/1048576.0);
            }
            mem += " MiB";
            ggml_backend_dev_t dev = ggml_backend_get_device(backend_ptrs[i]);
            const auto it_kv = kv.find(ggml_backend_dev_buffer_type(dev));
            if (it_kv != kv.end() && it_kv->second > 0) {
                mem += format(" after KV +%.0f", it_kv->second/1048576.0);
            }
            if (switching && ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU) {
                size_t available = 0, total = 0;
                ggml_backend_dev_memory(dev, &available, &total);
                mem += format(" (%.0f free)", available/1048576.0);
            }
        }
        const double t_ms = (t_end_us - t_start_us)/1000.0;
        if (monitor->on(LLAMA_MONITOR_TOPIC_TIMELINE)) {
            int32_t mib[3] = { 0, 0, 0 };
            for (size_t i = 0; i < backend_ptrs.size() && i < 3; ++i) {
                mib[i] = (int32_t) (backend_buf_exp_size[i]/1048576);
            }
            monitor->emit(LLAMA_MONITOR_EV_WORKSPACE, sched_workspace_small ? 0 : 1, t_start_us, t_end_us - t_start_us, (int32_t) n_tokens, mib[0], mib[1], mib[2]);
        }
        if (log_prefill) {
            LLAMA_LOG_INFO("%s: prefill: n_ubatch = %u for cells %llu..%s (the prompt ends at %llu): %s, %.0f ms\n", __func__,
                    n_tokens, (unsigned long long) ubatch_need_used, n_cells_res > 0 ? std::to_string(n_cells_res).c_str() : "all",
                    (unsigned long long) ubatch_need_tok, mem.c_str(), t_ms);
            if (prefill.active) {
                prefill.n_res++;
                prefill.t_res += t_ms;
            }
        } else {
            // a switch that barely changes the buffers (the draft context between its batch sizes) at debug
            llama_log_internal(d_max >= 32*1048576 ? GGML_LOG_LEVEL_INFO : GGML_LOG_LEVEL_DEBUG,
                    "workspace_switch: %s %s (%u tokens): %s, %.0f ms\n", log_name(), sched_workspace_small ? "small" : "large",
                    n_tokens, mem.c_str(), t_ms);
        }
    }
}

void llama_context::synchronize() {
    if (!sched) {
        return;
    }

    ggml_backend_sched_synchronize(sched.get());

    // FIXME: if multiple single tokens are evaluated without a synchronization,
    // the stats will be added to the prompt evaluation stats
    // this should only happen when using batch size 1 to evaluate a batch

    // add the evaluation to the stats
    if (n_queued_tokens == 1) {
        if (!cparams.no_perf) {
            t_eval_us += ggml_time_us() - t_compute_start_us;
        }
        n_eval++;
    } else if (n_queued_tokens > 1) {
        if (!cparams.no_perf) {
            t_p_eval_us += ggml_time_us() - t_compute_start_us;
        }
        n_p_eval += n_queued_tokens;
    }

    // get a more accurate load time, upon first eval
    if (n_queued_tokens > 0 && !has_evaluated_once) {
        t_load_us = ggml_time_us() - t_start_us;
        has_evaluated_once = true;
    }

    n_queued_tokens = 0;
    t_compute_start_us = 0;
}

const llama_model & llama_context::get_model() const {
    return model;
}

const llama_cparams & llama_context::get_cparams() const {
    return cparams;
}

ggml_backend_sched_t llama_context::get_sched() const {
    return sched.get();
}

uint32_t llama_context::n_ctx() const {
    return cparams.n_ctx;
}

uint32_t llama_context::n_ctx_seq() const {
    return cparams.n_ctx_seq;
}

uint32_t llama_context::n_batch() const {
    return cparams.n_batch;
}

uint32_t llama_context::n_ubatch() const {
    return cparams.n_ubatch;
}

uint32_t llama_context::n_seq_max() const {
    return cparams.n_seq_max;
}

uint32_t llama_context::n_threads() const {
    return cparams.n_threads;
}

uint32_t llama_context::n_threads_batch() const {
    return cparams.n_threads_batch;
}

llama_memory_t llama_context::get_memory() const {
    return memory.get();
}

bool llama_context::memory_update(bool optimize) {
    if (!memory) {
        return false;
    }

    {
        const auto mctx = memory->init_update(this, optimize);
        switch (mctx->get_status()) {
            case LLAMA_MEMORY_STATUS_SUCCESS:
                {
                    // noop
                } break;
            case LLAMA_MEMORY_STATUS_NO_UPDATE:
                {
                    // no updates need to be performed
                    return false;
                }
            case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
            case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
                {
                    LLAMA_LOG_ERROR("%s: failed to prepare memory update\n", __func__);
                    return false;
                }
        }

        // reset the previous graph results to make sure that they won't be reused
        // TODO: make mctx->apply() report if a graph reserve is needed, then reset graph results only if the memory module reset the scheduler
        for (auto & res : gf_res_prev) {
            res->reset();
        }
        gf_res_prev_active = nullptr;

        // the memory update graphs use the compute buffer without the MoE cache banks
        if (moe_cache) {
            moe_cache->borrow_invalidate();
        }

        if (!mctx->apply()) {
            LLAMA_LOG_ERROR("%s: failed to apply memory update\n", __func__);
        }
    }

    // the memory update can grow the allocator beyond the small workspace (or release the scheduler cleanly): reserve again
    if (sched_workspace_small || sched_need_reserve || !sched) {
        sched_need_reserve = true;
        sched_workspace_recreate = true;
        sched_reserve();
    } else if (ced_use_split_reserve()) {
        // the cells of the reservation in place (sched_reserve), not the full context
        llama_memory_reserve_scope reserve_scope(ubatch_res_valid ? ubatch_res_cells : sched_res_cap);
        llama_memory_reserve_streams_scope streams_scope(n_seqs_reserve() < cparams.n_seq_max ? n_seqs_reserve() : 0);

        auto * kv_dsv4 = get_kv_dsv4();
        const auto mctx     = memory->init_full();
        const auto mctx_enc = kv_dsv4->init_full_enc_only();
        const auto mctx_dec = kv_dsv4->init_full_dec_only();
        if (!mctx || !mctx_enc || !mctx_dec) {
            throw std::runtime_error("failed to initialize memory context");
        }

        const uint32_t n_seqs   = n_seqs_reserve();
        const uint32_t n_tokens = std::min(cparams.n_ctx, cparams.n_ubatch);
        const uint32_t dec_lim  = ced_dec_n_ubatch > 0 ? ced_dec_n_ubatch : n_tokens;
        const uint32_t dec_ub   = std::max<uint32_t>(n_seqs, (dec_lim / n_seqs) * n_seqs);
        const uint32_t full_ub  = std::max<uint32_t>(n_seqs, std::min(n_tokens, ced_full_n_ubatch > 0 ? ced_full_n_ubatch : n_tokens));

        if (!graph_reserve(n_seqs, n_seqs, n_seqs, mctx.get()) ||
                !graph_reserve(dec_ub, n_seqs, 1, mctx_dec.get()) ||
                (full_ub > n_seqs && !graph_reserve(full_ub, n_seqs, std::min(full_ub, cparams.n_outputs_max), mctx.get())) ||
                !graph_reserve(n_tokens, n_seqs, 1, mctx_enc.get())) {
            LLAMA_LOG_ERROR("%s: failed to reserve graph after the memory update\n", __func__);
        }
    } else {
        // the cells of the reservation in place (sched_reserve), not the full context
        llama_memory_reserve_scope reserve_scope(ubatch_res_valid ? ubatch_res_cells : sched_res_cap);
        llama_memory_reserve_streams_scope streams_scope(n_seqs_reserve() < cparams.n_seq_max ? n_seqs_reserve() : 0);

        const auto mctx = memory->init_full();
        if (!mctx) {
            throw std::runtime_error("failed to initialize memory context");
        }

        const uint32_t n_seqs = n_seqs_reserve();
        uint32_t n_tokens = std::min(cparams.n_ctx, cparams.n_ubatch);
        if (auto * kv_dsv4 = get_kv_dsv4(); kv_dsv4 && kv_dsv4->ced_enabled() && cparams.causal_attn) {
            const uint32_t dec_kv_cap = kv_dsv4->get_ced_dec_ubatch_cap();
            if (dec_kv_cap > 0) {
                n_tokens = std::min(n_tokens, dec_kv_cap);
            }
        }

        const uint32_t n_outputs_max = std::min(n_tokens, cparams.n_outputs_max);

        auto * gf = graph_reserve(n_tokens, n_seqs, n_outputs_max, mctx.get());
        if (!gf) {
            LLAMA_LOG_ERROR("%s: failed to reserve graph after the memory update\n", __func__);
        }
    }

    return true;
}

enum llama_pooling_type llama_context::pooling_type() const {
    return cparams.pooling_type;
}

float * llama_context::get_logits() {
    output_reorder();

    return logits.data;
}

int64_t llama_context::output_resolve_row(int32_t i) const {
    int64_t j = -1;

    // support negative indices (last output row)
    if (i < 0) {
        j = n_outputs + i;
        if (j < 0) {
            throw std::runtime_error(format("negative index out of range [0, %d)", n_outputs));
        }
    } else if ((size_t) i >= output_ids.size()) {
        throw std::runtime_error(format("out of range [0, %zu)", output_ids.size()));
    } else {
        // use output_ids to translate the batch token index into a row number
        // that holds this token's data.
        j = output_ids[i];
    }

    if (j < 0) {
        // the batch token was not configured to output anything
        throw std::runtime_error(format("batch.logits[%d] != true", i));
    }

    if (j >= n_outputs) {
        throw std::runtime_error(format("corrupt output buffer (j=%" PRId64 ", n_outputs=%d)", j, n_outputs));
    }

    return j;
}

float * llama_context::get_logits_ith(int32_t i) {
    output_reorder();

    try {
        if (logits.data == nullptr) {
            throw std::runtime_error("no logits");
        }

        const int64_t j = output_resolve_row(i);
        return logits.data + j*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid logits id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings() {
    output_reorder();

    return embd.data;
}

llama_token * llama_context::get_sampled_tokens()  const{
    return sampling.sampled.data;
}

float * llama_context::get_embeddings_ith(int32_t i) {
    output_reorder();

    try {
        if (embd.data == nullptr) {
            throw std::runtime_error("no embeddings");
        }

        const int64_t j = output_resolve_row(i);
        const uint32_t n_embd_out = model.hparams.n_embd_out();
        return embd.data + j*n_embd_out;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid embeddings id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings_seq(llama_seq_id seq_id) {
    auto it = embd_seq.find(seq_id);
    if (it == embd_seq.end()) {
        return nullptr;
    }

    return it->second.data();
}

float * llama_context::get_embeddings_nextn() {
    output_reorder();

    return embd_nextn.data;
}

float * llama_context::get_embeddings_nextn_ith(int32_t i) {
    output_reorder();

    try {
        if (embd_nextn.data == nullptr) {
            throw std::runtime_error("no nextn embeddings");
        }

        const uint32_t n_embd = model.hparams.n_embd_nextn();

        if (!cparams.embeddings_nextn_masked) {
            // unmasked: nextn rows are stored densely, indexed by raw token position.
            if (i < 0 || (size_t)(i + 1) * n_embd > embd_nextn.size) {
                throw std::runtime_error(format("out of range [0, %zu)", embd_nextn.size / n_embd));
            }
            return embd_nextn.data + (size_t) i * n_embd;
        }

        const int64_t j = output_resolve_row(i);
        return embd_nextn.data + j*n_embd;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid nextn embeddings id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings_layer_inp(uint32_t lid) {
    output_reorder();

    GGML_ASSERT(lid < embd_layer_inp.size() && embd_layer_inp[lid].has_data());

    return embd_layer_inp[lid].data;
}

llama_token llama_context::get_sampled_token_ith(int32_t idx) {
    output_reorder();

    if (!sampling.sampled.has_data()) {
        return LLAMA_TOKEN_NULL;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        GGML_ASSERT(row < (int64_t) sampling.sampled.size);
        return sampling.sampled.data[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled token id %d, reason: %s\n", __func__, idx, err.what());
        return LLAMA_TOKEN_NULL;
    }
}

float * llama_context::get_sampled_probs_ith(int32_t idx) {
    output_reorder();

    if (!sampling.probs.has_data()) {
        return nullptr;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.probs_count.size() || sampling.probs_count[row] == 0) {
            return nullptr;
        }
        return sampling.probs.data + row*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled probs id %d, reason: %s\n", __func__, idx, err.what());
        return nullptr;
    }
}

float * llama_context::get_sampled_logits_ith(int32_t idx) {
    output_reorder();

    if (!sampling.logits.has_data()) {
        return nullptr;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.logits_count.size() || sampling.logits_count[row] == 0) {
            return nullptr;
        }
        return sampling.logits.data + row*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled logits id %d, reason: %s\n", __func__, idx, err.what());
        return nullptr;
    }
}

const llama_token * llama_context::get_sampled_candidates_ith(int32_t idx) {
    output_reorder();

    try {
        const int64_t row = output_resolve_row(idx);
        if (sampling.candidates.has_data() &&
            (size_t) row < sampling.candidates_count.size() &&
            sampling.candidates_count[row] > 0) {
            return sampling.candidates.data + row*model.vocab.n_tokens();
        }
    } catch (const std::exception & err) {
        // fallback to full vocab list
        GGML_UNUSED(err);
    }

    return sampling.token_ids_full_vocab.data();
}

size_t llama_context::get_sampled_candidates_count(int32_t idx) {
    output_reorder();

    if (!sampling.candidates.has_data()) {
        return 0;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.candidates_count.size()) {
            return 0;
        }
        return sampling.candidates_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled candidates count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}

size_t llama_context::get_sampled_logits_count(int32_t idx) {
    output_reorder();

    if (!sampling.logits.has_data()) {
        return model.vocab.n_tokens();
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.logits_count.size()) {
            return 0;
        }
        return sampling.logits_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled logits count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}

size_t llama_context::get_sampled_probs_count(int32_t idx) {
    output_reorder();

    if (!sampling.probs.has_data()) {
        return 0;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.probs_count.size()) {
            return 0;
        }
        return sampling.probs_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled probs count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}


void llama_context::attach_threadpool(
           ggml_threadpool_t threadpool,
           ggml_threadpool_t threadpool_batch) {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->threadpool       = threadpool;
    this->threadpool_batch = threadpool_batch ? threadpool_batch : threadpool;
}

void llama_context::detach_threadpool() {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->threadpool       = nullptr;
    this->threadpool_batch = nullptr;
}

void llama_context::set_n_threads(int32_t n_threads, int32_t n_threads_batch) {
    LLAMA_LOG_DEBUG("%s: n_threads = %d, n_threads_batch = %d\n", __func__, n_threads, n_threads_batch);

    cparams.n_threads       = n_threads;
    cparams.n_threads_batch = n_threads_batch;
}

void llama_context::set_abort_callback(bool (*abort_callback)(void * data), void * abort_callback_data) {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->abort_callback      = abort_callback;
    this->abort_callback_data = abort_callback_data;

    for (auto & backend : backends) {
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend.get()));
        if (reg) {
            auto * set_abort_callback_fn = (ggml_backend_set_abort_callback_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_abort_callback");
            if (set_abort_callback_fn) {
                set_abort_callback_fn(backend.get(), this->abort_callback, this->abort_callback_data);
            }
        }
    }
}

void llama_context::set_embeddings(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    // the toggle changes the graph shape (pooled: logits only; pooling NONE: the reserve graph outputs all tokens,
    // which crashed ggml_gallocr on the first /completion), so re-reserve on every toggle
    if (cparams.embeddings != value) {
        sched_need_reserve = true;
    }

    cparams.embeddings = value;
}

void llama_context::set_embeddings_nextn(bool value, bool masked) {
    LLAMA_LOG_DEBUG("%s: value = %d, masked = %d\n", __func__, value, masked);

    if (cparams.embeddings_nextn != value || cparams.embeddings_nextn_masked != masked) {
        // these flags change the graph shape
        sched_need_reserve = true;
    }

    cparams.embeddings_nextn        = value;
    cparams.embeddings_nextn_masked = masked;

    // the device rows are batch rows of the unmasked extraction
    if (cparams.embeddings_nextn_dev && (!value || masked)) {
        cparams.embeddings_nextn_dev = false;
        h_nextn_dev_alloc();
    }
}

llama_kv_cache_dsv4 * llama_context::get_kv_dsv4() const {
    return dynamic_cast<llama_kv_cache_dsv4 *>(memory.get());
}

bool llama_context::ced_use_split_reserve() const {
    if (cparams.training || !cparams.causal_attn || cparams.embeddings || cparams.embeddings_nextn ||
            cparams.ctx_type != LLAMA_CONTEXT_TYPE_DEFAULT) {
        return false;
    }
    const auto * kv_dsv4 = get_kv_dsv4();
    if (!kv_dsv4 || !kv_dsv4->ced_enabled()) {
        return false;
    }
    const int32_t L_dec   = kv_dsv4->get_ced_dec_layer();
    const int32_t n_layer = (int32_t) model.hparams.n_layer();
    bool has_any_li = false;
    for (size_t il = 0; il < cparams.embeddings_layer_inp.size(); ++il) {
        if (cparams.embeddings_layer_inp[il]) {
            has_any_li = true;
            if ((int32_t) il < L_dec || (int32_t) il >= n_layer) {
                return false;
            }
        }
    }
    if (has_any_li && (cparams.embeddings_layer_inp_tail == 0 || cparams.embeddings_layer_inp_tail > cparams.n_batch)) {
        return false;
    }
    return true;
}

void llama_context::ced_update_tail_cap_for_li() {
    auto * kv_dsv4 = get_kv_dsv4();
    if (!kv_dsv4 || !kv_dsv4->ced_enabled() || cparams.embeddings_layer_inp_tail == 0) {
        return;
    }

    const int32_t L_dec   = kv_dsv4->get_ced_dec_layer();
    const int32_t n_layer = (int32_t) model.hparams.n_layer();
    int32_t il_li_max = -1;
    for (int32_t il = L_dec; il < n_layer; ++il) {
        if ((size_t) il < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[il]) {
            il_li_max = il;
        }
    }
    if (il_li_max < 0) {
        il_li_max = n_layer - 1;
    }

    const uint32_t req =
        (uint32_t) (il_li_max - L_dec) * (kv_dsv4->get_ced_n_swa() - 1) +
        cparams.embeddings_layer_inp_tail +
        2 * kv_dsv4->get_n_rs_seq();
    kv_dsv4->ced_ensure_tail_cap(req);
}

void llama_context::set_embeddings_layer_inp(uint32_t lid, bool enable) {
    LLAMA_LOG_DEBUG("%s: lid = %d, enable = %d\n", __func__, lid, enable);

    GGML_ASSERT(lid <= model.hparams.n_layer());

    cparams.embeddings_layer_inp[lid] = enable;

    ced_update_tail_cap_for_li();

    // note: without this reserve, the draft acceptance drops to zero. not sure why - this is unexpected
    sched_need_reserve = true;

    if (cparams.embeddings_layer_inp_dev) {
        layer_inp_dev_alloc();
    }
}

bool llama_context::set_embeddings_layer_inp_attn(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    // only the hyper-connection graphs have an attention input that differs from the layer input
    if (value && model.arch != LLM_ARCH_QWEN4EXP) {
        return false;
    }

    if (cparams.embeddings_layer_inp_attn != value) {
        sched_need_reserve = true;
    }

    cparams.embeddings_layer_inp_attn = value;

    return true;
}

void llama_context::set_embeddings_layer_inp_dev(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    if (cparams.embeddings_layer_inp_dev != value) {
        sched_need_reserve = true;
    }

    cparams.embeddings_layer_inp_dev = value;

    layer_inp_dev_alloc();
}

float * llama_context::get_embeddings_span(int32_t span) {
    auto it = embd_span.find(span);
    if (it == embd_span.end()) {
        return nullptr;
    }

    return it->second.data();
}

void llama_context::output_embd_spans(const llama_ubatch & ubatch, ggml_tensor * t_embd_span) {
    ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(sched.get(), t_embd_span);
    GGML_ASSERT(backend_embd != nullptr);

    const auto spans = llama_ubatch_get_spans(ubatch);
    GGML_ASSERT((int64_t) spans.size() <= t_embd_span->ne[1]);

    const size_t n_row = t_embd_span->ne[0];
    for (size_t s = 0; s < spans.size(); ++s) {
        auto & out = embd_span[spans[s].id];
        out.resize(n_row);
        ggml_backend_tensor_get_async(backend_embd, t_embd_span, out.data(), s*n_row*sizeof(float), n_row*sizeof(float));
    }
}

void llama_context::set_embeddings_layer_inp_tail(uint32_t tail_len) {
    LLAMA_LOG_DEBUG("%s: tail_len = %u\n", __func__, tail_len);

    auto * kv_dsv4 = get_kv_dsv4();
    const bool prev_split   = ced_use_split_reserve();
    const uint32_t prev_cap = kv_dsv4 ? kv_dsv4->get_ced_tail_cap() : 0;

    cparams.embeddings_layer_inp_tail = tail_len;
    ced_update_tail_cap_for_li();

    if (ced_use_split_reserve() != prev_split || (kv_dsv4 && kv_dsv4->get_ced_tail_cap() != prev_cap)) {
        sched_need_reserve = true;
    }
}

int32_t llama_context::ced_layer_inp_status(
        llama_seq_id seq_id,
        llama_pos * pos_beg_out,
        int32_t * row_beg_out,
        int32_t * n_rows_out) const {
    if (seq_id < 0 || (size_t) seq_id >= ced_li_status.size()) {
        return -1;
    }
    const auto & st = ced_li_status[seq_id];
    const auto * kv_dsv4 = get_kv_dsv4();
    if (st.status == 0) {
        if (!kv_dsv4 || !kv_dsv4->ced_has_deferred(seq_id)) {
            return -1;
        }
    } else if (st.status == 1) {
        if (!kv_dsv4 || kv_dsv4->ced_has_deferred(seq_id) || st.n_rows <= 0 ||
                kv_dsv4->seq_pos_max(seq_id) != st.pos_beg + st.n_rows - 1) {
            return -1;
        }
    }
    if (pos_beg_out) {
        *pos_beg_out = st.pos_beg;
    }
    if (row_beg_out) {
        *row_beg_out = st.row_beg;
    }
    if (n_rows_out) {
        *n_rows_out = st.n_rows;
    }
    return st.status;
}

void llama_context::ced_clear_layer_inp_status(llama_seq_id seq_id) {
    if (seq_id < 0) {
        for (auto & st : ced_li_status) {
            st = {};
        }
        return;
    }
    if ((size_t) seq_id < ced_li_status.size()) {
        ced_li_status[seq_id] = {};
    }
}

template<typename T>
static void copy_tensor_async_rows(
    const std::vector<ggml_tensor *> & tensors,
    const buffer_view<T> & dst,
    size_t stride,
    uint32_t row_offset,
    ggml_backend_sched_t sched,
    std::vector<uint32_t> * counts = nullptr);

static bool needs_raw_logits(const llama_ubatch & ubatch, const std::map<llama_seq_id, llama_sampler *> & samplers);

int llama_context::ced_flush_decoder(const std::vector<ced_flush_req> & reqs, bool from_decode, uint8_t trigger) {
    if (!monitor->on(LLAMA_MONITOR_TOPIC_TIMELINE)) {
        return ced_flush_decoder_run(reqs, from_decode);
    }
    const int64_t t0 = ggml_time_us();
    monitor_dec_tokens = 0;
    monitor_dec_chunks = 0;
    const int rc = ced_flush_decoder_run(reqs, from_decode);
    if (monitor_dec_chunks > 0) {
        monitor->emit(LLAMA_MONITOR_EV_CED_DECODER, trigger, t0, ggml_time_us() - t0, monitor_dec_tokens, monitor_dec_chunks, (int32_t) reqs.size(), rc);
    }
    return rc;
}

int llama_context::ced_flush_decoder_run(const std::vector<ced_flush_req> & reqs, bool from_decode) {
    auto * kv_dsv4 = get_kv_dsv4();
    if (!kv_dsv4 || !kv_dsv4->ced_enabled() || reqs.empty()) {
        return 0;
    }

    const auto & hparams = model.hparams;
    const int32_t  L_dec    = kv_dsv4->get_ced_dec_layer();
    const int32_t  n_layer  = (int32_t) hparams.n_layer();
    const uint32_t hc       = kv_dsv4->get_ced_hc_mult();
    const uint32_t n_embd   = kv_dsv4->get_ced_n_embd();
    const size_t   h_stride = (size_t) hc * n_embd;
    const int64_t  n_vocab  = model.vocab.n_tokens();
    const bool     has_samplers = !sampling.samplers.empty();

    bool has_any_li = false;
    bool has_enc_li = false;
    for (size_t il = 0; il < cparams.embeddings_layer_inp.size(); ++il) {
        if (cparams.embeddings_layer_inp[il]) {
            has_any_li = true;
            if ((int32_t) il < L_dec || (int32_t) il >= n_layer) {
                has_enc_li = true;
            }
        }
    }
    bool want_li = has_any_li && !has_enc_li && cparams.embeddings_layer_inp_tail > 0 && cparams.embeddings_layer_inp_tail <= cparams.n_batch;

    if (!from_decode) {
        bool     any_deferred = false;
        uint32_t max_flush    = 0;
        uint32_t n_cells      = 0;
        size_t   total_li_rows = 0;
        const uint32_t tail_cap = kv_dsv4->get_ced_tail_cap();
        for (const auto & req : reqs) {
            const llama_pos p_enc = kv_dsv4->seq_pos_max(req.seq_id);
            const llama_pos p_dec = kv_dsv4->seq_dec_pos_max(req.seq_id);
            if (p_enc > p_dec) {
                any_deferred = true;
                n_cells = std::max(n_cells, (uint32_t) p_enc + 1);
                const uint32_t diff = (uint32_t) (p_enc - p_dec);
                max_flush = std::max(max_flush, std::min(diff, tail_cap)); // the rows start after the decoded ones
                if (want_li) {
                    const llama_pos p_floor    = std::max<llama_pos>(0, p_dec + 1);
                    const llama_pos li_pos_beg = std::max<llama_pos>(p_floor, p_enc - (llama_pos) cparams.embeddings_layer_inp_tail + 1);
                    total_li_rows += (size_t) (p_enc - li_pos_beg + 1);
                }
            }
        }
        if (!any_deferred) {
            return 0;
        }
        if (want_li && total_li_rows > cparams.n_batch) {
            want_li = false;
        }
        // a short flush runs in the small workspace, grown for its rows, with the tier (short_batch); a longer one in
        // the large workspace
        const uint32_t n_flush_rows = max_flush*(uint32_t) reqs.size();
        const bool flush_short = short_batch(n_flush_rows, false);
        // the prompt workspace of a batch of fewer sequences (a planned step of some prompts of the group) holds the
        // decoder rows of those: reserved again for the sequences of the flush when that takes fewer chunks, as the
        // planner counted them (llama_ubatch_query)
        bool res_fewer = false;
        if (ubatch_auto && !sched_workspace_small && ubatch_res_valid && ubatch_res_seqs < (uint32_t) reqs.size() &&
                ced_dec_n_ubatch < n_flush_rows) {
            uint32_t dec_ub = 0;
            const auto chunks = [&](uint32_t ub) {
                ub = std::max(1u, ub);
                return (n_flush_rows + ub - 1)/ub;
            };
            res_fewer = ubatch_query((uint32_t) reqs.size(), n_cells, false, nullptr, nullptr, 0, 0, nullptr, nullptr, &dec_ub) == 0 &&
                chunks(dec_ub) < chunks(ced_dec_n_ubatch);
        }
        if (sched_need_reserve || res_fewer || (sched_workspace_small && sched_decode_workspace > 0 && max_flush > sched_decode_workspace &&
                (!flush_short || n_flush_rows > small_tokens(n_seqs_reserve())))) {
            const bool flush_large = !sched_workspace_small || (max_flush > sched_decode_workspace && !flush_short);
            if (!sched_reserve_for_batch(n_flush_rows, false, false, flush_large, (uint32_t) reqs.size(), 0, max_flush)) {
                return -2;
            }
        } else if (small_seqs_grow((uint32_t) reqs.size())) {
            // a merged flush of more sequences than decode together
            try {
                sched_reserve();
            } catch (const std::exception & e) {
                LLAMA_LOG_ERROR("%s: reservation failed: %s\n", __func__, e.what());
                return -2;
            }
        }
        memory_update(false);
        if (want_li) {
            if (cparams.embeddings_layer_inp_dev) {
                if (layer_inp_dev && ev_layer_inp_read && ev_layer_inp_read_recorded) {
                    ggml_backend_event_wait(layer_inp_backend, ev_layer_inp_read.get());
                }
            } else {
                bool need_alloc = false;
                for (size_t il = 0; il < cparams.embeddings_layer_inp.size(); ++il) {
                    if (cparams.embeddings_layer_inp[il] && !embd_layer_inp[il].has_data()) {
                        need_alloc = true;
                        break;
                    }
                }
                if (need_alloc && output_reserve(0) == 0 && !buf_output) {
                    return -2;
                }
            }
        }
    }

    bool wrote_layer_inp_dev = false;

    // one sequence: its tail in chunks, each pruned to the rows its outputs need
    const auto flush_one = [&](const ced_flush_req & req) -> int {
        const llama_seq_id s = req.seq_id;
        const llama_pos p_enc = kv_dsv4->seq_pos_max(s);
        const llama_pos p_dec = kv_dsv4->seq_dec_pos_max(s);
        if (p_enc <= p_dec) {
            return 0;
        }

        const llama_pos p_floor = std::max<llama_pos>(0, p_dec + 1);
        llama_pos li_pos_beg = p_enc + 1;
        int32_t   li_n_rows  = 0;
        std::vector<llama_pos> p_li_min(n_layer, p_enc + 1);
        if (want_li) {
            li_pos_beg = std::max<llama_pos>(p_floor, p_enc - (llama_pos) cparams.embeddings_layer_inp_tail + 1);
            li_n_rows  = (int32_t) (p_enc - li_pos_beg + 1);
            for (int32_t il = L_dec; il < n_layer; ++il) {
                if ((size_t) il < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[il]) {
                    p_li_min[il] = li_pos_beg;
                }
            }
        }

        std::vector<llama_pos> K_min, O_min;
        kv_dsv4->ced_compute_layer_bounds(p_enc, p_dec, req.out_pos >= 0 ? req.out_pos : p_enc + 1, p_li_min, K_min, O_min);
        const llama_pos p_start = K_min[L_dec];
        if (p_start > p_enc) {
            return 0;
        }

        if (p_dec >= 0 && p_start > p_dec + 1) {
            kv_dsv4->ced_reset_dec_seq(s);
        }

        std::vector<float>     tail_h;
        std::vector<float>     tail_pre;
        std::vector<llama_pos> tail_pos;
        std::vector<int8_t>    tail_is_embd;
        kv_dsv4->ced_extract_tail_range(s, p_start, tail_h, tail_pre, tail_pos, tail_is_embd);

        const uint32_t n_tail = (uint32_t) tail_pos.size();
        const uint32_t dec_kv_cap = kv_dsv4->get_ced_dec_ubatch_cap();
        uint32_t n_ub = std::max<uint32_t>(1, ced_dec_n_ubatch > 0 ? ced_dec_n_ubatch : cparams.n_ubatch);
        if (dec_kv_cap > 0) {
            n_ub = std::min(n_ub, dec_kv_cap);
        }

        std::vector<llama_ubatch>        ubatches;
        std::vector<llama_dsv4_ced_plan> ced_plans;

        // the chunks are pruned, each a graph of its own shape, and the allocator lays each out on its own: a chunk must
        // fit what the prompt workspace may take (the dec_ub of the reservation is measured on one unpruned shape; DS4.1
        // at 176k cells: a 1536-row chunk needed 9.2 GB with 6.9 GB reserved). measured at the cells of the reservation,
        // as the chunks are laid out below; a chunk that does not fit lowers the chunk size by 256 rows.
        std::vector<int64_t> fit_budget;
        const auto chunks_fit = [&]() -> bool {
            if (!ubatch_res_valid || sched_workspace_small) {
                return true;
            }
            if (fit_budget.empty()) {
                fit_budget = ubatch_budget(ubatch_res_cells);
                for (size_t i = 0; i < backend_ptrs.size() && i < fit_budget.size(); ++i) {
                    if (fit_budget[i] != INT64_MAX && sched) {
                        fit_budget[i] = std::max<int64_t>(fit_budget[i],
                                (int64_t) ggml_backend_sched_get_buffer_size(sched.get(), backend_ptrs[i]));
                    }
                }
            }
            llama_memory_reserve_scope scope(ubatch_res_cells);
            for (size_t u = 0; u < ubatches.size(); ++u) {
                const auto & ub = ubatches[u];
                const uint32_t n_out = (req.out_pos >= 0 && ub.output[ub.n_tokens - 1] != 0) ? 1 : 0;
                const auto mctx_res = kv_dsv4->init_dec_only(s, { ub }, { ced_plans[u] });
                std::vector<size_t> sizes(backend_ptrs.size(), 0);
                if (!mctx_res || mctx_res->get_status() != LLAMA_MEMORY_STATUS_SUCCESS ||
                        !graph_reserve(ub.n_tokens, 1, n_out, mctx_res.get(), true, sizes.data(), true)) {
                    return false;
                }
                for (size_t i = 0; i < backend_ptrs.size(); ++i) {
                    if ((int64_t) sizes[i] > fit_budget[i]) {
                        return false;
                    }
                }
            }
            return true;
        };

        while (true) {
            ubatches.clear();
            ced_plans.clear();
            const uint32_t rem = n_tail % n_ub;
            for (uint32_t cbeg = 0; cbeg < n_tail; ) {
                const uint32_t nc   = (cbeg == 0 && rem > 0) ? rem : std::min(n_ub, n_tail - cbeg);
                const uint32_t cend = cbeg + nc;

                llama_ubatch ub = {};
                auto data = std::make_shared<llama_ubatch::data_t>();
                data->pos.assign(tail_pos.begin() + cbeg, tail_pos.begin() + cend);
                data->n_seq_id.assign(nc, 1);
                data->seq_id_data.assign(nc, s);
                data->seq_id.resize(nc);
                for (uint32_t k = 0; k < nc; ++k) {
                    data->seq_id[k] = &data->seq_id_data[k];
                }
                data->seq_id_unq = { s };
                data->seq_idx.assign(LLAMA_MAX_SEQ, -1);
                data->seq_idx[s] = 0;
                data->output.assign(nc, 0);
                if (req.out_pos >= 0 && cend == n_tail && tail_pos.back() == req.out_pos) {
                    data->output[nc - 1] = 1;
                }
                data->batch_idxs.resize(nc);
                for (uint32_t k = 0; k < nc; ++k) {
                    data->batch_idxs[k] = (int32_t) k;
                }

                ub.b_equal_seqs   = 1;
                ub.n_tokens       = nc;
                ub.n_seq_tokens   = nc;
                ub.n_seqs         = 1;
                ub.n_seqs_unq     = 1;
                ub.n_pos          = 1;
                ub.token          = nullptr;
                ub.embd           = nullptr;
                ub.embd_state     = nullptr;
                ub.embd_row       = nullptr;
                ub.pos            = data->pos.data();
                ub.n_seq_id       = data->n_seq_id.data();
                ub.seq_id         = data->seq_id.data();
                ub.seq_id_unq     = data->seq_id_unq.data();
                ub.seq_idx        = data->seq_idx.data();
                ub.output         = data->output.data();
                ub.type           = nullptr;
                ub.span           = nullptr;
                ub.span_type      = nullptr;
                ub.attn_scope     = nullptr;
                ub.data           = std::move(data);

                llama_dsv4_ced_plan plan;
                plan.mode = LLAMA_DSV4_CED_DEC_ONLY;
                kv_dsv4->ced_map_chunk_bounds(tail_pos.data() + cbeg, nc, K_min, O_min, plan.k_start, plan.o_start);
                plan.dec_h_enc    = tail_h.data()   + (size_t) cbeg * h_stride;
                plan.dec_pre_prev = tail_pre.data() + (size_t) cbeg * hc;
                plan.dec_is_embd  = tail_is_embd.data() + cbeg;

                bool has_vl = false;
                bool all_vl = true;
                for (uint32_t k = 0; k < nc; ++k) {
                    if (tail_is_embd[cbeg + k] != 0) {
                        has_vl = true;
                    } else {
                        all_vl = false;
                    }
                }
                plan.dec_has_vl = has_vl;
                plan.dec_all_vl = all_vl;

                if (want_li && li_pos_beg <= p_enc) {
                    const int32_t li_s = (int32_t) (std::lower_bound(tail_pos.data() + cbeg, tail_pos.data() + cend, li_pos_beg) - (tail_pos.data() + cbeg));
                    if (li_s < (int32_t) nc) {
                        plan.li_start      = li_s;
                        plan.li_dst_offset = req.li_row_base + (int64_t) (tail_pos[cbeg + li_s] - li_pos_beg);
                    } else {
                        plan.li_start      = (int32_t) nc;
                        plan.li_dst_offset = 0;
                    }
                } else {
                    plan.li_start      = (int32_t) nc;
                    plan.li_dst_offset = 0;
                }

                ubatches.push_back(std::move(ub));
                ced_plans.push_back(std::move(plan));
                cbeg = cend;
            }
            if (n_ub <= 256 || chunks_fit()) {
                break;
            }
            n_ub = std::max<uint32_t>(256, (n_ub - 1)/256*256);
            ced_dec_n_ubatch = n_ub;
            LLAMA_LOG_INFO("%s: CED: decoder chunks of %u rows (the workspace does not hold larger ones at %u cells)\n",
                    __func__, n_ub, ubatch_res_cells);
        }

        auto mctx_dec = kv_dsv4->init_dec_only(s, std::move(ubatches), std::move(ced_plans));
        if (!mctx_dec || mctx_dec->get_status() != LLAMA_MEMORY_STATUS_SUCCESS) {
            return -2;
        }

        do {
            const auto & ub = mctx_dec->get_ubatch();
            n_outputs = (req.out_pos >= 0 && ub.output[ub.n_tokens - 1] != 0) ? 1 : 0;

            // the chunk (pruned: a shape of its own) is laid out at the cells of the prompt reservation first, so that the
            // allocator reuses that layout for it. otherwise it lays the new graph out at the current sizes, and that
            // layout is not monotonic in them: DS4.1 at 176k cells, a 1536-row chunk took 8.7 GB with 6.9 GB reserved
            if (ubatch_res_valid && !sched_workspace_small) {
                const auto & plan = static_cast<const llama_kv_cache_dsv4_context *>(mctx_dec.get())->get_ced_plan();
                llama_memory_reserve_scope scope(ubatch_res_cells);
                const auto mctx_res = kv_dsv4->init_dec_only(s, { ub }, { plan });
                if (!mctx_res || mctx_res->get_status() != LLAMA_MEMORY_STATUS_SUCCESS ||
                        !graph_reserve(ub.n_tokens, 1, n_outputs, mctx_res.get(), false, nullptr, true)) {
                    LLAMA_LOG_WARN("%s: CED: no layout of the decoder chunk at the reserved cells\n", __func__);
                }
            }

            ggml_status status;
            monitor_ub_kind = LLAMA_MONITOR_UB_DECODER;
            const auto * res = process_ubatch(ub, ctx_type_to_graph_type(cparams.ctx_type), mctx_dec.get(), status);
            monitor_ub_kind = LLAMA_MONITOR_UB_FULL;
            if (!res) {
                kv_dsv4->ced_reset_dec_seq(s);
                switch (status) {
                    case GGML_STATUS_ABORTED:      return  2;
                    case GGML_STATUS_ALLOC_FAILED: return -2;
                    case GGML_STATUS_FAILED:       return -3;
                    case GGML_STATUS_SUCCESS:      GGML_ABORT("should not happen");
                }
            }

            if (n_outputs > 0) {
                auto * t_logits = res->get_logits();
                if (logits.data && t_logits && needs_raw_logits(ub, sampling.samplers)) {
                    ggml_backend_t backend_res = ggml_backend_sched_get_tensor_backend(sched.get(), t_logits);
                    GGML_ASSERT(backend_res != nullptr);
                    GGML_ASSERT(req.out_row >= 0 && (req.out_row + 1) * n_vocab <= (int64_t) logits.size);
                    ggml_backend_tensor_get_async(backend_res, t_logits, logits.data + req.out_row * n_vocab, 0, n_vocab * sizeof(float));
                }
                if (has_samplers) {
                    const auto stride = (size_t) n_vocab;
                    const uint32_t out_row_u = (uint32_t) req.out_row;
                    copy_tensor_async_rows(res->t_sampled,        sampling.sampled,    1,      out_row_u, sched.get());
                    copy_tensor_async_rows(res->t_sampled_logits, sampling.logits,     stride, out_row_u, sched.get(), &sampling.logits_count);
                    copy_tensor_async_rows(res->t_sampled_probs,  sampling.probs,      stride, out_row_u, sched.get(), &sampling.probs_count);
                    copy_tensor_async_rows(res->t_candidates,     sampling.candidates, stride, out_row_u, sched.get(), &sampling.candidates_count);
                }
            }

            if (want_li && !res->ced_skip_layer_inp && res->ced_li_start < (int32_t) ub.n_tokens) {
                if (cparams.embeddings_layer_inp_dev) {
                    wrote_layer_inp_dev = true;
                } else {
                    extract_layer_inputs(res, (size_t) res->ced_li_dst_offset, (size_t) (ub.n_tokens - res->ced_li_start));
                }
            }
        } while (mctx_dec->next());

        kv_dsv4->ced_clear_tail(s, false);
        if (want_li && li_n_rows > 0 && (size_t) s < ced_li_status.size()) {
            ced_li_status[s] = { 1, li_pos_beg, (int32_t) req.li_row_base, li_n_rows };
        }
        return 0;
    };

    // several sequences in consecutive streams (ascending ids): one decoder pass for all of them. their tails end
    // together, in chunks of the same rows per sequence, a shorter tail with leading padding rows (llama_ubatch::pad);
    // streams its experts once for the group instead of once per sequence (LLAMA_DSV4_CED_MERGE=0: per sequence)
    const auto flush_run = [&](const std::vector<ced_flush_req> & run, bool & merged) -> int {
        merged = false;
        struct seq_tail {
            ced_flush_req          req;
            llama_pos              li_pos_beg = -1;
            int32_t                li_n_rows  = 0;
            std::vector<float>     h;
            std::vector<float>     pre;
            std::vector<llama_pos> pos;
            std::vector<int8_t>    is_embd;
            std::vector<llama_pos> K_min;
            std::vector<llama_pos> O_min;
        };

        // the rows of each sequence as flush_one would take them
        std::vector<seq_tail> st;
        for (const auto & req : run) {
            const llama_seq_id s = req.seq_id;
            const llama_pos p_enc = kv_dsv4->seq_pos_max(s);
            const llama_pos p_dec = kv_dsv4->seq_dec_pos_max(s);
            if (p_enc <= p_dec) {
                continue;
            }
            const llama_pos p_floor = std::max<llama_pos>(0, p_dec + 1);
            seq_tail t;
            t.req        = req;
            t.li_pos_beg = p_enc + 1;
            std::vector<llama_pos> p_li_min(n_layer, p_enc + 1);
            if (want_li) {
                t.li_pos_beg = std::max<llama_pos>(p_floor, p_enc - (llama_pos) cparams.embeddings_layer_inp_tail + 1);
                t.li_n_rows  = (int32_t) (p_enc - t.li_pos_beg + 1);
                for (int32_t il = L_dec; il < n_layer; ++il) {
                    if ((size_t) il < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[il]) {
                        p_li_min[il] = t.li_pos_beg;
                    }
                }
            }
            kv_dsv4->ced_compute_layer_bounds(p_enc, p_dec, req.out_pos >= 0 ? req.out_pos : p_enc + 1, p_li_min, t.K_min, t.O_min);
            const llama_pos p_start = t.K_min[L_dec];
            if (p_start > p_enc) {
                continue;
            }
            if (p_dec >= 0 && p_start > p_dec + 1) {
                kv_dsv4->ced_reset_dec_seq(s);
            }
            kv_dsv4->ced_extract_tail_range(s, p_start, t.h, t.pre, t.pos, t.is_embd);
            if (t.pos.empty()) {
                continue;
            }
            st.push_back(std::move(t));
        }
        if (st.empty()) {
            merged = true;
            return 0;
        }
        const uint32_t k = (uint32_t) st.size();
        if (k < 2) {
            return 0; // the caller flushes it alone
        }

        uint32_t L_tot = 0;
        for (const auto & t : st) {
            L_tot = std::max<uint32_t>(L_tot, (uint32_t) t.pos.size());
        }
        const uint32_t dec_kv_cap = kv_dsv4->get_ced_dec_ubatch_cap();
        uint32_t n_ub = std::max<uint32_t>(k, ced_dec_n_ubatch > 0 ? ced_dec_n_ubatch : cparams.n_ubatch);
        const uint32_t li_n = want_li ? cparams.embeddings_layer_inp_tail : 0;

        std::vector<llama_ubatch>        ubatches;
        std::vector<llama_dsv4_ced_plan> ced_plans;
        std::vector<std::vector<float>>  buf_h;
        std::vector<std::vector<float>>  buf_pre;
        std::vector<std::vector<int8_t>> buf_embd;
        std::vector<uint32_t>            chunk_lo;
        std::vector<uint32_t>            chunk_hi;

        // as in the decoder flush of one sequence: the budget is taken before the first measurement
        std::vector<int64_t> fit_budget;
        const auto chunks_fit = [&]() -> bool {
            if (!ubatch_res_valid || sched_workspace_small) {
                return true;
            }
            if (fit_budget.empty()) {
                fit_budget = ubatch_budget(ubatch_res_cells);
                for (size_t i = 0; i < backend_ptrs.size() && i < fit_budget.size(); ++i) {
                    if (fit_budget[i] != INT64_MAX && sched) {
                        fit_budget[i] = std::max<int64_t>(fit_budget[i],
                                (int64_t) ggml_backend_sched_get_buffer_size(sched.get(), backend_ptrs[i]));
                    }
                }
            }
            llama_memory_reserve_scope scope(ubatch_res_cells);
            for (size_t u = 0; u < ubatches.size(); ++u) {
                const auto & ub = ubatches[u];
                uint32_t n_out = 0;
                for (uint32_t r = 0; r < ub.n_tokens; ++r) {
                    n_out += ub.output[r] != 0;
                }
                const auto mctx_res = kv_dsv4->init_dec_only(ub.seq_id_unq[0], { ub }, { ced_plans[u] });
                std::vector<size_t> sizes(backend_ptrs.size(), 0);
                if (!mctx_res || mctx_res->get_status() != LLAMA_MEMORY_STATUS_SUCCESS ||
                        !graph_reserve(ub.n_tokens, ub.n_seqs, n_out, mctx_res.get(), true, sizes.data(), true)) {
                    return false;
                }
                for (size_t i = 0; i < backend_ptrs.size(); ++i) {
                    if ((int64_t) sizes[i] > fit_budget[i]) {
                        return false;
                    }
                }
            }
            return true;
        };

        uint32_t max_li_rows = 0;
        for (const auto & t : st) {
            max_li_rows = std::max<uint32_t>(max_li_rows, (uint32_t) std::max<int32_t>(0, t.li_n_rows));
        }

        uint32_t li_take = 0;
        const int64_t li_base = run.front().li_row_base;
        while (true) {
            const uint32_t C_last = std::min(dec_kv_cap > 0 ? dec_kv_cap : UINT32_MAX, std::max<uint32_t>(1, n_ub/k));
            if (li_n > 0 && L_tot > C_last && max_li_rows > C_last) {
                return 0;
            }
            li_take = want_li ? std::min(max_li_rows, std::min(L_tot, C_last)) : 0;
            if (want_li && (size_t) li_base + (size_t) li_take*k > cparams.n_batch) {
                return 0;
            }

            const auto active_span = [&](uint32_t ce) -> std::pair<uint32_t, uint32_t> {
                uint32_t i_lo = k;
                uint32_t i_hi = 0;
                for (uint32_t i = 0; i < k; ++i) {
                    const uint32_t off = L_tot - (uint32_t) st[i].pos.size();
                    if (off < ce) {
                        i_lo = std::min(i_lo, i);
                        i_hi = std::max(i_hi, i);
                    }
                }
                return { i_lo, i_hi };
            };

            // Dynamic active-stream chunking minimizing (chunk_count, total_chunk_work) on [0..L_tot].
            std::vector<std::pair<uint32_t, uint32_t>> chunks;
            {
                struct dp_node {
                    uint32_t chunks = UINT32_MAX/2;
                    int64_t  work   = 0;
                    uint32_t prev   = 0;
                };
                std::vector<dp_node> dp(L_tot + 1);
                dp[0] = { 0, 0, 0 };
                std::vector<uint32_t> dq;
                uint32_t dq_head = 0;
                uint32_t prev_kc = 0;

                const auto key_of = [](const dp_node & node, uint32_t cb, uint32_t k_c) -> std::pair<uint32_t, int64_t> {
                    return { node.chunks, node.work - (int64_t) cb * (int64_t) k_c };
                };

                for (uint32_t ce = 1; ce <= L_tot; ++ce) {
                    const auto [i_lo, i_hi] = active_span(ce);
                    const uint32_t k_c = i_hi - i_lo + 1;
                    uint32_t C_c = std::max<uint32_t>(1, n_ub/k_c);
                    if (dec_kv_cap > 0) {
                        C_c = std::min(C_c, dec_kv_cap);
                    }
                    const uint32_t lo_cb = ce > C_c ? ce - C_c : 0;
                    const uint32_t hi_cb = (ce == L_tot && li_take > 0) ? (L_tot - li_take) : (ce - 1);

                    if (ce == L_tot) {
                        uint32_t best_cb = lo_cb;
                        std::pair<uint32_t, int64_t> best_key = { UINT32_MAX, 0 };
                        for (uint32_t cb = lo_cb; cb <= hi_cb; ++cb) {
                            const auto ky = key_of(dp[cb], cb, k_c);
                            if (best_key.first == UINT32_MAX || ky <= best_key) {
                                best_key = ky;
                                best_cb  = cb;
                            }
                        }
                        dp[ce] = { dp[best_cb].chunks + 1, dp[best_cb].work + (int64_t) (ce - best_cb) * (int64_t) k_c, best_cb };
                        break;
                    }

                    if (k_c != prev_kc) {
                        dq.clear();
                        dq_head = 0;
                        prev_kc = k_c;
                        for (uint32_t cb = lo_cb; cb <= hi_cb; ++cb) {
                            const auto ky = key_of(dp[cb], cb, k_c);
                            while (dq.size() > dq_head && key_of(dp[dq.back()], dq.back(), k_c) > ky) {
                                dq.pop_back();
                            }
                            dq.push_back(cb);
                        }
                    } else {
                        while (dq.size() > dq_head && dq[dq_head] < lo_cb) {
                            ++dq_head;
                        }
                        const uint32_t cb = hi_cb;
                        const auto ky = key_of(dp[cb], cb, k_c);
                        while (dq.size() > dq_head && key_of(dp[dq.back()], dq.back(), k_c) > ky) {
                            dq.pop_back();
                        }
                        dq.push_back(cb);
                    }
                    const uint32_t best_cb = dq[dq_head];
                    dp[ce] = { dp[best_cb].chunks + 1, dp[best_cb].work + (int64_t) (ce - best_cb) * (int64_t) k_c, best_cb };
                }

                for (uint32_t ce = L_tot; ce > 0; ce = dp[ce].prev) {
                    chunks.emplace_back(dp[ce].prev, ce);
                }
                std::reverse(chunks.begin(), chunks.end());
            }

            ubatches.clear();
            ced_plans.clear();
            buf_h.assign(chunks.size(), {});
            buf_pre.assign(chunks.size(), {});
            buf_embd.assign(chunks.size(), {});
            chunk_lo.clear();
            chunk_hi.clear();

            for (size_t c = 0; c < chunks.size(); ++c) {
                const auto [cb, ce] = chunks[c];
                const uint32_t nc = ce - cb;
                const bool last = c + 1 == chunks.size();

                // trim 100%-padded edge streams so early chunks only run active sequences
                const auto [i_lo, i_hi] = active_span(ce);
                const uint32_t k_c = i_hi - i_lo + 1;
                chunk_lo.push_back(i_lo);
                chunk_hi.push_back(i_hi);

                auto data = std::make_shared<llama_ubatch::data_t>();
                const uint32_t n_tok = nc*k_c;
                data->pos.resize(n_tok);
                data->n_seq_id.assign(n_tok, 1);
                data->seq_id_data.resize(n_tok);
                data->seq_id.resize(n_tok);
                data->seq_idx.assign(LLAMA_MAX_SEQ, -1);
                data->output.assign(n_tok, 0);
                data->pad.assign(n_tok, 0);
                data->batch_idxs.resize(n_tok);
                buf_h[c].resize((size_t) n_tok*h_stride);
                buf_pre[c].resize((size_t) n_tok*hc);
                buf_embd[c].resize(n_tok);

                bool any_pad = false;
                bool has_vl  = false;
                bool all_vl  = true;
                for (uint32_t ii = 0; ii < k_c; ++ii) {
                    const uint32_t i = i_lo + ii;
                    const auto & t = st[i];
                    const llama_seq_id s = t.req.seq_id;
                    data->seq_id_unq.push_back(s);
                    data->seq_idx[s] = (int32_t) ii;
                    const uint32_t n_i  = (uint32_t) t.pos.size();
                    const uint32_t off  = L_tot - n_i;                   // its first row among the L_tot rows
                    const uint32_t beg  = std::max(cb, off);
                    const uint32_t real = ce > beg ? ce - beg : 0;
                    const uint32_t twin = real > 0 ? beg - off : 0;      // padding: a copy of its first row here, or of its first row
                    for (uint32_t r = 0; r < nc; ++r) {
                        const uint32_t dst = ii*nc + r;
                        const bool     pad = r < nc - real;
                        const uint32_t j   = pad ? twin : beg - off + (r - (nc - real));
                        data->pos[dst]         = t.pos[j];
                        data->seq_id_data[dst] = s;
                        data->pad[dst]         = pad ? 1 : 0;
                        data->batch_idxs[dst]  = (int32_t) dst;
                        std::memcpy(buf_h[c].data()   + (size_t) dst*h_stride, t.h.data()   + (size_t) j*h_stride, h_stride*sizeof(float));
                        std::memcpy(buf_pre[c].data() + (size_t) dst*hc,       t.pre.data() + (size_t) j*hc,       hc*sizeof(float));
                        buf_embd[c][dst] = t.is_embd[j];
                        any_pad = any_pad || pad;
                        if (!pad) {
                            has_vl = has_vl || t.is_embd[j] != 0;
                            all_vl = all_vl && t.is_embd[j] != 0;
                        }
                    }
                    if (last && t.req.out_pos >= 0 && t.pos.back() == t.req.out_pos) {
                        data->output[ii*nc + nc - 1] = 1;
                    }
                }
                for (uint32_t r = 0; r < n_tok; ++r) {
                    data->seq_id[r] = &data->seq_id_data[r];
                }

                llama_ubatch ub = {};
                ub.b_equal_seqs = 1;
                ub.n_tokens     = n_tok;
                ub.n_seq_tokens = nc;
                ub.n_seqs       = k_c;
                ub.n_seqs_unq   = k_c;
                ub.n_pos        = 1;
                ub.pos          = data->pos.data();
                ub.n_seq_id     = data->n_seq_id.data();
                ub.seq_id       = data->seq_id.data();
                ub.seq_id_unq   = data->seq_id_unq.data();
                ub.seq_idx      = data->seq_idx.data();
                ub.output       = data->output.data();
                ub.pad          = any_pad ? data->pad.data() : nullptr;
                ub.data         = std::move(data);

                llama_dsv4_ced_plan plan;
                plan.mode         = LLAMA_DSV4_CED_DEC_ONLY;
                plan.dec_h_enc    = buf_h[c].data();
                plan.dec_pre_prev = buf_pre[c].data();
                plan.dec_is_embd  = buf_embd[c].data();
                plan.dec_has_vl   = has_vl;
                plan.dec_all_vl   = all_vl;
                // right-aligned conservative per-layer pruning across active streams in this chunk
                plan.k_start.assign(n_layer, (int32_t) nc);
                plan.o_start.assign(n_layer, (int32_t) nc);
                for (int32_t il = L_dec; il < n_layer; ++il) {
                    int32_t ks_min = (int32_t) nc;
                    int32_t os_min = (int32_t) nc;
                    for (uint32_t ii = 0; ii < k_c; ++ii) {
                        const uint32_t i    = i_lo + ii;
                        const auto &   t    = st[i];
                        const uint32_t n_i  = (uint32_t) t.pos.size();
                        const uint32_t off  = L_tot - n_i;
                        const uint32_t beg  = std::max(cb, off);
                        const uint32_t real = ce > beg ? ce - beg : 0;
                        if (real == 0) {
                            continue;
                        }
                        const uint32_t pad_r = nc - real;
                        const uint32_t j_beg = beg - off;
                        const auto it_k = std::lower_bound(t.pos.begin() + j_beg, t.pos.begin() + j_beg + real, t.K_min[il]);
                        const auto it_o = std::lower_bound(t.pos.begin() + j_beg, t.pos.begin() + j_beg + real, t.O_min[il]);
                        ks_min = std::min(ks_min, (int32_t) pad_r + (int32_t) (it_k - (t.pos.begin() + j_beg)));
                        os_min = std::min(os_min, (int32_t) pad_r + (int32_t) (it_o - (t.pos.begin() + j_beg)));
                    }
                    if (il > L_dec) {
                        ks_min = std::max(ks_min, plan.o_start[il - 1]);
                    }
                    os_min = std::max(os_min, ks_min);
                    plan.k_start[il] = ks_min;
                    plan.o_start[il] = os_min;
                }
                // the layer inputs: the last li_take rows of each stream, to li_take rows per sequence from li_base
                plan.li_start      = last && li_take > 0 ? (int32_t) (nc - li_take) : (int32_t) nc;
                plan.li_dst_offset = last && li_take > 0 ? li_base : 0;

                ubatches.push_back(std::move(ub));
                ced_plans.push_back(std::move(plan));
            }

            if (chunks_fit() || n_ub <= k) {
                break;
            }
            n_ub = n_ub > 256 ? std::max(k, (n_ub - 1)/256*256) : std::max(k, n_ub/2);
        }

        const auto mctx_dec = kv_dsv4->init_dec_only(st[0].req.seq_id, ubatches, ced_plans);
        if (!mctx_dec || mctx_dec->get_status() != LLAMA_MEMORY_STATUS_SUCCESS) {
            return 0; // no decoder slots for the group: per sequence
        }
        merged = true;

        do {
            const auto & ub = mctx_dec->get_ubatch();
            n_outputs = 0;
            for (uint32_t r = 0; r < ub.n_tokens; ++r) {
                n_outputs += ub.output[r] != 0;
            }

            // laid out at the cells of the prompt reservation first (as flush_one)
            if (ubatch_res_valid && !sched_workspace_small) {
                const auto & plan = static_cast<const llama_kv_cache_dsv4_context *>(mctx_dec.get())->get_ced_plan();
                llama_memory_reserve_scope scope(ubatch_res_cells);
                const auto mctx_res = kv_dsv4->init_dec_only(st[0].req.seq_id, { ub }, { plan });
                if (!mctx_res || mctx_res->get_status() != LLAMA_MEMORY_STATUS_SUCCESS ||
                        !graph_reserve(ub.n_tokens, ub.n_seqs, n_outputs, mctx_res.get(), false, nullptr, true)) {
                    LLAMA_LOG_WARN("%s: CED: no layout of the decoder chunk at the reserved cells\n", __func__);
                }
            }

            ggml_status status;
            monitor_ub_kind = LLAMA_MONITOR_UB_DECODER;
            const auto * res = process_ubatch(ub, ctx_type_to_graph_type(cparams.ctx_type), mctx_dec.get(), status);
            monitor_ub_kind = LLAMA_MONITOR_UB_FULL;
            if (!res) {
                for (const auto & t : st) {
                    kv_dsv4->ced_reset_dec_seq(t.req.seq_id);
                }
                switch (status) {
                    case GGML_STATUS_ABORTED:      return  2;
                    case GGML_STATUS_ALLOC_FAILED: return -2;
                    case GGML_STATUS_FAILED:       return -3;
                    case GGML_STATUS_SUCCESS:      GGML_ABORT("should not happen");
                }
            }

            if (n_outputs > 0) {
                // the outputs in the order of the ubatch (by sequence), each to the row of its request
                int32_t i_out = 0;
                for (uint32_t i = 0; i < k; ++i) {
                    const int32_t ii = ub.seq_idx ? ub.seq_idx[st[i].req.seq_id] : (int32_t) i;
                    if (ii < 0 || !ub.output[(size_t) ii*ub.n_seq_tokens + ub.n_seq_tokens - 1]) {
                        continue;
                    }
                    const int64_t out_row = st[i].req.out_row;
                    auto * t_logits = res->get_logits();
                    if (logits.data && t_logits && needs_raw_logits(ub, sampling.samplers)) {
                        ggml_backend_t backend_res = ggml_backend_sched_get_tensor_backend(sched.get(), t_logits);
                        GGML_ASSERT(backend_res != nullptr);
                        GGML_ASSERT(out_row >= 0 && (out_row + 1) * n_vocab <= (int64_t) logits.size);
                        ggml_backend_tensor_get_async(backend_res, t_logits, logits.data + out_row * n_vocab,
                                (size_t) i_out * n_vocab * sizeof(float), n_vocab * sizeof(float));
                    }
                    if (has_samplers) {
                        const auto stride = (size_t) n_vocab;
                        const auto one = [&](const std::vector<ggml_tensor *> & v) {
                            return std::vector<ggml_tensor *> { (size_t) i_out < v.size() ? v[i_out] : nullptr };
                        };
                        copy_tensor_async_rows(one(res->t_sampled),        sampling.sampled,    1,      (uint32_t) out_row, sched.get());
                        copy_tensor_async_rows(one(res->t_sampled_logits), sampling.logits,     stride, (uint32_t) out_row, sched.get(), &sampling.logits_count);
                        copy_tensor_async_rows(one(res->t_sampled_probs),  sampling.probs,      stride, (uint32_t) out_row, sched.get(), &sampling.probs_count);
                        copy_tensor_async_rows(one(res->t_candidates),     sampling.candidates, stride, (uint32_t) out_row, sched.get(), &sampling.candidates_count);
                    }
                    ++i_out;
                }
            }

            if (want_li && !res->ced_skip_layer_inp && res->ced_li_start < (int32_t) ub.n_seq_tokens) {
                if (cparams.embeddings_layer_inp_dev) {
                    wrote_layer_inp_dev = true;
                } else {
                    extract_layer_inputs(res, (size_t) res->ced_li_dst_offset, (size_t) (ub.n_seq_tokens - res->ced_li_start)*ub.n_seqs);
                }
            }
        } while (mctx_dec->next());

        for (uint32_t i = 0; i < k; ++i) {
            const llama_seq_id s = st[i].req.seq_id;
            kv_dsv4->ced_clear_tail(s, false);
            if (want_li && st[i].li_n_rows > 0 && (size_t) s < ced_li_status.size()) {
                const int32_t row_beg = (int32_t) (li_base + (int64_t) i*li_take + (int64_t) li_take - st[i].li_n_rows);
                ced_li_status[s] = { 1, st[i].li_pos_beg, row_beg, st[i].li_n_rows };
            }
        }
        return 0;
    };

    // the requests in runs of consecutive streams with ascending ids, the layer input rows of a run of k
    // sequences: k regions of the same size (recounted from the base of the first request)
    const char * merge_env = getenv("LLAMA_DSV4_CED_MERGE");
    const bool   merge     = !merge_env || atoi(merge_env) != 0;
    std::vector<ced_flush_req> sorted(reqs);
    std::sort(sorted.begin(), sorted.end(), [&](const ced_flush_req & a, const ced_flush_req & b) {
        return kv_dsv4->seq_stream(a.seq_id) < kv_dsv4->seq_stream(b.seq_id);
    });
    std::vector<std::vector<ced_flush_req>> runs;
    for (const auto & req : sorted) {
        if (merge && !runs.empty() &&
                kv_dsv4->seq_stream(req.seq_id) == kv_dsv4->seq_stream(runs.back().back().seq_id) + 1 &&
                req.seq_id > runs.back().back().seq_id) {
            runs.back().push_back(req);
        } else {
            runs.push_back({ req });
        }
    }
    // the layer input regions in the order of the runs; per sequence if the regions of the runs do not fit
    if (want_li) {
        int64_t li_first = reqs[0].li_row_base;
        for (const auto & req : reqs) {
            li_first = std::min<int64_t>(li_first, req.li_row_base);
        }
        size_t n_merged = 0;
        for (const auto & run : runs) {
            n_merged += run.size() > 1 ? run.size() : 0;
        }
        if ((size_t) li_first + n_merged*cparams.embeddings_layer_inp_tail > cparams.n_batch) {
            std::vector<std::vector<ced_flush_req>> single;
            for (const auto & run : runs) {
                for (const auto & req : run) {
                    single.push_back({ req });
                }
            }
            runs.swap(single);
        }
        int64_t li_next = li_first;
        for (auto & run : runs) {
            const uint32_t per = run.size() > 1 ? cparams.embeddings_layer_inp_tail : 0;
            for (auto & req : run) {
                req.li_row_base = li_next;
                if (per > 0) {
                    li_next += per;
                } else {
                    const llama_pos p_enc   = kv_dsv4->seq_pos_max(req.seq_id);
                    const llama_pos p_dec   = kv_dsv4->seq_dec_pos_max(req.seq_id);
                    const llama_pos p_floor = std::max<llama_pos>(0, p_dec + 1);
                    const llama_pos li_beg  = std::max<llama_pos>(p_floor, p_enc - (llama_pos) cparams.embeddings_layer_inp_tail + 1);
                    li_next += li_beg <= p_enc ? (p_enc - li_beg + 1) : 0;
                }
            }
        }
    }

    for (const auto & run : runs) {
        bool merged = false;
        if (run.size() > 1) {
            const int rc = flush_run(run, merged);
            if (rc != 0) {
                return rc;
            }
        }
        if (!merged) {
            for (const auto & req : run) {
                const int rc = flush_one(req);
                if (rc != 0) {
                    return rc;
                }
            }
        }
    }

    if (!from_decode) {
        if (wrote_layer_inp_dev && layer_inp_dev && ev_layer_inp_written) {
            ggml_backend_event_record(ev_layer_inp_written.get(), layer_inp_backend);
        }
        synchronize();
    }

    return 0;
}

int32_t llama_context::ced_flush_deferred(const llama_seq_id * seqs, int32_t n_seqs) {
    auto * kv_dsv4 = get_kv_dsv4();
    if (!kv_dsv4 || !kv_dsv4->ced_enabled()) {
        return 0;
    }

    const int32_t  L_dec   = kv_dsv4->get_ced_dec_layer();
    const int32_t  n_layer = (int32_t) model.hparams.n_layer();
    const uint32_t tail    = cparams.embeddings_layer_inp_tail;
    bool has_any_li = false;
    bool has_enc_li = false;
    for (size_t il = 0; il < cparams.embeddings_layer_inp.size(); ++il) {
        if (cparams.embeddings_layer_inp[il]) {
            has_any_li = true;
            if ((int32_t) il < L_dec || (int32_t) il >= n_layer) {
                has_enc_li = true;
            }
        }
    }
    const bool want_li = has_any_li && !has_enc_li && tail > 0 && tail <= cparams.n_batch;
    std::vector<bool> seen(cparams.n_seq_max, false);
    std::vector<ced_flush_req> reqs;
    int64_t li_base = 0;

    auto add_seq = [&](llama_seq_id s) {
        if (s < 0 || (uint32_t) s >= cparams.n_seq_max || seen[s]) {
            return;
        }
        seen[s] = true;
        if (!kv_dsv4->ced_has_deferred(s)) {
            return;
        }
        reqs.push_back({ s, -1, -1, -1, li_base });
        if (want_li) {
            const llama_pos p_enc   = kv_dsv4->seq_pos_max(s);
            const llama_pos p_dec   = kv_dsv4->seq_dec_pos_max(s);
            const llama_pos p_floor = std::max<llama_pos>(0, p_dec + 1);
            const llama_pos li_beg  = std::max<llama_pos>(p_floor, p_enc - (llama_pos) tail + 1);
            li_base += li_beg <= p_enc ? (p_enc - li_beg + 1) : 0;
        }
    };

    if (seqs && n_seqs > 0) {
        for (int32_t i = 0; i < n_seqs; ++i) {
            add_seq(seqs[i]);
        }
    } else {
        for (uint32_t s = 0; s < cparams.n_seq_max; ++s) {
            add_seq((llama_seq_id) s);
        }
    }
    if (reqs.empty()) {
        return 0;
    }

    const int rc = ced_flush_decoder(reqs, false, LLAMA_MONITOR_TRIG_STATE);
    if (rc != 0) {
        return rc;
    }
    if (!want_li) {
        for (const auto & r : reqs) {
            if ((size_t) r.seq_id < ced_li_status.size()) {
                ced_li_status[r.seq_id] = {};
            }
        }
    }
    return 0;
}

uint32_t llama_context::dsv4_swa_rollback_window() const {
    const auto * kv_dsv4 = get_kv_dsv4();
    if (!kv_dsv4 || !kv_dsv4->ced_enabled() || !llama_dsv41_swa_rollback_env_enabled()) {
        return 0;
    }
    if (!cparams.causal_attn || cparams.embeddings || cparams.embeddings_nextn || cparams.training ||
            cparams.ctx_type != LLAMA_CONTEXT_TYPE_DEFAULT) {
        return 0;
    }

    const int32_t  L_dec     = kv_dsv4->get_ced_dec_layer();
    const uint32_t n_swa     = kv_dsv4->get_ced_n_swa();
    const uint32_t tail_need = kv_dsv4->get_ced_tail_cap();
    if (L_dec <= 0 || n_swa == 0 || tail_need == 0) {
        return 0;
    }

    const auto & hparams = model.hparams;
    const uint32_t engram_pad = (hparams.ple_n_heads > 0 && hparams.is_ple(0) && hparams.ple_ngram_size > 1)
        ? (hparams.ple_ngram_size - 1) : 0;
    return tail_need + (uint32_t) L_dec * (n_swa - 1) + engram_pad;
}

uint32_t llama_context::dsv4_ced_tail_cap() const {
    const auto * kv_dsv4 = get_kv_dsv4();
    return (kv_dsv4 && kv_dsv4->ced_enabled()) ? kv_dsv4->get_ced_tail_cap() : 0;
}

uint32_t llama_context::dsv4_ced_deferred_tokens(llama_seq_id seq_id) const {
    const auto * kv_dsv4 = get_kv_dsv4();
    if (!kv_dsv4 || !kv_dsv4->ced_enabled()) {
        return 0;
    }
    const llama_pos p_enc = kv_dsv4->seq_pos_max(seq_id);
    const llama_pos p_dec = kv_dsv4->seq_dec_pos_max(seq_id);
    if (p_enc <= p_dec) {
        return 0;
    }
    const uint32_t diff = (uint32_t) (p_enc - p_dec);
    const uint32_t cap  = kv_dsv4->get_ced_tail_cap();
    return cap > 0 ? std::min(diff, cap) : diff;
}

int llama_context::dsv4_swa_rollback_prepare(
        llama_seq_id seq_id,
        llama_pos target_pos,
        llama_pos * replay_start_out) {
    const uint32_t win = dsv4_swa_rollback_window();
    if (win == 0) {
        return -1;
    }
    auto * kv_dsv4 = get_kv_dsv4();
    if (!kv_dsv4 || seq_id < 0 || (uint32_t) seq_id >= cparams.n_seq_max || target_pos < 0) {
        return -1;
    }
    const llama_pos cur_max = std::max(kv_dsv4->seq_pos_max(seq_id), kv_dsv4->get_raw()->get_base()->seq_pos_max(seq_id));
    if (cur_max < target_pos) {
        LLAMA_LOG_ERROR("%s: seq %d target_pos %d exceeds cached pos_max %d\n", __func__, seq_id, target_pos, cur_max);
        return -1;
    }
    if (target_pos == cur_max && kv_dsv4->seq_swa_pos_max(seq_id) == target_pos &&
            kv_dsv4->get_rs_idx()[seq_id] == 0 && kv_dsv4->get_replay_cutoff(seq_id) < 0) {
        if (replay_start_out) {
            *replay_start_out = target_pos + 1;
        }
        return 0;
    }

    synchronize();
    if (!embd_seq.empty()) {
        embd_seq.clear();
    }
    kv_dsv4->swa_rollback_prepare(seq_id, target_pos);
    ced_clear_layer_inp_status(seq_id);
    if (replay_start_out) {
        *replay_start_out = std::max<llama_pos>(0, target_pos - (llama_pos) win + 1);
    }
    return 0;
}

int llama_context::dsv4_swa_rollback_replay(
        llama_seq_id seq_id,
        llama_pos target_pos,
        const llama_batch_ext & batch_inp) {
    const uint32_t win = dsv4_swa_rollback_window();
    if (win == 0) {
        return -1;
    }

    auto * kv_dsv4 = get_kv_dsv4();
    if (!kv_dsv4 || seq_id < 0 || (uint32_t) seq_id >= cparams.n_seq_max || target_pos < 0) {
        return -1;
    }

    const llama_pos cur_max = std::max(kv_dsv4->seq_pos_max(seq_id), kv_dsv4->get_raw()->get_base()->seq_pos_max(seq_id));
    if (cur_max < target_pos) {
        LLAMA_LOG_ERROR("%s: seq %d target_pos %d exceeds cached pos_max %d\n", __func__, seq_id, target_pos, cur_max);
        return -1;
    }

    if (target_pos == cur_max && kv_dsv4->get_rs_idx()[seq_id] == 0) {
        return 0;
    }

    const uint32_t n_total = (uint32_t) batch_inp.tokens.size();
    if (n_total == 0) {
        LLAMA_LOG_ERROR("%s: empty replay batch\n", __func__);
        return -1;
    }
    if (batch_inp.n_embd > 0 && batch_inp.n_embd != batch_inp.n_embd_inp) {
        LLAMA_LOG_ERROR("%s: embd row width %zu does not match %zu\n", __func__, batch_inp.n_embd, batch_inp.n_embd_inp);
        return -1;
    }

    const llama_pos first_pos = batch_inp.tokens[0].pos[0];
    const llama_pos last_pos  = batch_inp.tokens.back().pos[0];
    for (uint32_t i = 0; i < n_total; ++i) {
        const auto & tok = batch_inp.tokens[i];
        if (tok.seq_ids.size() != 1 || *tok.seq_ids.begin() != seq_id ||
                tok.embd_row >= 0 || tok.has_state || tok.state_row >= 0 ||
                tok.pos[0] != first_pos + (llama_pos) i) {
            LLAMA_LOG_ERROR("%s: invalid replay entry at index %u (seq_count=%zu, pos=%d, expected=%d)\n",
                    __func__, i, tok.seq_ids.size(), tok.pos[0], first_pos + (llama_pos) i);
            return -1;
        }
    }

    const llama_pos p_start = std::max<llama_pos>(0, target_pos - (llama_pos) win + 1);
    const llama_pos p_h_min = std::max<llama_pos>(0, target_pos - (llama_pos) kv_dsv4->get_ced_tail_cap() + 1);
    if (first_pos < 0 || first_pos > p_start || last_pos != target_pos) {
        LLAMA_LOG_ERROR("%s: replay range [%d, %d] does not cover [%d, %d]\n",
                __func__, first_pos, last_pos, p_start, target_pos);
        return -1;
    }

    synchronize();
    if (!embd_seq.empty()) {
        embd_seq.clear();
    }

    const int64_t t_start_us = ggml_time_us();

    kv_dsv4->swa_rollback_prepare(seq_id, target_pos);
    ced_clear_layer_inp_status(seq_id);

    {
        struct replay_pos_guard {
            llama_kv_cache_dsv4 * kv;
            llama_seq_id seq_id;
            std::vector<llama_seq_id> prev_seqs;
            std::vector<uint32_t> prev_seq_ends;
            std::vector<llama_seq_id> & ubatch_seqs_ref;
            std::vector<uint32_t> & ubatch_seq_ends_ref;
            replay_pos_guard(llama_kv_cache_dsv4 * kv, llama_seq_id seq_id, llama_pos pos,
                    std::vector<llama_seq_id> & seqs, std::vector<uint32_t> & seq_ends)
                    : kv(kv), seq_id(seq_id), prev_seqs(seqs), prev_seq_ends(seq_ends),
                      ubatch_seqs_ref(seqs), ubatch_seq_ends_ref(seq_ends) {
                kv->set_replay_pos_max(seq_id, pos);
                ubatch_seqs_ref     = { seq_id };
                ubatch_seq_ends_ref.clear();
            }
            ~replay_pos_guard() {
                kv->set_replay_pos_max(seq_id, -1);
                ubatch_seqs_ref     = std::move(prev_seqs);
                ubatch_seq_ends_ref = std::move(prev_seq_ends);
            }
        } guard(kv_dsv4, seq_id, target_pos, ubatch_seqs, ubatch_seq_ends);

        if (!sched_reserve_for_batch(std::min(n_total, cparams.n_batch), batch_inp.n_embd > 0, false, true, 1, 0)) {
            kv_dsv4->seq_rm(seq_id, -1, -1);
            return -2;
        }
    }

    memory_update(false);

    const uint32_t n_embd_c   = kv_dsv4->get_ced_n_embd();
    const uint32_t hc_c       = kv_dsv4->get_ced_hc_mult();
    const size_t   h_stride_c = (size_t) hc_c * n_embd_c;
    const uint32_t chunk_cap  = std::max<uint32_t>(1, std::min(cparams.n_batch, cparams.n_ubatch));

    std::vector<float>     h_host;
    std::vector<float>     pre_host;
    std::vector<llama_pos> pos_buf;
    std::vector<int8_t>    is_embd_buf;

    int32_t n_ubatches = 0;

    for (uint32_t off = 0; off < n_total; off += chunk_cap) {
        const uint32_t n_chunk = std::min(chunk_cap, n_total - off);

        std::unique_ptr<llama_batch_ext> sub_ptr;
        const llama_batch_ext * cur_batch = &batch_inp;
        if (n_chunk < n_total) {
            sub_ptr = std::make_unique<llama_batch_ext>(this, n_chunk);
            sub_ptr->tokens.reserve(n_chunk);
            for (uint32_t i = 0; i < n_chunk; ++i) {
                const auto & src = batch_inp.tokens[off + i];
                const int32_t idx = sub_ptr->add_token(seq_id);
                GGML_ASSERT(idx == (int32_t) i);
                if (src.id != LLAMA_TOKEN_NULL) {
                    if (!sub_ptr->set_token_id(idx, src.id)) {
                        kv_dsv4->seq_rm(seq_id, -1, -1);
                        return -1;
                    }
                }
                if (!sub_ptr->set_token_pos(idx, src.pos.data())) {
                    kv_dsv4->seq_rm(seq_id, -1, -1);
                    return -1;
                }
                if (src.has_embd) {
                    if (!sub_ptr->set_token_embd(idx, { batch_inp.embd.data() + src.embd_off, 1, batch_inp.n_embd })) {
                        kv_dsv4->seq_rm(seq_id, -1, -1);
                        return -1;
                    }
                }
            }
            cur_batch = sub_ptr.get();
        }

        if (!balloc->init(*cur_batch, model.vocab, false)) {
            LLAMA_LOG_ERROR("%s: failed to initialize replay chunk at offset %u\n", __func__, off);
            kv_dsv4->seq_rm(seq_id, -1, -1);
            return -1;
        }

        auto mc = kv_dsv4->init_enc_replay(seq_id, target_pos, p_h_min, *balloc, cparams.n_ubatch);
        if (!mc || mc->get_status() != LLAMA_MEMORY_STATUS_SUCCESS) {
            LLAMA_LOG_ERROR("%s: failed to prepare replay memory context at offset %u\n", __func__, off);
            kv_dsv4->seq_rm(seq_id, -1, -1);
            return -2;
        }

        do {
            const auto & ubatch = mc->get_ubatch();

            n_outputs = 0;

            ggml_status status;
            monitor_ub_kind = LLAMA_MONITOR_UB_SWA_REPLAY;
            const auto * res = process_ubatch(ubatch, ctx_type_to_graph_type(cparams.ctx_type), mc.get(), status);
            monitor_ub_kind = LLAMA_MONITOR_UB_FULL;
            if (!res) {
                kv_dsv4->seq_rm(seq_id, -1, -1);
                switch (status) {
                    case GGML_STATUS_ABORTED:      return  2;
                    case GGML_STATUS_ALLOC_FAILED: return -2;
                    case GGML_STATUS_FAILED:       return -3;
                    case GGML_STATUS_SUCCESS:      GGML_ABORT("should not happen");
                }
            }

            ++n_ubatches;

            if (ubatch.pos[ubatch.n_tokens - 1] >= p_h_min) {
                ggml_tensor * t_h   = res->get_ced_h();
                ggml_tensor * t_pre = res->get_ced_pre();
                GGML_ASSERT(t_h != nullptr && t_pre != nullptr);
                GGML_ASSERT(ubatch.equal_seqs() && ubatch.n_seqs == 1 && ubatch.n_seq_tokens > 0);

                const uint32_t keep = (uint32_t) t_h->ne[2];
                const uint32_t drop = ubatch.n_seq_tokens - keep;
                GGML_ASSERT(keep > 0 && keep <= ubatch.n_seq_tokens);
                GGML_ASSERT((uint32_t) t_pre->ne[1] == keep);

                h_host.resize((size_t) keep * h_stride_c);
                pre_host.resize((size_t) keep * hc_c);

                ggml_backend_t b_h   = ggml_backend_sched_get_tensor_backend(sched.get(), t_h);
                ggml_backend_t b_pre = ggml_backend_sched_get_tensor_backend(sched.get(), t_pre);
                GGML_ASSERT(b_h != nullptr && b_pre != nullptr);
                ggml_backend_tensor_get_async(b_h,   t_h,   h_host.data(),   0, ggml_nbytes(t_h));
                ggml_backend_tensor_get_async(b_pre, t_pre, pre_host.data(), 0, ggml_nbytes(t_pre));
                ggml_backend_sched_synchronize(sched.get());

                pos_buf.resize(keep);
                is_embd_buf.resize(keep);
                for (uint32_t k = 0; k < keep; ++k) {
                    pos_buf[k]     = ubatch.pos[drop + k];
                    const bool is_emb = !ubatch.token || (ubatch.is_mixed() && ubatch.type[drop + k]);
                    is_embd_buf[k] = is_emb ? 1 : 0;
                }
                kv_dsv4->ced_push_tail(seq_id, h_host.data(), pre_host.data(), pos_buf.data(), is_embd_buf.data(), keep);
            }
        } while (mc->next());
    }

    const int32_t L_dec   = kv_dsv4->get_ced_dec_layer();
    const int32_t n_layer = (int32_t) model.hparams.n_layer();
    bool has_any_li = false;
    bool has_enc_li = false;
    for (size_t il = 0; il < cparams.embeddings_layer_inp.size(); ++il) {
        if (cparams.embeddings_layer_inp[il]) {
            has_any_li = true;
            if ((int32_t) il < L_dec || (int32_t) il >= n_layer) {
                has_enc_li = true;
            }
        }
    }
    const bool want_li_ced = has_any_li && !has_enc_li && cparams.embeddings_layer_inp_tail > 0 &&
                             cparams.embeddings_layer_inp_tail <= cparams.n_batch;
    if (want_li_ced && (size_t) seq_id < ced_li_status.size()) {
        ced_li_status[seq_id] = { 0, -1, 0, 0 };
    }
    kv_dsv4->clear_replay_cutoff(seq_id);

    n_outputs = 0;
    output_swaps.clear();
    embd_batch_idxs.clear();

    const double t_ms = (ggml_time_us() - t_start_us) / 1000.0;
    LLAMA_LOG_INFO("%s: seq %d SWA rollback -> pos %d (%u tokens [%d..%d] in %d ubatches, %.1f ms)\n",
            __func__, seq_id, target_pos, n_total, first_pos, target_pos, n_ubatches, t_ms);
    return 0;
}

bool llama_context::supports_embd_row() const {
    // the DFlash/DSpark decoder graphs read the device buffer
    if (model.arch != LLM_ARCH_DFLASH) {
        return false;
    }

    const ggml_tensor * src = cparams.ctx_other ? cparams.ctx_other->get_layer_inp_dev() : nullptr;
    if (src == nullptr) {
        return false;
    }

    // one of our backends must be able to read the buffer, e.g. not a draft on another GPU than the target output
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(src->buffer);
    for (const auto & backend : backends) {
        if (ggml_backend_supports_buft(backend.get(), buft)) {
            return true;
        }
    }

    return false;
}

ggml_backend_t llama_context::backend_from_dev(ggml_backend_dev_t dev) const {
    for (const auto & backend : backends) {
        if (ggml_backend_get_device(backend.get()) == dev) {
            return backend.get();
        }
    }
    return nullptr;
}

void llama_context::layer_inp_dev_alloc() {
    synchronize();

    layer_inp_dev     = nullptr;
    layer_inp_dev_dev = nullptr;
    layer_inp_backend = nullptr;
    buf_layer_inp_dev.reset();
    ctx_layer_inp_dev.reset();

    if (!cparams.embeddings_layer_inp_dev) {
        return;
    }

    int64_t n_layer_inp = 0;
    for (bool enabled : cparams.embeddings_layer_inp) {
        n_layer_inp += enabled ? 1 : 0;
    }
    if (n_layer_inp == 0) {
        return;
    }

    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ctx_layer_inp_dev.reset(ggml_init(params));

    layer_inp_dev = ggml_new_tensor_2d(ctx_layer_inp_dev.get(), GGML_TYPE_F32, n_layer_inp*model.hparams.n_embd, cparams.n_batch);
    ggml_set_name(layer_inp_dev, "layer_inp_dev");

    layer_inp_dev_dev = model.dev_output();
    auto * buft = layer_inp_dev_dev ? ggml_backend_dev_buffer_type(layer_inp_dev_dev) : ggml_backend_cpu_buffer_type();

    buf_layer_inp_dev.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_layer_inp_dev.get(), buft));
    if (!buf_layer_inp_dev) {
        // e.g. a large n_batch that does not fit next to the model, keep the host copies
        LLAMA_LOG_WARN("%s: failed to allocate the layer input device buffer, using host copies\n", __func__);
        cparams.embeddings_layer_inp_dev = false;
        layer_inp_dev     = nullptr;
        layer_inp_dev_dev = nullptr;
        ctx_layer_inp_dev.reset();
        return;
    }

    LLAMA_LOG_INFO("%s: %10s layer input buffer size = %8.2f MiB (%d layers)\n", __func__,
            ggml_backend_buffer_name(buf_layer_inp_dev.get()), ggml_backend_buffer_get_size(buf_layer_inp_dev.get())/1024.0/1024.0, (int) n_layer_inp);

    layer_inp_backend = layer_inp_dev_dev ? backend_from_dev(layer_inp_dev_dev) : nullptr;
    if (layer_inp_backend && !ev_layer_inp_written) {
        ev_layer_inp_written.reset(ggml_backend_event_new(layer_inp_dev_dev));
        ev_layer_inp_read.reset(ggml_backend_event_new(layer_inp_dev_dev));
        ev_layer_inp_read_recorded = false;
    }
}

bool llama_context::h_nextn_dev_alloc() {
    synchronize();

    auto reset = [&]() {
        h_nextn_dev     = nullptr;
        h_nextn_dev_dev = nullptr;
        h_nextn_backend = nullptr;
        buf_h_nextn_dev.reset();
        ctx_h_nextn_dev.reset();
        ev_h_nextn_written_recorded = false;
        ev_h_nextn_read_recorded    = false;
    };

    // __func__ inside the lambda would be "operator()"
    const char * func = __func__;
    auto fail = [&](const char * why) {
        LLAMA_LOG_WARN("%s: %s, extracting the h_nextn rows to host memory\n", func, why);
        cparams.embeddings_nextn_dev = false;
        reset();
        return false;
    };

    reset();

    if (!cparams.embeddings_nextn_dev) {
        return true;
    }

    h_nextn_dev_dev = model.dev_output();
    h_nextn_backend = h_nextn_dev_dev ? backend_from_dev(h_nextn_dev_dev) : nullptr;
    if (h_nextn_backend == nullptr) {
        return fail("no device backend for the model output");
    }

    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ctx_h_nextn_dev.reset(ggml_init(params));

    h_nextn_dev = ggml_new_tensor_2d(ctx_h_nextn_dev.get(), GGML_TYPE_F32, model.hparams.n_embd_nextn(), cparams.n_batch + cparams.n_seq_max);
    ggml_set_name(h_nextn_dev, "h_nextn_dev");

    buf_h_nextn_dev.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_h_nextn_dev.get(), ggml_backend_dev_buffer_type(h_nextn_dev_dev)));
    if (!buf_h_nextn_dev) {
        return fail("failed to allocate the h_nextn device buffer");
    }

    if (!ev_h_nextn_written) {
        ev_h_nextn_written.reset(ggml_backend_event_new(h_nextn_dev_dev));
        ev_h_nextn_read.reset(ggml_backend_event_new(h_nextn_dev_dev));
    }
    if (!ev_h_nextn_written || !ev_h_nextn_read) {
        return fail("the device has no events");
    }

    LLAMA_LOG_INFO("%s: %10s h_nextn buffer size = %8.2f MiB\n", __func__,
            ggml_backend_buffer_name(buf_h_nextn_dev.get()), ggml_backend_buffer_get_size(buf_h_nextn_dev.get())/1024.0/1024.0);

    return true;
}

bool llama_context::set_embeddings_nextn_dev(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    // the device rows are batch rows, so the extraction must not be masked
    if (value && (!cparams.embeddings_nextn || cparams.embeddings_nextn_masked)) {
        return false;
    }

    if (cparams.embeddings_nextn_dev != value) {
        sched_need_reserve = true;
    }

    cparams.embeddings_nextn_dev = value;

    return h_nextn_dev_alloc() && cparams.embeddings_nextn_dev == value;
}

bool llama_context::get_h_nextn_rows(int64_t row0, int64_t n_rows, float * out) {
    if (h_nextn_dev == nullptr || row0 < 0 || n_rows < 0 || row0 + n_rows > h_nextn_dev->ne[1]) {
        return false;
    }
    if (ev_h_nextn_written_recorded) {
        ggml_backend_event_synchronize(ev_h_nextn_written.get());
    } else {
        synchronize();
    }
    ggml_backend_tensor_get(h_nextn_dev, out, row0*h_nextn_dev->nb[1], n_rows*h_nextn_dev->nb[1]);
    return true;
}

bool llama_context::set_h_nextn_rows(int64_t row0, int64_t n_rows, const float * data) {
    if (h_nextn_dev == nullptr || row0 < 0 || n_rows < 0 || row0 + n_rows > h_nextn_dev->ne[1]) {
        return false;
    }
    // a reader may still read these rows
    if (ev_h_nextn_read_recorded) {
        ggml_backend_event_synchronize(ev_h_nextn_read.get());
    }
    ggml_backend_tensor_set(h_nextn_dev, data, row0*h_nextn_dev->nb[1], n_rows*h_nextn_dev->nb[1]);
    return true;
}

bool llama_context::set_ctx_state_src(llama_context * ctx_src) {
    if (cparams.ctx_state_src != ctx_src) {
        sched_need_reserve = true;
    }
    cparams.ctx_state_src = ctx_src;
    return supports_state_row();
}

bool llama_context::supports_state_row() const {
    // the MTP graphs read the rows, see llm_graph_context::build_inp_embd_state()
    if (cparams.ctx_type != LLAMA_CONTEXT_TYPE_MTP) {
        return false;
    }

    // the rows replace the host state rows, so they must have the width the graph takes for those
    const ggml_tensor * src = cparams.ctx_state_src ? cparams.ctx_state_src->get_h_nextn_dev() : nullptr;
    if (src == nullptr || src->ne[0] != (int64_t) llama_batch_ext_select_n_embd_state(cparams.ctx_type, model.hparams)) {
        return false;
    }

    // one of our backends must be able to read the buffer
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(src->buffer);
    for (const auto & backend : backends) {
        if (ggml_backend_supports_buft(backend.get(), buft)) {
            return true;
        }
    }

    return false;
}

void llama_context::set_nextn_layer_offset(int32_t offset) {
    cparams.nextn_layer_offset = offset;
}

void llama_context::set_causal_attn(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    // DSV4 CED switches between split ENC_ONLY/DEC_ONLY and unpruned FULL reservations when causal_attn changes
    if (cparams.causal_attn != value) {
        if (auto * kv_dsv4 = get_kv_dsv4(); kv_dsv4 && kv_dsv4->ced_enabled()) {
            sched_need_reserve = true;
        }
    }

    cparams.causal_attn = value;
}

bool llama_context::get_causal_attn() const {
    return cparams.causal_attn;
}

bool llama_context::set_sampler(llama_seq_id seq_id, llama_sampler * sampler) {
    if (!sampler && sampling.samplers.count(seq_id) == 0) {
        return true;
    }

    LLAMA_LOG_DEBUG("%s: seq_id = %d, sampler = %p\n", __func__, (int) seq_id, (void *) sampler);

    if (sampler && model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        static bool warned = false;
        if (!warned) {
            LLAMA_LOG_WARN("%s: backend sampling not supported with SPLIT_MODE_TENSOR; using CPU\n", __func__);
            warned = true;
        }
        if (sampling.samplers.count(seq_id) > 0) {
            sched_need_reserve = true;
        }
        sampling.samplers.erase(seq_id);
        return false;
    }

    const bool can_offload =
        sampler &&
        sampler->iface->backend_init &&
        sampler->iface->backend_apply &&
        llama_sampler_chain_n(sampler) > 0;

    if (sampler && can_offload) {
        auto * buft = ggml_backend_dev_buffer_type(model.dev_output());

        sampler->iface->backend_init(sampler, buft, cparams.n_outputs_max_per_seq);

        sampling.samplers[seq_id] = sampler;

        sched_need_reserve = true;

        return true;
    }

    if (sampler && !can_offload) {
        LLAMA_LOG_WARN("%s: sampler '%s' for seq_id = %d, cannot be offloaded to the backend\n", __func__, llama_sampler_name(sampler), seq_id);

        if (sampling.samplers.count(seq_id) > 0) {
            sched_need_reserve = true;
        }

        sampling.samplers.erase(seq_id);

        return false;
    }

    sampling.samplers.erase(seq_id);

    sched_need_reserve = true;

    return true;
}

void llama_context::set_adapters_lora(llama_adapter_lora ** adapters, size_t n_adapters, float * scales) {
    LLAMA_LOG_DEBUG("%s: adapters = %p\n", __func__, (void *) adapters);

    if (adapters_lora_are_same(adapters, n_adapters, scales)) {
        return;
    }

    loras.reset(new llama_adapter_loras());

    for (size_t i = 0; i < n_adapters; i ++) {
        if (scales[i] != 0.0f) {
            loras->insert({adapters[i], scales[i]});
        }
    }

    sched_need_reserve = true;
}

bool llama_context::adapters_lora_are_same(llama_adapter_lora ** adapters, size_t n_adapters, float * scales) {
    LLAMA_LOG_DEBUG("%s: adapters = %p\n", __func__, (void *) adapters);

    // Adapters with a zero scale are never added to `loras`, so also ignore them for the comparison.
    size_t n_non_zero = 0;

    for (size_t i = 0; i < n_adapters; i ++) {
        if (scales[i] == 0.0f) {
            continue;
        }
        n_non_zero++;

        auto it = loras->find(adapters[i]);

        if (it == loras->end() || it->second != scales[i]) {
            return false;
        }
    }

    if (n_non_zero != loras->size()) {
        return false;
    }

    return true;
}

bool llama_context::set_adapter_cvec(
            const float * data,
                 size_t   len,
                int32_t   n_embd,
                int32_t   il_start,
                int32_t   il_end) {
    LLAMA_LOG_DEBUG("%s: il_start = %d, il_end = %d\n", __func__, il_start, il_end);

    bool res = cvec->apply(model, data, len, n_embd, il_start, il_end);

    sched_need_reserve = true;

    return res;
}

// the allocator keeps the layout of the prompt reservation only for smaller graphs with the same nodes. any other graph (a short pass on the
// CPU, no outputs, image rows) gets a layout at its own size, which the next pass then finds instead, and what a pass needs is not monotonic
// in its size: at 5k to 9k cells a GLM-5.4 pass takes 420 MiB more than the same pass at 12k. so each pass is laid out at the size of the
// reservation first (0.1 s, a pass takes more than a minute)
void llama_context::ubatch_reserved_layout(const llama_ubatch & ubatch) {
    if (model.arch != LLM_ARCH_GLM_LOOP || !ubatch_res_valid || sched_workspace_small) {
        return;
    }
    llama_memory_reserve_scope scope(ubatch_res_cells);
    const auto mctx = memory->init_full();
    if (!mctx || !graph_reserve(cparams.n_ubatch, ubatch_res_seqs, n_outputs, mctx.get(), false, nullptr, true, ubatch.embd)) {
        LLAMA_LOG_WARN("%s: no layout of the pass at the reserved size\n", __func__);
    }
}

llm_graph_result * llama_context::process_ubatch(const llama_ubatch & ubatch, llm_graph_type gtype, llama_memory_context_i * mctx, ggml_status & ret) {
    const int64_t mon_t0 = monitor->on(LLAMA_MONITOR_TOPIC_TIMELINE) ? ggml_time_us() : 0;
    bool mon_reused = false;
    if (monitor->on(LLAMA_MONITOR_TOPIC_TIMELINE | LLAMA_MONITOR_TOPIC_EXPERTS)) {
        const bool step = n_outputs == ubatch.n_tokens && ubatch.n_tokens <= 64;
        monitor->phase.store(step ? LLAMA_MONITOR_PHASE_GENERATION : LLAMA_MONITOR_PHASE_PROMPT, std::memory_order_relaxed);
        monitor->graph_tokens.store((int32_t) ubatch.n_tokens, std::memory_order_relaxed);
        monitor->t_graph.store(mon_t0, std::memory_order_relaxed);
    }
    // no graph runs anymore at any return
    struct mon_graph_end {
        llama_monitor * m;
        ~mon_graph_end() { m->t_graph.store(0, std::memory_order_relaxed); }
    } mon_end = { monitor.get() };
    if (mctx && !mctx->apply()) {
        LLAMA_LOG_ERROR("%s: failed to apply memory context\n", __func__);
        ret = GGML_STATUS_FAILED;
        return nullptr;
    }

    auto * res = get_gf_res_prev();
    auto * gf  = res->get_gf();

    // the new graph parameters
    // in order to correctly reuse a graph, it's full topology has to be uniquely determined by these parameters
    const auto gparams = graph_params(res, ubatch, mctx, gtype);

    // the graph is no longer allocated if a context that shares the compute buffers reallocated them
    if (!graph_reuse_disable && gf_res_prev_active == res && res->can_reuse(gparams) && ggml_backend_sched_can_reuse(sched.get())) {
        //LLAMA_LOG_DEBUG("%s: reusing previous graph\n", __func__);

        n_reused++;
        mon_reused = true;
    } else {
        gf_res_prev_active = nullptr;
        res->reset();

        ggml_backend_sched_reset(sched.get());
        ggml_backend_sched_set_eval_callback(sched.get(), cparams.cb_eval, cparams.cb_eval_user_data);

        //const auto t_start_us = ggml_time_us();

        try {
            gf = model.build_graph(gparams);
        } catch (const std::exception & err) {
            LLAMA_LOG_ERROR("%s: failed to build graph: %s\n", __func__, err.what());
            if (moe_hot) {
                // a shape that the GPU tier does not support: this batch fails, the next ones use the streamed experts
                moe_hot_drop = true;
                sched_workspace_recreate = true;
                sched_need_reserve = true;
                ret = GGML_STATUS_FAILED;
                return nullptr;
            }
            gf = nullptr;
        }

        //LLAMA_LOG_INFO("graph build time: %.3f ms\n", (ggml_time_us() - t_start_us)/1000.0);

        if (!gf) {
            LLAMA_LOG_ERROR("%s: failed to initialize graph\n", __func__);
            ret = GGML_STATUS_FAILED;
            return nullptr;
        }

        if (!ggml_backend_sched_alloc_graph(sched.get(), gf)) {
            LLAMA_LOG_ERROR("%s: failed to allocate graph\n", __func__);
            // a failed allocation can free the compute buffer, and a new one at the same address does not hold the MoE cache banks
            if (moe_cache) {
                moe_cache->borrow_invalidate();
            }
            ret = GGML_STATUS_ALLOC_FAILED;
            return nullptr;
        }

        gf_res_prev_active = res;
    }

    // set the input data for the input tensors
    {
        //const auto t_start_us = ggml_time_us();

        // FIXME this call causes a crash if any model inputs were not used in the graph and were therefore not allocated
        res->set_inputs(&ubatch);

        //LLAMA_LOG_INFO("graph set inputs time: %.3f ms\n", (ggml_time_us() - t_start_us)/1000.0);
    }

    // a full ubatch is likely followed by another one, the stream prefetches its first layer
    if (moe_stream) {
        moe_stream->begin_graph(sched.get(), res->get_gf(), ubatch.n_real(), ubatch.n_tokens >= cparams.n_ubatch,
                ubatch.pad, ubatch.n_tokens, ubatch.n_seqs, ubatch.n_seqs_unq);
    }

    const auto status = graph_compute(res->get_gf(), ubatch.n_tokens > 1);

    if (status != GGML_STATUS_SUCCESS) {
        ggml_backend_sched_synchronize(sched.get());
    }

    // the layers that the GPU tier computed alone: their routing, for the usage of the experts (one synchronization,
    // which the caller does anyway to read the outputs); in a prompt (the tier is not the observer) only for the monitor
    const bool hot_prompt = !moe_hot_graph;
    if (moe_stream && status == GGML_STATUS_SUCCESS && !res->t_hot_routes.empty() &&
            (!hot_prompt || monitor->on(LLAMA_MONITOR_TOPIC_EXPERTS))) {
        const auto & routes = res->t_hot_routes;
        size_t total = 0;
        for (const auto & [il, t] : routes) {
            total += ggml_nbytes(t);
        }
        if (!hot_routes_host || ggml_backend_buffer_get_size(hot_routes_host.get()) < total) {
            hot_routes_host.reset();
            ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched.get(), routes[0].second);
            ggml_backend_dev_t dev = backend ? ggml_backend_get_device(backend) : nullptr;
            ggml_backend_buffer_type_t buft = dev ? ggml_backend_dev_host_buffer_type(dev) : nullptr;
            if (buft) {
                hot_routes_host.reset(ggml_backend_buft_alloc_buffer(buft, total));
            }
        }
        uint8_t * host = nullptr;
        if (hot_routes_host) {
            host = (uint8_t *) ggml_backend_buffer_get_base(hot_routes_host.get());
        } else {
            hot_routes_buf.resize(total);
            host = hot_routes_buf.data();
        }
        size_t offs = 0;
        for (const auto & [il, t] : routes) {
            ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched.get(), t);
            if (backend) {
                ggml_backend_tensor_get_async(backend, t, host + offs, 0, ggml_nbytes(t));
            } else {
                ggml_backend_tensor_get(t, host + offs, 0, ggml_nbytes(t));
            }
            offs += ggml_nbytes(t);
        }
        ggml_backend_sched_synchronize(sched.get());
        offs = 0;
        for (const auto & [il, t] : routes) {
            ggml_tensor ids = *t;
            ids.data   = host + offs;
            ids.buffer = nullptr;
            moe_stream->observe_hot(il, &ids, hot_prompt);
            offs += ggml_nbytes(t);
        }
    }

    if (moe_stream) {
        moe_stream->end_graph(status == GGML_STATUS_SUCCESS);
    }

    if (status != GGML_STATUS_SUCCESS) {
        if (status == GGML_STATUS_ABORTED) {
            LLAMA_LOG_INFO("%s: graph compute aborted\n", __func__);
        } else {
            LLAMA_LOG_ERROR("%s: failed to compute graph, compute status: %d\n", __func__, status);
        }
        ret = status;
        return nullptr;
    }

    ret = GGML_STATUS_SUCCESS;

    monitor_kv();
    if (mon_t0 != 0) {
        const int64_t mon_dur = ggml_time_us() - mon_t0;
        const int32_t n_pad   = (int32_t) (ubatch.n_tokens - ubatch.n_real());
        if (monitor_ub_kind == LLAMA_MONITOR_UB_DECODER) {
            monitor_dec_tokens += (int32_t) ubatch.n_tokens;
            monitor_dec_chunks++;
        }
        struct mon_seq_stat {
            llama_seq_id seq_id;
            int32_t n_tok;
            int32_t n_pad;
            int32_t n_out;
            int32_t n_replay;
        };
        const auto * kv_dsv4_mon = (monitor_ub_kind == LLAMA_MONITOR_UB_SWA_REPLAY || monitor_ub_kind == LLAMA_MONITOR_UB_SWA_FUSED)
            ? get_kv_dsv4() : nullptr;
        uint16_t seq_mask = 0;
        std::vector<mon_seq_stat> seq_stats;
        if (ubatch.seq_id && ubatch.n_seq_id) {
            for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
                if (ubatch.n_seq_id[i] <= 0 || !ubatch.seq_id[i]) {
                    continue;
                }
                const llama_seq_id s = ubatch.seq_id[i][0];
                if (s >= 0 && s < 16) {
                    seq_mask |= (uint16_t) (1u << s);
                }
                const bool is_pad = ubatch.pad && ubatch.pad[i];
                const bool is_out = ubatch.output && ubatch.output[i];
                bool is_rp = false;
                if (!is_pad && kv_dsv4_mon) {
                    const llama_pos rp_max = kv_dsv4_mon->get_replay_pos_max(s);
                    is_rp = (monitor_ub_kind == LLAMA_MONITOR_UB_SWA_REPLAY) ||
                            (rp_max >= 0 && ubatch.pos && ubatch.pos[i] <= rp_max);
                }
                auto it = std::find_if(seq_stats.begin(), seq_stats.end(),
                        [s](const mon_seq_stat & st) { return st.seq_id == s; });
                if (it == seq_stats.end()) {
                    seq_stats.push_back({ s, 1, is_pad ? 1 : 0, is_out ? 1 : 0, is_rp ? 1 : 0 });
                } else {
                    it->n_tok++;
                    if (is_pad) { it->n_pad++; }
                    if (is_out) { it->n_out++; }
                    if (is_rp)  { it->n_replay++; }
                }
            }
        }
        llama_monitor_event ev = {};
        ev.type   = LLAMA_MONITOR_EV_UBATCH;
        ev.kind   = monitor_ub_kind;
        ev.flags  = seq_mask;
        ev.t_us   = mon_t0;
        ev.dur_us = mon_dur;
        ev.n[0]   = (int32_t) ubatch.n_tokens;
        ev.n[1]   = n_outputs;
        ev.n[2]   = memory ? (int32_t) cells_used() : -1;
        ev.n[3]   = mon_reused;
        ev.x[0]   = ubatch.n_tokens > 0 && ubatch.pos ? (int64_t) ubatch.pos[0] : -1;
        ev.x[1]   = memory ? (int64_t) (memory->is_sparse() ? memory->get_cap() : cparams.n_ctx) : 0;
        ev.x[2]   = (int64_t) n_pad;
        monitor->emit(ev);

        if (seq_stats.size() > 1 || n_pad > 0 ||
                monitor_ub_kind == LLAMA_MONITOR_UB_SWA_REPLAY ||
                monitor_ub_kind == LLAMA_MONITOR_UB_SWA_FUSED) {
            std::sort(seq_stats.begin(), seq_stats.end(),
                    [](const mon_seq_stat & a, const mon_seq_stat & b) { return a.seq_id < b.seq_id; });
            for (const auto & st : seq_stats) {
                llama_monitor_event sev = {};
                sev.type   = LLAMA_MONITOR_EV_SLOT;
                sev.kind   = 2;
                sev.flags  = st.seq_id >= 0 ? (uint16_t) st.seq_id : 0;
                sev.t_us   = mon_t0;
                sev.dur_us = mon_dur;
                sev.n[0]   = st.n_tok;
                sev.n[1]   = st.n_pad;
                sev.n[2]   = st.n_out;
                sev.n[3]   = monitor_ub_kind;
                sev.x[0]   = st.n_replay;
                monitor->emit(sev);
            }
        }
    }

    return res;
}

int llama_context::encode(const llama_batch_ext & batch_inp) {
    if (batch_inp.tokens.empty()) {
        LLAMA_LOG_ERROR("%s: n_tokens == 0\n", __func__);
        return -1;
    }

    const auto & hparams = model.hparams;

    if (batch_inp.n_embd > 0 && batch_inp.n_embd != hparams.n_embd_inp_enc()) {
        LLAMA_LOG_ERROR("%s: embd row width %zu does not match the encoder input %u\n",
                __func__, batch_inp.n_embd, hparams.n_embd_inp_enc());
        return -1;
    }

    if (!batch_inp.tokens.empty() && batch_inp.tokens[0].embd_row >= 0) {
        LLAMA_LOG_ERROR("%s: embd row batches are not supported by encode\n", __func__);
        return -1;
    }

    // eagle3/DFlash: features as encoder input, and non-draft paths fall back to model's input dim
    const int64_t n_vocab = model.vocab.n_tokens();

    // note: during encode, we skip position continuity checks and output all tokens
    //       a decoder without memory (see decode()) outputs the marked tokens, unless it extracts embeddings
    if (!balloc->init(batch_inp, model.vocab, memory || cparams.embeddings)) {
        LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
        return -1;
    }

    const uint32_t n_spans_max = llm_graph_n_spans_max(cparams);
    if (balloc->get_n_spans() > n_spans_max) {
        LLAMA_LOG_ERROR("%s: too many spans, n_spans = %u > %u\n", __func__, balloc->get_n_spans(), n_spans_max);
        return -1;
    }

    const uint32_t n_tokens = balloc->get_n_tokens();

    // [TAG_NO_CACHE_PAD]
    // TODO: add new split mode where we pad the input sequences so that ubatch.equal_seqs == true
    const llama_ubatch ubatch = balloc->split_simple(n_tokens);

    // micro-batching is not possible for non-causal encoding, so we process the batch in a single shot
    if (n_tokens > cparams.n_ubatch) {
        LLAMA_LOG_ERROR("%s: the encoder reads the batch in one pass, n_tokens = %u > n_ubatch = %u, increase n_ubatch (-ub)\n",
                __func__, n_tokens, cparams.n_ubatch);
        return -1;
    }

    // TODO: this clear of the buffer can easily be forgotten - need something better
    // sync first so any in-flight async copies into embd_seq complete before it is freed
    if (!embd_seq.empty() || !embd_span.empty()) {
        synchronize();
    }
    embd_seq.clear();
    embd_span.clear();

    if (t_compute_start_us == 0) {
        t_compute_start_us = ggml_time_us();
    }

    sched_reserve();

    n_queued_tokens += n_tokens;

    const uint32_t n_outputs_all = balloc->get_n_outputs();

    // reserve output buffer
    if (output_reserve(n_outputs_all) < n_outputs_all) {
        LLAMA_LOG_ERROR("%s: could not reserve space for batch with %u outputs\n", __func__, n_outputs_all);
        return -2;
    };

    const auto & out_ids = balloc->get_out_ids();
    for (uint32_t i = 0; i < n_outputs_all; ++i) {
        output_ids[out_ids[i]] = i;
    }

    n_outputs = n_outputs_all;

    const auto causal_attn_org = cparams.causal_attn;

    // always use non-causal attention for encoder graphs
    // TODO: this is a tmp solution until we have a proper way to support enc-dec models
    //       ref: https://github.com/ggml-org/llama.cpp/pull/12181#issuecomment-2730451223
    cparams.causal_attn = false;

    ggml_status status;
    monitor_ub_kind = LLAMA_MONITOR_UB_ENCODE;
    const auto * res = process_ubatch(ubatch, LLM_GRAPH_TYPE_ENCODER, nullptr, status);
    monitor_ub_kind = LLAMA_MONITOR_UB_FULL;

    cparams.causal_attn = causal_attn_org;

    if (!res) {
        switch (status) {
            case GGML_STATUS_ABORTED:      return  2;
            case GGML_STATUS_ALLOC_FAILED: return -2;
            case GGML_STATUS_FAILED:       return -3;
            case GGML_STATUS_SUCCESS:      GGML_ABORT("should not happen");
        }
    }

    auto * t_logits  = res->get_logits();
    auto * t_embd    = res->get_embd_pooled() ? res->get_embd_pooled() : res->get_embd();
    auto * t_h_nextn = cparams.embeddings_nextn ? res->get_h_nextn() : nullptr;

    auto * t_embd_span = ubatch.span ? res->get_embd_span() : nullptr;

    // extract logits
    if (logits.data && t_logits) {
        ggml_backend_t backend_res = ggml_backend_sched_get_tensor_backend(sched.get(), t_logits);
        GGML_ASSERT(backend_res != nullptr);
        GGML_ASSERT(logits.data != nullptr);

        ggml_backend_tensor_get_async(backend_res, t_logits, logits.data, 0, n_outputs*n_vocab*sizeof(float));
    }

    // extract embeddings
    if (embd.data && t_embd_span) {
        output_embd_spans(ubatch, t_embd_span);
    } else if (embd.data && t_embd) {
        ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(sched.get(), t_embd);
        GGML_ASSERT(backend_embd != nullptr);

        switch (cparams.pooling_type) {
            case LLAMA_POOLING_TYPE_NONE:
                {
                    // extract token embeddings
                    GGML_ASSERT(embd.data != nullptr);
                    const uint32_t n_embd_out = hparams.n_embd_out();

                    GGML_ASSERT(n_outputs*n_embd_out <= (int64_t) embd.size);
                    ggml_backend_tensor_get_async(backend_embd, t_embd, embd.data, 0, n_outputs*n_embd_out*sizeof(float));
                } break;
            case LLAMA_POOLING_TYPE_MEAN:
            case LLAMA_POOLING_TYPE_CLS:
            case LLAMA_POOLING_TYPE_LAST:
                {
                    // extract sequence embeddings
                    auto & embd_seq_out = embd_seq;

                    for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                        const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                        const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                        // use n_embd_out (not n_embd_inp) - the pooled embedding has the model's
                        // output dimension, which differs from input dimension for deepstack models (e.g. qwen3vl)
                        const uint32_t n_embd_out = hparams.n_embd_out();
                        embd_seq_out[seq_id].resize(n_embd_out);
                        ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_embd_out*seq_idx)*sizeof(float), n_embd_out*sizeof(float));
                    }
                } break;
            case LLAMA_POOLING_TYPE_RANK:
                {
                    // extract the rerank score - n_cls_out floats per sequence
                    auto & embd_seq_out = embd_seq;

                    const uint32_t n_cls_out = hparams.n_cls_out;

                    for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                        const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                        const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                        embd_seq_out[seq_id].resize(n_cls_out);
                        ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_cls_out*seq_idx)*sizeof(float), n_cls_out*sizeof(float));
                    }
                } break;
            case LLAMA_POOLING_TYPE_UNSPECIFIED:
                {
                    GGML_ABORT("unknown pooling type");
                }
        }
    }

    // extract nextn embeddings (hidden state before the final output norm)
    if (embd_nextn.data && t_h_nextn && cparams.pooling_type == LLAMA_POOLING_TYPE_NONE) {
        ggml_backend_t backend_h = ggml_backend_sched_get_tensor_backend(sched.get(), t_h_nextn);
        GGML_ASSERT(backend_h != nullptr);

        const uint32_t n_embd = hparams.n_embd_nextn();
        GGML_ASSERT(n_outputs*n_embd <= (int64_t) embd_nextn.size);
        ggml_backend_tensor_get_async(backend_h, t_h_nextn, embd_nextn.data, 0, n_outputs*n_embd*sizeof(float));
    }

    // TODO: hacky solution
    if ((model.arch == LLM_ARCH_T5 || model.arch == LLM_ARCH_COHERE_ASR_V2) && t_embd) {
        //cross.t_embd = t_embd;

        synchronize();

        cross.n_embd = t_embd->ne[0];
        cross.n_enc  = t_embd->ne[1];
        cross.v_embd.resize(cross.n_embd*cross.n_enc);
        memcpy(cross.v_embd.data(), embd.data, ggml_nbytes(t_embd));

        const auto & batch = balloc->get_batch();

        // remember the sequence ids used during the encoding - needed for cross attention later
        cross.seq_ids_enc.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; i++) {
            cross.seq_ids_enc[i].clear();

            for (int s = 0; s < batch.n_seq_id[i]; s++) {
                const llama_seq_id seq_id = batch.seq_id[i][s];

                cross.seq_ids_enc[i].insert(seq_id);
            }
        }
    }

    return 0;
}

template<typename T>
static void copy_tensor_async_rows(
    const std::vector<ggml_tensor *> & tensors,
    const buffer_view<T> & dst,
    size_t stride,
    uint32_t row_offset,
    ggml_backend_sched_t sched,
    std::vector<uint32_t> * counts) {
    if (!dst.has_data()) {
        return;
    }

    for (size_t i = 0; i < tensors.size(); ++i) {
        auto * tensor = tensors[i];
        if (tensor == nullptr) {
            continue;
        }

        const uint32_t row = row_offset + i;
        const size_t n_elements = ggml_nelements(tensor);
        GGML_ASSERT(ggml_is_contiguous(tensor) && "sampling tensor must be contiguous for async copy");
        GGML_ASSERT(n_elements <= stride);
        GGML_ASSERT((size_t) row * stride + n_elements <= dst.size);

        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched, tensor);
        T * row_ptr = dst.data + (size_t) row * stride;
        ggml_backend_tensor_get_async(backend, tensor, row_ptr, 0, ggml_nbytes(tensor));

        if (counts) {
            GGML_ASSERT(row < counts->size());
            (*counts)[row] = n_elements;
        }
    }
}

static bool needs_raw_logits(const llama_ubatch & ubatch, const std::map<llama_seq_id, llama_sampler *> & samplers) {
    for (uint32_t i = 0; i < ubatch.n_tokens; i++) {
        if (!ubatch.output[i]) {
            continue;
        }

        // Check if the output token has at least one sequence without a backend sampler.
        for (int32_t j = 0; j < ubatch.n_seq_id[i]; ++j) {
            llama_seq_id seq_id = ubatch.seq_id[i][j];
            if (samplers.find(seq_id) == samplers.end()) {
                return true;
            }
        }
    }
    return false; // all sequences use backend sampling
}

int llama_context::decode(const llama_batch_ext & batch_inp, bool startup_probe) {
    if (!memory) {
        LLAMA_LOG_DEBUG("%s: cannot decode batches with this context (calling encode() instead)\n", __func__);
        return encode(batch_inp);
    }
    ubatch_query_mem.reset();

    if (batch_inp.tokens.empty()) {
        LLAMA_LOG_ERROR("%s: n_tokens == 0\n", __func__);
        return -1;
    }

    if (batch_inp.n_embd > 0 && batch_inp.n_embd != batch_inp.n_embd_inp) {
        LLAMA_LOG_ERROR("%s: embd row width %zu does not match the decoder input %zu\n",
                __func__, batch_inp.n_embd, batch_inp.n_embd_inp);
        return -1;
    }

    const bool has_embd_row = !batch_inp.tokens.empty() && batch_inp.tokens[0].embd_row >= 0;
    if (has_embd_row && !supports_embd_row()) {
        LLAMA_LOG_ERROR("%s: this context cannot read embd rows (needs a DFlash/DSpark decoder and a layer input device buffer in ctx_other)\n", __func__);
        return -1;
    }

    const bool has_state_row = !batch_inp.tokens.empty() && batch_inp.tokens[0].state_row >= 0;
    if (has_state_row && !supports_state_row()) {
        LLAMA_LOG_ERROR("%s: this context cannot read state rows (needs an MTP context and an h_nextn device buffer in ctx_state_src)\n", __func__);
        return -1;
    }

    const auto & vocab   = model.vocab;
    const auto & hparams = model.hparams;

    const int64_t n_vocab = vocab.n_tokens();

    // when computing embeddings, all tokens are output
    const bool output_all   = cparams.embeddings;
    // non-causal attention needs the whole sequence in one ubatch
    const bool embd_all     = output_all || !cparams.causal_attn;
    const bool has_samplers = !sampling.samplers.empty();

    const uint32_t n_seq_max = cparams.kv_unified ? LLAMA_MAX_SEQ : cparams.n_seq_max;

    // TODO: avoid this workaround in the future
    // embedding contexts output every token even when no token is explicitly marked as output
    if (has_samplers) {
        std::vector<int32_t> seq_output_count(n_seq_max, 0);

        for (const auto & tok : batch_inp.tokens) {
            if (!output_all && !tok.output) {
                continue;
            }

            for (auto seq_id : tok.seq_ids) {
                if (seq_id < 0 || (uint32_t) seq_id >= n_seq_max) {
                    continue;
                }

                seq_output_count[seq_id]++;
                auto sampler = sampling.samplers.find(seq_id);
                if (sampler != sampling.samplers.end() &&
                        seq_output_count[seq_id] > (int32_t) cparams.n_outputs_max_per_seq) {
                    LLAMA_LOG_ERROR("%s: backend sampling supports at most %u outputs per sequence "
                            "(seq_id %d had %d)\n", __func__, cparams.n_outputs_max_per_seq,
                            seq_id, seq_output_count[seq_id]);
                    return -1;
                }
            }
        }
    }

    if (!balloc->init(batch_inp, vocab, output_all)) {
        LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
        return -1;
    }

    const uint32_t n_tokens_all  = balloc->get_n_tokens();
    const uint32_t n_outputs_all = balloc->get_n_outputs();

    // the sequences of the batch: the small workspace holds the decode steps of all of them
    uint32_t n_seqs_all = 0;
    for (uint32_t s = 0; s < cparams.n_seq_max; ++s) {
        n_seqs_all += balloc->seq_pos_min(s) >= 0;
    }

    if (output_all) {
        // require that all tokens are output
        if (n_outputs_all != n_tokens_all) {
            LLAMA_LOG_ERROR("%s: pooled embedding requires that all tokens are output (n_outputs_all = %d, n_tokens_all = %d)\n",
                    __func__, n_outputs_all, n_tokens_all);
            return -1;
        }
    }

    if (n_tokens_all > cparams.n_batch) {
        LLAMA_LOG_ERROR("%s: n_tokens = %u exceeds n_batch = %u\n",
                __func__, n_tokens_all, cparams.n_batch);
        return -1;
    }

    const uint32_t n_spans_max = llm_graph_n_spans_max(cparams);
    if (balloc->get_n_spans() > n_spans_max) {
        LLAMA_LOG_ERROR("%s: too many spans, n_spans = %u > %u\n", __func__, balloc->get_n_spans(), n_spans_max);
        return -1;
    }

    // a span cannot be split over two ubatches
    if (output_all && balloc->has_spans() && n_tokens_all > cparams.n_ubatch) {
        LLAMA_LOG_ERROR("%s: a batch with spans is read in one pass, n_tokens = %u > n_ubatch = %u, increase n_ubatch (-ub)\n",
                __func__, n_tokens_all, cparams.n_ubatch);
        return -1;
    }

    if (!cparams.causal_attn && n_tokens_all > cparams.n_ubatch) {
        LLAMA_LOG_ERROR("%s: non-causal attention requires n_ubatch >= n_tokens (n_ubatch = %u, n_tokens = %u)\n",
                __func__, cparams.n_ubatch, n_tokens_all);
        return -1;
    }

    // TODO: this clear of the buffer can easily be forgotten - need something better
    // sync first so any in-flight async copies into embd_seq complete before it is freed
    if (!embd_seq.empty() || !embd_span.empty()) {
        synchronize();
    }
    embd_seq.clear();
    embd_span.clear();

    auto * kv_dsv4 = get_kv_dsv4();
    uint32_t n_new_tokens_all = n_tokens_all;
    uint32_t max_seq_tok = 0;
    std::vector<uint32_t> batch_seq_tok;
    if (kv_dsv4 || ((kv_grow_step > 0 || kv_lead != nullptr || sched_decode_workspace > 0) && cparams.n_seq_max > 1)) {
        const auto & b = balloc->get_batch();
        if (b.seq_id && b.n_seq_id) {
            uint32_t n_replay_tok = 0;
            std::vector<uint32_t> seq_tok_cnt(cparams.n_seq_max, 0);
            for (int32_t i = 0; i < b.n_tokens; ++i) {
                bool is_rp = kv_dsv4 && b.n_seq_id[i] > 0;
                if (is_rp) {
                    const llama_seq_id s0 = b.seq_id[i][0];
                    const llama_pos rc = kv_dsv4->get_replay_cutoff(s0);
                    is_rp = rc >= 0 && b.pos[i] <= rc;
                }
                if (is_rp) {
                    ++n_replay_tok;
                    continue;
                }
                for (int32_t j = 0; j < b.n_seq_id[i]; ++j) {
                    const llama_seq_id s = b.seq_id[i][j];
                    if (s >= 0 && (uint32_t) s < cparams.n_seq_max) {
                        seq_tok_cnt[s]++;
                    }
                }
            }
            for (uint32_t s = 0; s < cparams.n_seq_max; ++s) {
                max_seq_tok = std::max(max_seq_tok, seq_tok_cnt[s]);
            }
            if (kv_grow_step > 0 || kv_lead != nullptr) {
                batch_seq_tok = std::move(seq_tok_cnt);
            }
            n_new_tokens_all = n_tokens_all > n_replay_tok ? n_tokens_all - n_replay_tok : 0;
        }
    }
    struct kv_seq_tok_guard {
        const std::vector<uint32_t> * & ptr;
        const std::vector<uint32_t> *   prev;
        kv_seq_tok_guard(const std::vector<uint32_t> * & ptr, const std::vector<uint32_t> * next) : ptr(ptr), prev(ptr) { ptr = next; }
        ~kv_seq_tok_guard() { ptr = prev; }
    } seq_tok_guard(kv_seq_tok, batch_seq_tok.empty() ? nullptr : &batch_seq_tok);

    const bool ced_active = !startup_probe && kv_dsv4 && kv_dsv4->ced_enabled();

    bool has_any_li = false;
    bool has_enc_li = false;
    if (ced_active) {
        const int32_t L_dec   = kv_dsv4->get_ced_dec_layer();
        const int32_t n_layer = (int32_t) hparams.n_layer();
        for (size_t il = 0; il < cparams.embeddings_layer_inp.size(); ++il) {
            if (cparams.embeddings_layer_inp[il]) {
                has_any_li = true;
                if ((int32_t) il < L_dec || (int32_t) il >= n_layer) {
                    has_enc_li = true;
                }
            }
        }
    }
    const bool want_li_ced = has_any_li && !has_enc_li && cparams.embeddings_layer_inp_tail > 0 &&
                             cparams.embeddings_layer_inp_tail <= cparams.n_batch;

    bool ced_eligible         = false;
    bool outputs_at_tail_only = true;
    bool any_seq_deferred     = false;
    bool any_seq_replay       = false;
    std::vector<llama_seq_id> seq_list;
    std::vector<llama_pos>    seq_last_pos;
    std::vector<llama_pos>    seq_out_pos;
    std::vector<int32_t>      seq_out_batch_idx;
    std::vector<int32_t>      seq_out_count;
    std::vector<int32_t>      seq_tok_count;

    if (ced_active && cparams.causal_attn && !cparams.embeddings && !cparams.embeddings_nextn &&
            !cparams.training && cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT &&
            !has_embd_row && !has_state_row && (!has_any_li || want_li_ced)) {
        seq_last_pos     .assign(n_seq_max, -1);
        seq_out_pos      .assign(n_seq_max, -1);
        seq_out_batch_idx.assign(n_seq_max, -1);
        seq_out_count    .assign(n_seq_max,  0);
        seq_tok_count    .assign(n_seq_max,  0);

        const auto & batch = balloc->get_batch();
        ced_eligible = true;
        for (int32_t i = 0; i < batch.n_tokens; ++i) {
            if (batch.n_seq_id[i] != 1) {
                ced_eligible = false;
                break;
            }
            const llama_seq_id s = batch.seq_id[i][0];
            if (s < 0 || (uint32_t) s >= n_seq_max) {
                ced_eligible = false;
                break;
            }
            const llama_pos p = batch.pos[i];
            if (seq_tok_count[s] == 0) {
                const llama_pos rc_pos  = kv_dsv4->get_replay_cutoff(s);
                const llama_pos swa_max = kv_dsv4->seq_swa_pos_max(s);
                if (rc_pos >= 0 && swa_max < 0) {
                    if (p < 0 || p > rc_pos) {
                        ced_eligible = false;
                        break;
                    }
                    any_seq_replay = true;
                } else if (rc_pos >= 0) {
                    if (p != swa_max + 1) {
                        ced_eligible = false;
                        break;
                    }
                    any_seq_replay = true;
                } else if (p != kv_dsv4->seq_pos_max(s) + 1) {
                    ced_eligible = false;
                    break;
                }
                seq_list.push_back(s);
                if (kv_dsv4->ced_has_deferred(s) || (rc_pos >= 0 && swa_max < rc_pos)) {
                    any_seq_deferred = true;
                }
            } else if (p != seq_last_pos[s] + 1) {
                ced_eligible = false;
                break;
            }
            seq_last_pos[s] = p;
            seq_tok_count[s]++;

            if (batch.logits && batch.logits[i]) {
                seq_out_count[s]++;
                seq_out_pos[s] = p;
                seq_out_batch_idx[s] = i;
            }
        }
        if (ced_eligible) {
            size_t total_li_rows = 0;
            for (llama_seq_id s : seq_list) {
                if (seq_out_count[s] > 1 || (seq_out_count[s] == 1 && seq_out_pos[s] != seq_last_pos[s])) {
                    outputs_at_tail_only = false;
                }
                if (want_li_ced && seq_out_count[s] > 0) {
                    const llama_pos p_enc   = seq_last_pos[s];
                    const llama_pos p_dec   = kv_dsv4->seq_dec_pos_max(s);
                    const llama_pos p_floor = std::max<llama_pos>(0, p_dec + 1);
                    const llama_pos li_pos_beg = std::max<llama_pos>(p_floor, p_enc - (llama_pos) cparams.embeddings_layer_inp_tail + 1);
                    total_li_rows += (size_t) (p_enc - li_pos_beg + 1);
                }
            }
            if (want_li_ced && total_li_rows > cparams.n_batch) {
                ced_eligible = false;
            }
        }
    }

    struct multi_replay_pos_guard {
        llama_kv_cache_dsv4 * kv = nullptr;
        std::vector<std::pair<llama_seq_id, llama_pos>> active;
        void engage(llama_kv_cache_dsv4 * k, const std::vector<llama_seq_id> & seqs) {
            kv = k;
            if (!kv) {
                return;
            }
            for (llama_seq_id s : seqs) {
                const llama_pos rc = kv->get_replay_cutoff(s);
                if (rc >= 0) {
                    active.emplace_back(s, rc);
                    kv->set_replay_pos_max(s, rc);
                }
            }
        }
        ~multi_replay_pos_guard() {
            if (kv) {
                for (const auto & [s, rc] : active) {
                    GGML_UNUSED(rc);
                    kv->set_replay_pos_max(s, -1);
                }
            }
        }
    } ced_replay_guard;
    if (ced_eligible && any_seq_replay) {
        ced_replay_guard.engage(kv_dsv4, seq_list);
    }

    auto init_enc_only_mctx = [&]() -> llama_memory_context_ptr {
        bool did_optimize = false;
        while (true) {
            auto mc = kv_dsv4->init_batch_ced(*balloc, cparams.n_ubatch, embd_all, true);
            if (!mc) {
                return nullptr;
            }
            switch (mc->get_status()) {
                case LLAMA_MEMORY_STATUS_SUCCESS:
                    return mc;
                case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
                    if (!did_optimize) {
                        did_optimize = true;
                        if (memory_update(true)) {
                            continue;
                        }
                    }
                    LLAMA_LOG_WARN("%s: CED enc_only failed to find a memory slot for batch of size %d\n", __func__, balloc->get_n_tokens());
                    return mc;
                default:
                    return mc;
            }
        }
    };

    auto run_enc_only = [&](llama_memory_context_i * mc) -> int {
        const uint32_t n_embd_c   = kv_dsv4->get_ced_n_embd();
        const uint32_t hc_c       = kv_dsv4->get_ced_hc_mult();
        const size_t   h_stride_c = (size_t) hc_c * n_embd_c;
        std::vector<float>     h_host;
        std::vector<float>     pre_host;
        std::vector<llama_pos> pos_buf;
        std::vector<int8_t>    is_embd_buf;

        do {
            const auto & ubatch = mc->get_ubatch();

            if (prefill.active) {
                auto & ubs = prefill.ubatches;
                if (!ubs.empty() && ubs.back().first == ubatch.n_tokens) {
                    ubs.back().second++;
                } else {
                    ubs.emplace_back(ubatch.n_tokens, 1);
                }
            }

            n_outputs = 0;

            ggml_status status;
            const auto & ced_p = static_cast<const llama_kv_cache_dsv4_context *>(mc)->get_ced_plan();
            bool any_rp = ced_p.comp_read_only;
            bool all_rp = any_rp;
            if (!any_rp) {
                bool saw_real = false;
                all_rp = true;
                for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
                    if (ubatch.pad && ubatch.pad[i]) {
                        continue;
                    }
                    saw_real = true;
                    const llama_seq_id s0 = (ubatch.n_seq_id && ubatch.n_seq_id[i] > 0 && ubatch.seq_id && ubatch.seq_id[i]) ? ubatch.seq_id[i][0] : -1;
                    const llama_pos rp_max = s0 >= 0 ? kv_dsv4->get_replay_pos_max(s0) : -1;
                    const bool is_rp = rp_max >= 0 && ubatch.pos && ubatch.pos[i] <= rp_max;
                    any_rp = any_rp || is_rp;
                    all_rp = all_rp && is_rp;
                }
                all_rp = saw_real && all_rp;
            }
            monitor_ub_kind = all_rp ? LLAMA_MONITOR_UB_SWA_REPLAY
                : (any_rp ? LLAMA_MONITOR_UB_SWA_FUSED : LLAMA_MONITOR_UB_ENCODER);
            const auto * res = process_ubatch(ubatch, ctx_type_to_graph_type(cparams.ctx_type), mc, status);
            monitor_ub_kind = LLAMA_MONITOR_UB_FULL;
            if (!res) {
                llama_pos pos_min[LLAMA_MAX_SEQ];
                for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                    pos_min[s] = std::numeric_limits<llama_pos>::max();
                }
                for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
                    const auto & seq_id = ubatch.seq_id[i][0];
                    pos_min[seq_id] = std::min(pos_min[seq_id], ubatch.pos[i]);
                }
                for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                    if (pos_min[s] != std::numeric_limits<llama_pos>::max()) {
                        memory->seq_rm(s, pos_min[s], -1);
                    }
                }
                switch (status) {
                    case GGML_STATUS_ABORTED:      return  2;
                    case GGML_STATUS_ALLOC_FAILED: return -2;
                    case GGML_STATUS_FAILED:       return -3;
                    case GGML_STATUS_SUCCESS:      GGML_ABORT("should not happen");
                }
            }

            ggml_tensor * t_h   = res->get_ced_h();
            ggml_tensor * t_pre = res->get_ced_pre();
            GGML_ASSERT(t_h != nullptr && t_pre != nullptr);

            const uint32_t ns   = ubatch.n_seqs;
            const uint32_t nst  = ubatch.n_seq_tokens;
            GGML_ASSERT(ubatch.equal_seqs() && ns > 0 && nst > 0);
            const uint32_t keep = (uint32_t) (t_h->ne[2] / ns);
            const uint32_t drop = nst - keep;
            GGML_ASSERT(keep > 0 && keep <= nst);
            GGML_ASSERT((uint32_t) t_pre->ne[1] == ns * keep);

            h_host.resize((size_t) ns * keep * h_stride_c);
            pre_host.resize((size_t) ns * keep * hc_c);

            ggml_backend_t b_h   = ggml_backend_sched_get_tensor_backend(sched.get(), t_h);
            ggml_backend_t b_pre = ggml_backend_sched_get_tensor_backend(sched.get(), t_pre);
            GGML_ASSERT(b_h != nullptr && b_pre != nullptr);
            ggml_backend_tensor_get_async(b_h,   t_h,   h_host.data(),   0, ggml_nbytes(t_h));
            ggml_backend_tensor_get_async(b_pre, t_pre, pre_host.data(), 0, ggml_nbytes(t_pre));
            ggml_backend_sched_synchronize(sched.get());

            pos_buf.resize(keep);
            is_embd_buf.resize(keep);
            for (uint32_t s_idx = 0; s_idx < ns; ++s_idx) {
                const uint32_t     tok_off = s_idx * nst + drop;
                const llama_seq_id seq_id  = ubatch.seq_id[tok_off][0];
                // padding rows lead the rows of their sequence: the tail is the real rows after them
                uint32_t n_pad = 0;
                while (n_pad < keep && ubatch.is_pad(tok_off + n_pad)) {
                    ++n_pad;
                }
                if (n_pad == keep) {
                    continue;
                }
                for (uint32_t k = n_pad; k < keep; ++k) {
                    pos_buf[k - n_pad] = ubatch.pos[tok_off + k];
                    const bool is_emb = !ubatch.token || (ubatch.is_mixed() && ubatch.type[tok_off + k]);
                    is_embd_buf[k - n_pad] = is_emb ? 1 : 0;
                }
                kv_dsv4->ced_push_tail(seq_id,
                        h_host.data()   + ((size_t) s_idx * keep + n_pad) * h_stride_c,
                        pre_host.data() + ((size_t) s_idx * keep + n_pad) * hc_c,
                        pos_buf.data(), is_embd_buf.data(), keep - n_pad);
            }
        } while (mc->next());
        return 0;
    };

    // Branch 1: CED ENC_ONLY deferred prefill (no outputs requested in this batch)
    if (ced_eligible && n_outputs_all == 0) {
        // on the prompt workspace, unless it is a short batch that runs with the tier (short_batch: by the rows it
        // computes, every sequence padded to the longest)
        const uint32_t n_rows_enc = std::max(n_tokens_all, n_seqs_all*max_seq_tok);
        const bool enc_large = any_seq_replay || !short_batch(n_rows_enc, batch_inp.n_embd > 0);
        if (!sched_reserve_for_batch(n_tokens_all, batch_inp.n_embd > 0, startup_probe, enc_large, n_seqs_all, n_new_tokens_all, max_seq_tok)) {
            return -2;
        }
        if (t_compute_start_us == 0) {
            t_compute_start_us = ggml_time_us();
        }
        n_queued_tokens += n_tokens_all;
        output_swaps.clear();
        embd_batch_idxs.clear();

        memory_update(false);

        auto mc = init_enc_only_mctx();
        if (!mc) {
            return -2;
        }
        if (mc->get_status() != LLAMA_MEMORY_STATUS_SUCCESS) {
            return mc->get_status() == LLAMA_MEMORY_STATUS_FAILED_PREPARE ? 1 : -2;
        }

        const int rc = run_enc_only(mc.get());
        if (rc != 0) {
            return rc;
        }
        if (want_li_ced) {
            for (llama_seq_id s : seq_list) {
                if ((size_t) s < ced_li_status.size()) {
                    ced_li_status[s] = { 0, -1, 0, 0 };
                }
            }
        }
        n_outputs = 0;
        return 0;
    }

    // Branch 2: CED Stage A (ENC_ONLY) + Stage B (DEC_ONLY flush for tail outputs)
    if (ced_eligible && n_outputs_all > 0 && outputs_at_tail_only &&
            // a batch of the decode workspace runs there, which holds it whole: only split when there are
            // non-output tokens to skip in the decoder, or deferred encoder rows already waiting
            (any_seq_deferred || any_seq_replay ||
             (n_tokens_all > n_outputs_all && (seq_list.size() > 1 || n_tokens_all > sched_decode_workspace * std::max(1u, n_seqs_all))) ||
             (want_li_ced && n_tokens_all > cparams.embeddings_layer_inp_tail && n_tokens_all > n_outputs_all))) {
        uint32_t n_flush_max = 0;
        const uint32_t tail_cap = kv_dsv4->get_ced_tail_cap();
        for (llama_seq_id s : seq_list) {
            if (seq_out_count[s] > 0) {
                const llama_pos p_enc = seq_last_pos[s];
                const llama_pos p_dec = kv_dsv4->seq_dec_pos_max(s);
                if (p_enc > p_dec) {
                    const uint32_t diff = (uint32_t) (p_enc - p_dec);
                    n_flush_max = std::max(n_flush_max, std::min(diff, tail_cap));
                }
            }
        }
        // a short flush runs in the small workspace with the tier (short_batch), a longer one in the large workspace
        const bool force_large = any_seq_replay || (sched_decode_workspace > 0 && n_flush_max > sched_decode_workspace &&
            !short_batch(n_flush_max*std::max(1u, n_seqs_all), batch_inp.n_embd > 0));
        if (!sched_reserve_for_batch(n_tokens_all, batch_inp.n_embd > 0, startup_probe, force_large, n_seqs_all, n_new_tokens_all, max_seq_tok)) {
            return -2;
        }
        if (t_compute_start_us == 0) {
            t_compute_start_us = ggml_time_us();
        }
        n_queued_tokens += n_tokens_all;
        output_swaps.clear();
        embd_batch_idxs.clear();

        memory_update(false);

        auto mc = init_enc_only_mctx();
        if (!mc) {
            return -2;
        }
        if (mc->get_status() != LLAMA_MEMORY_STATUS_SUCCESS) {
            return mc->get_status() == LLAMA_MEMORY_STATUS_FAILED_PREPARE ? 1 : -2;
        }

        if (output_reserve(n_outputs_all) < n_outputs_all) {
            LLAMA_LOG_ERROR("%s: could not reserve space for CED batch with %d outputs\n", __func__, n_outputs_all);
            return -2;
        }

        for (const auto & entry : sampling.samplers) {
            llama_sampler_backend_begin(entry.second);
        }

        if (want_li_ced && layer_inp_dev && ev_layer_inp_read && ev_layer_inp_read_recorded) {
            ggml_backend_event_wait(layer_inp_backend, ev_layer_inp_read.get());
        }

        const int rc_enc = run_enc_only(mc.get());
        if (rc_enc != 0) {
            return rc_enc;
        }

        std::vector<ced_flush_req> reqs;
        for (llama_seq_id s : seq_list) {
            if (seq_out_count[s] > 0) {
                reqs.push_back({ s, seq_out_pos[s], -1, seq_out_batch_idx[s], 0 });
            } else if (want_li_ced && (size_t) s < ced_li_status.size()) {
                ced_li_status[s] = { 0, -1, 0, 0 };
            }
        }
        std::sort(reqs.begin(), reqs.end(), [](const ced_flush_req & a, const ced_flush_req & b) {
            return a.out_batch_idx < b.out_batch_idx;
        });

        int64_t li_base = 0;
        for (size_t idx = 0; idx < reqs.size(); ++idx) {
            reqs[idx].out_row     = (int64_t) idx;
            reqs[idx].li_row_base = li_base;
            if (want_li_ced) {
                const llama_pos p_enc   = kv_dsv4->seq_pos_max(reqs[idx].seq_id);
                const llama_pos p_dec   = kv_dsv4->seq_dec_pos_max(reqs[idx].seq_id);
                const llama_pos p_floor = std::max<llama_pos>(0, p_dec + 1);
                const llama_pos li_beg  = std::max<llama_pos>(p_floor, p_enc - (llama_pos) cparams.embeddings_layer_inp_tail + 1);
                li_base += li_beg <= p_enc ? (p_enc - li_beg + 1) : 0;
            }
        }

        const int rc_dec = ced_flush_decoder(reqs, true);
        if (rc_dec != 0) {
            return rc_dec;
        }

        if (want_li_ced && layer_inp_dev && ev_layer_inp_written) {
            ggml_backend_event_record(ev_layer_inp_written.get(), layer_inp_backend);
        }

        n_outputs = n_outputs_all;
        std::fill(output_ids.begin(), output_ids.end(), -1);
        for (const auto & r : reqs) {
            output_ids[r.out_batch_idx] = (int32_t) r.out_row;
        }
        return 0;
    }

    // Branch 3: Flush any deferred sequences used by this batch, then run FULL
    if (ced_active) {
        const auto & batch = balloc->get_batch();
        std::vector<bool> seen(n_seq_max, false);
        std::vector<ced_flush_req> pre_reqs;
        int64_t li_base = 0;
        const uint32_t tail = cparams.embeddings_layer_inp_tail;
        for (int32_t i = 0; i < batch.n_tokens; ++i) {
            for (int32_t j = 0; j < batch.n_seq_id[i]; ++j) {
                const llama_seq_id s = batch.seq_id[i][j];
                if (s >= 0 && (uint32_t) s < n_seq_max && !seen[s]) {
                    seen[s] = true;
                    if (kv_dsv4->ced_has_deferred(s)) {
                        const llama_pos p_enc   = kv_dsv4->seq_pos_max(s);
                        const llama_pos p_dec   = kv_dsv4->seq_dec_pos_max(s);
                        const llama_pos p_floor = std::max<llama_pos>(0, p_dec + 1);
                        const llama_pos li_beg  = tail > 0 ? std::max<llama_pos>(p_floor, p_enc - (llama_pos) tail + 1) : p_enc + 1;
                        pre_reqs.push_back({ s, -1, -1, -1, li_base });
                        li_base += li_beg <= p_enc ? (p_enc - li_beg + 1) : 0;
                    }
                }
            }
        }
        if (!pre_reqs.empty()) {
            const int rc_pre = ced_flush_decoder(pre_reqs, false, LLAMA_MONITOR_TRIG_BATCH);
            if (rc_pre != 0) {
                return rc_pre;
            }
        }
        for (uint32_t s = 0; s < n_seq_max; ++s) {
            if (seen[s] && (size_t) s < ced_li_status.size()) {
                ced_li_status[s] = {};
            }
        }
    }

    if (!sched_reserve_for_batch(n_tokens_all, batch_inp.n_embd > 0, startup_probe, false, n_seqs_all, UINT32_MAX, max_seq_tok)) {
        return -2;
    }

    if (t_compute_start_us == 0) {
        t_compute_start_us = ggml_time_us();
    }
    n_queued_tokens += n_tokens_all;

    output_swaps.clear();
    embd_batch_idxs.clear();

    bool did_optimize = false;

    // handle any pending shifts/copies
    memory_update(false);

    // the unpruned full graph has a workspace of its own (sched_reserve), smaller than the encoder's
    uint32_t full_ub = cparams.n_ubatch;
    if (ced_active && cparams.causal_attn) {
        if (ced_full_n_ubatch > 0) {
            full_ub = std::min(full_ub, ced_full_n_ubatch);
        }
        const uint32_t dec_cap = kv_dsv4->get_ced_dec_ubatch_cap();
        if (dec_cap > 0) {
            full_ub = std::min(full_ub, dec_cap);
        }
        full_ub = std::max<uint32_t>(1, full_ub);
    }

    llama_memory_context_ptr mctx;

    while (true) {
        mctx = memory->init_batch(*balloc, full_ub, embd_all);
        if (!mctx) {
            return -2;
        }

        switch (mctx->get_status()) {
            case LLAMA_MEMORY_STATUS_SUCCESS:
                {
                } break;
            case LLAMA_MEMORY_STATUS_NO_UPDATE:
                {
                    LLAMA_LOG_ERROR("%s: unexpected memory context status: %d\n", __func__, mctx->get_status());

                    return -2;
                }
            case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
                {
                    if (!did_optimize) {
                        did_optimize = true;

                        if (memory_update(true)) {
                            LLAMA_LOG_DEBUG("%s: retrying batch size %d after cache optimization\n", __func__, balloc->get_n_tokens());

                            continue;
                        }
                    }

                    LLAMA_LOG_WARN("%s: failed to find a memory slot for batch of size %d\n", __func__, balloc->get_n_tokens());

                    return 1;
                }
            case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
                {
                    LLAMA_LOG_ERROR("%s: compute failed while preparing batch of size %d\n", __func__, balloc->get_n_tokens());

                    return -2;
                }
        }

        break;
    }

    // reserve output buffer
    if (output_reserve(n_outputs_all) < n_outputs_all) {
        LLAMA_LOG_ERROR("%s: could not reserve space for batch with %d outputs\n", __func__, n_outputs_all);
        return -2;
    };

    // start a new sampling transaction for this logical batch
    for (const auto & entry : sampling.samplers) {
        llama_sampler_backend_begin(entry.second);
    }

    int64_t n_outputs_prev = 0;
    int64_t n_tokens_prev  = 0;
    int64_t n_nextn_prev   = 0;

    // ordering for the layer input device buffer
    llama_context * inject_src     = has_embd_row ? cparams.ctx_other : nullptr;
    ggml_backend_t  inject_backend = nullptr;
    if (inject_src) {
        inject_backend = inject_src->ev_layer_inp_written ? backend_from_dev(inject_src->layer_inp_dev_dev) : nullptr;
        if (inject_backend) {
            // wait on the host: a device-side wait would stall our queue for the whole target batch,
            // which trips the Metal command buffer timeout on long prompts
            ggml_backend_event_synchronize(inject_src->ev_layer_inp_written.get());
        } else {
            inject_src->synchronize();
        }
    }
    if (layer_inp_dev && ev_layer_inp_read && ev_layer_inp_read_recorded) {
        // do not overwrite rows the reader has not consumed yet
        ggml_backend_event_wait(layer_inp_backend, ev_layer_inp_read.get());
    }

    // ordering for the h_nextn device buffer, as for the layer input buffer
    llama_context * state_src     = has_state_row ? cparams.ctx_state_src : nullptr;
    ggml_backend_t  state_backend = nullptr;
    if (state_src) {
        state_backend = backend_from_dev(state_src->h_nextn_dev_dev);
        if (state_src->ev_h_nextn_written_recorded) {
            ggml_backend_event_synchronize(state_src->ev_h_nextn_written.get());
        } else {
            state_src->synchronize();
        }
    }
    const bool write_h_nextn = cparams.embeddings_nextn_dev && h_nextn_dev != nullptr;
    if (write_h_nextn && ev_h_nextn_read_recorded) {
        ggml_backend_event_wait(h_nextn_backend, ev_h_nextn_read.get());
    }

    do {
        const auto & ubatch = mctx->get_ubatch();

        if (prefill.active) {
            auto & ubs = prefill.ubatches;
            if (!ubs.empty() && ubs.back().first == ubatch.n_tokens) {
                ubs.back().second++;
            } else {
                ubs.emplace_back(ubatch.n_tokens, 1);
            }
        }

        // count the outputs in this ubatch
        {
            int32_t n_outputs_new = 0;

            if (n_outputs_all == n_tokens_all && ubatch.pad == nullptr) {
                n_outputs_new = ubatch.n_tokens;
            } else {
                for (uint32_t i = 0; i < ubatch.n_tokens; i++) {
                    n_outputs_new += (int32_t) (ubatch.output[i] != 0);
                }
            }

            // needs to happen before the graph is built
            n_outputs = n_outputs_new;
        }

        ggml_status status;

        ubatch_reserved_layout(ubatch);
        const auto * res = process_ubatch(ubatch, ctx_type_to_graph_type(cparams.ctx_type), mctx.get(), status);

        if (!res) {
            // the last ubatch failed or was aborted -> remove all positions of that ubatch from the memory module
            llama_pos pos_min[LLAMA_MAX_SEQ];
            for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                pos_min[s] = std::numeric_limits<llama_pos>::max();
            }

            for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
                if (ubatch.is_pad(i)) {
                    continue;
                }
                const auto & seq_id = ubatch.seq_id[i][0];

                pos_min[seq_id] = std::min(pos_min[seq_id], ubatch.pos[i]);
            }

            for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                if (pos_min[s] == std::numeric_limits<llama_pos>::max()) {
                    continue;
                }

                LLAMA_LOG_WARN("%s: removing memory module entries for seq_id = %d, pos = [%d, +inf)\n", __func__, s, pos_min[s]);

                memory->seq_rm(s, pos_min[s], -1);
            }

            switch (status) {
                case GGML_STATUS_ABORTED:      return  2;
                case GGML_STATUS_ALLOC_FAILED: return -2;
                case GGML_STATUS_FAILED:       return -3;
                case GGML_STATUS_SUCCESS:      GGML_ABORT("should not happen");
            }
        }

        // plot the computation graph in dot format (for debugging purposes)
        //if (n_past%100 == 0) {
        //    ggml_graph_dump_dot(gf, NULL, "llama.dot");
        //}

        auto * t_logits  = res->get_logits();
        auto * t_embd    = cparams.embeddings       ? res->get_embd()     : nullptr;
        auto * t_h_nextn = cparams.embeddings_nextn ? res->get_h_nextn()  : nullptr;

        if (t_embd && res->get_embd_pooled()) {
            t_embd = res->get_embd_pooled();
        }

        auto * t_embd_span = cparams.embeddings && ubatch.span ? res->get_embd_span() : nullptr;

        // extract logits
        if (logits.data && t_logits && n_outputs > 0 && needs_raw_logits(ubatch, sampling.samplers)) {
            ggml_backend_t backend_res = ggml_backend_sched_get_tensor_backend(sched.get(), t_logits);
            GGML_ASSERT(backend_res != nullptr);
            GGML_ASSERT(logits.data != nullptr);

            float * logits_out = logits.data + n_outputs_prev*n_vocab;

            if (n_outputs) {
                GGML_ASSERT( n_outputs_prev + n_outputs <= n_outputs_all);
                GGML_ASSERT((n_outputs_prev + n_outputs)*n_vocab <= (int64_t) logits.size);
                ggml_backend_tensor_get_async(backend_res, t_logits, logits_out, 0, n_outputs*n_vocab*sizeof(float));
            }
        }

        // extract embeddings
        if (embd.data && t_embd_span) {
            output_embd_spans(ubatch, t_embd_span);
        } else if (embd.data && t_embd && n_outputs > 0) {
            ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(sched.get(), t_embd);
            GGML_ASSERT(backend_embd != nullptr);

            switch (cparams.pooling_type) {
                case LLAMA_POOLING_TYPE_NONE:
                    {
                        // extract token embeddings
                        GGML_ASSERT(embd.data != nullptr);
                        const uint32_t n_embd_out = hparams.n_embd_out();
                        float * embd_out = embd.data + n_outputs_prev*n_embd_out;

                        if (n_outputs) {
                            GGML_ASSERT( n_outputs_prev + n_outputs <= n_outputs_all);
                            GGML_ASSERT((n_outputs_prev + n_outputs)*n_embd_out <= (int64_t) embd.size);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_out, 0, n_outputs*n_embd_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_MEAN:
                case LLAMA_POOLING_TYPE_CLS:
                case LLAMA_POOLING_TYPE_LAST:
                    {
                        // extract sequence embeddings (cleared before processing each batch)
                        auto & embd_seq_out = embd_seq;

                        // use n_embd_out (not n_embd_inp) - the pooled embedding has the model's
                        // output dimension, which differs from input dimension for deepstack models (e.g. qwen3vl)
                        const uint32_t n_embd_out = hparams.n_embd_out();

                        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                            const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                            const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                            embd_seq_out[seq_id].resize(n_embd_out);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_embd_out*seq_idx)*sizeof(float), n_embd_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_RANK:
                    {
                        // extract the rerank score - n_cls_out floats per sequence
                        auto & embd_seq_out = embd_seq;

                        const uint32_t n_cls_out = hparams.n_cls_out;

                        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                            const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                            const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                            embd_seq_out[seq_id].resize(n_cls_out);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_cls_out*seq_idx)*sizeof(float), n_cls_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_UNSPECIFIED:
                    {
                        GGML_ABORT("unknown pooling type");
                    }
            }
        }

        // [TAG_EXTRACT_TARGET_EMBEDDINGS]
        const bool extract_layer_inp = extract_layer_inputs(res, n_tokens_prev, ubatch.n_tokens);
        bool extract_all_idxs = extract_layer_inp;

        // extract nextn embeddings before
        // only meaningful in LLAMA_POOLING_TYPE_NONE (per-token); other pooling modes are ignored.
        {
            const bool masked    = cparams.embeddings_nextn_masked;
            const int64_t n_rows = masked ? n_outputs       : (int64_t) ubatch.n_real();
            const int64_t offset = masked ? n_outputs_prev  : n_nextn_prev;

            // the device buffer replaces the host extraction, see build_h_nextn_dev()
            if (embd_nextn.data && t_h_nextn && n_rows > 0 && cparams.pooling_type == LLAMA_POOLING_TYPE_NONE && !write_h_nextn) {
                ggml_backend_t backend_h = ggml_backend_sched_get_tensor_backend(sched.get(), t_h_nextn);
                GGML_ASSERT(backend_h != nullptr);

                const uint32_t n_embd  = hparams.n_embd_nextn();
                float * embd_nextn_out = embd_nextn.data + offset*n_embd;

                GGML_ASSERT((offset + n_rows)*n_embd <= (int64_t) embd_nextn.size);
                ggml_backend_tensor_get_async(backend_h, t_h_nextn, embd_nextn_out, 0, n_rows*n_embd*sizeof(float));
                extract_all_idxs = extract_all_idxs || !masked;
            }
        }

        if (extract_all_idxs) {
            GGML_ASSERT(ubatch.data && ubatch.data->batch_idxs.size() == ubatch.n_tokens);
            const auto & batch_idxs = ubatch.data->batch_idxs;
            if (!extract_layer_inp) {
                GGML_ASSERT(embd_batch_idxs.size() == (size_t) n_nextn_prev);
                for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
                    if (!ubatch.is_pad(i)) {
                        embd_batch_idxs.push_back(batch_idxs[i]);
                    }
                }
            } else {
                GGML_ASSERT(embd_batch_idxs.size() == (size_t) n_tokens_prev);
                embd_batch_idxs.insert(embd_batch_idxs.end(), batch_idxs.begin(), batch_idxs.end());
            }
        }

        if (has_samplers) {
            const auto stride = n_vocab;

            // async copy the sampling data from the backend to the host
            copy_tensor_async_rows(res->t_sampled,        sampling.sampled,    1,      n_outputs_prev, sched.get());
            copy_tensor_async_rows(res->t_sampled_logits, sampling.logits,     stride, n_outputs_prev, sched.get(), &sampling.logits_count);
            copy_tensor_async_rows(res->t_sampled_probs,  sampling.probs,      stride, n_outputs_prev, sched.get(), &sampling.probs_count);
            copy_tensor_async_rows(res->t_candidates,     sampling.candidates, stride, n_outputs_prev, sched.get(), &sampling.candidates_count);
        }

        n_outputs_prev += n_outputs;
        n_tokens_prev  += ubatch.n_tokens;
        n_nextn_prev   += ubatch.n_real();
    } while (mctx->next());

    if (layer_inp_dev && ev_layer_inp_written) {
        ggml_backend_event_record(ev_layer_inp_written.get(), layer_inp_backend);
    }
    if (write_h_nextn) {
        ggml_backend_event_record(ev_h_nextn_written.get(), h_nextn_backend);
        ev_h_nextn_written_recorded = true;
    }
    if (state_src) {
        if (state_backend) {
            ggml_backend_event_record(state_src->ev_h_nextn_read.get(), state_backend);
            state_src->ev_h_nextn_read_recorded = true;
        } else {
            synchronize();
        }
    }
    if (inject_src) {
        if (inject_backend) {
            ggml_backend_event_record(inject_src->ev_layer_inp_read.get(), inject_backend);
            inject_src->ev_layer_inp_read_recorded = true;
        } else {
            synchronize();
        }
    }

    // set to total number of outputs in the batch, for use in llama_get_logits_ith
    n_outputs = n_outputs_all;

    // set output mappings
    if (n_outputs > 0) {
        bool sorted_output = true;

        auto & out_ids = balloc->get_out_ids();

        GGML_ASSERT(out_ids.size() == (size_t) n_outputs);

        for (int64_t i = 0; i < n_outputs; ++i) {
            int64_t out_id = out_ids[i];
            output_ids[out_id] = i;
            if (out_id != i) {
                sorted_output = false;
            }
        }

        // make the outputs have the same order they had in the user-provided batch
        // note: this is mostly relevant for recurrent models atm
        if (!sorted_output && n_outputs > 1) {
            GGML_ASSERT((size_t) n_outputs == out_ids.size());

            // TODO: is there something more efficient which also minimizes swaps?
            // selection sort, to minimize swaps (from https://en.wikipedia.org/wiki/Selection_sort)
            for (uint32_t i = 0; i < n_outputs - 1; ++i) {
                uint32_t j_min = i;
                for (uint32_t j = i + 1; j < n_outputs; ++j) {
                    if (out_ids[j] < out_ids[j_min]) {
                        j_min = j;
                    }
                }
                if (j_min == i) {
                    continue;
                }
                std::swap(out_ids[i], out_ids[j_min]);

                // remember the swaps and apply them lazily upon logits/embeddings access
                output_swaps.push_back({ i, j_min });
            }

            std::fill(output_ids.begin(), output_ids.end(), -1);

            for (uint32_t i = 0; i < n_outputs; ++i) {
                output_ids[out_ids[i]] = i;
            }
        }
    }

    // wait for the computation to finish (automatically done when obtaining the model output)
    //synchronize();

    return 0;
}

//
// output
//

uint32_t llama_context::output_reserve(int32_t n_outputs) {
    const auto & hparams = model.hparams;
    const auto & vocab   = model.vocab;

    const int64_t n_outputs_max = std::max<int64_t>(n_outputs, n_seq_max());

    const auto n_batch    = cparams.n_batch;
    const auto n_vocab    = vocab.n_tokens();
    const auto n_embd     = hparams.n_embd;
    const auto n_embd_out   = hparams.n_embd_out();
    const auto n_embd_nextn = hparams.n_embd_nextn();

    bool has_logits     = !cparams.embeddings || graph_has_logits;
    bool has_embd       = cparams.embeddings;
    bool has_embd_nextn = cparams.embeddings_nextn;

    // TODO: hacky enc-dec support
    if (model.arch == LLM_ARCH_T5 || model.arch == LLM_ARCH_COHERE_ASR_V2) {
        has_logits = true;
        has_embd   = true;
    }

    size_t backend_float_count = 0;
    size_t backend_token_count = 0;
    size_t embd_layer_inp_float_count = 0;

    logits.size     = has_logits     ? n_vocab*n_outputs_max     : 0;
    embd.size       = has_embd       ? n_embd_out*n_outputs_max  : 0;
    embd_nextn.size = has_embd_nextn ? n_embd_nextn*n_outputs_max : 0;

    if (has_embd_nextn && !cparams.embeddings_nextn_masked) {
        // unmasked: nextn row exists for every token in the batch, not just
        // those flagged via batch.logits[i] -> size by token count instead.
        embd_nextn.size = (size_t) n_embd_nextn * n_batch;
    }

    for (bool enabled : cparams.embeddings_layer_inp) {
        if (enabled && !cparams.embeddings_layer_inp_dev) {
            embd_layer_inp_float_count += (size_t) n_embd * n_batch;
        }
    }

    // Allocate backend sampling output buffers if there are backend samplers configured.
    const bool has_sampling = !sampling.samplers.empty();
    if (has_sampling) {
        backend_float_count = 2 * n_vocab * n_outputs_max;      // logits + probs
        backend_token_count = (1 + n_vocab) * n_outputs_max;    // sampled + candidates
    }

    if (output_ids.empty()) {
        // init, never resized afterwards
        output_ids.resize(n_batch);
    }

    const size_t prev_size = buf_output ? ggml_backend_buffer_get_size(buf_output.get()) : 0;
    const size_t new_size  =
        (logits.size + embd.size + embd_nextn.size + embd_layer_inp_float_count + backend_float_count) * sizeof(float) +
        (                                                                         backend_token_count) * sizeof(llama_token);

    // alloc only when more than the current capacity is required
    // TODO: also consider shrinking the buffer
    if (!buf_output || prev_size < new_size) {
        if (buf_output) {
#ifndef NDEBUG
            // This doesn't happen often, but may be annoying in some cases (like the HellaSwag benchmark)
            LLAMA_LOG_DEBUG("%s: reallocating output buffer from size %.02f MiB to %.02f MiB\n", __func__, prev_size / 1024.0 / 1024.0, new_size / 1024.0 / 1024.0);
#endif
            synchronize();

            // TODO: not needed?
            buf_output = nullptr;
            logits.data = nullptr;
            embd.data = nullptr;
            embd_nextn.data = nullptr;
            for (auto & layer_inp : embd_layer_inp) {
                layer_inp = {nullptr, 0};
            }
        }

        auto * buft = ggml_backend_cpu_buffer_type();
        // try to use the host buffer of the device where the output tensor is allocated for faster transfer to system memory
        auto * output_dev = model.dev_output();
        auto * output_dev_host_buft = output_dev ? ggml_backend_dev_host_buffer_type(output_dev) : nullptr;
        if (output_dev_host_buft) {
            buft = output_dev_host_buft;
        }
        buf_output.reset(ggml_backend_buft_alloc_buffer(buft, new_size));
        if (buf_output == nullptr) {
            LLAMA_LOG_ERROR("%s: failed to allocate output buffer of size %.2f MiB\n", __func__, new_size / (1024.0 * 1024.0));
            return 0;
        }
        ggml_backend_buffer_clear(buf_output.get(), 0);
    }

    float * output_base = (float *) ggml_backend_buffer_get_base(buf_output.get());

    size_t offset = 0;
    uint8_t * base = (uint8_t *) output_base;

    logits = has_logits ? buffer_view<float>{output_base, logits.size} : buffer_view<float>{nullptr, 0};
    offset += logits.size * sizeof(float);

    embd = has_embd ? buffer_view<float>{(float *) (base + offset), embd.size} : buffer_view<float>{nullptr, 0};
    offset += embd.size * sizeof(float);

    embd_nextn = has_embd_nextn ? buffer_view<float>{(float *) (base + offset), embd_nextn.size} : buffer_view<float>{nullptr, 0};
    offset += embd_nextn.size * sizeof(float);

    for (uint32_t il = 0; il < embd_layer_inp.size(); ++il) {
        if (cparams.embeddings_layer_inp[il] && !cparams.embeddings_layer_inp_dev) {
            embd_layer_inp[il] = buffer_view<float>{(float *) (base + offset), (size_t) n_embd * n_batch};
            offset += embd_layer_inp[il].size * sizeof(float);
        } else {
            embd_layer_inp[il] = buffer_view<float>{nullptr, 0};
        }
    }

    if (has_sampling) {
        sampling.logits = {(float *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.logits.size * sizeof(float);

        sampling.probs = {(float *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.probs.size * sizeof(float);

        sampling.sampled = {(llama_token *) (base + offset), (size_t)n_outputs_max};
        offset += sampling.sampled.size * sizeof(llama_token);

        sampling.candidates = {(llama_token *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.candidates.size * sizeof(llama_token);

        // The count vectors keep track of the actual number of logits/probs/candidates
        // copied from the backend for each output row.

        sampling.logits_count.resize(n_outputs_max);
        sampling.probs_count.resize(n_outputs_max);
        sampling.candidates_count.resize(n_outputs_max);

        std::fill(sampling.logits_count.begin(),     sampling.logits_count.end(),     0);
        std::fill(sampling.probs_count.begin(),      sampling.probs_count.end(),      0);
        std::fill(sampling.candidates_count.begin(), sampling.candidates_count.end(), 0);

        std::fill_n(sampling.sampled.data, sampling.sampled.size, LLAMA_TOKEN_NULL);
    } else {
        sampling.logits     = {nullptr, 0};
        sampling.probs      = {nullptr, 0};
        sampling.sampled    = {nullptr, 0};
        sampling.candidates = {nullptr, 0};

        sampling.logits_count.clear();
        sampling.probs_count.clear();
        sampling.candidates_count.clear();
    }

    // set all ids as invalid (negative)
    std::fill(output_ids.begin(), output_ids.end(), -1);

    this->n_outputs = 0;

    GGML_ASSERT(n_outputs_max <= cparams.n_outputs_max);

    return n_outputs_max;
}

bool llama_context::extract_layer_inputs(const llm_graph_result * res, size_t token_offset, size_t n_tokens) {
    bool extracted = false;
    if (cparams.embeddings_layer_inp_dev) {
        return extracted;
    }
    for (uint32_t il = 0; il < cparams.embeddings_layer_inp.size(); ++il) {
        if (!cparams.embeddings_layer_inp[il]) {
            continue;
        }
        if (!embd_layer_inp[il].has_data()) {
            GGML_ABORT("output layer input buffer not allocated");
        }
        ggml_tensor * t = res->get_layer_inp((int) il);
        if (!t) {
            GGML_ABORT("layer input tensor not found");
        }

        const size_t nbytes = ggml_nbytes(t);
        const size_t nfloats = nbytes / sizeof(float);
        GGML_ASSERT(n_tokens > 0);
        GGML_ASSERT(nfloats % n_tokens == 0);

        const size_t row_floats = nfloats / n_tokens;
        GGML_ASSERT(row_floats == model.hparams.n_embd);
        const size_t dst_offset = token_offset * row_floats;
        GGML_ASSERT(dst_offset + nfloats <= embd_layer_inp[il].size);

        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched.get(), t);
        GGML_ASSERT(backend != nullptr);
        // Tensor-split backends require a zero source offset.
        ggml_backend_tensor_get_async(backend, t, embd_layer_inp[il].data + dst_offset, 0, nbytes);
        extracted = true;
    }
    return extracted;
}

void llama_context::output_reorder() {
    const uint64_t n_vocab     = model.vocab.n_tokens();
    const uint64_t n_embd      = model.hparams.n_embd;
    const uint64_t n_embd_out  = model.hparams.n_embd_out();
    const uint64_t n_embd_nextn = model.hparams.n_embd_nextn();

    for (size_t s = 0; s < output_swaps.size(); ++s) {
        const uint64_t i0 = output_swaps[s].i0;
        const uint64_t i1 = output_swaps[s].i1;

        if (logits.size > 0) {
            for (uint64_t k = 0; k < n_vocab; k++) {
                std::swap(logits.data[i0*n_vocab + k], logits.data[i1*n_vocab + k]);
            }
        }

        if (embd.size > 0) {
            for (uint64_t k = 0; k < n_embd_out; k++) {
                std::swap(embd.data[i0*n_embd_out + k], embd.data[i1*n_embd_out + k]);
            }
        }

        if (embd_nextn.size > 0 && cparams.embeddings_nextn_masked) {
            for (uint64_t k = 0; k < n_embd_nextn; k++) {
                std::swap(embd_nextn.data[i0*n_embd_nextn + k], embd_nextn.data[i1*n_embd_nextn + k]);
            }
        }

        if (!sampling.samplers.empty()) {
            assert(sampling.logits.size > 0);
            assert(sampling.probs.size > 0);
            assert(sampling.candidates.size > 0);
            assert(sampling.sampled.size > 0);
            assert(sampling.logits_count.size() > 0);
            assert(sampling.probs_count.size() > 0);
            assert(sampling.candidates_count.size() > 0);

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.logits.data[i0*n_vocab + k], sampling.logits.data[i1*n_vocab + k]);
            }

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.probs.data[i0*n_vocab + k], sampling.probs.data[i1*n_vocab + k]);
            }

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.candidates.data[i0*n_vocab + k], sampling.candidates.data[i1*n_vocab + k]);
            }

            std::swap(sampling.sampled.data[i0],     sampling.sampled.data[i1]);
            std::swap(sampling.logits_count[i0],     sampling.logits_count[i1]);
            std::swap(sampling.probs_count[i0],      sampling.probs_count[i1]);
            std::swap(sampling.candidates_count[i0], sampling.candidates_count[i1]);
        }
    }

    output_swaps.clear();

    // [TAG_EXTRACT_TARGET_EMBEDDINGS]
    // Layer inputs and unmasked NextN embeddings contain all token rows, independent of logits selection.
    for (size_t i = 0; i < embd_batch_idxs.size(); ++i) {
        while (embd_batch_idxs[i] != (int32_t) i) {
            const int32_t j = embd_batch_idxs[i];
            GGML_ASSERT(j >= 0 && (size_t) j < embd_batch_idxs.size());
            if (embd_nextn.has_data() && !cparams.embeddings_nextn_masked) {
                for (size_t k = 0; k < n_embd_nextn; ++k) {
                    std::swap(embd_nextn.data[i*n_embd_nextn + k], embd_nextn.data[j*n_embd_nextn + k]);
                }
            }
            for (auto & layer : embd_layer_inp) {
                if (layer.has_data()) {
                    for (size_t k = 0; k < n_embd; ++k) {
                        std::swap(layer.data[i*n_embd + k], layer.data[j*n_embd + k]);
                    }
                }
            }
            std::swap(embd_batch_idxs[i], embd_batch_idxs[j]);
        }
    }
    embd_batch_idxs.clear();
}

//
// graph
//

uint32_t llama_context::graph_max_nodes() const {
    uint32_t res = std::max<uint32_t>(1024u, model.graph_nodes_per_tensor()*model.n_tensors());
    for (const auto & lora : model.loras) {
        res += lora->get_n_nodes();
    }

    // the MoE cache adds a lookup to each MoE layer, and a second expert path with a CPU share (up to ~16 tensors per layer),
    // which the per-tensor estimates above do not cover for models with few tensors per layer
    if (cparams.moe_cache_size > 0) {
        res += 32u*model.hparams.n_layer_all;
    }

    // a quantized KV cache may rotate Q and K (K cache) and V and the attention output (V cache) of each layer,
    // 3 nodes per rotation plus the rotation matrices, which the per-tensor estimate above does not cover for
    // models with few tensors per layer (e.g. fused QKV)
    if (cparams.kv_quantized) {
        res += 16u*model.hparams.n_layer_all;
    }

    // every sampler builds n_outputs_max_per_seq chains, see llm_graph_context::build_sampling
    for (const auto & [seq_id, sampler] : sampling.samplers) {
        res += llama_sampler_backend_n_nodes(sampler) * cparams.n_outputs_max_per_seq;
    }

    if (cparams.training) {
        res *= 4;
    }

    // the expert branches of the GPU tier
    if (moe_hot) {
        const uint64_t expanded = (uint64_t) res*(1 + moe_hot->n_devices());
        if (expanded > UINT32_MAX) {
            throw std::runtime_error("moe_hot: graph node capacity overflow");
        }
        res = (uint32_t) expanded;
    }

    return res;
}

llm_graph_result * llama_context::get_gf_res_reserve() const {
    return static_cast<llm_graph_result *>(gf_res_reserve.get());
}

llm_graph_result * llama_context::get_gf_res_prev() {
    return gf_res_prev[n_outputs > 0].get();
}

// pack sampler outputs into as few sequences as possible before using sequences without samplers
static void ubatch_prepare_reserve(
              llama_ubatch                            & ubatch,
              uint32_t                                  n_outputs,
        const std::map<llama_seq_id, llama_sampler *> & samplers,
              uint32_t                                  n_outputs_max_per_seq) {
    const uint32_t n_seqs       = ubatch.n_seqs;
    const uint32_t n_seq_tokens = ubatch.n_seq_tokens;

    for (uint32_t s = 0; s < n_seqs; ++s) {
        for (uint32_t t = 0; t < n_seq_tokens; ++t) {
            const uint32_t i = s * n_seq_tokens + t;
            ubatch.n_seq_id[i] = 1;
            ubatch.seq_id[i] = &ubatch.seq_id_unq[s];
        }
    }

    // sequences with a sampler that fit in this ubatch
    std::vector<uint32_t> sampler_seqs;
    std::vector<bool> has_sampler(n_seqs, false);
    for (const auto & entry : samplers) {
        const llama_seq_id seq_id = entry.first;
        if (seq_id < 0 || (uint32_t) seq_id >= n_seqs) {
            continue;
        }

        sampler_seqs.push_back(seq_id);
        has_sampler[seq_id] = true;
    }

    uint32_t n_outputs_set = 0;

    const uint32_t n_outputs_per_seq = std::min(n_seq_tokens, n_outputs_max_per_seq);
    for (uint32_t s : sampler_seqs) {
        if (n_outputs_set >= n_outputs) {
            break;
        }

        for (uint32_t t = 0; t < n_outputs_per_seq && n_outputs_set < n_outputs; ++t) {
            ubatch.output[s * n_seq_tokens + t] = true;
            ++n_outputs_set;
        }
    }

    // use sequences without samplers for any remaining outputs
    for (uint32_t t = 0; t < n_seq_tokens && n_outputs_set < n_outputs; ++t) {
        for (uint32_t s = 0; s < n_seqs && n_outputs_set < n_outputs; ++s) {
            if (has_sampler[s]) {
                continue;
            }

            ubatch.output[s * n_seq_tokens + t] = true;
            ++n_outputs_set;
        }
    }
}

ggml_cgraph * llama_context::graph_reserve(
        uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx, bool split_only, size_t * sizes,
        bool no_outputs, float * embd) {
    LLAMA_LOG_DEBUG("%s: reserving a graph for ubatch with n_tokens = %4u, n_seqs = %2u, n_outputs = %4u\n", __func__, n_tokens, n_seqs, n_outputs);
    GGML_ASSERT(n_outputs >= 1 || no_outputs);

    if (n_tokens % n_seqs != 0) {
        n_tokens = ((n_tokens + (n_seqs - 1)) / n_seqs) * n_seqs; // round to next multiple of n_seqs
        LLAMA_LOG_DEBUG("%s: making n_tokens a multiple of n_seqs - n_tokens = %u, n_seqs = %u, n_outputs = %u\n", __func__, n_tokens, n_seqs, n_outputs);
    }

    ggml_backend_sched_reset(sched.get());

    // when the scheduler is reset, we cannot reuse old graphs, so we reset the previous graph results
    for (auto & res : gf_res_prev) {
        res->reset();
    }
    gf_res_prev_active = nullptr;

    // store the n_outputs as it is, and restore it afterwards
    // TODO: not sure if needed, might simplify in the future by removing this
    const auto save_n_outputs = this->n_outputs;

    this->n_outputs = n_outputs;

    llama_batch_allocr balloc(model.hparams.n_pos_per_embd());
    llama_ubatch ubatch = balloc.ubatch_reserve(n_tokens/n_seqs, n_seqs);
    ubatch.embd = embd;

    ubatch_prepare_reserve(ubatch, n_outputs, sampling.samplers, cparams.n_outputs_max_per_seq);

    auto * res = gf_res_reserve.get();

    const auto gparams = graph_params(res, ubatch, mctx, ctx_type_to_graph_type(cparams.ctx_type));

    res->reset();

    auto * gf = model.build_graph(gparams);

    // check the graph before scheduling: cross-backend copies break the producer chain that the check follows
    if (!hadamard_verified && gf && (!model.hdmd.rot.empty() || !model.hdmd.inv.empty())) {
        llama_verify_hadamard_graph(gf, model.hdmd.rot, model.hdmd.inv, moe_cache.get(), moe_stream.get());
        hadamard_verified = true;
    }

    this->n_input_tensors = llama_graph_n_input_tensors(gf);
    this->n_outputs = save_n_outputs;

    // let devices preprocess the graph (e.g. remote devices prefetch supports_op results)
    for (auto & backend : backends) {
        ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
        ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
        auto * graph_preprocess_fn = reg ? (ggml_backend_dev_graph_preprocess_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_graph_preprocess") : nullptr;
        if (graph_preprocess_fn) {
            graph_preprocess_fn(dev, gf);
        }
    }

    // initialize scheduler with the specified graph
    if (split_only) {
        if (sizes) {
            ggml_backend_sched_reserve_size(sched.get(), gf, sizes);
        } else {
            ggml_backend_sched_split_graph(sched.get(), gf);
        }
    } else if (!ggml_backend_sched_reserve(sched.get(), gf)) {
        GGML_ASSERT(!sizes);
        LLAMA_LOG_ERROR("%s: failed to allocate compute buffers\n", __func__);
        // a failed reserve can free the compute buffer, and a new one at the same address does not hold the MoE cache banks
        if (moe_cache) {
            moe_cache->borrow_invalidate();
        }
        return nullptr;
    }

    return gf;
}

// what the scratch pool of a CUDA backend holds
static size_t cuda_pool_held(ggml_backend_t backend) {
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
    auto pool_size = reg ? (ggml_backend_cuda_pool_size_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_pool_size") : nullptr;
    return pool_size ? pool_size(backend) : 0;
}

void llama_context::ubatch_add_cuda_scratch(ggml_cgraph * gf, std::vector<size_t> & out_sizes) const {
    if (!gf) {
        return;
    }
    // the matrix multiplications of a GPU take their src1 copies from the scratch pool of the backend, outside of the
    // compute buffers: the quantized rows of MMQ, or the sorted f32 rows (with the dst rows) of the other paths. the
    // pool keeps its largest size, only the growth beyond it needs free memory
    std::vector<size_t> scratch(backend_ptrs.size(), 0);
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        const ggml_tensor * node = ggml_graph_node(gf, i);
        if (node->op != GGML_OP_MUL_MAT && node->op != GGML_OP_MUL_MAT_ID) {
            continue;
        }
        const ggml_tensor * src0 = node->src[0];
        const ggml_tensor * src1 = node->src[1];
        const int64_t rows = node->op == GGML_OP_MUL_MAT_ID ? ggml_nelements(node->src[2]) : ggml_nrows(src1);
        if (rows <= 8) {
            continue;
        }
        const size_t size = ggml_is_quantized(src0->type) ?
            (size_t) rows*(GGML_PAD(src1->ne[0], 512)*9/8 + 16) :
            (size_t) rows*(src1->ne[0] + node->ne[0])*sizeof(float);
        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched.get(), const_cast<ggml_tensor *>(node));
        for (size_t b = 0; b < backend_ptrs.size(); ++b) {
            if (backend_ptrs[b] == backend) {
                scratch[b] = std::max(scratch[b], size);
            }
        }
    }
    for (size_t b = 0; b < backend_ptrs.size(); ++b) {
        if (scratch[b] == 0) {
            continue;
        }
        const size_t held = cuda_pool_held(backend_ptrs[b]);
        out_sizes[b] += scratch[b] > held ? scratch[b] - held : 0;
    }
}

void llama_context::ubatch_sizes(const llama_memory_context_i * mctx, uint32_t n_seqs, uint32_t n_ubatch, std::vector<size_t> & sizes) {
    sizes.assign(backend_ptrs.size(), 0);
    ggml_cgraph * gf = nullptr;
    if (ced_use_split_reserve()) {
        auto mctx_enc = get_kv_dsv4()->init_full_enc_only();
        gf = mctx_enc ? graph_reserve(n_ubatch, n_seqs, 1, mctx_enc.get(), true, sizes.data()) : nullptr;
    } else {
        const uint32_t n_outputs = std::min(n_ubatch, cparams.n_outputs_max);
        // a pass with image rows can need more (GLM-5.4: +23 % on the second GPU from 14k cells on)
        std::vector<size_t> sizes_embd(backend_ptrs.size(), 0);
        if (model.arch == LLM_ARCH_GLM_LOOP) {
            float embd = 0.0f;
            graph_reserve(n_ubatch, n_seqs, n_outputs, mctx, true, sizes_embd.data(), false, &embd);
        }
        gf = graph_reserve(n_ubatch, n_seqs, n_outputs, mctx, true, sizes.data());
        for (size_t i = 0; i < sizes.size(); ++i) {
            sizes[i] = std::max(sizes[i], sizes_embd[i]);
        }
    }
    if (!gf) {
        return;
    }

    ubatch_add_cuda_scratch(gf, sizes);
}

const std::vector<size_t> & llama_context::follower_workspace(uint32_t n_cells) {
    const uint32_t n_seqs = n_seqs_reserve();
    const uint32_t n_ub   = std::min(cparams.n_ctx, cparams.n_ubatch);
    const uint64_t key    = ((uint64_t) n_ub << 40) ^ ((uint64_t) n_seqs << 32) ^ n_cells;
    auto it = follower_ws_cache.find(key);
    if (it == follower_ws_cache.end()) {
        std::vector<size_t> sz(backend_ptrs.size(), 0);
        if (memory && sched) {
            llama_memory_reserve_streams_scope streams_scope(n_seqs < cparams.n_seq_max ? n_seqs : 0);
            llama_memory_reserve_scope scope(n_cells);
            const auto mctx = memory->init_full();
            if (mctx) {
                ubatch_sizes(mctx.get(), n_seqs, n_ub, sz);
            }
        }
        it = follower_ws_cache.emplace(key, std::move(sz)).first;
    }
    return it->second;
}

void llama_context::moe_hot_fit(const std::vector<size_t> & need, uint32_t n_cells) {
    ubatch_hot_free = false;
    llama_context * hc = hot_ctx();
    if (!hc) {
        return;
    }
    if (hc != this) {
        hc->synchronize();
    }
    const std::vector<int64_t> budget = ubatch_budget(n_cells);
    // the complete layers of the tier: the graphs of the target compute those from its banks (llm_graph_context
    // build_moe_ffn hot_full), the other layers find the experts it holds when they run (llama_moe_stream)
    const int n_layer = (int) hc->model.hparams.n_layer();
    std::vector<bool> full(n_layer);
    for (int il = 0; il < n_layer; ++il) {
        full[il] = hc->moe_hot->complete(il);
    }
    std::string log;
    bool ok = true;
    for (size_t i = 0; i < backend_ptrs.size() && i < need.size(); ++i) {
        const int64_t over = budget[i] == INT64_MAX ? 0 : (int64_t) need[i] - budget[i];
        if (over <= 0) {
            continue;
        }
        const size_t got = hc->moe_hot->shrink(ggml_backend_get_device(backend_ptrs[i]), (size_t) over);
        ok = ok && got >= (size_t) over;
        log += format(" %s %.0f MiB", ggml_backend_name(backend_ptrs[i]), got/1048576.0);
    }
    if (!ok) {
        if (hc == this) {
            moe_hot_free("it cannot give back the prompt workspace");
        } else {
            hc->moe_hot_release();
        }
        return;
    }
    if (!log.empty()) {
        // the graphs of the target are stale when a complete layer gave up experts: reserved again at its next decode.
        // Only then: a reservation of the target lets the tier take the memory back (moe_hot_regrow), which this
        // context then takes again, every pass of a prompt (the MTP context after each one)
        bool changed = false;
        for (int il = 0; il < n_layer && !changed; ++il) {
            changed = hc->moe_hot->complete(il) != full[il];
        }
        hc->sched_need_reserve = hc->sched_need_reserve || (hc != this && changed);
        LLAMA_LOG_INFO("moe_hot: the %s workspace takes%s of the tier\n", hc != this ? log_name() : sched_workspace_small ? "decode" : "prompt", log.c_str());
    }
}

llama_context * llama_context::hot_ctx() {
    if (moe_hot) {
        return moe_hot_params.shrinkable ? this : nullptr;
    }
    return kv_lead && kv_lead->moe_hot && kv_lead->moe_hot_params.shrinkable ? kv_lead : nullptr;
}

void llama_context::moe_hot_regrow() {
    std::string log;
    for (auto * backend : backend_ptrs) {
        ggml_backend_dev_t dev = ggml_backend_get_device(backend);
        if (moe_hot->shrunk_bytes(dev) == 0) {
            continue;
        }
        size_t free = 0, total = 0;
        ggml_backend_dev_memory(dev, &free, &total);
        if (free <= moe_hot_params.headroom) {
            continue;
        }
        const size_t got = moe_hot->regrow(dev, free - moe_hot_params.headroom);
        if (got > 0) {
            log += format(" %s %.0f MiB", ggml_backend_name(backend), got/1048576.0);
        }
    }
    if (!log.empty()) {
        LLAMA_LOG_INFO("moe_hot: the tier takes back%s\n", log.c_str());
    }
}

void llama_context::moe_hot_room(const std::map<ggml_backend_buffer_type_t, int64_t> & kv) {
    llama_context * hc = hot_ctx();
    if (!hc) {
        return;
    }
    bool shrunk = false;
    for (auto * backend : backend_ptrs) {
        ggml_backend_dev_t dev = ggml_backend_get_device(backend);
        const auto it = kv.find(ggml_backend_dev_buffer_type(dev));
        if (it == kv.end() || it->second <= 0) {
            continue;
        }
        size_t free = 0, total = 0;
        ggml_backend_dev_memory(dev, &free, &total);
        // with the chunks that the tensors start and end in, as ubatch_budget
        const int64_t over = it->second + 32*1024*1024 + (int64_t) hc->moe_hot_params.headroom - (int64_t) free;
        if (over > 0) {
            synchronize();
            hc->synchronize();
            shrunk = hc->moe_hot->shrink(dev, (size_t) over) > 0 || shrunk;
        }
    }
    if (shrunk) {
        // the complete layers may have changed
        hc->sched_need_reserve = true;
    }
}

void llama_context::moe_hot_free(const char * why) {
    if (!moe_hot) {
        return;
    }
    synchronize();
    moe_stream->set_hot_observer(nullptr);
    moe_stream->set_hot_source(nullptr);
    monitor_hot();
    {
        std::lock_guard<std::mutex> lk(mon_hot_mtx);
        moe_hot.reset();
    }
    // the ubatch sizes the server was told were measured with the tier in place
    ubatch_cache_epoch++;
    ubatch_query_cache_clear();
    LLAMA_LOG_INFO("moe_hot: released: %s\n", why);
}

void llama_context::release_workspace_for_kv() {
    synchronize();
    gf_res_prev_active = nullptr;
    for (auto & res : gf_res_prev) {
        res->reset();
    }
    copy_experts.reset();
    sched.reset();
    if (moe_hot) {
        moe_stream->set_hot_observer(nullptr);
        monitor_hot();
        {
            std::lock_guard<std::mutex> lk(mon_hot_mtx);
            moe_hot.reset();
        }
        LLAMA_LOG_INFO("moe_hot: released for KV map\n");
    }
    moe_hot_drop = false;
    sched_workspace_recreate = false;
    sched_need_reserve = true;
    ubatch_res_valid = false;
    ubatch_cache_epoch++;
    ubatch_query_cache_clear();
}

int32_t llama_context::ubatch_query(uint32_t n_seqs, uint32_t n_cells_end, bool media, const llama_seq_id * other_seqs,
        const uint32_t * other_cells, int32_t n_other, uint32_t n_rows, uint32_t * enc_ub_out, uint32_t * enc_left_out,
        uint32_t * dec_ub_out) {
    if (!memory) {
        return -1;
    }
    if (!sched) {
        if (sched_need_reserve) {
            sched_reserve();
        }
        if (!sched) {
            return -1;
        }
    }
    const uint32_t ns = std::max<uint32_t>(1u, std::min(n_seqs, cparams.n_seq_max));
    const uint32_t cb = (n_cells_end == 0 || n_cells_end >= cparams.n_ctx || GGML_PAD(n_cells_end, 4096u) >= cparams.n_ctx)
        ? cparams.n_ctx : GGML_PAD(n_cells_end, 4096u);
    const uint32_t cb_kv = model.arch == LLM_ARCH_GLM_LOOP
        ? (n_cells_end == 0 || n_cells_end >= cparams.n_ctx ? cparams.n_ctx : n_cells_end)
        : cb;
    // An active prompt reservation keeps the workspace locked up to ubatch_res_cells; cap queries within it
    // at cparams.n_ubatch so non-monotonic allocator cliffs never raise planned batches above the active ubatch.
    const bool res_covers = ubatch_auto && !cparams.training &&
        ubatch_res_valid && !sched_workspace_small && !ubatch_res_short &&
        ubatch_res_seqs == ns &&
        cells_used(true) >= ubatch_res_used &&
        cb >= ubatch_res_used &&
        (ubatch_res_cells == 0 || cb <= ubatch_res_cells) &&
        (ubatch_res_kv == 0 || kv_step_cells(cb_kv) <= kv_step_cells(ubatch_res_kv)) &&
        (!media || cparams.n_ubatch >= std::min(ubatch_min_embd, ubatch_max));
    const uint32_t enc_cap     = res_covers ? std::min(ubatch_max, cparams.n_ubatch) : ubatch_max;
    const uint32_t dec_cap_res = (res_covers && ced_dec_n_ubatch > 0) ? ced_dec_n_ubatch : 0u;

    // the KV cells the pass maps (the others leave theirs, see kv_pass_growth): the budget, so a part of the key
    ubatch_pass_layout layout;
    if (other_seqs && other_cells && n_other > 0) {
        layout = { other_seqs, other_cells, n_other };
    }
    int64_t  kv_d_cells = 0;
    int64_t  kv_d_seqs  = 0;
    uint64_t kv_per     = 0;
    if (!kv_pass_growth(cb_kv, ns, &layout, kv_d_cells, kv_d_seqs, kv_per) &&
            model.arch == LLM_ARCH_GLM_LOOP && kv_grow_step > 0 && memory) {
        // without per-sequence streams, GLM-5.4 can hit different KV steps within the same 4096-cell bucket
        kv_d_cells = (int64_t) std::min<uint64_t>(cparams.n_ctx_seq, GGML_PAD((uint64_t) cb_kv + kv_grow_ahead, (uint64_t) kv_grow_step));
    }

    auto cached = [&](const std::tuple<uint32_t, uint32_t, uint32_t> & v) {
        if (enc_ub_out)   { *enc_ub_out   = std::get<0>(v); }
        if (enc_left_out) { *enc_left_out = std::get<1>(v); }
        if (dec_ub_out)   { *dec_ub_out   = dec_cap_res > 0 ? std::min(std::get<2>(v), dec_cap_res) : std::get<2>(v); }
        return 0;
    };
    const auto key_uncapped = std::make_tuple(ns, cb, 0u, media, kv_d_cells, kv_d_seqs, n_rows);
    if (auto it = ubatch_query_cache.find(key_uncapped);
            it != ubatch_query_cache.end() && (!res_covers || std::get<1>(it->second) <= enc_cap)) {
        return cached(it->second);
    }
    if (res_covers) {
        const auto key_capped = std::make_tuple(ns, cb, enc_cap, media, kv_d_cells, kv_d_seqs, n_rows);
        if (auto it = ubatch_query_cache.find(key_capped); it != ubatch_query_cache.end()) {
            return cached(it->second);
        }
    }

    uint32_t enc_ub   = 0;
    uint32_t enc_left = 0;
    uint32_t dec_ub   = 0;
    llama_memory_reserve_streams_scope streams_scope(ns < cparams.n_seq_max ? ns : 0);

    if (ubatch_auto && !cparams.training) {
        const uint32_t ub_max_a = std::max(ns, (std::min(enc_cap, cparams.n_ctx) / ns) * ns);
        int tries = 0;
        // a pass that takes all its prompts have left gets a reservation of those rows (the prompt workspace with
        // workspace switching: ubatch_select), the others the multiples of 256
        bool rows_fit = false;
        const bool exact = sched_decode_workspace > 0 && n_rows > 0 && n_rows <= ub_max_a;
        if (!ubatch_query_mem || ubatch_query_mem->kv_mapped != kv_mapped()) {
            ubatch_query_mem = std::make_unique<ubatch_memory>(ubatch_memory_read(/*include_moe_hot=*/true));
            // the sizes contain what the scratch pools have to grow: once they grew, that is no longer free either
            size_t pool = 0;
            for (auto * backend : backend_ptrs) {
                pool += cuda_pool_held(backend);
            }
            if (pool != ubatch_query_pool) {
                ubatch_query_pool = pool;
                ubatch_query_cache.clear();
                ubatch_query_sizes.clear();
                ubatch_query_dec_sizes.clear();
            }
        }
        enc_ub = ubatch_fit(ns, cb, ub_max_a, tries, ns, /*include_moe_hot=*/true, &layout, &ubatch_query_sizes,
                exact ? n_rows : 0, exact ? &rows_fit : nullptr, ubatch_query_mem.get(), cb_kv);
        enc_left = rows_fit ? n_rows : 0;
        if (enc_ub == 0) {
            const uint32_t ub_min = std::min(ub_max_a, std::max(ns, GGML_PAD(media ? std::max(256u, ubatch_min_embd) : 256u, ns)));
            enc_ub = ub_min;
        }
    } else {
        enc_ub = std::max(ns, (std::min(cparams.n_ubatch, cparams.n_ctx) / ns) * ns);
    }
    enc_left = std::max(enc_left, enc_ub);

    auto * kv_dsv4 = get_kv_dsv4();
    if (kv_dsv4 && kv_dsv4->ced_enabled() && !cparams.training && cparams.causal_attn) {
        const uint32_t dec_kv_cap   = kv_dsv4->get_ced_dec_ubatch_cap();
        const uint64_t dec_tail_tot = (uint64_t) kv_dsv4->get_ced_tail_cap() * ns;
        const uint64_t dec_kv_tot   = dec_kv_cap > 0 ? (uint64_t) dec_kv_cap * ns : UINT64_MAX;
        uint64_t dec_cap            = ubatch_auto
            ? std::min<uint64_t>({ dec_tail_tot, dec_kv_tot, (uint64_t) cparams.n_ctx })
            : std::min<uint64_t>({ dec_tail_tot, dec_kv_tot, (uint64_t) enc_ub });
        if (dec_cap_res > 0) {
            dec_cap = std::min<uint64_t>(dec_cap, (uint64_t) dec_cap_res);
        }
        const uint32_t dec_max      = std::max<uint32_t>(ns, (uint32_t) (std::min<uint64_t>(dec_cap, UINT32_MAX) / ns) * ns);
        if (ubatch_auto) {
            llama_memory_reserve_scope scope_dec(cb >= cparams.n_ctx ? 0 : cb);
            const std::vector<int64_t> budget_dec = ubatch_budget(cb_kv, ns, /*include_moe_hot=*/true, &layout, ubatch_query_mem.get());
            // (the memory context of the measurements: made for the first size not measured yet)
            llama_memory_context_ptr mctx_dec;
            auto dec_fits = [&](uint32_t u) -> bool {
                const auto key = std::make_tuple(ns, cb, u);
                auto it = ubatch_query_dec_sizes.find(key);
                if (it == ubatch_query_dec_sizes.end()) {
                    if (!mctx_dec) {
                        mctx_dec = kv_dsv4->init_full_dec_only();
                    }
                    std::vector<size_t> sizes(backend_ptrs.size(), 0);
                    ggml_cgraph * gf_d = mctx_dec ? graph_reserve(u, ns, ns, mctx_dec.get(), true, sizes.data()) : nullptr;
                    if (!gf_d) {
                        return false;
                    }
                    ubatch_add_cuda_scratch(gf_d, sizes);
                    it = ubatch_query_dec_sizes.emplace(key, std::move(sizes)).first;
                }
                const std::vector<size_t> & chk = it->second;
                for (size_t i = 0; i < chk.size(); ++i) {
                    if ((int64_t) chk[i] > budget_dec[i]) {
                        return false;
                    }
                }
                return true;
            };
            if (dec_fits(dec_max)) {
                dec_ub = dec_max;
            } else {
                const uint32_t step = GGML_PAD(256u, ns);
                uint32_t lo = 1;
                uint32_t hi = dec_max > step ? (dec_max - 1) / step : 0;
                while (lo <= hi) {
                    const uint32_t mid = (lo + hi) / 2;
                    if (dec_fits(mid * step)) {
                        dec_ub = mid * step;
                        lo     = mid + 1;
                    } else {
                        hi = mid - 1;
                    }
                }
                if (dec_ub == 0) {
                    dec_ub = ns;
                }
            }
        } else {
            dec_ub = dec_max;
        }
    } else {
        dec_ub = enc_ub;
    }

    const auto key = std::make_tuple(ns, cb, res_covers ? enc_cap : 0u, media, kv_d_cells, kv_d_seqs, n_rows);
    ubatch_query_cache.emplace(key, std::make_tuple(enc_ub, enc_left, dec_ub));
    if (enc_ub_out)   { *enc_ub_out   = enc_ub; }
    if (enc_left_out) { *enc_left_out = enc_left; }
    if (dec_ub_out)   { *dec_ub_out   = dec_ub; }
    return 0;
}

bool llama_context::kv_pass_growth(uint32_t n_cells, uint32_t ns, const ubatch_pass_layout * layout, int64_t & d_cells,
        int64_t & d_seqs, uint64_t & per) const {
    d_cells = 0;
    d_seqs  = 0;
    per     = 0;
    if (kv_grow_step == 0 || !memory || cparams.n_seq_max <= 1 || memory->seq_stream(0) < 0) {
        return false;
    }
    // the streams outside the batch get the caps kv_grow() sets before the reservation: the cells they use (a sequence
    // of the prompt hint that a planned pass leaves out: the cells it holds then), an empty one is unmapped with its
    // recurrent state (the idle slots just moved to the disk cache: their memory goes to the prompt). the batch maps
    // the cells of the plan for ns sequences, counted as growth only
    per = std::min<uint64_t>(cparams.n_ctx_seq, GGML_PAD((uint64_t) n_cells + kv_grow_ahead, (uint64_t) kv_grow_step));
    uint64_t cap_in = 0;
    for (uint32_t s = 0; s < cparams.n_seq_max; ++s) {
        const uint64_t cur = memory->get_seq_cap((llama_seq_id) s);
        int64_t held = -1;
        for (int32_t j = 0; layout && j < layout->n; ++j) {
            if (layout->seqs[j] == (llama_seq_id) s) {
                held = layout->cells[j];
                break;
            }
        }
        if (held < 0 && std::find(ubatch_seqs.begin(), ubatch_seqs.end(), (llama_seq_id) s) != ubatch_seqs.end()) {
            cap_in += cur;
            d_seqs += !memory->get_seq_mapped((llama_seq_id) s); // a sequence without its recurrent state maps it
            continue;
        }
        const uint64_t want = GGML_PAD(held >= 0 ? (uint64_t) held : (uint64_t) memory->get_seq_cells_end((llama_seq_id) s), 256u);
        d_cells += (int64_t) want - (int64_t) cur;
        d_seqs  += (int64_t) (want > 0) - (int64_t) memory->get_seq_mapped((llama_seq_id) s);
    }
    d_cells += (int64_t) std::max<uint64_t>(per*ns, cap_in) - (int64_t) cap_in;
    return true;
}

uint64_t llama_context::kv_mapped() const {
    if (kv_grow_step == 0 || !memory) {
        return 0;
    }
    uint64_t n = memory->get_cap();
    if (cparams.n_seq_max > 1 && memory->seq_stream(0) >= 0) {
        n = 0;
        for (uint32_t s = 0; s < cparams.n_seq_max; ++s) {
            // (the cells are multiples of 256)
            n += memory->get_seq_cap((llama_seq_id) s) + (memory->get_seq_mapped((llama_seq_id) s) ? 1 : 0);
        }
    }
    return n;
}

llama_context::ubatch_memory llama_context::ubatch_memory_read(bool include_moe_hot) {
    ubatch_memory res;
    // the memory the compute buffers may take on each device: what is free, plus the buffers of this scheduler
    // (replaced by the reservation), minus the margin and the memory reserved for others
    std::vector<int64_t> & budget = res.free;
    budget.assign(backend_ptrs.size(), INT64_MAX);
    for (size_t i = 0; i < backend_ptrs.size(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_get_device(backend_ptrs[i]);
        const auto type = ggml_backend_dev_type(dev);
        if (type != GGML_BACKEND_DEVICE_TYPE_GPU && type != GGML_BACKEND_DEVICE_TYPE_IGPU) {
            continue;
        }
        size_t free = 0, total = 0;
        ggml_backend_dev_memory(dev, &free, &total);
        const auto it = ubatch_dev_reserve.find(dev);
        const int64_t sched_bytes = sched ? (int64_t) ggml_backend_sched_get_buffer_size(sched.get(), backend_ptrs[i]) : 0;
        // the own tier counts at any LLAMA_MOE_HOT_PREFILL (a released one leaves its bytes free), a kv follower
        // counts the shrinkable tier of its lead
        llama_context * hc = include_moe_hot || ubatch_hot_free ? (moe_hot ? this : hot_ctx()) : nullptr;
        const int64_t hot_bytes   = hc ? (int64_t) hc->moe_hot->device_bytes(dev) : 0;
        budget[i] = (int64_t) free + sched_bytes + hot_bytes -
            (int64_t) ubatch_margin - (int64_t) (it != ubatch_dev_reserve.end() ? it->second : 0);
    }
    if (kv_grow_step > 0 && memory) {
        memory->get_cell_bytes(res.cell_bytes);
        for (const auto * follower : kv_followers) {
            follower->memory->get_cell_bytes(res.cell_bytes);
        }
        memory->get_seq_bytes(res.seq_bytes);
        res.kv_mapped = kv_mapped();
    }
    return res;
}

std::vector<int64_t> llama_context::ubatch_budget(uint32_t n_cells, uint32_t n_seqs_override, bool include_moe_hot,
        const ubatch_pass_layout * layout, const ubatch_memory * mem) {
    ubatch_memory now;
    if (!mem) {
        now = ubatch_memory_read(include_moe_hot);
        mem = &now;
    }
    std::vector<int64_t> budget = mem->free;

    if (kv_grow_step > 0 && memory) {
        const uint64_t cap = memory->get_cap();
        std::map<ggml_backend_buffer_type_t, int64_t> kv;
        uint64_t plan_cells = 0; // the cells per stream mapped for the batch
        int64_t d_cells = 0;
        int64_t d_seqs  = 0;
        if (kv_pass_growth(n_cells, n_seqs_override > 0 ? n_seqs_override : n_seqs_reserve(), layout, d_cells, d_seqs, plan_cells)) {
            for (const auto & [buft, n] : mem->cell_bytes) {
                kv[buft] += d_cells*(int64_t) n;
            }
            for (const auto & [buft, n] : mem->seq_bytes) {
                kv[buft] += d_seqs*(int64_t) n;
            }
        } else {
            const uint64_t need = std::min<uint64_t>(cparams.n_ctx_seq, GGML_PAD((uint64_t) n_cells + kv_grow_ahead, (uint64_t) kv_grow_step));
            kv = kv_bytes(cap, need);
            plan_cells = need;
        }
        for (size_t i = 0; i < backend_ptrs.size(); ++i) {
            const auto it = kv.find(ggml_backend_dev_buffer_type(ggml_backend_get_device(backend_ptrs[i])));
            if (it != kv.end() && it->second != 0 && budget[i] != INT64_MAX) {
                // with the chunks that the tensors start and end in
                budget[i] -= it->second + 32*1024*1024;
            }
        }
        // a follower's graphs attend to all its mapped cells (the MTP draft of GLM: +16.6 MiB per 8192 cells), it
        // reserves them again once the cells are mapped: its growth over what it holds now
        for (auto * follower : kv_followers) {
            if (follower->sched_res_cap == 0 || plan_cells <= follower->sched_res_cap || !follower->sched) {
                continue;
            }
            std::vector<size_t> held;
            for (auto * b : follower->backend_ptrs) {
                held.push_back(ggml_backend_sched_get_buffer_size(follower->sched.get(), b));
            }
            const std::vector<size_t> & ws = follower->follower_workspace((uint32_t) plan_cells);
            for (size_t j = 0; j < follower->backend_ptrs.size() && j < ws.size(); ++j) {
                ggml_backend_dev_t dev = ggml_backend_get_device(follower->backend_ptrs[j]);
                for (size_t i = 0; i < backend_ptrs.size(); ++i) {
                    if (ggml_backend_get_device(backend_ptrs[i]) == dev && budget[i] != INT64_MAX && ws[j] > held[j]) {
                        budget[i] -= (int64_t) (ws[j] - held[j]);
                    }
                }
            }
        }
    }
    return budget;
}

uint32_t llama_context::ubatch_fit(uint32_t n_seqs, uint32_t n_cells, uint32_t n_max, int & n_tries, uint32_t n_seqs_budget, bool include_moe_hot,
        const ubatch_pass_layout * layout, ubatch_sizes_map * sizes_cache, uint32_t n_rows, bool * rows_fit, const ubatch_memory * mem, uint32_t n_cells_kv) {
    llama_memory_reserve_scope scope(n_cells >= cparams.n_ctx ? 0 : n_cells);
    // (the memory context of the measurements: made for the first size not measured yet)
    llama_memory_context_ptr mctx;
    if (!sizes_cache) {
        mctx = memory->init_full();
        if (!mctx) {
            return 0;
        }
    }
    const std::vector<int64_t> budget = ubatch_budget(n_cells_kv > 0 ? n_cells_kv : n_cells, n_seqs_budget, include_moe_hot, layout, mem);
    std::vector<size_t> sizes;
    bool no_mctx = false;
    auto fits = [&](uint32_t n_ubatch) {
        const auto key = std::make_tuple(n_seqs, n_cells, n_ubatch);
        const std::vector<size_t> * known = nullptr;
        if (sizes_cache) {
            const auto it = sizes_cache->find(key);
            known = it != sizes_cache->end() ? &it->second : nullptr;
        }
        if (known) {
            sizes = *known;
        } else {
            if (!mctx) {
                mctx = memory->init_full();
                if (!mctx) {
                    no_mctx = true;
                    return false;
                }
            }
            n_tries++;
            ubatch_sizes(mctx.get(), n_seqs, n_ubatch, sizes);
            if (sizes_cache) {
                sizes_cache->emplace(key, sizes);
            }
        }
        for (size_t i = 0; i < sizes.size(); ++i) {
            if ((int64_t) sizes[i] > budget[i]) {
                return false;
            }
        }
        return true;
    };
    const uint32_t ns   = std::max<uint32_t>(1u, n_seqs);
    const uint32_t step = GGML_PAD(256u, ns);
    const uint32_t cap  = std::max(ns, (std::min(n_max, ubatch_max) / ns) * ns);
    if (fits(cap)) {
        if (rows_fit) {
            *rows_fit = n_rows <= cap;
        }
        return cap;
    }
    uint32_t lo = 1;
    uint32_t hi = cap > step ? (cap - 1)/step : 0;
    uint32_t res = 0;
    while (lo <= hi) {
        const uint32_t mid = (lo + hi)/2;
        if (fits(mid*step)) {
            res = mid*step;
            lo  = mid + 1;
        } else {
            hi  = mid - 1;
        }
    }
    if (res == 0 && fits(ns)) {
        res = ns;
    }
    // the rows: up to res they fit, from the next step on (or the cap) not, between them measured
    if (rows_fit) {
        const uint32_t next = std::min(cap, res < step ? step : res + step);
        *rows_fit = n_rows <= res || (n_rows < next && fits(n_rows));
    }
    if (no_mctx) {
        if (rows_fit) {
            *rows_fit = false;
        }
        return 0;
    }
    return res;
}

uint32_t llama_context::ubatch_extend(uint32_t n_seqs, uint32_t n_ubatch, uint32_t from, uint32_t end) {
    const uint32_t step  = 4096;
    const uint32_t n_ctx = cparams.n_ctx;
    // 0 = the full context
    const uint32_t lo_c = from == 0 ? n_ctx : from;
    const uint32_t hi_c = end  == 0 ? n_ctx : end;
    if (lo_c >= hi_c) {
        return from;
    }
    const int64_t t_start_us = ggml_time_us();

    std::vector<size_t> sizes;
    int n_tries = 0;
    auto cells_of = [&](uint32_t k) { return std::min(hi_c, lo_c + k*step); };
    auto fits = [&](uint32_t n_cells) {
        n_tries++;
        const std::vector<int64_t> budget = ubatch_budget(n_cells);
        llama_memory_reserve_scope scope(n_cells >= n_ctx ? 0 : n_cells);
        const auto mctx = memory->init_full();
        if (!mctx) {
            return false;
        }
        ubatch_sizes(mctx.get(), n_seqs, n_ubatch, sizes);
        for (size_t i = 0; i < sizes.size(); ++i) {
            if ((int64_t) sizes[i] > budget[i]) {
                return false;
            }
        }
        return true;
    };

    // the largest k whose cells fit, k = 0 (the cells of the batch) fits by the selection
    uint32_t lo = 0;
    uint32_t hi = (hi_c - lo_c + step - 1)/step;
    if (fits(cells_of(hi))) {
        lo = hi;
    } else {
        hi--;
        while (lo < hi) {
            const uint32_t mid = lo + (hi - lo + 1)/2;
            if (fits(cells_of(mid))) {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
    }
    const uint32_t res = cells_of(lo);
    if (lo > 0) {
        LLAMA_LOG_DEBUG("%s: ubatch_auto: n_ubatch = %u reserved up to %u cells (the prompt ends at %u), %d graphs in %.0f ms\n",
                __func__, n_ubatch, res, hi_c, n_tries, (ggml_time_us() - t_start_us)/1000.0);
    }
    return res >= n_ctx ? 0 : res;
}

uint32_t llama_context::ubatch_select(const llama_memory_context_i * mctx, uint32_t n_seqs, uint32_t n_min, uint32_t n_max) {
    const int64_t t_start_us = ggml_time_us();

    const uint32_t n_cells_kv = (model.arch == LLM_ARCH_GLM_LOOP && ubatch_need_kv > 0)
        ? ubatch_need_kv
        : (ubatch_need > 0 ? ubatch_need : cparams.n_ctx_seq);
    const std::vector<int64_t> budget = ubatch_budget(n_cells_kv);

    std::vector<size_t> sizes;
    int n_tries = 0;
    auto fits = [&](uint32_t n_ubatch) {
        n_tries++;
        ubatch_sizes(mctx, n_seqs, n_ubatch, sizes);
        for (size_t i = 0; i < sizes.size(); ++i) {
            if ((int64_t) sizes[i] > budget[i]) {
                return false;
            }
        }
        return true;
    };

    // the maximum (aligned down to n_seqs), else the ubatch that ubatch_query() reports for these cells. that one can be
    // above the maximum: the allocator can pack the buffers of a larger ubatch into less memory
    const uint32_t ns = std::max<uint32_t>(1u, n_seqs);
    n_max = std::max(ns, (n_max / ns) * ns);
    n_min = std::min(n_max, std::max(ns, GGML_PAD(n_min, ns)));

    uint32_t res = n_max;
    if (!fits(n_max)) {
        res = ubatch_fit(n_seqs, ubatch_need > 0 ? ubatch_need : cparams.n_ctx, std::min(ubatch_max, cparams.n_ctx), n_tries,
                0, false, nullptr, nullptr, 0, nullptr, nullptr, n_cells_kv);
        if (res < n_min) {
            res = n_min;
            if (!fits(n_min)) {
                LLAMA_LOG_WARN("%s: ubatch_auto: even n_ubatch = %u does not fit in the free device memory, trying it anyway\n", __func__, n_min);
            }
        }
    }

    std::string mem;
    ubatch_sizes(mctx, n_seqs, res, sizes);
    for (size_t i = 0; i < backend_ptrs.size(); ++i) {
        if (budget[i] != INT64_MAX) {
            mem += format(" %s %.0f/%.0f MiB", ggml_backend_name(backend_ptrs[i]), sizes[i]/1048576.0, budget[i]/1048576.0);
        }
    }
    llama_log_internal(ubatch_startup ? GGML_LOG_LEVEL_INFO : GGML_LOG_LEVEL_DEBUG,
            "%s: ubatch_auto: n_ubatch = %u for %s cells (compute/budget:%s), %d graphs in %.0f ms\n", __func__,
            res, ubatch_need > 0 ? std::to_string(ubatch_need).c_str() : "all", mem.c_str(), n_tries + 1,
            (ggml_time_us() - t_start_us)/1000.0);

    return res;
}

llm_graph_params llama_context::graph_params(
                        llm_graph_result * res,
                      const llama_ubatch & ubatch,
            const llama_memory_context_i * mctx,
                          llm_graph_type   gtype) const {
    return {
        /*.model       =*/ &model,
        /*.cparams     =*/ cparams,
        /*.ubatch      =*/ ubatch,
        /*.gtype       =*/ gtype,
        /*.sched       =*/ sched.get(),
        /*.backend_cpu =*/ backend_cpu,
        /*.cvec        =*/ cvec.get(),
        /*.loras       =*/ loras.get(),
        /*.mctx        =*/ mctx,
        /*.cross       =*/ &cross,
        /*.moe_cache   =*/ moe_cache.get(),
        /*.moe_stream  =*/ moe_stream.get(),
        // a prompt that keeps the tier computes its complete layers from it, except while its ubatch is selected (as
        // if the tier were released)
        /*.moe_hot     =*/ moe_hot_graph || (moe_hot && !ubatch_hot_free) ? moe_hot.get() : nullptr,
        /*.moe_hot_prompt =*/ !moe_hot_graph,
        /*.layer_inp_dev =*/ layer_inp_dev,
        /*.layer_inp_src =*/ supports_embd_row() ? cparams.ctx_other->get_layer_inp_dev() : nullptr,
        /*.h_nextn_dev   =*/ cparams.embeddings_nextn_dev ? h_nextn_dev : nullptr,
        /*.h_nextn_src   =*/ supports_state_row() ? cparams.ctx_state_src->get_h_nextn_dev() : nullptr,
        /*.w_scales    =*/ &model.w_scales,
        /*.samplers    =*/ sampling.samplers,
        /*.n_outputs   =*/ n_outputs,
        /*.cb          =*/ graph_get_cb(),
        /*.res         =*/ res,
    };
}

void llama_context::sched_graph_realloc(ggml_backend_sched_t sched, ggml_cgraph * gf, bool backend_ids_changed, bool graph_size_changed, void * user_data) {
    // reallocating after the backend assignments changed is expected, trace only the unexpected ones
    if (backend_ids_changed) {
        return;
    }

    auto * lctx = static_cast<llama_context *>(user_data);

    if (graph_size_changed) {
        lctx->n_reallocs_diff++;
    } else {
        lctx->n_reallocs_same++;
    }

    // the allocator then holds the sizes of this graph, so a context whose graphs grow with the cells reallocates again
    // with them (the MTP draft: about every 128 tokens of a prompt). at info only the powers of two
    const int32_t n = lctx->n_reallocs_same + lctx->n_reallocs_diff;
    const ggml_log_level lvl = (n & (n - 1)) == 0 ? GGML_LOG_LEVEL_INFO : GGML_LOG_LEVEL_DEBUG;
    llama_log_internal(lvl, "%s: graph reallocation: nodes = %d (changed = %d), splits = %d, n_same = %d, n_diff = %d\n",
            __func__, ggml_graph_n_nodes(gf), graph_size_changed, ggml_backend_sched_get_n_splits(sched),
            lctx->n_reallocs_same, lctx->n_reallocs_diff);
}

ggml_status llama_context::graph_compute(
            ggml_cgraph * gf,
                   bool   batched) {
    int n_threads        = batched ? cparams.n_threads_batch : cparams.n_threads;
    ggml_threadpool_t tp = batched ? threadpool_batch        : threadpool;

    decltype(ggml_threadpool_pause) * pause_fn = nullptr;

    if (backend_cpu != nullptr) {
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_cpu));
        auto * set_threadpool_fn = (decltype(ggml_backend_cpu_set_threadpool) *) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_set_threadpool");
        if (set_threadpool_fn) {
            set_threadpool_fn(backend_cpu, tp);
        }
        pause_fn = (decltype(ggml_threadpool_pause) *) ggml_backend_reg_get_proc_address(reg, "ggml_threadpool_pause");
    }

    // set the number of threads for all the backends
    for (const auto & set_n_threads_fn : set_n_threads_fns) {
        set_n_threads_fn.second(set_n_threads_fn.first, n_threads);
    }

    copy_experts.reset();

    auto status = ggml_backend_sched_graph_compute_async(sched.get(), gf);
    if (status == GGML_STATUS_ABORTED) {
        LLAMA_LOG_INFO("%s: ggml_backend_sched_graph_compute_async aborted\n", __func__);
    } else if (status != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: ggml_backend_sched_graph_compute_async failed with error %d\n", __func__, status);
    }

    // stop polling while the other backends wrap up
    if (tp != nullptr && pause_fn != nullptr && ggml_backend_sched_get_n_splits(sched.get()) > 1) {
        pause_fn(tp);
    }

    // fprintf(stderr, "splits: %d\n", ggml_backend_sched_get_n_splits(sched));

    return status;
}

bool llama_context::sched_copy_experts(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph, void * user_data) {
    auto * lctx = static_cast<llama_context *>(user_data);

    // the slot maps of the MoE cache
    if (lctx->moe_cache && lctx->moe_cache->copy(backend, src, dst, graph)) {
        return true;
    }

    auto & st = lctx->copy_experts;

    // the experts streamed from disk are always copied by the stream, all of them if the ids are not known
    llama_moe_stream * stream = lctx->moe_stream && lctx->moe_stream->is_streamed(src) ? lctx->moe_stream.get() : nullptr;

    // the ids must be computed before the split starts, so only the first node of the split is considered. for the
    // MoE stream, also a later MUL_MAT_ID of the weight whose ids are not computed in the split: an op on another
    // backend between the router and the experts (the prefill forecast) can start the split with other nodes, such
    // as the Hadamard rotation of the input of the experts
    const int n_split_nodes = ggml_graph_n_nodes(graph);
    const ggml_tensor * node = n_split_nodes > 0 ? ggml_graph_node(graph, 0) : nullptr;
    if (stream && node && (node->op != GGML_OP_MUL_MAT_ID || node->src[0] != dst)) {
        node = nullptr;
        for (int i = 1; i < n_split_nodes; i++) {
            const ggml_tensor * n = ggml_graph_node(graph, i);
            if (n->op != GGML_OP_MUL_MAT_ID || n->src[0] != dst) {
                continue;
            }
            const ggml_tensor * ids  = n->src[2];
            const ggml_tensor * base = ids->view_src ? ids->view_src : ids;
            bool inside = false;
            for (int j = 0; j < i && !inside; j++) {
                const ggml_tensor * m = ggml_graph_node(graph, j);
                inside = m == ids || m == base;
            }
            node = inside ? nullptr : n;
            break;
        }
    }
    if (!node || node->op != GGML_OP_MUL_MAT_ID || node->src[0] != dst) {
        if (stream) {
            stream->copy(backend, src, dst, nullptr);
            return true;
        }
        return false;
    }

    // with n_copies > 1, the scheduler shares one device copy across splits, so later passes would miss experts
    if (ggml_backend_sched_get_n_copies(lctx->sched.get()) > 1) {
        return false;
    }

    const ggml_tensor * ids = node->src[2];
    if (ggml_nelements(ids) == 0) {
        return true;
    }

    const int64_t n_expert    = src->ne[2];
    const size_t  expert_size = src->nb[2];

    if (ids != st.ids || (int64_t) st.used.size() != n_expert) {
        st.ids_data.resize(ggml_nbytes(ids)/sizeof(int32_t));
        ggml_backend_tensor_get_async(backend, ids, st.ids_data.data(), 0, ggml_nbytes(ids));
        ggml_backend_synchronize(backend);

        st.used.assign(n_expert, false);
        st.counts.assign(n_expert, 0);
        for (int64_t i1 = 0; i1 < ids->ne[1]; i1++) {
            for (int64_t i0 = 0; i0 < ids->ne[0]; i0++) {
                const int32_t id = st.ids_data[i1*ids->nb[1]/sizeof(int32_t) + i0*ids->nb[0]/sizeof(int32_t)];
                GGML_ASSERT(id >= 0 && id < n_expert);
                st.used[id] = true;
                st.counts[id]++;
            }
        }

        st.ids = ids;
    }

    if (stream) {
        stream->copy(backend, src, dst, &st.counts);
        return true;
    }

    // group consecutive experts and copy them together
    for (int64_t first = 0; first < n_expert; ) {
        if (!st.used[first]) {
            first++;
            continue;
        }
        int64_t last = first;
        while (last + 1 < n_expert && st.used[last + 1]) {
            last++;
        }

        // the experts in the MoE cache are copied from device memory, the others are uploaded
        int64_t next = first;
        for (int64_t e = first; e <= last && lctx->moe_cache; ) {
            const int64_t n = lctx->moe_cache->copy_experts(backend, src, dst, e, last);
            if (n == 0) {
                e++;
                continue;
            }
            if (next < e && !lctx->moe_cache->upload_experts(src, dst, next*expert_size, (e - next)*expert_size)) {
                ggml_backend_tensor_set_async(backend, dst, (const uint8_t *) src->data + next*expert_size, next*expert_size, (e - next)*expert_size);
            }
            e   += n;
            next = e;
        }

        // copy a bit extra to ensure there are no NaNs in the padding of the last expert, this is necessary for MMQ in the CUDA backend
        const size_t offset  = next*expert_size;
        const size_t padding = last < n_expert - 1 ? std::min<size_t>(expert_size, 512) : 0;
        const size_t size    = (last + 1 - next)*expert_size + padding;
        if (size > 0 && !(lctx->moe_cache && lctx->moe_cache->upload_experts(src, dst, offset, size))) {
            ggml_backend_tensor_set_async(backend, dst, (const uint8_t *) src->data + offset, offset, size);
        }

        first = last + 1;
    }

    if (lctx->moe_cache) {
        lctx->moe_cache->flush_uploads(backend);
    }

    return true;
}

llm_graph_cb llama_context::graph_get_cb() const {
    return [&](const llama_ubatch & ubatch, ggml_tensor * cur, const char * name, int il) {
        if (il >= 0) {
            ggml_format_name(cur, "%s-%d", name, il);
        } else {
            ggml_set_name(cur, name);
        }

        // - norm may be automatically assigned to the backend of the previous layer, increasing data transfer between backends
        // - force the last op of the layer on the specified backend to avoid running it on the backend of the next layer due to scheduling
        // FIXME: fix in ggml_backend_sched
        const bool full_offload = model.n_gpu_layers() > llama_model_n_layer_offload(&model);
        if (ubatch.n_tokens < 32 || full_offload) {
            if (il != -1 && (strcmp(name, "norm") == 0 || strcmp(name, "l_last") == 0)) {
                const auto & dev_layer = model.dev_layer(il);
                for (const auto & backend : backends) {
                    if (ggml_backend_get_device(backend.get()) == dev_layer) {
                        if (ggml_backend_supports_op(backend.get(), cur)) {
                            ggml_backend_sched_set_tensor_backend(sched.get(), cur, backend.get());
                        }
                    }
                }
            }
        }
    };
}

//
// state save/load
//

class llama_io_write_layout : public llama_io_write_i {
public:
    bool layout_only() const override { return true; }

    void write(const void * src, size_t size) override {
        const auto * bytes = static_cast<const uint8_t *>(src);
        for (size_t i = 0; i < size; ++i) {
            hash ^= bytes[i];
            hash *= 1099511628211ULL;
        }
        size_written += size;
    }

    void write_tensor(ggml_tensor *, size_t, size_t) override {}

    size_t n_bytes() override { return size_written; }

    uint64_t hash = 14695981039346656037ULL; // FNV-1a
    size_t size_written = 0;
};

uint64_t llama_state_seq_compat_id(const llama_context * ctx) {
    const auto & model   = ctx->get_model();
    const auto & cparams = ctx->get_cparams();

    llama_io_write_layout io;
    const auto add = [&io](const auto & value) {
        io.write(&value, sizeof(value));
    };

    add((uint32_t) LLAMA_STATE_SEQ_VERSION);
    add(model.arch);
    add(cparams.ctx_type);
    add(cparams.n_rs_seq);
    add(cparams.causal_attn);
    add(cparams.rope_freq_base);
    add(cparams.rope_freq_scale);

    for (uint32_t il = 0; il < model.layers.size(); ++il) {
        if (!model.hparams.has_rope(il)) {
            continue;
        }
        const auto rp = model.get_rope_params(cparams, il);
        add(il);
        add(rp.n_rot);
        add(rp.n_offs);
        add(rp.type);
        add(rp.n_ctx_orig);
        add(rp.freq_base);
        add(rp.freq_scale);
        add(rp.ext_factor);
        add(rp.attn_factor);
        add(rp.beta_fast);
        add(rp.beta_slow);
        io.write_string(rp.factors ? ggml_get_name(rp.factors) : "");
    }

    if (const auto * memory = ctx->get_memory()) {
        memory->state_write(io, 0);
    }
    return io.hash;
}

class llama_io_write_dummy : public llama_io_write_i {
public:
    llama_io_write_dummy(bool skip_tensors) : skip_tensors(skip_tensors) {}

    void write(const void * /* src */, size_t size) override {
        size_written += size;
    }

    void write_tensor(ggml_tensor * /* tensor */, size_t /* offset */, size_t size) override {
        if (skip_tensors) {
            return;
        }

        size_written += size;
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    const bool skip_tensors;

    size_t size_written = 0;
};

class llama_io_write_host : public llama_io_write_i {
public:
    llama_io_write_host(
            uint8_t * p, size_t len) : ptr(p), base_ptr(p), buf_size(len) {}

    ~llama_io_write_host() {
        if (winfos.empty()) {
            return;
        }

        std::vector<ggml_tensor *> tensors;
        std::vector<size_t> offsets;
        std::vector<size_t> sizes;
        std::vector<size_t> data_offsets;
        tensors.reserve(winfos.size());
        offsets.reserve(winfos.size());
        sizes.reserve(winfos.size());
        data_offsets.reserve(winfos.size());

        for (const auto & winfo : winfos) {
            tensors.push_back(winfo.tensor);
            offsets.push_back(winfo.offset);
            sizes.push_back(winfo.size);
            data_offsets.push_back(winfo.data_offset);
        }

        std::vector<const ggml_tensor *> const_tensors(tensors.begin(), tensors.end());
        ggml_backend_tensor_get_n(const_tensors.data(), base_ptr, offsets.data(), sizes.data(), data_offsets.data(), winfos.size());
    }

    void write(const void * src, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(ptr, src, size);
        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }

        // save the write for later during destruction
        winfos.push_back({tensor, (size_t) (ptr - base_ptr), size, offset});

        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    uint8_t * ptr;
    uint8_t * base_ptr;
    size_t buf_size = 0;
    size_t size_written = 0;

    struct write_info {
        ggml_tensor * tensor;
        size_t data_offset;
        size_t size;
        size_t offset;
    };
    std::vector<write_info> winfos;
};

class llama_io_read_host : public llama_io_read_i {
public:
    llama_io_read_host(const uint8_t * p, size_t len) : ptr(p), base_ptr(p), buf_size(len) {}

    ~llama_io_read_host() {
        if (rinfos.empty()) {
            return;
        }

        std::vector<ggml_tensor *> tensors;
        std::vector<size_t> offsets;
        std::vector<size_t> sizes;
        std::vector<size_t> data_offsets;
        tensors.reserve(rinfos.size());
        offsets.reserve(rinfos.size());
        sizes.reserve(rinfos.size());
        data_offsets.reserve(rinfos.size());

        for (const auto & rinfo : rinfos) {
            tensors.push_back(rinfo.tensor);
            offsets.push_back(rinfo.offset);
            sizes.push_back(rinfo.size);
            data_offsets.push_back(rinfo.data_offset);
        }

        ggml_backend_tensor_set_n(tensors.data(), base_ptr, offsets.data(), sizes.data(), data_offsets.data(), rinfos.size());
    }

    void read(void * dst, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(dst, ptr, size);
        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }

        // save for later during destruction
        rinfos.push_back({tensor, (size_t) (ptr - base_ptr), size, offset});

        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void discard() override {
        rinfos.clear();
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    const uint8_t * ptr;
    const uint8_t * base_ptr;
    size_t buf_size = 0;
    size_t size_read = 0;

    struct read_info {
        ggml_tensor * tensor;
        size_t data_offset;
        size_t size;
        size_t offset;
    };
    std::vector<read_info> rinfos;
};

class llama_io_write_file : public llama_io_write_i {
public:
    llama_io_write_file(llama_file * f) : file(f) {}

    void write(const void * src, size_t size) override {
        file->write_raw(src, size);
        size_written += size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        temp_buffer.resize(size);
        ggml_backend_tensor_get(tensor, temp_buffer.data(), offset, size);
        write(temp_buffer.data(), temp_buffer.size());
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    llama_file * file;
    size_t size_written = 0;
    std::vector<uint8_t> temp_buffer;
};

class llama_io_read_file : public llama_io_read_i {
public:
    llama_io_read_file(llama_file * f) : file(f) {}

    void read(void * dst, size_t size) override {
        file->read_raw(dst, size);
        size_read += size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        temp_buffer.resize(size);
        read(temp_buffer.data(), size);
        ggml_backend_tensor_set(tensor, temp_buffer.data(), offset, size);
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    llama_file * file;
    size_t size_read = 0;
    std::vector<uint8_t> temp_buffer;
};

class llama_io_write_device : public llama_io_write_i {
public:
    llama_io_write_device(uint8_t * p, size_t len, llama_memory_buffers & mbufs) : ptr(p), buf_size(len), mbufs(mbufs)  {
    }

    ~llama_io_write_device() {
        llama_memory_buffers mbufs_new;

        for (const auto & winfo : winfos) {
            auto * buft = ggml_backend_buffer_get_type(winfo.tensor->buffer);

            mbufs_new[buft].n_tensors++;
            mbufs_new[buft].total_size += winfo.size;
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            ggml_init_params params = {
                /*.mem_size   =*/ 2*mbuf.n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            mbuf.ctx.reset(ggml_init(params));

            mbuf.org.reserve(mbuf.n_tensors);
            mbuf.cpy.reserve(mbuf.n_tensors);
        }

        for (const auto & winfo : winfos) {
            auto * buft = ggml_backend_buffer_get_type(winfo.tensor->buffer);

            GGML_ASSERT(winfo.size % ggml_type_size(winfo.tensor->type) == 0);
            const int64_t n = winfo.size/ggml_type_size(winfo.tensor->type)*ggml_blck_size(winfo.tensor->type);

            auto & mbuf = mbufs_new[buft];

            mbuf.org.push_back(ggml_view_1d      (mbuf.ctx.get(), winfo.tensor, n, winfo.offset));
            mbuf.cpy.push_back(ggml_new_tensor_1d(mbuf.ctx.get(), winfo.tensor->type, n));
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            auto & mbuf_cur = mbufs[buft];

            bool need_alloc = false;

            need_alloc = need_alloc || (!mbuf_cur.buf);
            need_alloc = need_alloc || (mbuf_cur.org.size() != mbuf.org.size());
            need_alloc = need_alloc || (mbuf_cur.total_size != mbuf.total_size);

            if (!need_alloc) {
                for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                    auto * org0 = mbuf_cur.org[i];
                    auto * org1 = mbuf.org[i];

                    if (!ggml_are_same_shape(org0, org1)) {
                        need_alloc = true;
                        break;
                    }

                    if (org0->view_src != org1->view_src || org0->view_offs != org1->view_offs) {
                        need_alloc = true;
                        break;
                    }
                }
            }

            if (need_alloc) {
                if (!mbuf_cur.buf || mbuf_cur.total_size != mbuf.total_size) {
                    mbuf_cur = std::move(mbuf);

                    mbuf_cur.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(mbuf_cur.ctx.get(), buft));

                    LLAMA_LOG_INFO("%s: allocated '%s' buffer %.3f MiB\n", __func__, ggml_backend_buft_name(buft), mbuf.total_size/1024.0/1024.0);
                } else {
                    //LLAMA_LOG_INFO("%s: reallocating tensors in '%s' buffer %.3f MiB\n", __func__, ggml_backend_buft_name(buft), mbuf.total_size/1024.0/1024.0);

                    // save the old buffer and allocate the new tensors in it
                    auto buf = std::move(mbuf_cur.buf);

                    mbuf_cur = std::move(mbuf);

                    ggml_tallocr talloc = ggml_tallocr_new(buf.get());

                    for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                        ggml_backend_view_init(mbuf_cur.org[i]);
                        ggml_tallocr_alloc(&talloc, mbuf_cur.cpy[i]);
                    }

                    mbuf_cur.buf = std::move(buf);
                }
            }

            std::vector<const ggml_tensor *> srcs(mbuf_cur.org.begin(), mbuf_cur.org.end());
            std::vector<ggml_tensor *> dsts(mbuf_cur.cpy.begin(), mbuf_cur.cpy.end());
            ggml_backend_tensor_copy_n(srcs.data(), dsts.data(), mbuf_cur.org.size());
        }
    }

    void write(const void * src, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(ptr, src, size);
        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        // save the write for later during destruction
        winfos.push_back({tensor, ptr, size, offset});
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_written = 0;

    struct write_info {
        ggml_tensor * tensor;
        uint8_t * ptr;
        size_t size;
        size_t offset;
    };
    std::vector<write_info> winfos;

    llama_memory_buffers & mbufs;
};

class llama_io_read_device : public llama_io_read_i {
public:
    llama_io_read_device(const uint8_t * p, size_t len, const llama_memory_buffers & mbufs) : ptr(p), buf_size(len), mbufs(mbufs) {
    }

    ~llama_io_read_device() {
        llama_memory_buffers mbufs_new;

        for (const auto & rinfo : rinfos) {
            auto * buft = ggml_backend_buffer_get_type(rinfo.tensor->buffer);

            mbufs_new[buft].n_tensors++;
            mbufs_new[buft].total_size += rinfo.size;
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            ggml_init_params params = {
                /*.mem_size   =*/ mbuf.n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            mbuf.ctx.reset(ggml_init(params));

            mbuf.org.reserve(mbuf.n_tensors);
        }

        for (const auto & rinfo : rinfos) {
            auto * buft = ggml_backend_buffer_get_type(rinfo.tensor->buffer);

            GGML_ASSERT(rinfo.size % ggml_type_size(rinfo.tensor->type) == 0);
            const int64_t n = rinfo.size/ggml_type_size(rinfo.tensor->type)*ggml_blck_size(rinfo.tensor->type);

            auto & mbuf = mbufs_new[buft];

            mbuf.org.push_back(ggml_view_1d(mbuf.ctx.get(), rinfo.tensor, n, rinfo.offset));

            ggml_backend_view_init(mbuf.org.back());
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            const auto & mbuf_cur = mbufs.at(buft);

            if (!mbuf_cur.buf || mbuf_cur.total_size != mbuf.total_size) {
                GGML_ABORT("%s: memory buffer mismatch\n", __func__);
            }

            if (mbuf_cur.n_tensors == mbuf.n_tensors) {
                // an equal tensor count does not imply the same chunking, e.g. save ranges [2,1] vs restore runs [1,2]
                bool same_chunking = true;
                for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                    if (ggml_nbytes(mbuf_cur.cpy[i]) != ggml_nbytes(mbuf.org[i])) {
                        same_chunking = false;
                        break;
                    }
                }

                if (same_chunking) {
                    // same chunking: copy 1:1 by index
                    std::vector<const ggml_tensor *> srcs(mbuf_cur.cpy.begin(), mbuf_cur.cpy.end());
                    std::vector<ggml_tensor *> dsts(mbuf.org.begin(), mbuf.org.end());
                    ggml_backend_tensor_copy_n(srcs.data(), dsts.data(), mbuf_cur.cpy.size());
                    continue;
                }
            }

            // different chunking: copy the write-side data (mbuf_cur.cpy) into the read-side targets (mbuf.org)
            // with a byte cursor. Write and read enumerate the same logical data in the same order but may chunk
            // it differently (even with an equal number of tensors), so copy across tensor boundaries rather than
            // 1:1 by index.
            const size_t total = mbuf_cur.total_size;

            ggml_init_params params_scratch = {
                /*.mem_size   =*/ 2*(mbuf_cur.cpy.size() + mbuf.org.size())*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };
            ggml_context * ctx_scratch = ggml_init(params_scratch);

            size_t src_pos  = 0;
            size_t dst_pos  = 0;
            size_t src_j    = 0;
            size_t dst_i    = 0;
            size_t src_base = 0;
            size_t dst_base = 0;

            std::vector<const ggml_tensor *> chunk_srcs;
            std::vector<ggml_tensor *> chunk_dsts;
            chunk_srcs.reserve(mbuf_cur.cpy.size() + mbuf.org.size());
            chunk_dsts.reserve(mbuf_cur.cpy.size() + mbuf.org.size());

            while (src_pos < total) {
                const auto & src_t = mbuf_cur.cpy[src_j];
                const auto & dst_t = mbuf.org[dst_i];

                const size_t src_size = ggml_nbytes(src_t);
                const size_t dst_size = ggml_nbytes(dst_t);

                const size_t src_off  = src_pos - src_base;
                const size_t dst_off  = dst_pos - dst_base;

                const size_t n_copy = std::min(src_size - src_off, dst_size - dst_off);

                GGML_ASSERT(n_copy % ggml_type_size(src_t->type) == 0);
                const int64_t n_el = n_copy / ggml_type_size(src_t->type) * ggml_blck_size(src_t->type);

                auto * src_v = ggml_view_1d(ctx_scratch, src_t, n_el, src_off);
                ggml_backend_view_init(src_v);
                auto * dst_v = ggml_view_1d(ctx_scratch, dst_t, n_el, dst_off);
                ggml_backend_view_init(dst_v);

                chunk_srcs.push_back(src_v);
                chunk_dsts.push_back(dst_v);

                src_pos += n_copy;
                dst_pos += n_copy;

                if (src_pos - src_base == src_size) {
                    src_base = src_pos;
                    ++src_j;
                }
                if (dst_pos - dst_base == dst_size) {
                    dst_base = dst_pos;
                    ++dst_i;
                }
            }

            GGML_ASSERT(src_pos == total && dst_pos == total);
            // any tensors left unvisited hold no data
            for (size_t i = src_j; i < mbuf_cur.cpy.size(); ++i) {
                GGML_ASSERT(ggml_nbytes(mbuf_cur.cpy[i]) == 0);
            }
            for (size_t i = dst_i; i < mbuf.org.size(); ++i) {
                GGML_ASSERT(ggml_nbytes(mbuf.org[i]) == 0);
            }

            ggml_backend_tensor_copy_n(chunk_srcs.data(), chunk_dsts.data(), chunk_srcs.size());

            ggml_free(ctx_scratch);
        }

        GGML_ASSERT(buf_size == 0);
    }

    void read(void * dst, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(dst, ptr, size);
        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        // save for later during destruction
        rinfos.push_back({tensor, ptr, size, offset});
    }

    void discard() override {
        rinfos.clear();
        buf_size = 0;
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    const uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_read = 0;

    struct read_info {
        ggml_tensor * tensor;
        const uint8_t * ptr;
        size_t size;
        size_t offset;
    };
    std::vector<read_info> rinfos;

    const llama_memory_buffers & mbufs;
};

size_t llama_context::state_get_size() {
    llama_io_write_dummy io(false);
    try {
        return state_write_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error getting state size: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_get_data(uint8_t * dst, size_t size) {
    llama_io_write_host io(dst, size);
    try {
        return state_write_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_set_data(const uint8_t * src, size_t size) {
    llama_io_read_host io(src, size);
    try {
        return state_read_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading state: %s\n", __func__, err.what());
        io.discard();
        return 0;
    }
}

static constexpr uint32_t io_magic = 0xaf143cd8;

size_t llama_context::state_seq_get_size(llama_seq_id seq_id, llama_state_seq_flags flags) {
    llama_io_write_dummy io(flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE);
    try {
        io.write(&io_magic, sizeof(io_magic));
        io.write(&seq_id, sizeof(seq_id));

        return state_seq_write_data(io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error getting state size: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_get_data(llama_seq_id seq_id, uint8_t * dst, size_t size, llama_state_seq_flags flags) {
    std::unique_ptr<llama_io_write_i> io;
    if (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) {
        io = std::make_unique<llama_io_write_device>(dst, size, mem_storage[seq_id]);
    } else {
        io = std::make_unique<llama_io_write_host>(dst, size);
    }

    try {
        io->write(&io_magic, sizeof(io_magic));
        io->write(&seq_id, sizeof(seq_id));

        return state_seq_write_data(*io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_set_data(llama_seq_id seq_id, const uint8_t * src, size_t size, llama_state_seq_flags flags) {
    std::unique_ptr<llama_io_read_i> io = std::make_unique<llama_io_read_host>(src, size);

    try {
        if (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) {
            // read the magic and the src seq_id with the host io, then switch to the device io
            uint32_t magic_read;
            io->read(&magic_read, sizeof(magic_read));
            if (io_magic != magic_read) {
                throw std::runtime_error("wrong sequence state magic");
            }

            llama_seq_id seq_id_read;
            io->read(&seq_id_read, sizeof(seq_id_read));

            const auto it = mem_storage.find(seq_id_read);
            if (it == mem_storage.end()) {
                throw std::runtime_error(format("no device state stored for seq_id %d", seq_id_read));
            }

            io = std::make_unique<llama_io_read_device>(src, size, it->second);
        }

        uint32_t magic_read;
        io->read(&magic_read, sizeof(magic_read));
        if (io_magic != magic_read) {
            throw std::runtime_error("wrong sequence state magic");
        }

        llama_seq_id seq_id_read;
        io->read(&seq_id_read, sizeof(seq_id_read));

        return state_seq_read_data(*io, seq_id, flags, size);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading state: %s\n", __func__, err.what());
        io->discard();
        return 0;
    }
}

bool llama_context::state_load_file(const char * filepath, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    llama_file file(filepath, "rb");

    // sanity checks
    {
        const uint32_t magic   = file.read_u32();
        const uint32_t version = file.read_u32();

        if (magic != LLAMA_SESSION_MAGIC || version != LLAMA_SESSION_VERSION) {
            LLAMA_LOG_ERROR("%s: unknown (magic, version) for session file: %08x, %08x\n", __func__, magic, version);
            return false;
        }
    }

    // load the prompt
    {
        const uint32_t n_token_count = file.read_u32();

        if (n_token_count > n_token_capacity) {
            LLAMA_LOG_ERROR("%s: token count in session file exceeded capacity! %u > %zu\n", __func__, n_token_count, n_token_capacity);
            return false;
        }

        file.read_raw(tokens_out, sizeof(llama_token) * n_token_count);
        *n_token_count_out = n_token_count;
    }

    // restore the context state
    {
        const size_t n_state_size_cur = file.size() - file.tell();

        llama_io_read_file io( &file);
        const size_t n_read = state_read_data(io);

        if (n_read != n_state_size_cur) {
            LLAMA_LOG_ERROR("%s: did not read all of the session file data! size %zu, got %zu\n", __func__, n_state_size_cur, n_read);
            return false;
        }
    }

    return true;
}

bool llama_context::state_save_file(const char * filepath, const llama_token * tokens, size_t n_token_count) {
    llama_file file(filepath, "wb");

    file.write_u32(LLAMA_SESSION_MAGIC);
    file.write_u32(LLAMA_SESSION_VERSION);

    // save the prompt
    file.write_u32((uint32_t) n_token_count);
    file.write_raw(tokens, sizeof(llama_token) * n_token_count);

    // save the context state using stream saving
    llama_io_write_file io(&file);
    state_write_data(io);

    return true;
}

size_t llama_context::state_seq_load_file(llama_seq_id seq_id, const char * filepath, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    llama_file file(filepath, "rb");

    // version checks
    {
        const uint32_t magic   = file.read_u32();
        const uint32_t version = file.read_u32();

        if (magic != LLAMA_STATE_SEQ_MAGIC || version != LLAMA_STATE_SEQ_VERSION) {
            LLAMA_LOG_ERROR("%s: unknown (magic, version) for sequence state file: %08x, %08x\n", __func__, magic, version);
            return 0;
        }
    }

    // load the prompt
    {
        const uint32_t n_token_count = file.read_u32();

        if (tokens_out == nullptr) {
            const size_t n_token_max = (file.size() - file.tell()) / sizeof(llama_token);
            if (n_token_count > n_token_max) {
                LLAMA_LOG_ERROR("%s: token count in sequence state file exceeds the file size! %u > %zu\n", __func__, n_token_count, n_token_max);
                return 0;
            }

            *n_token_count_out = n_token_count;
            return file.tell();
        }

        if (n_token_count > n_token_capacity) {
            LLAMA_LOG_ERROR("%s: token count in sequence state file exceeded capacity! %u > %zu\n", __func__, n_token_count, n_token_capacity);
            return 0;
        }

        file.read_raw(tokens_out, sizeof(llama_token) * n_token_count);
        *n_token_count_out = n_token_count;
    }

    // restore the context state
    {
        const size_t state_size = file.size() - file.tell();
        llama_io_read_file io(&file);
        const size_t nread = state_seq_read_data(io, seq_id, 0, state_size);
        if (!nread) {
            LLAMA_LOG_ERROR("%s: failed to restore sequence state\n", __func__);
            return 0;
        }
        GGML_ASSERT(nread <= state_size);
        GGML_ASSERT(nread + sizeof(uint32_t) * 3 + sizeof(llama_token) * *n_token_count_out == file.tell());
    }

    return file.tell();
}

size_t llama_context::state_seq_save_file(llama_seq_id seq_id, const char * filepath, const llama_token * tokens, size_t n_token_count) {
    llama_file file(filepath, "wb");

    file.write_u32(LLAMA_STATE_SEQ_MAGIC);
    file.write_u32(LLAMA_STATE_SEQ_VERSION);

    // save the prompt
    file.write_u32((uint32_t) n_token_count);
    file.write_raw(tokens, sizeof(llama_token) * n_token_count);

    // save the context state using stream saving
    llama_io_write_file io(&file);
    state_seq_write_data(io, seq_id, 0);

    const size_t res = file.tell();
    GGML_ASSERT(res == sizeof(uint32_t) * 3 + sizeof(llama_token) * n_token_count + io.n_bytes());

    return res;
}

size_t llama_context::state_write_data(llama_io_write_i & io) {
    LLAMA_LOG_DEBUG("%s: writing state\n", __func__);

    if (auto * kv_dsv4 = get_kv_dsv4(); kv_dsv4 && kv_dsv4->ced_has_deferred(-1)) {
        std::vector<ced_flush_req> reqs;
        int64_t li_base = 0;
        const uint32_t tail = cparams.embeddings_layer_inp_tail;
        for (uint32_t s = 0; s < n_seq_max(); ++s) {
            if (kv_dsv4->ced_has_deferred((llama_seq_id) s)) {
                const llama_pos p_enc = kv_dsv4->seq_pos_max((llama_seq_id) s);
                const llama_pos p_dec = kv_dsv4->seq_dec_pos_max((llama_seq_id) s);
                const llama_pos p_floor = std::max<llama_pos>(0, p_dec + 1);
                const llama_pos li_pos_beg = tail > 0 ? std::max<llama_pos>(p_floor, p_enc - (llama_pos) tail + 1) : p_enc + 1;
                const int64_t li_rows = li_pos_beg <= p_enc ? (p_enc - li_pos_beg + 1) : 0;
                reqs.push_back({ (llama_seq_id) s, -1, -1, -1, li_base });
                li_base += li_rows;
            }
        }
        const int rc = ced_flush_decoder(reqs, false, LLAMA_MONITOR_TRIG_STATE);
        if (rc != 0) {
            throw std::runtime_error(format("CED decoder flush failed before state write (rc=%d)", rc));
        }
    }

    // write model info
    {
        LLAMA_LOG_DEBUG("%s: - writing model info\n", __func__);

        const std::string arch_str = llm_arch_name(model.arch);
        io.write_string(arch_str);
        // TODO: add more model-specific info which should prevent loading the session file if not identical
    }

    if (memory != nullptr) {
        LLAMA_LOG_DEBUG("%s: - writing memory module\n", __func__);
        memory->state_write(io);
    }

    return io.n_bytes();
}

size_t llama_context::state_read_data(llama_io_read_i & io) {
    LLAMA_LOG_DEBUG("%s: reading state\n", __func__);

    // read model info
    {
        LLAMA_LOG_DEBUG("%s: - reading model info\n", __func__);

        const std::string cur_arch_str = llm_arch_name(model.arch);

        std::string arch_str;
        io.read_string(arch_str);
        if (cur_arch_str != arch_str) {
            throw std::runtime_error(format("wrong model arch: '%s' instead of '%s'", arch_str.c_str(), cur_arch_str.c_str()));
        }
        // TODO: add more info which needs to be identical but which is not verified otherwise
    }

    if (memory) {
        LLAMA_LOG_DEBUG("%s: - reading memory module\n", __func__);

        if (kv_grow_step > 0) {
            moe_hot_release();
        } else if (kv_lead) {
            kv_lead->moe_hot_release();
        }
        const uint32_t cap = memory->get_cap();
        memory->state_read(io);
        ced_clear_layer_inp_status(-1);
        kv_log_cap(cap, memory->get_cap(), 0, false, " for a state read");
    }

    return io.n_bytes();
}

size_t llama_context::state_seq_write_data(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    if (auto * kv_dsv4 = get_kv_dsv4(); kv_dsv4 && kv_dsv4->ced_has_deferred(seq_id)) {
        std::vector<ced_flush_req> reqs;
        if (seq_id >= 0) {
            reqs.push_back({ seq_id, -1, -1, -1, 0 });
            // the deferred sequences in the streams next to it (ascending ids, a group of prompts): their decoders
            // run in the same pass, their checkpoints that follow find nothing deferred
            std::map<int32_t, llama_seq_id> by_stream;
            for (uint32_t s = 0; s < n_seq_max(); ++s) {
                const int32_t strm = kv_dsv4->seq_stream((llama_seq_id) s);
                if (strm >= 0) {
                    by_stream[strm] = (llama_seq_id) s;
                }
            }
            const int32_t strm0 = kv_dsv4->seq_stream(seq_id);
            for (int32_t dir : { -1, 1 }) {
                llama_seq_id prev = seq_id;
                for (int32_t t = strm0 + dir; by_stream.count(t); t += dir) {
                    const llama_seq_id s = by_stream[t];
                    if ((dir > 0) != (s > prev) || !kv_dsv4->ced_has_deferred(s)) {
                        break;
                    }
                    reqs.push_back({ s, -1, -1, -1, 0 });
                    prev = s;
                }
            }
        } else {
            int64_t li_base = 0;
            const uint32_t tail = cparams.embeddings_layer_inp_tail;
            for (uint32_t s = 0; s < n_seq_max(); ++s) {
                if (kv_dsv4->ced_has_deferred((llama_seq_id) s)) {
                    const llama_pos p_enc = kv_dsv4->seq_pos_max((llama_seq_id) s);
                    const llama_pos p_dec = kv_dsv4->seq_dec_pos_max((llama_seq_id) s);
                    const llama_pos p_floor = std::max<llama_pos>(0, p_dec + 1);
                    const llama_pos li_pos_beg = tail > 0 ? std::max<llama_pos>(p_floor, p_enc - (llama_pos) tail + 1) : p_enc + 1;
                    const int64_t li_rows = li_pos_beg <= p_enc ? (p_enc - li_pos_beg + 1) : 0;
                    reqs.push_back({ (llama_seq_id) s, -1, -1, -1, li_base });
                    li_base += li_rows;
                }
            }
        }
        const int rc = ced_flush_decoder(reqs, false, LLAMA_MONITOR_TRIG_STATE);
        if (rc != 0) {
            throw std::runtime_error(format("CED decoder flush failed before state seq write (rc=%d)", rc));
        }
    }

    if (memory) {
        memory->state_write(io, seq_id, flags);
    }

    return io.n_bytes();
}

size_t llama_context::state_seq_read_data(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags, size_t n_state) {
    if (memory) {
        // a sparse KV cache maps the cells it restores: the GPU tier gives back its memory first (a prompt follows), a
        // shrinkable one the share of the state that the cells of each device hold
        if ((kv_grow_step > 0 || kv_lead) && !(flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY)) {
            std::map<ggml_backend_buffer_type_t, size_t> cell_bytes;
            memory->get_cell_bytes(cell_bytes);
            size_t total = 0;
            for (const auto & [buft, n] : cell_bytes) {
                total += n;
            }
            std::map<ggml_backend_buffer_type_t, int64_t> kv;
            for (const auto & [buft, n] : cell_bytes) {
                kv[buft] = total > 0 ? (int64_t) ((double) n_state*n/total) : 0;
            }
            // the prompt workspace may still hold the memory for them (a prompt that was cancelled)
            const bool fits = std::all_of(kv.begin(), kv.end(), [](const auto & it) {
                size_t dev_free = 0, dev_total = 0;
                ggml_backend_dev_memory(ggml_backend_buft_get_device(it.first), &dev_free, &dev_total);
                return it.second == 0 || it.second + 32*1024*1024 <= (int64_t) dev_free;
            });
            if (!fits) {
                prompt_workspace_release();
            }
            if (hot_ctx() && n_state > 0) {
                moe_hot_room(kv);
            } else if (kv_grow_step > 0) {
                moe_hot_release();
            } else {
                kv_lead->moe_hot_release();
            }
        }
        const uint32_t cap = memory->get_cap();
        memory->state_read(io, seq_id, flags);
        ced_clear_layer_inp_status(seq_id);
        kv_log_cap(cap, memory->get_cap(), 0, false, " for a state read");
    }

    return io.n_bytes();
}

//
// perf
//

llama_perf_context_data llama_context::perf_get_data() const {
    llama_perf_context_data data = {};

    data.t_start_ms  = 1e-3 * t_start_us;
    data.t_load_ms   = 1e-3 * t_load_us;
    data.t_p_eval_ms = 1e-3 * t_p_eval_us;
    data.t_eval_ms   = 1e-3 * t_eval_us;
    data.n_p_eval    = std::max(1, n_p_eval);
    data.n_eval      = std::max(1, n_eval);
    data.n_reused    = std::max(0, n_reused);

    data.n_reallocs_same = n_reallocs_same;
    data.n_reallocs_diff = n_reallocs_diff;

    return data;
}

void llama_context::perf_reset() {
    t_start_us  = ggml_time_us();
    t_eval_us   = n_eval = 0;
    t_p_eval_us = n_p_eval = 0;
    n_reused    = 0;

    // note: the reallocation counters are not reset - they track the lifetime totals for this context
}

llama_memory_breakdown llama_context::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, llama_memory_breakdown_data> ret;
    for (const auto & [buft, size] : model.memory_breakdown()) {
        ret[buft].model += size;
    }
    if (memory) {
        for (const auto & [buft, size] : memory->memory_breakdown()) {
            ret[buft].context += size;
        }
    }
    if (moe_cache) {
        for (const auto & [buft, size] : moe_cache->memory_breakdown()) {
            ret[buft].context += size;
        }
    }
    // the device rows of the draft features (MTP h_nextn, DFlash layer inputs), sized for n_batch
    for (const ggml_backend_buffer * buf : { buf_h_nextn_dev.get(), buf_layer_inp_dev.get() }) {
        if (buf) {
            ret[ggml_backend_buffer_get_type(const_cast<ggml_backend_buffer *>(buf))].context += ggml_backend_buffer_get_size(const_cast<ggml_backend_buffer *>(buf));
        }
    }
    if (model.no_alloc()) {
        for (size_t i = 0; i < backends.size(); ++i) {
            ggml_backend_t             backend = backends[i].get();
            ggml_backend_buffer_type_t buft    = ggml_backend_sched_get_buffer_type(sched.get(), backend);
            ret[buft].compute += backend_buf_exp_size[i];
        }
    } else if (!sched_child) {
        // the compute buffers shared with the parent context are counted by the parent
        for (const auto & backend_ptr : backends) {
            ggml_backend_t             backend = backend_ptr.get();
            ggml_backend_buffer_type_t buft    = ggml_backend_sched_get_buffer_type(sched.get(), backend);
            ret[buft].compute += ggml_backend_sched_get_buffer_size(sched.get(), backend);
        }
    }
    return ret;
}

llama_test_moe_cache_borrow_info llama_context::moe_cache_borrow_info(ggml_backend_dev_t dev) const {
    return moe_cache ? moe_cache->borrow_info(dev) : llama_test_moe_cache_borrow_info{};
}

size_t llama_context::moe_cache_borrow_size(ggml_backend_dev_t dev) const {
    return moe_cache ? moe_cache->borrow_size(dev) : 0;
}

//
// training
//

static void llama_set_param(struct ggml_tensor * tensor, llama_opt_param_filter param_filter, void * userdata) {
    if (!tensor || tensor->type != GGML_TYPE_F32) {
        return;
    }
    if (!param_filter(tensor, userdata)) {
        return;
    }
    if (strcmp(tensor->name, "token_embd.weight") == 0) {
        return; // FIXME
    }
    if (strcmp(tensor->name, "rope_freqs.weight") == 0) {
        return; // FIXME
    }
    ggml_set_param(tensor);
}

void llama_context::opt_init(struct llama_model * model, struct llama_opt_params lopt_params) {
    GGML_ASSERT(!opt_ctx);
    model->hparams.n_ctx_train = lopt_params.n_ctx_train > 0 ? lopt_params.n_ctx_train : n_ctx();
    const uint32_t n_batch     = std::min(this->n_batch(),  model->hparams.n_ctx_train);
    const uint32_t n_ubatch    = std::min(this->n_ubatch(), n_batch);
    GGML_ASSERT(model->hparams.n_ctx_train % n_batch  == 0);
    GGML_ASSERT(n_batch                    % n_ubatch == 0);

    if (cparams.flash_attn) {
        LLAMA_LOG_INFO("%s: disabling flash attention, FLASH_ATTN_EXT has no backward pass\n", __func__);
        cparams.flash_attn = false;
    }

    // gradients cannot flow through the KV cache, so the attention reads the K and V of the current ubatch directly
    if (n_ubatch == cparams.n_ctx) {
        cparams.training = true;
    } else {
        LLAMA_LOG_WARN("%s: n_ubatch (%u) != n_ctx (%u), the K and V projections will not receive gradients\n", __func__, n_ubatch, cparams.n_ctx);
    }

    // the training graph is different, need to reserve again
    sched_need_reserve = true;
    sched_reserve();

    ggml_opt_params opt_params = ggml_opt_default_params(sched.get(), GGML_OPT_LOSS_TYPE_CROSS_ENTROPY);
    opt_params.opt_period      = n_batch / n_ubatch;
    opt_params.get_opt_pars    = lopt_params.get_opt_pars;
    opt_params.get_opt_pars_ud = lopt_params.get_opt_pars_ud;
    opt_params.optimizer       = lopt_params.optimizer_type;
    opt_ctx = ggml_opt_init(opt_params);

    llama_opt_param_filter param_filter = lopt_params.param_filter;
    void * param_filter_ud              = lopt_params.param_filter_ud;

  //llama_set_param(model->tok_embd,        param_filter, param_filter_ud); // FIXME
    llama_set_param(model->type_embd,       param_filter, param_filter_ud);
    llama_set_param(model->pos_embd,        param_filter, param_filter_ud);
    llama_set_param(model->tok_norm,        param_filter, param_filter_ud);
    llama_set_param(model->tok_norm_b,      param_filter, param_filter_ud);
    llama_set_param(model->output_norm,     param_filter, param_filter_ud);
    llama_set_param(model->output_norm_b,   param_filter, param_filter_ud);
    llama_set_param(model->output,          param_filter, param_filter_ud);
    llama_set_param(model->output_b,        param_filter, param_filter_ud);
    llama_set_param(model->output_norm_enc, param_filter, param_filter_ud);
    llama_set_param(model->cls,             param_filter, param_filter_ud);
    llama_set_param(model->cls_b,           param_filter, param_filter_ud);
    llama_set_param(model->cls_out,         param_filter, param_filter_ud);
    llama_set_param(model->cls_out_b,       param_filter, param_filter_ud);
    llama_set_param(model->cls_norm,        param_filter, param_filter_ud);

    for (struct llama_layer & layer : model->layers) {
        for (size_t i = 0; i < sizeof(layer)/sizeof(struct ggml_tensor *); ++i) {
            llama_set_param(reinterpret_cast<struct ggml_tensor **>(&layer)[i], param_filter, param_filter_ud);
        }
    }
}

void llama_context::opt_epoch_iter(
        ggml_opt_dataset_t               dataset,
        ggml_opt_result_t                result,
        const std::vector<llama_token> & tokens,
        const std::vector<llama_token> & labels_sparse,
        llama_batch_ext                & batch,
        ggml_opt_epoch_callback          callback,
        bool                             train,
        int64_t                          idata_in_loop,
        int64_t                          ndata_in_loop,
        int64_t                          t_loop_start) {
    GGML_ASSERT(opt_ctx);
    const uint32_t n_ctx    = llama_model_n_ctx_train(&model);
    const uint32_t n_batch  = std::min(this->n_batch(),  n_ctx);
    const uint32_t n_ubatch = std::min(this->n_ubatch(), n_batch);

    memory->clear(true);

    for (uint32_t pos_ctx = 0; pos_ctx < n_ctx; pos_ctx += n_batch) {
        batch.clear();
        for (uint32_t pos_batch = 0; pos_batch < n_batch; ++pos_batch) {
            const int32_t   idx = batch.add_token(0);
            const llama_pos pos = pos_ctx + pos_batch;
            if (idx < 0 || !batch.set_token_id(idx, tokens[pos_ctx + pos_batch])) {
                LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
                return;
            }
            batch.set_token_pos(idx, &pos);
            batch.set_output(idx, true);
        }

        if (!balloc->init(batch, model.vocab, true)) {
            LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
            return;
        }

        const uint32_t n_tokens_all = balloc->get_n_tokens();

        n_queued_tokens += n_tokens_all;

        embd_seq.clear();

        uint32_t n_outputs_all = n_tokens_all;

        auto mctx = memory->init_batch(*balloc, cparams.n_ubatch, true);
        if (!mctx || mctx->get_status() != LLAMA_MEMORY_STATUS_SUCCESS) {
            LLAMA_LOG_ERROR("%s: could not initialize batch\n", __func__);
            break;
        }

        // reserve output buffer
        if (output_reserve(n_outputs_all) < n_outputs_all) {
            LLAMA_LOG_ERROR("%s: could not reserve space for batch with %d outputs\n", __func__, n_outputs_all);
            GGML_ABORT("TODO: handle this error");
        };

        uint32_t pos_batch = 0;
        do {
            const auto & ubatch = mctx->get_ubatch();

            n_outputs = ubatch.n_tokens;

            if (!mctx->apply()) {
                LLAMA_LOG_ERROR("%s: failed to update the memory context\n", __func__);
                break;
            }

            auto * res = get_gf_res_prev();

            const auto gparams = graph_params(res, ubatch, mctx.get(), ctx_type_to_graph_type(cparams.ctx_type));

            // the optimizer graph is allocated outside sched, so the next decode must rebuild
            gf_res_prev_active = nullptr;
            res->reset();

            auto * gf = model.build_graph(gparams);

            struct ggml_context * ctx_compute_opt;
            {
                const size_t size_gf = ggml_graph_size(gf);
                const size_t size_meta = 4*size_gf*ggml_tensor_overhead() + 2*ggml_graph_overhead_custom(size_gf, /*grads = */ true);
                struct ggml_init_params params = {
                    /*.mem_size   =*/ size_meta,
                    /*.mem_buffer =*/ nullptr,
                    /*.no_alloc   =*/ true,
                };
                ctx_compute_opt = ggml_init(params);
            }
            ggml_opt_prepare_alloc(opt_ctx, ctx_compute_opt, gf, res->get_inp_tokens(), res->get_logits());
            ggml_opt_alloc(opt_ctx, train);

            res->set_inputs(&ubatch);
            {
                struct ggml_tensor * labels = ggml_opt_labels(opt_ctx);
                GGML_ASSERT(labels->ne[1] == n_ubatch);
                ggml_set_zero(labels);
                const float onef = 1.0f;
                for (uint32_t pos_ubatch = 0; pos_ubatch < n_ubatch; ++pos_ubatch) {
                    const uint32_t ilabel = pos_ctx + pos_batch + pos_ubatch;
                    GGML_ASSERT(labels_sparse[ilabel] < labels->ne[0]);
                    ggml_backend_tensor_set(labels, &onef, (pos_ubatch*labels->ne[0] + labels_sparse[ilabel])*sizeof(float), sizeof(float));
                }
            }
            copy_experts.reset();
            ggml_opt_eval(opt_ctx, result);
            if (callback) {
                callback(train, opt_ctx, dataset, result, idata_in_loop + (pos_ctx + pos_batch)/n_ubatch + 1, ndata_in_loop, t_loop_start);
            }
            ggml_free(ctx_compute_opt);

            pos_batch += ubatch.n_tokens;
        } while (mctx->next());
    }
}

void llama_context::opt_epoch(
        ggml_opt_dataset_t        dataset,
        ggml_opt_result_t         result_train,
        ggml_opt_result_t         result_eval,
        int64_t                   idata_split,
        ggml_opt_epoch_callback   callback_train,
        ggml_opt_epoch_callback   callback_eval) {
    const uint32_t n_ctx    = this->n_ctx();
    const uint32_t n_batch  = std::min(cparams.n_batch,  n_ctx);
    const uint32_t n_ubatch = std::min(cparams.n_ubatch, n_batch);
    const  int64_t ndata    = ggml_opt_dataset_ndata(dataset);

    GGML_ASSERT(idata_split >= 0);
    GGML_ASSERT(idata_split <= ndata);

    const uint32_t ubatch_per_ctx = n_ctx / n_ubatch;

    llama_batch_ext batch(this);
    std::vector<llama_token>        tokens(n_ctx);
    std::vector<llama_token> labels_sparse(n_ctx);

    int64_t idata = 0;

    int64_t t_loop_start = ggml_time_us();
    int64_t ndata_in_loop = idata_split*ubatch_per_ctx;
    for (; idata < idata_split; ++idata) {
        constexpr bool train = true;
        const int64_t idata_in_loop = idata*ubatch_per_ctx;

        ggml_opt_dataset_get_batch_host(dataset, tokens.data(), n_ctx*sizeof(llama_token), labels_sparse.data(), idata);
        opt_epoch_iter(dataset, result_train, tokens, labels_sparse, batch,
            callback_train, train, idata_in_loop, ndata_in_loop, t_loop_start);
    }

    t_loop_start = ggml_time_us();
    ndata_in_loop = (ndata - idata_split)*ubatch_per_ctx;
    for (; idata < ndata; ++idata) {
        constexpr bool train = false;
        const int64_t idata_in_loop = (idata - idata_split)*ubatch_per_ctx;

        ggml_opt_dataset_get_batch_host(dataset, tokens.data(), n_ctx*sizeof(llama_token), labels_sparse.data(), idata);
        opt_epoch_iter(dataset, result_eval, tokens, labels_sparse, batch,
            callback_eval, train, idata_in_loop, ndata_in_loop, t_loop_start);
    }
}

//
// interface implementation
//

llama_context_params llama_context_default_params() {
    llama_context_params result = {
        /*.n_ctx                       =*/ 512,
        /*.n_batch                     =*/ 2048,
        /*.n_ubatch                    =*/ 512,
        /*.n_seq_max                   =*/ 1,
        /*.n_rs_seq                    =*/ 0,
        /*.n_outputs_max               =*/ 0,
        /*.n_outputs_max_per_seq       =*/ 1,
        /*.n_threads                   =*/ GGML_DEFAULT_N_THREADS, // TODO: better default
        /*.n_threads_batch             =*/ GGML_DEFAULT_N_THREADS,
        /*.ctx_type                    =*/ LLAMA_CONTEXT_TYPE_DEFAULT,
        /*.rope_scaling_type           =*/ LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED,
        /*.pooling_type                =*/ LLAMA_POOLING_TYPE_UNSPECIFIED,
        /*.attention_type              =*/ LLAMA_ATTENTION_TYPE_UNSPECIFIED,
        /*.flash_attn_type             =*/ LLAMA_FLASH_ATTN_TYPE_AUTO,
        /*.rope_freq_base              =*/ 0.0f,
        /*.rope_freq_scale             =*/ 0.0f,
        /*.yarn_ext_factor             =*/ -1.0f,
        /*.yarn_attn_factor            =*/ -1.0f,
        /*.yarn_beta_fast              =*/ -1.0f,
        /*.yarn_beta_slow              =*/ -1.0f,
        /*.yarn_orig_ctx               =*/ 0,
        /*.cb_eval                     =*/ nullptr,
        /*.cb_eval_user_data           =*/ nullptr,
        /*.type_k                      =*/ GGML_TYPE_F16,
        /*.type_v                      =*/ GGML_TYPE_F16,
        /*.moe_cache_size              =*/ 0,
        /*.moe_cache_cpu_share         =*/ 0.0f,
        /*.moe_stream_threads          =*/ 0,
        /*.moe_stream_resident         =*/ SIZE_MAX,
        /*.moe_stream_reserve          =*/ 8ull*1024*1024*1024,
        /*.moe_stream_policy           =*/ LLAMA_MOE_STREAM_POLICY_LRU,
        /*.moe_stream_state            =*/ nullptr,
        /*.moe_stream_pool             =*/ -1.0f,
        /*.ubatch_auto_margin          =*/ 256ull*1024*1024,
        /*.abort_callback              =*/ nullptr,
        /*.abort_callback_data         =*/ nullptr,
        /*.embeddings                  =*/ false,
        /*.offload_kqv                 =*/ true,
        /*.no_perf                     =*/ true,
        /*.op_offload                  =*/ true,
        /*.swa_full                    =*/ true,
        /*.ubatch_auto                 =*/ false,
        /*.kv_unified                  =*/ false,
        /*.sampler                     =*/ nullptr,
        /*.n_sampler                   =*/ 0,
        /*.ctx_other                   =*/ nullptr,
    };

    return result;
}

llama_context * llama_init_from_model(
                 llama_model * model,
        llama_context_params   params) {
    if (!model) {
        LLAMA_LOG_ERROR("%s: model cannot be NULL\n", __func__);
        return nullptr;
    }

    if (params.n_batch == 0 && params.n_ubatch == 0) {
        LLAMA_LOG_ERROR("%s: n_batch and n_ubatch cannot both be zero\n", __func__);
        return nullptr;
    }

    if (params.n_ctx == 0 && model->hparams.n_ctx_train == 0) {
        LLAMA_LOG_ERROR("%s: n_ctx and model->hparams.n_ctx_train cannot both be zero\n", __func__);
        return nullptr;
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && model->arch == LLM_ARCH_GROK) {
        LLAMA_LOG_WARN("%s: flash_attn is not compatible with Grok - forcing off\n", __func__);
        params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    }

    if (model->split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO) {
            LLAMA_LOG_INFO("%s: enabling flash_attn since it is required for SPLIT_MODE_TENSOR\n", __func__);
            params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        }
        if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_ENABLED) {
            LLAMA_LOG_ERROR("%s: SPLIT_MODE_TENSOR requires flash_attn to be enabled\n", __func__);
            return nullptr;
        }
        if (model->get_split_state_ud.n_devices == 1) {
            LLAMA_LOG_WARN("%s: SPLIT_MODE_TENSOR being used for a single device is not recommended\n", __func__);
        }
    }

    // MXFP8 is the type of -ctk deepseek, which only the DeepSeek-V4.1 cache implements (llama_kv_cache_dsv4)
    if ((params.type_k == GGML_TYPE_MXFP8 || params.type_v == GGML_TYPE_MXFP8) && model->arch != LLM_ARCH_DEEPSEEK41) {
        LLAMA_LOG_ERROR("%s: -ctk deepseek (MXFP8) is implemented for DeepSeek-V4.1 only\n", __func__);
        return nullptr;
    }

    if ((model->hparams.is_mla() || model->arch == LLM_ARCH_DEEPSEEK4 || model->arch == LLM_ARCH_DEEPSEEK41) && params.type_k != params.type_v) {
        LLAMA_LOG_ERROR("%s: model does not support different K (%s) and V (%s) cache types\n", __func__, ggml_type_name(params.type_k), ggml_type_name(params.type_v));
        return nullptr;
    }

    const bool fp8_cache = params.type_k == GGML_TYPE_F8_E4M3 || params.type_v == GGML_TYPE_F8_E4M3;
    // Direct cache consumers do not use the shared attention scaling helpers.
    if (fp8_cache && (model->hparams.is_mla() ||
            model->arch == LLM_ARCH_DEEPSEEK32 ||
            model->arch == LLM_ARCH_DEEPSEEK4 ||
            model->arch == LLM_ARCH_DEEPSEEK41 ||
            model->arch == LLM_ARCH_GLM_DSA ||
            model->arch == LLM_ARCH_GLM5_NEXT ||
            model->arch == LLM_ARCH_DOTS3NOTE ||
            model->arch == LLM_ARCH_MISTRAL_LARGE4 ||
            model->arch == LLM_ARCH_HY_V4 ||
            model->arch == LLM_ARCH_MINIMAX_M3 ||
            model->arch == LLM_ARCH_QWEN4EXP ||
            model->arch == LLM_ARCH_DFLASH)) {
        LLAMA_LOG_ERROR("%s: FP8 cache is not supported for architecture '%s'\n", __func__, llm_arch_name(model->arch));
        return nullptr;
    }

    if (fp8_cache) {
        for (uint32_t il = 0; il < model->hparams.n_layer_all; ++il) {
            if (!model->hparams.has_kv(il)) {
                continue;
            }

            for (ggml_tensor * scale : { model->layers[il].k_cache_s, model->layers[il].v_cache_s }) {
                if (!scale || !scale->data) {
                    continue;
                }

                float value;
                ggml_backend_tensor_get(scale, &value, 0, sizeof(value));
                if (!std::isfinite(value) || value == 0.0f) {
                    LLAMA_LOG_ERROR("%s: FP8 cache scale '%s' must be finite and nonzero\n", __func__, ggml_get_name(scale));
                    return nullptr;
                }
            }
        }
    }

    if (ggml_is_quantized(params.type_v) && params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_ENABLED) {
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO) {
            LLAMA_LOG_INFO("%s: enabling flash_attn since it is required for quantized V cache\n", __func__);
            params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        }
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_DISABLED) {
            LLAMA_LOG_ERROR("%s: quantized V cache requires flash_attn to be enabled\n", __func__);
            return nullptr;
        }
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && ggml_is_quantized(params.type_k)) {
        const uint32_t blck_size = ggml_blck_size(params.type_k);
        for (uint32_t il = 0; il < model->hparams.n_layer(); ++il) {
            if (model->hparams.n_embd_head_k(il) % blck_size != 0) {
                LLAMA_LOG_ERROR("%s: K cache type %s with block size %u does not divide n_embd_head_k=%u\n",
                    __func__, ggml_type_name(params.type_k), blck_size, model->hparams.n_embd_head_k(il));
                return nullptr;
            }
        }
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && ggml_is_quantized(params.type_v)) {
        const uint32_t blck_size = ggml_blck_size(params.type_v);
        for (uint32_t il = 0; il < model->hparams.n_layer(); ++il) {
            if (model->hparams.n_embd_head_v(il) % blck_size != 0) {
                LLAMA_LOG_ERROR("%s: V cache type %s with block size %u does not divide n_embd_head_v=%u\n",
                    __func__, ggml_type_name(params.type_v), blck_size, model->hparams.n_embd_head_v(il));
                return nullptr;
            }
        }
    }

    if (params.pooling_type != LLAMA_POOLING_TYPE_UNSPECIFIED &&
        params.pooling_type != model->hparams.pooling_type) {
        //user-specified pooling-type is different from the model default
        LLAMA_LOG_WARN("%s: model default pooling_type is [%d], but [%d] was specified\n", __func__,
                       model->hparams.pooling_type, params.pooling_type);
    }

    // router_layer >= 0 means n_layer_nextn is repurposed for a router layer, not real MTP
    if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP &&
        (model->hparams.n_layer_nextn == 0 || model->hparams.router_layer >= 0)) {
        LLAMA_LOG_WARN("%s: context type MTP requested but model doesn't contain MTP layers\n", __func__);
        return nullptr;
    }

    try {
        auto * ctx = new llama_context(*model, params);
        const auto & cparams = ctx->get_cparams();

        if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_YARN && cparams.rope_freq_scale != model->hparams.rope_freq_scale_train) {
            LLAMA_LOG_INFO("%s: custom YaRN scaling detected, re-adjusting n_ctx_train(%u)...\n", __func__, model->hparams.n_ctx_train);
            model->hparams.n_ctx_train = cparams.n_ctx_orig_yarn / cparams.rope_freq_scale;
            LLAMA_LOG_INFO("%s: n_ctx_train adjusted to %u\n", __func__, model->hparams.n_ctx_train);
        }

        return ctx;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: failed to initialize the context: %s\n", __func__, err.what());
    }

    return nullptr;
}

void llama_free(llama_context * ctx) {
    delete ctx;
}

uint32_t llama_n_ctx(const llama_context * ctx) {
    return ctx->n_ctx();
}

uint32_t llama_n_ctx_seq(const llama_context * ctx) {
    return ctx->n_ctx_seq();
}

uint32_t llama_n_batch(const llama_context * ctx) {
    return ctx->n_batch();
}

uint32_t llama_n_ubatch(const llama_context * ctx) {
    return ctx->n_ubatch_max();
}

uint32_t llama_n_ubatch_cur(const llama_context * ctx) {
    return ctx->n_ubatch();
}

uint32_t llama_ubatch_reserved(const llama_context * ctx, uint32_t * n_seqs) {
    return ctx->ubatch_reserved(n_seqs);
}

uint32_t llama_ubatch_prepare(llama_context * ctx, uint32_t n_tokens, bool media, bool pass) {
    return ctx->ubatch_prepare(n_tokens, media, pass);
}

int32_t llama_ubatch_measure(llama_context * ctx, uint32_t n_cells, uint32_t n_ubatch, ggml_backend_dev_t * devs, size_t * sizes, int32_t n_max) {
    return ctx->ubatch_measure(n_cells, n_ubatch, devs, sizes, n_max);
}

int32_t llama_ubatch_query(llama_context * ctx, uint32_t n_seqs, uint32_t n_cells_end, bool media, const llama_seq_id * other_seqs,
        const uint32_t * other_cells, int32_t n_other, uint32_t n_rows, uint32_t * enc_ub_out, uint32_t * enc_left_out,
        uint32_t * dec_ub_out) {
    return ctx ? ctx->ubatch_query(n_seqs, n_cells_end, media, other_seqs, other_cells, n_other, n_rows, enc_ub_out, enc_left_out,
            dec_ub_out) : -1;
}

void llama_set_prompt_hint(llama_context * ctx, const llama_seq_id * seqs, const uint32_t * ends, int32_t n_seqs, uint32_t n_tokens) {
    ctx->set_prompt_hint(seqs, ends, n_seqs, n_tokens);
}

void llama_set_device_reserve(llama_context * ctx, ggml_backend_dev_t dev, size_t size) {
    ctx->set_device_reserve(dev, size);
}

void llama_set_n_ubatch_min_embd(llama_context * ctx, uint32_t n_ubatch) {
    ctx->set_n_ubatch_min_embd(n_ubatch);
}

uint32_t llama_n_seq_max(const llama_context * ctx) {
    return ctx->n_seq_max();
}

uint32_t llama_n_rs_seq(const llama_context * ctx) {
    return ctx->get_cparams().n_rs_seq;
}

bool llama_uses_kv_rows(const llama_context * ctx) {
    return ctx->uses_kv_rows();
}

const llama_model * llama_get_model(const llama_context * ctx) {
    return &ctx->get_model();
}

enum llama_pooling_type llama_pooling_type(const llama_context * ctx) {
    return ctx->pooling_type();
}

void llama_attach_threadpool(
            llama_context * ctx,
        ggml_threadpool_t   threadpool,
        ggml_threadpool_t   threadpool_batch) {
    ctx->attach_threadpool(threadpool, threadpool_batch);
}

void llama_detach_threadpool(llama_context * ctx) {
    ctx->detach_threadpool();
}

void llama_set_n_threads(llama_context * ctx, int32_t n_threads, int32_t n_threads_batch) {
    ctx->set_n_threads(n_threads, n_threads_batch);
}

int32_t llama_n_threads(llama_context * ctx) {
    return ctx->n_threads();
}

int32_t llama_n_threads_batch(llama_context * ctx) {
    return ctx->n_threads_batch();
}

void llama_set_abort_callback(llama_context * ctx, bool (*abort_callback)(void * data), void * abort_callback_data) {
    ctx->set_abort_callback(abort_callback, abort_callback_data);
}

void llama_set_embeddings(llama_context * ctx, bool embeddings) {
    ctx->set_embeddings(embeddings);
}

void llama_set_causal_attn(llama_context * ctx, bool causal_attn) {
    ctx->set_causal_attn(causal_attn);
}

bool llama_get_causal_attn(const llama_context * ctx) {
    return ctx->get_causal_attn();
}

void llama_synchronize(llama_context * ctx) {
    ctx->synchronize();
}

void llama_context::monitor_set_topics(uint32_t topics) {
    monitor->set_topics(topics);
    if (topics & LLAMA_MONITOR_TOPIC_EXPERTS) {
        for (int il = 0; il < monitor->n_layer; ++il) {
            int n_expert = 0, n_cached = 0;
            if (moe_stream && moe_stream->layer_slots(il, n_expert, n_cached)) {
                monitor->set_layer(il, n_expert, n_cached, 0);
            }
        }
    }
}

// the GPU tier transfers since the last report: they run in the background, published between batches
void llama_context::monitor_hot() {
    if (!moe_hot || !monitor->on(LLAMA_MONITOR_TOPIC_TIMELINE)) {
        return;
    }
    uint64_t v[7];
    moe_hot->totals(v);
    if (mon_hot_epoch != monitor->epoch()) {
        // the monitor was off: what moved meanwhile is not reported
        mon_hot_epoch = monitor->epoch();
        std::copy(std::begin(v), std::end(v), mon_hot_prev);
        return;
    }
    uint64_t d[7];
    bool any = false;
    for (int i = 0; i < 7; ++i) {
        d[i] = v[i] - mon_hot_prev[i];
        any = any || d[i] != 0;
    }
    if (!any) {
        return;
    }
    std::copy(std::begin(v), std::end(v), mon_hot_prev);
    monitor->emit(LLAMA_MONITOR_EV_HOT, 0, ggml_time_us(), 0, (int32_t) d[0], (int32_t) d[1], (int32_t) d[5], (int32_t) (d[6]/1048576),
            (int64_t) (d[2] - std::min(d[2], d[6])), (int64_t) d[3], (int64_t) d[4]);
}

void llama_context::monitor_kv() const {
    if (!memory) {
        return;
    }
    const uint32_t cap = memory->get_cap();
    uint32_t tot_used = 0;
    if (cparams.n_seq_max > 1 && memory->seq_stream(0) >= 0) {
        const uint32_t n_seq = cparams.n_seq_max;
        if (mon_kv_seq_used.size() != n_seq) {
            mon_kv_seq_used.assign(n_seq, UINT32_MAX);
            mon_kv_seq_cap.assign(n_seq, UINT32_MAX);
        }
        const bool mon_on = monitor->on(LLAMA_MONITOR_TOPIC_TIMELINE);
        const int64_t now = mon_on ? llama_monitor_now_us() : 0;
        for (uint32_t s = 0; s < n_seq; ++s) {
            const uint32_t su = memory->get_seq_cells_end((llama_seq_id) s);
            const uint32_t sc = memory->is_sparse() ? memory->get_seq_cap((llama_seq_id) s) : cparams.n_ctx_seq;
            tot_used += su;
            if (mon_on && (sc != mon_kv_seq_cap[s] || su != mon_kv_seq_used[s])) {
                const bool emit_now = mon_kv_seq_cap[s] == UINT32_MAX || sc != mon_kv_seq_cap[s] ||
                    su == 0 || !sched_workspace_small ||
                    (su > mon_kv_seq_used[s] ? su - mon_kv_seq_used[s] : mon_kv_seq_used[s] - su) >= 16;
                if (emit_now) {
                    llama_monitor_event ev = {};
                    ev.type  = LLAMA_MONITOR_EV_KV_GROW;
                    ev.kind  = 2;
                    ev.flags = (uint16_t) s;
                    ev.t_us  = now;
                    ev.n[0]  = (int32_t) su;
                    ev.n[1]  = (int32_t) sc;
                    monitor->emit(ev);
                    mon_kv_seq_used[s] = su;
                    mon_kv_seq_cap[s]  = sc;
                }
            }
        }
    } else {
        tot_used = (uint32_t) cells_used();
    }
    // sparse: the cells mapped (0 while nothing is mapped), otherwise all cells
    monitor->kv_cap.store((int32_t) (memory->is_sparse() ? cap : cparams.n_ctx), std::memory_order_relaxed);
    monitor->kv_used.store((int32_t) tot_used, std::memory_order_relaxed);
}

void llama_context::monitor_layout(llama_monitor_layout * out) const {
    monitor->layout(out);
    out->n_moe_layer = 0;
    for (int il = 0; il < monitor->n_layer; ++il) {
        int n_expert = 0, n_cached = 0;
        out->n_moe_layer += moe_stream && moe_stream->layer_slots(il, n_expert, n_cached);
    }
}

// reads state that the decode thread changes between graphs: values may be a graph behind
void llama_context::monitor_snapshot(llama_monitor_layer * layers, uint32_t * counts, uint8_t * where) {
    monitor->snapshot(layers, counts);
    const int64_t ne = monitor->n_expert;
    std::lock_guard<std::mutex> lk(mon_hot_mtx);
    for (int il = 0; il < monitor->n_layer; ++il) {
        int n_expert = 0, n_cached = 0;
        if (!moe_stream || !moe_stream->layer_slots(il, n_expert, n_cached)) {
            continue;
        }
        auto & l = layers[il];
        l.moe      = 1;
        l.n_expert = n_expert;
        l.n_cached = n_cached;
        l.n_hot    = 0;
        for (int e = 0; e < n_expert; ++e) {
            const bool hot = moe_hot && moe_hot->contains(il, e);
            l.n_hot += hot;
            if (where) {
                where[il*ne + e] = hot ? 2 : moe_stream->cached(il, e) ? 1 : 0;
            }
        }
    }
}

void llama_moe_hot_release(llama_context * ctx) {
    ctx->moe_hot_release();
}

void llama_workspace_shrink(llama_context * ctx) {
    ctx->workspace_shrink();
}

bool llama_device_room(llama_context * ctx, ggml_backend_dev_t dev, size_t bytes) {
    return ctx->device_room(dev, bytes);
}

void llama_short_workspace_release(llama_context * ctx) {
    ctx->short_workspace_release();
}

size_t llama_moe_stream_shrink(llama_context * ctx, size_t bytes) {
    return ctx->moe_stream_shrink(bytes);
}

size_t llama_moe_stream_grow(llama_context * ctx) {
    return ctx->moe_stream_grow();
}

size_t llama_moe_stream_fill(llama_context * ctx, size_t bytes) {
    return ctx->moe_stream_fill(bytes);
}

bool llama_moe_hot_enabled(const llama_context * ctx) {
    return ctx->moe_hot_is_enabled();
}

uint32_t llama_n_reserves(const llama_context * ctx) {
    return ctx ? ctx->n_reserves() : 0;
}

int64_t llama_reserve_us(const llama_context * ctx) {
    return ctx ? ctx->reserve_us() : 0;
}

size_t llama_moe_hot_bytes(const llama_context * ctx) {
    return ctx ? ctx->moe_hot_bytes() : 0;
}

bool llama_moe_hot_warming(const llama_context * ctx) {
    return ctx ? ctx->moe_hot_is_warming() : false;
}

uint32_t llama_short_batch_max(const llama_context * ctx) {
    return ctx ? ctx->short_batch_max() : 0;
}

uint32_t llama_cpu_batch_max(const llama_context * ctx) {
    return ctx ? ctx->cpu_batch_max() : 0;
}

float * llama_get_logits(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_logits();
}

float * llama_get_logits_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    float * res = nullptr;

    res = ctx->get_sampled_logits_ith(i);

    if (!res) {
        res = ctx->get_logits_ith(i);
    }

    return res;
}

float * llama_get_embeddings(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_embeddings();
}

float * llama_get_embeddings_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_embeddings_ith(i);
}

float * llama_get_embeddings_seq(llama_context * ctx, llama_seq_id seq_id) {
    ctx->synchronize();

    return ctx->get_embeddings_seq(seq_id);
}

uint32_t llama_n_spans_max(const llama_context * ctx) {
    return llm_graph_n_spans_max(ctx->get_cparams());
}

float * llama_get_embeddings_pool_span(llama_context * ctx, int32_t span) {
    ctx->synchronize();

    return ctx->get_embeddings_span(span);
}

void llama_set_embeddings_nextn(llama_context * ctx, bool value, bool masked) {
    ctx->set_embeddings_nextn(value, masked);
}

bool llama_set_embeddings_nextn_dev(llama_context * ctx, bool value) {
    return ctx->set_embeddings_nextn_dev(value);
}

bool llama_get_embeddings_nextn_rows(llama_context * ctx, int64_t row0, int64_t n_rows, float * out) {
    return ctx->get_h_nextn_rows(row0, n_rows, out);
}

bool llama_set_embeddings_nextn_rows(llama_context * ctx, int64_t row0, int64_t n_rows, const float * data) {
    return ctx->set_h_nextn_rows(row0, n_rows, data);
}

bool llama_set_ctx_state_src(llama_context * ctx, llama_context * ctx_src) {
    return ctx->set_ctx_state_src(ctx_src);
}

bool llama_set_embeddings_layer_inp_attn(llama_context * ctx, bool value) {
    return ctx->set_embeddings_layer_inp_attn(value);
}

void llama_set_embeddings_layer_inp_dev(llama_context * ctx, bool value) {
    ctx->set_embeddings_layer_inp_dev(value);
}

void llama_set_embeddings_layer_inp_tail(llama_context * ctx, uint32_t tail_len) {
    ctx->set_embeddings_layer_inp_tail(tail_len);
}

int32_t llama_ced_layer_inp_status(
        const llama_context * ctx,
        llama_seq_id seq_id,
        llama_pos * pos_beg_out,
        int32_t * row_beg_out,
        int32_t * n_rows_out) {
    return ctx->ced_layer_inp_status(seq_id, pos_beg_out, row_beg_out, n_rows_out);
}

void llama_ced_clear_layer_inp_status(llama_context * ctx, llama_seq_id seq_id) {
    ctx->ced_clear_layer_inp_status(seq_id);
}

int32_t llama_ced_flush_deferred(struct llama_context * ctx, const llama_seq_id * seqs, int32_t n_seqs) {
    return ctx ? ctx->ced_flush_deferred(seqs, n_seqs) : -1;
}

uint32_t llama_dsv4_swa_rollback_window(const struct llama_context * ctx) {
    return ctx ? ctx->dsv4_swa_rollback_window() : 0;
}

uint32_t llama_dsv4_ced_tail_cap(const struct llama_context * ctx) {
    return ctx ? ctx->dsv4_ced_tail_cap() : 0;
}

uint32_t llama_dsv4_ced_deferred_tokens(const struct llama_context * ctx, llama_seq_id seq_id) {
    return ctx ? ctx->dsv4_ced_deferred_tokens(seq_id) : 0;
}

int32_t llama_dsv4_swa_rollback_prepare(
        struct llama_context * ctx,
        llama_seq_id seq_id,
        llama_pos target_pos,
        llama_pos * replay_start_out) {
    if (!ctx) {
        return -1;
    }
    return ctx->dsv4_swa_rollback_prepare(seq_id, target_pos, replay_start_out);
}

int32_t llama_dsv4_swa_rollback_replay(
        struct llama_context * ctx,
        llama_seq_id seq_id,
        llama_pos target_pos,
        struct llama_batch_ext * batch) {
    if (!ctx || !batch) {
        return -1;
    }
    return ctx->dsv4_swa_rollback_replay(seq_id, target_pos, *batch);
}

bool llama_supports_embd_row(const llama_context * ctx) {
    return ctx->supports_embd_row();
}

void llama_set_embeddings_layer_inp(llama_context * ctx, uint32_t lid, bool value) {
    ctx->set_embeddings_layer_inp(lid, value);
}

void llama_set_nextn_layer_offset(llama_context * ctx, int32_t offset) {
    ctx->set_nextn_layer_offset(offset);
}

llama_memory_t llama_get_memory(const struct llama_context * ctx) {
    if (!ctx) {
        return nullptr;
    }

    return ctx->get_memory();
}

float * llama_get_embeddings_nextn(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_embeddings_nextn();
}

float * llama_get_embeddings_nextn_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_embeddings_nextn_ith(i);
}

float * llama_get_embeddings_layer_inp(llama_context * ctx, uint32_t lid) {
    ctx->synchronize();

    return ctx->get_embeddings_layer_inp(lid);
}

bool llama_set_sampler(llama_context * ctx, llama_seq_id seq_id, llama_sampler * smpl) {
    return ctx->set_sampler(seq_id, smpl);
}

llama_token llama_get_sampled_token_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_token_ith(i);
}

float * llama_get_sampled_probs_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_probs_ith(i);
}

float * llama_get_sampled_logits_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_logits_ith(i);
}

llama_token * llama_get_sampled_candidates_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return const_cast<llama_token *>(ctx->get_sampled_candidates_ith(i));
}

uint32_t llama_get_sampled_candidates_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_candidates_count(i));
}

uint32_t llama_get_sampled_logits_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_logits_count(i));
}

uint32_t llama_get_sampled_probs_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_probs_count(i));
}

struct ggml_cgraph * llama_graph_reserve(
        struct llama_context * ctx,
        uint32_t n_tokens,
        uint32_t n_seqs,
        uint32_t n_outputs) {
    auto memory = ctx->get_memory();
    llama_memory_context_ptr mctx;
    if (memory) {
        mctx = memory->init_full();
    }
    return ctx->graph_reserve(n_tokens, n_seqs, n_outputs, mctx.get());
}

// llama adapter API

int32_t llama_set_adapters_lora(
            llama_context * ctx,
            llama_adapter_lora ** adapters,
            size_t n_adapters,
            float * scales) {
    if (adapters == nullptr || scales == nullptr) {
        GGML_ASSERT(n_adapters == 0 && "invalid llama_set_adapters_lora call");
    }

    ctx->set_adapters_lora(adapters, n_adapters, scales);

    return 0;
}

int32_t llama_set_adapter_cvec(
        llama_context * ctx,
          const float * data,
               size_t   len,
              int32_t   n_embd,
              int32_t   il_start,
              int32_t   il_end) {
    bool res = ctx->set_adapter_cvec(data, len, n_embd, il_start, il_end);

    return res ? 0 : -1;
}

//
// memory
//

void llama_memory_clear(llama_memory_t mem, bool data) {
    if (!mem) {
        return;
    }

    mem->clear(data);
}

bool llama_memory_seq_rm(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1) {
    if (!mem) {
        return true;
    }

    return mem->seq_rm(seq_id, p0, p1);
}

void llama_memory_seq_cp(
        llama_memory_t mem,
          llama_seq_id seq_id_src,
          llama_seq_id seq_id_dst,
             llama_pos p0,
             llama_pos p1) {
    if (!mem) {
        return;
    }

    mem->seq_cp(seq_id_src, seq_id_dst, p0, p1);
}

void llama_memory_seq_keep(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return;
    }

    mem->seq_keep(seq_id);
}

void llama_memory_seq_add(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1,
             llama_pos delta) {
    if (!mem) {
        return;
    }

    mem->seq_add(seq_id, p0, p1, delta);
}

void llama_memory_seq_div(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1,
                   int d) {
    if (!mem) {
        return;
    }

    mem->seq_div(seq_id, p0, p1, d);
}

llama_pos llama_memory_seq_pos_min(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return -1;
    }

    return mem->seq_pos_min(seq_id);
}

llama_pos llama_memory_seq_pos_max(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return -1;
    }

    return mem->seq_pos_max(seq_id);
}

bool llama_memory_seq_state_end(llama_memory_t mem, llama_seq_id seq_id, llama_pos p1) {
    return mem && mem->set_state_end(seq_id, p1);
}

int32_t llama_memory_seq_stream(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return -1;
    }

    return mem->seq_stream(seq_id);
}

void llama_memory_seq_stream_swap(
        llama_memory_t mem,
          llama_seq_id seq_id_a,
          llama_seq_id seq_id_b) {
    if (!mem) {
        return;
    }

    mem->seq_stream_swap(seq_id_a, seq_id_b);
}

void llama_seq_stream_swap(
        llama_context * ctx,
         llama_seq_id   seq_id_a,
         llama_seq_id   seq_id_b) {
    if (ctx) {
        ctx->seq_stream_swap(seq_id_a, seq_id_b);
    }
}

void llama_seq_cp(
        llama_context * ctx,
         llama_seq_id   seq_id_src,
         llama_seq_id   seq_id_dst,
            llama_pos   p0,
            llama_pos   p1) {
    if (ctx) {
        ctx->seq_cp(seq_id_src, seq_id_dst, p0, p1);
    }
}

bool llama_memory_is_sparse(llama_memory_t mem) {
    return mem && mem->is_sparse();
}

bool llama_memory_can_shift(llama_memory_t mem) {
    if (!mem) {
        return false;
    }

    return mem->get_can_shift();
}

// llama state API

// Returns the *actual* size of the state.
// Intended to be used when saving to state to a buffer.
size_t llama_state_get_size(llama_context * ctx) {
    return ctx->state_get_size();
}

size_t llama_state_get_data(llama_context * ctx, uint8_t * dst, size_t size) {
    ctx->synchronize();

    return ctx->state_get_data(dst, size);
}

// Sets the state reading from the specified source address
size_t llama_state_set_data(llama_context * ctx, const uint8_t * src, size_t size) {
    ctx->synchronize();

    return ctx->state_set_data(src, size);
}

bool llama_state_load_file(llama_context * ctx, const char * path_session, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    ctx->synchronize();

    try {
        return ctx->state_load_file(path_session, tokens_out, n_token_capacity, n_token_count_out);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading session file: %s\n", __func__, err.what());
        return false;
    }
}

bool llama_state_save_file(llama_context * ctx, const char * path_session, const llama_token * tokens, size_t n_token_count) {
    ctx->synchronize();

    try {
        return ctx->state_save_file(path_session, tokens, n_token_count);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving session file: %s\n", __func__, err.what());
        return false;
    }
}

size_t llama_state_seq_get_size(llama_context * ctx, llama_seq_id seq_id) {
    return llama_state_seq_get_size_ext(ctx, seq_id, 0);
}

size_t llama_state_seq_get_data(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id) {
    return llama_state_seq_get_data_ext(ctx, dst, size, seq_id, 0);
}

size_t llama_state_seq_set_data(llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id seq_id) {
    return llama_state_seq_set_data_ext(ctx, src, size, seq_id, 0);
}

size_t llama_state_seq_get_size_ext(llama_context * ctx, llama_seq_id seq_id, llama_state_seq_flags flags) {
    return ctx->state_seq_get_size(seq_id, flags);
}

size_t llama_state_seq_get_data_ext(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags) {
    ctx->synchronize();

    return ctx->state_seq_get_data(seq_id, dst, size, flags);
}
size_t llama_state_seq_set_data_ext(llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags) {
    ctx->synchronize();

    return ctx->state_seq_set_data(seq_id, src, size, flags);
}

size_t llama_state_seq_save_file(llama_context * ctx, const char * filepath, llama_seq_id seq_id, const llama_token * tokens, size_t n_token_count) {
    ctx->synchronize();

    try {
        return ctx->state_seq_save_file(seq_id, filepath, tokens, n_token_count);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving sequence state file: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_state_seq_load_file(llama_context * ctx, const char * filepath, llama_seq_id dest_seq_id, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    ctx->synchronize();

    try {
        return ctx->state_seq_load_file(dest_seq_id, filepath, tokens_out, n_token_capacity, n_token_count_out);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading sequence state file: %s\n", __func__, err.what());
        return 0;
    }
}

// compat: llama_batch -> llama_batch_ext -> encode/decode

int llama_context::encode(const llama_batch & batch_inp) {
    llama_batch_compat compat(this, batch_inp, model.hparams.n_embd_inp_enc());
    return encode(*compat.batch_ext);
}

int llama_context::decode(const llama_batch & batch_inp) {
    llama_batch_compat compat(this, batch_inp);
    return decode(*compat.batch_ext);
}

///

int32_t llama_encode(
        llama_context * ctx,
          llama_batch   batch) {
    const int ret = ctx->encode(batch);
    if (ret != 0) {
        LLAMA_LOG_ERROR("%s: failed to encode, ret = %d\n", __func__, ret);
    }

    return ret;
}

int32_t llama_decode(
        llama_context * ctx,
          llama_batch   batch) {
    const int ret = ctx->decode(batch);
    if (ret != 0 && ret != 1) {
        LLAMA_LOG_ERROR("%s: failed to decode, ret = %d\n", __func__, ret);
    }

    return ret;
}

//
// perf
//

llama_perf_context_data llama_perf_context(const llama_context * ctx) {
    llama_perf_context_data data = {};

    if (ctx == nullptr) {
        return data;
    }

    data = ctx->perf_get_data();

    return data;
}

void llama_perf_context_print(const llama_context * ctx) {
    const auto data = llama_perf_context(ctx);

    const double t_end_ms = 1e-3 * ggml_time_us();

    LLAMA_LOG_INFO("%s:        load time = %10.2f ms\n", __func__, data.t_load_ms);
    LLAMA_LOG_INFO("%s: prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
            __func__, data.t_p_eval_ms, data.n_p_eval, data.t_p_eval_ms / data.n_p_eval, 1e3 / data.t_p_eval_ms * data.n_p_eval);
    LLAMA_LOG_INFO("%s:        eval time = %10.2f ms / %5d runs   (%8.2f ms per token, %8.2f tokens per second)\n",
            __func__, data.t_eval_ms, data.n_eval, data.t_eval_ms / data.n_eval, 1e3 / data.t_eval_ms * data.n_eval);
    LLAMA_LOG_INFO("%s:       total time = %10.2f ms / %5d tokens\n", __func__, (t_end_ms - data.t_start_ms), (data.n_p_eval + data.n_eval));
    LLAMA_LOG_INFO("%s:    graphs reused = %10d\n", __func__, data.n_reused);
    LLAMA_LOG_INFO("%s:   graph reallocs = %10d    / %5d        (same size) / (changed size)\n", __func__, data.n_reallocs_same, data.n_reallocs_diff);
}

void llama_perf_context_reset(llama_context * ctx) {
    ctx->perf_reset();
}

//
// training
//

bool llama_opt_param_filter_all(const struct ggml_tensor * tensor, void * userdata) {
    GGML_UNUSED(tensor);
    GGML_UNUSED(userdata);
    return true;
}

void llama_opt_init(struct llama_context * ctx, struct llama_model * model, struct llama_opt_params lopt_params) {
    ctx->opt_init(model, lopt_params);
}

void llama_opt_epoch(
        struct llama_context    * ctx,
        ggml_opt_dataset_t        dataset,
        ggml_opt_result_t         result_train,
        ggml_opt_result_t         result_eval,
        int64_t                   idata_split,
        ggml_opt_epoch_callback   callback_train,
        ggml_opt_epoch_callback   callback_eval) {
    ctx->opt_epoch(
        dataset,
        result_train,
        result_eval,
        idata_split,
        callback_train,
        callback_eval);
}

int32_t llama_process(llama_context * ctx, llama_process_type type, llama_batch_ext * batch) {
    switch (type) {
        case LLAMA_PROCESS_TYPE_ENCODE: return ctx->encode(*batch);
        case LLAMA_PROCESS_TYPE_DECODE: return ctx->decode(*batch);
    }
    return -1;
}

//
// ext
//

int32_t llama_decode_startup_probe(llama_context * ctx, llama_batch_ext * batch) {
    return ctx->decode(*batch, true);
}

llama_memory_breakdown llama_get_memory_breakdown(const struct llama_context * ctx) {
    return ctx->memory_breakdown();
}

bool llama_kv_grow_due(const struct llama_context * ctx, llama_seq_id seq_id) {
    return ctx->kv_grow_due(seq_id);
}

void llama_memory_flush(struct llama_context * ctx) {
    if (ctx) {
        ctx->memory_update(false);
        ctx->synchronize();
    }
}

bool llama_kv_can_grow(const struct llama_context * ctx) {
    const llama_memory_t mem = ctx->get_memory();
    return mem && mem->get_can_cap();
}

llama_test_moe_cache_borrow_info llama_test_get_moe_cache_borrow_info(const struct llama_context * ctx, ggml_backend_dev_t dev) {
    return ctx->moe_cache_borrow_info(dev);
}

size_t llama_get_moe_cache_borrow_size(const struct llama_context * ctx, ggml_backend_dev_t dev) {
    return ctx->moe_cache_borrow_size(dev);
}

bool llama_get_compute_shareable(const struct llama_context * ctx) {
    return ctx->sched_shareable();
}

llama_context * llama_get_ctx_other(struct llama_context * ctx) {
    return ctx->get_cparams().ctx_other;
}
