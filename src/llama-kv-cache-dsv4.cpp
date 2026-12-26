#include "llama-kv-cache-dsv4.h"

#include "ggml-backend.h"
#include "llama-impl.h"
#include "llama-batch.h"
#include "llama-io.h"
#include "llama-model.h"
#ifdef LLAMA_PLAYGROUND
#include "llama-playground.h"
#endif

#include <algorithm>
#include <cassert>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>

static constexpr uint32_t DSV4_CSA_RATIO = 4;
static constexpr uint32_t DSV4_HCA_RATIO = 128;

static constexpr uint32_t DSV4_STATE_MAGIC         = 0x34565344; // DSV4
static constexpr uint32_t DSV4_STATE_VERSION       = 1;
static constexpr uint32_t DSV4_STATE_VERSION_CED   = 2;
static constexpr uint32_t DSV4_STATE_MODE_FULL     = 0;
static constexpr uint32_t DSV4_STATE_MODE_PARTIAL  = 1;
static constexpr uint32_t DSV4_K_CACHE_STATE_VER       = 2;
static constexpr uint32_t DSV4_K_CACHE_STATE_VER_NVFP4 = 3;
static constexpr uint32_t DSV4_COMP_STATE_VER          = 1;

bool llama_dsv41_ced_env_enabled() {
    const char * v = getenv("LLAMA_DSV41_CED");
    return !v || atoi(v) != 0;
}

bool llama_dsv41_swa_rollback_env_enabled() {
    const char * v = getenv("LLAMA_DSV41_SWA_ROLLBACK");
    return !v || atoi(v) != 0;
}

static uint32_t dsv4_comp_size(uint32_t kv_size, uint32_t ratio) {
    return std::max<uint32_t>(1, (kv_size + ratio - 1)/ratio);
}

static void dsv4_clear_tensor_stream(ggml_tensor * tensor, uint32_t stream, uint32_t n_rows = UINT32_MAX) {
    GGML_ASSERT(ggml_is_contiguous(tensor));
    GGML_ASSERT(tensor->ne[3] == 1);
    GGML_ASSERT(stream < (uint32_t) tensor->ne[2]);

    if (n_rows == 0) {
        return;
    }
    const size_t stream_size = n_rows < (uint32_t) tensor->ne[1] ? (size_t) n_rows*tensor->nb[1] : tensor->nb[2];
    ggml_backend_tensor_memset(tensor, 0, stream*tensor->nb[2], stream_size);
}

static uint32_t dsv4_state_n_used_k_rows(llama_pos pos_max, uint32_t ratio, uint32_t kv_size) {
    if (pos_max < 0) {
        return 0;
    }

    const uint64_t n_rows = ((uint64_t) pos_max + 1)/ratio;

    return (uint32_t) std::min<uint64_t>(kv_size, n_rows);
}

// seq_map: the stream of each sequence (llama_memory_i::seq_stream_swap)
static int64_t dsv4_stream_offset(const std::vector<uint32_t> & seq_map, uint32_t n_stream, llama_seq_id seq_id, uint32_t size) {
    if (n_stream <= 1) {
        return 0;
    }
    if (seq_id < 0 || (uint32_t) seq_id >= n_stream || (size_t) seq_id >= seq_map.size()) {
        throw std::runtime_error("DSV4 sequence id out of stream range");
    }

    return (int64_t) seq_map[seq_id]*size;
}

static bool dsv4_ubatch_has_coupled(const llama_ubatch & ubatch) {
    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        if (ubatch.n_seq_id[i] > 1) {
            return true;
        }
    }

    return false;
}

static bool dsv4_token_has_seq(const llama_ubatch & ubatch, uint32_t i, llama_seq_id seq_id) {
    for (int32_t s = 0; s < ubatch.n_seq_id[i]; ++s) {
        if (ubatch.seq_id[i][s] == seq_id) {
            return true;
        }
    }

    return false;
}

static llama_ubatch dsv4_build_raw_write_ubatch(const llama_ubatch & ubatch) {
    if (!dsv4_ubatch_has_coupled(ubatch)) {
        return ubatch;
    }
    ASSERT_EMBD_OR_TOKEN(ubatch);
    if (ubatch.embd) {
        throw std::runtime_error("DSV4 coupled embedding ubatches are not supported");
    }

    std::vector<uint32_t> counts(ubatch.n_seqs_unq, 0);
    uint32_t n_tokens = 0;
    for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
        const llama_seq_id seq_id = ubatch.seq_id_unq[s];
        for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
            if (dsv4_token_has_seq(ubatch, i, seq_id)) {
                ++counts[s];
                ++n_tokens;
            }
        }
    }

    if (n_tokens == 0) {
        return ubatch;
    }

    const uint32_t n_seq_tokens = counts[0];
    for (uint32_t s = 1; s < counts.size(); ++s) {
        if (counts[s] != n_seq_tokens) {
            throw std::runtime_error("DSV4 coupled raw writes require equal sequence lengths");
        }
    }

    auto data = std::make_shared<llama_ubatch::data_t>();
    data->pos.resize((size_t) n_tokens*ubatch.n_pos);
    data->n_seq_id.reserve(n_tokens);
    data->seq_id.reserve(n_tokens);
    data->seq_id_data.reserve(n_tokens);
    data->seq_id_unq.assign(ubatch.seq_id_unq, ubatch.seq_id_unq + ubatch.n_seqs_unq);
    data->seq_idx.assign(LLAMA_MAX_SEQ, -1);
    data->output.assign(n_tokens, 0);
    if (ubatch.token) {
        data->token.reserve(n_tokens);
    }

    for (uint32_t s = 0; s < data->seq_id_unq.size(); ++s) {
        data->seq_idx[data->seq_id_unq[s]] = s;
    }

    for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
        const llama_seq_id seq_id = ubatch.seq_id_unq[s];
        for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
            if (!dsv4_token_has_seq(ubatch, i, seq_id)) {
                continue;
            }

            const uint32_t dst = data->n_seq_id.size();
            if (ubatch.token) {
                data->token.push_back(ubatch.token[i]);
            }
            for (uint32_t p = 0; p < ubatch.n_pos; ++p) {
                data->pos[(size_t) p*n_tokens + dst] = ubatch.pos[(size_t) p*ubatch.n_tokens + i];
            }
            data->n_seq_id.push_back(1);
            data->seq_id_data.push_back(seq_id);
        }
    }

    for (uint32_t i = 0; i < n_tokens; ++i) {
        data->seq_id.push_back(&data->seq_id_data[i]);
    }

    llama_ubatch res {
        /*.b_equal_seqs =*/ true,
        /*.n_tokens     =*/ n_tokens,
        /*.n_seq_tokens =*/ n_seq_tokens,
        /*.n_seqs       =*/ ubatch.n_seqs_unq,
        /*.n_seqs_unq   =*/ ubatch.n_seqs_unq,
        /*.n_pos        =*/ ubatch.n_pos,
        /*.token        =*/ data->token.empty() ? nullptr : data->token.data(),
        /*.embd         =*/ nullptr,
        /*.embd_state   =*/ nullptr,
        /*.embd_row     =*/ nullptr,
        /*.pos          =*/ data->pos.data(),
        /*.n_seq_id     =*/ data->n_seq_id.data(),
        /*.seq_id       =*/ data->seq_id.data(),
        /*.seq_id_unq   =*/ data->seq_id_unq.data(),
        /*.seq_idx      =*/ data->seq_idx.data(),
        /*.output       =*/ data->output.data(),
        /*.type         =*/ nullptr,
        /*.span         =*/ nullptr,
        /*.span_type    =*/ nullptr,
        /*.attn_scope   =*/ nullptr,
        /*.data         =*/ data,
    };

    return res;
}

static std::vector<llama_ubatch> dsv4_build_raw_write_ubatches(const std::vector<llama_ubatch> & ubatches) {
    std::vector<llama_ubatch> res;
    res.reserve(ubatches.size());
    for (const llama_ubatch & ubatch : ubatches) {
        res.push_back(dsv4_build_raw_write_ubatch(ubatch));
    }
    return res;
}

static llama_ubatch dsv4_build_base_replay_ubatch(
        const llama_ubatch & ubatch,
        const std::vector<llama_pos> & replay_cutoff) {
    const uint32_t ns = ubatch.n_seqs_unq;
    if (ns == 0 || ubatch.n_tokens == 0) {
        return {};
    }

    std::vector<std::vector<uint32_t>> seq_idxs(ns);
    uint32_t L_new = 0;
    for (uint32_t s = 0; s < ns; ++s) {
        const llama_seq_id sid = ubatch.seq_id_unq[s];
        const llama_pos rc = (sid >= 0 && (size_t) sid < replay_cutoff.size()) ? replay_cutoff[sid] : -1;
        for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
            if (!ubatch.is_pad(i) && dsv4_token_has_seq(ubatch, i, sid)) {
                if (rc < 0 || ubatch.pos[i] > rc) {
                    seq_idxs[s].push_back(i);
                }
            }
        }
        L_new = std::max<uint32_t>(L_new, (uint32_t) seq_idxs[s].size());
    }

    if (L_new == 0) {
        return {};
    }

    const uint32_t n_tok = L_new * ns;
    auto data = std::make_shared<llama_ubatch::data_t>();
    data->pos.assign((size_t) n_tok * ubatch.n_pos, 0);
    data->n_seq_id.assign(n_tok, 1);
    data->seq_id_data.resize(n_tok);
    data->seq_id.resize(n_tok);
    data->seq_id_unq.assign(ubatch.seq_id_unq, ubatch.seq_id_unq + ns);
    data->seq_idx.assign(LLAMA_MAX_SEQ, -1);
    data->output.assign(n_tok, 0);
    if (ubatch.token) {
        data->token.assign(n_tok, 0);
    }
    if (ubatch.type) {
        data->type.assign(n_tok, 0);
    }

    bool any_pad = false;
    data->pad.assign(n_tok, 0);
    for (uint32_t s = 0; s < ns; ++s) {
        const llama_seq_id sid = data->seq_id_unq[s];
        data->seq_idx[sid] = (int32_t) s;
        for (uint32_t r = 0; r < L_new; ++r) {
            const uint32_t dst = s * L_new + r;
            data->seq_id_data[dst] = sid;
            data->seq_id[dst]      = &data->seq_id_data[dst];
            if (r < seq_idxs[s].size()) {
                const uint32_t src = seq_idxs[s][r];
                if (ubatch.token) {
                    data->token[dst] = ubatch.token[src];
                }
                if (ubatch.type) {
                    data->type[dst] = ubatch.type[src];
                }
                for (uint32_t p = 0; p < ubatch.n_pos; ++p) {
                    data->pos[(size_t) p * n_tok + dst] = ubatch.pos[(size_t) p * ubatch.n_tokens + src];
                }
            } else {
                data->pad[dst] = 1;
                any_pad = true;
            }
        }
    }
    if (!any_pad) {
        data->pad.clear();
    }

    llama_ubatch res {
        /*.b_equal_seqs =*/ true,
        /*.n_tokens     =*/ n_tok,
        /*.n_seq_tokens =*/ L_new,
        /*.n_seqs       =*/ ns,
        /*.n_seqs_unq   =*/ ns,
        /*.n_pos        =*/ ubatch.n_pos,
        /*.token        =*/ data->token.empty() ? nullptr : data->token.data(),
        /*.embd         =*/ nullptr,
        /*.embd_state   =*/ nullptr,
        /*.embd_row     =*/ nullptr,
        /*.pos          =*/ data->pos.data(),
        /*.n_seq_id     =*/ data->n_seq_id.data(),
        /*.seq_id       =*/ data->seq_id.data(),
        /*.seq_id_unq   =*/ data->seq_id_unq.data(),
        /*.seq_idx      =*/ data->seq_idx.data(),
        /*.output       =*/ data->output.data(),
        /*.type         =*/ data->type.empty() ? nullptr : data->type.data(),
        /*.span         =*/ nullptr,
        /*.span_type    =*/ nullptr,
        /*.attn_scope   =*/ nullptr,
        /*.data         =*/ data,
        /*.pad          =*/ data->pad.empty() ? nullptr : data->pad.data(),
    };

    return res;
}

static bool dsv4_batch_has_coupled(const llama_batch & batch) {
    if (!batch.n_seq_id) {
        return false;
    }

    for (int32_t i = 0; i < batch.n_tokens; ++i) {
        if (batch.n_seq_id[i] > 1) {
            return true;
        }
    }

    return false;
}

static int64_t dsv4_comp_graph_n_stream(const llama_ubatch & ubatch, uint32_t n_stream) {
    // Coupled sequence sets must stay in one graph stream because their
    // compressed state is shared. Independent per-seq state can fan out.
    if (n_stream <= 1 || ubatch.n_seqs_unq <= 1 || dsv4_ubatch_has_coupled(ubatch)) {
        return 1;
    }

    return ubatch.n_seqs_unq;
}

static void dsv4_state_src_stream_range(
        const std::vector<uint32_t> & seq_map,
        uint32_t       n_stream,
        llama_seq_id   seq_id,
        uint32_t     & s0,
        uint32_t     & ns) {
    if (seq_id >= 0 && n_stream > 1) {
        if ((uint32_t) seq_id >= n_stream || (size_t) seq_id >= seq_map.size()) {
            throw std::runtime_error("DSV4 state sequence id out of stream range");
        }

        s0 = seq_map[seq_id];
        ns = 1;
        return;
    }

    s0 = 0;
    ns = seq_id >= 0 ? 1 : n_stream;
}

static void dsv4_state_dst_stream_range(
        const std::vector<uint32_t> & seq_map,
        uint32_t       n_stream,
        llama_seq_id   seq_id,
        uint32_t       ns,
        uint32_t     & s0) {
    if (seq_id >= 0) {
        if (ns != 1) {
            throw std::runtime_error("DSV4 sequence state stream count mismatch");
        }
        if (n_stream > 1 && ((uint32_t) seq_id >= n_stream || (size_t) seq_id >= seq_map.size())) {
            throw std::runtime_error("DSV4 state sequence id out of stream range");
        }

        s0 = n_stream > 1 ? seq_map[seq_id] : 0;
        return;
    }

    if (ns != n_stream) {
        throw std::runtime_error("DSV4 full state stream count mismatch");
    }

    s0 = 0;
}

static void dsv4_state_write_tensor_streams(
        llama_io_write_i & io,
        ggml_tensor      * tensor,
        uint32_t           tensor_rows,
        uint32_t           n_rows,
        uint32_t           s0,
        uint32_t           ns,
        const std::vector<uint32_t> * stream_ids = nullptr,
        const llama_kv_cache * kv = nullptr) {
    const int32_t  type_i   = (int32_t) tensor->type;
    const uint64_t ne0      = tensor->ne[0];
    const uint64_t rows     = n_rows;
    const uint64_t row_size = ggml_row_size(tensor->type, tensor->ne[0]);

    if (n_rows > tensor_rows) {
        throw std::runtime_error("DSV4 state tensor row count exceeds storage");
    }

    io.write(&type_i,   sizeof(type_i));
    io.write(&ne0,      sizeof(ne0));
    io.write(&rows,     sizeof(rows));
    io.write(&row_size, sizeof(row_size));

    const size_t stream_stride = tensor->nb[2];
    const size_t size          = (size_t) n_rows*row_size;
    if (size == 0) {
        return;
    }

    if (stream_ids && stream_ids->size() != ns) {
        throw std::runtime_error("DSV4 state tensor stream map size mismatch");
    }

    for (uint32_t s = 0; s < ns; ++s) {
        const uint32_t stream = stream_ids ? (*stream_ids)[s] : s0 + s;
        if ((int64_t) stream >= tensor->ne[2]) {
            throw std::runtime_error("DSV4 state tensor stream out of range");
        }
        const size_t offset = (size_t) stream*stream_stride;
        if (kv && kv->is_sparse()) {
            const uint32_t mapped_rows = std::min(n_rows, kv->get_stream_cap(stream));
            const size_t mapped_bytes = (size_t) mapped_rows*row_size;
            if (mapped_bytes > 0) {
                io.write_tensor(tensor, offset, mapped_bytes);
            }
            if (size > mapped_bytes) {
                size_t rem = size - mapped_bytes;
                std::vector<uint8_t> zeros(std::min<size_t>(rem, 65536), 0);
                while (rem > 0) {
                    const size_t chunk = std::min(rem, zeros.size());
                    io.write(zeros.data(), chunk);
                    rem -= chunk;
                }
            }
        } else {
            io.write_tensor(tensor, offset, size);
        }
    }
}

static void dsv4_state_read_tensor_streams(
        llama_io_read_i & io,
        ggml_tensor     * tensor,
        uint32_t          tensor_rows,
        uint32_t          n_rows,
        uint32_t          s0,
        uint32_t          ns) {
    int32_t  type_i_ref;
    uint64_t ne0_ref;
    uint64_t rows_ref;
    uint64_t row_size_ref;

    io.read(&type_i_ref,   sizeof(type_i_ref));
    io.read(&ne0_ref,      sizeof(ne0_ref));
    io.read(&rows_ref,     sizeof(rows_ref));
    io.read(&row_size_ref, sizeof(row_size_ref));

    const int32_t  type_i   = (int32_t) tensor->type;
    const uint64_t ne0      = tensor->ne[0];
    const uint64_t rows     = n_rows;
    const uint64_t row_size = ggml_row_size(tensor->type, tensor->ne[0]);

    if (type_i != type_i_ref || ne0 != ne0_ref || rows != rows_ref || row_size != row_size_ref) {
        throw std::runtime_error("DSV4 state tensor metadata mismatch");
    }
    if (n_rows > tensor_rows) {
        throw std::runtime_error("DSV4 state tensor row count exceeds storage");
    }

    const size_t stream_stride = tensor->nb[2];
    const size_t size          = (size_t) n_rows*row_size;
    if (size == 0) {
        return;
    }

    for (uint32_t s = 0; s < ns; ++s) {
        const size_t offset = (size_t) (s0 + s)*stream_stride;
        io.read_tensor(tensor, offset, size);
    }
}

// serialized compressed-KV layers: all except per-device mirrors (kv_src[il] != il), refilled from their source on read
static std::vector<uint32_t> dsv4_k_cache_state_layers(const llama_kv_cache * kv, const std::vector<int32_t> & kv_src) {
    std::vector<uint32_t> res;
    for (uint32_t il : kv->get_layer_ids()) {
        if (kv_src[il] == (int32_t) il) {
            res.push_back(il);
        }
    }
    return res;
}

static void dsv4_state_write_k_cache(
        llama_io_write_i    & io,
        const llama_kv_cache * kv,
        llama_seq_id          seq_id,
        llama_state_seq_flags flags,
        uint32_t              n_rows,
        const std::vector<int32_t> & kv_src) {
    GGML_UNUSED(flags);

    uint32_t s0;
    uint32_t ns;
    const auto & seq_map = kv->get_seq_to_stream();
    dsv4_state_src_stream_range(seq_map, kv->get_n_stream(), seq_id, s0, ns);

    std::vector<uint32_t> stream_ids;
    if (seq_id < 0 && kv->get_n_stream() > 1) {
        stream_ids.resize(ns);
        for (uint32_t s = 0; s < ns; ++s) {
            stream_ids[s] = seq_map[s];
        }
    }

    // mirrors are never serialized, so the state format does not depend on the split
    const auto layer_ids = dsv4_k_cache_state_layers(kv, kv_src);
    const bool is_nvfp4 = !layer_ids.empty() && kv->get_k_storage(layer_ids[0])->type == GGML_TYPE_NVFP4;
    const uint32_t version = is_nvfp4 ? DSV4_K_CACHE_STATE_VER_NVFP4 : DSV4_K_CACHE_STATE_VER;
    const uint32_t kv_size = kv->get_size();
    const uint32_t n_layer = layer_ids.size();

    if (n_rows > kv_size) {
        throw std::runtime_error("DSV4 K-cache state row count exceeds cache size");
    }

    io.write(&version, sizeof(version));
    io.write(&n_rows,  sizeof(n_rows));
    io.write(&ns,      sizeof(ns));
    io.write(&n_layer, sizeof(n_layer));

    for (uint32_t il : layer_ids) {
        io.write(&il, sizeof(il));
        dsv4_state_write_tensor_streams(io, kv->get_k_storage(il), kv_size, n_rows, s0, ns,
                stream_ids.empty() ? nullptr : &stream_ids, kv);
    }
}

static void dsv4_state_read_k_cache(
        llama_io_read_i  & io,
        llama_kv_cache   * kv,
        llama_seq_id       seq_id,
        llama_state_seq_flags flags,
        const std::vector<int32_t> & kv_src) {
    GGML_UNUSED(flags);

    uint32_t version;
    uint32_t n_rows_ref;
    uint32_t ns;
    uint32_t n_layer_ref;

    io.read(&version,     sizeof(version));
    io.read(&n_rows_ref,  sizeof(n_rows_ref));
    io.read(&ns,          sizeof(ns));
    io.read(&n_layer_ref, sizeof(n_layer_ref));

    const auto layer_ids = dsv4_k_cache_state_layers(kv, kv_src);
    const bool is_nvfp4 = !layer_ids.empty() && kv->get_k_storage(layer_ids[0])->type == GGML_TYPE_NVFP4;
    if (is_nvfp4 ? version != DSV4_K_CACHE_STATE_VER_NVFP4 : (version != 1 && version != DSV4_K_CACHE_STATE_VER)) {
        throw std::runtime_error("DSV4 K-cache state version mismatch");
    }

    const uint32_t kv_size = kv->get_size();
    if (version == 1 && n_rows_ref != kv_size) {
        LLAMA_LOG_INFO("kv size ref %d kv %d\n", n_rows_ref, kv_size);
        throw std::runtime_error("DSV4 K-cache state size mismatch");
    }
    if (n_rows_ref > kv_size) {
        LLAMA_LOG_INFO("kv rows ref %d kv %d\n", n_rows_ref, kv_size);
        throw std::runtime_error("DSV4 K-cache state size mismatch");
    }

    uint32_t s0;
    dsv4_state_dst_stream_range(kv->get_seq_to_stream(), kv->get_n_stream(), seq_id, ns, s0);

    if (kv->is_sparse() && n_rows_ref > 0) {
        std::vector<uint32_t> caps(kv->get_n_stream(), 0);
        for (uint32_t st = 0; st < kv->get_n_stream(); ++st) {
            caps[st] = kv->get_stream_cap(st);
        }
        for (uint32_t d = 0; d < ns; ++d) {
            caps[s0 + d] = std::max(caps[s0 + d], n_rows_ref);
        }
        if (!llama_memory_map(*kv, caps)) {
            throw std::runtime_error("failed to map sparse KV cache for state read");
        }
    }

    if (n_layer_ref != layer_ids.size()) {
        throw std::runtime_error("DSV4 K-cache layer count mismatch");
    }

    for (uint32_t il : layer_ids) {
        uint32_t il_ref;
        io.read(&il_ref, sizeof(il_ref));
        if (il_ref != il) {
            throw std::runtime_error("DSV4 K-cache layer id mismatch");
        }

        dsv4_state_read_tensor_streams(io, kv->get_k_storage(il), kv_size, n_rows_ref, s0, ns);
    }
}

static std::string dsv4_plan_positions(const std::vector<int32_t> & values) {
    std::ostringstream ss;
    ss << "[";
    for (size_t i = 0; i < values.size(); ++i) {
        if (i > 0) {
            ss << ", ";
        }
        ss << values[i];
    }
    ss << "]";
    return ss.str();
}

static llama_kv_cache_dsv4_context::comp_plan dsv4_build_comp_plan(
        const llama_ubatch & ubatch,
        uint32_t ratio,
        bool overlap,
        bool pad_blocks,
        uint32_t state_size,
        uint32_t kv_size,
        uint32_t n_stream,
        uint32_t n_rs_seq,
        const std::vector<uint32_t> & rs_idx,
        const std::vector<uint32_t> & seq_map,
        const llama_kv_cache * kv,
        const std::vector<llama_pos> & replay_cutoff) {
    llama_kv_cache_dsv4_context::comp_plan plan;
    plan.n_visible.resize(ubatch.n_tokens);
    plan.n_stream = dsv4_comp_graph_n_stream(ubatch, n_stream);

    // n_stream is the persistent cache/state layout; plan.n_stream is the
    // graph view for this ubatch and can be a subset of those streams.
    if (n_stream <= 1 && ubatch.n_seqs_unq > 1) {
        throw std::runtime_error("DSV4 single compressed stream cannot serve multiple sequences");
    }

    const int64_t  state_rows = (int64_t) state_size*n_stream;
    const uint32_t kv_stride  = kv ? kv->get_stride() : kv_size;

    struct persist_row {
        int32_t dst;
        int32_t src;
        llama_pos pos;
    };

    std::vector<persist_row> persist_rows;

    // For the overlap compressor, build_overlap_compressed_kv_from_state() consumes
    // state_read_idxs as two contiguous halves: the first ratio*n_blocks entries are
    // the "previous-window" gather indices for every block, followed by the
    // "current-window" indices for every block. Collect them separately here and
    // append cur after prev once the loop has visited all completed blocks
    std::vector<int32_t> overlap_prev_reads;
    std::vector<int32_t> overlap_cur_reads;

    std::map<std::pair<llama_seq_id, llama_pos>, int64_t> curr_token_idx_map;
    std::map<llama_seq_id, uint32_t> state_write_counts;

    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        if (ubatch.is_pad(i)) {
            continue;
        }
        for (int32_t s = 0; s < ubatch.n_seq_id[i]; ++s) {
            curr_token_idx_map[std::make_pair(ubatch.seq_id[i][s], ubatch.pos[i])] = i;
        }
    }

    const auto state_source_idx = [&](llama_seq_id seq_id, llama_pos pos) -> int32_t {
        if (pos < 0) {
            // The overlap compressor needs a zero/-inf source for the first
            // block's previous half. The graph appends that row after the
            // current-ubatch scratch rows.
            return (int32_t) (state_rows + ubatch.n_tokens);
        }

        const auto key = std::make_pair(seq_id, pos);
        if (curr_token_idx_map.find(key) != curr_token_idx_map.end()) {
            return (int32_t) (state_rows + curr_token_idx_map.at(key));
        }

        const int64_t stream_off = dsv4_stream_offset(seq_map, n_stream, seq_id, state_size);
        return (int32_t) (stream_off + pos%state_size);
    };

    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        const llama_pos pos = ubatch.pos[i];

        if (pos < 0) {
            continue;
        }

        plan.state_pos.push_back((int32_t) (pos%ratio));

        const int64_t n_visible = (int64_t) (pos + 1)/ratio;
        plan.n_visible[i] = (int32_t) n_visible;
        plan.n_kv = std::max(plan.n_kv, n_visible);

        // a padding row reads like its twin, but persists no state and completes no block
        if (ubatch.is_pad(i)) {
            continue;
        }

        for (int32_t s = 0; s < ubatch.n_seq_id[i]; ++s) {
            const llama_seq_id seq_id = ubatch.seq_id[i][s];
            const int64_t stream_off = dsv4_stream_offset(seq_map, n_stream, seq_id, state_size);
            const int32_t state_idx = (int32_t) (stream_off + pos%state_size);

            const auto it = std::find_if(persist_rows.begin(), persist_rows.end(),
                    [state_idx](const persist_row & row) {
                        return row.dst == state_idx;
                    });
            if (it == persist_rows.end()) {
                persist_rows.push_back({ state_idx, (int32_t) i, pos });
            } else if (pos > it->pos) {
                it->src = (int32_t) i;
                it->pos = pos;
            }

            const bool is_replay = seq_id >= 0 && (size_t) seq_id < replay_cutoff.size() &&
                replay_cutoff[seq_id] >= 0 && pos <= replay_cutoff[seq_id];
            if (is_replay || (pos + 1) % ratio != 0) {
                continue;
            }

            const llama_pos source_start = pos + 1 - ratio;
            const int64_t cache_off = dsv4_stream_offset(seq_map, n_stream, seq_id, kv_stride);

            plan.state_write_idxs.push_back(cache_off + pos/ratio);
            plan.state_write_pos.push_back((int32_t) source_start);
            ++state_write_counts[seq_id];

            if (overlap) {
                const llama_pos prev_start = source_start - ratio;

                for (uint32_t j = 0; j < ratio; ++j) {
                    overlap_prev_reads.push_back(state_source_idx(seq_id, prev_start + j));
                }
                for (uint32_t j = 0; j < ratio; ++j) {
                    overlap_cur_reads.push_back(state_source_idx(seq_id, source_start + j));
                }
            } else {
                for (uint32_t j = 0; j < ratio; ++j) {
                    plan.state_read_idxs.push_back(state_source_idx(seq_id, source_start + j));
                }
            }
        }
    }

    const auto dummy_row_for = [&](llama_seq_id seq_id) -> int64_t {
        const uint32_t strm = n_stream > 1 ? seq_map[seq_id] : 0;
        const uint32_t cap  = (kv && kv->is_sparse()) ? kv->get_stream_cap(strm) : kv_size;
        GGML_ASSERT(cap > 0);
#ifdef LLAMA_PLAYGROUND
        if (const int64_t n_rows = llama_playground::get().own_rows; n_rows > 0) {
            return std::min<int64_t>(cap, n_rows) - 1; // the KV of a repeated layer can be shorter
        }
#endif
        return (int64_t) cap - 1;
    };

    if (pad_blocks && !plan.state_pos.empty()) {
        assert(kv_size > 0);

        // Pad each stream to the reserve plan's block count.
        const auto append_dummy_block = [&](llama_seq_id seq_id, uint32_t i) {
            const int64_t cache_off = dsv4_stream_offset(seq_map, n_stream, seq_id, kv_stride);
            const int32_t source_idx = state_source_idx(seq_id, ubatch.pos[i]);

            plan.state_write_idxs.push_back(cache_off + dummy_row_for(seq_id));
            plan.state_write_pos .push_back(0);

            if (overlap) {
                for (uint32_t j = 0; j < ratio; ++j) {
                    overlap_prev_reads.push_back(source_idx);
                    overlap_cur_reads .push_back(source_idx);
                }
            } else {
                for (uint32_t j = 0; j < ratio; ++j) {
                    plan.state_read_idxs.push_back(source_idx);
                }
            }
        };

        if (dsv4_ubatch_has_coupled(ubatch)) {
            if (plan.state_write_idxs.empty()) {
                uint32_t i = 0;
                while (i < ubatch.n_tokens && ubatch.pos[i] < 0) {
                    ++i;
                }
                assert(i < ubatch.n_tokens);
                append_dummy_block(ubatch.seq_id[i][0], i);
            }
        } else {
            const uint32_t n_blocks = (std::max<uint32_t>(1, ubatch.n_seq_tokens) + ratio - 1)/ratio;

            for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                const llama_seq_id seq_id = ubatch.seq_id_unq[s];
                const uint32_t n_writes = state_write_counts[seq_id];
                if (n_writes >= n_blocks) {
                    continue;
                }
                const bool has_rc = seq_id >= 0 && (size_t) seq_id < replay_cutoff.size() && replay_cutoff[seq_id] >= 0;
                // padding rows and fused replay rows complete fewer blocks than n_blocks
                if (n_writes + 1 != n_blocks && ubatch.pad == nullptr && !has_rc) {
                    throw std::runtime_error("DSV4 CSA sequence positions are not contiguous");
                }

                uint32_t i = 0;
                while (i < ubatch.n_tokens && (ubatch.pos[i] < 0 || !dsv4_token_has_seq(ubatch, i, seq_id))) {
                    ++i;
                }
                assert(i < ubatch.n_tokens);
                for (uint32_t b = n_writes; b < n_blocks; ++b) {
                    append_dummy_block(seq_id, i);
                }
            }
        }
    }

    if (!pad_blocks && !plan.state_pos.empty() && plan.state_write_idxs.empty()) {
        assert(kv_size > 0);
        // the last slot must not be live, or the dummy write would corrupt it;
        // a full stream implies a completed block, which implies real writes
        assert(plan.n_kv < (int64_t) kv_size);

        // Keep the compress/write ops in the graph when no HCA block completes
        // in this ubatch. The dummy block writes to the last cache slot and is
        // masked out.
        uint32_t i = 0;
        while (i < ubatch.n_tokens && ubatch.pos[i] < 0) {
            ++i;
        }
        assert(i < ubatch.n_tokens);

        const llama_seq_id seq_id = ubatch.seq_id[i][0];
        const int64_t cache_off = dsv4_stream_offset(seq_map, n_stream, seq_id, kv_stride);
        const int32_t source_idx = state_source_idx(seq_id, ubatch.pos[i]);

        plan.state_write_idxs.push_back(cache_off + dummy_row_for(seq_id));
        plan.state_write_pos .push_back(0);

        for (uint32_t j = 0; j < ratio; ++j) {
            plan.state_read_idxs.push_back(source_idx);
        }
    }

    if (overlap) {
        // [ all blocks' prev-window indices | all blocks' cur-window indices ]
        plan.state_read_idxs.reserve(overlap_prev_reads.size() + overlap_cur_reads.size());
        plan.state_read_idxs.insert(plan.state_read_idxs.end(),
                overlap_prev_reads.begin(), overlap_prev_reads.end());
        plan.state_read_idxs.insert(plan.state_read_idxs.end(),
                overlap_cur_reads.begin(), overlap_cur_reads.end());
    }

    // Keep the mask (and with it the compressed-attention branch) present even
    // before the first block is visible, so the graph topology never changes.
    // Padded slots are masked out; comp cache buffers are zero-initialized.
    plan.n_kv = std::max<int64_t>(GGML_PAD(plan.n_kv, 256u), 256);

    std::sort(persist_rows.begin(), persist_rows.end(),
            [](const persist_row & a, const persist_row & b) {
                return a.dst < b.dst;
            });

    for (const persist_row & row : persist_rows) {
        plan.state_persist_src_idxs.push_back(row.src);
        plan.state_persist_dst_idxs.push_back(row.dst);
    }

    if (n_rs_seq > 0) {
        // Emit restore/snapshot entries for all layout streams so that the
        // graph tensor sizes do not depend on the ubatch's sequence count.
        // Streams not present in the ubatch get no-op entries.
        for (uint32_t stream = 0; stream < n_stream; ++stream) {
            llama_seq_id seq_id = -1;
            if (n_stream == 1) {
                // a unified stream serves any single sequence
                seq_id = ubatch.n_seqs_unq > 0 ? ubatch.seq_id_unq[0] : -1;
            } else {
                for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                    if (seq_map[ubatch.seq_id_unq[s]] == stream) {
                        seq_id = ubatch.seq_id_unq[s];
                        break;
                    }
                }
            }

            const int64_t stream_off = (int64_t) stream*state_size;
            const uint32_t rollback = seq_id >= 0 && (uint32_t) seq_id < rs_idx.size() ? rs_idx[seq_id] : 0;
            // Keep the restore graph fixed-width when no rollback is pending.
            const int64_t src_plane = rollback > 0 && rollback <= n_rs_seq ? (int64_t) rollback*state_rows : 0;
            for (uint32_t r = 0; r < state_size; ++r) {
                plan.state_restore_src_idxs.push_back((int32_t) (src_plane + stream_off + r));
                plan.state_restore_dst_idxs.push_back((int32_t) (stream_off + r));
            }

            std::vector<uint32_t> token_idxs;
            token_idxs.reserve(ubatch.n_tokens);
            uint32_t n_new_seq_tokens = 0;
            const llama_pos rc = (seq_id >= 0 && (size_t) seq_id < replay_cutoff.size()) ? replay_cutoff[seq_id] : -1;
            if (seq_id >= 0) {
                for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
                    if (!ubatch.is_pad(i) && dsv4_token_has_seq(ubatch, i, seq_id)) {
                        token_idxs.push_back(i);
                        if (rc < 0 || ubatch.pos[i] > rc) {
                            ++n_new_seq_tokens;
                        }
                    }
                }
            }

            const uint32_t n_all_seq_tokens = (uint32_t) token_idxs.size();
            const int64_t scratch_off = (int64_t) state_rows*(1 + n_rs_seq);
            for (uint32_t d = 1; d <= n_rs_seq; ++d) {
                const int64_t dst_plane = (int64_t) d*state_rows;
                const uint32_t prefix = d <= n_new_seq_tokens ? n_all_seq_tokens - d : 0;

                for (uint32_t r = 0; r < state_size; ++r) {
                    int32_t src = (int32_t) (stream_off + r);

                    for (uint32_t j = 0; j < prefix; ++j) {
                        const uint32_t i_tok = token_idxs[j];
                        if (ubatch.pos[i_tok] >= 0 && (uint32_t) (ubatch.pos[i_tok]%state_size) == r) {
                            src = (int32_t) (scratch_off + i_tok);
                        }
                    }

                    if (n_new_seq_tokens == 0) {
                        // no-op: copy the snapshot plane onto itself
                        src = (int32_t) (dst_plane + stream_off + r);
                    }

                    plan.state_snapshot_src_idxs.push_back(src);
                    plan.state_snapshot_dst_idxs.push_back((int32_t) (dst_plane + stream_off + r));
                }
            }
        }
    }

    static const bool debug = []() {
        const char * env = getenv("LLAMA_DSV4_COMPRESS_DEBUG");
        return env && atoi(env) > 0;
    }();

    if (debug) {
        LLAMA_LOG_DEBUG("%s: ratio=%u, n_tokens=%u, n_seqs_unq=%u, state_persist_dst=%s, state_write_pos=%s\n",
                __func__, ratio, ubatch.n_tokens, ubatch.n_seqs_unq,
                dsv4_plan_positions(plan.state_persist_dst_idxs).c_str(),
                dsv4_plan_positions(plan.state_write_pos).c_str());
        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
            const llama_seq_id seq_id = ubatch.seq_id_unq[s];
            const uint32_t rollback = seq_id >= 0 && (uint32_t) seq_id < rs_idx.size() ? rs_idx[seq_id] : 0;
            LLAMA_LOG_DEBUG("%s:   seq %d pos [%d, %d] rollback=%u\n", __func__, seq_id,
                    ubatch.pos[0], ubatch.pos[ubatch.n_tokens - 1], rollback);
        }
    }

    return plan;
}

static std::vector<llama_kv_cache_dsv4_context::comp_plan> dsv4_build_comp_plans(
        const std::vector<llama_ubatch> & ubatches,
        uint32_t ratio,
        bool overlap,
        bool pad_blocks,
        uint32_t state_size,
        uint32_t kv_size,
        uint32_t n_stream,
        uint32_t n_rs_seq,
        const std::vector<uint32_t> & rs_idx,
        const std::vector<uint32_t> & seq_map,
        const llama_kv_cache * kv,
        const std::vector<llama_pos> & replay_cutoff) {
    std::vector<llama_kv_cache_dsv4_context::comp_plan> plans;
    plans.reserve(ubatches.size());

    // the first ubatch touching a seq with new tokens consumes its rollback restore
    std::vector<uint32_t> rs(rs_idx);
    for (const llama_ubatch & ubatch : ubatches) {
        plans.push_back(dsv4_build_comp_plan(ubatch, ratio, overlap, pad_blocks, state_size, kv_size, n_stream, n_rs_seq, rs, seq_map, kv, replay_cutoff));

        // (a sequence of padding rows or pure replay does not advance its rollback state)
        for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
            const llama_seq_id seq_id = ubatch.seq_id[i][0];
            const bool is_rp = seq_id >= 0 && (size_t) seq_id < replay_cutoff.size() && replay_cutoff[seq_id] >= 0 && ubatch.pos[i] <= replay_cutoff[seq_id];
            if (!ubatch.is_pad(i) && !is_rp && seq_id >= 0 && (size_t) seq_id < rs.size()) {
                rs[seq_id] = 0;
            }
        }
    }

    return plans;
}

static llama_kv_cache::slot_info_vec_t dsv4_build_comp_sinfos(
        const std::vector<llama_ubatch> & ubatches,
        uint32_t n_stream,
        const std::vector<uint32_t> & seq_map) {
    llama_kv_cache::slot_info_vec_t sinfos;
    sinfos.reserve(ubatches.size());

    for (const llama_ubatch & ubatch : ubatches) {
        if (n_stream <= 1 && ubatch.n_seqs_unq > 1) {
            throw std::runtime_error("DSV4 single compressed stream cannot serve multiple sequences");
        }

        const uint32_t ns = (uint32_t) dsv4_comp_graph_n_stream(ubatch, n_stream);
        llama_kv_cache::slot_info sinfo;
        sinfo.s0 = n_stream > 1 ? LLAMA_MAX_SEQ : 0;
        sinfo.s1 = 0;
        sinfo.resize(ns);

        for (uint32_t s = 0; s < ns; ++s) {
            const llama_seq_id seq_id = n_stream > 1 ? ubatch.seq_id_unq[s] : 0;
            const uint32_t strm = (uint32_t) dsv4_stream_offset(seq_map, n_stream, seq_id, 1);

            sinfo.s0 = std::min(sinfo.s0, strm);
            sinfo.s1 = std::max(sinfo.s1, strm);
            sinfo.strm[s] = strm;
            sinfo.idxs[s].resize(1, 0);
        }

        if (n_stream > 1 && sinfo.s1 - sinfo.s0 + 1 != ns) {
            throw std::runtime_error("DSV4 compressed streams are not contiguous in ubatch");
        }

        sinfos.push_back(std::move(sinfo));
    }

    return sinfos;
}

static llama_kv_cache::slot_info_vec_t dsv4_build_raw_read_sinfos(
        const llama_kv_cache::slot_info_vec_t & sinfos_write,
        const std::vector<llama_ubatch> & ubatches) {
    llama_kv_cache::slot_info_vec_t sinfos;
    sinfos.reserve(ubatches.size());

    for (size_t i = 0; i < ubatches.size(); ++i) {
        const llama_ubatch & ubatch = ubatches[i];
        const auto & sinfo_write = sinfos_write[i];

        if (!dsv4_ubatch_has_coupled(ubatch)) {
            sinfos.push_back(sinfo_write);
            continue;
        }

        const llama_seq_id seq_id = ubatch.seq_id[0][0];
        uint32_t i_stream = 0;
        for (; i_stream < sinfo_write.n_stream(); ++i_stream) {
            if (sinfo_write.strm[i_stream] == seq_id) {
                break;
            }
        }
        if (i_stream == sinfo_write.n_stream()) {
            throw std::runtime_error("DSV4 raw write stream not found for coupled read");
        }

        llama_kv_cache::slot_info sinfo;
        sinfo.s0 = sinfo_write.strm[i_stream];
        sinfo.s1 = sinfo_write.strm[i_stream];
        sinfo.resize(1);
        sinfo.strm[0] = sinfo_write.strm[i_stream];
        sinfo.idxs[0] = sinfo_write.idxs[i_stream];
        sinfos.push_back(std::move(sinfo));
    }

    return sinfos;
}

static llama_kv_cache_dsv4_context::comp_plan dsv4_build_reserve_comp_plan(
        const llama_ubatch & ubatch,
        uint32_t ratio,
        bool overlap,
        uint32_t state_size,
        uint32_t kv_size,
        uint32_t n_stream,
        uint32_t n_rs_seq) {
    llama_kv_cache_dsv4_context::comp_plan plan;
    plan.n_visible.resize(ubatch.n_tokens);
    plan.n_stream = dsv4_comp_graph_n_stream(ubatch, n_stream);
    plan.n_kv = kv_size;

    // a reservation for fewer cells (ubatch_auto): the graphs attend to the rows visible after them, padded like the runtime plan
    if (const uint32_t n_cells = llama_memory_reserve_n_cells(); n_cells > 0) {
        plan.n_kv = std::min<int64_t>(kv_size, std::max<int64_t>(256, GGML_PAD((n_cells + ratio - 1)/ratio, 256u)));
    }

    if (ubatch.n_tokens == 0) {
        return plan;
    }

    // worst case over every seq split: sum of per-seq ceil(tokens/ratio) is at
    // most floor(n_tokens/ratio) + n_seqs
    const uint32_t n_seqs = std::max<uint32_t>(1, ubatch.n_seqs);
    const size_t n_blocks = (size_t) ubatch.n_tokens/ratio + n_seqs;

    const uint64_t state_rows = (uint64_t) state_size*n_stream;
    const size_t n_persist = (size_t) std::min<uint64_t>(ubatch.n_tokens, state_rows);
    const size_t n_restore = n_rs_seq > 0 ? (size_t) state_size*n_stream : 0;
    const size_t n_snapshot = (size_t) n_rs_seq*state_size*n_stream;

    plan.state_pos .resize(ubatch.n_tokens);
    plan.state_persist_src_idxs.resize(n_persist);
    plan.state_persist_dst_idxs.resize(n_persist);
    plan.state_restore_src_idxs.resize(n_restore);
    plan.state_restore_dst_idxs.resize(n_restore);
    plan.state_snapshot_src_idxs.resize(n_snapshot);
    plan.state_snapshot_dst_idxs.resize(n_snapshot);
    plan.state_read_idxs .resize((overlap ? 2u : 1u)*ratio*n_blocks);
    plan.state_write_idxs.resize(n_blocks);
    plan.state_write_pos .resize(n_blocks);

    return plan;
}

static void dsv4_make_k_only(llama_hparams & hparams) {
    // llama_kv_cache uses hparams.is_mla() to allocate K-only storage.
    hparams.n_embd_head_k_mla_impl = hparams.n_embd_head_k();
    hparams.n_embd_head_v_mla_impl = hparams.n_embd_head_k();
}

//
// llama_dsv4_comp_state
//

llama_dsv4_comp_state::llama_dsv4_comp_state(
        const llama_model & model,
                     bool   no_alloc,
                     bool   offload,
                     bool   unified,
                 uint32_t   n_seq_max,
                 uint32_t   ratio,
                 uint32_t   state_size,
                 uint32_t   n_embd_state,
                 uint32_t   n_rs_seq,
               const char * name,
        const llama_memory_i::layer_filter_cb & filter) :
    ratio(ratio),
    state_size(state_size),
    n_embd_state(n_embd_state),
    n_stream(unified ? 1 : n_seq_max),
    n_rs_seq(n_rs_seq),
    ctxs_bufs(no_alloc) {
    const llama_hparams & hparams = model.hparams;

    struct ggml_backend_buft_comparator {
        bool operator()(const ggml_backend_buffer_type_t & lhs, const ggml_backend_buffer_type_t & rhs) const {
            return strcmp(ggml_backend_buft_name(lhs), ggml_backend_buft_name(rhs)) < 0;
        }
    };

    std::map<ggml_backend_buffer_type_t, ggml_context_ptr, ggml_backend_buft_comparator> ctx_map;

    auto ctx_for_buft = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        auto it = ctx_map.find(buft);
        if (it == ctx_map.end()) {
            ggml_init_params params = {
                /*.mem_size   =*/ size_t(2u*(1 + n_stream*(1 + n_rs_seq))*hparams.n_layer()*ggml_tensor_overhead()),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            ggml_context * ctx = ggml_init(params);
            if (!ctx) {
                return nullptr;
            }

            ctx_map.emplace(buft, ctx);

            return ctx;
        }

        return it->second.get();
    };

    for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
        if (filter && !filter(il)) {
            continue;
        }

        const char * dev_name = "CPU";

        ggml_backend_buffer_type_t buft = ggml_backend_cpu_buffer_type();

        if (offload) {
            auto * dev = model.dev_layer(il);
            buft = ggml_backend_dev_buffer_type(dev);

            dev_name = ggml_backend_dev_name(dev);
        }

        LLAMA_LOG_DEBUG("%s: layer %3d: dev = %s\n", __func__, il, dev_name);

        ggml_context * ctx = ctx_for_buft(buft);
        if (!ctx) {
            throw std::runtime_error("failed to create ggml context for DSV4 compressor state");
        }

        const uint32_t n_planes = n_stream*(1 + n_rs_seq);
        ggml_tensor * kv    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd_state, state_size, n_planes);
        ggml_tensor * score = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd_state, state_size, n_planes);

        ggml_format_name(kv,    "dsv4_%s_state_kv_l%d",    name, il);
        ggml_format_name(score, "dsv4_%s_state_score_l%d", name, il);

        std::vector<ggml_tensor *> kv_stream;
        std::vector<ggml_tensor *> score_stream;

        // the streams, then those of the rollback snapshots: a copy can start from one
        for (uint32_t s = 0; s < n_planes; ++s) {
            kv_stream.push_back(ggml_view_2d(ctx, kv, n_embd_state, state_size, kv->nb[1], s*kv->nb[2]));
            score_stream.push_back(ggml_view_2d(ctx, score, n_embd_state, state_size, score->nb[1], s*score->nb[2]));
        }

        map_layer_ids[il] = layers.size();

        layers.push_back({ il, kv, score, std::move(kv_stream), std::move(score_stream) });
    }

    for (auto & [buft, ctx] : ctx_map) {
        ggml_backend_buffer_t buf = ctxs_bufs.emplace(std::move(ctx), buft, "DSV4 compressor state");

        LLAMA_LOG_INFO("%s: %10s DSV4 %s state buffer size = %8.2f MiB\n",
                __func__, ggml_backend_buffer_name(buf), name, ggml_backend_buffer_get_size(buf)/1024.0/1024.0);
    }

    LLAMA_LOG_INFO("%s: %s ratio = %u, state = %u x %u, streams = %u, rs_seq = %u, layers = %zu, size = %7.2f MiB\n",
            __func__, name, ratio, state_size, n_embd_state, n_stream, n_rs_seq, layers.size(), total_size()/1024.0/1024.0);
}

void llama_dsv4_comp_state::clear(llama_seq_id seq_id, bool data) {
    if (!data) {
        return;
    }

    if (seq_id >= 0) {
        GGML_ASSERT((uint32_t) seq_id < n_stream);

        for (const auto & layer : layers) {
            for (uint32_t d = 0; d <= n_rs_seq; ++d) {
                const uint32_t stream = d*n_stream + (*seq_map)[seq_id];
                dsv4_clear_tensor_stream(layer.kv,    stream);
                dsv4_clear_tensor_stream(layer.score, stream);
            }
        }
        return;
    }

    for (auto & [_, buf] : ctxs_bufs) {
        ggml_backend_buffer_clear(buf.get(), 0);
    }
}

void llama_dsv4_comp_state::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, uint32_t rs_idx_src) {
    GGML_ASSERT(seq_id_src >= 0 && (uint32_t) seq_id_src < n_stream);
    GGML_ASSERT(seq_id_dst >= 0 && (uint32_t) seq_id_dst < n_stream);

    if (seq_id_src == seq_id_dst) {
        return;
    }

    GGML_ASSERT(rs_idx_src <= n_rs_seq);

    clear(seq_id_dst, true);

    // a pending rollback of the source: the copy starts from its snapshot, so it has none
    sc_info.ssrc.push_back(rs_idx_src*n_stream + (*seq_map)[seq_id_src]);
    sc_info.sdst.push_back((*seq_map)[seq_id_dst]);
}

void llama_dsv4_comp_state::swap_streams(uint32_t sa, uint32_t sb) {
    if (sa == sb) {
        return;
    }
    std::vector<uint8_t> buf_a;
    std::vector<uint8_t> buf_b;
    for (const auto & layer : layers) {
        for (ggml_tensor * t : { layer.kv, layer.score }) {
            // the planes of the rollback snapshots, a stream each
            for (uint32_t d = 0; d <= n_rs_seq; ++d) {
                const size_t n_bytes = t->nb[2];
                const size_t off_a   = (size_t) (d*n_stream + sa)*t->nb[2];
                const size_t off_b   = (size_t) (d*n_stream + sb)*t->nb[2];
                buf_a.resize(n_bytes);
                buf_b.resize(n_bytes);
                ggml_backend_tensor_get(t, buf_a.data(), off_a, n_bytes);
                ggml_backend_tensor_get(t, buf_b.data(), off_b, n_bytes);
                ggml_backend_tensor_set(t, buf_b.data(), off_a, n_bytes);
                ggml_backend_tensor_set(t, buf_a.data(), off_b, n_bytes);
            }
        }
    }
}

void llama_dsv4_comp_state::apply_copies(const stream_copy_info & sc_info) const {
    for (size_t i = 0; i < sc_info.ssrc.size(); ++i) {
        const uint32_t ssrc = sc_info.ssrc[i];
        const uint32_t sdst = sc_info.sdst[i];

        for (const auto & layer : layers) {
            ggml_backend_tensor_copy(layer.kv_stream[ssrc], layer.kv_stream[sdst]);
            ggml_backend_tensor_copy(layer.score_stream[ssrc], layer.score_stream[sdst]);
        }
    }
}

uint32_t llama_dsv4_comp_state::get_ratio() const {
    return ratio;
}

bool llama_dsv4_comp_state::is_overlap() const {
    return state_size == 2*ratio;
}

uint32_t llama_dsv4_comp_state::get_state_size() const {
    return state_size;
}

uint32_t llama_dsv4_comp_state::get_n_stream() const {
    return n_stream;
}

uint32_t llama_dsv4_comp_state::get_n_rs_seq() const {
    return n_rs_seq;
}

uint32_t llama_dsv4_comp_state::get_n_rows() const {
    return state_size*n_stream;
}

std::map<ggml_backend_buffer_type_t, size_t> llama_dsv4_comp_state::memory_breakdown() const {
    return ctxs_bufs.memory_breakdown();
}

void llama_dsv4_comp_state::state_write(
        llama_io_write_i & io,
        llama_seq_id seq_id,
        llama_state_seq_flags flags,
        const std::vector<uint32_t> & rs_idx) const {
    GGML_UNUSED(flags);

    uint32_t s0;
    uint32_t ns;
    GGML_ASSERT(seq_map != nullptr);
    dsv4_state_src_stream_range(*seq_map, n_stream, seq_id, s0, ns);

    std::vector<uint32_t> stream_ids(ns);
    for (uint32_t s = 0; s < ns; ++s) {
        const uint32_t seq = seq_id >= 0 ? (uint32_t) seq_id : s0 + s;
        if (seq >= rs_idx.size() || rs_idx[seq] > n_rs_seq) {
            throw std::runtime_error("DSV4 recurrent state rollback index out of range");
        }
        stream_ids[s] = rs_idx[seq]*n_stream + (n_stream > 1 ? (*seq_map)[seq] : 0);
    }

    const uint32_t version      = DSV4_COMP_STATE_VER;
    const uint32_t n_layer      = layers.size();

    io.write(&version,      sizeof(version));
    io.write(&ratio,        sizeof(ratio));
    io.write(&state_size,   sizeof(state_size));
    io.write(&n_embd_state, sizeof(n_embd_state));
    io.write(&ns,           sizeof(ns));
    io.write(&n_layer,      sizeof(n_layer));

    for (const auto & layer : layers) {
        io.write(&layer.il, sizeof(layer.il));

        dsv4_state_write_tensor_streams(io, layer.kv,    state_size, state_size, s0, ns, &stream_ids);
        dsv4_state_write_tensor_streams(io, layer.score, state_size, state_size, s0, ns, &stream_ids);
    }
}

void llama_dsv4_comp_state::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    GGML_UNUSED(flags);

    uint32_t version;
    uint32_t ratio_ref;
    uint32_t state_size_ref;
    uint32_t n_embd_state_ref;
    uint32_t ns;
    uint32_t n_layer_ref;

    io.read(&version,          sizeof(version));
    io.read(&ratio_ref,        sizeof(ratio_ref));
    io.read(&state_size_ref,   sizeof(state_size_ref));
    io.read(&n_embd_state_ref, sizeof(n_embd_state_ref));
    io.read(&ns,               sizeof(ns));
    io.read(&n_layer_ref,      sizeof(n_layer_ref));

    if (version != DSV4_COMP_STATE_VER) {
        throw std::runtime_error("DSV4 compressor state version mismatch");
    }
    if (ratio_ref != ratio || state_size_ref != state_size || n_embd_state_ref != n_embd_state) {
        throw std::runtime_error("DSV4 compressor state metadata mismatch");
    }
    if (n_layer_ref != layers.size()) {
        throw std::runtime_error("DSV4 compressor state layer count mismatch");
    }

    uint32_t s0;
    GGML_ASSERT(seq_map != nullptr);
    dsv4_state_dst_stream_range(*seq_map, n_stream, seq_id, ns, s0);

    for (const auto & layer : layers) {
        uint32_t il_ref;
        io.read(&il_ref, sizeof(il_ref));
        if (il_ref != layer.il) {
            throw std::runtime_error("DSV4 compressor state layer id mismatch");
        }

        dsv4_state_read_tensor_streams(io, layer.kv,    state_size, state_size, s0, ns);
        dsv4_state_read_tensor_streams(io, layer.score, state_size, state_size, s0, ns);
    }
}

ggml_tensor * llama_dsv4_comp_state::get_kv_all(ggml_context * ctx, int32_t il) const {
    const int32_t ids = map_layer_ids.at(il);
    ggml_tensor * state = layers[ids].kv;
#ifdef LLAMA_PLAYGROUND
    state = llama_playground::get().own(il, state);
#endif

    return ggml_view_2d(ctx, state, state->ne[0], get_n_rows()*(1 + n_rs_seq), state->nb[1], 0);
}

ggml_tensor * llama_dsv4_comp_state::get_score_all(ggml_context * ctx, int32_t il) const {
    const int32_t ids = map_layer_ids.at(il);
    ggml_tensor * state = layers[ids].score;
#ifdef LLAMA_PLAYGROUND
    state = llama_playground::get().own(il, state);
#endif

    return ggml_view_2d(ctx, state, state->ne[0], get_n_rows()*(1 + n_rs_seq), state->nb[1], 0);
}

ggml_tensor * llama_dsv4_comp_state::get_kv(ggml_context * ctx, int32_t il) const {
    ggml_tensor * state = get_kv_all(ctx, il);
    const size_t row_size = ggml_row_size(state->type, state->ne[0]);

    return ggml_view_2d(ctx, state, state->ne[0], get_n_rows(), state->nb[1], 0*row_size);
}

ggml_tensor * llama_dsv4_comp_state::get_score(ggml_context * ctx, int32_t il) const {
    ggml_tensor * state = get_score_all(ctx, il);
    const size_t row_size = ggml_row_size(state->type, state->ne[0]);

    return ggml_view_2d(ctx, state, state->ne[0], get_n_rows(), state->nb[1], 0*row_size);
}

ggml_tensor * llama_dsv4_comp_state::cpy_kv(ggml_context * ctx, ggml_tensor * cur, ggml_tensor * idxs, int32_t il) const {
    return ggml_set_rows(ctx, get_kv_all(ctx, il), cur, idxs);
}

ggml_tensor * llama_dsv4_comp_state::cpy_score(ggml_context * ctx, ggml_tensor * cur, ggml_tensor * idxs, int32_t il) const {
    return ggml_set_rows(ctx, get_score_all(ctx, il), cur, idxs);
}

size_t llama_dsv4_comp_state::total_size() const {
    size_t size = 0;

    for (const auto & [_, buf] : ctxs_bufs) {
        size += ggml_backend_buffer_get_size(buf.get());
    }

    return size;
}

//
// llama_kv_cache_dsv4
//

llama_kv_cache_dsv4::llama_kv_cache_dsv4(
        const llama_model & model,
                     bool   no_alloc,
                ggml_type   type_k,
                ggml_type   type_v,
                     bool   v_trans,
                     bool   offload,
                     bool   swa_full,
                     bool   unified,
                 uint32_t   kv_size,
                 uint32_t   n_seq_max,
                 uint32_t   n_ubatch,
                 uint32_t   n_rs_seq,
    const layer_filter_cb & filter,
    const  layer_reuse_cb & reuse) :
    hparams_raw(model.hparams),
    hparams_csa(model.hparams),
    hparams_hca(model.hparams),
    hparams_lid(model.hparams),
    n_seq_max(n_seq_max),
    n_rs_seq(n_rs_seq),
    ced_dec_layer((model.arch == LLM_ARCH_DEEPSEEK41 && llama_dsv41_ced_env_enabled()) ? model.hparams.dsv41_ced_dec_layer : -1),
    rs_idx(n_seq_max, 0),
    rs_max(n_seq_max, 0),
    replay_pos_max(n_seq_max, -1),
    replay_cutoff(n_seq_max, -1) {

    if (const char * env = getenv("LLAMA_DSV4_PAD")) {
        pad = atoi(env) != 0;
    }

    const layer_filter_cb filter_raw = [&](int32_t il) {
        if (filter && !filter(il)) {
            return false;
        }

        return true;
    };

    const layer_filter_cb filter_raw_enc = [&](int32_t il) {
        return filter_raw(il) && (ced_dec_layer < 0 || il < ced_dec_layer);
    };

    const layer_filter_cb filter_raw_dec = [&](int32_t il) {
        return filter_raw(il) && ced_dec_layer >= 0 && il >= ced_dec_layer;
    };

    GGML_UNUSED(unified);

    // Keep DSV4 KV/state streams per sequence even when public KV mode is unified.
    const bool unified_raw = false;

    hparams_raw.n_layer_nextn = 0;
    hparams_csa.n_layer_nextn = 0;
    hparams_hca.n_layer_nextn = 0;
    hparams_lid.n_layer_nextn = 0;

    // -ctk deepseek (type MXFP8): DeepSeek's reference KV formats, the window in MXFP8 and the compressed rows in NVFP4
    if (type_k == GGML_TYPE_MXFP8 && model.arch != LLM_ARCH_DEEPSEEK41) {
        throw std::runtime_error("-ctk deepseek (the reference KV formats) is implemented for DeepSeek-V4.1 only");
    }
    const ggml_type type_k_comp = type_k == GGML_TYPE_MXFP8 ? GGML_TYPE_NVFP4 : type_k;

    LLAMA_LOG_INFO("%s: creating DSV4 raw KV cache\n", __func__);

    dsv4_make_k_only(hparams_raw);

    {
        llama_memory_sparse_scope raw_scope(llama_memory_sparse() && n_seq_max > 1);
        kv_raw = std::make_unique<llama_kv_cache_iswa>(
                model, no_alloc, hparams_raw, type_k, type_v,
                v_trans, offload, swa_full, unified_raw, kv_size, n_seq_max, n_ubatch,
                nullptr, filter_raw_enc, reuse, nullptr);

        if (ced_dec_layer >= 0) {
            ced_n_layer  = model.hparams.n_layer();
            ced_n_swa    = model.hparams.n_swa;
            ced_hc_mult  = model.hparams.dsv4_hc_mult;
            ced_n_embd   = model.hparams.n_embd;
            ced_tail_cap = model.hparams.dsv41_ced_tail_tokens(n_rs_seq);
            ced_tails.resize(n_seq_max);

            const uint32_t dec_ub_cap   = std::min(n_ubatch, std::max(ced_tail_cap, 256u));
            const uint32_t size_swa_dec = swa_full
                ? kv_raw->get_swa()->get_size()
                : std::min(kv_raw->get_swa()->get_size(), GGML_PAD(hparams_raw.n_swa + dec_ub_cap, 256u));
            LLAMA_LOG_INFO("%s: creating DeepSeek-V4.1 CED decoder SWA KV cache (layers >= %d, size = %u cells)\n",
                    __func__, ced_dec_layer, size_swa_dec);
            kv_raw_dec = std::make_unique<llama_kv_cache>(
                    model, no_alloc, hparams_raw, type_k, type_v,
                    v_trans, offload, unified_raw, size_swa_dec, n_seq_max,
                    hparams_raw.n_swa, hparams_raw.swa_type, nullptr, filter_raw_dec, reuse, nullptr);
            kv_raw_dec->clear(true);
        }
    }

    // V4.1: CSA slot = ratio 2, HCA slot = ratio 1, no overlap and no indexer compressor; the index K is stored
    // next to the compressed KV ([kv | index K]) and only the KV source layers own rows
    const bool is_v41 = model.arch == LLM_ARCH_DEEPSEEK41;
    const uint32_t ratio_csa = is_v41 ? 2u : DSV4_CSA_RATIO;
    const uint32_t ratio_hca = is_v41 ? 1u : DSV4_HCA_RATIO;

    if (is_v41) {
        const uint32_t n_embd_comp = model.hparams.n_embd_head_k() + model.hparams.indexer_head_size;
        for (llama_hparams * hp : { &hparams_csa, &hparams_hca }) {
            std::fill(hp->n_head_kv_arr.begin(), hp->n_head_kv_arr.end(), 1);
            hp->n_embd_head_k_full = n_embd_comp;
            hp->n_embd_head_v_full = n_embd_comp;
            hp->n_embd_head_k_swa  = n_embd_comp;
            hp->n_embd_head_v_swa  = n_embd_comp;
        }
    }

    dsv4_make_k_only(hparams_csa);
    dsv4_make_k_only(hparams_hca);

    std::fill(hparams_lid.n_head_kv_arr.begin(), hparams_lid.n_head_kv_arr.end(), 1);
    hparams_lid.n_embd_head_k_full = model.hparams.indexer_head_size;
    hparams_lid.n_embd_head_v_full = model.hparams.indexer_head_size;
    hparams_lid.n_embd_head_k_swa  = model.hparams.indexer_head_size;
    hparams_lid.n_embd_head_v_swa  = model.hparams.indexer_head_size;
    hparams_lid.rope_type          = LLAMA_ROPE_TYPE_NEOX;
    dsv4_make_k_only(hparams_lid);

    // V4.1 cross-layer KV sharing: a compressed layer reads the storage of its kv source or, when the source is on
    // another device (layer split), of a per-device mirror fed with the source's new rows, so the whole cache never
    // crosses devices. no mirrors without offload
    const uint32_t n_layer = model.hparams.n_layer();
    comp_read.assign(n_layer, -1);
    comp_il_src.resize(n_layer);
    for (uint32_t il = 0; il < n_layer; ++il) {
        const int32_t src = is_v41 ? model.hparams.dsv41_kv_src[il] : (int32_t) il;
        comp_il_src[il] = src >= 0 ? src : (int32_t) il;
        if (model.hparams.dsv4_compress_ratios[il] == 0) {
            continue;
        }
        comp_read[il] = src;
        if (src == (int32_t) il || !offload || model.dev_layer(src) == model.dev_layer(il)) {
            continue;
        }
        // the first layer of this source on this device holds the mirror
        comp_read[il] = il;
        for (int32_t j = src + 1; j < (int32_t) il; ++j) {
            if (comp_read[j] == j && comp_il_src[j] == src && model.dev_layer(j) == model.dev_layer(il)) {
                comp_read[il] = j;
                break;
            }
        }
    }

    // compressed-KV storage: kv sources and mirrors; compressor state: kv sources only
    const auto is_comp_owner = [&](int32_t il, uint32_t ratio) {
        return model.hparams.dsv4_compress_ratios[il] == ratio && comp_read[il] == (int32_t) il;
    };

    const auto is_state_owner = [&](int32_t il, uint32_t ratio) {
        if (model.hparams.dsv4_compress_ratios[il] != ratio) {
            return false;
        }
        return !is_v41 || model.hparams.dsv41_kv_src[il] == il;
    };

    const layer_filter_cb filter_csa = [&](int32_t il) {
        if (filter && !filter(il)) {
            return false;
        }

        return is_comp_owner(il, ratio_csa);
    };

    const layer_filter_cb filter_hca = [&](int32_t il) {
        if (filter && !filter(il)) {
            return false;
        }

        return is_comp_owner(il, ratio_hca);
    };

    const layer_filter_cb filter_csa_state = [&](int32_t il) {
        return (!filter || filter(il)) && is_state_owner(il, ratio_csa);
    };

    const layer_filter_cb filter_hca_state = [&](int32_t il) {
        return (!filter || filter(il)) && is_state_owner(il, ratio_hca);
    };

    const layer_filter_cb filter_lid = [&](int32_t il) {
        return !is_v41 && filter_csa(il);
    };

    const bool unified_compressed = false;

    LLAMA_LOG_INFO("%s: creating DSV4 CSA compressed KV cache, size = %u cells\n",
            __func__, dsv4_comp_size(kv_size, ratio_csa));

    kv_csa = std::make_unique<llama_kv_cache>(
            model, no_alloc, hparams_csa, type_k_comp, type_v,
            v_trans, offload, unified_compressed, GGML_PAD(dsv4_comp_size(kv_size, ratio_csa) + 1, 256u), n_seq_max,
            0, LLAMA_SWA_TYPE_NONE, nullptr, filter_csa, nullptr, nullptr);

    LLAMA_LOG_INFO("%s: creating DSV4 HCA compressed KV cache, size = %u cells\n",
            __func__, dsv4_comp_size(kv_size, ratio_hca));

    kv_hca = std::make_unique<llama_kv_cache>(
            model, no_alloc, hparams_hca, type_k_comp, type_v,
            v_trans, offload, unified_compressed, GGML_PAD(dsv4_comp_size(kv_size, ratio_hca) + 1, 256u), n_seq_max,
            0, LLAMA_SWA_TYPE_NONE, nullptr, filter_hca, nullptr, nullptr);

    LLAMA_LOG_INFO("%s: creating DSV4 lightning-indexer KV cache, size = %u cells\n",
            __func__, dsv4_comp_size(kv_size, ratio_csa));

    kv_lid = std::make_unique<llama_kv_cache>(
            model, no_alloc, hparams_lid, type_k_comp, type_v,
            v_trans, offload, unified_compressed, GGML_PAD(dsv4_comp_size(kv_size, ratio_csa) + 1, 256u), n_seq_max,
            0, LLAMA_SWA_TYPE_NONE, nullptr, filter_lid, nullptr, nullptr);

    LLAMA_LOG_INFO("%s: creating DSV4 CSA compressor state\n", __func__);

    const uint32_t csa_state_size = is_v41 ? ratio_csa : 2*ratio_csa;
    const uint32_t csa_state_embd = is_v41 ? model.hparams.n_embd_head_k() : 2*model.hparams.n_embd_head_k();

    csa_state = std::make_unique<llama_dsv4_comp_state>(
            model, no_alloc, offload, unified_compressed, n_seq_max, ratio_csa, csa_state_size,
            csa_state_embd, n_rs_seq, "csa", filter_csa_state);

    LLAMA_LOG_INFO("%s: creating DSV4 HCA compressor state\n", __func__);

    hca_state = std::make_unique<llama_dsv4_comp_state>(
            model, no_alloc, offload, unified_compressed, n_seq_max, ratio_hca, ratio_hca,
            model.hparams.n_embd_head_k(), n_rs_seq, "hca", filter_hca_state);

    LLAMA_LOG_INFO("%s: creating DSV4 lightning-indexer compressor state\n", __func__);

    lid_state = std::make_unique<llama_dsv4_comp_state>(
            model, no_alloc, offload, unified_compressed, n_seq_max, DSV4_CSA_RATIO, 2*DSV4_CSA_RATIO,
            2*model.hparams.indexer_head_size, n_rs_seq, "lid", filter_lid);

    seq_map.resize(n_seq_max);
    std::iota(seq_map.begin(), seq_map.end(), 0);
    csa_state->set_seq_map(&seq_map);
    hca_state->set_seq_map(&seq_map);
    lid_state->set_seq_map(&seq_map);

    // DSV4 attention reads compressed-K / compressor-state rows that the current
    // graph does not necessarily overwrite; uninitialized buffer contents would
    // otherwise leak in (instance-specific garbage) and corrupt recall. Zero all
    // compressed buffers up front so reads of un-written rows are deterministic.
    clear_compressed(-1, true);
}

// Engram hashes the n-gram ending at each token, so a token shared by several sequences (llama-batched prompt)
// is well-defined only if all of them agree on its predecessors; returns false (and logs) otherwise
static bool dsv41_shared_history_ok(const llama_batch & batch, const llama_kv_cache * kv, uint32_t n_hist) {
    if (n_hist == 0 || !batch.token || !batch.n_seq_id) {
        return true;
    }

    bool any_shared = false;
    for (int32_t i = 0; i < batch.n_tokens && !any_shared; ++i) {
        any_shared = batch.n_seq_id[i] > 1;
    }
    if (!any_shared) {
        return true;
    }

    std::map<std::pair<llama_seq_id, llama_pos>, llama_token> in_batch;
    for (int32_t i = 0; i < batch.n_tokens; ++i) {
        for (int32_t s = 0; s < batch.n_seq_id[i]; ++s) {
            in_batch[{ batch.seq_id[i][s], batch.pos[i] }] = batch.token[i];
        }
    }

    const auto tok_at = [&](llama_seq_id seq_id, llama_pos p) -> llama_token {
        // batch first: the batch continues the cache
        auto it = in_batch.upper_bound({ seq_id, p });
        if (it != in_batch.begin()) {
            --it;
            if (it->first.first == seq_id) {
                return it->second;
            }
        }
        return kv ? kv->get_cells(seq_id).seq_pos_tok_le(seq_id, p) : LLAMA_TOKEN_NULL;
    };

    for (int32_t i = 0; i < batch.n_tokens; ++i) {
        if (batch.n_seq_id[i] <= 1) {
            continue;
        }
        for (uint32_t d = 1; d <= n_hist; ++d) {
            const llama_pos p = batch.pos[i] - (llama_pos) d;
            if (p < 0) {
                break;
            }
            const llama_token t0 = tok_at(batch.seq_id[i][0], p);
            for (int32_t s = 1; s < batch.n_seq_id[i]; ++s) {
                const llama_token ts = tok_at(batch.seq_id[i][s], p);
                if (ts != t0) {
                    LLAMA_LOG_ERROR("%s: token %d at pos %d is shared by seq %d and seq %d, whose Engram n-gram histories "
                            "differ at pos %d (%d vs %d); decode such tokens per sequence\n", __func__,
                            i, batch.pos[i], batch.seq_id[i][0], batch.seq_id[i][s], p, t0, ts);
                    return false;
                }
            }
        }
    }

    return true;
}

llama_memory_context_ptr llama_kv_cache_dsv4::init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) {
    return init_batch_ced(balloc, n_ubatch, embd_all, false);
}

llama_memory_context_ptr llama_kv_cache_dsv4::init_batch_ced(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all,
            bool enc_only) {
    GGML_UNUSED(embd_all);

    const auto & batch = balloc.get_batch();
    const bool has_coupled = dsv4_batch_has_coupled(batch);
    if (has_coupled && batch.token && batch.embd) {
        LLAMA_LOG_ERROR("%s: DSV4 batches with both token IDs and embeddings cannot share rows across sequences\n", __func__);
        return std::make_unique<llama_kv_cache_dsv4_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
    }

    if (hparams_raw.ple_n_heads > 0 &&
        !dsv41_shared_history_ok(batch, kv_raw->get_swa(), hparams_raw.ple_ngram_size - 1)) {
        return std::make_unique<llama_kv_cache_dsv4_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
    }

    const bool raw_per_seq  = kv_raw->get_base()->get_n_stream() != 1;
    const bool comp_per_seq = csa_state->get_n_stream() > 1;

    const auto make_context = [&](std::vector<llama_ubatch> ubatches) -> llama_memory_context_ptr {
        auto ubatches_raw = dsv4_build_raw_write_ubatches(ubatches);

        bool any_replay = false;
        for (const auto & ub : ubatches) {
            for (uint32_t s = 0; s < ub.n_seqs_unq; ++s) {
                const llama_seq_id sid = ub.seq_id_unq[s];
                if (sid >= 0 && (size_t) sid < replay_cutoff.size() && replay_cutoff[sid] >= 0) {
                    any_replay = true;
                    break;
                }
            }
            if (any_replay) {
                break;
            }
        }

        std::vector<llama_ubatch> ubatches_base;
        std::vector<int32_t> base_idx_for_u;
        llama_kv_cache::slot_info_vec_t sinfos_raw_base_write;
        if (!any_replay) {
            sinfos_raw_base_write = kv_raw->get_base()->prepare(ubatches_raw);
            if (sinfos_raw_base_write.empty()) {
                return nullptr;
            }
        } else {
            base_idx_for_u.assign(ubatches.size(), -1);
            for (size_t u = 0; u < ubatches_raw.size(); ++u) {
                llama_ubatch bu = dsv4_build_base_replay_ubatch(ubatches_raw[u], replay_cutoff);
                if (bu.n_tokens > 0) {
                    base_idx_for_u[u] = (int32_t) ubatches_base.size();
                    ubatches_base.push_back(std::move(bu));
                }
            }
            if (!ubatches_base.empty()) {
                sinfos_raw_base_write = kv_raw->get_base()->prepare(ubatches_base);
                if (sinfos_raw_base_write.empty()) {
                    return nullptr;
                }
            }
        }

        auto sinfos_raw_swa_write = kv_raw->get_swa()->prepare(ubatches_raw);
        if (sinfos_raw_swa_write.empty()) {
            return nullptr;
        }

        auto sinfos_raw_swa_read = dsv4_build_raw_read_sinfos(sinfos_raw_swa_write, ubatches);

        llama_kv_cache::slot_info_vec_t sinfos_dec_write;
        llama_kv_cache::slot_info_vec_t sinfos_dec_read;
        std::vector<llama_ubatch> ubatches_dec;
        if (kv_raw_dec && !enc_only) {
            ubatches_dec = ubatches_raw;
            sinfos_dec_write = kv_raw_dec->prepare(ubatches_dec);
            if (sinfos_dec_write.empty()) {
                return nullptr;
            }
            sinfos_dec_read = dsv4_build_raw_read_sinfos(sinfos_dec_write, ubatches);
        }

        std::vector<llama_dsv4_ced_plan> ced_plans(ubatches.size());
        if (enc_only) {
            for (size_t u = 0; u < ubatches.size(); ++u) {
                auto & p = ced_plans[u];
                p.mode          = LLAMA_DSV4_CED_ENC_ONLY;
                p.tail_keep_max = ced_tail_cap;
                if (any_replay) {
                    bool all_replay = true;
                    const auto & ub = ubatches[u];
                    for (uint32_t i = 0; i < ub.n_tokens && all_replay; ++i) {
                        if (ub.is_pad(i)) {
                            continue;
                        }
                        for (int32_t s = 0; s < ub.n_seq_id[i]; ++s) {
                            const llama_seq_id sid = ub.seq_id[i][s];
                            const llama_pos rc = (sid >= 0 && (size_t) sid < replay_cutoff.size()) ? replay_cutoff[sid] : -1;
                            if (rc < 0 || ub.pos[i] > rc) {
                                all_replay = false;
                                break;
                            }
                        }
                    }
                    p.comp_read_only = all_replay;
                }
            }
        }

        return std::make_unique<llama_kv_cache_dsv4_context>(
                this,
                std::move(sinfos_raw_base_write),
                std::move(sinfos_raw_swa_write),
                std::move(sinfos_raw_swa_read),
                std::move(sinfos_dec_write),
                std::move(sinfos_dec_read),
                std::move(ubatches),
                std::move(ubatches_raw),
                std::move(ubatches_dec),
                std::move(ced_plans),
                std::move(ubatches_base),
                std::move(base_idx_for_u));
    };

    // Independent sequences can share an equal-length ubatch.
    // Coupled sequence sets still serialize until
    // DSV4 has explicit shared-state handling for compressed streams.
    do {
        balloc.split_reset();

        std::vector<llama_ubatch> ubatches;
        while (true) {
            llama_ubatch ubatch;
            if (has_coupled) {
                ubatch = balloc.split_seq(n_ubatch);
            } else {
                // [TAG_RECURRENT_ROLLBACK_SPLITS]
                // the trailing (1 + n_rs_seq) tokens of each seq must stay in the same ubatch
                // sequences of different lengths share the ubatch with padding rows
                // only pad group prefills (enc_only or batches with non-output prompt tokens), not unequal decode batches
                const bool allow_pad = pads_prompts() && (enc_only || balloc.get_n_outputs() < balloc.get_n_tokens());
                ubatch = allow_pad ?
                    balloc.split_equal_pad(n_ubatch, n_rs_seq > 0 ? n_rs_seq + 1 : 0, &seq_map) :
                    balloc.split_equal(n_ubatch, raw_per_seq || comp_per_seq, n_rs_seq > 0 ? n_rs_seq + 1 : 0, &seq_map);
            }

            if (ubatch.n_tokens == 0) {
                break;
            }
            ubatches.push_back(std::move(ubatch)); // NOLINT
        }

        if (balloc.get_n_used() < balloc.get_n_tokens()) {
            break;
        }

        if (auto ctx = make_context(std::move(ubatches))) {
            return ctx;
        }
    } while (false);

    return std::make_unique<llama_kv_cache_dsv4_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
}

llama_memory_context_ptr llama_kv_cache_dsv4::init_dec_only(
        llama_seq_id seq_id,
        std::vector<llama_ubatch> ubatches,
        std::vector<llama_dsv4_ced_plan> ced_plans) {
    GGML_UNUSED(seq_id);
    if (!kv_raw_dec || ubatches.empty() || ubatches.size() != ced_plans.size()) {
        return std::make_unique<llama_kv_cache_dsv4_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
    }

    auto sinfos_dec_write = kv_raw_dec->prepare(ubatches);
    if (sinfos_dec_write.empty()) {
        return std::make_unique<llama_kv_cache_dsv4_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
    }
    auto sinfos_dec_read = dsv4_build_raw_read_sinfos(sinfos_dec_write, ubatches);

    const uint32_t ratio_hca   = hca_state->get_ratio();
    const uint32_t kv_hca_size = kv_hca->get_size();
    std::vector<llama_kv_cache_dsv4_context::comp_plan> plans_hca(ubatches.size());
    for (size_t u = 0; u < ubatches.size(); ++u) {
        const auto & ub = ubatches[u];
        auto & plan = plans_hca[u];
        plan.n_stream = dsv4_comp_graph_n_stream(ub, hca_state->get_n_stream());
        plan.n_visible.resize(ub.n_tokens);
        int64_t max_nv = 0;
        for (uint32_t i = 0; i < ub.n_tokens; ++i) {
            const llama_pos pos = ub.pos[i];
            const int64_t nv = pos >= 0 ? (int64_t) (pos + 1)/ratio_hca : 0;
            plan.n_visible[i] = (int32_t) nv;
            max_nv = std::max(max_nv, nv);
        }
        plan.n_kv = std::min<int64_t>(kv_hca_size, std::max<int64_t>(GGML_PAD(max_nv, 256u), 256));
        // a reservation for more cells (ubatch_auto): the rows visible after them, as dsv4_build_reserve_comp_plan
        if (const uint32_t n_cells = llama_memory_reserve_n_cells(); n_cells > 0) {
            plan.n_kv = std::min<int64_t>(kv_hca_size, std::max<int64_t>(plan.n_kv, GGML_PAD((n_cells + ratio_hca - 1)/ratio_hca, 256u)));
        }
        ced_plans[u].mode = LLAMA_DSV4_CED_DEC_ONLY;
    }

    return std::make_unique<llama_kv_cache_dsv4_context>(
            this,
            std::move(sinfos_dec_write),
            std::move(sinfos_dec_read),
            std::move(ubatches),
            std::move(plans_hca),
            std::move(ced_plans));
}

llama_memory_context_ptr llama_kv_cache_dsv4::init_enc_replay(
        llama_seq_id seq_id,
        llama_pos target_pos,
        llama_pos p_h_min,
        llama_batch_allocr & balloc,
        uint32_t n_ubatch) {
    if (!ced_enabled() || seq_id < 0 || (uint32_t) seq_id >= n_seq_max || target_pos < 0) {
        return std::make_unique<llama_kv_cache_dsv4_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
    }

    const auto & batch = balloc.get_batch();
    if (dsv4_batch_has_coupled(batch)) {
        return std::make_unique<llama_kv_cache_dsv4_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
    }

    const bool raw_per_seq  = kv_raw->get_base()->get_n_stream() != 1;
    const bool comp_per_seq = csa_state->get_n_stream() > 1;

    balloc.split_reset();
    std::vector<llama_ubatch> ubatches;
    while (true) {
        llama_ubatch ubatch = balloc.split_equal(n_ubatch, raw_per_seq || comp_per_seq, 0);
        if (ubatch.n_tokens == 0) {
            break;
        }
        ubatches.push_back(std::move(ubatch)); // NOLINT
    }
    if (ubatches.empty() || balloc.get_n_used() < balloc.get_n_tokens()) {
        return std::make_unique<llama_kv_cache_dsv4_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
    }

    auto ubatches_raw = dsv4_build_raw_write_ubatches(ubatches);
    auto sinfos_raw_swa_write = kv_raw->get_swa()->prepare(ubatches_raw);
    if (sinfos_raw_swa_write.empty()) {
        return std::make_unique<llama_kv_cache_dsv4_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
    }
    auto sinfos_raw_swa_read = dsv4_build_raw_read_sinfos(sinfos_raw_swa_write, ubatches);

    const uint32_t  ratio_csa       = csa_state->get_ratio();
    const uint32_t  kv_csa_size     = kv_csa->get_size();
    const uint32_t  state_size      = csa_state->get_state_size();
    const llama_pos p_persist_start = std::max<llama_pos>(0, target_pos + 1 - (llama_pos) state_size);
    const int64_t   stream_off      = dsv4_stream_offset(seq_map, csa_state->get_n_stream(), seq_id, state_size);

    std::vector<llama_kv_cache_dsv4_context::comp_plan> plans_csa(ubatches.size());
    std::vector<llama_kv_cache_dsv4_context::comp_plan> plans_hca(ubatches.size());
    std::vector<llama_dsv4_ced_plan>                    ced_plans(ubatches.size());

    struct persist_row {
        int32_t dst;
        int32_t src;
    };

    for (size_t u = 0; u < ubatches.size(); ++u) {
        const auto & ub = ubatches[u];
        auto & plan = plans_csa[u];
        plan.n_stream = dsv4_comp_graph_n_stream(ub, csa_state->get_n_stream());
        plan.n_visible.resize(ub.n_tokens);

        std::vector<persist_row> persist_rows;

        int64_t max_nv = 0;
        uint32_t n_keep = 0;
        for (uint32_t i = 0; i < ub.n_tokens; ++i) {
            const llama_pos pos = ub.pos[i];
            const int64_t nv = pos >= 0 ? (int64_t) (pos + 1) / ratio_csa : 0;
            plan.n_visible[i] = (int32_t) nv;
            max_nv = std::max(max_nv, nv);

            if (pos >= p_persist_start && pos <= target_pos) {
                persist_rows.push_back({ (int32_t) (stream_off + pos % state_size), (int32_t) i });
            }
            if (pos >= p_h_min && pos <= target_pos) {
                n_keep++;
            }
        }
        std::sort(persist_rows.begin(), persist_rows.end(),
                [](const persist_row & a, const persist_row & b) {
                    return a.dst < b.dst;
                });
        for (const persist_row & row : persist_rows) {
            plan.state_persist_src_idxs.push_back(row.src);
            plan.state_persist_dst_idxs.push_back(row.dst);
        }
        plan.n_kv = std::min<int64_t>(kv_csa_size, std::max<int64_t>(GGML_PAD(max_nv, 256u), 256));
        if (const uint32_t n_cells = llama_memory_reserve_n_cells(); n_cells > 0) {
            plan.n_kv = std::min<int64_t>(kv_csa_size, std::max<int64_t>(plan.n_kv, GGML_PAD((n_cells + ratio_csa - 1) / ratio_csa, 256u)));
        }

        plans_hca[u].n_stream = plan.n_stream;
        plans_hca[u].n_kv     = 0;

        ced_plans[u].mode           = LLAMA_DSV4_CED_ENC_ONLY;
        ced_plans[u].comp_read_only = true;
        ced_plans[u].tail_keep_max  = n_keep > 0 ? std::min<uint32_t>(n_keep, ced_tail_cap) : 1u;
    }

    return std::make_unique<llama_kv_cache_dsv4_context>(
            this,
            std::move(sinfos_raw_swa_write),
            std::move(sinfos_raw_swa_read),
            std::move(ubatches),
            std::move(ubatches_raw),
            std::move(plans_csa),
            std::move(plans_hca),
            std::move(ced_plans));
}

void llama_kv_cache_dsv4::swa_rollback_prepare(llama_seq_id seq_id, llama_pos target_pos) {
    GGML_ASSERT(ced_enabled());
    GGML_ASSERT(seq_id >= 0 && (uint32_t) seq_id < n_seq_max);
    GGML_ASSERT(target_pos >= 0);

    kv_raw->get_base()->seq_rm(seq_id, target_pos + 1, -1);
    kv_raw->get_swa()->seq_rm(seq_id, -1, -1);
    ced_reset_dec_seq(seq_id);
    ced_clear_tail(seq_id, false);
    rs_idx[seq_id] = 0;
    rs_max[seq_id] = 0;
    replay_cutoff[seq_id] = target_pos;
}

void llama_kv_cache_dsv4::set_replay_pos_max(llama_seq_id seq_id, llama_pos pos) {
    if (seq_id >= 0 && (uint32_t) seq_id < n_seq_max) {
        replay_pos_max[seq_id] = pos;
    }
}

llama_pos llama_kv_cache_dsv4::get_replay_pos_max(llama_seq_id seq_id) const {
    if (seq_id < 0 || (uint32_t) seq_id >= n_seq_max) {
        return -1;
    }
    return replay_pos_max[seq_id];
}

llama_pos llama_kv_cache_dsv4::get_replay_cutoff(llama_seq_id seq_id) const {
    if (seq_id < 0 || (uint32_t) seq_id >= n_seq_max) {
        return -1;
    }
    return replay_cutoff[seq_id];
}

void llama_kv_cache_dsv4::clear_replay_cutoff(llama_seq_id seq_id) {
    if (seq_id < 0) {
        std::fill(replay_cutoff.begin(), replay_cutoff.end(), -1);
    } else if ((uint32_t) seq_id < n_seq_max) {
        replay_cutoff[seq_id] = -1;
    }
}

llama_pos llama_kv_cache_dsv4::seq_swa_pos_max(llama_seq_id seq_id) const {
    if (!kv_raw || !kv_raw->get_swa() || seq_id < 0 || (uint32_t) seq_id >= n_seq_max) {
        return -1;
    }
    return kv_raw->get_swa()->seq_pos_max(seq_id);
}

llama_memory_context_ptr llama_kv_cache_dsv4::init_full_enc_only() {
    return std::make_unique<llama_kv_cache_dsv4_context>(this, LLAMA_DSV4_CED_ENC_ONLY);
}

llama_memory_context_ptr llama_kv_cache_dsv4::init_full_dec_only() {
    return std::make_unique<llama_kv_cache_dsv4_context>(this, LLAMA_DSV4_CED_DEC_ONLY);
}

llama_memory_context_ptr llama_kv_cache_dsv4::init_full() {
    return std::make_unique<llama_kv_cache_dsv4_context>(this, LLAMA_DSV4_CED_FULL);
}

llama_memory_context_ptr llama_kv_cache_dsv4::init_update(llama_context * lctx, bool optimize) {
    return std::make_unique<llama_kv_cache_dsv4_context>(
            this,
            lctx,
            optimize,
            std::move(csa_state->sc_info),
            std::move(hca_state->sc_info),
            std::move(lid_state->sc_info));
}

llama_graph_parts llama_kv_cache_dsv4::get_graph_parts(const llama_cparams & cparams) const {
    llama_graph_parts res;
    res.n_short = LLAMA_DSV4_GATHER_SEQ_TOKENS;
    if (!ced_enabled()) {
        return res;
    }
    const uint32_t n_dec = get_ced_dec_ubatch_cap();
    res.n_all_max  = cparams.causal_attn ? n_dec : 0;
#ifdef LLAMA_PLAYGROUND
    if (llama_playground::get().whole_graph()) {
        return res;
    }
#endif
    res.n_tail_max = n_dec > 0 ? std::min(ced_tail_cap, n_dec) : ced_tail_cap;
    for (uint32_t s = 0; s < n_seq_max; ++s) {
        const llama_pos n_due = seq_pos_max((llama_seq_id) s) - seq_dec_pos_max((llama_seq_id) s);
        res.n_tail_due = std::max(res.n_tail_due, std::min(ced_tail_cap, (uint32_t) std::max<llama_pos>(0, n_due)));
    }

    // the decoder is left out of a prompt pass unless something reads more of it than the last rows
    bool split = !cparams.training && cparams.causal_attn && !cparams.embeddings && !cparams.embeddings_nextn &&
        cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT;
    bool layer_inp = false;
    for (size_t il = 0; il < cparams.embeddings_layer_inp.size(); ++il) {
        if (cparams.embeddings_layer_inp[il]) {
            layer_inp = true;
            split = split && (int32_t) il >= ced_dec_layer && il < ced_n_layer;
        }
    }
    res.split = split && (!layer_inp ||
            (cparams.embeddings_layer_inp_tail > 0 && cparams.embeddings_layer_inp_tail <= cparams.n_batch));
    return res;
}

llama_memory_context_ptr llama_kv_cache_dsv4::init_full_part(llama_graph_part part) {
    switch (part) {
        case LLAMA_GRAPH_PART_PASS: return init_full_enc_only();
        case LLAMA_GRAPH_PART_TAIL: return init_full_dec_only();
        default:                    return init_full();
    }
}

bool llama_kv_cache_dsv4::pads_prompts() const {
    return pad && n_seq_max > 1 && seq_stream(0) >= 0;
}

bool llama_kv_cache_dsv4::get_can_shift() const {
    // Compressed row metadata uses block-derived positions. Keep shifting
    // disabled until DSV4 compressed-cache shift semantics are wired.
    return false;
}

bool llama_kv_cache_dsv4::is_sparse() const {
    return (kv_csa && kv_csa->is_sparse()) || (kv_hca && kv_hca->is_sparse());
}

bool llama_kv_cache_dsv4::get_can_cap() const {
    return (kv_csa && kv_csa->get_can_cap()) || (kv_hca && kv_hca->get_can_cap());
}

uint32_t llama_kv_cache_dsv4::get_seq_cap(llama_seq_id seq_id) const {
    if (!is_sparse() || seq_id < 0 || (uint32_t) seq_id >= n_seq_max) {
        return 0;
    }
    // the cells that all the compressed caches have rows for (see split_caps)
    const uint32_t n_cells = kv_raw && kv_raw->get_base() ? kv_raw->get_base()->get_size() : UINT32_MAX;
    uint64_t res = n_cells;
    for (const auto & [kv, ratio] : comp_caches()) {
        const uint32_t rows = kv->get_stream_cap(seq_map[seq_id]);
        if (kv->is_sparse() && rows < kv->get_size()) {
            res = std::min<uint64_t>(res, rows > 0 ? (uint64_t) (rows - 1)*ratio : 0);
        }
    }
    return (uint32_t) res;
}

std::vector<std::pair<llama_kv_cache *, uint32_t>> llama_kv_cache_dsv4::comp_caches() const {
    std::vector<std::pair<llama_kv_cache *, uint32_t>> res;
    if (kv_csa) {
        res.emplace_back(kv_csa.get(), csa_state->get_ratio());
    }
    if (kv_hca) {
        res.emplace_back(kv_hca.get(), hca_state->get_ratio());
    }
    if (kv_lid) {
        res.emplace_back(kv_lid.get(), lid_state->get_ratio());
    }
    return res;
}

uint32_t llama_kv_cache_dsv4::get_cap() const {
    if (!is_sparse()) {
        return 0;
    }
    uint32_t sum = 0;
    for (uint32_t s = 0; s < n_seq_max; ++s) {
        sum += get_seq_cap((llama_seq_id) s);
    }
    return sum;
}

uint32_t llama_kv_cache_dsv4::get_max_stream_cap() const {
    if (!is_sparse()) {
        return 0;
    }
    uint32_t res = 0;
    for (uint32_t s = 0; s < n_seq_max; ++s) {
        res = std::max(res, get_seq_cap((llama_seq_id) s));
    }
    return res;
}

uint32_t llama_kv_cache_dsv4::get_seq_cells_end(llama_seq_id seq_id) const {
    if (seq_id < 0 || (uint32_t) seq_id >= n_seq_max) {
        return 0;
    }
    const llama_pos p = std::max(seq_pos_max(seq_id), replay_cutoff[seq_id]);
    return p >= 0 ? (uint32_t) (p + 1) : 0;
}

uint32_t llama_kv_cache_dsv4::get_cells_end() const {
    uint32_t res = 0;
    for (uint32_t s = 0; s < n_seq_max; ++s) {
        res = std::max(res, get_seq_cells_end((llama_seq_id) s));
    }
    return res;
}

void llama_kv_cache_dsv4::split_caps(const std::vector<uint32_t> & seq_caps, llama_memory_caps & out) const {
    std::vector<uint32_t> cells(n_seq_max, 0);
    for (uint32_t s = 0; s < n_seq_max; ++s) {
        cells[s] = std::max(s < seq_caps.size() ? seq_caps[s] : 0, get_seq_cells_end((llama_seq_id) s));
    }
    // the raw windows of a sequence are mapped whole
    for (llama_kv_cache * kv : { kv_raw ? kv_raw->get_swa() : nullptr, kv_raw_dec.get() }) {
        if (kv && kv->is_sparse()) {
            std::vector<uint32_t> caps(n_seq_max, 0);
            for (uint32_t s = 0; s < n_seq_max; ++s) {
                caps[s] = cells[s] > 0 ? kv->get_size() : 0;
            }
            kv->split_caps(caps, out);
        }
    }
    // a row per ratio cells, and the last one for the blocks that pad a ubatch (dsv4_build_comp_plan)
    for (const auto & [kv, ratio] : comp_caches()) {
        if (kv->is_sparse()) {
            std::vector<uint32_t> caps(n_seq_max, 0);
            for (uint32_t s = 0; s < n_seq_max; ++s) {
                if (cells[s] > 0) {
                    caps[seq_map[s]] = std::min(kv->get_size(), dsv4_comp_size(cells[s], ratio) + 1);
                }
            }
            out.emplace_back(kv, std::move(caps));
        }
    }
}

void llama_kv_cache_dsv4::clear(bool data) {
    kv_raw->clear(data);
    if (kv_raw_dec) {
        kv_raw_dec->clear(true);
        ced_clear_tail(-1, data);
    }
    std::fill(replay_pos_max.begin(), replay_pos_max.end(), -1);
    std::fill(replay_cutoff.begin(), replay_cutoff.end(), -1);
    std::iota(seq_map.begin(), seq_map.end(), 0);
    clear_compressed(-1, true); // DSV4 compressed buffers must never expose stale/uninit rows
}

bool llama_kv_cache_dsv4::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    if (p1 >= 0) {
        return false;
    }

    if (p0 > 0) {
        if (seq_id < 0 || (uint32_t) seq_id >= n_seq_max) {
            return false;
        }

        const llama_pos pos_max = kv_raw->seq_pos_max(seq_id);
        if (p0 > pos_max) {
            bool res = true;

            res = res & kv_raw->seq_rm(seq_id, p0, -1);
            if (kv_raw_dec) {
                res = res & kv_raw_dec->seq_rm(seq_id, p0, -1);
            }
            res = res & kv_csa->seq_rm(seq_id, p0/csa_state->get_ratio(), -1);
            res = res & kv_hca->seq_rm(seq_id, p0/hca_state->get_ratio(), -1);
            res = res & kv_lid->seq_rm(seq_id, p0/lid_state->get_ratio(), -1);

            return res;
        }

        const llama_pos rollback = pos_max - (p0 - 1);
        if (rollback < 1 || rollback > (llama_pos) rs_max[seq_id]) {
            return false;
        }

        // pending rollback is single-use: stacked partial removals don't compose
        if (rs_idx[seq_id] != 0) {
            return false;
        }

        bool res = kv_raw->seq_rm(seq_id, p0, p1);
        if (res && kv_raw_dec) {
            if (kv_raw_dec->seq_pos_max(seq_id) >= p0) {
                res = res & kv_raw_dec->seq_rm(seq_id, p0, p1);
            }
            ced_trim_tail_after(seq_id, p0 - 1);
        }
        if (res) {
            rs_idx[seq_id] = (uint32_t) rollback;
        }

        return res;
    }

    bool res = kv_raw->seq_rm(seq_id, p0, p1);
    if (kv_raw_dec) {
        if (seq_id < 0) {
            kv_raw_dec->clear(true);
        } else {
            res = res & kv_raw_dec->seq_rm(seq_id, p0, p1);
        }
        ced_clear_tail(seq_id, false);
    }

    if (res) {
        if (seq_id >= 0 && (uint32_t) seq_id < n_seq_max) {
            replay_pos_max[seq_id] = -1;
            replay_cutoff[seq_id]  = -1;
        } else {
            std::fill(replay_pos_max.begin(), replay_pos_max.end(), -1);
            std::fill(replay_cutoff.begin(),  replay_cutoff.end(),  -1);
        }
        clear_compressed(seq_id, true);
    }

    return res;
}

void llama_kv_cache_dsv4::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    GGML_ASSERT(p0 <= 0 && p1 < 0 && "DSV4 only supports full sequence copies");

    kv_raw->seq_cp(seq_id_src, seq_id_dst, p0, p1);
    if (kv_raw_dec) {
        kv_raw_dec->seq_cp(seq_id_src, seq_id_dst, p0, p1);
        if (seq_id_src != seq_id_dst &&
                seq_id_src >= 0 && (uint32_t) seq_id_src < n_seq_max &&
                seq_id_dst >= 0 && (uint32_t) seq_id_dst < n_seq_max) {
            ced_tails[seq_id_dst] = ced_tails[seq_id_src];
        }
    }
    const llama_pos p_src = std::max(seq_pos_max(seq_id_src), kv_raw->get_base()->seq_pos_max(seq_id_src));
    kv_csa->seq_cp(seq_id_src, seq_id_dst, -1, -1, dsv4_state_n_used_k_rows(p_src, csa_state->get_ratio(), kv_csa->get_size()));
    kv_hca->seq_cp(seq_id_src, seq_id_dst, -1, -1, dsv4_state_n_used_k_rows(p_src, hca_state->get_ratio(), kv_hca->get_size()));
    kv_lid->seq_cp(seq_id_src, seq_id_dst, -1, -1, dsv4_state_n_used_k_rows(p_src, lid_state->get_ratio(), kv_lid->get_size()));

    csa_state->seq_cp(seq_id_src, seq_id_dst, rs_idx[seq_id_src]);
    hca_state->seq_cp(seq_id_src, seq_id_dst, rs_idx[seq_id_src]);
    lid_state->seq_cp(seq_id_src, seq_id_dst, rs_idx[seq_id_src]);

    if (seq_id_src != seq_id_dst) {
        rs_idx[seq_id_dst] = 0;
        rs_max[seq_id_dst] = 0;
        replay_cutoff[seq_id_dst] = replay_cutoff[seq_id_src];
    }
}

void llama_kv_cache_dsv4::seq_keep(llama_seq_id seq_id) {
    GGML_ASSERT(seq_id >= 0 && (uint32_t) seq_id < n_seq_max);

    kv_raw->seq_keep(seq_id);
    if (kv_raw_dec) {
        kv_raw_dec->seq_keep(seq_id);
    }

    for (llama_seq_id id = 0; id < (llama_seq_id) n_seq_max; ++id) {
        if (id == seq_id) {
            continue;
        }

        kv_raw->seq_rm(id, -1, -1);
        if (kv_raw_dec) {
            kv_raw_dec->seq_rm(id, -1, -1);
            ced_clear_tail(id, false);
        }
        replay_pos_max[id] = -1;
        replay_cutoff[id]  = -1;
        clear_compressed(id, true);
    }
}

void llama_kv_cache_dsv4::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    kv_raw->seq_add(seq_id, p0, p1, shift);
    if (kv_raw_dec) {
        kv_raw_dec->seq_add(seq_id, p0, p1, shift);
    }
}

void llama_kv_cache_dsv4::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    kv_raw->seq_div(seq_id, p0, p1, d);
    if (kv_raw_dec) {
        kv_raw_dec->seq_div(seq_id, p0, p1, d);
    }
}

llama_pos llama_kv_cache_dsv4::seq_pos_min(llama_seq_id seq_id) const {
    if (seq_id < 0 || (uint32_t) seq_id >= n_seq_max) {
        return -1;
    }

    // The raw SWA cache may contain a wider window, but the compressed DSV4
    // state cannot be rolled back within that window. Report only the current
    // boundary so server-context uses checkpoints for rollback.
    return kv_raw->seq_pos_max(seq_id);
}

llama_pos llama_kv_cache_dsv4::seq_pos_max(llama_seq_id seq_id) const {
    if (seq_id < 0 || (uint32_t) seq_id >= n_seq_max) {
        return -1;
    }

    const llama_pos p = kv_raw->seq_pos_max(seq_id);
    if (p < 0 && replay_pos_max[seq_id] >= 0) {
        return replay_pos_max[seq_id];
    }
    return p;
}

int32_t llama_kv_cache_dsv4::seq_stream(llama_seq_id seq_id) const {
    if (n_seq_max == 1 || seq_id < 0 || (uint32_t) seq_id >= n_seq_max) {
        return -1;
    }
    return (int32_t) seq_map[seq_id];
}

void llama_kv_cache_dsv4::seq_stream_swap(llama_seq_id seq_id_a, llama_seq_id seq_id_b) {
    if (n_seq_max == 1 || seq_id_a == seq_id_b) {
        return;
    }
    GGML_ASSERT(seq_id_a >= 0 && (uint32_t) seq_id_a < n_seq_max);
    GGML_ASSERT(seq_id_b >= 0 && (uint32_t) seq_id_b < n_seq_max);

    // every cache and state has a stream per sequence, all with the same map
    kv_raw->seq_stream_swap(seq_id_a, seq_id_b);
    if (kv_raw_dec) {
        kv_raw_dec->seq_stream_swap(seq_id_a, seq_id_b);
    }
    // the compressed rows are written by index, the cells of their caches do not count them
    const llama_pos p_a = std::max(seq_pos_max(seq_id_a), replay_cutoff[seq_id_a]);
    const llama_pos p_b = std::max(seq_pos_max(seq_id_b), replay_cutoff[seq_id_b]);
    const auto n_rows = [&](const llama_kv_cache * kv, uint32_t ratio) {
        return std::max(dsv4_state_n_used_k_rows(p_a, ratio, kv->get_size()), dsv4_state_n_used_k_rows(p_b, ratio, kv->get_size()));
    };
    const uint32_t n_csa = n_rows(kv_csa.get(), csa_state->get_ratio());
    const uint32_t n_hca = n_rows(kv_hca.get(), hca_state->get_ratio());
    const uint32_t n_lid = n_rows(kv_lid.get(), lid_state->get_ratio());
    kv_csa->seq_stream_swap(seq_id_a, seq_id_b, n_csa);
    kv_hca->seq_stream_swap(seq_id_a, seq_id_b, n_hca);
    kv_lid->seq_stream_swap(seq_id_a, seq_id_b, n_lid);

    csa_state->swap_streams(seq_map[seq_id_a], seq_map[seq_id_b]);
    hca_state->swap_streams(seq_map[seq_id_a], seq_map[seq_id_b]);
    lid_state->swap_streams(seq_map[seq_id_a], seq_map[seq_id_b]);

    std::swap(seq_map[seq_id_a], seq_map[seq_id_b]);
    ++stream_swap_gen;
}

std::map<ggml_backend_buffer_type_t, size_t> llama_kv_cache_dsv4::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> mb = kv_raw->memory_breakdown();
    if (kv_raw_dec) {
        for (const auto & buft_size : kv_raw_dec->memory_breakdown()) {
            mb[buft_size.first] += buft_size.second;
        }
    }
    for (const auto & buft_size : kv_csa->memory_breakdown()) {
        mb[buft_size.first] += buft_size.second;
    }
    for (const auto & buft_size : kv_hca->memory_breakdown()) {
        mb[buft_size.first] += buft_size.second;
    }
    for (const auto & buft_size : kv_lid->memory_breakdown()) {
        mb[buft_size.first] += buft_size.second;
    }
    for (const auto & buft_size : csa_state->memory_breakdown()) {
        mb[buft_size.first] += buft_size.second;
    }
    for (const auto & buft_size : hca_state->memory_breakdown()) {
        mb[buft_size.first] += buft_size.second;
    }
    for (const auto & buft_size : lid_state->memory_breakdown()) {
        mb[buft_size.first] += buft_size.second;
    }
    return mb;
}

void llama_kv_cache_dsv4::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    const bool partial_only = flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;

    GGML_ASSERT(!kv_raw_dec || !ced_has_deferred(seq_id));

    const uint32_t magic   = DSV4_STATE_MAGIC;
    const uint32_t version = kv_raw_dec ? DSV4_STATE_VERSION_CED : DSV4_STATE_VERSION;
    const uint32_t mode    = partial_only ? DSV4_STATE_MODE_PARTIAL : DSV4_STATE_MODE_FULL;

    io.write(&magic,   sizeof(magic));
    io.write(&version, sizeof(version));
    io.write(&mode,    sizeof(mode));

    kv_raw->state_write(io, seq_id, flags);
    if (kv_raw_dec) {
        kv_raw_dec->state_write(io, seq_id, flags);
    }

    if (!partial_only) {
        const llama_pos pos_max = seq_id >= 0 && !io.layout_only() ? kv_raw->seq_pos_max(seq_id) : -1;

        //FIXME : note that we conflate token positions with rows, which is not true for multi-modal case.
        const uint32_t n_rows_csa = seq_id >= 0 ?
            dsv4_state_n_used_k_rows(pos_max, csa_state->get_ratio(), kv_csa->get_size()) : kv_csa->get_size();
        const uint32_t n_rows_hca = seq_id >= 0 ?
            dsv4_state_n_used_k_rows(pos_max, hca_state->get_ratio(), kv_hca->get_size()) : kv_hca->get_size();
        const uint32_t n_rows_lid = seq_id >= 0 ?
            dsv4_state_n_used_k_rows(pos_max, lid_state->get_ratio(), kv_lid->get_size()) : kv_lid->get_size();

        dsv4_state_write_k_cache(io, kv_csa.get(), seq_id, flags, n_rows_csa, comp_il_src);
        dsv4_state_write_k_cache(io, kv_hca.get(), seq_id, flags, n_rows_hca, comp_il_src);
        dsv4_state_write_k_cache(io, kv_lid.get(), seq_id, flags, n_rows_lid, comp_il_src);
    }

    csa_state->state_write(io, seq_id, flags, rs_idx);
    hca_state->state_write(io, seq_id, flags, rs_idx);
    lid_state->state_write(io, seq_id, flags, rs_idx);
}

void llama_kv_cache_dsv4::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    uint32_t magic;
    uint32_t version;
    uint32_t mode = DSV4_STATE_MODE_FULL;

    io.read(&magic,   sizeof(magic));
    io.read(&version, sizeof(version));

    if (magic != DSV4_STATE_MAGIC) {
        throw std::runtime_error("DSV4 state magic mismatch");
    }
    const uint32_t expected_version = kv_raw_dec ? DSV4_STATE_VERSION_CED : DSV4_STATE_VERSION;
    if (version != expected_version) {
        throw std::runtime_error("DSV4 state version mismatch");
    }

    io.read(&mode, sizeof(mode));
    if (mode != DSV4_STATE_MODE_FULL && mode != DSV4_STATE_MODE_PARTIAL) {
        throw std::runtime_error("DSV4 state mode mismatch");
    }

    const bool partial_only = mode == DSV4_STATE_MODE_PARTIAL;
    if (partial_only != !!(flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY)) {
        throw std::runtime_error("DSV4 state flags mismatch");
    }

    kv_raw->state_read(io, seq_id, flags);
    if (kv_raw_dec) {
        if (seq_id >= 0) {
            kv_raw_dec->seq_rm(seq_id, -1, -1);
        }
        kv_raw_dec->state_read(io, seq_id, flags);
        ced_clear_tail(seq_id, false);
    }

    if (!partial_only) {
        clear_compressed(seq_id, true);

        dsv4_state_read_k_cache(io, kv_csa.get(), seq_id, flags, comp_il_src);
        dsv4_state_read_k_cache(io, kv_hca.get(), seq_id, flags, comp_il_src);
        dsv4_state_read_k_cache(io, kv_lid.get(), seq_id, flags, comp_il_src);

        // the io can defer the tensor reads until it is destroyed, so the mirrors are refilled before the next graph
        comp_mirrors_stale = true;
    }

    csa_state->state_read(io, seq_id, flags);
    hca_state->state_read(io, seq_id, flags);
    lid_state->state_read(io, seq_id, flags);

    if (seq_id >= 0) {
        GGML_ASSERT((uint32_t) seq_id < n_seq_max);
        rs_idx[seq_id] = 0;
        rs_max[seq_id] = 0;
    } else {
        std::fill(rs_idx.begin(), rs_idx.end(), 0);
        std::fill(rs_max.begin(), rs_max.end(), 0);
        std::iota(seq_map.begin(), seq_map.end(), 0);
    }
}

llama_kv_cache_iswa * llama_kv_cache_dsv4::get_raw() const {
    return kv_raw.get();
}

llama_kv_cache * llama_kv_cache_dsv4::get_csa() const {
    return kv_csa.get();
}

llama_kv_cache * llama_kv_cache_dsv4::get_hca() const {
    return kv_hca.get();
}

llama_kv_cache * llama_kv_cache_dsv4::get_lid() const {
    return kv_lid.get();
}

llama_dsv4_comp_state * llama_kv_cache_dsv4::get_csa_state() const {
    return csa_state.get();
}

llama_dsv4_comp_state * llama_kv_cache_dsv4::get_hca_state() const {
    return hca_state.get();
}

llama_dsv4_comp_state * llama_kv_cache_dsv4::get_lid_state() const {
    return lid_state.get();
}

int32_t llama_kv_cache_dsv4::get_comp_read_layer(int32_t il) const {
    return comp_read[il];
}

uint32_t llama_kv_cache_dsv4::get_n_rs_seq() const {
    return n_rs_seq;
}

const std::vector<uint32_t> & llama_kv_cache_dsv4::get_rs_idx() const {
    return rs_idx;
}

void llama_kv_cache_dsv4::update_rs_for_ubatch(const llama_ubatch & ubatch) {
    std::vector<uint32_t> n_seq_tokens(n_seq_max, 0);
    std::vector<llama_pos> max_pos_seen(n_seq_max, -1);

    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        if (ubatch.is_pad(i)) {
            continue;
        }
        for (int32_t s = 0; s < ubatch.n_seq_id[i]; ++s) {
            const llama_seq_id seq_id = ubatch.seq_id[i][s];
            if (seq_id >= 0 && (uint32_t) seq_id < n_seq_max) {
                max_pos_seen[seq_id] = std::max(max_pos_seen[seq_id], ubatch.pos[i]);
                if (replay_cutoff[seq_id] < 0 || ubatch.pos[i] > replay_cutoff[seq_id]) {
                    n_seq_tokens[seq_id]++;
                }
            }
        }
    }

    // the ubatch consumes any pending rollback (on new tokens) and leaves snapshots for its new tokens only
    if (n_rs_seq > 0) {
        for (uint32_t seq_id = 0; seq_id < n_seq_max; ++seq_id) {
            if (n_seq_tokens[seq_id] > 0) {
                rs_idx[seq_id] = 0;
                rs_max[seq_id] = std::min(n_seq_tokens[seq_id], n_rs_seq);
            }
        }
    }

    // Clear replay_cutoff once the replay has reached (or passed) target_pos
    for (uint32_t seq_id = 0; seq_id < n_seq_max; ++seq_id) {
        if (replay_cutoff[seq_id] >= 0 && max_pos_seen[seq_id] >= replay_cutoff[seq_id]) {
            replay_cutoff[seq_id] = -1;
        }
    }
}

void llama_kv_cache_dsv4::update_rs_for_ubatches(const std::vector<llama_ubatch> & ubatches) {
    for (const llama_ubatch & ubatch : ubatches) {
        update_rs_for_ubatch(ubatch);
    }
}

void llama_kv_cache_dsv4::refill_comp_mirrors() {
    if (!comp_mirrors_stale) {
        return;
    }

    comp_mirrors_stale = false;

    // a mirror gets the same rows as its source, so a whole copy is exact
    for (const llama_kv_cache * kv : { kv_csa.get(), kv_hca.get(), kv_lid.get() }) {
        for (uint32_t il : kv->get_layer_ids()) {
            const int32_t src = comp_il_src[il];
            if (src == (int32_t) il) {
                continue;
            }

            ggml_tensor * t_src = kv->get_k_storage(src);
            ggml_tensor * t_dst = kv->get_k_storage(il);
            GGML_ASSERT(t_src->type == t_dst->type && ggml_are_same_shape(t_src, t_dst));

            if (kv->is_sparse()) {
                std::vector<uint8_t> buf;
                for (uint32_t s = 0; s < kv->get_n_stream(); ++s) {
                    const uint32_t n_rows = kv->get_stream_cap(s);
                    if (n_rows == 0) {
                        continue;
                    }
                    const size_t n_bytes = (size_t) n_rows*t_src->nb[1];
                    buf.resize(n_bytes);
                    ggml_backend_tensor_get(t_src, buf.data(), (size_t) s*t_src->nb[2], n_bytes);
                    ggml_backend_tensor_set(t_dst, buf.data(), (size_t) s*t_dst->nb[2], n_bytes);
                }
            } else {
                ggml_backend_tensor_copy(t_src, t_dst);
            }
        }
    }
}

void llama_kv_cache_dsv4::clear_compressed(llama_seq_id seq_id, bool data) {
    if (seq_id < 0) {
        kv_csa->clear(data);
        kv_hca->clear(data);
        kv_lid->clear(data);
    } else {
        GGML_ASSERT((uint32_t) seq_id < n_seq_max);

        const auto clear_seq = [seq_id, data](llama_kv_cache * kv) {
            kv->seq_rm(seq_id, -1, -1);

            if (data) {
                //TODO: do not clear the kv-cache during `seq_rm`, ref: https://github.com/ggml-org/llama.cpp/pull/26490#discussion_r3798143663
                const uint32_t stream = kv->get_n_stream() > 1 ? kv->get_seq_to_stream()[seq_id] : 0;
                const uint32_t n_rows = kv->is_sparse() ? kv->get_stream_cap(stream) : UINT32_MAX;
                for (uint32_t il : kv->get_layer_ids()) {
                    dsv4_clear_tensor_stream(kv->get_k_storage(il), stream, n_rows);
                }
            }
        };

        clear_seq(kv_csa.get());
        clear_seq(kv_hca.get());
        clear_seq(kv_lid.get());
    }

    csa_state->clear(seq_id, data);
    hca_state->clear(seq_id, data);
    lid_state->clear(seq_id, data);

    if (seq_id >= 0) {
        rs_idx[seq_id] = 0;
        rs_max[seq_id] = 0;
    } else {
        std::fill(rs_idx.begin(), rs_idx.end(), 0);
        std::fill(rs_max.begin(), rs_max.end(), 0);
    }
}

bool llama_kv_cache_dsv4::ced_enabled() const {
    return ced_dec_layer >= 0 && kv_raw_dec != nullptr;
}

int32_t llama_kv_cache_dsv4::get_ced_dec_layer() const {
    return ced_dec_layer;
}

uint32_t llama_kv_cache_dsv4::get_ced_n_swa() const {
    return ced_n_swa;
}

uint32_t llama_kv_cache_dsv4::get_ced_hc_mult() const {
    return ced_hc_mult;
}

uint32_t llama_kv_cache_dsv4::get_ced_n_embd() const {
    return ced_n_embd;
}

uint32_t llama_kv_cache_dsv4::get_ced_tail_cap() const {
    return ced_tail_cap;
}

uint32_t llama_kv_cache_dsv4::get_ced_pending_tail_tokens() const {
    if (!ced_enabled()) {
        return 0;
    }
    uint32_t sum = 0;
    for (uint32_t s = 0; s < n_seq_max; ++s) {
        const llama_pos p_enc = seq_pos_max((llama_seq_id) s);
        const llama_pos p_dec = seq_dec_pos_max((llama_seq_id) s);
        if (p_enc > p_dec) {
            sum += std::min<uint32_t>(ced_tail_cap, (uint32_t) (p_enc - p_dec));
        }
    }
    return sum;
}

uint32_t llama_kv_cache_dsv4::get_ced_dec_ubatch_cap() const {
    if (!kv_raw_dec) {
        return 0;
    }
    const uint32_t sz = kv_raw_dec->get_size();
    return sz > ced_n_swa ? sz - ced_n_swa : sz;
}

void llama_kv_cache_dsv4::ced_ensure_tail_cap(uint32_t min_cap) {
    if (!ced_enabled() || min_cap <= ced_tail_cap) {
        return;
    }
    const size_t h_stride = (size_t) ced_hc_mult * ced_n_embd;
    const uint32_t old_cap = ced_tail_cap;
    for (auto & t : ced_tails) {
        if (t.count == 0) {
            t = {};
            continue;
        }
        std::vector<float>     new_h((size_t) min_cap * h_stride);
        std::vector<float>     new_pre((size_t) min_cap * ced_hc_mult);
        std::vector<llama_pos> new_pos(min_cap);
        std::vector<int8_t>    new_emb(min_cap);
        for (uint32_t k = 0; k < t.count; ++k) {
            const uint32_t src = (t.head + old_cap - t.count + k) % old_cap;
            std::memcpy(new_h.data()   + (size_t) k * h_stride,    t.h_enc.data()    + (size_t) src * h_stride,    h_stride * sizeof(float));
            std::memcpy(new_pre.data() + (size_t) k * ced_hc_mult, t.pre_prev.data() + (size_t) src * ced_hc_mult, ced_hc_mult * sizeof(float));
            new_pos[k] = t.pos[src];
            new_emb[k] = t.is_embd[src];
        }
        t.h_enc    = std::move(new_h);
        t.pre_prev = std::move(new_pre);
        t.pos      = std::move(new_pos);
        t.is_embd  = std::move(new_emb);
        t.head     = t.count % min_cap;
    }
    ced_tail_cap = min_cap;
}

bool llama_kv_cache_dsv4::ced_has_deferred(llama_seq_id seq_id) const {
    if (!ced_enabled()) {
        return false;
    }
    if (seq_id >= 0) {
        GGML_ASSERT((uint32_t) seq_id < n_seq_max);
        return kv_raw->seq_pos_max(seq_id) > kv_raw_dec->seq_pos_max(seq_id);
    }
    for (uint32_t s = 0; s < n_seq_max; ++s) {
        if (kv_raw->seq_pos_max((llama_seq_id) s) > kv_raw_dec->seq_pos_max((llama_seq_id) s)) {
            return true;
        }
    }
    return false;
}

llama_pos llama_kv_cache_dsv4::seq_dec_pos_max(llama_seq_id seq_id) const {
    if (seq_id < 0 || (uint32_t) seq_id >= n_seq_max) {
        return -1;
    }
    if (!kv_raw_dec) {
        return kv_raw->seq_pos_max(seq_id);
    }
    return kv_raw_dec->seq_pos_max(seq_id);
}

void llama_kv_cache_dsv4::ced_reset_dec_seq(llama_seq_id seq_id) {
    if (!kv_raw_dec || seq_id < 0 || (uint32_t) seq_id >= n_seq_max) {
        return;
    }
    kv_raw_dec->seq_rm(seq_id, -1, -1);
}

void llama_kv_cache_dsv4::ced_clear_tail(llama_seq_id seq_id, bool free_mem) {
    if (seq_id < 0) {
        for (auto & t : ced_tails) {
            if (free_mem) {
                t = {};
            } else {
                t.head  = 0;
                t.count = 0;
            }
        }
        return;
    }
    if ((uint32_t) seq_id < ced_tails.size()) {
        auto & t = ced_tails[seq_id];
        if (free_mem) {
            t = {};
        } else {
            t.head  = 0;
            t.count = 0;
        }
    }
}

void llama_kv_cache_dsv4::ced_trim_tail_after(llama_seq_id seq_id, llama_pos pos_max_keep) {
    if (!ced_enabled() || seq_id < 0 || (uint32_t) seq_id >= ced_tails.size()) {
        return;
    }
    auto & t = ced_tails[seq_id];
    const uint32_t cap = ced_tail_cap;
    while (t.count > 0) {
        const uint32_t last = (t.head + cap - 1) % cap;
        if (t.pos[last] <= pos_max_keep) {
            break;
        }
        t.head = last;
        t.count--;
    }
}

void llama_kv_cache_dsv4::ced_push_tail(
        llama_seq_id seq_id,
        const float     * h_enc,
        const float     * pre_prev,
        const llama_pos * pos,
        const int8_t    * is_embd,
        uint32_t          n_tokens) {
    if (!ced_enabled() || n_tokens == 0) {
        return;
    }
    GGML_ASSERT(seq_id >= 0 && (uint32_t) seq_id < ced_tails.size());

    auto & t = ced_tails[seq_id];
    const uint32_t cap = ced_tail_cap;
    const size_t h_stride = (size_t) ced_hc_mult * ced_n_embd;

    if (t.pos.size() < cap) {
        t.h_enc.resize((size_t) cap * h_stride);
        t.pre_prev.resize((size_t) cap * ced_hc_mult);
        t.pos.resize(cap);
        t.is_embd.resize(cap);
    }

    const uint32_t start = n_tokens > cap ? n_tokens - cap : 0;
    for (uint32_t i = start; i < n_tokens; ++i) {
        std::memcpy(t.h_enc.data()   + (size_t) t.head * h_stride,    h_enc    + (size_t) i * h_stride,    h_stride * sizeof(float));
        std::memcpy(t.pre_prev.data() + (size_t) t.head * ced_hc_mult, pre_prev + (size_t) i * ced_hc_mult, ced_hc_mult * sizeof(float));
        t.pos[t.head]     = pos[i];
        t.is_embd[t.head] = is_embd ? is_embd[i] : 0;
        t.head = (t.head + 1) % cap;
        if (t.count < cap) {
            t.count++;
        }
    }
}

void llama_kv_cache_dsv4::ced_extract_tail_range(
        llama_seq_id seq_id,
        llama_pos    p_start,
        std::vector<float>     & out_h,
        std::vector<float>     & out_pre,
        std::vector<llama_pos> & out_pos,
        std::vector<int8_t>    & out_is_embd) const {
    GGML_ASSERT(ced_enabled() && seq_id >= 0 && (uint32_t) seq_id < ced_tails.size());

    const auto & t = ced_tails[seq_id];
    const uint32_t cap = ced_tail_cap;
    GGML_ASSERT(t.count > 0 && t.pos.size() == cap);

    const uint32_t oldest_idx = (t.head + cap - t.count) % cap;
    GGML_ASSERT(t.pos[oldest_idx] <= p_start);

    uint32_t k_beg = 0;
    while (k_beg < t.count) {
        const uint32_t idx = (t.head + cap - t.count + k_beg) % cap;
        if (t.pos[idx] >= p_start) {
            break;
        }
        ++k_beg;
    }
    GGML_ASSERT(k_beg < t.count);

    const uint32_t n_out    = t.count - k_beg;
    const size_t   h_stride = (size_t) ced_hc_mult * ced_n_embd;

    out_h.resize((size_t) n_out * h_stride);
    out_pre.resize((size_t) n_out * ced_hc_mult);
    out_pos.resize(n_out);
    out_is_embd.resize(n_out);

    for (uint32_t j = 0; j < n_out; ++j) {
        const uint32_t src = (t.head + cap - t.count + k_beg + j) % cap;
        std::memcpy(out_h.data()   + (size_t) j * h_stride,    t.h_enc.data()    + (size_t) src * h_stride,    h_stride * sizeof(float));
        std::memcpy(out_pre.data() + (size_t) j * ced_hc_mult, t.pre_prev.data() + (size_t) src * ced_hc_mult, ced_hc_mult * sizeof(float));
        out_pos[j]     = t.pos[src];
        out_is_embd[j] = t.is_embd[src];
    }
}

void llama_kv_cache_dsv4::ced_compute_layer_bounds(
        llama_pos p_enc,
        llama_pos dec_pos_max,
        llama_pos p_out_min,
        const std::vector<llama_pos> & p_li_min,
        std::vector<llama_pos> & K_min,
        std::vector<llama_pos> & O_min) const {
    const int32_t L = (int32_t) ced_n_layer;
    K_min.assign(L, p_enc + 1);
    O_min.assign(L, p_enc + 1);

    if (!ced_enabled() || p_enc <= dec_pos_max) {
        return;
    }

    const llama_pos S        = (llama_pos) ced_n_swa - 1;
    const llama_pos p_floor  = std::max<llama_pos>(0, dec_pos_max + 1);
    const llama_pos p_kv_min = std::max<llama_pos>(p_floor, p_enc - S - (llama_pos) n_rs_seq);

    for (int32_t il = L - 1; il >= ced_dec_layer; --il) {
        llama_pos om = (il == L - 1) ? p_out_min : O_min[il];
        om = std::max(om, p_floor);
        O_min[il] = om;

        llama_pos km = p_kv_min;
        if (om <= p_enc) {
            km = std::min(km, std::max<llama_pos>(p_floor, om - S));
        }
        if ((size_t) il < p_li_min.size() && p_li_min[il] <= p_enc) {
            km = std::min(km, std::max<llama_pos>(p_floor, p_li_min[il]));
        }
        K_min[il] = km;

        if (il > ced_dec_layer) {
            O_min[il - 1] = om <= p_enc ? std::min(km, om) : km;
        }
    }
}

void llama_kv_cache_dsv4::ced_map_chunk_bounds(
        const llama_pos * chunk_pos,
        uint32_t n_chunk,
        const std::vector<llama_pos> & K_min,
        const std::vector<llama_pos> & O_min,
        std::vector<int32_t> & k_start,
        std::vector<int32_t> & o_start) const {
    k_start.assign(ced_n_layer, 0);
    o_start.assign(ced_n_layer, 0);
    if (!ced_enabled()) {
        return;
    }
    for (int32_t il = ced_dec_layer; il < (int32_t) ced_n_layer; ++il) {
        k_start[il] = (int32_t) (std::lower_bound(chunk_pos, chunk_pos + n_chunk, K_min[il]) - chunk_pos);
        o_start[il] = (int32_t) (std::lower_bound(chunk_pos, chunk_pos + n_chunk, O_min[il]) - chunk_pos);
    }
}

//
// llama_kv_cache_dsv4_raw_context
//

static llama_kv_cache::slot_info dsv4_build_full_sinfo(const llama_kv_cache * kv, bool single_stream = false) {
    const uint32_t n_stream = single_stream ? 1u : llama_memory_reserve_n_streams() > 0 ?
        std::min(kv->get_n_stream(), llama_memory_reserve_n_streams()) : kv->get_n_stream();

    llama_kv_cache::slot_info sinfo;
    sinfo.s0 = 0;
    sinfo.s1 = n_stream - 1;
    sinfo.resize(n_stream);
    for (uint32_t s = 0; s < n_stream; ++s) {
        sinfo.strm[s] = s;
        sinfo.idxs[s].resize(1, 0);
    }

    return sinfo;
}

llama_kv_cache_dsv4_raw_context::llama_kv_cache_dsv4_raw_context(
        llama_kv_cache_iswa * kv,
        llama_kv_cache * kv_dec,
        int32_t ced_dec_layer,
        llama_dsv4_ced_mode reserve_mode) :
    kv_swa(reserve_mode == LLAMA_DSV4_CED_DEC_ONLY ? nullptr : kv->get_swa()),
    kv_dec(reserve_mode == LLAMA_DSV4_CED_ENC_ONLY ? nullptr : kv_dec),
    ced_dec_layer(ced_dec_layer),
    ctx_base_mem(nullptr),
    ctx_swa_mem(nullptr),
    ctx_dec_mem(nullptr),
    n_kv(kv_swa ? kv_swa->get_size() : 0),
    n_kv_dec(this->kv_dec ? this->kv_dec->get_size() : 0),
    status(LLAMA_MEMORY_STATUS_SUCCESS) {
    if (kv_swa) {
        sinfos_read.push_back(dsv4_build_full_sinfo(kv_swa));
        sinfos_write = sinfos_read;
    }
    if (this->kv_dec) {
        sinfos_dec_read.push_back(dsv4_build_full_sinfo(this->kv_dec, false));
        sinfos_dec_write = sinfos_dec_read;
    }
}

llama_kv_cache_dsv4_raw_context::llama_kv_cache_dsv4_raw_context(
        llama_kv_cache_iswa * kv,
        llama_kv_cache * kv_dec,
        int32_t ced_dec_layer,
        llama_context * lctx,
        bool optimize) :
    kv_swa(kv->get_swa()),
    kv_dec(kv_dec),
    ced_dec_layer(ced_dec_layer),
    ctx_base_mem(kv->get_base()->init_update(lctx, optimize)),
    ctx_swa_mem(kv->get_swa()->init_update(lctx, optimize)),
    ctx_dec_mem(kv_dec ? kv_dec->init_update(lctx, optimize) : nullptr),
    n_kv(kv_swa->get_size()),
    n_kv_dec(kv_dec ? kv_dec->get_size() : 0),
    status(llama_memory_status_combine(
            llama_memory_status_combine(ctx_base_mem->get_status(), ctx_swa_mem->get_status()),
            ctx_dec_mem ? ctx_dec_mem->get_status() : LLAMA_MEMORY_STATUS_NO_UPDATE)) {
}

llama_kv_cache_dsv4_raw_context::llama_kv_cache_dsv4_raw_context(
        llama_kv_cache_iswa * kv,
        llama_kv_cache * kv_dec,
        int32_t ced_dec_layer,
        slot_info_vec_t sinfos_base_write,
        slot_info_vec_t sinfos_swa_write,
        slot_info_vec_t sinfos_swa_read,
        slot_info_vec_t sinfos_dec_write,
        slot_info_vec_t sinfos_dec_read,
        std::vector<llama_ubatch> ubatches,
        std::vector<llama_ubatch> ubatches_write,
        std::vector<llama_ubatch> ubatches_dec_write,
        std::vector<llama_ubatch> ubatches_base_write_in,
        std::vector<int32_t> base_idx_for_u_in) :
    kv_swa(kv->get_swa()),
    kv_dec(kv_dec),
    ced_dec_layer(ced_dec_layer),
    sinfos_write(std::move(sinfos_swa_write)),
    sinfos_read(std::move(sinfos_swa_read)),
    sinfos_dec_write(std::move(sinfos_dec_write)),
    sinfos_dec_read(std::move(sinfos_dec_read)),
    ubatches(std::move(ubatches)),
    ubatches_write(std::move(ubatches_write)),
    ubatches_dec_write(std::move(ubatches_dec_write)),
    ubatches_base_write(std::move(ubatches_base_write_in)),
    base_idx_for_u(std::move(base_idx_for_u_in)),
    ctx_base_mem(sinfos_base_write.empty() ? nullptr : std::make_unique<llama_kv_cache_context>(
                kv->get_base(), std::move(sinfos_base_write),
                this->base_idx_for_u.empty() ? this->ubatches_write : this->ubatches_base_write)),
    ctx_swa_mem(nullptr),
    ctx_dec_mem(nullptr),
    n_kv(kv_swa ? kv_swa->get_size() : 0),
    n_kv_dec(kv_dec ? kv_dec->get_size() : 0),
    status(LLAMA_MEMORY_STATUS_SUCCESS) {
}

bool llama_kv_cache_dsv4_raw_context::next() {
    if (ubatches.empty()) {
        return true;
    }

    if (ctx_base_mem && (base_idx_for_u.empty() || base_idx_for_u[i_next] >= 0)) {
        ctx_base_mem->next();
    }

    if (++i_next >= ubatches.size()) {
        return false;
    }

    return true;
}

bool llama_kv_cache_dsv4_raw_context::apply() {
    bool res = true;

    if (ctx_base_mem && (base_idx_for_u.empty() || base_idx_for_u[i_next] >= 0)) {
        res = res & ctx_base_mem->apply();
    }
    if (ctx_swa_mem) {
        res = res & ctx_swa_mem->apply();
    }
    if (ctx_dec_mem) {
        res = res & ctx_dec_mem->apply();
    }
    if (!ubatches_write.empty()) {
        kv_swa->apply_ubatch(sinfos_write[i_next], ubatches_write[i_next]);
        n_kv = kv_swa->get_n_kv(sinfos_read[i_next]);
        kv_swa->read_cells(sinfos_read[i_next], n_kv);
    }
    if (kv_dec && !ubatches_dec_write.empty()) {
        kv_dec->apply_ubatch(sinfos_dec_write[i_next], ubatches_dec_write[i_next]);
        n_kv_dec = kv_dec->get_n_kv(sinfos_dec_read[i_next]);
        kv_dec->read_cells(sinfos_dec_read[i_next], n_kv_dec);
    }

    return res;
}

llama_memory_status llama_kv_cache_dsv4_raw_context::get_status() const {
    return status;
}

const llama_ubatch & llama_kv_cache_dsv4_raw_context::get_ubatch() const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    return ubatches[i_next];
}

bool llama_kv_cache_dsv4_raw_context::has_enc() const {
    return kv_swa != nullptr && (ubatches.empty() || !ubatches_write.empty());
}

bool llama_kv_cache_dsv4_raw_context::has_dec() const {
    return kv_dec != nullptr && (ubatches.empty() || !ubatches_dec_write.empty());
}

uint32_t llama_kv_cache_dsv4_raw_context::get_n_kv() const {
    return n_kv;
}

uint32_t llama_kv_cache_dsv4_raw_context::get_n_kv_dec() const {
    return n_kv_dec;
}

uint32_t llama_kv_cache_dsv4_raw_context::get_n_write() const {
    if (ubatches_write.empty()) {
        return 0;
    }

    return ubatches_write[i_next].n_tokens;
}

uint32_t llama_kv_cache_dsv4_raw_context::get_n_write_dec() const {
    if (ubatches_dec_write.empty()) {
        return 0;
    }

    return ubatches_dec_write[i_next].n_tokens;
}

ggml_tensor * llama_kv_cache_dsv4_raw_context::get_k(ggml_context * ctx, int32_t il) const {
    if (kv_dec && ced_dec_layer >= 0 && il >= ced_dec_layer) {
        return kv_dec->get_k(ctx, il, n_kv_dec, sinfos_dec_read[i_next]);
    }
    return kv_swa->get_k(ctx, il, n_kv, sinfos_read[i_next]);
}

ggml_tensor * llama_kv_cache_dsv4_raw_context::cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il) const {
    const bool use_dec = kv_dec && ced_dec_layer >= 0 && il >= ced_dec_layer;
    const llama_kv_cache * target_kv = use_dec ? kv_dec : kv_swa;
    const auto & sinfo = use_dec ? sinfos_dec_write[i_next] : sinfos_write[i_next];

    if (k_cur->ne[2] == k_idxs->ne[0]) {
        return target_kv->cpy_k(ctx, k_cur, k_idxs, il, sinfo);
    }

    // k_idxs may be expanded to one block per stream while k_cur is only
    // the token block. Keep zero deps on all copies so each write executes.
    const int64_t n_fanout = (int64_t) sinfo.size()*sinfo.n_stream();

    GGML_ASSERT(sinfo.n_stream() > 1);
    GGML_ASSERT(k_cur->ne[2] == (int64_t) sinfo.size());
    GGML_ASSERT(k_idxs->ne[0] == n_fanout);

    ggml_tensor * res = nullptr;
    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        ggml_tensor * k_idxs_s = ggml_view_1d(ctx, k_idxs, sinfo.size(), s*sinfo.size()*ggml_element_size(k_idxs));
        ggml_tensor * cur = target_kv->cpy_k(ctx, k_cur, k_idxs_s, il, sinfo);
        if (res == nullptr) {
            res = cur;
        } else {
            res = ggml_add(ctx, res, ggml_sub(ctx, cur, cur));
        }
    }

    return res;
}

ggml_tensor * llama_kv_cache_dsv4_raw_context::build_input_k_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const {
    const uint32_t n_tokens = ubatches_write.empty() ? ubatch.n_tokens : ubatches_write[i_next].n_tokens;

    ggml_tensor * k_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens);
    ggml_set_input(k_idxs);

    return k_idxs;
}

ggml_tensor * llama_kv_cache_dsv4_raw_context::build_input_k_idxs_dec(ggml_context * ctx, const llama_ubatch & ubatch) const {
    const uint32_t n_tokens = ubatches_dec_write.empty() ? ubatch.n_tokens : ubatches_dec_write[i_next].n_tokens;

    ggml_tensor * k_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens);
    ggml_set_input(k_idxs);

    return k_idxs;
}

std::vector<ggml_tensor *> llama_kv_cache_dsv4_raw_context::get_k_rot() const {
    std::vector<ggml_tensor *> res;
    if (kv_swa) {
        res = kv_swa->get_k_rot();
    }
    if (kv_dec) {
        auto dec_rot = kv_dec->get_k_rot();
        if (res.empty()) {
            return dec_rot;
        }
        for (size_t il = 0; il < res.size() && il < dec_rot.size(); ++il) {
            if (dec_rot[il] != nullptr) {
                res[il] = dec_rot[il];
            }
        }
    }
    return res;
}

void llama_kv_cache_dsv4_raw_context::set_input_k_idxs(ggml_tensor * dst) const {
    kv_swa->set_input_k_idxs(dst, &ubatches_write[i_next], sinfos_write[i_next]);
}

void llama_kv_cache_dsv4_raw_context::set_input_k_idxs_dec(ggml_tensor * dst) const {
    GGML_ASSERT(kv_dec != nullptr);
    kv_dec->set_input_k_idxs(dst, &ubatches_dec_write[i_next], sinfos_dec_write[i_next]);
}

void llama_kv_cache_dsv4_raw_context::set_input_attn_mask(const llm_attn_mask & attn_mask, const llama_ubatch * ubatch, bool causal_attn) const {
    kv_swa->set_input_attn_mask(attn_mask, ubatch, causal_attn);
}

void llama_kv_cache_dsv4_raw_context::set_input_attn_mask_dec(const llm_attn_mask & attn_mask, const llama_ubatch * ubatch, bool causal_attn) const {
    GGML_ASSERT(kv_dec != nullptr);
    kv_dec->set_input_attn_mask(attn_mask, ubatch, causal_attn);
}

void llama_kv_cache_dsv4_raw_context::get_prev_tokens(const llama_ubatch & ubatch, uint32_t n, std::vector<llama_token> & res) const {
    GGML_ASSERT(kv_swa != nullptr);
    kv_swa->get_prev_tokens(ubatch, n, res);
}

//
// llama_kv_cache_dsv4_comp_context
//

llama_kv_cache_dsv4_comp_context::llama_kv_cache_dsv4_comp_context(llama_kv_cache * kv, bool single_stream) : kv(kv), n_kv(kv->get_size()) {
    sinfos.resize(1);
    sinfos[0] = dsv4_build_full_sinfo(kv, single_stream);
}

llama_kv_cache_dsv4_comp_context::llama_kv_cache_dsv4_comp_context(
        llama_kv_cache * kv,
        slot_info_vec_t sinfos,
        std::vector<llama_ubatch> ubatches) :
    kv(kv),
    sinfos(std::move(sinfos)),
    ubatches(std::move(ubatches)),
    n_kv(kv->get_size()) {
}

bool llama_kv_cache_dsv4_comp_context::next() {
    if (ubatches.empty()) {
        return true;
    }

    if (++i_cur >= ubatches.size()) {
        return false;
    }

    return true;
}

uint32_t llama_kv_cache_dsv4_comp_context::get_n_kv() const {
    return n_kv;
}

void llama_kv_cache_dsv4_comp_context::read_rows(uint32_t n_rows) {
    kv->read_cells(sinfos[i_cur], n_rows);
}

ggml_tensor * llama_kv_cache_dsv4_comp_context::get_k(ggml_context * ctx, int32_t il) const {
    return kv->get_k(ctx, il, n_kv, sinfos[i_cur]);
}

ggml_tensor * llama_kv_cache_dsv4_comp_context::cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il) const {
    return kv->cpy_k(ctx, k_cur, k_idxs, il, sinfos[i_cur]);
}

std::vector<ggml_tensor *> llama_kv_cache_dsv4_comp_context::get_k_rot() const {
    return kv->get_k_rot();
}

//
// llama_kv_cache_dsv4_context
//

llama_kv_cache_dsv4_context::llama_kv_cache_dsv4_context(llama_memory_status status) : status(status) {}

llama_kv_cache_dsv4_context::llama_kv_cache_dsv4_context(
        llama_kv_cache_dsv4 * kv,
        llama_dsv4_ced_mode reserve_mode) :
    ctx_raw(std::make_unique<llama_kv_cache_dsv4_raw_context>(kv->get_raw(), kv->kv_raw_dec.get(), kv->get_ced_dec_layer(), reserve_mode)),
    ctx_csa_mem(reserve_mode == LLAMA_DSV4_CED_DEC_ONLY ? nullptr : kv->get_csa()->init_full()),
    ctx_hca_mem(kv->get_hca()->init_full()),
    ctx_lid_mem(reserve_mode == LLAMA_DSV4_CED_FULL ? kv->get_lid()->init_full() : nullptr),
    ctx_csa(reserve_mode == LLAMA_DSV4_CED_DEC_ONLY ? nullptr : std::make_unique<llama_kv_cache_dsv4_comp_context>(kv->get_csa())),
    ctx_hca(std::make_unique<llama_kv_cache_dsv4_comp_context>(kv->get_hca(), false)),
    ctx_lid(reserve_mode == LLAMA_DSV4_CED_FULL ? std::make_unique<llama_kv_cache_dsv4_comp_context>(kv->get_lid()) : nullptr),
    csa_state(kv->get_csa_state()),
    hca_state(kv->get_hca_state()),
    lid_state(kv->get_lid_state()),
    reserve_plans(true),
    reserve_mode(reserve_mode),
    status(llama_memory_status_combine(
                llama_memory_status_combine(ctx_raw->get_status(), ctx_csa_mem ? ctx_csa_mem->get_status() : LLAMA_MEMORY_STATUS_NO_UPDATE),
                llama_memory_status_combine(ctx_hca_mem->get_status(), ctx_lid_mem ? ctx_lid_mem->get_status() : LLAMA_MEMORY_STATUS_NO_UPDATE))),
    kv(kv) {
    default_ced_plan.mode = reserve_mode;
    if (reserve_mode == LLAMA_DSV4_CED_ENC_ONLY) {
        default_ced_plan.tail_keep_max = kv->get_ced_tail_cap();
    }
}

llama_kv_cache_dsv4_context::llama_kv_cache_dsv4_context(
        llama_kv_cache_dsv4 * kv,
        llama_context * lctx,
        bool optimize,
        stream_copy_info sc_info_csa,
        stream_copy_info sc_info_hca,
        stream_copy_info sc_info_lid) :
    ctx_raw(std::make_unique<llama_kv_cache_dsv4_raw_context>(kv->get_raw(), kv->kv_raw_dec.get(), kv->get_ced_dec_layer(), lctx, optimize)),
    ctx_csa_mem(kv->get_csa()->init_update(lctx, optimize)),
    ctx_hca_mem(kv->get_hca()->init_update(lctx, optimize)),
    ctx_lid_mem(kv->get_lid()->init_update(lctx, optimize)),
    csa_state(kv->get_csa_state()),
    hca_state(kv->get_hca_state()),
    lid_state(kv->get_lid_state()),
    sc_info_csa(std::move(sc_info_csa)),
    sc_info_hca(std::move(sc_info_hca)),
    sc_info_lid(std::move(sc_info_lid)),
    status(llama_memory_status_combine(
                llama_memory_status_combine(
                    llama_memory_status_combine(ctx_raw->get_status(), ctx_csa_mem->get_status()),
                    llama_memory_status_combine(ctx_hca_mem->get_status(), ctx_lid_mem->get_status())),
                this->sc_info_csa.empty() && this->sc_info_hca.empty() && this->sc_info_lid.empty() ?
                    LLAMA_MEMORY_STATUS_NO_UPDATE : LLAMA_MEMORY_STATUS_SUCCESS)),
    kv(kv) {
}

llama_kv_cache_dsv4_context::llama_kv_cache_dsv4_context(
        llama_kv_cache_dsv4 * kv,
        slot_info_vec_t sinfos_raw_base_write,
        slot_info_vec_t sinfos_raw_swa_write,
        slot_info_vec_t sinfos_raw_swa_read,
        slot_info_vec_t sinfos_raw_dec_write,
        slot_info_vec_t sinfos_raw_dec_read,
        std::vector<llama_ubatch> ubatches,
        std::vector<llama_ubatch> ubatches_raw,
        std::vector<llama_ubatch> ubatches_dec,
        std::vector<llama_dsv4_ced_plan> ced_plans,
        std::vector<llama_ubatch> ubatches_base,
        std::vector<int32_t> base_idx_for_u) :
    ubatches(std::move(ubatches)),
    plans_csa(dsv4_build_comp_plans(this->ubatches, kv->get_csa_state()->get_ratio(), kv->get_csa_state()->is_overlap(), true,
                kv->get_csa_state()->get_state_size(), kv->get_csa()->get_size(), kv->get_csa_state()->get_n_stream(),
                kv->get_n_rs_seq(), kv->get_rs_idx(), kv->get_seq_map(), kv->get_csa(), kv->replay_cutoff)),
    plans_hca(dsv4_build_comp_plans(this->ubatches, kv->get_hca_state()->get_ratio(), kv->get_hca_state()->is_overlap(), false,
                kv->get_hca_state()->get_state_size(), kv->get_hca()->get_size(), kv->get_hca_state()->get_n_stream(),
                kv->get_n_rs_seq(), kv->get_rs_idx(), kv->get_seq_map(), kv->get_hca(), kv->replay_cutoff)),
    plans_lid(ced_plans.empty() || ced_plans[0].mode != LLAMA_DSV4_CED_ENC_ONLY
            ? dsv4_build_comp_plans(this->ubatches, kv->get_lid_state()->get_ratio(), kv->get_lid_state()->is_overlap(), true,
                kv->get_lid_state()->get_state_size(), kv->get_lid()->get_size(), kv->get_lid_state()->get_n_stream(),
                kv->get_n_rs_seq(), kv->get_rs_idx(), kv->get_seq_map(), kv->get_lid(), kv->replay_cutoff)
            : std::vector<comp_plan>{}),
    ced_plans(std::move(ced_plans)),
    ctx_raw(std::make_unique<llama_kv_cache_dsv4_raw_context>(
                kv->get_raw(),
                kv->kv_raw_dec.get(),
                kv->get_ced_dec_layer(),
                std::move(sinfos_raw_base_write),
                std::move(sinfos_raw_swa_write),
                std::move(sinfos_raw_swa_read),
                std::move(sinfos_raw_dec_write),
                std::move(sinfos_raw_dec_read),
                this->ubatches,
                std::move(ubatches_raw),
                std::move(ubatches_dec),
                std::move(ubatches_base),
                std::move(base_idx_for_u))),
    ctx_csa_mem(nullptr),
    ctx_hca_mem(nullptr),
    ctx_lid_mem(nullptr),
    ctx_csa(std::make_unique<llama_kv_cache_dsv4_comp_context>(
                kv->get_csa(),
                dsv4_build_comp_sinfos(this->ubatches, kv->get_csa()->get_n_stream(), kv->get_seq_map()),
                this->ubatches)),
    ctx_hca(std::make_unique<llama_kv_cache_dsv4_comp_context>(
                kv->get_hca(),
                dsv4_build_comp_sinfos(this->ubatches, kv->get_hca()->get_n_stream(), kv->get_seq_map()),
                this->ubatches)),
    ctx_lid(std::make_unique<llama_kv_cache_dsv4_comp_context>(
                kv->get_lid(),
                dsv4_build_comp_sinfos(this->ubatches, kv->get_lid()->get_n_stream(), kv->get_seq_map()),
                this->ubatches)),
    csa_state(kv->get_csa_state()),
    hca_state(kv->get_hca_state()),
    lid_state(kv->get_lid_state()),
    status(ctx_raw->get_status()),
    kv(kv) {
    if (!this->ced_plans.empty() && this->ced_plans[0].mode == LLAMA_DSV4_CED_ENC_ONLY) {
        // ENC_ONLY does not attend over kv_hca in decoder layers, so no kq_mask is needed
        for (auto & p : plans_hca) {
            p.n_kv = 0;
        }
    }
    update_rs_on_apply = true;
}

llama_kv_cache_dsv4_context::llama_kv_cache_dsv4_context(
        llama_kv_cache_dsv4 * kv,
        slot_info_vec_t sinfos_raw_dec_write,
        slot_info_vec_t sinfos_raw_dec_read,
        std::vector<llama_ubatch> ubatches,
        std::vector<comp_plan> plans_hca,
        std::vector<llama_dsv4_ced_plan> ced_plans) :
    ubatches(std::move(ubatches)),
    plans_hca(std::move(plans_hca)),
    ced_plans(std::move(ced_plans)),
    ctx_raw(std::make_unique<llama_kv_cache_dsv4_raw_context>(
                kv->get_raw(),
                kv->kv_raw_dec.get(),
                kv->get_ced_dec_layer(),
                slot_info_vec_t{},
                slot_info_vec_t{},
                slot_info_vec_t{},
                std::move(sinfos_raw_dec_write),
                std::move(sinfos_raw_dec_read),
                this->ubatches,
                std::vector<llama_ubatch>{},
                this->ubatches)),
    ctx_csa_mem(nullptr),
    ctx_hca_mem(nullptr),
    ctx_lid_mem(nullptr),
    ctx_csa(nullptr),
    ctx_hca(std::make_unique<llama_kv_cache_dsv4_comp_context>(
                kv->get_hca(),
                dsv4_build_comp_sinfos(this->ubatches, kv->get_hca()->get_n_stream(), kv->get_seq_map()),
                this->ubatches)),
    ctx_lid(nullptr),
    csa_state(kv->get_csa_state()),
    hca_state(kv->get_hca_state()),
    lid_state(kv->get_lid_state()),
    status(ctx_raw->get_status()),
    kv(kv) {
    default_ced_plan.mode = LLAMA_DSV4_CED_DEC_ONLY;
    // IMPORTANT: Do NOT call update_rs_for_ubatches() in DEC_ONLY!
}

llama_kv_cache_dsv4_context::llama_kv_cache_dsv4_context(
        llama_kv_cache_dsv4 * kv,
        slot_info_vec_t sinfos_raw_swa_write,
        slot_info_vec_t sinfos_raw_swa_read,
        std::vector<llama_ubatch> ubatches,
        std::vector<llama_ubatch> ubatches_raw,
        std::vector<comp_plan> plans_csa,
        std::vector<comp_plan> plans_hca,
        std::vector<llama_dsv4_ced_plan> ced_plans) :
    ubatches(std::move(ubatches)),
    plans_csa(std::move(plans_csa)),
    plans_hca(std::move(plans_hca)),
    ced_plans(std::move(ced_plans)),
    ctx_raw(std::make_unique<llama_kv_cache_dsv4_raw_context>(
                kv->get_raw(),
                nullptr,
                kv->get_ced_dec_layer(),
                slot_info_vec_t{},
                std::move(sinfos_raw_swa_write),
                std::move(sinfos_raw_swa_read),
                slot_info_vec_t{},
                slot_info_vec_t{},
                this->ubatches,
                std::move(ubatches_raw),
                std::vector<llama_ubatch>{})),
    ctx_csa_mem(nullptr),
    ctx_hca_mem(nullptr),
    ctx_lid_mem(nullptr),
    ctx_csa(std::make_unique<llama_kv_cache_dsv4_comp_context>(
                kv->get_csa(),
                dsv4_build_comp_sinfos(this->ubatches, kv->get_csa()->get_n_stream(), kv->get_seq_map()),
                this->ubatches)),
    ctx_hca(std::make_unique<llama_kv_cache_dsv4_comp_context>(
                kv->get_hca(),
                dsv4_build_comp_sinfos(this->ubatches, kv->get_hca()->get_n_stream(), kv->get_seq_map()),
                this->ubatches)),
    ctx_lid(nullptr),
    csa_state(kv->get_csa_state()),
    hca_state(kv->get_hca_state()),
    lid_state(kv->get_lid_state()),
    status(ctx_raw->get_status()),
    kv(kv) {
    default_ced_plan.mode = LLAMA_DSV4_CED_ENC_ONLY;
    default_ced_plan.comp_read_only = true;
    // IMPORTANT: Do NOT call update_rs_for_ubatches() in ENC_REPLAY!
}

llama_kv_cache_dsv4_context::~llama_kv_cache_dsv4_context() = default;

bool llama_kv_cache_dsv4_context::next() {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    ctx_raw->next();
    if (ctx_csa) {
        ctx_csa->next();
    }
    if (ctx_hca) {
        ctx_hca->next();
    }
    if (ctx_lid) {
        ctx_lid->next();
    }

    if (++i_next >= ubatches.size()) {
        return false;
    }

    return true;
}

bool llama_kv_cache_dsv4_context::apply() {
    assert(!llama_memory_status_is_fail(status));

    bool res = true;

    res = res & ctx_raw->apply();

    if (ctx_csa_mem) {
        res = res & ctx_csa_mem->apply();
    }
    if (ctx_hca_mem) {
        res = res & ctx_hca_mem->apply();
    }
    if (ctx_lid_mem) {
        res = res & ctx_lid_mem->apply();
    }

    if (ubatches.empty()) {
        csa_state->apply_copies(sc_info_csa);
        hca_state->apply_copies(sc_info_hca);
        lid_state->apply_copies(sc_info_lid);
    }

    if (update_rs_on_apply && i_next < ubatches.size()) {
        kv->update_rs_for_ubatch(ubatches[i_next]);
    }

    if (ctx_csa && !plans_csa.empty()) {
        ctx_csa->read_rows(plans_csa[i_next].n_kv);
    }
    if (ctx_hca && !plans_hca.empty()) {
        ctx_hca->read_rows(plans_hca[i_next].n_kv);
    }
    if (ctx_lid && !plans_lid.empty()) {
        ctx_lid->read_rows(plans_lid[i_next].n_kv);
    }

    kv->refill_comp_mirrors();

    return res;
}

llama_memory_status llama_kv_cache_dsv4_context::get_status() const {
    return status;
}

const llama_ubatch & llama_kv_cache_dsv4_context::get_ubatch() const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    return ubatches[i_next];
}

const llama_kv_cache_dsv4_raw_context * llama_kv_cache_dsv4_context::get_raw() const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    return ctx_raw.get();
}

const llama_kv_cache_dsv4_comp_context * llama_kv_cache_dsv4_context::get_csa() const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    return ctx_csa.get();
}

const llama_kv_cache_dsv4_comp_context * llama_kv_cache_dsv4_context::get_hca() const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    return ctx_hca.get();
}

const llama_kv_cache_dsv4_comp_context * llama_kv_cache_dsv4_context::get_lid() const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    return ctx_lid.get();
}

const llama_dsv4_comp_state * llama_kv_cache_dsv4_context::get_csa_state() const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    return csa_state;
}

const llama_dsv4_comp_state * llama_kv_cache_dsv4_context::get_hca_state() const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    return hca_state;
}

const llama_dsv4_comp_state * llama_kv_cache_dsv4_context::get_lid_state() const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    return lid_state;
}

int32_t llama_kv_cache_dsv4_context::get_comp_read_layer(int32_t il) const {
    return kv->get_comp_read_layer(il);
}

uint64_t llama_kv_cache_dsv4_context::get_stream_swap_gen() const {
    return kv ? kv->get_stream_swap_gen() : 0;
}

const llama_kv_cache_dsv4_context::comp_plan & llama_kv_cache_dsv4_context::get_csa_plan() const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    static const comp_plan empty;
    if (plans_csa.empty()) {
        return empty;
    }

    return plans_csa[i_next];
}

const llama_kv_cache_dsv4_context::comp_plan & llama_kv_cache_dsv4_context::get_hca_plan() const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    static const comp_plan empty;
    if (plans_hca.empty()) {
        return empty;
    }

    return plans_hca[i_next];
}

const llama_kv_cache_dsv4_context::comp_plan & llama_kv_cache_dsv4_context::get_lid_plan() const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    static const comp_plan empty;
    if (plans_lid.empty()) {
        return empty;
    }

    return plans_lid[i_next];
}

const llama_kv_cache_dsv4_context::comp_plan & llama_kv_cache_dsv4_context::get_csa_plan(const llama_ubatch & ubatch) const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    if (!reserve_plans) {
        return get_csa_plan();
    }

    reserve_plan_csa = dsv4_build_reserve_comp_plan(
            ubatch, csa_state->get_ratio(), csa_state->is_overlap(),
            csa_state->get_state_size(), get_csa()->get_n_kv(), csa_state->get_n_stream(), csa_state->get_n_rs_seq());

    return reserve_plan_csa;
}

const llama_kv_cache_dsv4_context::comp_plan & llama_kv_cache_dsv4_context::get_hca_plan(const llama_ubatch & ubatch) const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    if (!reserve_plans) {
        return get_hca_plan();
    }

    reserve_plan_hca = dsv4_build_reserve_comp_plan(
            ubatch, hca_state->get_ratio(), hca_state->is_overlap(),
            hca_state->get_state_size(), get_hca()->get_n_kv(), hca_state->get_n_stream(), hca_state->get_n_rs_seq());

    if (reserve_mode == LLAMA_DSV4_CED_DEC_ONLY) {
        reserve_plan_hca.state_pos.clear();
        reserve_plan_hca.state_persist_src_idxs.clear();
        reserve_plan_hca.state_persist_dst_idxs.clear();
        reserve_plan_hca.state_restore_src_idxs.clear();
        reserve_plan_hca.state_restore_dst_idxs.clear();
        reserve_plan_hca.state_snapshot_src_idxs.clear();
        reserve_plan_hca.state_snapshot_dst_idxs.clear();
        reserve_plan_hca.state_read_idxs.clear();
        reserve_plan_hca.state_write_idxs.clear();
        reserve_plan_hca.state_write_pos.clear();
    } else if (reserve_mode == LLAMA_DSV4_CED_ENC_ONLY) {
        reserve_plan_hca.n_kv = 0;
    }

    return reserve_plan_hca;
}

const llama_kv_cache_dsv4_context::comp_plan & llama_kv_cache_dsv4_context::get_lid_plan(const llama_ubatch & ubatch) const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    if (!reserve_plans) {
        return get_lid_plan();
    }

    reserve_plan_lid = dsv4_build_reserve_comp_plan(
            ubatch, lid_state->get_ratio(), lid_state->is_overlap(),
            lid_state->get_state_size(), get_lid()->get_n_kv(), lid_state->get_n_stream(), lid_state->get_n_rs_seq());

    return reserve_plan_lid;
}

const llama_dsv4_ced_plan & llama_kv_cache_dsv4_context::get_ced_plan() const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    if (ced_plans.empty()) {
        return default_ced_plan;
    }

    return ced_plans[i_next];
}
