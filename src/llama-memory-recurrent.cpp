#include "llama-memory-recurrent.h"

#include "ggml-alloc.h"
#include "ggml-cpp.h"

#include "ggml-backend.h"
#include "llama-impl.h"
#include "llama-io.h"
#include "llama-batch.h"
#include "llama-model.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstring>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>

// rows [row0, row0 + n) of a state tensor: rows of row_size bytes, nb[1] apart (the layer views of per_seq are strided)
static void write_rows(llama_io_write_i & io, ggml_tensor * t, size_t row_size, size_t row0, size_t n) {
    if (t->nb[1] == row_size) {
        io.write_tensor(t, row0*row_size, n*row_size);
        return;
    }
    for (size_t i = 0; i < n; ++i) {
        io.write_tensor(t, (row0 + i)*t->nb[1], row_size);
    }
}

static void read_rows(llama_io_read_i & io, ggml_tensor * t, size_t row_size, size_t row0, size_t n) {
    if (t->nb[1] == row_size) {
        io.read_tensor(t, row0*row_size, n*row_size);
        return;
    }
    for (size_t i = 0; i < n; ++i) {
        io.read_tensor(t, (row0 + i)*t->nb[1], row_size);
    }
}

static void clear_rows(ggml_tensor * t, size_t row_size, size_t row0, size_t n) {
    if (t->nb[1] == row_size) {
        ggml_backend_tensor_memset(t, 0, row0*row_size, n*row_size);
        return;
    }
    for (size_t i = 0; i < n; ++i) {
        ggml_backend_tensor_memset(t, 0, (row0 + i)*t->nb[1], row_size);
    }
}

//
// llama_memory_recurrent
//

llama_memory_recurrent::llama_memory_recurrent(
        const llama_model & model,
                 bool   no_alloc,
                ggml_type   type_r,
                ggml_type   type_s,
                     bool   offload,
                 uint32_t   mem_size,
                 uint32_t   n_seq_max,
                 uint32_t   n_rs_seq,
                     bool   rs_replay,
    const layer_filter_cb & filter,
                     bool   rs_tape,
                     bool   per_seq) : hparams(model.hparams), n_seq_max(n_seq_max), ctxs_bufs(no_alloc) {
    const int32_t n_layer = hparams.n_layer();

    head = 0;
    size = mem_size;
    used = 0;

    this->n_rs_seq  = n_rs_seq;
    // the GLM tape and the generic replay are two ways to roll back the S state without snapshots, the tape wins
    this->rs_replay = rs_replay && !rs_tape && n_rs_seq > 0;
    rs_idx.assign(n_seq_max, 0);

    // the tape holds the inputs of the KDA delta net: k, v, the per-channel gate and beta of each token
    this->rs_tape = rs_tape && n_rs_seq > 0;
    if (rs_tape && n_rs_seq > 0 && hparams.n_embd_head_kda == 0) {
        throw std::runtime_error("recurrent rollback tape requires KDA layers");
    }

    cells.clear();
    cells.resize(mem_size);

    // a cell per sequence needs one per sequence, a layout without a separate PLE row, and either tape or no snapshots
    this->per_seq = per_seq && mem_size == n_seq_max && hparams.ple_conv_state() == 0 && (this->rs_tape || n_rs_seq == 0);
    seq_to_cell.resize(n_seq_max);
    std::iota(seq_to_cell.begin(), seq_to_cell.end(), 0);
    cell_mapped.assign(mem_size, true);

    // define a comparator for the buft -> ctx map to ensure that the order is well-defined:
    struct ggml_backend_buft_comparator {
        bool operator()(const ggml_backend_buffer_type_t & lhs, const ggml_backend_buffer_type_t & rhs) const {
            return strcmp(ggml_backend_buft_name(lhs), ggml_backend_buft_name(rhs)) < 0;
        }
    };
    std::map<ggml_backend_buffer_type_t, ggml_context_ptr, ggml_backend_buft_comparator> ctx_map;

    // create a context for each buffer type
    auto ctx_for_buft = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        auto it = ctx_map.find(buft);
        if (it == ctx_map.end()) {
            ggml_init_params params = {
                // r and s per layer, plus the separate PLE conv row where the model has one, the tape and the pending
                // replay inputs (per_seq: the three tensors of the buffer, the layer tensors are views)
                /*.mem_size   =*/ size_t((7u*n_layer + 3)*ggml_tensor_overhead()),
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

    r_l.resize(n_layer);
    s_l.resize(n_layer);
    p_l.resize(n_layer);
    t_l.resize(n_layer);
    spk_l.resize(n_layer);
    spv_l.resize(n_layer);
    spgb_l.resize(n_layer);

    // rs_replay keeps one state plane, rs_tape one S plane (the R planes stay)
    const uint32_t n_rows = mem_size * (this->rs_replay ? 1 : 1 + n_rs_seq);
    const uint32_t s_rows = this->rs_tape ? mem_size : n_rows;
    const uint32_t n_tok  = n_rs_seq + 1;

    // the buffer type of each layer
    std::vector<ggml_backend_buffer_type_t> layer_buft(n_layer, nullptr);
    for (int i = 0; i < n_layer; i++) {
        if (filter && !filter(i)) {
            LLAMA_LOG_DEBUG("%s: layer %3d: skipped\n", __func__, i);
            continue;
        }

        const char * dev_name = "CPU";

        ggml_backend_buffer_type_t buft = ggml_backend_cpu_buffer_type();

        if (offload) {
            auto * dev = model.dev_layer(i);
            buft = ggml_backend_dev_buffer_type(dev);

            dev_name = ggml_backend_dev_name(dev);
        }

        LLAMA_LOG_DEBUG("%s, layer %3d: dev = %s\n", __func__, i, dev_name);

        layer_buft[i] = buft;

        if (this->rs_tape) {
            // k, v, g [head_dim, n_head] and beta [n_head] of a token
            const uint32_t d_inner = hparams.n_head(i) * hparams.n_embd_head_kda;
            const uint32_t n = 3*d_inner + hparams.n_head(i);
            this->per_seq = this->per_seq && (n_tape == 0 || n_tape == n);
            n_tape = n;
        }
    }

    // per_seq: the layers of a buffer type share three tensors, cell-major, and the layer tensors are views
    std::map<ggml_backend_buffer_type_t, uint32_t> n_layer_buft;
    std::map<ggml_backend_buffer_type_t, std::array<ggml_tensor *, 3>> store_buft;
    if (this->per_seq) {
        for (int i = 0; i < n_layer; i++) {
            if (layer_buft[i]) {
                n_layer_buft[layer_buft[i]]++;
            }
        }
        for (const auto & [buft, n] : n_layer_buft) {
            ggml_context * ctx = ctx_for_buft(buft);
            if (!ctx) {
                throw std::runtime_error("failed to create ggml context for rs cache");
            }
            ggml_tensor * r  = ggml_new_tensor_3d(ctx, type_r, hparams.n_embd_r(), n, n_rows);
            ggml_tensor * st = ggml_new_tensor_3d(ctx, type_s, hparams.n_embd_s(), n, s_rows);
            ggml_tensor * t  = this->rs_tape ? ggml_new_tensor_4d(ctx, GGML_TYPE_F32, n_tape, n_tok, n, mem_size) : nullptr;
            ggml_set_name(r,  "cache_r");
            ggml_set_name(st, "cache_s");
            if (t) {
                ggml_set_name(t, "cache_tape");
            }
            store_buft[buft] = { r, st, t };
        }
    }

    std::map<ggml_backend_buffer_type_t, uint32_t> j_buft;
    for (int i = 0; i < n_layer; i++) {
        ggml_backend_buffer_type_t buft = layer_buft[i];
        if (!buft) {
            continue;
        }

        ggml_context * ctx = ctx_for_buft(buft);
        if (!ctx) {
            throw std::runtime_error("failed to create ggml context for rs cache");
        }

        // rs_replay: r is the conv history [channels, d_conv - 1 + n_pend], the window then the pending columns,
        // and spk, spv, spgb hold the gdn k, v, gate and beta of up to n_pend pending tokens
        const int64_t n_pend   = n_rs_seq + 1;
        const int64_t n_ch     = hparams.n_embd_r() / std::max<int64_t>(1, hparams.ssm_d_conv - 1);
        const int64_t n_embd_r = this->rs_replay ? n_ch*(hparams.ssm_d_conv - 1 + n_pend) : hparams.n_embd_r();

        ggml_tensor * r = nullptr;
        ggml_tensor * s = nullptr;
        ggml_tensor * t = nullptr;
        if (this->per_seq) {
            // row k*size + cell of the R planes and row cell of S, as in the layout of a tensor per layer
            const auto & st = store_buft.at(buft);
            const uint32_t j = j_buft[buft]++;
            r = ggml_view_2d(ctx, st[0], hparams.n_embd_r(), n_rows, st[0]->nb[2], j*st[0]->nb[1]);
            s = ggml_view_2d(ctx, st[1], hparams.n_embd_s(), s_rows, st[1]->nb[2], j*st[1]->nb[1]);
            if (st[2]) {
                t = ggml_view_3d(ctx, st[2], n_tape, n_tok, mem_size, st[2]->nb[1], st[2]->nb[3], j*st[2]->nb[2]);
            }
        } else {
            r = ggml_new_tensor_2d(ctx, type_r, n_embd_r, n_rows);
            s = ggml_new_tensor_2d(ctx, type_s, hparams.n_embd_s(), s_rows);
            if (this->rs_tape) {
                t = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_tape, n_tok, mem_size);
            }
        }
        ggml_format_name(r, "cache_r_l%d", i);
        ggml_format_name(s, "cache_s_l%d", i);
        r_l[i] = r;
        s_l[i] = s;
        if (t) {
            ggml_format_name(t, "cache_tape_l%d", i);
            t_l[i] = t;
        }

        if (this->rs_replay) {
            // k [S_k, H_k, n_pend], v [S_v, H_v, n_pend], gb [g0, H_v, 2*n_pend]: separate rows, so that a split by heads
            // is one axis of each (-sm tensor). The gate is a scalar per head (g0 = 1), or per key dim for KDA (g0 = S_v)
            const bool    kda  = hparams.n_embd_head_kda != 0;
            const int64_t n_k  = kda ? (int64_t) hparams.n_embd_head_kda*hparams.n_head() : (int64_t) hparams.ssm_d_state*hparams.ssm_n_group;
            const int64_t n_v  = kda ? n_k : (int64_t) hparams.ssm_d_inner;
            const int64_t n_gb = kda ? n_k : (int64_t) hparams.ssm_dt_rank;
            ggml_tensor * spk  = ggml_new_tensor_2d(ctx, type_s, n_k*n_pend, mem_size);
            ggml_tensor * spv  = ggml_new_tensor_2d(ctx, type_s, n_v*n_pend, mem_size);
            ggml_tensor * spgb = ggml_new_tensor_2d(ctx, type_s, n_gb*2*n_pend, mem_size);
            ggml_format_name(spk,  "cache_spk_l%d",  i);
            ggml_format_name(spv,  "cache_spv_l%d",  i);
            ggml_format_name(spgb, "cache_spgb_l%d", i);
            spk_l[i]  = spk;
            spv_l[i]  = spv;
            spgb_l[i] = spgb;
        }

        // the PLE history needs its own row: Meta must mirror it while the delta-net conv state next door stays split
        if (hparams.ple_conv_state() > 0 && hparams.is_ple(i)) {
            // rs_replay: [channels, window + n_pend], like r
            const int64_t n_win_p  = (int64_t) (hparams.ple_conv_kernel - 1)*hparams.ple_ngram_size;
            const int64_t n_embd_p = this->rs_replay ? hparams.ple_conv_state()/n_win_p*(n_win_p + n_pend) : hparams.ple_conv_state();

            ggml_tensor * p = ggml_new_tensor_2d(ctx, type_r, n_embd_p, n_rows);
            ggml_format_name(p, "cache_ple_r_l%d", i);
            p_l[i] = p;
        }
    }

    // allocate the tensors and initialize the buffers to avoid NaNs in the padding
    // (LLAMA_KV_GROW with a cell per sequence: sparse buffers, the cells are mapped as their sequences start)
    const bool want_sparse = this->per_seq && llama_memory_sparse();
    for (auto & [buft, ctx] : ctx_map) {
        const auto it = store_buft.find(buft);
        ggml_backend_buffer_t buf = want_sparse ?
            ctxs_bufs.emplace_sparse(std::move(ctx), buft, "rs cache") :
            ctxs_bufs.emplace       (std::move(ctx), buft, "rs cache");
        if (it != store_buft.end()) {
            stores.push_back({ buf, it->second[0], it->second[1], it->second[2] });
        }

        LLAMA_LOG_INFO("%s: %10s RS buffer size = %8.2f MiB%s\n", __func__, ggml_backend_buffer_name(buf), ggml_backend_buffer_get_size(buf)/1024.0/1024.0,
                ctxs_bufs.is_sparse(buf) ? " (sparse)" : "");
    }
    if (!ctxs_bufs.sparse.empty()) {
        cell_mapped.assign(mem_size, false);
    }

    if (is_empty()) {
        if (n_rs_seq > 0) {
            n_rs_seq  = 0;
            rs_replay = false;
            rs_tape   = false;
            LLAMA_LOG_INFO("%s: disabling rollback snapshots because the memory module is empty\n", __func__);
        }
    }

    {
        const size_t memory_size_r = size_r_bytes();
        const size_t memory_size_s = size_s_bytes();
        const size_t memory_size_p = size_p_bytes();
        const size_t memory_size_t = size_t_bytes();

        LLAMA_LOG_INFO("%s: size = %7.2f MiB (%6u cells, %3d layers, %2u seqs %2u rs_seq%s), R (%s): %7.2f MiB, S (%s): %7.2f MiB, P (%s): %7.2f MiB, tape (f32): %7.2f MiB\n", __func__,
                (float)(memory_size_r + memory_size_s + memory_size_p + memory_size_t) / (1024.0f * 1024.0f), mem_size, n_layer, n_seq_max, n_rs_seq, rs_replay ? " replay" : "",
                ggml_type_name(type_r), (float)memory_size_r / (1024.0f * 1024.0f),
                ggml_type_name(type_s), (float)memory_size_s / (1024.0f * 1024.0f),
                ggml_type_name(type_r), (float)memory_size_p / (1024.0f * 1024.0f),
                (float)memory_size_t / (1024.0f * 1024.0f));
    }
}

void llama_memory_recurrent::clear(bool data) {
    for (int32_t i = 0; i < (int32_t) size; ++i) {
        cells[i].pos = -1;
        cells[i].seq_id.clear();
        cells[i].src = -1;
        cells[i].tail = -1;
        cells[i].rs_max = 0;
        cells[i].tape_n = 0;
        cells[i].tape_keep = 0;
        cells[i].n_replay = 0;
        cells[i].rs_pend = 0;
        cells[i].rs_rep = 0;
    }

    head = 0;
    used = 0;

    // the streams of the KV caches go back to their sequences too
    std::iota(seq_to_cell.begin(), seq_to_cell.end(), 0);

    if (data) {
        for (auto & [_, buf] : ctxs_bufs) {
            ggml_backend_buffer_clear(buf.get(), 0);
        }
    }

    std::fill(rs_idx.begin(), rs_idx.end(), 0);
}

int32_t llama_memory_recurrent::seq_cell(llama_seq_id seq_id) const {
    return seq_id >= 0 && (size_t) seq_id < seq_to_cell.size() ? (int32_t) seq_to_cell[seq_id] : -1;
}

void llama_memory_recurrent::cell_ranges(const cell_store & st, uint32_t c, std::vector<size_t> & out) const {
    const char * base = (const char *) ggml_backend_buffer_get_base(st.buf);
    // R: a row per plane, S: one row, tape: the token rows
    const size_t r_off = (size_t) ((const char *) st.r->data - base);
    for (uint32_t k = 0; k < 1 + n_rs_seq; ++k) {
        out.push_back(r_off + ((size_t) k*size + c)*st.r->nb[2]);
        out.push_back(st.r->nb[2]);
    }
    out.push_back((size_t) ((const char *) st.s->data - base) + (size_t) c*st.s->nb[2]);
    out.push_back(st.s->nb[2]);
    if (st.t) {
        out.push_back((size_t) ((const char *) st.t->data - base) + (size_t) c*st.t->nb[3]);
        out.push_back(st.t->nb[3]);
    }
}

bool llama_memory_recurrent::map_cells(const std::vector<bool> & want) {
    if (ctxs_bufs.sparse.empty() || want == cell_mapped) {
        return true;
    }
    auto ranges = [&](const cell_store & st, const std::vector<bool> & cells_on) {
        std::vector<size_t> res;
        for (uint32_t c = 0; c < size; ++c) {
            if (cells_on[c]) {
                cell_ranges(st, c, res);
            }
        }
        return res;
    };
    const int64_t t_start_us = ggml_time_us();
    for (size_t i = 0; i < stores.size(); ++i) {
        if (!llama_memory_bufs::commit(stores[i].buf, ranges(stores[i], want))) {
            // back to the old cells, which only unmaps
            for (size_t j = 0; j < i; ++j) {
                GGML_ASSERT(llama_memory_bufs::commit(stores[j].buf, ranges(stores[j], cell_mapped)));
            }
            return false;
        }
    }
    uint32_t n_old = 0, n_new = 0;
    for (uint32_t c = 0; c < size; ++c) {
        n_old += cell_mapped[c];
        n_new += want[c];
    }
    cell_mapped = want;
    size_t bytes = 0;
    for (const auto & st : stores) {
        bytes += llama_memory_bufs::committed(st.buf);
    }
    LLAMA_LOG_INFO("rs_map: %u -> %u of %u recurrent cells mapped (%.0f MiB, %.0f ms)\n", n_old, n_new, size,
            bytes/1048576.0, (ggml_time_us() - t_start_us)/1000.0);
    return true;
}

bool llama_memory_recurrent::set_seqs_mapped(const std::vector<bool> & want) {
    if (ctxs_bufs.sparse.empty()) {
        return true;
    }
    std::vector<bool> cells_on(size, false);
    for (uint32_t c = 0; c < size; ++c) {
        cells_on[c] = !cells[c].is_empty();
    }
    for (size_t s = 0; s < want.size() && s < seq_to_cell.size(); ++s) {
        if (want[s]) {
            cells_on[seq_to_cell[s]] = true;
        }
    }
    return map_cells(cells_on);
}

bool llama_memory_recurrent::seq_mapped(llama_seq_id seq_id) const {
    return seq_id >= 0 && (size_t) seq_id < seq_to_cell.size() && cell_mapped[seq_to_cell[seq_id]];
}

void llama_memory_recurrent::get_seq_bytes(std::map<ggml_backend_buffer_type_t, size_t> & out) const {
    for (const auto & st : stores) {
        if (ctxs_bufs.is_sparse(st.buf)) {
            out[ggml_backend_buffer_get_type(st.buf)] += (1 + n_rs_seq)*st.r->nb[2] + st.s->nb[2] + (st.t ? st.t->nb[3] : 0);
        }
    }
}

// copies n bytes of the (f32) tensor a at offset oa to b at offset ob: views, which the buffer copies on its device
static void copy_view(ggml_tensor * a, size_t oa, ggml_tensor * b, size_t ob, size_t n) {
    ggml_init_params ip = { 2*ggml_tensor_overhead(), nullptr, true };
    ggml_context_ptr ctx(ggml_init(ip));
    GGML_ASSERT(n % sizeof(float) == 0);
    ggml_tensor * va = ggml_view_1d(ctx.get(), a, n/sizeof(float), oa);
    ggml_tensor * vb = ggml_view_1d(ctx.get(), b, n/sizeof(float), ob);
    GGML_ASSERT(ggml_backend_view_init(va) == GGML_STATUS_SUCCESS && ggml_backend_view_init(vb) == GGML_STATUS_SUCCESS);
    ggml_backend_tensor_copy(va, vb);
}

void llama_memory_recurrent::cell_copy(uint32_t src, uint32_t dst) {
    for (const auto & st : stores) {
        std::vector<size_t> rs, rd;
        cell_ranges(st, src, rs);
        cell_ranges(st, dst, rd);
        const char * base = (const char *) ggml_backend_buffer_get_base(st.buf);
        // the ranges are in the tensors of the store: r planes, s, t
        for (size_t i = 0; i < rs.size(); i += 2) {
            ggml_tensor * t = i/2 < 1 + n_rs_seq ? st.r : (i/2 == 1 + n_rs_seq ? st.s : st.t);
            const size_t t_off = (size_t) ((const char *) t->data - base);
            copy_view(t, rs[i] - t_off, t, rd[i] - t_off, rs[i + 1]);
        }
    }
}

void llama_memory_recurrent::cell_swap_data(uint32_t ca, uint32_t cb) {
    for (const auto & st : stores) {
        std::vector<size_t> ra, rb;
        cell_ranges(st, ca, ra);
        cell_ranges(st, cb, rb);
        size_t n_max = 0;
        for (size_t i = 0; i < ra.size(); i += 2) {
            n_max = std::max(n_max, ra[i + 1]);
        }
        if (n_max == 0) {
            continue;
        }
        // small chunked temporary buffer (<= 4 MiB) on the device of the store
        const size_t chunk_cap = (std::min<size_t>(n_max, 4u * 1024u * 1024u) / sizeof(float)) * sizeof(float);
        GGML_ASSERT(chunk_cap >= sizeof(float));
        ggml_init_params ip = { ggml_tensor_overhead(), nullptr, true };
        ggml_context_ptr ctx(ggml_init(ip));
        ggml_tensor * tmp = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, (int64_t) (chunk_cap/sizeof(float)));
        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), ggml_backend_buffer_get_type(st.buf)));
        if (!buf) {
            throw std::runtime_error("failed to allocate the temporary buffer of a recurrent cell swap");
        }
        const char * base = (const char *) ggml_backend_buffer_get_base(st.buf);
        for (size_t i = 0; i < ra.size(); i += 2) {
            ggml_tensor * t = i/2 < 1 + n_rs_seq ? st.r : (i/2 == 1 + n_rs_seq ? st.s : st.t);
            const size_t t_off = (size_t) ((const char *) t->data - base);
            const size_t total = ra[i + 1];
            for (size_t off = 0; off < total; off += chunk_cap) {
                const size_t n = std::min(chunk_cap, total - off);
                copy_view(t, ra[i] - t_off + off, tmp, 0, n);
                copy_view(t, rb[i] - t_off + off, t, ra[i] - t_off + off, n);
                copy_view(tmp, 0, t, rb[i] - t_off + off, n);
            }
        }
    }
}

void llama_memory_recurrent::seq_cell_swap(llama_seq_id seq_id_a, llama_seq_id seq_id_b) {
    if (!per_seq || seq_id_a == seq_id_b) {
        return;
    }
    GGML_ASSERT(seq_id_a >= 0 && (size_t) seq_id_a < seq_to_cell.size());
    GGML_ASSERT(seq_id_b >= 0 && (size_t) seq_id_b < seq_to_cell.size());

    const uint32_t ca = seq_to_cell[seq_id_a];
    const uint32_t cb = seq_to_cell[seq_id_b];

    const bool ea = cells[ca].is_empty();
    const bool eb = cells[cb].is_empty();
    if (ea && eb) {
        std::swap(seq_to_cell[seq_id_a], seq_to_cell[seq_id_b]);
        return;
    }

    // the contents change places (on the device)
    if (!is_empty()) {
        if (!ctxs_bufs.sparse.empty()) {
            auto want = cell_mapped;
            want[ca] = want[cb] = true;
            if (!map_cells(want)) {
                throw std::runtime_error("failed to map the recurrent cells of a stream swap");
            }
        }
        if (ea) {
            cell_copy(cb, ca);
        } else if (eb) {
            cell_copy(ca, cb);
        } else {
            cell_swap_data(ca, cb);
        }
    }

    std::swap(seq_to_cell[seq_id_a], seq_to_cell[seq_id_b]);

    // the cell contents (not the tails, which belong to the sequences) change places
    auto & a = cells[ca];
    auto & b = cells[cb];
    std::swap(a.pos, b.pos);
    std::swap(a.src, b.src);
    std::swap(a.src0, b.src0);
    std::swap(a.rs_max, b.rs_max);
    std::swap(a.tape_n, b.tape_n);
    std::swap(a.tape_keep, b.tape_keep);
    std::swap(a.n_replay, b.n_replay);
    std::swap(a.seq_id, b.seq_id);
    for (const uint32_t c : { ca, cb }) {
        if (cells[c].src >= 0) {
            cells[c].src = c; // the data moved with the cell
        }
        for (const llama_seq_id s : cells[c].seq_id) {
            cells[s].tail = c;
        }
    }

    if (!is_empty() && !ctxs_bufs.sparse.empty() && (ea != eb)) {
        auto want = cell_mapped;
        want[ea ? cb : ca] = false;
        map_cells(want);
    }
}

bool llama_memory_recurrent::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    uint32_t new_head = size;

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    if ((uint32_t) seq_id >= this->n_seq_max) {
        LLAMA_LOG_ERROR("%s: invalid seq_id (%d) - larger than n_seq_max (%d)\n", __func__, seq_id, this->n_seq_max);
        return false;
    }

    const bool rm_all = p0 == 0 && p1 == std::numeric_limits<llama_pos>::max();
    if (rm_all) {
        set_rs_idx(seq_id, 0);
    }

    // models like Mamba or RWKV can't have a state partially erased at the end
    // of the sequence because their state isn't preserved for previous tokens
    if (seq_id >= (int64_t) size) {
        // could be fatal
        return false;
    }
    if (0 <= seq_id) {
        int32_t & tail_id = cells[seq_id].tail;
        if (tail_id >= 0) {
            auto & cell = cells[tail_id];

            // partial rollback via per-token snapshot index (bounded by the snapshots of the last ubatch)
            if (0 < p0 && p0 <= cell.pos && p1 > cell.pos) {
                // a cell shared by several sequences cannot move back for only one of them
                if (cell.seq_id.size() > 1) {
                    return false;
                }
                // the filter kept no layer (e.g. an MTP draft context), so only the position moves back
                if (is_empty()) {
                    cell.pos = p0 - 1;
                    return true;
                }
                const llama_pos rollback = cell.pos - (p0 - 1);
                // pending rollback is single-use
                const bool pending = rs_idx[seq_id] != 0;
                if (!pending && rollback >= 1 && rollback <= (llama_pos) cell.rs_max) {
                    if (rs_replay) {
                        // the next ubatch replays only the kept pending tokens
                        cell.rs_pend -= rollback;
                        cell.rs_max = 0;
                    } else {
                        set_rs_idx(seq_id, (uint32_t) rollback);
                    }
                    cell.pos = p0 - 1;
                    if (rs_tape) {
                        GGML_ASSERT((uint32_t) rollback <= cell.tape_keep);
                        cell.tape_keep -= (uint32_t) rollback;
                    }
                    return true;
                }
                return false;
            }
            // invalidate tails which will be cleared
            if (p0 <= cell.pos && cell.pos < p1) {
                tail_id = -1;
            }
        }
    } else {
        // seq_id is negative, then the range should include everything or nothing
        if (p0 != p1 && (p0 != 0 || p1 != std::numeric_limits<llama_pos>::max())) {
            //printf("[DEBUG] inside `llama_memory_recurrent::seq_rm`: `seq_id` is negative, so returning false\n");
            return false;
        }
    }

    for (uint32_t i = 0; i < size; ++i) {
        if (cells[i].pos >= p0 && cells[i].pos < p1) {
            if (seq_id < 0) {
                cells[i].seq_id.clear();
            } else if (cells[i].has_seq_id(seq_id)) {
                cells[i].seq_id.erase(seq_id);
            } else {
                continue;
            }
            if (cells[i].is_empty()) {
                // keep count of the number of used cells
                if (cells[i].pos >= 0) {
                    used--;
                }
                cells[i].pos = -1;
                cells[i].src = -1;
                if (new_head == size) {
                    new_head = i;
                }
            }
        }
    }

    // If we freed up a slot, set head to it so searching can start there.
    if (new_head != size && new_head < head) {
        head = new_head;
    }

    return true;
}

void llama_memory_recurrent::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    if (seq_id_src == seq_id_dst) {
        return;
    }

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    if (per_seq && (uint32_t) seq_id_dst < size && (uint32_t) seq_id_src < size) {
        // the destination gets a copy in the cell of its own stream
        seq_rm(seq_id_dst, -1, -1);
        const int32_t cs = cells[seq_id_src].tail;
        if (cs < 0 || cells[cs].pos < p0 || cells[cs].pos >= p1) {
            return;
        }
        const uint32_t cd = seq_to_cell[seq_id_dst];
        GGML_ASSERT(cells[cd].is_empty());
        if (!is_empty()) {
            if (!ctxs_bufs.sparse.empty()) {
                auto want = cell_mapped;
                want[cd] = true;
                if (!map_cells(want)) {
                    throw std::runtime_error("failed to map the recurrent cell of a sequence copy");
                }
            }
            cell_copy((uint32_t) (cells[cs].src >= 0 ? cells[cs].src : cs), cd);
        }
        auto & dst = cells[cd];
        dst.pos       = cells[cs].pos;
        dst.src       = cells[cs].src >= 0 ? (int32_t) cd : -1;
        dst.rs_max    = cells[cs].rs_max;
        dst.tape_n    = cells[cs].tape_n;
        dst.tape_keep = cells[cs].tape_keep;
        dst.seq_id    = { seq_id_dst };
        cells[seq_id_dst].tail = (int32_t) cd;
        rs_idx[seq_id_dst] = rs_idx[seq_id_src];
        used++;
        return;
    }

    if ((uint32_t) seq_id_dst < size && (uint32_t) seq_id_src < size) {
        auto & tail_src = cells[seq_id_src];
        auto & tail_dst = cells[seq_id_dst];
        if (tail_dst.tail >= 0) {
            // clear destination seq_id if it wasn't empty
            auto & cell_dst = cells[tail_dst.tail];

            cell_dst.seq_id.erase(seq_id_dst);
            tail_dst.tail = -1;
            if (cell_dst.seq_id.empty()) {
                cell_dst.pos = -1;
                cell_dst.src = -1;
                used -= 1;
            }
        }
        if (tail_src.tail >= 0) {
            auto & cell_src = cells[tail_src.tail];

            cell_src.seq_id.insert(seq_id_dst);
            tail_dst.tail = tail_src.tail;
        }
    }
}

void llama_memory_recurrent::seq_keep(llama_seq_id seq_id) {
    uint32_t new_head = size;

    for (uint32_t i = 0; i < size; ++i) {
        if ((llama_seq_id) i != seq_id) {
            cells[i].tail = -1;
        }

        if (!cells[i].has_seq_id(seq_id)) {
            if (cells[i].pos >= 0) {
                used--;
            }

            cells[i].pos = -1;
            cells[i].src = -1;
            cells[i].seq_id.clear();

            if (new_head == size){
                new_head = i;
            }
        } else {
            cells[i].seq_id.clear();
            cells[i].seq_id.insert(seq_id);
        }
    }

    // If we freed up a slot, set head to it so searching can start there.
    if (new_head != size && new_head < head) {
        head = new_head;
    }
}

void llama_memory_recurrent::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    if (shift == 0) {
        return;
    }

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    // If there is no range then return early to avoid looping over the
    if (p0 == p1) {
        return;
    }

    // for Mamba-like or RWKV models, only the pos needs to be shifted
    if (0 <= seq_id && seq_id < (int64_t) size) {
        const int32_t tail_id = cells[seq_id].tail;
        if (tail_id >= 0) {
            auto & cell = cells[tail_id];
            if (cell.has_seq_id(seq_id) && p0 <= cell.pos && cell.pos < p1) {
                cell.pos += shift;
            }
        }
    }
}

void llama_memory_recurrent::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    if (d == 1) {
        return;
    }

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    // If there is no range then return early to avoid looping over the cache.
    if (p0 == p1) {
        return;
    }

    // for Mamba-like or RWKV models, only the pos needs to be changed
    if (0 <= seq_id && seq_id < (int64_t) size) {
        const int32_t tail_id = cells[seq_id].tail;
        if (tail_id >= 0) {
            auto & cell = cells[tail_id];
            if (cell.has_seq_id(seq_id) && p0 <= cell.pos && cell.pos < p1) {
                cell.pos /= d;
            }
        }
    }
}

llama_pos llama_memory_recurrent::seq_pos_min(llama_seq_id seq_id) const {
    llama_pos result = std::numeric_limits<llama_pos>::max();

    for (uint32_t i = 0; i < size; ++i) {
        if (cells[i].has_seq_id(seq_id)) {
            result = std::min(result, cells[i].pos);
        }
    }

    if (result == std::numeric_limits<llama_pos>::max()) {
        result = -1;
    }

    return result;
}

llama_pos llama_memory_recurrent::seq_pos_max(llama_seq_id seq_id) const {
    llama_pos result = -1;

    for (uint32_t i = 0; i < size; ++i) {
        if (cells[i].has_seq_id(seq_id)) {
            result = std::max(result, cells[i].pos);
        }
    }

    return result;
}

void llama_memory_recurrent::set_rs_idx(llama_seq_id seq_id, uint32_t idx) {
    if (seq_id < 0) {
        std::fill(rs_idx.begin(), rs_idx.end(), 0);
        return;
    }

    assert(n_seq_max == rs_idx.size());

    GGML_ASSERT((uint32_t) seq_id < n_seq_max);
    GGML_ASSERT(idx <= n_rs_seq);

    rs_idx[seq_id] = idx;
}

std::map<ggml_backend_buffer_type_t, size_t> llama_memory_recurrent::memory_breakdown() const {
    return ctxs_bufs.memory_breakdown();
}

llama_memory_context_ptr llama_memory_recurrent::init_batch(llama_batch_allocr & balloc, uint32_t n_ubatch, bool embd_all) {
    do {
        balloc.split_reset();

        std::vector<llama_ubatch> ubatches;
        while (true) {
            llama_ubatch ubatch;

            if (embd_all) {
                // if all tokens are output, split by sequence
                ubatch = balloc.split_seq(n_ubatch);
            } else {
                // TODO: non-sequential equal split can be done if using unified KV cache
                //       for simplicity, we always use sequential equal split for now
                // [TAG_RECURRENT_ROLLBACK_SPLITS]
                // the trailing (1 + n_rs_seq) tokens of each seq must stay in the same ubatch
                //   so that the rollback snapshots remain valid
                ubatch = balloc.split_equal(n_ubatch, true, n_rs_seq > 0 ? n_rs_seq + 1 : 0);
            }

            if (ubatch.n_tokens == 0) {
                break;
            }

            ubatches.push_back(std::move(ubatch)); // NOLINT
        }

        if (balloc.get_n_used() < balloc.get_n_tokens()) {
            // failed to find a suitable split
            break;
        }

        if (!prepare(ubatches)) {
            break;
        }

        return std::make_unique<llama_memory_recurrent_context>(this, std::move(ubatches));
    } while (false);

    return std::make_unique<llama_memory_recurrent_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
}

llama_memory_context_ptr llama_memory_recurrent::init_full() {
    return std::make_unique<llama_memory_recurrent_context>(this);
}

llama_memory_context_ptr llama_memory_recurrent::init_update(llama_context * lctx, bool optimize) {
    GGML_UNUSED(lctx);
    GGML_UNUSED(optimize);

    return std::make_unique<llama_memory_recurrent_context>(LLAMA_MEMORY_STATUS_NO_UPDATE);
}

bool llama_memory_recurrent::prepare(const std::vector<llama_ubatch> & ubatches) {
    // simply remember the full state because it is very small for this type of cache
    // TODO: optimize
    auto org_cells = cells;
    auto org_used = used;
    auto org_head = head;

    bool success = true;

    for (const auto & ubatch : ubatches) {
        if (!find_slot(ubatch)) {
            success = false;
            break;
        }
    }

    // restore the original state
    cells = std::move(org_cells);
    used = org_used;
    head = org_head;

    return success;
}

bool llama_memory_recurrent::find_slot(const llama_ubatch & ubatch) {
    const uint32_t n_seq_tokens = ubatch.n_seq_tokens;
    const uint32_t n_seqs       = ubatch.n_seqs;

    // if we have enough unused cells before the current head ->
    //   better to start searching from the beginning of the cache, hoping to fill it
    if (head > used + 2*n_seqs) {
        head = 0;
    }

    // For recurrent state architectures (like Mamba or RWKV),
    // each cache cell can store the state for a whole sequence.
    // A slot should be always be contiguous.

    // can only process batches with an equal number of new tokens in each sequence
    GGML_ASSERT(ubatch.equal_seqs());

    int32_t min = size - 1;
    int32_t max = 0;

    // everything should fit if all seq_ids are smaller than the max
    for (uint32_t s = 0; s < n_seqs; ++s) {
        const uint32_t i = s*n_seq_tokens; // first token of sequence set s
        const uint32_t n_seq_id = ubatch.n_seq_id[i];

        for (uint32_t j = 0; j < n_seq_id; ++j) {
            const llama_seq_id seq_id = ubatch.seq_id[i][j];

            if (seq_id < 0 || (uint32_t) seq_id >= size) {
                // too big seq_id
                // TODO: would it be possible to resize the cache instead?
                LLAMA_LOG_ERROR("%s: seq_id=%d >= n_seq_max=%u Try using a bigger --parallel value\n", __func__, seq_id, n_seq_max);
                return false;
            }
            if (j > 0) {
                auto & seq = cells[seq_id];
                if (seq.tail >= 0) {
                    auto & cell = cells[seq.tail];
                    // clear cells from seq_ids that become shared
                    // (should not normally happen, but let's handle it anyway)
                    cell.seq_id.erase(seq_id);
                    seq.tail = -1;
                    if (cell.seq_id.empty()) {
                        cell.pos = -1;
                        cell.src = -1;
                        used -= 1;
                    }
                }
            }
        }
    }

#ifndef NDEBUG
    {
        std::vector<int32_t> tails_verif;
        tails_verif.assign(size, -1);
        for (uint32_t i = 0; i < size; ++i) {
            auto & cell = cells[i];
            for (llama_seq_id seq_id : cell.seq_id) {
                if (tails_verif[seq_id] != -1) {
                    LLAMA_LOG_ERROR("%s: duplicate tail for seq_id %d in cell %d and %d\n", __func__, seq_id, i, tails_verif[seq_id]);
                }
                tails_verif[seq_id] = i;
            }
        }
        for (uint32_t i = 0; i < size; ++i) {
            if (tails_verif[i] != cells[i].tail) {
                LLAMA_LOG_ERROR("%s: wrong tail for seq_id %d, (%d instead of %d)\n", __func__, i, cells[i].tail, tails_verif[i]);
            }
        }
    }
#endif

    if (per_seq) {
        // the cell of a sequence is the one of its stream, and the streams of a ubatch are consecutive
        for (uint32_t s = 0; s < n_seqs; ++s) {
            const llama_seq_id seq_id = ubatch.seq_id[s*n_seq_tokens][0];
            const int32_t c = (int32_t) seq_to_cell[seq_id];
            auto & seq_meta = cells[seq_id];
            if (ubatch.n_seq_id[s*n_seq_tokens] != 1 || (seq_meta.tail >= 0 && seq_meta.tail != c)) {
                LLAMA_LOG_ERROR("%s: sequence %d is not alone in the cell of its stream\n", __func__, seq_id);
                return false;
            }
            if (s > 0 && c != min + (int32_t) s) {
                LLAMA_LOG_ERROR("%s: the sequences of a ubatch are not in consecutive cells\n", __func__);
                return false;
            }
            if (seq_meta.tail < 0) {
                GGML_ASSERT(cells[c].is_empty());
                cells[c].pos = -1;
                cells[c].src = -1;
                cells[c].seq_id.insert(seq_id);
                seq_meta.tail = c;
            }
            if (s == 0) {
                min = c;
            }
            max = c;
        }
    } else {
    // find next empty cell
    uint32_t next_empty_cell = head;

    for (uint32_t i = 0; i < size; ++i) {
        if (next_empty_cell >= size) { next_empty_cell -= size; }
        auto & cell = cells[next_empty_cell];
        if (cell.is_empty()) { break; }
        next_empty_cell += 1;
    }

    // find usable cell range
    for (uint32_t s = 0; s < n_seqs; ++s) {
        const uint32_t i = s*n_seq_tokens;
        const llama_seq_id seq_id = ubatch.seq_id[i][0];
        auto & seq_meta = cells[seq_id];
        bool has_cell = false;
        if (seq_meta.tail >= 0) {
            auto & cell = cells[seq_meta.tail];
            GGML_ASSERT(cell.has_seq_id(seq_id));
            // does this seq_id "own" the cell?
            if (cell.seq_id.size() == 1) { has_cell = true; }
        }
        if (!has_cell) {
            auto & empty_cell = cells[next_empty_cell];
            GGML_ASSERT(empty_cell.is_empty());
            // copy old tail into the empty cell
            if (seq_meta.tail >= 0) {
                auto & orig_cell = cells[seq_meta.tail];
                empty_cell.pos = orig_cell.pos;
                empty_cell.src = orig_cell.src;
                empty_cell.tape_n    = orig_cell.tape_n;
                empty_cell.tape_keep = orig_cell.tape_keep;
                empty_cell.rs_pend = orig_cell.rs_pend;
                orig_cell.seq_id.erase(seq_id);
                empty_cell.seq_id.insert(seq_id); // will be overwritten
                GGML_ASSERT(!orig_cell.is_empty()); // has at least one remaining seq_id
            }
            seq_meta.tail = next_empty_cell;
            if (s + 1 < n_seqs) {
                for (uint32_t j = 0; j < size; ++j) {
                    next_empty_cell += 1;
                    if (next_empty_cell >= size) { next_empty_cell -= size; }
                    auto & cell = cells[next_empty_cell];
                    if (cell.is_empty()) { break; }
                }
            }
        }
        if (min > seq_meta.tail) { min = seq_meta.tail; }
        if (max < seq_meta.tail) { max = seq_meta.tail; }
    }

    // gather and re-order
    for (uint32_t s = 0; s < n_seqs; ++s) {
        const uint32_t i = s*n_seq_tokens;
        const int32_t dst_id = s + min;
        const int32_t src_id = cells[ubatch.seq_id[i][0]].tail;
        if (dst_id != src_id) {
            auto & dst_cell = cells[dst_id];
            auto & src_cell = cells[src_id];

            std::swap(dst_cell.pos, src_cell.pos);
            std::swap(dst_cell.src, src_cell.src);
            std::swap(dst_cell.rs_max, src_cell.rs_max);
            std::swap(dst_cell.rs_pend, src_cell.rs_pend);
            std::swap(dst_cell.seq_id, src_cell.seq_id);
            std::swap(dst_cell.tape_n, src_cell.tape_n);
            std::swap(dst_cell.tape_keep, src_cell.tape_keep);
            // the cell moved out only gets its final state copied, its rollback snapshots stay behind
            if (!rs_replay) {
                src_cell.rs_max = 0;
            }

            // swap tails
            for (uint32_t j = 0; j < size; ++j) {
                int32_t & tail = cells[j].tail;
                if (tail == src_id) {
                    tail = dst_id;
                } else if (tail == dst_id) {
                    tail = src_id;
                }
            }
        }
    }
    } // per_seq

    // the graph replays the kept tape tokens of every cell in the range (their tape comes with the state, from src)
    // and writes the result back, so all of them start over without a tape
    if (rs_tape) {
        for (int32_t i = min; i <= max; ++i) {
            auto & cell = cells[i];
            cell.n_replay  = cell.src >= 0 ? cell.tape_keep : 0;
            cell.tape_n    = 0;
            cell.tape_keep = 0;
        }
    }

    // update the pos of the used seqs
    for (uint32_t s = 0; s < n_seqs; ++s) {
        const uint32_t i = s*n_seq_tokens;
        const uint32_t n_real_s = ubatch.n_real(s);
        const int32_t cell_id = s + min;
        auto & cell = cells[cell_id];

        if (n_real_s > 0) {
            const llama_pos last_pos = ubatch.pos[i + n_real_s - 1];

            if (ubatch.n_pos == 1 && cell.pos >= 0 && last_pos != cell.pos + (llama_pos) n_real_s) {
                // What should happen when the pos backtracks or skips a value?
                // Clearing the state mid-batch would require special-casing which isn't done.
                LLAMA_LOG_WARN("%s: non-consecutive token position %d after %d for sequence %d with %u new tokens\n",
                    __func__, last_pos, cell.pos, ubatch.seq_id[i][0], n_real_s);
            }
            cell.pos = last_pos;
        }
        cell.rs_max = n_seq_tokens <= n_rs_seq + 1 && n_real_s > 0 ? n_real_s - 1 : 0;
        if (rs_tape && n_seq_tokens <= n_rs_seq + 1) {
            // the state stays at the start of the ubatch, its real tokens go on the tape
            cell.tape_n    = n_real_s;
            cell.tape_keep = n_real_s;
        }
        if (rs_replay) {
            // replay what the last ubatch left pending, then keep this ubatch pending if it can be rolled back
            cell.rs_rep  = cell.src >= 0 ? cell.rs_pend : 0;
            cell.rs_pend = cell.rs_max > 0 ? n_seq_tokens : 0;
        }
        cell.seq_id.clear();
        for (int32_t j = 0; j < ubatch.n_seq_id[i]; ++j) {
            const llama_seq_id seq_id = ubatch.seq_id[i][j];
            cell.seq_id.insert(seq_id);
            cells[seq_id].tail = cell_id;
        }
    }

    // Find first cell without src refs, to use as the zero-ed state
    {
        // TODO: bake-in src refcounts in the cell metadata
        std::vector<int32_t> refcounts(size, 0);
        for (size_t i = 0; i < size; ++i) {
            const int32_t src = cells[i].src;
            if (src >= 0) {
                refcounts[src] += 1;
            }
        }

        rs_z = -1;
        for (int i = min; i <= max; ++i) {
            if (refcounts[i] == 0) {
                rs_z = i;
                break;
            }
        }

        for (int i = min; i <= max; ++i) {
            if (cells[i].src < 0) {
                GGML_ASSERT(rs_z >= 0);
                cells[i].src0 = rs_z;
            } else {
                // Stage the source ids for all used cells to allow correct seq_* behavior
                // and still make these values available when setting the inputs
                cells[i].src0 = cells[i].src;
            }
            cells[i].src = i; // avoid moving or clearing twice
        }
    }

    // allow getting the range of used cells, from head to head + n
    head = min;
    n    = max - min + 1;
    used = std::count_if(cells.begin(), cells.end(),
        [](const mem_cell & cell){ return !cell.is_empty(); });

    // sanity check
    return n >= n_seqs;
}

bool llama_memory_recurrent::get_can_shift() const {
    // shifting the pos is trivial for recurrent models
    return true;
}

bool llama_memory_recurrent::is_empty() const {
    const bool res = ctxs_bufs.empty();
    assert(!res || total_size() == 0);
    return res;
}

size_t llama_memory_recurrent::total_size() const {
    size_t size = 0;
    for (const auto & [_, buf] : ctxs_bufs) {
        size += ggml_backend_buffer_get_size(buf.get());
    }

    return size;
}

size_t llama_memory_recurrent::size_r_bytes() const {
    size_t size_r_bytes = 0;

    for (const auto & r : r_l) {
        if (r != nullptr) {
            size_r_bytes += ggml_nelements(r)/r->ne[0]*ggml_row_size(r->type, r->ne[0]);
        }
    }


    return size_r_bytes;
}

size_t llama_memory_recurrent::size_t_bytes() const {
    size_t size_t_bytes = 0;

    for (const auto & t : t_l) {
        if (t != nullptr) {
            size_t_bytes += ggml_nelements(t)/t->ne[0]*ggml_row_size(t->type, t->ne[0]);
        }
    }

    return size_t_bytes;
}

size_t llama_memory_recurrent::size_s_bytes() const {
    size_t size_s_bytes = 0;

    for (const auto & s : s_l) {
        if (s != nullptr) {
            size_s_bytes += ggml_nelements(s)/s->ne[0]*ggml_row_size(s->type, s->ne[0]);
        }
    }

    for (const auto * sp : { &spk_l, &spv_l, &spgb_l }) {
        for (const auto & s : *sp) {
            if (s != nullptr) {
                size_s_bytes += ggml_nbytes(s);
            }
        }
    }

    return size_s_bytes;
}

size_t llama_memory_recurrent::size_p_bytes() const {
    size_t size_p_bytes = 0;

    for (const auto & p : p_l) {
        if (p != nullptr) {
            size_p_bytes += ggml_nelements(p)/p->ne[0]*ggml_row_size(p->type, p->ne[0]);
        }
    }

    return size_p_bytes;
}

void llama_memory_recurrent::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    GGML_UNUSED(flags);

    std::vector<std::pair<uint32_t, uint32_t>> cell_ranges; // ranges, from inclusive, to exclusive
    std::vector<std::pair<uint32_t, uint32_t>> cell_ranges_data; // logical source row ranges
    std::vector<std::pair<uint32_t, uint32_t>> tape_cells;       // rs_tape: plane 0 row and kept tape tokens
    uint32_t cell_count = 0;

    // Count the number of cells with the specified seq_id
    // Find all the ranges of cells with this seq id (or all, when -1)
    uint32_t cell_range_begin = size;
    const bool logical = per_seq && seq_id == -1;
    for (uint32_t k = 0; k < size; ++k) {
        const uint32_t i = logical ? seq_to_cell[k] : k;
        const auto & cell = cells[i];
        // TODO: fix incosistent handling of `seq_id < 0` and `seq_id == -1` in the codebase [TAG_LLAMA_SEQ_ID_NEG]
        if ((seq_id == -1 && (logical || !cell.is_empty())) || cell.has_seq_id(seq_id)) {
            ++cell_count;
            uint32_t rs_idx_cur = 0;

            if (n_rs_seq != 0) {
                if (seq_id != -1) {
                    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < rs_idx.size());
                    rs_idx_cur = rs_idx[seq_id];
                } else {
                    bool has_rs_idx = false;
                    for (const llama_seq_id cell_seq_id : cell.seq_id) {
                        GGML_ASSERT(cell_seq_id >= 0 && (size_t) cell_seq_id < rs_idx.size());

                        const uint32_t seq_rs_idx = rs_idx[cell_seq_id];
                        if (!has_rs_idx) {
                            rs_idx_cur = seq_rs_idx;
                            has_rs_idx = true;
                        } else if (rs_idx_cur != seq_rs_idx) {
                            GGML_ABORT("cannot write shared recurrent state with different rollback indices");
                        }
                    }
                }
            }

            const uint32_t cell_id = rs_idx_cur * size + (cell.src >= 0 ? cell.src : (int32_t) i);
            if (rs_tape) {
                tape_cells.emplace_back(cell.src >= 0 ? cell.src : (int32_t) i, cell.src >= 0 ? cell.tape_keep : 0);
            }
            if (cell_ranges_data.empty() || cell_ranges_data.back().second != cell_id) {
                cell_ranges_data.emplace_back(cell_id, cell_id + 1);
            } else {
                cell_ranges_data.back().second++;
            }

            if (logical) {
                cell_ranges.emplace_back(i, i + 1);
            } else if (cell_range_begin == size) {
                cell_range_begin = i;
            }
        } else {
            if (cell_range_begin != size) {
                cell_ranges.emplace_back(cell_range_begin, i);
                cell_range_begin = size;
            }
        }
    }
    if (cell_range_begin != size) {
        cell_ranges.emplace_back(cell_range_begin, size);
    }

    if ((flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) && cell_ranges.size() > 1) {
        GGML_ABORT("cannot save/load multiple ranges of cells to/from device memory\n");
    }

    // DEBUG CHECK: Sum of cell counts in ranges should equal the total cell count
    uint32_t cell_count_check = 0;
    for (const auto & range : cell_ranges) {
        cell_count_check += range.second - range.first;
    }
    GGML_ASSERT(cell_count == cell_count_check);

    cell_count_check = 0;
    for (const auto & range : cell_ranges_data) {
        cell_count_check += range.second - range.first;
    }
    GGML_ASSERT(cell_count == cell_count_check);

    io.write(&cell_count, sizeof(cell_count));

    state_write_meta(io, cell_ranges, seq_id);
    state_write_data(io, cell_ranges_data, tape_cells);
}

void llama_memory_recurrent::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    GGML_UNUSED(flags);

    uint32_t cell_count;
    io.read(&cell_count, sizeof(cell_count));

    bool res = true;

    // save the head of the restored cells - could be needed to clear the state
    // the head is valid only when state_read_meta() succeeded
    const bool meta_read = state_read_meta(io, cell_count, seq_id);
    const uint32_t cell_head = head;

    res = res && meta_read;

    // map sparse cells [cell_head, cell_head + cell_count) so data/tape reads land on committed memory
    if (res && !ctxs_bufs.sparse.empty() && cell_count > 0) {
        auto want = cell_mapped;
        for (uint32_t i = 0; i < cell_count; ++i) {
            want[cell_head + i] = true;
        }
        res = map_cells(want);
    }

    try {
        res = res && state_read_data(io, cell_count);
    } catch (...) {
        res = false;
    }

    if (!res) {
        state_clear(seq_id, cell_head, meta_read ? cell_count : 0);
        if (!ctxs_bufs.sparse.empty()) {
            set_seqs_mapped({});
        }
        throw std::runtime_error("failed to restore kv cache");
    }

    // unmap any empty cells left mapped after a whole-cache restore
    if (seq_id == -1 && !ctxs_bufs.sparse.empty()) {
        set_seqs_mapped({});
    }

    if (n_rs_seq != 0) {
        set_rs_idx(seq_id, 0);
    }
}

void llama_memory_recurrent::state_write_meta(llama_io_write_i & io, const std::vector<std::pair<uint32_t, uint32_t>> & cell_ranges, llama_seq_id seq_id) const {
    for (const auto & range : cell_ranges) {
        for (uint32_t i = range.first; i < range.second; ++i) {
            const auto & cell = cells[i];
            const llama_pos pos      = cell.pos;
            const uint32_t  n_seq_id = seq_id == -1 ? cell.seq_id.size() : 0;

            io.write(&pos,      sizeof(pos));
            io.write(&n_seq_id, sizeof(n_seq_id));

            if (n_seq_id) {
                for (auto seq_id : cell.seq_id) {
                    io.write(&seq_id, sizeof(seq_id));
                }
            }

            if (rs_replay) {
                io.write(&cell.rs_pend, sizeof(cell.rs_pend));
            }
        }
    }
}

void llama_memory_recurrent::state_write_data(llama_io_write_i & io, const std::vector<std::pair<uint32_t, uint32_t>> & cell_ranges,
        const std::vector<std::pair<uint32_t, uint32_t>> & tape_cells) const {
    const uint32_t s_trans = 0;
    const uint32_t n_layer = hparams.n_layer();

    io.write(&s_trans, sizeof(s_trans));
    io.write(&n_layer, sizeof(n_layer));

    // sparse buffers hold no memory for unmapped cells (empty entries of a full state): write zeros
    std::vector<uint8_t> zeros;
    const auto put_rows = [&](ggml_tensor * t, size_t row_size, size_t row0, size_t n) {
        if (ctxs_bufs.sparse.empty()) {
            write_rows(io, t, row_size, row0, n);
            return;
        }
        for (size_t row = row0; row < row0 + n; ++row) {
            if (cell_mapped[row % size]) {
                write_rows(io, t, row_size, row, 1);
            } else {
                zeros.assign(row_size, 0);
                io.write(zeros.data(), row_size);
            }
        }
    };

    // Iterate and write all the R tensors first, each row is a cell
    // Get whole range at a time
    for (uint32_t il = 0; il < n_layer; ++il) {
        // skip null layers (read_data will handle this by checking "r_l" and "s_l" for null)
        if (r_l[il] == nullptr) continue;

        // Write R tensor type
        const int32_t r_type_i = (int32_t)r_l[il]->type;
        io.write(&r_type_i, sizeof(r_type_i));

        // Write row size of R tensor
        const uint64_t r_size_row = ggml_row_size(r_l[il]->type, r_l[il]->ne[0]); // per_seq: nb[1] is the cell stride
        io.write(&r_size_row, sizeof(r_size_row));

        // Write each logical cell row range. With pending recurrent rollback,
        // the logical current state may live in a rollback snapshot plane.
        for (const auto & range : cell_ranges) {
            put_rows(r_l[il], r_size_row, range.first, range.second - range.first);
        }

        // the PLE conv history is a second recurrent row, so it has to travel with the first
        if (p_l[il] != nullptr) {
            const uint64_t p_size_row = p_l[il]->nb[1];
            io.write(&p_size_row, sizeof(p_size_row));

            for (const auto & range : cell_ranges) {
                const size_t range_size = range.second - range.first;
                io.write_tensor(p_l[il], range.first * p_size_row, range_size * p_size_row);
            }
        }
    }

    if (!s_trans) {
        for (uint32_t il = 0; il < n_layer; ++il) {
            // skip null layers (read_data will handle this by checking "r_l" and "s_l" for null)
            if (s_l[il] == nullptr) continue;

            // Write S tensor type
            const int32_t s_type_i = (int32_t)s_l[il]->type;
            io.write(&s_type_i, sizeof(s_type_i));

            // Write row size of S tensor
            const uint64_t s_size_row = ggml_row_size(s_l[il]->type, hparams.n_embd_s());
            io.write(&s_size_row, sizeof(s_size_row));

            // Write each logical cell row range. With pending recurrent rollback,
            // the logical current state may live in a rollback snapshot plane.
            // with the tape there is one plane: the state before the tape, which the tape below completes
            if (rs_tape) {
                for (const auto & [row, keep] : tape_cells) {
                    put_rows(s_l[il], s_size_row, row, 1);
                }
                continue;
            }
            for (const auto & range : cell_ranges) {
                put_rows(s_l[il], s_size_row, range.first, range.second - range.first);
            }
        }
    } else {
        // When S tensor is transposed, we also need the element size and get the element ranges from each row
        const uint32_t mem_size = size;
        for (uint32_t il = 0; il < n_layer; ++il) {
            // skip null layers (read_data will handle this by checking "r_l" and "s_l" for null)
            if (s_l[il] == nullptr) continue;

            const uint32_t n_embd_s = hparams.n_embd_s();

            // Write S tensor type
            const int32_t s_type_i = (int32_t)s_l[il]->type;
            io.write(&s_type_i, sizeof(s_type_i));

            // Write element size
            const uint32_t s_size_el = ggml_type_size(s_l[il]->type);
            io.write(&s_size_el, sizeof(s_size_el));

            // Write GQA embedding size
            io.write(&n_embd_s, sizeof(n_embd_s));

            // For each row, we get the element values of each logical cell
            for (uint32_t j = 0; j < n_embd_s; ++j) {
                for (const auto & range : cell_ranges) {
                    const size_t range_size = range.second - range.first;
                    const size_t src_offset = (range.first + j * mem_size) * s_size_el;
                    const size_t buf_size = range_size * s_size_el;
                    io.write_tensor(s_l[il], src_offset, buf_size);
                }
            }
        }
    }

    if (rs_tape) {
        state_write_tape(io, tape_cells);
    }

    // rs_replay pending inputs travel with their cells
    if (rs_replay) {
        for (uint32_t il = 0; il < n_layer; ++il) {
            for (ggml_tensor * t : { spk_l[il], spv_l[il], spgb_l[il] }) {
                if (t == nullptr) continue;

                const uint64_t size_row = t->nb[1];
                io.write(&size_row, sizeof(size_row));

                for (const auto & range : cell_ranges) {
                    io.write_tensor(t, range.first * size_row, (range.second - range.first) * size_row);
                }
            }
        }
    }
}

void llama_memory_recurrent::state_write_tape(llama_io_write_i & io, const std::vector<std::pair<uint32_t, uint32_t>> & tape_cells) const {
    // the tokens each cell still replays, then their tape rows layer by layer
    for (const auto & [row, keep] : tape_cells) {
        io.write(&keep, sizeof(keep));
    }

    for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
        if (t_l[il] == nullptr) continue;

        const size_t t_size_row = ggml_row_size(t_l[il]->type, n_tape);
        const size_t t_stride   = t_l[il]->nb[2]; // per_seq: cells are nb[2] apart
        for (const auto & [row, keep] : tape_cells) {
            if (keep > 0) {
                io.write_tensor(t_l[il], (size_t) row*t_stride, keep*t_size_row);
            }
        }
    }
}

bool llama_memory_recurrent::state_read_tape(llama_io_read_i & io, uint32_t cell_count) {
    const uint32_t n_tok = n_rs_seq + 1;

    std::vector<uint32_t> keep(cell_count);
    for (uint32_t i = 0; i < cell_count; ++i) {
        io.read(&keep[i], sizeof(keep[i]));
        if (keep[i] > n_tok) {
            LLAMA_LOG_ERROR("%s: the state replays %u tokens, the tape holds %u\n", __func__, keep[i], n_tok);
            return false;
        }
    }

    for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
        if (t_l[il] == nullptr) continue;

        const size_t t_size_row = ggml_row_size(t_l[il]->type, n_tape);
        const size_t t_stride   = t_l[il]->nb[2];
        for (uint32_t i = 0; i < cell_count; ++i) {
            if (keep[i] > 0) {
                io.read_tensor(t_l[il], (size_t) (head + i)*t_stride, keep[i]*t_size_row);
            }
        }
    }

    for (uint32_t i = 0; i < cell_count; ++i) {
        cells[head + i].tape_n    = keep[i];
        cells[head + i].tape_keep = keep[i];
    }

    return true;
}

bool llama_memory_recurrent::state_read_meta(llama_io_read_i & io, uint32_t cell_count, llama_seq_id dest_seq_id) {
    if (dest_seq_id != -1) {
        // single sequence
        if (cell_count > size) {
            LLAMA_LOG_ERROR("%s: not enough cells in kv cache\n", __func__);
            return false;
        }

        seq_rm(dest_seq_id, -1, -1);

        if (cell_count == 0) {
            return true;
        }

        llama_batch_allocr balloc(hparams.n_pos_per_embd());

        llama_ubatch ubatch = balloc.ubatch_reserve(cell_count, 1);

        std::vector<uint32_t> rs_pend(cell_count, 0);

        for (uint32_t i = 0; i < cell_count; ++i) {
            llama_pos pos;
            uint32_t n_seq_id;

            io.read(&pos,      sizeof(pos));
            io.read(&n_seq_id, sizeof(n_seq_id));

            if (n_seq_id != 0) {
                LLAMA_LOG_ERROR("%s: invalid seq_id-agnostic kv cell\n", __func__);
                return false;
            }

            if (rs_replay) {
                io.read(&rs_pend[i], sizeof(rs_pend[i]));
            }

            ubatch.pos[i] = pos;
        }
        ubatch.n_seq_id[0] = 1;
        ubatch.seq_id[0] = &dest_seq_id;

        if (!find_slot(ubatch)) {
            LLAMA_LOG_ERROR("%s: failed to find available cells in kv cache\n", __func__);
            return false;
        }

        // DEBUG CHECK: kv.head should be our first cell, kv.head + cell_count - 1 should be our last cell (verify seq_id and pos values)
        // Assume that this is one contiguous block of cells
        GGML_ASSERT(head + cell_count <= size);
        GGML_ASSERT(cells[head].pos == ubatch.pos[0]);
        GGML_ASSERT(cells[head + cell_count - 1].pos == ubatch.pos[cell_count - 1]);
        GGML_ASSERT(cells[head].has_seq_id(dest_seq_id));
        GGML_ASSERT(cells[head + cell_count - 1].has_seq_id(dest_seq_id));

        for (uint32_t i = 0; i < cell_count; ++i) {
            cells[head + i].rs_pend = rs_pend[i];
            cells[head + i].rs_max  = 0;
        }
    } else {
        // whole KV cache restore

        if (cell_count > size) {
            LLAMA_LOG_ERROR("%s: not enough cells in kv cache\n", __func__);
            return false;
        }

        clear(true);

        for (uint32_t i = 0; i < cell_count; ++i) {
            auto & cell = cells[i];

            llama_pos pos;
            uint32_t  n_seq_id;

            io.read(&pos,      sizeof(pos));
            io.read(&n_seq_id, sizeof(n_seq_id));

            cell.pos = pos;

            for (uint32_t j = 0; j < n_seq_id; ++j) {
                llama_seq_id seq_id;
                io.read(&seq_id, sizeof(seq_id));

                if (seq_id < 0 || (uint32_t) seq_id >= this->n_seq_max) {
                    LLAMA_LOG_ERROR("%s: invalid seq_id, %d is out of range [0, %u)\n", __func__, seq_id, this->n_seq_max);
                    return false;
                }

                cell.seq_id.insert(seq_id);

                int32_t & tail = cells[seq_id].tail;
                if (tail != -1) {
                    LLAMA_LOG_ERROR("%s: duplicate tail for seq_id %d in cell %d and %d\n", __func__, seq_id, i, tail);
                    return false;
                }
                tail = i;
            }

            if (rs_replay) {
                io.read(&cell.rs_pend, sizeof(cell.rs_pend));
            }
        }

        head = 0;
        used = std::count_if(cells.begin(), cells.end(), [](const mem_cell & cell) { return !cell.is_empty(); });
    }

    for (uint32_t i = 0; i < cell_count; ++i) {
        uint32_t cell_id = head + i;
        // make sure the recurrent states will keep their restored state
        cells[cell_id].src = cells[cell_id].is_empty() ? -1 : (int32_t) cell_id;
    }

    return true;
}

bool llama_memory_recurrent::state_read_data(llama_io_read_i & io, uint32_t cell_count) {
    uint32_t s_trans;
    uint32_t n_layer;
    io.read(&s_trans, sizeof(s_trans));
    io.read(&n_layer, sizeof(n_layer));

    if (n_layer != hparams.n_layer()) {
        LLAMA_LOG_ERROR("%s: mismatched layer count (%u instead of %u)\n", __func__, n_layer, hparams.n_layer());
        return false;
    }
    if (cell_count > size) {
        LLAMA_LOG_ERROR("%s: not enough cells in kv cache to restore state (%u > %u)\n", __func__, cell_count, size);
        return false;
    }
    if (false != (bool) s_trans) {
        LLAMA_LOG_ERROR("%s: incompatible s transposition\n", __func__);
        return false;
    }

    // For each layer, read the keys for each cell, one row is one cell, read as one contiguous block
    for (uint32_t il = 0; il < n_layer; ++il) {
        // skip null layers
        if (r_l[il] == nullptr) continue;

        // Read type of key
        int32_t r_type_i_ref;
        io.read(&r_type_i_ref, sizeof(r_type_i_ref));
        const int32_t r_type_i = (int32_t) r_l[il]->type;
        if (r_type_i != r_type_i_ref) {
            LLAMA_LOG_ERROR("%s: mismatched r type (%d != %d, layer %d)\n", __func__, r_type_i, r_type_i_ref, il);
            return false;
        }

        // Read row size of key
        uint64_t r_size_row_ref;
        io.read(&r_size_row_ref, sizeof(r_size_row_ref));
        const size_t r_size_row = ggml_row_size(r_l[il]->type, r_l[il]->ne[0]); // per_seq: nb[1] is the cell stride
        if (r_size_row != r_size_row_ref) {
            LLAMA_LOG_ERROR("%s: mismatched r row size (%zu != %zu, layer %d)\n", __func__, r_size_row, (size_t) r_size_row_ref, il);
            return false;
        }

        if (cell_count) {
            // Read and set the keys for the whole cell range
            read_rows(io, r_l[il], r_size_row, head, cell_count);
        }

        if (p_l[il] != nullptr) {
            uint64_t p_size_row_ref;
            io.read(&p_size_row_ref, sizeof(p_size_row_ref));
            const size_t p_size_row = p_l[il]->nb[1];
            if (p_size_row != p_size_row_ref) {
                LLAMA_LOG_ERROR("%s: mismatched ple row size (%zu != %zu, layer %d)\n", __func__, p_size_row, (size_t) p_size_row_ref, il);
                return false;
            }

            if (cell_count) {
                io.read_tensor(p_l[il], head * p_size_row, cell_count * p_size_row);
            }
        }
    }

    if (!s_trans) {
        for (uint32_t il = 0; il < n_layer; ++il) {
            // skip null layers
            if (s_l[il] == nullptr) continue;

            // Read type of value
            int32_t s_type_i_ref;
            io.read(&s_type_i_ref, sizeof(s_type_i_ref));
            const int32_t s_type_i = (int32_t)s_l[il]->type;

            if (s_type_i != s_type_i_ref) {
                LLAMA_LOG_ERROR("%s: mismatched s type (%d != %d, layer %d)\n", __func__, s_type_i, s_type_i_ref, il);
                return false;
            }

            // Read row size of value
            uint64_t s_size_row_ref;
            io.read(&s_size_row_ref, sizeof(s_size_row_ref));
            const size_t s_size_row = ggml_row_size(s_l[il]->type, hparams.n_embd_s());
            if (s_size_row != s_size_row_ref) {
                LLAMA_LOG_ERROR("%s: mismatched s row size (%zu != %zu, layer %d)\n", __func__, s_size_row, (size_t) s_size_row_ref, il);
                return false;
            }

            if (cell_count) {
                // Read and set the values for the whole cell range
                read_rows(io, s_l[il], s_size_row, head, cell_count);
            }
        }
    } else {
        // For each layer, read the values for each cell (transposed)
        for (uint32_t il = 0; il < n_layer; ++il) {
            // skip null layers
            if (s_l[il] == nullptr) continue;

            const uint32_t n_embd_s = hparams.n_embd_s();

            // Read type of value
            int32_t s_type_i_ref;
            io.read(&s_type_i_ref, sizeof(s_type_i_ref));
            const int32_t s_type_i = (int32_t)s_l[il]->type;
            if (s_type_i != s_type_i_ref) {
                LLAMA_LOG_ERROR("%s: mismatched s type (%d != %d, layer %d)\n", __func__, s_type_i, s_type_i_ref, il);
                return false;
            }

            // Read element size of value
            uint32_t s_size_el_ref;
            io.read(&s_size_el_ref, sizeof(s_size_el_ref));
            const size_t s_size_el = ggml_type_size(s_l[il]->type);
            if (s_size_el != s_size_el_ref) {
                LLAMA_LOG_ERROR("%s: mismatched s element size (%zu != %zu, layer %d)\n", __func__, s_size_el, (size_t) s_size_el_ref, il);
                return false;
            }

            // Read state embedding size
            uint32_t n_embd_s_ref;
            io.read(&n_embd_s_ref, sizeof(n_embd_s_ref));
            if (n_embd_s != n_embd_s_ref) {
                LLAMA_LOG_ERROR("%s: mismatched s embedding size (%u != %u, layer %d)\n", __func__, n_embd_s, n_embd_s_ref, il);
                return false;
            }

            if (cell_count) {
                // For each row in the transposed matrix, read the values for the whole cell range
                for (uint32_t j = 0; j < n_embd_s; ++j) {
                    const size_t dst_offset = (head + j * size) * s_size_el;
                    io.read_tensor(s_l[il], dst_offset, cell_count * s_size_el);
                }
            }
        }
    }

    if (rs_tape && !state_read_tape(io, cell_count)) {
        return false;
    }

    if (rs_replay) {
        for (uint32_t il = 0; il < n_layer; ++il) {
            for (ggml_tensor * t : { spk_l[il], spv_l[il], spgb_l[il] }) {
                if (t == nullptr) continue;

                uint64_t size_row_ref;
                io.read(&size_row_ref, sizeof(size_row_ref));
                if (size_row_ref != t->nb[1]) {
                    LLAMA_LOG_ERROR("%s: mismatched pending row size (%zu != %zu, layer %d)\n", __func__, t->nb[1], (size_t) size_row_ref, il);
                    return false;
                }

                if (cell_count) {
                    io.read_tensor(t, head * t->nb[1], cell_count * t->nb[1]);
                }
            }
        }
    }

    return true;
}

// the cleared ranges mirror the write pattern of state_read_data() - keep both in sync
// the transposed s layout is not handled - state_read_data() rejects it before any write
void llama_memory_recurrent::state_clear(llama_seq_id seq_id, uint32_t cell_head, uint32_t cell_count) {
    // TODO: fix incosistent handling of `seq_id < 0` and `seq_id == -1` in the codebase [TAG_LLAMA_SEQ_ID_NEG]
    if (seq_id == -1) {
        clear(true);
        return;
    }

    seq_rm(seq_id, -1, -1);

    if (cell_count == 0) {
        return;
    }

    const uint32_t n_layer = hparams.n_layer();

    for (uint32_t il = 0; il < n_layer; ++il) {
        if (r_l[il] != nullptr) {
            // rs_replay widens the rows of r by the pending columns
            const size_t r_size_row = ggml_row_size(r_l[il]->type, r_l[il]->ne[0]);
            clear_rows(r_l[il], r_size_row, cell_head, cell_count);
        }

        if (s_l[il] != nullptr) {
            const size_t s_size_row = ggml_row_size(s_l[il]->type, hparams.n_embd_s());
            clear_rows(s_l[il], s_size_row, cell_head, cell_count);
        }

        if (p_l[il] != nullptr) {
            const size_t p_size_row = p_l[il]->nb[1];
            ggml_backend_tensor_memset(p_l[il], 0, cell_head * p_size_row, cell_count * p_size_row);
        }
    }
}

//
// llama_memory_recurrent_context
//

llama_memory_recurrent_context::llama_memory_recurrent_context(llama_memory_status status) : status(status) {}

llama_memory_recurrent_context::llama_memory_recurrent_context(
        llama_memory_recurrent * mem) : status(LLAMA_MEMORY_STATUS_SUCCESS), mem(mem), is_full(true) {
}

llama_memory_recurrent_context::llama_memory_recurrent_context(
        llama_memory_recurrent * mem,
        std::vector<llama_ubatch> ubatches) : status(LLAMA_MEMORY_STATUS_SUCCESS), mem(mem), ubatches(std::move(ubatches)) {}

llama_memory_recurrent_context::~llama_memory_recurrent_context() = default;

bool llama_memory_recurrent_context::next() {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    if (++i_next >= ubatches.size()) {
        return false;
    }

    return true;
}

bool llama_memory_recurrent_context::apply() {
    assert(!llama_memory_status_is_fail(status));

    // no ubatches -> this is an update
    if (ubatches.empty()) {
        // recurrent cache never performs updates
        assert(status == LLAMA_MEMORY_STATUS_NO_UPDATE);

        return true;
    }

    mem->find_slot(ubatches[i_next]);

    return true;
}

llama_memory_status llama_memory_recurrent_context::get_status() const {
    return status;
}

const llama_ubatch & llama_memory_recurrent_context::get_ubatch() const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    return ubatches[i_next];
}

uint32_t llama_memory_recurrent_context::get_n_rs() const {
    return is_full ? mem->size : mem->n;
}

uint32_t llama_memory_recurrent_context::get_head() const {
    return is_full ? 0 : mem->head;
}

int32_t llama_memory_recurrent_context::get_rs_z() const {
    return is_full ? 0 : mem->rs_z;
}

bool llama_memory_recurrent_context::get_rs_in_place() const {
    // rollback snapshots, zeroed states and extra states go through the gather
    if (is_full || get_rs_snapshots() || mem->rs_z >= 0 || mem->n != get_ubatch().n_seqs) {
        return false;
    }

    for (uint32_t i = 0; i < mem->n; ++i) {
        // s_copy() would also reset the rollback idx, which set_input reads later
        if (mem->cells[mem->head + i].src0 != (int32_t) (mem->head + i)) {
            return false;
        }
    }

    return true;
}

uint32_t llama_memory_recurrent_context::get_size() const {
    return mem->size;
}

ggml_tensor * llama_memory_recurrent_context::get_r_l(int32_t il) const {
    return mem->r_l[il];
}

ggml_tensor * llama_memory_recurrent_context::get_s_l(int32_t il) const {
    return mem->s_l[il];
}

ggml_tensor * llama_memory_recurrent_context::get_p_l(int32_t il) const {
    return mem->p_l[il];
}

ggml_tensor * llama_memory_recurrent_context::get_t_l(int32_t il) const {
    return mem->rs_tape ? mem->t_l[il] : nullptr;
}

int32_t llama_memory_recurrent_context::s_copy_base(int i) const {
    return mem->cells[i + mem->head].src0;
}

uint32_t llama_memory_recurrent_context::n_replay(int i) const {
    return is_full ? 0 : mem->cells[i + mem->head].n_replay;
}

uint32_t llama_memory_recurrent_context::get_n_tape_tok() const {
    return mem->n_rs_seq + 1;
}

bool llama_memory_recurrent_context::has_tape() const {
    return mem->rs_tape;
}

ggml_tensor * llama_memory_recurrent_context::get_spk_l(int32_t il) const {
    return mem->spk_l[il];
}

ggml_tensor * llama_memory_recurrent_context::get_spv_l(int32_t il) const {
    return mem->spv_l[il];
}

ggml_tensor * llama_memory_recurrent_context::get_spgb_l(int32_t il) const {
    return mem->spgb_l[il];
}

bool llama_memory_recurrent_context::get_rs_replay() const {
    return mem->rs_replay;
}

bool llama_memory_recurrent_context::get_rs_snapshots() const {
    // rs_replay keeps one state plane, so its states can be in place like without rollback
    return mem->n_rs_seq != 0 && !mem->rs_replay;
}

uint32_t llama_memory_recurrent_context::get_rs_rep(int i) const {
    return is_full ? 0 : mem->cells[i + mem->head].rs_rep;
}

int32_t llama_memory_recurrent_context::s_copy(int i) const {
    const uint32_t cell_idx = i + mem->head;
    const int32_t  src0     = mem->cells[cell_idx].src0;

    if (mem->n_rs_seq == 0) {
        return src0;
    }

    uint32_t idx = 0;
    if (!mem->cells[cell_idx].seq_id.empty()) {
        const llama_seq_id seq = *mem->cells[cell_idx].seq_id.begin();
        if (seq >= 0 && (size_t) seq < mem->rs_idx.size()) {
            idx = mem->rs_idx[seq];
            // reset rollback idx
            mem->rs_idx[seq] = 0;
        }
    }
    return (int32_t)(idx * mem->size) + src0;
}
