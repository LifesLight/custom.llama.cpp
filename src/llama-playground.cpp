#include "llama-playground.h"

#include "llama-context.h"
#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-model.h"

#include "models/models.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

llama_playground & llama_playground::get() {
    static llama_playground pg;
    return pg;
}

//
// passes
//

std::vector<llama_pg_pass> llama_playground::passes(int n, int round_beg, int round_end, int round_width) const {
    std::vector<llama_pg_pass> res;
    if (active) {
        res = edits.passes;
    } else {
        res.resize(n);
        for (int i = 0; i < n; ++i) {
            res[i].visit = i;
            res[i].round = i < round_beg || i >= round_end + round_width ? 0 : i < round_end ? 1 : 2;
        }
    }
    for (int i = 0; i < (int) res.size(); ++i) {
        auto & p = res[i];
        p.idx         = i;
        p.last        = i + 1 == (int) res.size();
        p.round_first = p.round > 0 && (i == 0 || res[i - 1].round != p.round);
        p.round_last  = p.round > 0 && (p.last || res[i + 1].round != p.round);
    }
    return res;
}

void llama_playground::begin(const llama_pg_pass & pass, int il) {
    if (pass.idx == 0) {
        picked.clear();
        picked_last = -1;
    }
    cur_pass = pass;
    cur      = &cur_pass;
    cur_il   = il;
}

void llama_playground::end() {
    cur       = nullptr;
    cur_il    = -1;
    layer_inp = nullptr;
}

void llama_playground::keep_inputs(ggml_context * ctx, ggml_cgraph * gf) {
    if (!get().active) {
        return;
    }
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
        if ((t->flags & GGML_TENSOR_FLAG_INPUT) && t->op == GGML_OP_NONE) {
            ggml_build_forward_expand(gf, t);
        }
    }
}

const llama_pg_pass * llama_playground::pass(int il) const {
    if (!active) {
        return nullptr;
    }
    if (cur) {
        return il == cur_il ? cur : nullptr;
    }
    return il >= 0 && il < (int) edits.passes.size() ? &edits.passes[il] : nullptr;
}

const llama_pg_indexer * llama_playground::indexer(int il) const {
    const auto it = edits.indexers.find(il);
    return active && it != edits.indexers.end() ? &it->second : nullptr;
}

bool llama_playground::in_order() const {
    if (!active) {
        return true;
    }
    for (size_t i = 0; i < edits.passes.size(); ++i) {
        const auto & p = edits.passes[i];
        if (p.visit != (int) i || p.copy > 0 || p.ffn == 0.0f || p.n_expert > 0 || p.experts != LLAMA_PG_BEST) {
            return false;
        }
    }
    return true;
}

ggml_tensor * llama_playground::mix(ggml_context * ctx, ggml_tensor * out, ggml_tensor * in, float a) {
    if (a == 1.0f) {
        return out;
    }
    if (a == 0.0f) {
        return in;
    }
    return ggml_add(ctx, in, ggml_scale(ctx, ggml_sub(ctx, out, in), a));
}

ggml_tensor * llama_playground::layer_out(const llm_graph_context & g, ggml_tensor * out, int il) {
    if (cur) {
        return out; // the graph of this model has the edits in place
    }
    const auto * p = pass(il);
    // the last layer of a prompt computes only its output rows: nothing reads them here
    if (p && layer_inp && ggml_are_same_shape(layer_inp, out)) {
        out = mix(g.ctx0, out, layer_inp, p->ffn);
    }
    layer_inp = out;
    begin({}, il);
    cur_pass.idx = il;
    lens_row(g, out);
    cur = nullptr;
    return out;
}

void llama_playground::lens_row(const llm_graph_context & g, ggml_tensor * h) const {
    if (!lens || g.ubatch.n_tokens != 1 || h->ne[0] != g.n_embd) {
        return;
    }
    ggml_set_output(h);
    if (h->view_src) {
        ggml_set_output(h->view_src);
    }
    ggml_build_forward_expand(g.gf, h);
    g.res->t_pg_rows.emplace_back(cur->idx, h);
}

//
// experts and rows
//

namespace {

// numbers in [-1, 1) from two small inputs, new ones for every decode
class llm_graph_input_pg_noise : public llm_graph_input_i {
public:
    void set_input(const llama_ubatch *) override {
        const auto fill = [](ggml_tensor * t, float lo, float hi) {
            if (!t->buffer) {
                return;
            }
            std::uniform_real_distribution<float> dist(lo, hi);
            std::vector<float> v(ggml_nelements(t));
            for (auto & x : v) {
                x = dist(llama_playground::get().rng);
            }
            ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
        };
        fill(col, 0.0f, 1.0f);
        fill(row, 1e3f, 1e5f);
    }

    bool can_reuse(const llm_graph_params &) override { return true; }

    ggml_tensor * col = nullptr; // [n]
    ggml_tensor * row = nullptr; // [1, n_rows]
};

ggml_tensor * build_noise(const llm_graph_context & g, int64_t n, int64_t n_rows) {
    auto inp = std::make_unique<llm_graph_input_pg_noise>();
    inp->col = ggml_new_tensor_1d(g.ctx0, GGML_TYPE_F32, n);
    inp->row = ggml_new_tensor_2d(g.ctx0, GGML_TYPE_F32, 1, n_rows);
    ggml_set_input(inp->col);
    ggml_set_input(inp->row);
    ggml_tensor * x = ggml_mul(g.ctx0, ggml_repeat_4d(g.ctx0, inp->col, n, n_rows, 1, 1), inp->row);
    g.res->add_input(std::move(inp));
    return ggml_sin(g.ctx0, x);
}

} // namespace

ggml_tensor * llama_playground::pick_experts(const llm_graph_context & g, ggml_tensor * scores, int64_t n, int il) const {
    const auto * p = pass(il);
    if (p->experts == LLAMA_PG_RANDOM) {
        return ggml_argsort_top_k(g.ctx0, build_noise(g, scores->ne[0], scores->ne[1]), n);
    }
    if (p->experts == LLAMA_PG_OTHER && n < scores->ne[0]) {
        ggml_tensor * ids = ggml_argsort_top_k(g.ctx0, scores, n + 1);
        return ggml_view_2d(g.ctx0, ids, n, ids->ne[1], ids->nb[1], ids->nb[0]);
    }
    return ggml_argsort_top_k(g.ctx0, scores, n);
}

// the newest rows, or random ones
static ggml_tensor * build_row_scores(const llm_graph_context & g, ggml_tensor * mask, llama_pg_pick pick) {
    ggml_tensor * m = mask->type == GGML_TYPE_F32 ? mask : ggml_cast(g.ctx0, mask, GGML_TYPE_F32);
    if (pick == LLAMA_PG_OTHER) {
        // one sequence: the cells are in the order of the prompt
        return ggml_add(g.ctx0, m, ggml_arange(g.ctx0, 0.0f, (float) mask->ne[0], 1.0f));
    }
    return ggml_add(g.ctx0, m, ggml_reshape_4d(g.ctx0, build_noise(g, m->ne[0], ggml_nrows(m)), m->ne[0], m->ne[1], m->ne[2], m->ne[3]));
}

ggml_tensor * llama_playground::pick_rows(const llm_graph_context & g, ggml_tensor * score, ggml_tensor * mask, uint32_t & n_top, int unit) {
    if (!active) {
        return score;
    }
    if (const auto * ix = indexer(cur_il)) {
        if (ix->n_rows >= 0) {
            n_top = (uint32_t) (ix->n_rows == 0 ? score->ne[0] : std::clamp<int64_t>(ix->n_rows/unit, 1, score->ne[0]));
        }
        if (ix->pick != LLAMA_PG_BEST) {
            score = build_row_scores(g, mask, ix->pick);
        }
    }
    set_scores(score, n_top);
    return score;
}

void llama_playground::set_scores(ggml_tensor * score, int64_t n_top) {
    if (!active) {
        return;
    }
    auto & p = picked[cur_il];
    p.score = score;
    p.ids   = nullptr;
    p.n_top = n_top >= 0 ? n_top : p.n_top;
    picked_last = cur_il;
}

llama_playground::picked_rows & llama_playground::picked_by_pass(const llm_graph_context & g, ggml_tensor * mask, int64_t n_top) {
    if (picked.count(cur->indexer) > 0) {
        return picked[cur->indexer];
    }
    if (picked_last >= 0 && picked[picked_last].score->ne[0] == mask->ne[0]) {
        return picked[picked_last]; // the layer was moved before its indexer
    }
    // (the indexers of an encoder choose among other rows than those of the decoder)
    auto & p = picked[-1];
    if (!p.score || p.score->ne[0] != mask->ne[0]) {
        p.score = build_row_scores(g, mask, LLAMA_PG_OTHER);
        p.n_top = std::min<int64_t>(n_top, mask->ne[0]);
        p.ids   = nullptr;
    }
    return p;
}

ggml_tensor * llama_playground::rows_used(const llm_graph_context & g, ggml_tensor * top_k, ggml_tensor * mask, int64_t n_top) {
    if (!active) {
        return top_k;
    }
    if (top_k && picked.count(cur_il) > 0) {
        picked[cur_il].ids = top_k;
    }
    auto & p = picked_by_pass(g, mask, n_top);
    if (!p.ids) {
        p.ids = ggml_cont(g.ctx0, ggml_top_k(g.ctx0, p.score, p.n_top));
    }
    if (cur->n_rows > 0 && cur->n_rows < p.ids->ne[0]) {
        return ggml_cont(g.ctx0, ggml_top_k(g.ctx0, p.score, cur->n_rows));
    }
    return p.ids;
}

std::pair<ggml_tensor *, int64_t> llama_playground::scores_used(const llm_graph_context & g, ggml_tensor * mask, int64_t n_top, int unit) {
    const auto & p = picked_by_pass(g, mask, n_top);
    return { p.score, cur->n_rows > 0 ? std::clamp<int64_t>(cur->n_rows/unit, 1, p.n_top) : p.n_top };
}

//
// the KV of the repeated passes
//

ggml_tensor * llama_playground::own(int il, ggml_tensor * t) {
    if (!cur || cur->copy == 0 || il != cur_il || !t) {
        return t;
    }
    const auto it = own_kv.find({ cur->idx, t });
    if (it != own_kv.end()) {
        return it->second.t ? it->second.t : t;
    }
    if (!own_collect) {
        throw std::runtime_error("a repeated layer has no KV of its own");
    }
    own_kv[{ cur->idx, t }].base = t;
    return t;
}

// the first bytes of a KV tensor can be read, also where it has no memory yet
static void pg_readable(ggml_tensor * t, size_t size) {
    if (llama_memory_bufs::sparse_chunk(ggml_backend_buffer_get_type(t->buffer)) == 0) {
        return;
    }
    const size_t offs = (const uint8_t *) t->data - (const uint8_t *) ggml_backend_buffer_get_base(t->buffer);
    try {
        llama_memory_bufs::read_zeros(t->buffer, { offs, size });
    } catch (const std::exception &) {
        // not a sparse buffer: all of it has memory
    }
}

void llama_context::pg_own_kv(uint32_t n_cells) {
    auto & pg = llama_playground::get();
    synchronize();
    gf_res_prev_active = nullptr;
    pg.own_kv.clear();
    pg.own_bufs.clear();
    pg.own_rows = 0;
    if (!pg.active || std::none_of(pg.edits.passes.begin(), pg.edits.passes.end(), [](const auto & p) { return p.copy > 0; })) {
        return;
    }

    // a graph that is not computed tells which tensors the passes use
    pg.own_collect = true;
    try {
        graph_measure({ LLAMA_GRAPH_PART_ALL, 1, 1, 0 }, 1, ws_cells(n_cells));
    } catch (...) {
        pg.own_collect = false;
        throw;
    }
    pg.own_collect = false;
    graphs_changed();

    // a large tensor gets the rows in use only (and some more: none of the last ones is in use)
    static constexpr size_t SMALL = 64u << 20;
    pg.own_rows = ws_cells(n_cells) > 0 ? ws_cells(n_cells) + 256 : 0;
    std::map<ggml_backend_buffer_type_t, std::vector<llama_playground::own_tensor *>> by_buft;
    for (auto & [key, o] : pg.own_kv) {
        // (ne[2]: the planes of a state for the rollback, there is one sequence)
        o.whole = ggml_nbytes(o.base) <= SMALL || o.base->ne[2] > 1 || pg.own_rows == 0 || pg.own_rows >= o.base->ne[1];
        o.size  = o.whole ? ggml_nbytes(o.base) : pg.own_rows*o.base->nb[1];
        ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(o.base->buffer));
        by_buft[dev ? ggml_backend_dev_buffer_type(dev) : ggml_backend_cpu_buffer_type()].push_back(&o);
    }
    for (auto & [buft, list] : by_buft) {
        const size_t align = ggml_backend_buft_get_alignment(buft);
        size_t size = 0;
        for (const auto * o : list) {
            size += GGML_PAD(o->size, align);
        }
        ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
        if (dev && ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU) {
            device_room(dev, size + (64u << 20));
        }
        ggml_backend_buffer_ptr buf(ggml_backend_buft_alloc_buffer(buft, size));
        if (!buf) {
            throw std::runtime_error(format("no memory for the KV of the repeated layers (%.0f MiB)", size/1048576.0));
        }
        ggml_backend_buffer_clear(buf.get(), 0);
        ggml_context_ptr ctx(ggml_init({ list.size()*ggml_tensor_overhead(), nullptr, true }));
        uint8_t * base = (uint8_t *) ggml_backend_buffer_get_base(buf.get());
        for (auto * o : list) {
            // the shape of the original: the graphs do not touch the rows without memory
            o->t         = ggml_dup_tensor(ctx.get(), o->base);
            o->t->buffer = buf.get();
            o->t->data   = base;
            memcpy(o->t->nb, o->base->nb, sizeof(o->t->nb));
            ggml_format_name(o->t, "%s (own)", o->base->name);
            base += GGML_PAD(o->size, align);
        }
        LLAMA_LOG_INFO("playground: %.1f MiB for the KV of the repeated layers on %s\n", size/1048576.0, ggml_backend_buft_name(buft));
        pg.own_bufs.emplace_back(std::move(ctx), std::move(buf));
    }
}

void llama_context::pg_own_copy() {
    synchronize();
    for (auto & [key, o] : llama_playground::get().own_kv) {
        pg_readable(o.base, o.size);
        ggml_tensor src = *o.base;
        ggml_tensor dst = *o.t;
        if (!o.whole) {
            src.ne[1] = dst.ne[1] = o.size/o.base->nb[1];
        }
        ggml_backend_tensor_copy(&src, &dst);
    }
}

void llama_pg_own_copy(llama_context * ctx) {
    ctx->pg_own_copy();
}

void llama_pg_own_save(llama_context * ctx) {
    ctx->synchronize();
    for (auto & [key, o] : llama_playground::get().own_kv) {
        if (o.whole) {
            o.saved.resize(o.size);
            ggml_backend_tensor_get(o.t, o.saved.data(), 0, o.size);
        }
    }
}

void llama_pg_own_load(llama_context * ctx) {
    ctx->synchronize();
    for (auto & [key, o] : llama_playground::get().own_kv) {
        if (!o.saved.empty()) {
            ggml_backend_tensor_set(o.t, o.saved.data(), 0, o.size);
        }
    }
}

//
// the next token after every pass
//

struct llama_pg_head {
    static constexpr int N_MAX = 128; // passes computed at once, each has a probability for every token of the vocabulary

    ggml_backend_sched_ptr            sched;
    std::unique_ptr<llm_graph_result> res;
    ggml_tensor *                     inp    = nullptr;
    ggml_tensor *                     out    = nullptr;
    int                               n    = 0; // passes of the graph
    size_t                            size = 0; // of host
    std::vector<float>                rows;
    ggml_backend_buffer_ptr           host; // of the probabilities
    std::vector<float>                heap;
};

void llama_context::pg_lens(const llm_graph_result & res) {
    auto & pg = llama_playground::get();
    pg.result = {};
    if (res.t_pg_rows.empty() || !model.output) {
        return;
    }
    if (!pg_head) {
        pg_head = std::make_shared<llama_pg_head>();
    }
    auto & h = *pg_head;

    const int64_t n_embd  = model.hparams.n_embd;
    const int64_t n_vocab = model.output->ne[1];
    const int     n_pass  = res.t_pg_rows.back().first + 1;

    ggml_backend_sched_synchronize(sched.get());
    h.rows.assign(n_embd*n_pass, 0.0f);
    for (const auto & [idx, t] : res.t_pg_rows) {
        GGML_ASSERT(t->type == GGML_TYPE_F32 && t->ne[0] == n_embd);
        ggml_backend_tensor_get(t, h.rows.data() + idx*n_embd, ggml_nbytes(t) - n_embd*sizeof(float), n_embd*sizeof(float));
    }
    pg.result.experts.resize(n_pass);
    for (const auto & [idx, t] : res.t_pg_experts) {
        auto & ids = pg.result.experts[idx];
        ids.resize(ggml_nelements(t));
        ggml_backend_tensor_get(t, ids.data(), 0, ggml_nbytes(t));
    }

    const int n = std::min(n_pass, llama_pg_head::N_MAX);
    if (h.n != n) {
        h.n = 0;
        h.sched.reset(ggml_backend_sched_new(backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), 256, false, false));
        h.res.reset(new llm_graph_result(256));
        h.res->reset();

        llama_batch_allocr balloc(model.hparams.n_pos_per_embd());
        const llama_ubatch ubatch = balloc.ubatch_reserve(n, 1);
        llm_graph_params gparams = graph_params(h.res.get(), ubatch, nullptr, LLM_GRAPH_TYPE_DECODER);
        gparams.sched = h.sched.get();
        llm_graph_context g(gparams);

        h.inp = ggml_new_tensor_2d(g.ctx0, GGML_TYPE_F32, n_embd, n);
        ggml_set_input(h.inp);
        ggml_tensor * cur = h.inp;
        if (model.output_norm && pg.norm_type >= 0) {
            cur = g.build_norm(cur, model.output_norm, model.output_norm_b, (llm_norm_type) pg.norm_type, -1);
        }
        cur = g.build_lora_mm(model.output, cur);
        if (model.output_b) {
            cur = ggml_add(g.ctx0, cur, model.output_b);
        }
        if (model.hparams.f_logit_scale != 0.0f) {
            cur = ggml_scale(g.ctx0, cur, model.hparams.f_logit_scale);
        }
        h.out = ggml_soft_max(g.ctx0, cur);
        ggml_set_output(h.out);
        ggml_build_forward_expand(g.gf, h.out);

        if (!ggml_backend_sched_alloc_graph(h.sched.get(), g.gf)) {
            LLAMA_LOG_ERROR("playground: no memory for the tokens after every layer\n");
            h.sched.reset();
            return;
        }
        h.n = n;
    }
    const size_t size = ggml_nbytes(h.out)/n*n_pass;
    if (h.size != size) {
        ggml_backend_dev_t dev = ggml_backend_get_device(ggml_backend_sched_get_tensor_backend(h.sched.get(), h.out));
        ggml_backend_buffer_type_t buft = dev ? ggml_backend_dev_host_buffer_type(dev) : nullptr;
        h.host.reset(buft ? ggml_backend_buft_alloc_buffer(buft, size) : nullptr);
        h.heap.resize(h.host ? 0 : size/sizeof(float));
        h.size = size;
    }

    float * probs = h.host ? (float *) ggml_backend_buffer_get_base(h.host.get()) : h.heap.data();
    for (int i = 0; i < n_pass; i += n) {
        const int i0 = std::min(i, n_pass - n); // the last ones are full too, the graph stays the same
        ggml_backend_tensor_set(h.inp, h.rows.data() + i0*n_embd, 0, ggml_nbytes(h.inp));
        if (ggml_backend_sched_graph_compute(h.sched.get(), h.res->get_gf()) != GGML_STATUS_SUCCESS) {
            return;
        }
        ggml_backend_tensor_get(h.out, probs + i0*n_vocab, 0, ggml_nbytes(h.out));
    }

    pg.result.n_pass  = n_pass;
    pg.result.n_vocab = (int) n_vocab;
    pg.result.probs   = probs;
}

// the allocator keeps its plan for a graph with as many tensors as the one before, but edits change their order: with another
// graph in between it plans each new one. before the graph is built: that already assigns some tensors to backends
void llama_context::pg_plan_graph() {
    ggml_context_ptr ctx(ggml_init({ 2*ggml_tensor_overhead() + ggml_graph_overhead_custom(4, false), nullptr, true }));
    ggml_cgraph * gf = ggml_new_graph_custom(ctx.get(), 4, false);
    ggml_tensor * t  = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
    ggml_set_input(t);
    ggml_build_forward_expand(gf, ggml_scale(ctx.get(), t, 1.0f));
    ggml_backend_sched_reserve(sched.get(), gf);
}

void llama_context::pg_changed(bool resize) {
    synchronize();
    gf_res_prev_active = nullptr;
    if (resize) {
        graphs_changed();
    }
}

void llama_pg_set(llama_context * ctx, const llama_pg_edits * edits, bool lens, uint32_t n_cells, bool resize) {
    auto & pg = llama_playground::get();
    pg.edits  = edits ? *edits : llama_pg_edits {};
    pg.active = edits != nullptr;
    pg.lens   = lens;
    pg.end();
    ctx->pg_changed(resize);
    ctx->pg_own_kv(n_cells);
}

void llama_pg_lens_set(llama_context * ctx, bool lens) {
    llama_playground::get().lens = lens;
    ctx->pg_changed(false);
}

//
// the model as trained
//

llama_pg_model llama_pg_describe(const llama_model * model) {
    const auto & hp = model->hparams;
    llama_pg_model res;
    res.name          = model->name;
    res.arch          = model->arch_name();
    res.n_expert      = (int) hp.n_expert;
    res.n_expert_used = hp.n_expert > 0 ? (int) hp.n_expert_used_max() : 0;
    res.full          = true;

    const int n_layer = (int) hp.n_layer();
    int indexer = -1;
    switch (model->arch) {
        case LLM_ARCH_GLM_DSA:
        case LLM_ARCH_GLM_LOOP:
            {
                const auto & glm  = static_cast<const llama_model_glm_dsa &>(*model);
                const int    end  = (int) glm.loop_end;
                const int    width = end - (int) glm.loop_start;
                res.n_top_k = (int) hp.indexer_top_k;
                for (int visit = 0; visit < n_layer; ++visit) {
                    llama_pg_row r;
                    const bool second = visit >= end && visit < end + width;
                    r.visit   = visit;
                    r.layer   = visit < end || width == 0 ? visit : visit - width;
                    r.round   = width == 0 || r.layer < (int) glm.loop_start || r.layer >= end ? 0 : second ? 2 : 1;
                    r.section = r.round > 0 ? r.round : r.layer < end ? 0 : -1;
                    r.dense   = r.layer < (int) hp.n_layer_dense_lead;
                    if (second) {
                        r.indexer = res.rows[visit - width].indexer;
                    } else {
                        r.indexer = indexer = hp.is_indexer_full(r.layer) ? r.layer : indexer;
                    }
                    res.rows.push_back(r);
                }
            } break;
        case LLM_ARCH_DEEPSEEK41:
            {
                res.n_top_k       = (int) hp.indexer_top_k;
                res.n_streams     = (int) hp.dsv4_hc_mult;
                res.block_indexer = hp.dsv41_cand_src;
                res.n_blocks      = (int) hp.dsv41_cand_topk_blocks;
                for (int il = 0; il < n_layer; ++il) {
                    llama_pg_row r;
                    r.visit   = r.layer = il;
                    r.section = hp.dsv41_ced_dec_layer >= 0 && il >= hp.dsv41_ced_dec_layer ? 1 : 0;
                    r.window  = hp.dsv4_compress_ratios[il] == 0;
                    r.indexer = hp.dsv41_topk_src[il];
                    r.kv      = hp.dsv41_kv_src[il];
                    r.engram  = hp.ple_n_heads > 0 && hp.is_ple(il);
                    res.rows.push_back(r);
                }
            } break;
        case LLM_ARCH_GLM5_NEXT:
            {
                res.n_top_k   = (int) hp.indexer_top_k;
                res.n_streams = (int) hp.dsv4_hc_mult;
                for (int il = 0; il < n_layer; ++il) {
                    llama_pg_row r;
                    r.visit   = r.layer = il;
                    r.dense   = il < (int) hp.n_layer_dense_lead;
                    r.linear  = hp.is_recr(il);
                    if (!r.linear) {
                        r.indexer = indexer = hp.is_indexer_full(il) ? il : indexer;
                    }
                    res.rows.push_back(r);
                }
            } break;
        default:
            {
                res.full = false;
                for (int il = 0; il < n_layer; ++il) {
                    llama_pg_row r;
                    r.visit = r.layer = il;
                    r.dense = hp.n_expert == 0 || il < (int) hp.n_layer_dense_lead || !model->layers[il].ffn_gate_inp;
                    res.rows.push_back(r);
                }
            } break;
    }
    return res;
}
