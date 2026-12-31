// what a batch of a llama_context runs on: the compute buffers (the workspace), the KV cells and the GPU expert tier share the
// device memory. see the part of llama-context.h of the same name
//
// a model takes part with what its memory says about itself (llama_memory_i): get_graph_parts(), pads_prompts(),
// seq_replay_max(), split_caps(), get_seq_cells_end(). nothing here depends on the model otherwise

#include "llama-context.h"

#include "llama-batch.h"
#include "llama-ext.h"
#include "llama-impl.h"
#include "llama-model.h"
#include "llama-weight-ring.h"

#include <algorithm>
#include <cinttypes>
#include <cstring>
#include <stdexcept>

// the cells of a prompt workspace: in steps, so that the sizes measured for one pass serve the next ones
static constexpr uint32_t WS_CELLS = 4096;
// the rows of a prompt ubatch that is not all of what is left
static constexpr uint32_t WS_ROWS  = 256;
// the cells that a sequence maps
static constexpr uint32_t KV_CELLS = 256;

// (GGML_PAD is for powers of 2)
static uint64_t pad_to(uint64_t x, uint64_t n) {
    return (x + n - 1)/n*n;
}

static bool is_gpu(ggml_backend_t backend) {
    const auto type = ggml_backend_dev_type(ggml_backend_get_device(backend));
    return type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU;
}

// a procedure of the CUDA backend, nullptr for the other backends
template <typename T>
static T cuda_proc(ggml_backend_t backend, const char * name) {
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
    return reg ? (T) ggml_backend_reg_get_proc_address(reg, name) : nullptr;
}

// what the scratch pool of a CUDA backend holds
static size_t cuda_pool_held(ggml_backend_t backend) {
    const auto pool_size = cuda_proc<ggml_backend_cuda_pool_size_t>(backend, "ggml_backend_cuda_pool_size");
    return pool_size ? pool_size(backend) : 0;
}

// what can be allocated: the driver counts the last 2 to 3 MiB as free (RTX 3060 and 4060 Ti) but does not hand them out
static size_t device_free(ggml_backend_dev_t dev) {
    constexpr size_t REFUSED = 4*1024*1024;
    size_t free = 0, total = 0;
    ggml_backend_dev_memory(dev, &free, &total);
    return free - std::min(free, REFUSED);
}

//
// the pass
//

bool llama_context::has_streams() const {
    return memory && cparams.n_seq_max > 1 && memory->seq_stream(0) >= 0;
}

llama_context::prompt_pass llama_context::pass_make(const llama_prompt_pass & in) const {
    prompt_pass p;
    p.media = in.media;
    p.tail  = in.tail;
    p.ring  = in.ring && ring_offered();
    p.cells.assign(cparams.n_seq_max, 0);
    const bool streams = has_streams();
    if (streams) {
        for (uint32_t s = 0; s < cparams.n_seq_max; ++s) {
            p.cells[s] = memory->get_seq_cells_end((llama_seq_id) s);
        }
    }
    uint32_t n = 0;
    prompt_pass::seq all;
    for (int32_t i = 0; i < in.n_seqs; ++i) {
        llama_prompt_pass_seq q = in.seqs[i];
        if (q.seq_id < 0 || (uint32_t) q.seq_id >= cparams.n_seq_max) {
            continue;
        }
        // (cells that were freed in between count until the ones after them are free)
        q.n_cells = std::max(q.n_cells, streams ? p.cells[q.seq_id] : 0);
        all.cells += q.n_cells;
        p.cells[q.seq_id] = streams ? q.n_cells : 0;
        if (q.n_left == 0) {
            continue;
        }
        n++;
        p.n_longest = std::max(p.n_longest, q.n_left);
        all.replay += q.n_replay;
        all.left   += q.n_left;
        if (streams) {
            p.seqs.push_back({ q.seq_id, q.n_cells, q.n_replay, q.n_left });
        }
    }
    if (!streams && n > 0) {
        // the sequences share the cells, those of others lie between them
        all.cells = std::max(all.cells, memory->get_cells_end());
        p.seqs.push_back(all);
    }
    // without workspace switching the prompts run in the workspace of all sequences
    p.n_seqs = sched_decode_workspace > 0 ? std::max(1u, n) : cparams.n_seq_max;
    return p;
}

llama_context::prompt_pass llama_context::pass_of_batch(bool media) const {
    const auto & b = balloc->get_batch();
    std::vector<llama_prompt_pass_seq> rows(cparams.n_seq_max);
    std::vector<llama_pos> replay(cparams.n_seq_max);
    for (uint32_t s = 0; s < cparams.n_seq_max; ++s) {
        rows[s]   = { (llama_seq_id) s, 0, 0, 0 };
        replay[s] = memory->seq_replay_max((llama_seq_id) s);
    }
    for (int32_t i = 0; i < b.n_tokens; ++i) {
        for (int32_t j = 0; j < b.n_seq_id[i]; ++j) {
            const llama_seq_id s = b.seq_id[i][j];
            if (s >= 0 && (uint32_t) s < cparams.n_seq_max) {
                rows[s].n_left++;
                rows[s].n_replay += b.pos[i] <= replay[s];
            }
        }
    }
    std::vector<llama_prompt_pass_seq> seqs;
    for (auto & r : rows) {
        if (r.n_left > 0) {
            // (a memory that does not count its cells: its positions)
            r.n_cells = has_streams() || cparams.n_seq_max == 1 ?
                std::max(memory->get_seq_cells_end(r.seq_id), (uint32_t) (memory->seq_pos_max(r.seq_id) + 1)) : 0;
            seqs.push_back(r);
        }
    }
    // (llama_ubatch_prepare decided about the memory of the weights)
    prompt_pass p = pass_make({ seqs.data(), (int32_t) seqs.size(), media, false, ws_cur.ring });
    if (!has_streams() && !p.seqs.empty()) {
        // a token of several sequences is one row
        p.seqs[0].left = (uint32_t) b.n_tokens;
        if (p.seqs[0].cells == 0) {
            for (uint32_t s = 0; s < cparams.n_seq_max; ++s) {
                p.seqs[0].cells += (uint32_t) (memory->seq_pos_max((llama_seq_id) s) + 1);
            }
        }
    }
    return p;
}

uint32_t llama_context::pass_left(const prompt_pass & p) const {
    uint32_t most = 0;
    for (const auto & s : p.seqs) {
        most = std::max(most, s.left);
    }
    return most*(uint32_t) p.seqs.size();
}

uint32_t llama_context::pass_ends(const prompt_pass & p, uint64_t n_rows, uint64_t n_ubatch, std::vector<uint32_t> & caps) const {
    const auto mapped = [&](uint64_t n) {
        return (uint32_t) std::min<uint64_t>(cparams.n_ctx_seq, pad_to(n, KV_CELLS));
    };
    caps.resize(cparams.n_seq_max);
    for (uint32_t s = 0; s < cparams.n_seq_max; ++s) {
        caps[s] = mapped(p.cells[s]);
    }
    const uint64_t n   = std::max<size_t>(1, p.seqs.size());
    const uint64_t per = (n_rows + n - 1)/n;
    // the padding of the last ubatch of a prompt takes cells of its own
    const uint64_t pad = n > 1 && memory->pads_prompts() ? (n_ubatch + n - 1)/n : 0;
    uint64_t res = 0;
    for (const auto & s : p.seqs) {
        uint64_t end = s.cells;
        uint64_t cap = s.cells;
        if (!p.tail) {
            const uint64_t own = std::min<uint64_t>(per, s.left);
            const uint64_t all = std::min<uint64_t>(per, s.left + pad);
            end += own > s.replay ? own - s.replay : 0;
            cap += all > s.replay ? all - s.replay : 0;
        }
        caps[s.id] = mapped(cap);
        res = std::max(res, end);
    }
    return (uint32_t) std::min<uint64_t>(cparams.n_ctx_seq, res);
}

bool llama_context::pass_small(const prompt_pass & p, uint32_t n_rows) const {
    if (sched_decode_workspace == 0 || cparams.training || (moe_stream && moe_stream->prefill_forced())) {
        return false;
    }
    for (const auto & s : p.seqs) {
        if (s.replay > 0) {
            return false;
        }
    }
    return (n_rows <= sched_decode_workspace*p.n_seqs && std::min(n_rows, p.n_longest) <= sched_decode_workspace) ||
        short_batch(n_rows, p.media);
}

uint32_t llama_context::rs_rows_min(uint32_t n_seqs) const {
    // the last n_rs_seq + 1 tokens of a sequence
    return cparams.n_rs_seq > 0 ? (cparams.n_rs_seq + 2)*(has_streams() ? n_seqs : 1) : 1;
}

uint32_t llama_context::pass_rows_min(const prompt_pass & p, uint32_t n_rows) const {
    uint32_t n = p.n_seqs;
    if (!p.tail) {
        n = std::max(n, rs_rows_min(p.n_seqs));
        if (!cparams.causal_attn) {
            n = std::max(n, n_rows);
        }
        if (p.media) {
            n = std::max(n, std::min(n_rows, ubatch_min_embd));
        }
    }
    return (uint32_t) pad_to(n, p.n_seqs);
}

//
// the memory
//

llama_context::ws_graph llama_context::pass_graph(llama_graph_part part, uint32_t n_seqs, uint32_t n_rows) const {
    switch (part) {
        case LLAMA_GRAPH_PART_PASS: return { part, n_rows, 1, 0 };
        case LLAMA_GRAPH_PART_TAIL: return { part, n_rows, n_seqs, 0 };
        default:                    return { part, n_rows, std::min(n_rows, cparams.n_outputs_max), 0 };
    }
}

// a workspace that runs whole ubatches: those of n_rows, and the smaller ones that can need more memory
std::vector<llama_context::ws_graph> llama_context::whole_graphs(uint32_t n_seqs, uint32_t n_rows, bool small) const {
    const llama_graph_parts parts = memory ? memory->get_graph_parts(cparams) : llama_graph_parts {};
    const uint32_t n_all   = parts.n_all_max > 0 ? std::min(n_rows, parts.n_all_max) : n_rows;
    const uint32_t n_short = parts.n_short*n_seqs;
    const uint32_t n_tail  = std::max(n_seqs, std::min(n_all, parts.n_tail_max*n_seqs)/n_seqs*n_seqs);

    std::vector<ws_graph> res = { pass_graph(LLAMA_GRAPH_PART_ALL, n_seqs, n_all) };
    if (parts.n_tail_max > 0 && !cparams.training) {
        res.push_back(pass_graph(LLAMA_GRAPH_PART_TAIL, n_seqs, n_tail));
    }
    if (small && parts.n_short > 0 && n_all > n_short) {
        res.push_back(pass_graph(LLAMA_GRAPH_PART_ALL, n_seqs, n_short));
        if (parts.split) {
            res.push_back(pass_graph(LLAMA_GRAPH_PART_PASS, n_seqs, n_short));
        }
        if (parts.n_tail_max > 0 && n_tail > n_short) {
            res.push_back(pass_graph(LLAMA_GRAPH_PART_TAIL, n_seqs, n_short));
        }
    }
    for (auto & g : res) {
        g.hot_cpu_max = small && moe_hot ? (int64_t) sched_decode_workspace*cparams.n_seq_max : 0;
    }
    return res;
}

std::vector<llama_context::ws_graph> llama_context::ws_graphs(const prompt_ws & ws, bool small) const {
    if (small || ws.n_rows_tail == 0) {
        return whole_graphs(ws.n_seqs, ws.n_rows, small);
    }
    std::vector<ws_graph> res = {
        pass_graph(LLAMA_GRAPH_PART_PASS, ws.n_seqs, ws.n_rows),
        pass_graph(LLAMA_GRAPH_PART_TAIL, ws.n_seqs, ws.n_rows_tail),
    };
    if (ws.n_rows_all > ws.n_seqs) {
        res.push_back(pass_graph(LLAMA_GRAPH_PART_ALL, ws.n_seqs, ws.n_rows_all));
    }
    return res;
}

uint32_t llama_context::ws_cells(uint64_t n_cells) const {
    const uint64_t res = pad_to(std::max<uint64_t>(1, n_cells), WS_CELLS);
    return res >= cparams.n_ctx_seq ? 0 : (uint32_t) res;
}

// the matrix multiplications of a GPU take copies of their rows from the scratch pool of the backend, outside of the compute
// buffers. the pool keeps its largest size, only the growth beyond it needs free memory
void llama_context::graph_scratch(ggml_cgraph * gf, std::vector<size_t> & scratch) const {
    std::vector<ggml_backend_cuda_op_scratch_t> op_scratch;
    for (auto * backend : backend_ptrs) {
        op_scratch.push_back(cuda_proc<ggml_backend_cuda_op_scratch_t>(backend, "ggml_backend_cuda_op_scratch"));
    }
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        ggml_tensor * node = ggml_graph_node(gf, i);
        if (node->op != GGML_OP_MUL_MAT && node->op != GGML_OP_MUL_MAT_ID && node->op != GGML_OP_MUL_MAT_FP8_BLOCK) {
            continue;
        }
        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched.get(), node);
        for (size_t b = 0; b < backend_ptrs.size(); ++b) {
            if (backend_ptrs[b] == backend && op_scratch[b]) {
                scratch[b] = std::max(scratch[b], op_scratch[b](backend, node));
            }
        }
    }
}

llama_context::ws_graph_bytes llama_context::graph_measure(const ws_graph & g, uint32_t n_seqs, uint32_t n_cells) {
    synchronize();
    if (!sched) {
        sched_new({ graph_max_nodes(), cparams.pipeline_parallel, cparams.op_offload });
    }
    struct cpu_limit {
        llama_moe_stream * stream;
        const int64_t prev = stream ? stream->get_hot_cpu_max() : 0;
        cpu_limit(llama_moe_stream * stream, int64_t n) : stream(stream) { if (stream) { stream->set_hot_cpu_max(n); } }
        ~cpu_limit() { if (stream) { stream->set_hot_cpu_max(prev); } }
    } limit(moe_stream.get(), g.hot_cpu_max);
    llama_memory_reserve_scope         cells(n_cells);
    llama_memory_reserve_streams_scope streams(n_seqs < cparams.n_seq_max ? n_seqs : 0);
    const auto mctx = memory->init_full_part(g.part);
    if (!mctx) {
        throw std::runtime_error("failed to initialize the memory context of a workspace");
    }
    ws_graph_bytes res;
    res.bufs.assign(backend_ptrs.size(), 0);
    res.scratch.assign(backend_ptrs.size(), 0);
    graph_scratch(graph_reserve(g.n_rows, n_seqs, g.n_outputs, mctx.get(), true, res.bufs.data()), res.scratch);
    return res;
}

const llama_context::ws_graph_bytes & llama_context::graph_bytes(const ws_graph & g, uint32_t n_seqs, uint32_t n_cells) {
    const auto key = std::make_tuple((int) g.part, n_seqs, n_cells, g.n_rows, g.n_outputs, g.hot_cpu_max);
    const auto it  = graph_sizes.find(key);
    if (it != graph_sizes.end()) {
        return it->second;
    }
    struct no_tier {
        llama_context & ctx;
        const bool graph   = ctx.moe_hot_graph;
        const bool measure = ctx.moe_hot_measure;
        no_tier(llama_context & ctx) : ctx(ctx) { ctx.moe_hot_graph = false; ctx.moe_hot_measure = true; }
        ~no_tier() { ctx.moe_hot_graph = graph; ctx.moe_hot_measure = measure; }
    } scope(*this);
    return graph_sizes.emplace(key, graph_measure(g, n_seqs, n_cells)).first->second;
}

void llama_context::ws_need(const std::vector<ws_graph> & graphs, uint32_t n_seqs, uint32_t n_cells, std::vector<int64_t> & need) {
    need.assign(backend_ptrs.size(), 0);
    const auto & pool = device_memory_get().pool;
    for (const auto & g : graphs) {
        const ws_graph_bytes & b = graph_bytes(g, n_seqs, n_cells);
        for (size_t i = 0; i < need.size(); ++i) {
            need[i] = std::max(need[i], (int64_t) (b.bufs[i] + (b.scratch[i] > pool[i] ? b.scratch[i] - pool[i] : 0)));
        }
    }
}

void llama_context::graphs_changed() {
    pass_sizes.clear();
    graph_sizes.clear();
    sched_need_reserve = true;
}

void llama_context::graph_parts_change(const std::function<void()> & change) {
    const auto parts = [&]() { return memory ? memory->get_graph_parts(cparams) : llama_graph_parts {}; };
    const llama_graph_parts prev = parts();
    change();
    const llama_graph_parts next = parts();
    if (prev.split != next.split || prev.n_all_max != next.n_all_max || prev.n_tail_max != next.n_tail_max) {
        graphs_changed();
    }
}

const llama_context::device_memory & llama_context::device_memory_get() {
    if (dev_mem) {
        return *dev_mem;
    }
    dev_mem = std::make_unique<device_memory>();
    dev_mem->avail.assign(backend_ptrs.size(), INT64_MAX);
    dev_mem->tier .assign(backend_ptrs.size(), 0);
    dev_mem->pool .assign(backend_ptrs.size(), 0);
    const llama_memory_bytes kv = llama_memory_mapped_bytes(kv_split({}));
    // the own tier counts also when a prompt releases it as a whole, a kv follower takes from the one of its lead
    llama_context * hc = moe_hot ? this : hot_ctx();
    for (size_t i = 0; i < backend_ptrs.size(); ++i) {
        dev_mem->pool[i] = cuda_pool_held(backend_ptrs[i]);
        if (!is_gpu(backend_ptrs[i])) {
            continue;
        }
        ggml_backend_dev_t dev = ggml_backend_get_device(backend_ptrs[i]);
        const auto it_kv  = kv.find(ggml_backend_dev_buffer_type(dev));
        const auto it_res = ubatch_dev_reserve.find(dev);
        dev_mem->avail[i] = (int64_t) device_free(dev) - (int64_t) (model.weight_ring() ? model.weight_ring()->missing(dev) : 0) +
            (int64_t) (sched ? ggml_backend_sched_get_buffer_size(sched.get(), backend_ptrs[i]) : 0) +
            (int64_t) (it_kv != kv.end() ? it_kv->second : 0) -
            (int64_t) ubatch_margin - (int64_t) (it_res != ubatch_dev_reserve.end() ? it_res->second : 0);
        dev_mem->tier[i] = hc ? (int64_t) hc->moe_hot->device_bytes(dev) : 0;
    }
    for (auto * f : kv_followers) {
        f->dev_mem.reset();
        std::vector<size_t> held;
        for (auto * backend : f->backend_ptrs) {
            held.push_back(f->sched ? ggml_backend_sched_get_buffer_size(f->sched.get(), backend) : 0);
        }
        dev_mem->followers.push_back(std::move(held));
    }
    return *dev_mem;
}

std::vector<int64_t> llama_context::ws_budget(const std::vector<uint32_t> & caps, bool with_tier, bool ring) {
    const device_memory & mem = device_memory_get();
    std::vector<int64_t> res = mem.avail;
    const llama_memory_bytes kv = llama_memory_caps_bytes(kv_split(caps));
    for (size_t i = 0; i < res.size(); ++i) {
        if (res[i] == INT64_MAX) {
            continue;
        }
        const auto it = kv.find(ggml_backend_dev_buffer_type(ggml_backend_get_device(backend_ptrs[i])));
        res[i] -= it != kv.end() ? (int64_t) it->second : 0;
        res[i] += with_tier ? mem.tier[i] : 0;
        res[i] += ring ? (int64_t) model.weight_ring()->gain(ggml_backend_get_device(backend_ptrs[i])) : 0;
        if (ahead_query > 0 && ggml_backend_get_device(backend_ptrs[i]) == moe_stream->ahead_dev()) {
            // (a pass planned right up to the limit would miss it for a few MiB)
            res[i] -= (int64_t) moe_stream->ahead_size(ahead_query, cparams.n_batch) + 128*1024*1024;
        }
    }
    // the graphs of the followers attend to the same cells: what their workspaces grow by
    std::vector<int64_t> need;
    for (size_t f = 0; f < kv_followers.size(); ++f) {
        kv_followers[f]->follower_need(*std::max_element(caps.begin(), caps.end()), need);
        for (size_t j = 0; j < need.size(); ++j) {
            const int64_t grows = need[j] - (int64_t) mem.followers[f][j];
            for (size_t i = 0; grows > 0 && i < res.size(); ++i) {
                if (res[i] != INT64_MAX && ggml_backend_get_device(backend_ptrs[i]) == ggml_backend_get_device(kv_followers[f]->backend_ptrs[j])) {
                    res[i] -= grows;
                }
            }
        }
    }
    return res;
}

void llama_context::follower_need(uint32_t n_cells, std::vector<int64_t> & need) {
    const uint64_t cells  = pad_to(n_cells, std::max(KV_CELLS, kv_lead->kv_grow_step));
    const uint32_t n_seqs = sched_decode_workspace > 0 ? std::max(1u, ws_cur.n_seqs) : cparams.n_seq_max;
    ws_need({ pass_graph(LLAMA_GRAPH_PART_ALL, n_seqs, std::min(cparams.n_ctx, cparams.n_ubatch)) }, n_seqs,
            cells >= cparams.n_ctx_seq ? 0 : (uint32_t) cells, need);
}

static bool all_fit(const std::vector<int64_t> & need, const std::vector<int64_t> & budget) {
    for (size_t i = 0; i < need.size(); ++i) {
        if (need[i] > budget[i]) {
            return false;
        }
    }
    return true;
}

bool llama_context::pass_fits(const prompt_pass & p, uint32_t n_rows, uint32_t n_batch) {
    std::vector<uint32_t> caps;
    std::vector<int64_t>  need;
    const uint32_t n_cells = pass_ends(p, std::max(n_rows, n_batch), n_rows, caps);
    if (pass_small(p, n_rows)) {
        // with the memory of the whole tier: without it the batch runs all the same
        const uint32_t step  = std::max(KV_CELLS, kv_grow_step);
        const uint64_t cells = kv_grow_step > 0 ? pad_to(*std::max_element(caps.begin(), caps.end()), step) : cparams.n_ctx_seq;
        const uint32_t rows  = std::max<uint32_t>(small_tokens(p.n_seqs), (uint32_t) pad_to(GGML_PAD(n_rows, 64u), p.n_seqs));
        ws_need(whole_graphs(p.n_seqs, rows, true), p.n_seqs, cells >= cparams.n_ctx_seq ? 0 : (uint32_t) cells, need);
    } else {
        uint32_t end = n_cells;
        for (const auto & s : p.seqs) {
            end = std::max(end, s.cells + (p.tail || s.left < s.replay ? 0 : s.left - s.replay));
        }
        if (p.ring) {
            // the generation after it has the weights and the same cells
            ws_need(whole_graphs(p.n_seqs, small_tokens(p.n_seqs), true), p.n_seqs, ws_cells(n_cells), need);
            if (!all_fit(need, ws_budget(caps, true))) {
                return false;
            }
        }
        return pass_graphs_fit(p, n_rows, n_cells, std::min(cparams.n_ctx_seq, end), ws_budget(caps, true, p.ring));
    }
    return all_fit(need, ws_budget(caps, true));
}

bool llama_context::pass_graphs_fit(const prompt_pass & p, uint32_t n_rows, uint32_t n_cells, uint32_t n_cells_max, const std::vector<int64_t> & budget) {
    const llama_graph_parts parts = memory->get_graph_parts(cparams);
    const auto & pool  = device_memory_get().pool;
    auto &       known = pass_sizes[{ p.n_seqs, p.tail }];
    const auto fits = [&](const pass_graph_bytes & m) {
        for (const ws_graph_bytes * b : m.graphs) {
            for (size_t i = 0; i < budget.size(); ++i) {
                if ((int64_t) (b->bufs[i] + (b->scratch[i] > pool[i] ? b->scratch[i] - pool[i] : 0)) > budget[i]) {
                    return false;
                }
            }
        }
        return true;
    };
    // 1: they fit, 0: they do not, -1: not known
    const auto lookup = [&](uint32_t rows, uint32_t cells) {
        for (const auto & m : known) {
            const bool more = m.n_rows >= rows && m.n_cells >= cells;
            const bool less = m.n_rows <= rows && m.n_cells <= cells;
            const bool ok   = (more || less) && fits(m);
            if (more && ok) {
                return 1;
            }
            if (less && !ok) {
                return 0;
            }
        }
        return -1;
    };
    const auto check = [&](uint32_t rows, uint32_t cells) {
        const int res = lookup(rows, cells);
        if (res >= 0) {
            return res > 0;
        }
        if (ahead_query > 0) {
            // what is left for the uploads ahead only decides how fast a pass is: between two sizes that were measured the graphs grow with
            // the rows, near enough for it
            const pass_graph_bytes * lo = nullptr;
            const pass_graph_bytes * hi = nullptr;
            const auto dist = [&](const pass_graph_bytes * m) { return std::llabs((int64_t) m->n_rows - (int64_t) rows); };
            for (const auto & m : known) {
                lo = !lo || dist(&m) < dist(lo) ? &m : lo;
            }
            for (const auto & m : known) {
                if (4*std::llabs((int64_t) m.n_rows - (int64_t) lo->n_rows) >= lo->n_rows && (!hi || dist(&m) < dist(hi))) {
                    hi = &m;
                }
            }
            if (hi) {
                const auto bytes = [&](const pass_graph_bytes & m, size_t i) {
                    size_t most = 0;
                    for (const ws_graph_bytes * b : m.graphs) {
                        most = std::max(most, b->bufs[i] + (b->scratch[i] > pool[i] ? b->scratch[i] - pool[i] : 0));
                    }
                    return (double) most;
                };
                const double at = ((double) rows - (double) lo->n_rows)/((double) hi->n_rows - (double) lo->n_rows);
                for (size_t i = 0; i < budget.size(); ++i) {
                    if (bytes(*lo, i) + at*(bytes(*hi, i) - bytes(*lo, i)) > (double) budget[i]) {
                        return false;
                    }
                }
                return true;
            }
        }
        pass_graph_bytes m = { rows, cells, {} };
        for (const auto & g : p.tail || parts.split ? std::vector<ws_graph> { pass_graph(p.tail ? LLAMA_GRAPH_PART_TAIL : LLAMA_GRAPH_PART_PASS, p.n_seqs, rows) } :
                whole_graphs(p.n_seqs, rows, false)) {
            m.graphs.push_back(&graph_bytes(g, p.n_seqs, cells >= cparams.n_ctx_seq ? 0 : cells));
        }
        known.push_back(std::move(m));
        return fits(known.back());
    };
    // in steps of the cells and the rows. mostly it all fits: asked once for the end of the prompts, that is the answer for all of
    // their passes
    const auto step = [&](uint32_t n) { const uint32_t res = ws_cells(n); return res > 0 ? res : cparams.n_ctx_seq; };
    const uint32_t cells = step(n_cells);
    const uint32_t end   = step(n_cells_max);
    const uint32_t most  = (p.tail ? parts.n_tail_max : n_ubatch_max()/p.n_seqs)*p.n_seqs;
    const uint32_t rows  = std::max(n_rows, std::min(most, (uint32_t) pad_to(n_rows, pad_to(WS_ROWS, p.n_seqs))));
    const bool asked = std::any_of(known.begin(), known.end(), [&](const auto & m) { return m.n_cells >= end; });
    if (end > cells && (asked ? lookup(rows, end) > 0 : check(rows, end))) {
        return true;
    }
    return check(rows, cells) || (rows > n_rows && check(n_rows, cells));
}

// the largest number for which fits() is true: n_max, else a multiple of step, else (below step) one of unit. 0: none. near: a
// number that is probably close to it (0: not known)
template <typename F>
static uint32_t most_rows(uint32_t n_max, uint32_t step, uint32_t unit, uint32_t near, const F & fits) {
    if (n_max == 0 || fits(n_max)) {
        return n_max;
    }
    uint32_t end = n_max;
    for (const uint32_t n : { step, unit }) {
        // lo fits, hi + 1 does not
        uint32_t lo = 0;
        uint32_t hi = (end - 1)/n;
        if (const uint32_t at = std::min(near/n, hi); at > 0) {
            // from near in growing steps, until it is between them
            const bool up = fits(at*n);
            (up ? lo : hi) = up ? at : at - 1;
            for (uint32_t d = 1; lo < hi; d *= 2) {
                const uint32_t next = up ? std::min(hi, lo + d) : hi > d ? hi - d + 1 : 1;
                const bool     fit  = fits(next*n);
                (fit ? lo : hi) = fit ? next : next - 1;
                if (fit != up) {
                    break;
                }
            }
        }
        while (lo < hi) {
            const uint32_t mid = lo + (hi - lo + 1)/2;
            if (fits(mid*n)) {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        if (lo > 0) {
            return lo*n;
        }
        end = std::min(end, step);
    }
    return 0;
}

uint32_t llama_context::pass_rows(const prompt_pass & p, uint32_t n_max, uint32_t n_batch) {
    const llama_graph_parts parts = memory->get_graph_parts(cparams);
    if (p.tail) {
        n_max = (uint32_t) std::min<uint64_t>(n_max, (uint64_t) parts.n_tail_max*p.n_seqs);
    } else {
        n_max = std::min(n_max, std::min(n_ubatch_max(), cparams.n_ctx));
        if (!parts.split && parts.n_all_max > 0) {
            n_max = std::min(n_max, parts.n_all_max);
        }
    }
    // (rows that are no multiple of the sequences: the ubatch is padded to one)
    n_max = std::max(p.n_seqs, n_max/p.n_seqs*p.n_seqs);
    if (!ubatch_auto) {
        return n_max;
    }
    uint32_t & near = rows_near[{ p.n_seqs, 4*ahead_query + 2*p.ring + p.tail }];
    const uint32_t res = most_rows(n_max, (uint32_t) pad_to(WS_ROWS, p.n_seqs), p.n_seqs, near, [&](uint32_t n) { return pass_fits(p, n, n_batch); });
    if (res < n_max) {
        near = res;
    }
    return res;
}

//
// the memory of the weights
//

bool llama_context::ring_offered() const {
    const auto * ring = model.weight_ring();
    return ring && ring->planned() && ubatch_auto && sched_decode_workspace > 0 && moe_stream && !cparams.cb_eval;
}

void llama_context::ring_set(bool on) {
    auto * ring = model.weight_ring();
    if (on) {
        ring_own = true;
        ring->start();
    } else if (ring_own) {
        // the prompt mapped its cells while the weights were out: the tier, which kept its size then, makes room for both
        for (auto * backend : backend_ptrs) {
            ggml_backend_dev_t dev = ggml_backend_get_device(backend);
            const size_t missing = ring->missing(dev);
            const size_t free    = missing > 0 ? device_free(dev) : 0;
            if (moe_hot && missing > free && moe_hot->shrink(dev, missing - free) < missing - free) {
                moe_hot_give_up("the weights need their memory again");
            }
        }
        if (!ring->stop()) {
            throw std::runtime_error("the weights are not back on the GPUs");
        }
        ring_own = false;
    }
}

size_t llama_context::dev_free(ggml_backend_dev_t dev) const {
    const size_t free = device_free(dev);
    return free - std::min(free, model.weight_ring() ? model.weight_ring()->missing(dev) : 0);
}

//
// the prompt workspace
//

llama_context::prompt_ws llama_context::ws_startup() const {
    prompt_ws ws;
    ws.n_seqs  = sched_decode_workspace > 0 ? 1 : cparams.n_seq_max;
    ws.n_rows  = std::min(cparams.n_ctx, ubatch_auto ? std::min(ubatch_max, 512u) : cparams.n_ubatch);
    ws.n_cells = ubatch_auto ? ws_cells(1) : 0;
    return ws;
}

uint32_t llama_context::ws_rows_tail(const prompt_ws & ws, const std::vector<uint32_t> & caps) {
    const llama_graph_parts parts = memory->get_graph_parts(cparams);
    const uint64_t n_max = std::min<uint64_t>((uint64_t) parts.n_tail_max*ws.n_seqs, ws.n_rows + (uint64_t) parts.n_tail_due*ws.n_seqs);
    const std::vector<int64_t> budget = ws_budget(caps, true, ws.ring);
    return std::max(ws.n_seqs, most_rows((uint32_t) (n_max/ws.n_seqs*ws.n_seqs), (uint32_t) pad_to(WS_ROWS, ws.n_seqs), ws.n_seqs, 0, [&](uint32_t n) {
        std::vector<int64_t> need;
        ws_need({ pass_graph(LLAMA_GRAPH_PART_TAIL, ws.n_seqs, n) }, ws.n_seqs, ws.n_cells, need);
        return all_fit(need, budget);
    }));
}

uint32_t llama_context::ws_rows_all(const prompt_ws & ws) {
    const uint32_t n_max = std::max(ws.n_seqs, std::min(ubatch_max, ws.n_rows_tail)/ws.n_seqs*ws.n_seqs);
    const auto pass = graph_bytes(pass_graph(LLAMA_GRAPH_PART_PASS, ws.n_seqs, ws.n_rows),      ws.n_seqs, ws.n_cells).bufs;
    const auto tail = graph_bytes(pass_graph(LLAMA_GRAPH_PART_TAIL, ws.n_seqs, ws.n_rows_tail), ws.n_seqs, ws.n_cells).bufs;
    const uint32_t n = most_rows(n_max, (uint32_t) pad_to(WS_ROWS, ws.n_seqs), ws.n_seqs, 0, [&](uint32_t n) {
        // with one output, as the two parts: the logits of a batch that wants them all are memory of their own, beside the
        // workspace on the output device
        ws_graph g = pass_graph(LLAMA_GRAPH_PART_ALL, ws.n_seqs, n);
        g.n_outputs = 1;
        const auto & all = graph_bytes(g, ws.n_seqs, ws.n_cells).bufs;
        for (size_t i = 0; i < all.size(); ++i) {
            if (is_gpu(backend_ptrs[i]) && all[i] > std::max(pass[i], tail[i])) {
                return false;
            }
        }
        return true;
    });
    return std::max({ ws.n_seqs, n, std::min(n_max, (uint32_t) pad_to(rs_rows_min(ws.n_seqs), ws.n_seqs)) });
}

bool llama_context::ws_uploads_ahead(uint32_t n_rows) const {
    return moe_stream && moe_stream->ahead_size(1, 0) > 0 && n_rows > cpu_batch_max();
}

llama_context::prompt_ws llama_context::pass_workspace(const prompt_pass & p, uint32_t n_rows, uint32_t n_ws) {
    const llama_graph_parts parts = memory->get_graph_parts(cparams);
    const uint32_t left  = std::max(n_rows, pass_left(p));
    const uint32_t n_min = pass_rows_min(p, n_rows);

    prompt_ws ws;
    ws.n_seqs     = p.n_seqs;
    ws.n_rows_min = n_min;
    ws.ring       = p.ring;
    for (const auto & s : p.seqs) {
        ws.from = std::max(ws.from, s.cells);
        ws.end  = std::max(ws.end, s.cells + (s.left > s.replay ? s.left - s.replay : 0));
    }
    // (without workspace switching the generation runs in it too, and the next prompts)
    ws.n_rows = p.tail ? p.n_seqs : pass_rows(p, sched_decode_workspace == 0 ? ubatch_max : std::max(n_ws > 0 ? n_ws : left, n_min), n_rows);
    if (ws.n_rows < n_min) {
        LLAMA_LOG_WARN("%s: ubatch_auto: not even a ubatch of %u rows fits in the free device memory, trying it anyway\n", __func__, n_min);
        ws.n_rows = n_min;
    }
    // the rows of the prompts that this workspace runs: at least those of the batch
    uint32_t n_run = std::max(n_rows, ws.n_rows);
    if (parts.split) {
        prompt_pass t = p;
        t.tail = true;
        uint32_t most = 0;
        for (auto & s : t.seqs) {
            if (!p.tail) {
                s.left  += parts.n_tail_due;
                s.cells += std::min<uint32_t>(cparams.n_ctx_seq, n_run/(uint32_t) t.seqs.size());
            }
            most = std::max(most, s.left);
        }
        ws.n_rows_tail = std::max(p.n_seqs, pass_rows(t, (uint32_t) std::min<uint64_t>((uint64_t) most*p.n_seqs, UINT32_MAX)));
    }

    const std::vector<ws_graph> graphs = ws_graphs(ws, false);
    // the cells when it ran so many rows. false (and not taken) if the memory does not take it with them
    const auto covers = [&](uint32_t n, bool take) {
        std::vector<uint32_t> caps;
        std::vector<int64_t>  need;
        const uint32_t n_cells = ws_cells(pass_ends(p, n, ws.n_rows, caps));
        if (!take) {
            ws_need(graphs, p.n_seqs, n_cells, need);
            if (!all_fit(need, ws_budget(caps, true, p.ring))) {
                return false;
            }
        }
        ws.n_cells = n_cells;
        ws.caps    = std::move(caps);
        return true;
    };
    covers(n_run, true);
    if (n_ws > 0 && ws_uploads_ahead(n_rows)) {
        // the cells of this pass alone, for the same reason
    } else if (left > n_run && !covers(left, false)) {
        const uint32_t step = WS_CELLS*(uint32_t) p.seqs.size();
        uint32_t lo = 0;
        uint32_t hi = (left - n_run)/step;
        while (lo < hi) {
            const uint32_t mid = lo + (hi - lo + 1)/2;
            if (covers(n_run + mid*step, false)) {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
    }
    return ws;
}

bool llama_context::pass_covered(const prompt_pass & p, uint32_t n_rows) {
    if (sched_workspace_small || ws_cur.n_rows == 0 || ws_cur.ring != p.ring || (p.tail ? p.n_seqs > ws_cur.n_seqs : p.n_seqs != ws_cur.n_seqs)) {
        return false;
    }
    const uint32_t have = p.tail ? ws_cur.n_rows_tail : ws_cur.n_rows;
    std::vector<uint32_t> caps;
    if (ws_cur.n_cells > 0 && pass_ends(p, n_rows, std::min(n_rows, have), caps) > ws_cur.n_cells) {
        return false;
    }
    return n_rows <= have || (have >= pass_rows_min(p, n_rows) && have >= pass_rows(p, n_rows, n_rows));
}

uint32_t llama_context::n_seqs_reserve() const {
    if (sched_decode_workspace == 0) {
        return cparams.n_seq_max;
    }
    const uint32_t n = sched_workspace_small ? sched_small_seqs : ws_next.n_seqs > 0 ? ws_next.n_seqs : ws_cur.n_seqs;
    return std::min(cparams.n_seq_max, std::max(1u, n));
}

uint32_t llama_context::cells_reserve(const std::vector<uint32_t> & caps) const {
    if (!memory || !memory->is_sparse()) {
        return 0;
    }
    const uint32_t step  = std::max(KV_CELLS, kv_lead ? kv_lead->kv_grow_step : kv_grow_step);
    const uint64_t cells = pad_to(std::max(1u, *std::max_element(caps.begin(), caps.end())), step);
    return cells >= cparams.n_ctx_seq ? 0 : (uint32_t) cells;
}

//
// the KV cells
//

llama_memory_caps llama_context::kv_split(const std::vector<uint32_t> & seq_caps) const {
    llama_memory_caps res;
    if (kv_grow_step > 0 || kv_lead) {
        memory->split_caps(seq_caps, res);
        for (const auto * f : kv_followers) {
            f->memory->split_caps(seq_caps, res);
        }
    }
    return res;
}

std::vector<uint32_t> llama_context::kv_caps() const {
    std::vector<uint32_t> res(cparams.n_seq_max, 0);
    if (has_streams()) {
        for (uint32_t s = 0; s < cparams.n_seq_max; ++s) {
            res[s] = memory->get_seq_cap((llama_seq_id) s);
        }
    } else if (memory) {
        res[0] = memory->get_cap();
    }
    return res;
}

static std::map<ggml_backend_buffer_type_t, int64_t> caps_growth(const llama_memory_caps & caps) {
    std::map<ggml_backend_buffer_type_t, int64_t> res;
    for (const auto & [buft, n] : llama_memory_caps_bytes(caps)) {
        res[buft] += (int64_t) n;
    }
    for (const auto & [buft, n] : llama_memory_mapped_bytes(caps)) {
        res[buft] -= (int64_t) n;
    }
    return res;
}

std::map<ggml_backend_buffer_type_t, int64_t> llama_context::kv_growth(const std::vector<uint32_t> & seq_caps) const {
    return caps_growth(kv_split(seq_caps));
}

bool llama_context::kv_set_caps(const std::vector<uint32_t> & seq_caps) {
    const int64_t t_start_us = ggml_time_us();
    const uint32_t cap = memory->get_cap();
    const llama_memory_caps  caps   = kv_split(seq_caps);
    const llama_memory_bytes before = llama_memory_mapped_bytes(caps);
    const bool ok = llama_memory_set_caps(caps);
    kv_log(cap, before, t_start_us, ok ? "" : " (out of memory for more)");
    return ok;
}

void llama_context::kv_log(uint32_t cap_before, const llama_memory_bytes & before, int64_t t_start_us, const char * what) const {
    const uint32_t cap = memory->get_cap();
    if (cap == cap_before) {
        return;
    }
    std::string mem;
    for (const auto & [buft, n] : llama_memory_mapped_bytes(kv_split({}))) {
        const auto it = before.find(buft);
        mem += format("%s%s %+.0f MiB", mem.empty() ? "" : ", ", ggml_backend_buft_name(buft),
                ((double) n - (double) (it != before.end() ? it->second : 0))/1048576.0);
    }
    const int64_t now = ggml_time_us();
    monitor_kv();
    if (monitor->on(LLAMA_MONITOR_TOPIC_TIMELINE)) {
        monitor->emit(LLAMA_MONITOR_EV_KV_GROW, cap < cap_before ? 1 : 0, t_start_us, now - t_start_us, (int32_t) cap_before, (int32_t) cap);
    }
    LLAMA_LOG_INFO("kv_grow: %s%s%u -> %u of %u cells mapped%s (%s, %.0f ms)\n", kv_lead ? log_name() : "", kv_lead ? ": " : "",
            cap_before, cap, cparams.n_ctx_seq, what, mem.c_str(), (now - t_start_us)/1000.0);
}

bool llama_context::kv_map(const std::vector<uint32_t> & seq_caps) {
    // (the workspace of a prompt is in place and left the memory of its cells free)
    llama_context * hc = hot_ctx();
    moe_hot_room(kv_growth(seq_caps), hc && hc->moe_hot_graph);
    return kv_set_caps(seq_caps);
}

void llama_context::kv_request(const std::vector<uint32_t> & want, const std::vector<uint32_t> & need) {
    const bool keep = !moe_hot || moe_hot_params.shrinkable;
    if (!(sched_need_reserve && sched_workspace_recreate) && keep && (kv_map(want) || kv_map(need))) {
        return;
    }
    // the reservation frees the old workspace first. a tier that cannot shrink is built again after it
    moe_hot_drop = moe_hot_drop || !keep;
    kv_want = want;
    kv_need = need;
    sched_workspace_recreate = true;
    sched_need_reserve       = true;
}

void llama_context::kv_room(const llama_memory_caps & caps) {
    const auto grows = caps_growth(caps);
    const auto fits = [&]() {
        return std::all_of(grows.begin(), grows.end(), [&](const auto & it) {
            return it.second <= 0 || it.second <= (int64_t) dev_free(ggml_backend_buft_get_device(it.first));
        });
    };
    // the workspace of a prompt that was cancelled first, then the tier gives what is missing, else both all they can
    if (!fits()) {
        prompt_workspace_release();
    }
    if (kv_lead && !fits()) {
        kv_lead->prompt_workspace_release();
    }
    if (!fits()) {
        moe_hot_room(grows, false);
    }
    if (!fits()) {
        (kv_lead ? kv_lead : this)->workspace_shrink();
    }
}

void llama_context::kv_op(const char * what, const std::function<void()> & op) {
    const int64_t t_start_us = ggml_time_us();
    const uint32_t cap = memory->get_cap();
    const llama_memory_bytes before = llama_memory_mapped_bytes(kv_split({}));
    llama_memory_caps asked; // the last cells that were mapped
    try {
        llama_memory_room_scope scope([&](const llama_memory_caps & caps) {
            asked = caps;
            kv_room(caps);
        });
        op();
    } catch (const std::exception &) {
        for (const auto & [buft, n] : caps_growth(asked)) {
            if (n > 0) {
                LLAMA_LOG_ERROR("kv_op: no memory%s: %.1f MiB more on %s, %.1f MiB are free\n", what, n/1048576.0,
                        ggml_backend_buft_name(buft), dev_free(ggml_backend_buft_get_device(buft))/1048576.0);
            }
        }
        throw;
    }
    kv_log(cap, before, t_start_us, what);
}

uint32_t llama_context::cells_used() const {
    uint64_t res = 0;
    if (!memory) {
        return 0;
    }
    for (uint32_t s = 0; s < cparams.n_seq_max; ++s) {
        // (a memory that does not count its cells: its positions)
        res += has_streams() ? memory->get_seq_cells_end((llama_seq_id) s) : (uint64_t) (memory->seq_pos_max((llama_seq_id) s) + 1);
    }
    return (uint32_t) (has_streams() ? res : std::max<uint64_t>(res, memory->get_cells_end()));
}

void llama_context::kv_trim() {
    if (kv_grow_step == 0 || !memory) {
        return;
    }
    std::vector<uint32_t> caps = kv_caps();
    bool idle = false;
    for (size_t s = 0; s < caps.size(); ++s) {
        if (caps[s] > 0 && memory->get_seq_cells_end((llama_seq_id) s) == 0) {
            caps[s] = 0;
            idle    = true;
        }
    }
    // a copy that failed halfway can leave a recurrent cell of a sequence without KV cells
    const llama_memory_caps  want = kv_split(caps);
    const llama_memory_bytes keep = llama_memory_caps_bytes(want);
    for (const auto & [buft, bytes] : llama_memory_mapped_bytes(want)) {
        const auto it = keep.find(buft);
        idle = idle || bytes > (it != keep.end() ? it->second : 0);
    }
    if (!idle) {
        return;
    }
    synchronize();
    for (auto * f : kv_followers) {
        f->synchronize();
    }
    kv_set_caps(caps); // (this only unmaps)
    if (llama_context * hc = hot_ctx()) {
        hc->sched_need_reserve = true; // the tier takes the memory with the next reservation
    }
}

bool llama_context::kv_grow_due(llama_seq_id seq_id) const {
    if (kv_grow_step == 0 || cparams.training || !memory || seq_id < 0 || (uint32_t) seq_id >= cparams.n_seq_max) {
        return false;
    }
    const uint64_t end = (uint64_t) memory->get_seq_cells_end(seq_id) + std::max(1u, sched_decode_workspace);
    return std::min<uint64_t>(cparams.n_ctx_seq, end) > memory->get_seq_cap(seq_id);
}

void llama_context::seq_stream_swap(llama_seq_id seq_id_a, llama_seq_id seq_id_b) {
    if (!memory || seq_id_a == seq_id_b) {
        return;
    }
    // the last decode must be done with the cells
    synchronize();
    memory->seq_stream_swap(seq_id_a, seq_id_b);
}

void llama_context::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    if (!memory) {
        return;
    }
    // the last decode must be done with the cells
    synchronize();
    // the cells of another stream are queued by the numbers of the streams: copied now, before anything can swap, remove or
    // read these streams
    kv_op(" for a copy", [&]() {
        memory->seq_cp(seq_id_src, seq_id_dst, p0, p1);
        memory_update(false);
    });
}

//
// the workspace of a batch
//

// the prompt workspace for the batch, and its cells
void llama_context::workspace_large(const prompt_pass & p, uint32_t n_rows, uint32_t n_ws) {
    const bool switching = sched_decode_workspace > 0;
    const auto plan = [&]() {
        if (ubatch_auto) {
            ws_next = pass_workspace(p, n_rows, n_ws);
        } else {
            ws_next        = ws_startup();
            ws_next.n_seqs = std::max(p.n_seqs, ws_cur.n_seqs);
        }
        // the old buffers are freed first, so that the new ones can take their memory
        sched_workspace_recreate = sched_workspace_recreate || switching;
        sched_need_reserve = true;
    };
    // with uploads ahead a pass that streams the experts gets a workspace of its own size: the memory is worth more to them
    const bool tight = n_ws > 0 && ubatch_auto && ws_uploads_ahead(n_rows) && ws_cur.n_rows > std::max(n_rows, n_ws);
    if (sched_need_reserve || tight || !(ubatch_auto ? pass_covered(p, n_rows) : !switching || p.n_seqs <= ws_cur.n_seqs)) {
        plan();
    }
    if (kv_grow_step == 0 && !kv_lead) {
        return;
    }
    std::vector<uint32_t> caps;
    pass_ends(p, n_rows, std::min(n_rows, sched_need_reserve ? ws_next.n_rows : ws_cur.n_rows), caps);
    const std::vector<uint32_t> cur = kv_caps();
    bool grows = false;
    for (size_t s = 0; s < caps.size(); ++s) {
        grows = grows || caps[s] > cur[s];
        // a follower keeps the cells that its lead mapped for it
        caps[s] = kv_lead ? std::max(caps[s], cur[s]) : caps[s];
    }
    // the cells of the pass alone: a new workspace is planned with what the others give back
    if (grows || (sched_need_reserve && caps != cur)) {
        const bool planned = sched_need_reserve;
        kv_request(caps, caps);
        if (sched_need_reserve && !planned) {
            plan(); // something else took the memory
        }
    }
    if (!ubatch_auto && sched_res_cap > 0 && memory->get_max_stream_cap() > sched_res_cap) {
        sched_need_reserve = true;
    }
}

bool llama_context::workspace_for(const prompt_pass & p, uint32_t n_rows, ws_mode mode, uint32_t n_ws) {
    dev_mem.reset();
    const bool switching = sched_decode_workspace > 0 && !cparams.training;
    const bool small     = switching && mode == WS_AUTO && pass_small(p, n_rows);
    if (!small) {
        moe_hot_attempted = false;
    }
    // the prefill log: a prompt runs until the first small batch, or until a prompt that starts on fewer cells
    if (ubatch_auto && switching && mode != WS_PROBE) {
        uint64_t used = 0;
        for (const auto & s : p.seqs) {
            used = std::max<uint64_t>(used, s.cells);
        }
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
    moe_hot_n_small = small && !p.media ? moe_hot_n_small + (moe_hot_n_small < 2) : 0;

    // with the GPU tier, the small batches (draft verification) take the CPU path of the stream
    // built from the second small batch in a row
    const bool hot = small && !p.media && moe_hot_enabled && loras->empty() &&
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
    if (switching && small != sched_workspace_small) {
        sched_workspace_small    = small;
        sched_workspace_recreate = true;
        sched_need_reserve       = true;
        ws_cur = {};
        if (small) {
            sched_small_seqs = std::min(cparams.n_seq_max, p.n_seqs);
            if (n_rows > small_tokens(p.n_seqs)) {
                sched_small_tokens = GGML_PAD(n_rows, 64u);
            }
        }
    } else if (small) {
        small_seqs_grow(p.n_seqs);
        small_tokens_grow(n_rows);
    }

    if (!small) {
        workspace_large(p, n_rows, n_ws);
    } else if (kv_grow_step > 0 || kv_lead) {
        // the generation maps cells in steps, all of them stay until the next prompt
        const uint32_t step  = kv_lead ? kv_lead->kv_grow_step  : kv_grow_step;
        const uint32_t ahead = kv_lead ? kv_lead->kv_grow_ahead : kv_grow_ahead;
        std::vector<uint32_t> need;
        pass_ends(p, n_rows, n_rows, need);
        std::vector<uint32_t> want = kv_caps();
        bool grows = false;
        for (size_t s = 0; s < need.size(); ++s) {
            if (need[s] > want[s]) {
                want[s] = (uint32_t) std::min<uint64_t>(cparams.n_ctx_seq, pad_to((uint64_t) need[s] + ahead, step));
                grows   = true;
            } else {
                need[s] = want[s];
            }
        }
        if (grows) {
            kv_request(want, need);
        }
        if (sched_res_cap > 0 && memory->get_max_stream_cap() > sched_res_cap) {
            sched_need_reserve = true;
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

        if (hot && !moe_hot && moe_stream->cpu_batch(n_rows)) {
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
        if (moe_hot && moe_hot_graph && moe_stream->cpu_batch(n_rows)) {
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

uint32_t llama_context::ubatch_query(const llama_prompt_pass & pass, uint32_t n_rows_max, uint32_t n_rows_batch) {
    if (!memory) {
        return 0;
    }
    const prompt_pass p = pass_make(pass);
    return p.seqs.empty() ? 0 : pass_rows(p, n_rows_max, n_rows_batch);
}

uint32_t llama_context::ubatch_query_ahead(const llama_prompt_pass & pass, uint32_t n_rows_max, int n) {
    if (!moe_stream || moe_stream->ahead_size(n, 0) == 0) {
        return 0;
    }
    struct reset {
        int & v;
        ~reset() { v = 0; }
    } scope { ahead_query };
    ahead_query = n;
    return ubatch_query(pass, n_rows_max, 0);
}

uint32_t llama_context::ubatch_prepare(const llama_prompt_pass & pass, uint32_t n_rows, uint32_t n_rows_ws) {
    if (!ubatch_auto || !memory || cparams.training) {
        return cparams.n_ubatch;
    }
    const prompt_pass p = pass_make(pass);
    // (a batch of the decode workspace must not count as a small batch of the GPU tier here)
    if (p.seqs.empty() || pass_small(p, n_rows)) {
        return n_rows;
    }
    return workspace_for(p, n_rows, WS_AUTO, n_rows_ws) ? cparams.n_ubatch : 0;
}

void llama_context::ring_end() {
    if (ring_own) {
        prompt_workspace_release();
    }
}

uint32_t llama_context::ubatch_reserved(uint32_t * n_seqs) const {
    const bool held = ubatch_auto && !cparams.training && !sched_workspace_small && !sched_need_reserve;
    if (n_seqs) {
        *n_seqs = held ? ws_cur.n_seqs : 0;
    }
    return held ? ws_cur.n_rows : 0;
}

int32_t llama_context::ubatch_measure(uint32_t n_cells, uint32_t n_ubatch, ggml_backend_dev_t * devs, size_t * sizes, int32_t n_max) {
    if (!memory || !sched) {
        return -1;
    }
    // a prompt: of one sequence with workspace switching (n_seqs_reserve)
    const llama_graph_parts parts = memory->get_graph_parts(cparams);
    const uint32_t n_seqs = sched_decode_workspace > 0 ? 1 : cparams.n_seq_max;
    const uint32_t n_rows = std::max(1u, std::min(n_ubatch, cparams.n_ctx));
    std::vector<ws_graph> graphs = { pass_graph(parts.split ? LLAMA_GRAPH_PART_PASS : LLAMA_GRAPH_PART_ALL, n_seqs, n_rows) };
    if (parts.split) {
        graphs.push_back(pass_graph(LLAMA_GRAPH_PART_TAIL, n_seqs, std::max(n_seqs, std::min(n_rows, parts.n_tail_max*n_seqs)/n_seqs*n_seqs)));
    }
    std::vector<int64_t> need;
    ws_need(graphs, n_seqs, n_cells >= cparams.n_ctx_seq ? 0 : n_cells, need);
    int32_t n = 0;
    for (; n < n_max && (size_t) n < need.size(); ++n) {
        devs[n]  = ggml_backend_get_device(backend_ptrs[n]);
        sizes[n] = (size_t) need[n];
    }
    return n;
}

//
// the small workspace
//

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
    // the limit such a batch runs with (workspace_for), also while a prompt workspace without it is in place
    return (uint32_t) std::min<int64_t>(moe_stream->cpu_batch_max(sched_decode_workspace * cparams.n_seq_max), cparams.n_batch);
}

uint32_t llama_context::cpu_batch_max() const {
    if (!moe_stream || cparams.training) {
        return 0;
    }
    return (uint32_t) std::min<int64_t>(moe_stream->cpu_batch_max(0), cparams.n_batch);
}

void llama_context::set_prefill_experts(bool on) {
    if (!moe_stream || moe_stream->prefill_forced() == (on && prefill_experts_min() > 0)) {
        return;
    }
    // (a graph of as many tokens may be there that computes the experts elsewhere)
    synchronize();
    moe_stream->set_prefill_forced(on);
    for (auto & res : gf_res_prev) {
        if (res) {
            res->reset();
        }
    }
}

uint32_t llama_context::prefill_experts_min() const {
    return moe_stream && !moe_cache ? (uint32_t) moe_stream->prefill_rows() : 0;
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

// a reservation outside of a batch: if it fails, the next batch tries again
void llama_context::sched_reserve_now() {
    try {
        sched_reserve();
    } catch (const std::exception & e) {
        sched_need_reserve       = true;
        sched_workspace_recreate = true;
        LLAMA_LOG_ERROR("workspace_switch: reservation failed: %s\n", e.what());
    }
}

void llama_context::workspace_shrink() {
    moe_hot_attempted = false;
    moe_hot_n_small = 0;
    // to the decode workspace, also from one that grew for short batches
    const bool need_shrink = sched_decode_workspace > 0 && !cparams.training &&
        (!sched_workspace_small || sched_small_seqs > 1 || sched_small_tokens > 0);
    if (!moe_hot && !need_shrink) {
        return;
    }
    synchronize();
    prefill_end();
    if (moe_stream) {
        moe_stream->set_hot_cpu_max(0);
    }
    if (need_shrink) {
        sched_workspace_small = true;
    }
    ws_cur             = {};
    sched_small_seqs   = 1;
    sched_small_tokens = 0;
    moe_hot_drop             = moe_hot != nullptr;
    sched_workspace_recreate = true;
    sched_need_reserve       = true;
    if (kv_lead) {
        kv_lead->moe_hot_release();
    }
    sched_reserve_now();
}

void llama_context::prompt_workspace_release() {
    if (sched_decode_workspace == 0 || sched_workspace_small || cparams.training) {
        return;
    }
    synchronize();
    prefill_end();
    ws_cur                   = {};
    sched_workspace_small    = true;
    sched_small_seqs         = 1;
    sched_small_tokens       = 0;
    sched_workspace_recreate = true;
    sched_need_reserve       = true;
    sched_reserve_now();
}

bool llama_context::device_room(ggml_backend_dev_t dev, size_t bytes) {
    dev_mem.reset();
    if (bytes <= dev_free(dev)) {
        return true;
    }
    if (hot_ctx() && !cparams.training) {
        // the prompt workspace first. its tier is not in use (moe_hot_graph), so this reservation does not let it grow
        prompt_workspace_release();
        const size_t before = moe_hot_bytes();
        moe_hot_room({ { ggml_backend_dev_buffer_type(dev), (int64_t) bytes } }, true);
        if (bytes <= dev_free(dev)) {
            LLAMA_LOG_INFO("moe_hot: the tier gives %.0f MiB for %.0f MiB on %s\n", (before - moe_hot_bytes())/1048576.0,
                    bytes/1048576.0, ggml_backend_dev_name(dev));
            return true;
        }
    }
    workspace_shrink();
    return bytes <= dev_free(dev);
}

//
// the GPU expert tier
//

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

bool llama_context::moe_stream_refilling() const {
    return moe_stream && moe_stream->refilling();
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
    sched_reserve_now();
}

void llama_context::moe_hot_share(double share) {
    moe_hot_params.share = std::clamp(share, 0.0, 1.0);
    moe_hot_release();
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

llama_context * llama_context::hot_ctx() {
    if (moe_hot) {
        return moe_hot_params.shrinkable ? this : nullptr;
    }
    return kv_lead && kv_lead->moe_hot && kv_lead->moe_hot_params.shrinkable ? kv_lead : nullptr;
}

bool llama_context::moe_hot_give_up(const char * why) {
    llama_context * hc = hot_ctx();
    if (!hc) {
        return false;
    }
    if (hc == this) {
        moe_hot_free(why);
    } else {
        hc->moe_hot_release();
    }
    return true;
}

void llama_context::moe_hot_fit(const std::vector<ws_graph> & graphs, uint32_t n_seqs, uint32_t n_cells, const std::vector<uint32_t> & caps) {
    llama_context * hc = hot_ctx();
    if (!hc) {
        return;
    }
    if (hc != this) {
        hc->synchronize();
    }
    dev_mem.reset();
    const std::vector<int64_t> budget = ws_budget(caps, false, model.weight_ring() && model.weight_ring()->on());
    std::vector<int64_t> need;
    ws_need(graphs, n_seqs, n_cells, need);
    if (hc == this) {
        // the graphs with the tier are others: they compute its complete layers from its banks (llm_graph_context build_moe_ffn
        // hot_full). a generation after a prompt has far more memory than it needs
        std::vector<int64_t> more = need;
        for (auto & n : more) {
            n += n/4;
        }
        if (!moe_hot_graph || !all_fit(more, budget)) {
            const auto & pool = device_memory_get().pool;
            for (const auto & g : graphs) {
                const ws_graph_bytes b = graph_measure(g, n_seqs, n_cells);
                for (size_t i = 0; i < need.size(); ++i) {
                    need[i] = std::max(need[i], (int64_t) (b.bufs[i] + (b.scratch[i] > pool[i] ? b.scratch[i] - pool[i] : 0)));
                }
            }
        }
    }
    // the complete layers of the tier: the graphs of the target compute those from its banks (llm_graph_context
    // build_moe_ffn hot_full), the other layers find the experts it holds when they run (llama_moe_stream)
    const int n_layer = (int) hc->model.hparams.n_layer();
    std::vector<bool> full(n_layer);
    for (int il = 0; il < n_layer; ++il) {
        full[il] = hc->moe_hot->complete(il);
    }
    std::string log;
    bool ok = true;
    for (size_t i = 0; i < need.size(); ++i) {
        const int64_t over = budget[i] == INT64_MAX ? 0 : need[i] - budget[i];
        if (over <= 0) {
            continue;
        }
        const size_t got = hc->moe_hot->shrink(ggml_backend_get_device(backend_ptrs[i]), (size_t) over);
        ok = ok && got >= (size_t) over;
        log += format(" %s %.0f MiB", ggml_backend_name(backend_ptrs[i]), got/1048576.0);
    }
    if (!ok) {
        moe_hot_give_up("it cannot give back the memory of the workspace");
        return;
    }
    // the uploads ahead of the stream save more of a prompt pass than the experts of the tier in their place: it makes room for
    // them if it can, the pass runs without them otherwise
    uint32_t n_rows = 0;
    for (const auto & g : graphs) {
        n_rows = std::max(n_rows, g.n_rows);
    }
    for (size_t i = 0; hc == this && moe_stream && !sched_workspace_small && i < need.size(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_get_device(backend_ptrs[i]);
        if (budget[i] == INT64_MAX || dev != moe_stream->ahead_dev()) {
            continue;
        }
        const int64_t left = std::max<int64_t>(budget[i] - need[i], 0);
        for (int n = 2; n > 0; --n) {
            const int64_t size = (int64_t) moe_stream->ahead_size(n, n_rows);
            if (size == 0 || size <= left) {
                break;
            }
            const int64_t over = size - left + 16*1024*1024;
            if (over <= (int64_t) hc->moe_hot->shrinkable(dev)) {
                log += format(" %s %.0f MiB (uploads ahead)", ggml_backend_name(backend_ptrs[i]), hc->moe_hot->shrink(dev, (size_t) over)/1048576.0);
                break;
            }
        }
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

size_t llama_context::ahead_room() const {
    if (!moe_stream || sched_workspace_small || moe_stream->ahead_size(1, 0) == 0) {
        return 0;
    }
    // the scratch memory that the graphs still take when they run: what the backend holds already is not free
    size_t scratch = 0;
    for (auto * backend : backend_ptrs) {
        if (ggml_backend_get_device(backend) == moe_stream->ahead_dev()) {
            const size_t held = cuda_pool_held(backend);
            scratch = ahead_scratch > held ? ahead_scratch - held : 0;
        }
    }
    const auto   res  = ubatch_dev_reserve.find(moe_stream->ahead_dev());
    const size_t free = device_free(moe_stream->ahead_dev());
    const size_t keep = ubatch_margin + (res != ubatch_dev_reserve.end() ? res->second : 0) + scratch;
    return free > keep ? free - keep : 0;
}

void llama_context::moe_hot_regrow() {
    std::string log;
    for (auto * backend : backend_ptrs) {
        ggml_backend_dev_t dev = ggml_backend_get_device(backend);
        if (moe_hot->shrunk_bytes(dev) == 0) {
            continue;
        }
        const size_t free = dev_free(dev);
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

void llama_context::moe_hot_room(const std::map<ggml_backend_buffer_type_t, int64_t> & bytes, bool headroom) {
    llama_context * hc = hot_ctx();
    if (!hc) {
        return;
    }
    bool shrunk = false;
    for (const auto & [buft, n] : bytes) {
        ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
        if (n <= 0 || !dev) {
            continue;
        }
        const int64_t over = n + (int64_t) (headroom ? hc->moe_hot_params.headroom : 0) - (int64_t) dev_free(dev);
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
    // no copies: the model file backs the experts, and the RAM cache keeps what decode missed
    moe_stream->set_hot_observer(nullptr);
    moe_stream->set_hot_source(nullptr);
    monitor_hot();
    {
        std::lock_guard<std::mutex> lk(mon_hot_mtx);
        moe_hot.reset();
    }
    dev_mem.reset();
    LLAMA_LOG_INFO("moe_hot: released: %s\n", why);
}
