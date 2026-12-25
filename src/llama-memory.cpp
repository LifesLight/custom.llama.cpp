#include "llama-memory.h"

#include "llama-ext.h"
#include "llama-io.h"

#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

static thread_local uint32_t g_reserve_n_cells = 0;

uint32_t llama_memory_reserve_n_cells() {
    return g_reserve_n_cells;
}

llama_memory_reserve_scope::llama_memory_reserve_scope(uint32_t n_cells) : prev(g_reserve_n_cells) {
    g_reserve_n_cells = n_cells;
}

llama_memory_reserve_scope::~llama_memory_reserve_scope() {
    g_reserve_n_cells = prev;
}

static thread_local uint32_t g_reserve_n_streams = 0;

uint32_t llama_memory_reserve_n_streams() {
    return g_reserve_n_streams;
}

llama_memory_reserve_streams_scope::llama_memory_reserve_streams_scope(uint32_t n_streams) : prev(g_reserve_n_streams) {
    g_reserve_n_streams = n_streams;
}

llama_memory_reserve_streams_scope::~llama_memory_reserve_streams_scope() {
    g_reserve_n_streams = prev;
}

static thread_local bool g_sparse = false;

bool llama_memory_sparse() {
    return g_sparse;
}

llama_memory_sparse_scope::llama_memory_sparse_scope(bool sparse) : prev(g_sparse) {
    g_sparse = sparse;
}

llama_memory_sparse_scope::~llama_memory_sparse_scope() {
    g_sparse = prev;
}

static ggml_backend_reg_t buffer_type_reg(ggml_backend_buffer_type_t buft) {
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
    return dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
}

llama_memory_status llama_memory_status_combine(llama_memory_status s0, llama_memory_status s1) {
    bool has_update = false;

    switch (s0) {
        case LLAMA_MEMORY_STATUS_SUCCESS:
            {
                has_update = true;
                break;
            }
        case LLAMA_MEMORY_STATUS_NO_UPDATE:
            {
                break;
            }
        case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
        case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
            {
                return s0;
            }
    }

    switch (s1) {
        case LLAMA_MEMORY_STATUS_SUCCESS:
            {
                has_update = true;
                break;
            }
        case LLAMA_MEMORY_STATUS_NO_UPDATE:
            {
                break;
            }
        case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
        case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
            {
                return s1;
            }
    }

    // if either status has an update, then the combined status has an update
    return has_update ? LLAMA_MEMORY_STATUS_SUCCESS : LLAMA_MEMORY_STATUS_NO_UPDATE;
}

bool llama_memory_status_is_fail(llama_memory_status status) {
    switch (status) {
        case LLAMA_MEMORY_STATUS_SUCCESS:
        case LLAMA_MEMORY_STATUS_NO_UPDATE:
            {
                return false;
            }
        case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
        case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
            {
                return true;
            }
    }

    return false;
}

//
// llama_memory_bufs
//

ggml_backend_buffer_ptr llama_memory_bufs::alloc_buf(ggml_context * ctx, ggml_backend_buffer_type_t buft, bool no_alloc, const char * name) {
    ggml_backend_buffer_ptr buf;
    if (no_alloc) {
        buf.reset(ggml_backend_buft_alloc_buffer(buft, /*size =*/ 0)); // dummy buffer
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            t->buffer = buf.get(); // set dummy buffer so that the backend scheduler won't try to allocate the tensors
        }
    } else {
        buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft)); // real buffer
    }
    if (!buf) {
        throw std::runtime_error(std::string("failed to allocate buffer for ") + name);
    }
    return buf;
}

ggml_backend_buffer_t llama_memory_bufs::emplace(ggml_context_ptr ctx, ggml_backend_buffer_type_t buft, const char * name) {
    ggml_backend_buffer_ptr buf = alloc_buf(ctx.get(), buft, no_alloc, name);

    // initialize the buffer to avoid NaNs in the padding
    ggml_backend_buffer_clear(buf.get(), 0);

    bufs.emplace_back(std::move(ctx), std::move(buf));

    return bufs.back().second.get();
}

// a registry procedure of the backend of buft, nullptr if it has none
template <typename F>
static F sparse_proc(ggml_backend_buffer_type_t buft, const char * name) {
    ggml_backend_reg_t reg = buffer_type_reg(buft);
    return reg ? (F) ggml_backend_reg_get_proc_address(reg, name) : nullptr;
}

size_t llama_memory_bufs::sparse_chunk(ggml_backend_buffer_type_t buft) {
    auto fn = sparse_proc<ggml_backend_cuda_buffer_sparse_chunk_t>(buft, "ggml_backend_cuda_buffer_sparse_chunk");
    return fn ? fn(buft) : 0;
}

ggml_backend_buffer_t llama_memory_bufs::emplace_sparse(ggml_context_ptr ctx, ggml_backend_buffer_type_t buft, const char * name) {
    const size_t chunk = no_alloc ? 0 : sparse_chunk(buft);
    if (chunk == 0) {
        return emplace(std::move(ctx), buft, name);
    }
    // (tensor, offset)
    std::vector<std::pair<ggml_tensor *, size_t>> place;
    size_t size = 0;
    for (ggml_tensor * t = ggml_get_first_tensor(ctx.get()); t != nullptr; t = ggml_get_next_tensor(ctx.get(), t)) {
        if (t->data == nullptr && t->view_src == nullptr) {
            place.emplace_back(t, size);
            size += GGML_PAD(ggml_backend_buft_get_alloc_size(buft, t), chunk);
        }
    }
    auto alloc = sparse_proc<ggml_backend_cuda_buffer_sparse_alloc_t>(buft, "ggml_backend_cuda_buffer_sparse_alloc");
    ggml_backend_buffer_ptr buf(size > 0 && alloc ? alloc(buft, size) : nullptr);
    if (!buf) {
        return emplace(std::move(ctx), buft, name);
    }

    char * base = (char *) ggml_backend_buffer_get_base(buf.get());
    bool ok = true;
    for (const auto & [t, offset] : place) {
        ok = ok && ggml_backend_tensor_alloc(buf.get(), t, base + offset) == GGML_STATUS_SUCCESS;
    }
    for (ggml_tensor * t = ggml_get_first_tensor(ctx.get()); t != nullptr; t = ggml_get_next_tensor(ctx.get(), t)) {
        ok = ok && (t->data != nullptr || ggml_backend_view_init(t) == GGML_STATUS_SUCCESS);
    }
    if (!ok) {
        throw std::runtime_error(std::string("failed to allocate buffer for ") + name);
    }

    sparse.push_back(buf.get());
    bufs.emplace_back(std::move(ctx), std::move(buf));

    return bufs.back().second.get();
}

bool llama_memory_bufs::is_sparse(ggml_backend_buffer_t buf) const {
    return std::find(sparse.begin(), sparse.end(), buf) != sparse.end();
}

bool llama_memory_bufs::commit(ggml_backend_buffer_t buf, const std::vector<size_t> & ranges) {
    auto fn = sparse_proc<ggml_backend_cuda_buffer_sparse_commit_t>(ggml_backend_buffer_get_type(buf), "ggml_backend_cuda_buffer_sparse_commit");
    return fn && fn(buf, ranges.data(), ranges.size()/2);
}

void llama_memory_bufs::read_zeros(ggml_backend_buffer_t buf, const std::vector<size_t> & ranges) {
    auto fn = sparse_proc<ggml_backend_cuda_buffer_sparse_zero_t>(ggml_backend_buffer_get_type(buf), "ggml_backend_cuda_buffer_sparse_zero");
    if (!fn || !fn(buf, ranges.data(), ranges.size()/2)) {
        throw std::runtime_error("the unmapped part of a sparse buffer cannot be read");
    }
}

void llama_memory_bufs::swap(ggml_backend_buffer_t buf, const std::vector<size_t> & triples) {
    auto fn = sparse_proc<ggml_backend_cuda_buffer_sparse_swap_t>(ggml_backend_buffer_get_type(buf), "ggml_backend_cuda_buffer_sparse_swap");
    if (!fn || !fn(buf, triples.data(), triples.size()/3)) {
        throw std::runtime_error("the memory of a sparse buffer cannot change places");
    }
}

size_t llama_memory_bufs::committed(ggml_backend_buffer_t buf) {
    auto fn = sparse_proc<ggml_backend_cuda_buffer_sparse_committed_t>(ggml_backend_buffer_get_type(buf), "ggml_backend_cuda_buffer_sparse_committed");
    return fn ? fn(buf) : ggml_backend_buffer_get_size(buf);
}

std::map<ggml_backend_buffer_type_t, size_t> llama_memory_bufs::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> ret;
    for (const auto & [ctx, buf] : bufs) {
        ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(buf.get());

        if (no_alloc) {
            GGML_ASSERT(ggml_backend_buffer_get_base(buf.get()) == nullptr);
            ret[buft] += ggml_backend_alloc_ctx_tensors_from_buft_size(ctx.get(), buft);
        } else {
            ret[buft] += ggml_backend_buffer_get_size(buf.get());
        }
    }
    return ret;
}

//
// sparse memory
//

bool llama_memory_set_caps(const llama_memory_caps & caps) {
    llama_memory_caps low;
    for (const auto & [mem, want] : caps) {
        std::vector<uint32_t> cells = mem->get_stream_caps();
        for (size_t s = 0; s < cells.size(); ++s) {
            cells[s] = std::min(cells[s], s < want.size() ? want[s] : 0);
        }
        low.emplace_back(mem, std::move(cells));
    }
    for (const auto & [mem, cells] : low) {
        GGML_ASSERT(mem->set_stream_caps(cells));
    }
    for (const auto & [mem, want] : caps) {
        if (!mem->set_stream_caps(want)) {
            for (const auto & [m, cells] : low) {
                GGML_ASSERT(m->set_stream_caps(cells));
            }
            return false;
        }
    }
    return true;
}

llama_memory_bytes llama_memory_caps_bytes(const llama_memory_caps & caps) {
    llama_memory_bytes res;
    for (const auto & [mem, want] : caps) {
        mem->add_stream_bytes(want, res);
    }
    return res;
}

llama_memory_bytes llama_memory_mapped_bytes(const llama_memory_caps & caps) {
    llama_memory_bytes res;
    for (const auto & [mem, _] : caps) {
        mem->add_stream_bytes(mem->get_stream_caps(), res);
    }
    return res;
}

static thread_local llama_memory_room_scope * g_memory_room = nullptr;

llama_memory_room_scope::llama_memory_room_scope(room_fn room) : room(std::move(room)), prev(g_memory_room) {
    g_memory_room = this;
}

llama_memory_room_scope::~llama_memory_room_scope() {
    g_memory_room = prev;
}

bool llama_memory_map(llama_memory_sparse_i & mem, const std::vector<uint32_t> & caps) {
    if (g_memory_room) {
        g_memory_room->room({ { &mem, caps } });
    }
    return mem.set_stream_caps(caps);
}

bool llama_memory_i::set_caps(const std::vector<uint32_t> & seq_caps) {
    llama_memory_caps caps;
    split_caps(seq_caps, caps);
    return llama_memory_set_caps(caps);
}

bool llama_memory_i::set_cap(uint32_t n_cells) {
    return set_caps(std::vector<uint32_t>(LLAMA_MAX_SEQ, n_cells));
}

// collects the tensors that a state write visits, without keeping the data
struct llama_memory_tensors_writer : public llama_io_write_i {
    std::set<ggml_tensor *> tensors;
    size_t size = 0;

    void write(const void *, size_t n) override {
        size += n;
    }

    void write_tensor(ggml_tensor * tensor, size_t, size_t n) override {
        tensors.insert(tensor);
        size += n;
    }

    size_t n_bytes() override {
        return size;
    }
};

std::vector<ggml_backend_buffer_t> llama_memory_get_buffers(const llama_memory_t mem) {
    std::set<ggml_backend_buffer_t> buffers;
    for (ggml_tensor * tensor : llama_memory_get_tensors(mem)) {
        buffers.insert(tensor->buffer);
    }

    return std::vector<ggml_backend_buffer_t>(buffers.begin(), buffers.end());
}

std::vector<ggml_tensor *> llama_memory_get_tensors(const llama_memory_t mem) {
    if (mem == nullptr) {
        return {};
    }

    llama_memory_tensors_writer writer;

    mem->state_write(writer);

    return std::vector<ggml_tensor *>(writer.tensors.begin(), writer.tensors.end());
}
