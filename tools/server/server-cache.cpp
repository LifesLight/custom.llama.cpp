#include "server-cache.h"

#include "hash/hash.h"
#include "hash/xxhash/xxhash.h"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <system_error>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif
#if defined(__linux__)
#include <sys/mman.h>
#endif

namespace fs = std::filesystem;

namespace {

constexpr uint32_t CACHE_VERSION = 1;
constexpr uint64_t CACHE_LIMIT_DEFAULT = 64ull << 30;
constexpr uint64_t CACHE_PROMPT_LIMIT = 64ull << 20;
constexpr uint64_t CACHE_META_LIMIT = 1ull << 20;

// The pool lock only protects metadata. Entry locks cover the slow state I/O.
class cache_lock {
public:
    cache_lock(const fs::path & path, bool wait = true, bool exclusive = true) {
#if defined(_WIN32)
        handle = CreateFileW(path.c_str(), GENERIC_READ | GENERIC_WRITE,
                             FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                             nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (handle == INVALID_HANDLE_VALUE) {
            throw std::runtime_error("cannot open disk cache lock");
        }
        OVERLAPPED overlap = {};
        if (!LockFileEx(handle, (exclusive ? LOCKFILE_EXCLUSIVE_LOCK : 0) | (wait ? 0 : LOCKFILE_FAIL_IMMEDIATELY),
                        0, 1, 0, &overlap)) {
            const auto error = GetLastError();
            CloseHandle(handle);
            handle = INVALID_HANDLE_VALUE;
            if (!wait && error == ERROR_LOCK_VIOLATION) {
                return;
            }
            throw std::runtime_error("cannot lock disk cache");
        }
#else
#ifdef LLAMA_PLAYGROUND
        // the playground only reads the pool. an entry without a lock file is in use by nobody
        fd = open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
        if (fd < 0 && errno == ENOENT) {
            fd = open("/dev/null", O_RDONLY | O_CLOEXEC);
        }
#else
        fd = open(path.c_str(), O_CREAT | O_RDWR | O_CLOEXEC | O_NOFOLLOW, 0600);
#endif
        if (fd < 0) {
            throw std::system_error(errno, std::generic_category(), "open disk cache lock");
        }
        int result;
        do {
            result = flock(fd, (exclusive ? LOCK_EX : LOCK_SH) | (wait ? 0 : LOCK_NB));
        } while (result != 0 && errno == EINTR);
        if (result != 0) {
            const int error = errno;
            close(fd);
            fd = -1;
            if (!wait && (error == EWOULDBLOCK || error == EAGAIN)) {
                return;
            }
            throw std::system_error(error, std::generic_category(), "lock disk cache");
        }
#endif
    }

    ~cache_lock() {
#if defined(_WIN32)
        if (handle != INVALID_HANDLE_VALUE) {
            OVERLAPPED overlap = {};
            UnlockFileEx(handle, 0, 1, 0, &overlap);
            CloseHandle(handle);
        }
#else
        if (fd >= 0) {
            flock(fd, LOCK_UN);
            close(fd);
        }
#endif
    }

    cache_lock(const cache_lock &) = delete;
    cache_lock & operator=(const cache_lock &) = delete;

    explicit operator bool() const {
#if defined(_WIN32)
        return handle != INVALID_HANDLE_VALUE;
#else
        return fd >= 0;
#endif
    }

private:
#if defined(_WIN32)
    HANDLE handle = INVALID_HANDLE_VALUE;
#else
    int fd = -1;
#endif
};

bool cache_entry_name(const std::string & name) {
    return name.size() == 64 && name.find_first_not_of("0123456789abcdef") == std::string::npos;
}

bool cache_regular(const fs::path & path) {
    return fs::is_regular_file(fs::symlink_status(path));
}

json cache_read_json(const fs::path & path, uint64_t max_size = CACHE_META_LIMIT) {
    if (!cache_regular(path) || fs::file_size(path) > max_size) {
        throw std::runtime_error("invalid disk cache metadata");
    }
    std::ifstream file(path, std::ios::binary);
    std::string data(fs::file_size(path), '\0');
    if (!file.read(data.data(), data.size())) {
        throw std::runtime_error("cannot read disk cache metadata");
    }
    return json::parse(data);
}

// Flushes a file to stable storage. Snapshots are published by rename, and a superseded
// snapshot is deleted right after, so the new files must be durable before that happens.
void cache_sync_file(const fs::path & path) {
#if defined(_WIN32)
    HANDLE handle = CreateFileW(path.c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (handle == INVALID_HANDLE_VALUE) {
        throw std::runtime_error("cannot open disk cache file for sync");
    }
    const BOOL ok = FlushFileBuffers(handle);
    CloseHandle(handle);
    if (!ok) {
        throw std::runtime_error("cannot sync disk cache file");
    }
#else
    const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        throw std::system_error(errno, std::generic_category(), "open disk cache file for sync");
    }
    int result;
#if defined(__APPLE__)
    // fsync does not flush the drive cache on macOS. F_FULLFSYNC is not supported everywhere.
    result = fcntl(fd, F_FULLFSYNC);
    if (result != 0) {
        result = fsync(fd);
    }
#else
    do {
        result = fsync(fd);
    } while (result != 0 && errno == EINTR);
#endif
    const int error = errno;
    close(fd);
    if (result != 0) {
        throw std::system_error(error, std::generic_category(), "sync disk cache file");
    }
#endif
}

// Makes created, renamed and removed names in a directory durable. Best effort: some
// filesystems reject directory syncs, and Windows has no portable equivalent.
void cache_sync_dir(const fs::path & path) {
#if !defined(_WIN32)
    const int fd = open(path.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (fd < 0) {
        return;
    }
    int result;
    do {
        result = fsync(fd);
    } while (result != 0 && errno == EINTR);
    close(fd);
#else
    (void) path;
#endif
}

void cache_write_json(const fs::path & path, const json & data) {
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    file << data.dump();
    file.close();
    if (!file) {
        throw std::runtime_error("cannot write disk cache metadata");
    }
    cache_sync_file(path);
}

constexpr const char * CACHE_CKPT_FILE = "ckpt.bin";
constexpr const char * CACHE_PART_FILE = "part.bin";

// a file whose large rows are parts: this header, the names of the parts, the segments (server_cache_split::seg), the rest of the bytes
constexpr uint32_t CACHE_SPLIT_MAGIC   = 0x50564b4c; // LKVP
constexpr uint32_t CACHE_SPLIT_VERSION = 1;

struct cache_split_header {
    uint32_t magic;
    uint32_t version;
    uint64_t size; // of the file as a whole
    uint32_t n_parts;
    uint32_t n_segs;
};

// the names of its parts, empty: it has none
std::vector<std::string> cache_parts_of(const fs::path & path, cache_split_header * out = nullptr) {
    std::ifstream file(path, std::ios::binary);
    cache_split_header header = {};
    if (!file.read((char *) &header, sizeof(header)) || header.magic != CACHE_SPLIT_MAGIC || header.version != CACHE_SPLIT_VERSION ||
            header.n_parts*64ull > fs::file_size(path)) {
        return {};
    }
    std::vector<std::string> res(header.n_parts, std::string(64, '\0'));
    for (auto & name : res) {
        if (!file.read(name.data(), 64) || !cache_entry_name(name)) {
            return {};
        }
    }
    if (out) {
        *out = header;
    }
    return res;
}

// it is there, and all of its parts are
bool cache_file_ok(const fs::path & path) {
    if (!cache_regular(path)) {
        return false;
    }
    const auto parts = cache_parts_of(path);
    return std::all_of(parts.begin(), parts.end(), [&](const auto & name) {
        const auto part = path.parent_path().parent_path() / name;
        return cache_regular(part / "meta.json") && cache_regular(part / CACHE_PART_FILE);
    });
}

// The native loader reports every failure the same way. A bad header is permanent corruption,
// so it is checked here; any later restore failure keeps the snapshot.
bool cache_state_header_ok(const fs::path & path) {
    std::ifstream file(path, std::ios::binary);
    uint32_t header[2] = {};
    if (!file.read(reinterpret_cast<char *>(header), sizeof(header))) {
        return false;
    }
    return (header[0] == LLAMA_STATE_SEQ_MAGIC && header[1] == LLAMA_STATE_SEQ_VERSION) || (header[0] == CACHE_SPLIT_MAGIC && header[1] == CACHE_SPLIT_VERSION);
}

uint64_t cache_entry_size(const fs::path & path) {
    uint64_t size = 0;
    for (const auto & item : fs::directory_iterator(path)) {
        if (fs::is_regular_file(item.symlink_status())) {
            const auto n = item.file_size();
            if (n > std::numeric_limits<uint64_t>::max() - size) {
                throw std::runtime_error("disk cache size overflow");
            }
            size += n;
        }
    }
    return size;
}

void cache_touch(const fs::path & entry) {
#ifdef LLAMA_PLAYGROUND
    (void) entry;
    return;
#endif
    fs::last_write_time(entry / "meta.json", fs::file_time_type::clock::now());
    // its parts later than itself: the LRU takes it first
    for (const char * name : { "state.bin", CACHE_CKPT_FILE }) {
        for (const auto & part : cache_parts_of(entry / name)) {
            std::error_code ec;
            fs::last_write_time(entry.parent_path() / part / "meta.json", fs::file_time_type::clock::now(), ec);
        }
    }
}

// the checkpoint entries a snapshot resumes from stay in use with it
void cache_touch_checkpoints(const server_prompt & prompt) {
#ifdef LLAMA_PLAYGROUND
    (void) prompt;
    return;
#endif
    for (const auto & checkpoint : prompt.checkpoints) {
        if (!checkpoint->file.empty()) {
            const auto entry = fs::u8path(checkpoint->file).parent_path();
            if (cache_regular(entry / "meta.json")) {
                cache_touch(entry);
            }
        }
    }
}

// A single-sequence state save leaves out the SWA-masked cells (llama_kv_cache::state_write), so a restored
// state starts n_swa positions before its last one, not at the pos_min the live slot had when it was saved.
llama_pos cache_restored_pos_min(const server_prompt & prompt, llama_pos pos_min, int32_t n_swa) {
    if (n_swa <= 0 || pos_min < 0) {
        return pos_min;
    }
    return std::max(pos_min, prompt.tokens.pos_next() - n_swa);
}

server_prompt cache_read_prompt(const fs::path & entry, const json & meta, bool has_mtmd) {
    const auto n_tokens = meta.at("n_tokens").get<uint64_t>();
    const fs::path path = entry / "prompt.bin";
    if (n_tokens == 0 || !cache_regular(path)) {
        throw std::runtime_error("invalid cached prompt length");
    }
    const uint64_t size = fs::file_size(path);
    if (size == 0 || size > CACHE_PROMPT_LIMIT || size % sizeof(llama_token) != 0) {
        throw std::runtime_error("invalid cached prompt size");
    }
    llama_tokens packed(size / sizeof(llama_token));
    std::ifstream file(path, std::ios::binary);
    if (!file.read(reinterpret_cast<char *>(packed.data()), size)) {
        throw std::runtime_error("cannot read cached prompt");
    }
    const auto identity = meta.at("cache_key").get<std::string>() + ":" + hash_sha256_hex(packed.data(), size);
    if (entry.filename().u8string() != hash_sha256_hex(identity.data(), identity.size())) {
        throw std::runtime_error("cached prompt checksum mismatch");
    }
    server_prompt prompt;
    prompt.tokens = server_tokens::deserialize(packed, has_mtmd);
    if (prompt.tokens.size() != n_tokens) {
        throw std::runtime_error("cached prompt length mismatch");
    }
    for (const auto & item : meta.at("checkpoints")) {
        auto checkpoint = std::make_shared<common_prompt_checkpoint>();
        checkpoint->n_tokens = item.at(0).get<int64_t>();
        checkpoint->pos_min  = item.at(1).get<llama_pos>();
        checkpoint->pos_max  = item.at(2).get<llama_pos>();
        // a checkpoint entry of the pool: a snapshot that lost it resumes from its other checkpoints
        const auto name = item.at(3).get<std::string>();
        const auto file = entry.parent_path() / name / CACHE_CKPT_FILE;
        if (!cache_entry_name(name) || !cache_regular(file) || !cache_regular(entry.parent_path() / name / "meta.json")) {
            continue;
        }
        checkpoint->file = file.u8string();
        if (checkpoint->n_tokens < 0 || (uint64_t) checkpoint->n_tokens > n_tokens ||
                checkpoint->pos_min < 0 || checkpoint->pos_max < checkpoint->pos_min ||
                checkpoint->pos_max == std::numeric_limits<llama_pos>::max()) {
            throw std::runtime_error("invalid cached checkpoint");
        }
        prompt.checkpoints.push_back(std::move(checkpoint));
    }
    return prompt;
}

json cache_file_identity(const std::string & path) {
    if (path.empty()) {
        return nullptr;
    }
    const auto file_path = fs::u8path(path);
    const auto size = fs::file_size(file_path);
    // Content identity only: moving, renaming or copying a file keeps its snapshots, while a
    // different quant or a re-converted model changes the size or the header and tail bytes.
    // Hashing the ends avoids reading all weights at startup.
    std::ifstream file(file_path, std::ios::binary);
    const size_t n = (size_t) std::min<uint64_t>(size, 1 << 20);
    std::vector<char> sample(2 * n);
    if (!file.read(sample.data(), n) || !file.seekg(size - n) || !file.read(sample.data() + n, n)) {
        throw std::runtime_error("cannot fingerprint disk cache model file");
    }
    return {
        {"size", size},
        {"sample", hash_sha256_hex(sample.data(), sample.size())},
    };
}

json cache_model_files(const std::string & path) {
    json result = json::array();
    if (path.empty()) {
        return result;
    }
    // Split GGUF names are standardized. Include every shard, not just the first.
    const std::string name = fs::u8path(path).filename().u8string();
    const std::string marker = "-00001-of-";
    const auto split = name.rfind(marker);
    if (split != std::string::npos && name.size() == split + marker.size() + 5 + 5 &&
            name.substr(name.size() - 5) == ".gguf") {
        const std::string count = name.substr(split + marker.size(), 5);
        if (count.find_first_not_of("0123456789") == std::string::npos) {
            const int n = std::stoi(count);
            if (n > 1) {
                const auto prefix = fs::u8path(path).parent_path() / fs::u8path(name.substr(0, split));
                for (int i = 0; i < n; ++i) {
                    result.push_back(cache_file_identity(prefix.u8string() + string_format("-%05d-of-%05d.gguf", i + 1, n)));
                }
                return result;
            }
        }
    }
    result.push_back(cache_file_identity(path));
    return result;
}

} // namespace

std::string server_cache_model_key(const common_params & params, llama_context * ctx) {
    if (params.model.path.empty()) {
        throw std::runtime_error("disk cache requires a resolved model file path");
    }
    // Only settings that change the stored KV values or the token sequence belong here.
    // Context size, batch sizes and the build do not: the native loader validates the state
    // version and cache layout, n_tokens is checked against n_ctx, and a snapshot that still
    // fails to restore ends its request with an error.
    (void) ctx;
    json data = {
        {"version", CACHE_VERSION}, {"state_version", LLAMA_STATE_SEQ_VERSION},
        {"model", cache_model_files(params.model.path)},
        {"projector", cache_model_files(params.mmproj.path)},
        {"draft", cache_model_files(params.speculative.draft.mparams.path)},
        {"type_k", params.cache_type_k}, {"type_v", params.cache_type_v},
        {"flash_attn", params.flash_attn_type},
        {"draft_type_k", params.speculative.draft.cache_type_k}, {"draft_type_v", params.speculative.draft.cache_type_v},
        {"rope", json::array({params.rope_scaling_type, params.rope_freq_base, params.rope_freq_scale})},
        {"yarn", json::array({params.yarn_ext_factor, params.yarn_attn_factor, params.yarn_beta_fast, params.yarn_beta_slow, params.yarn_orig_ctx})},
        {"swa_full", params.swa_full}, {"attention", params.attention_type},
        {"control_layers", json::array({params.control_vector_layer_start, params.control_vector_layer_end})},
    };
    if (params.cache_type_k == GGML_TYPE_MXFP8) {
        // bump when DeepSeek-V4.1's reference KV encoding changes (window MXFP8 + compressed NVFP4/E8M0)
        data["dsv4_kv_fmt"] = 2;
    }
    data["speculative"] = json::array();
    for (const auto type : params.speculative.types) {
        data["speculative"].push_back(type);
    }
    for (const auto & adapter : params.lora_adapters) {
        data["adapters"].push_back(cache_file_identity(adapter.path));
    }
    for (const auto & control : params.control_vectors) {
        data["control_vectors"].push_back(json::array({cache_file_identity(control.fname), control.strength}));
    }
    for (const auto & override : params.kv_overrides) {
        if (override.key[0] == 0) {
            continue;
        }
        json value;
        switch (override.tag) {
            case LLAMA_KV_OVERRIDE_TYPE_INT:   value = override.val_i64;  break;
            case LLAMA_KV_OVERRIDE_TYPE_FLOAT: value = override.val_f64;  break;
            case LLAMA_KV_OVERRIDE_TYPE_BOOL:  value = override.val_bool; break;
            case LLAMA_KV_OVERRIDE_TYPE_STR:   value = override.val_str;  break;
        }
        data["overrides"].push_back(json::array({override.key, override.tag, value}));
    }
    const auto text = data.dump();
    return hash_sha256_hex(text.data(), text.size());
}

std::string server_cache_adapter_key(const std::string & model_key, const std::vector<common_adapter_lora_info> & adapters) {
    json scales = json::array();
    for (const auto & adapter : adapters) {
        scales.push_back(adapter.scale);
    }
    const auto text = model_key + scales.dump();
    return hash_sha256_hex(text.data(), text.size());
}

size_t server_cache_reusable(const server_prompt & prompt, const server_tokens & input, llama_pos pos_min, int32_t n_swa, uint32_t swa_rollback_win) {
    const size_t n = prompt.tokens.get_common_prefix(input);
    if (n == 0 || pos_min < 0) {
        return 0;
    }
    size_t n_past = prompt.get_reuse((int32_t) n, n < input.size(), n_swa, pos_min).n_past;
    if (swa_rollback_win > 0 && n > n_past) {
        n_past = n;
    }
    // Prompt processing always evaluates at least one token to produce logits.
    return n_past == input.size() ? n_past - 1 : n_past;
}

size_t server_cache_effective_reuse(const server_prompt & prompt, const server_tokens & input, llama_pos pos_min, int32_t n_swa, uint32_t swa_rollback_win) {
    const size_t reuse = server_cache_reusable(prompt, input, pos_min, n_swa, swa_rollback_win);
    if (swa_rollback_win == 0) {
        return reuse;
    }
    const size_t ckpt = server_cache_reusable(prompt, input, pos_min, n_swa, 0);
    return reuse > ckpt + swa_rollback_win ? reuse - swa_rollback_win : ckpt;
}

size_t server_cache_saved_reuse(const server_prompt & prompt, const server_tokens & input, llama_pos pos_min, int32_t n_swa, uint32_t swa_rollback_win) {
    return server_cache_effective_reuse(prompt, input, cache_restored_pos_min(prompt, pos_min, n_swa), n_swa, swa_rollback_win);
}

bool server_cache_should_save(size_t n_input_cached, size_t n_reusable, size_t min_loss) {
    const size_t lost = n_input_cached - std::min(n_input_cached, n_reusable);
    return lost > 0 && lost >= min_loss;
}

server_disk_cache::server_disk_cache(const std::string & path, uint64_t requested_limit) : path(path), limit_bytes(0) {
#ifdef LLAMA_PLAYGROUND
    limit_bytes = requested_limit ? requested_limit : CACHE_LIMIT_DEFAULT;
    return;
#endif
    fs::create_directories(fs::u8path(path));
    const fs::path root = fs::u8path(path);
    cache_lock lock(root / ".lock");
    const fs::path config = root / "pool.json";
    if (fs::exists(config)) {
        const auto data = cache_read_json(config);
        if (data.at("version").get<uint32_t>() != CACHE_VERSION) {
            throw std::runtime_error("unsupported disk cache pool version");
        }
        limit_bytes = data.at("limit_bytes").get<uint64_t>();
        if (limit_bytes == 0 || (requested_limit != 0 && requested_limit != limit_bytes)) {
            throw std::runtime_error("--cache-disk-size differs from pool.json; stop the pool's servers before changing its limit");
        }
    } else {
        limit_bytes = requested_limit ? requested_limit : CACHE_LIMIT_DEFAULT;
        cache_write_json(root / "pool.json.tmp", {{"version", CACHE_VERSION}, {"limit_bytes", limit_bytes}});
        fs::rename(root / "pool.json.tmp", config);
        cache_sync_dir(root);
    }
    make_room(0);
}

bool server_disk_cache::make_room(uint64_t needed, const std::string & keep) {
#ifdef LLAMA_PLAYGROUND
    return false;
#endif
    if (needed > limit_bytes) {
        return false;
    }
    struct entry_info {
        fs::path path;
        uint64_t size;
        fs::file_time_type last_used;
    };
    std::vector<entry_info> entries;
    uint64_t total = 0;
    for (const auto & item : fs::directory_iterator(fs::u8path(path))) {
        if (!cache_entry_name(item.path().filename().string()) || !fs::is_directory(item.symlink_status())) {
            continue;
        }
        const auto entry = item.path();
        uint64_t size = cache_entry_size(entry);
        if (!cache_regular(entry / "meta.json")) {
            cache_lock lock(entry / ".lock", false);
            if (lock) {
                fs::remove_all(entry);
                continue;
            }
            // A reservation includes the full write, even while its file is empty.
            const auto reservation = cache_read_json(entry / "reservation.json");
            size = std::max(size, reservation.at("bytes").get<uint64_t>());
        } else if (entry.filename().string() != keep) {
            entries.push_back({entry, size, fs::last_write_time(entry / "meta.json")});
        }
        if (size > std::numeric_limits<uint64_t>::max() - total) {
            throw std::runtime_error("disk cache pool size overflow");
        }
        total += size;
    }
    std::sort(entries.begin(), entries.end(), [](const entry_info & a, const entry_info & b) {
        return a.last_used < b.last_used;
    });
    for (const auto & entry : entries) {
        if (total <= limit_bytes - needed) {
            break;
        }
        cache_lock lock(entry.path / ".lock", false);
        if (!lock) {
            continue;
        }
        fs::remove_all(entry.path);
        total -= entry.size;
    }
    return total <= limit_bytes - needed;
}

static fs::path cache_snapshot_path(const fs::path & root, const std::string & cache_key, const std::vector<char> & packed) {
    const auto identity = cache_key + ":" + hash_sha256_hex(packed.data(), packed.size());
    return root / hash_sha256_hex(identity.data(), identity.size());
}

// under the pool lock: a complete snapshot is there, it stays in use (LRU)
static bool cache_keep_snapshot(const fs::path & entry, const server_prompt & prompt) {
    if (!cache_regular(entry / "meta.json")) {
        return false;
    }
    try {
        const auto meta = cache_read_json(entry / "meta.json");
        if (cache_file_ok(entry / "state.bin") && fs::file_size(entry / "state.bin") == meta.at("state_bytes").get<uint64_t>()) {
            cache_read_prompt(entry, meta, prompt.tokens.has_mtmd);
            cache_touch(entry);
            cache_touch_checkpoints(prompt);
            return true;
        }
    } catch (const std::exception & error) {
        SRV_WRN("invalid disk cache entry: %s\n", error.what());
    }
    return false;
}

bool server_disk_cache::has(const std::string & cache_key, const server_prompt & prompt) {
#ifdef LLAMA_PLAYGROUND
    return false;
#endif
    const fs::path root = fs::u8path(path);
    cache_lock lock(root / ".lock");
    return cache_keep_snapshot(cache_snapshot_path(root, cache_key, prompt.tokens.serialize()), prompt);
}

bool server_disk_cache::save(const std::string & cache_key, const server_prompt & prompt, llama_pos pos_min, int32_t n_swa, uint64_t reserve_bytes,
                             const std::function<bool(const std::string &)> & write_state, uint32_t swa_rollback_win) {
#ifdef LLAMA_PLAYGROUND
    return false;
#endif
    if (cache_key.empty() || prompt.tokens.empty()) {
        return false;
    }
    const fs::path root = fs::u8path(path);
    fs::path entry;
    std::unique_ptr<cache_lock> entry_lock;
    try {
        // read before the pool lock is taken (the index takes it to read the pool)
        index_of(cache_key, prompt.tokens.has_mtmd);
        const auto packed = prompt.tokens.serialize();
        if (packed.size() > CACHE_PROMPT_LIMIT || reserve_bytes > limit_bytes || 2 * packed.size() > limit_bytes - reserve_bytes) {
            SRV_WRN("%s", "disk cache snapshot exceeds pool or metadata limit, skipping\n");
            return false;
        }
        reserve_bytes += 2 * packed.size();
        entry = cache_snapshot_path(root, cache_key, packed);
        {
            cache_lock lock(root / ".lock");
            if (fs::exists(entry)) {
                if (cache_keep_snapshot(entry, prompt)) {
                    return true;
                }
                cache_lock abandoned(entry / ".lock", false);
                if (!abandoned) {
                    return false;
                }
                fs::remove_all(entry);
            }
            if (!make_room(reserve_bytes)) {
                SRV_WRN("%s", "disk cache pool has no room for snapshot, skipping\n");
                return false;
            }
            fs::create_directory(entry);
            entry_lock = std::make_unique<cache_lock>(entry / ".lock");
            cache_write_json(entry / "reservation.json", {{"bytes", reserve_bytes}});
        }
        {
            std::ofstream file(entry / "prompt.bin", std::ios::binary);
            file.write(packed.data(), packed.size());
            file.close();
            if (!file || !write_state((entry / "state.bin").u8string())) {
                throw std::runtime_error("cannot write disk cache snapshot");
            }
            cache_sync_file(entry / "prompt.bin");
            cache_sync_file(entry / "state.bin");
        }
        // the checkpoints are entries of the pool (save_checkpoint()), one that is not on the disk is not listed
        json checkpoints = json::array();
        for (const auto & checkpoint : prompt.checkpoints) {
            if (!checkpoint->file.empty()) {
                checkpoints.push_back(json::array({checkpoint->n_tokens, checkpoint->pos_min, checkpoint->pos_max,
                    fs::u8path(checkpoint->file).parent_path().filename().u8string()}));
            }
        }
        cache_touch_checkpoints(prompt);
        cache_write_json(entry / "meta.json.tmp", {
            {"version", CACHE_VERSION}, {"cache_key", cache_key},
            {"n_tokens", prompt.tokens.size()}, {"pos_min", pos_min}, {"checkpoints", checkpoints},
            {"state_bytes", fs::file_size(entry / "state.bin")},
        });
        // The entry directory and its file names must be durable before it is published.
        cache_sync_dir(entry);
        cache_sync_dir(root);
        {
            cache_lock lock(root / ".lock");
            // No partially written state is visible to readers.
            fs::remove(entry / "reservation.json");
            fs::rename(entry / "meta.json.tmp", entry / "meta.json");
            cache_touch(entry); // (its parts: later than itself)
            // Publish durably before any superseded snapshot is removed below.
            cache_sync_dir(entry);
            // A continuation replaces older snapshots only when it can still resume them.
            // (the checkpoint entries they listed stay, the new snapshot or the LRU decides on them)
            for (const auto & e : index_of(cache_key, prompt.tokens.has_mtmd)) {
                const auto & older = *e;
                const fs::path dir = root / older.name;
                if (!fs::exists(dir)) {
                    index_drop(cache_key, older.name); // removed by the LRU
                    continue;
                }
                // (nor the one of the system prompt alone: other chats start there without loading all of this one)
                if (dir == entry || older.prompt.tokens.size() >= prompt.tokens.size() || (int64_t) older.prompt.tokens.size() == prompt.n_system ||
                        prompt.tokens.get_common_prefix(older.prompt.tokens) != older.prompt.tokens.size() ||
                        server_cache_reusable(prompt, older.prompt.tokens, cache_restored_pos_min(prompt, pos_min, n_swa), n_swa, swa_rollback_win) + 1 < older.prompt.tokens.size()) {
                    continue;
                }
                cache_lock older_lock(dir / ".lock", false);
                if (older_lock) {
                    fs::remove_all(dir);
                    index_drop(cache_key, older.name);
                }
            }
            if (!make_room(0, entry.filename().string())) {
                fs::remove_all(entry);
                return false;
            }
        }
        {
            auto e = std::make_shared<index_entry>();
            e->name        = entry.filename().string();
            // the checkpoints as the snapshot lists them: their files (not the RAM of a checkpoint still being written)
            e->prompt.tokens = prompt.tokens.clone();
            for (const auto & checkpoint : prompt.checkpoints) {
                if (!checkpoint->file.empty()) {
                    auto ck = std::make_shared<common_prompt_checkpoint>();
                    ck->n_tokens = checkpoint->n_tokens;
                    ck->pos_min  = checkpoint->pos_min;
                    ck->pos_max  = checkpoint->pos_max;
                    ck->file     = checkpoint->file;
                    e->prompt.checkpoints.push_back(std::move(ck));
                }
            }
            e->pos_min     = pos_min;
            e->state_bytes = fs::file_size(entry / "state.bin");
            index_drop(cache_key, e->name);
            std::lock_guard<std::mutex> lock(index_mtx);
            index[cache_key].push_back(std::move(e));
        }
        SRV_INF("disk cache saved %zu tokens (%.3f MiB)\n", prompt.tokens.size(), cache_entry_size(entry) / (1024.0 * 1024.0));
        return true;
    } catch (const std::exception & error) {
        SRV_WRN("disk cache save failed: %s\n", error.what());
        if (entry_lock) {
            try {
                cache_lock lock(root / ".lock");
                fs::remove_all(entry);
            } catch (const std::exception & cleanup_error) {
                SRV_WRN("disk cache cleanup failed: %s\n", cleanup_error.what());
            }
        }
        return false;
    }
}

void server_disk_cache::index_drop(const std::string & cache_key, const std::string & name) {
    std::lock_guard<std::mutex> lock(index_mtx);
    auto & entries = index[cache_key];
    entries.erase(std::remove_if(entries.begin(), entries.end(), [&](const auto & e) { return e->name == name; }), entries.end());
}

server_disk_cache::index_entries server_disk_cache::index_of(const std::string & cache_key, bool has_mtmd) {
    {
        std::lock_guard<std::mutex> lock(index_mtx);
        const auto it = index.find(cache_key);
        if (it != index.end()) {
            return it->second;
        }
    }
    index_entries entries;
    const fs::path root = fs::u8path(path);
    cache_lock lock(root / ".lock");
    for (const auto & item : fs::directory_iterator(root)) {
        const auto entry = item.path();
        if (!cache_entry_name(entry.filename().string()) || !fs::is_directory(item.symlink_status()) ||
                !cache_regular(entry / "meta.json") || !cache_regular(entry / "state.bin")) {
            continue;
        }
        try {
            const auto meta = cache_read_json(entry / "meta.json");
            if (meta.at("version").get<uint32_t>() != CACHE_VERSION || meta.at("cache_key").get<std::string>() != cache_key) {
                continue;
            }
            auto e = std::make_shared<index_entry>();
            e->name        = entry.filename().string();
            e->prompt      = cache_read_prompt(entry, meta, has_mtmd);
            e->pos_min     = meta.at("pos_min").get<llama_pos>();
            e->state_bytes = meta.at("state_bytes").get<uint64_t>();
            entries.push_back(std::move(e));
        } catch (const std::exception & error) {
            SRV_WRN("ignoring disk cache entry '%s': %s\n", entry.filename().u8string().c_str(), error.what());
        }
    }
    std::lock_guard<std::mutex> index_lock(index_mtx);
    return index.emplace(cache_key, std::move(entries)).first->second;
}

size_t server_disk_cache::best_reuse(const std::string & cache_key, const server_tokens & input, size_t n_ctx, bool has_mtmd, int32_t n_swa, uint32_t swa_rollback_win) {
    size_t res = 0;
    for (const auto & e : index_of(cache_key, has_mtmd)) {
        if (e->prompt.tokens.size() <= n_ctx) {
            res = std::max(res, server_cache_saved_reuse(e->prompt, input, e->pos_min, n_swa, swa_rollback_win));
        }
    }
    return res;
}

bool server_disk_cache::load(const std::string & cache_key, const server_tokens & input, size_t n_ctx, bool has_mtmd,
                             int32_t n_swa, size_t min_reuse, size_t n_reusable,
                             const std::function<void(const std::string &, const server_prompt &)> & read_state, uint32_t swa_rollback_win) {
    const fs::path root = fs::u8path(path);
    const size_t n_live_eff = n_reusable;
    while (true) {
        const auto entries = index_of(cache_key, has_mtmd);
        // the snapshots that save more than the live slot, best first (ties: the longer reuse, then the smaller one)
        struct candidate {
            std::shared_ptr<index_entry> e;
            size_t eff;
            size_t reuse;
        };
        std::vector<candidate> best;
        for (const auto & e : entries) {
            const auto & prompt = e->prompt;
            if (prompt.tokens.size() <= n_live_eff || prompt.tokens.size() < min_reuse || prompt.tokens.size() > n_ctx) {
                continue;
            }
            const llama_pos pos_min = cache_restored_pos_min(prompt, e->pos_min, n_swa);
            const size_t eff = server_cache_effective_reuse(prompt, input, pos_min, n_swa, swa_rollback_win);
            if (eff > n_live_eff && eff >= min_reuse) {
                best.push_back({e, eff, server_cache_reusable(prompt, input, pos_min, n_swa, swa_rollback_win)});
            }
        }
        std::sort(best.begin(), best.end(), [](const candidate & a, const candidate & b) {
            return a.eff != b.eff ? a.eff > b.eff : a.reuse != b.reuse ? a.reuse > b.reuse : a.e->prompt.tokens.size() < b.e->prompt.tokens.size();
        });
        bool rerank = false;
        for (const auto & c : best) {
            const fs::path entry = root / c.e->name;
            std::unique_ptr<cache_lock> entry_lock;
            {
                cache_lock lock(root / ".lock");
                // removed by another pool instance (LRU), or broken on the disk
                if (!cache_regular(entry / "meta.json") || !cache_regular(entry / "state.bin") ||
                        fs::file_size(entry / "state.bin") != c.e->state_bytes) {
                    index_drop(cache_key, c.e->name);
                    continue;
                }
                if (!cache_state_header_ok(entry / "state.bin") || !cache_file_ok(entry / "state.bin")) {
#ifndef LLAMA_PLAYGROUND
                    SRV_WRN("removing disk cache entry '%s': invalid state header, or a part is gone\n", entry.filename().u8string().c_str());
                    cache_lock invalid(entry / ".lock", false);
                    if (invalid) {
                        fs::remove_all(entry);
                    }
#endif
                    index_drop(cache_key, c.e->name);
                    continue;
                }
                // a checkpoint entry the LRU removed: the snapshot resumes from its other checkpoints, rank it again
                auto & ckpts = c.e->prompt.checkpoints;
                const size_t n_ckpts = ckpts.size();
                ckpts.remove_if([](const auto & ckpt) { return !cache_file_ok(fs::u8path(ckpt->file)); });
                if (ckpts.size() != n_ckpts) {
                    rerank = true;
                    break;
                }
                entry_lock = std::make_unique<cache_lock>(entry / ".lock", false, false);
                if (!*entry_lock) {
                    continue;
                }
                cache_touch(entry);
                cache_touch_checkpoints(c.e->prompt);
            }
            read_state(server_cache_file((entry / "state.bin").u8string()).path(), c.e->prompt);
            SRV_INF("disk cache restored a prefix of %zu tokens (%zu saved net of replay)\n", c.reuse, c.eff);
            return true;
        }
        if (!rerank) {
            return false;
        }
    }
}

std::string server_disk_cache::save_checkpoint(const std::string & cache_key, const std::vector<char> & prefix, uint64_t bytes,
                                               const std::function<bool(const std::string &)> & write) {
    const auto identity = cache_key + ":ckpt:" + hash_sha256_hex(prefix.data(), prefix.size());
    return save_entry(hash_sha256_hex(identity.data(), identity.size()), CACHE_CKPT_FILE,
        json {{"version", CACHE_VERSION}, {"cache_key", cache_key}, {"checkpoint", true}}.dump(), bytes, write);
}

std::string server_disk_cache::save_entry(const std::string & name, const char * file_name, const std::string & meta, uint64_t bytes,
                                          const std::function<bool(const std::string &)> & write) {
#ifdef LLAMA_PLAYGROUND
    return "";
#endif
    const fs::path root = fs::u8path(path);
    fs::path entry;
    std::unique_ptr<cache_lock> entry_lock;
    try {
        entry = root / name;
        const fs::path file = entry / file_name;
        bytes += 4096;
        {
            cache_lock lock(root / ".lock");
            if (fs::exists(entry)) {
                if (cache_regular(entry / "meta.json") && cache_file_ok(file)) {
                    cache_touch(entry);
                    return file.u8string();
                }
                // being written (the same one of another slot), or abandoned
                cache_lock abandoned(entry / ".lock", false);
                if (!abandoned) {
                    return "";
                }
                fs::remove_all(entry);
            }
            if (!make_room(bytes)) {
                SRV_WRN("%s", "disk cache pool has no room for a checkpoint or a part, skipping\n");
                return "";
            }
            fs::create_directory(entry);
            entry_lock = std::make_unique<cache_lock>(entry / ".lock");
            cache_write_json(entry / "reservation.json", {{"bytes", bytes}});
        }
        if (!write(file.u8string())) {
            throw std::runtime_error("cannot write the file");
        }
        cache_sync_file(file);
        cache_write_json(entry / "meta.json.tmp", json::parse(meta));
        cache_sync_dir(entry);
        cache_sync_dir(root);
        {
            cache_lock lock(root / ".lock");
            fs::remove(entry / "reservation.json");
            fs::rename(entry / "meta.json.tmp", entry / "meta.json");
            cache_touch(entry);
            cache_sync_dir(entry);
        }
        return file.u8string();
    } catch (const std::exception & error) {
        SRV_WRN("disk cache entry save failed: %s\n", error.what());
        if (entry_lock) {
            try {
                cache_lock lock(root / ".lock");
                fs::remove_all(entry);
            } catch (const std::exception & cleanup_error) {
                SRV_WRN("disk cache cleanup failed: %s\n", cleanup_error.what());
            }
        }
        return "";
    }
}

//
// parts
//

void server_cache_blob::copy(char * dst, size_t offset, size_t n) const {
    for (const auto & [data, len] : pieces) {
        if (n == 0) {
            return;
        }
        if (offset >= len) {
            offset -= len;
            continue;
        }
        const size_t cur = std::min(n, len - offset);
        memcpy(dst, data + offset, cur);
        dst   += cur;
        n     -= cur;
        offset = 0;
    }
    GGML_ASSERT(n == 0);
}

server_cache_split server_disk_cache::save_parts(const server_cache_blob & blob) {
    server_cache_split res;
#if defined(__linux__) && !defined(LLAMA_PLAYGROUND)
    // the tensors with as many rows are cut at the same ones. where: only by the size of a row, so that they do not move as a chat grows
    std::map<size_t, std::vector<server_cache_blob::run>> groups;
    for (auto run : blob.runs) {
        if (run.size > 0) {
            run.row = run.row == 0 || run.size % run.row != 0 ? run.size : run.row;
            groups[run.size/run.row].push_back(run);
        }
    }
    std::vector<char> buf;
    for (const auto & [n_rows, runs] : groups) {
        size_t row = 0;
        for (const auto & run : runs) {
            row += run.row;
        }
        size_t n = 1;
        while (2*n*row <= part_size) {
            n *= 2;
        }
        if (n*row < part_size/4) {
            continue;
        }
        for (size_t i = 0; (i + 1)*n <= n_rows; ++i) {
            buf.resize(n*row);
            size_t at = 0;
            for (const auto & run : runs) {
                blob.copy(buf.data() + at, run.offset + i*n*run.row, n*run.row);
                at += n*run.row;
            }
            const auto hash = XXH3_128bits(buf.data(), buf.size());
            const uint64_t id[3] = { hash.low64, hash.high64, buf.size() };
            const auto name = hash_sha256_hex(id, sizeof(id));
            if (save_entry(name, CACHE_PART_FILE, json {{"version", CACHE_VERSION}, {"part", true}}.dump(), buf.size(), [&](const std::string & path) {
                    std::ofstream file(path, std::ios::binary | std::ios::trunc);
                    file.write(buf.data(), buf.size());
                    file.close();
                    return (bool) file;
                }).empty()) {
                return {};
            }
            for (const auto & run : runs) {
                res.segs.push_back({ run.offset + i*n*run.row, n*run.row, (int64_t) res.parts.size() });
            }
            res.parts.push_back(name);
        }
    }
    if (res.parts.empty()) {
        return res;
    }
    // the rest stays in the file
    std::sort(res.segs.begin(), res.segs.end(), [](const auto & a, const auto & b) { return a.offset < b.offset; });
    uint64_t at = 0;
    const size_t n_segs = res.segs.size();
    for (size_t i = 0; i <= n_segs; ++i) {
        const uint64_t next = i < n_segs ? res.segs[i].offset : blob.size;
        if (next > at) {
            res.segs.push_back({ at, next - at, -1 });
            res.size_file += next - at;
        }
        at = i < n_segs ? next + res.segs[i].size : next;
    }
    std::sort(res.segs.begin(), res.segs.end(), [](const auto & a, const auto & b) { return a.offset < b.offset; });
    res.size_file += res.segs.size()*sizeof(res.segs[0]) + res.parts.size()*64 + 64;
#else
    (void) blob;
#endif
    return res;
}

bool server_disk_cache::write_file(const std::string & path, const server_cache_blob & blob, const server_cache_split & split) {
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    if (split.parts.empty()) {
        for (const auto & [data, n] : blob.pieces) {
            file.write(data, n);
        }
    } else {
        const cache_split_header header = { CACHE_SPLIT_MAGIC, CACHE_SPLIT_VERSION, blob.size, (uint32_t) split.parts.size(), (uint32_t) split.segs.size() };
        file.write((const char *) &header, sizeof(header));
        for (const auto & name : split.parts) {
            file.write(name.data(), 64);
        }
        file.write((const char *) split.segs.data(), split.segs.size()*sizeof(split.segs[0]));
        std::vector<char> buf;
        for (const auto & seg : split.segs) {
            if (seg.part < 0) {
                buf.resize(seg.size);
                blob.copy(buf.data(), seg.offset, seg.size);
                file.write(buf.data(), seg.size);
            }
        }
    }
    file.close();
    return (bool) file;
}

server_cache_file::server_cache_file(const std::string & path) : path_whole(path) {
#if defined(__linux__)
    cache_split_header header;
    const auto parts = cache_parts_of(fs::u8path(path), &header);
    if (parts.empty()) {
        return;
    }
    std::ifstream file(fs::u8path(path), std::ios::binary);
    file.seekg(sizeof(header) + parts.size()*64);
    std::vector<server_cache_split::seg> segs(header.n_segs);
    if (!file.read((char *) segs.data(), segs.size()*sizeof(segs[0]))) {
        throw std::runtime_error("cannot read the parts of a disk cache file");
    }
    fd = memfd_create("llama-kv", MFD_CLOEXEC);
    void * map = fd >= 0 && ftruncate(fd, header.size) == 0 ? mmap(nullptr, header.size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0) : MAP_FAILED;
    bool ok = map != MAP_FAILED;
    std::vector<std::ifstream> from;
    for (const auto & name : parts) {
        from.emplace_back(fs::u8path(path).parent_path().parent_path() / name / CACHE_PART_FILE, std::ios::binary);
    }
    // (part after part, each of them is in order)
    std::stable_sort(segs.begin(), segs.end(), [](const auto & a, const auto & b) { return a.part < b.part; });
    for (const auto & seg : segs) {
        auto & src = seg.part < 0 ? file : from.at(seg.part);
        ok = ok && seg.offset <= header.size && seg.size <= header.size - seg.offset && src.read((char *) map + seg.offset, seg.size);
    }
    if (map != MAP_FAILED) {
        munmap(map, header.size);
    }
    if (!ok) {
        if (fd >= 0) {
            close(fd);
        }
        throw std::runtime_error("cannot read a part of a disk cache file");
    }
    path_whole = "/proc/self/fd/" + std::to_string(fd);
#endif
}

server_cache_file::~server_cache_file() {
#if defined(__linux__)
    if (fd >= 0) {
        close(fd);
    }
#endif
}
