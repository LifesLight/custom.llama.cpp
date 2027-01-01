#pragma once

#include "server-slot-sched.h"

#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

// Same rollback rules as prompt processing (server_prompt::get_reuse), without changing the context.
// n_swa: as for get_reuse, 0 with a recurrent or hybrid memory, whose state holds one position only
// swa_rollback_win: exact SWA replay window (> 0 allows rollback across full shared prefix without checkpoints)
size_t server_cache_reusable(const server_prompt & prompt, const server_tokens & input, llama_pos pos_min, int32_t n_swa, uint32_t swa_rollback_win = 0);
size_t server_cache_effective_reuse(const server_prompt & prompt, const server_tokens & input, llama_pos pos_min, int32_t n_swa, uint32_t swa_rollback_win = 0);
// the same of a snapshot, pos_min: when it was saved
size_t server_cache_saved_reuse(const server_prompt & prompt, const server_tokens & input, llama_pos pos_min, int32_t n_swa, uint32_t swa_rollback_win = 0);
bool server_cache_should_save(size_t n_input_cached, size_t n_reusable, size_t min_loss);
std::string server_cache_model_key(const common_params & params, llama_context * ctx);
std::string server_cache_adapter_key(const std::string & model_key, const std::vector<common_adapter_lora_info> & adapters);

// what goes into a file: pieces of memory, and where the rows of tensors are in it
struct server_cache_blob {
    struct run {
        size_t offset;
        size_t size;
        size_t row;
    };
    std::vector<std::pair<const char *, size_t>> pieces;
    std::vector<run> runs;
    size_t size = 0;

    void add(const void * data, size_t n) { // (stays where it is)
        pieces.emplace_back((const char *) data, n);
        size += n;
    }

    template <typename T>
    void add_value(const T & value) {
        values.emplace_back((const char *) &value, sizeof(value));
        add(values.back().data(), sizeof(value));
    }

    void copy(char * dst, size_t offset, size_t n) const;

private:
    std::deque<std::string> values;
};

// a blob without the rows that are parts of their own in the pool (server_disk_cache::save_parts)
struct server_cache_split {
    struct seg {
        uint64_t offset;
        uint64_t size;
        int64_t  part; // -1: in the file
    };
    std::vector<std::string> parts;
    std::vector<seg>         segs;
    uint64_t                 size_file = 0;
};

// a file of the pool as it was before the parts were taken out, put together in RAM. throws if it cannot be read
class server_cache_file {
public:
    explicit server_cache_file(const std::string & path);
    ~server_cache_file();
    server_cache_file(const server_cache_file &) = delete;
    server_cache_file & operator=(const server_cache_file &) = delete;

    const std::string & path() const { return path_whole; }

private:
    std::string path_whole;
    int         fd = -1;
};

// save() and save_checkpoint() may run on another thread than the rest
class server_disk_cache {
public:
    // A zero limit adopts the pool's limit, or creates a 64 GiB pool.
    server_disk_cache(const std::string & path, uint64_t limit_bytes = 0);

    bool save(const std::string & cache_key, const server_prompt & prompt, llama_pos pos_min, int32_t n_swa, uint64_t reserve_bytes,
              const std::function<bool(const std::string &)> & write_state, uint32_t swa_rollback_win = 0);

    // the state of these tokens is saved already: it stays in use (LRU), as if it was saved again
    bool has(const std::string & cache_key, const server_prompt & prompt);

    // read_state gets the state file and the prompt of the entry, whose checkpoints name their files on the pool.
    // false: no entry helps. A failure throws
    bool load(const std::string & cache_key, const server_tokens & input, size_t n_ctx, bool has_mtmd,
              int32_t n_swa, size_t min_reuse, size_t n_reusable,
              const std::function<void(const std::string &, const server_prompt &)> & read_state, uint32_t swa_rollback_win = 0);

    // A context checkpoint is an entry of its own, named by its key and the tokens before it, so an equal checkpoint
    // (the same system prompt in another chat) is written once. The slot snapshots list the checkpoint entries they
    // resume from instead of holding their data, and keep them in use (LRU). Returns the checkpoint file, empty if it
    // could not be written.
    std::string save_checkpoint(const std::string & cache_key, const std::vector<char> & prefix, uint64_t bytes,
              const std::function<bool(const std::string &)> & write);

    // A chat that goes on has the same rows as before, and new ones. Every so many rows of a blob are a part: an entry named by its content,
    // so a part that is there is not written again, whichever file it is of. The files that list a part keep it in use (LRU)
    server_cache_split save_parts(const server_cache_blob & blob);
    size_t part_size = 64ull << 20; // at most, of more than one row
    static bool write_file(const std::string & path, const server_cache_blob & blob, const server_cache_split & split);

    // reads the snapshots of a cache key into the index now, not on the first request
    void prepare(const std::string & cache_key, bool has_mtmd) { index_of(cache_key, has_mtmd); }

    // the prompts of the snapshots
    void each_prompt(const std::string & cache_key, bool has_mtmd, const std::function<void(const server_prompt &)> & fn) {
        for (const auto & e : index_of(cache_key, has_mtmd)) {
            fn(e->prompt);
        }
    }

    // the most tokens that load() would save, 0: no entry helps
    size_t best_reuse(const std::string & cache_key, const server_tokens & input, size_t n_ctx, bool has_mtmd, int32_t n_swa, uint32_t swa_rollback_win = 0);

    uint64_t limit() const { return limit_bytes; }

private:
    std::string path;
    uint64_t limit_bytes;

    // The snapshots of a cache key, read once (on its first save or load): a load compares the prompt with the tokens
    // in RAM (4 bytes a token, next to the state of the snapshot on disk) instead of reading every snapshot of the pool.
    // An entry another pool instance removed is dropped when it is picked; one it added later is not seen.
    struct index_entry {
        std::string   name;
        server_prompt prompt;
        llama_pos     pos_min     = -1;
        uint64_t      state_bytes = 0;
    };
    using index_entries = std::vector<std::shared_ptr<index_entry>>;
    std::mutex index_mtx;
    std::unordered_map<std::string, index_entries> index; // guarded by index_mtx

    // the entries as they are now, read from the pool the first time (not under the pool lock)
    index_entries index_of(const std::string & cache_key, bool has_mtmd);
    void index_drop(const std::string & cache_key, const std::string & name);

    // an entry that is a single file: its path, also if it is there already. empty: it could not be written
    std::string save_entry(const std::string & name, const char * file_name, const std::string & meta, uint64_t bytes,
              const std::function<bool(const std::string &)> & write);

    // Called under the pool lock. Busy readers/writers cannot be evicted.
    bool make_room(uint64_t needed, const std::string & keep = "");
};
