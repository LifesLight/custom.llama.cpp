#pragma once

#ifndef LLAMA_PLAYGROUND
#error "only for llama-server-playground"
#endif

#include "common.h"
#include "server-common.h"
#include "server-task.h"

#include <array>
#include <atomic>
#include <functional>
#include <memory>
#include <vector>

// The playground: the first prompt that arrives is processed as always and stays in its slot. Its sender gets an error, as does
// everybody else from then on. The page (--playground-port) generates answers from it with edits of the model (llama-playground.h),
// as often as wanted, until its stop button ends the process.
//
// Nothing here writes a file: the disk cache and the learned state files are only read.
struct server_playground {
    static server_playground & get();

    // main() of llama-server-playground: runs the server in a child process that cannot change files. when it ends, for
    // whatever reason, llama-server is started again if it had started this process
    static int run(int argc, char ** argv);

    // before the model is loaded: one slot, no drafts, no state files
    void patch(common_params & params);
    // the drafts as they were, they are part of the key of the disk cache
    common_params_speculative speculative;

    bool start(const common_params & params);
    void stop();

    // a request that arrives while the model is loaded, in its HTTP thread: the first prompt waits until ready, true if it is
    bool hold(const std::string & path, const std::atomic<bool> & ready);

    //
    // for the server context, in its main thread
    //

    struct host {
        llama_context *           ctx         = nullptr;
        const std::atomic<bool> * terminating = nullptr;
        std::function<void()>     wake;  // update_slots() runs soon, from any thread
        std::function<void()>     clear; // forgets the prompt of the slot
    };
    void attach(host h);

    // a task of the queue: nullptr, or why it is declined. the prompt to record gives its last token to the playground
    const char * take(server_task & task);
    void progress(int n, int n_total);
    // a request gets an error: if it is the one to record, the next one is recorded
    void failed(int id_task, const std::string & error);
    // the page wants another prompt than the one that is processed
    bool dropped();
    // an image of the prompt, as it is needed to compute the prompt again
    struct media {
        size_t                                                  start = 0; // its first token
        std::vector<std::array<llama_pos, GGML_MROPE_SECTIONS>> pos;       // of its tokens
        llama_pos                                               pos_end = 0;
        std::shared_ptr<const std::vector<float>>               embd;      // of its tokens
    };
    // the prompt is in the KV of sequence 0. it can be computed again if images has all of its images
    void lock(const server_tokens & tokens, std::vector<media> images);
    bool locked() const;
    // the work of the page in place of the slots, true if there is more
    bool step();

private:
    server_playground();
    ~server_playground();

    struct impl;
    std::unique_ptr<impl> pimpl;
};
