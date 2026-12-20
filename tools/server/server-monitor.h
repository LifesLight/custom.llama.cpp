#pragma once

#include "llama.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>

struct common_params;

// the live monitor: a second HTTP listener (--monitor-port) with one page, GET /api/layout and the SSE feed
// GET /api/stream?topics=timeline,experts of the llama_monitor_* events (GET /api/topics changes them). shapes, counts, sizes and timings only
class server_monitor {
public:
    // nothing is recorded or polled while no page is connected

    using ctx_fn      = std::function<void(llama_context * ctx, uint64_t generation, bool suspended)>;
    // runs fn on the context of the model, which cannot be destroyed meanwhile. false if there is none
    using with_ctx_fn = std::function<bool(const ctx_fn & fn)>;

    // the prompt pass times of the planner (GET /api/prefill), JSON
    using prefill_fn  = std::function<std::string()>;

    server_monitor(const common_params & params, with_ctx_fn with_ctx, prefill_fn prefill);
    ~server_monitor();

    bool start();
    void stop();

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};
