#pragma once

#include "ggml-backend.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

// LLAMA_WEIGHT_RING: the weights that are always on a GPU (all but the experts) can give most of their memory to a large prompt pass.
// the layers of a device then take turns in the memory of a few of them: a thread reads the next one from the model file while the GPU
// computes. the addresses stay, so the graphs are the same with and without it
//
// a group: the tensors of one layer in one buffer. which of them take turns is known after the prompt graphs were seen (use()): a
// layer that they do not read stays in place, the layer of an MTP draft belongs to the graphs of another context
struct llama_weight_ring {
    llama_weight_ring();
    ~llama_weight_ring();

    // a buffer whose memory can be shared, with the tensors of ctx in it. nullptr if the device has none
    static ggml_backend_buffer_t alloc(ggml_context * ctx, ggml_backend_buffer_type_t buft);

    // a loaded tensor of such a buffer and where its data is in a file. path empty: not known, its layer stays in place
    void add(ggml_tensor * t, int il, const std::string & path, size_t offs);

    // the visits of a prompt graph (reserved in sched). false: it cannot run so, the weights stay in place for good
    bool use(ggml_backend_sched_t sched);
    // all prompt graphs were seen: which layer gets which memory
    void plan();
    bool planned() const;

    // the memory of a device that it frees while it is on, and what of it is needed again before anything but a prompt pass runs
    size_t gain   (ggml_backend_dev_t dev) const;
    size_t missing(ggml_backend_dev_t dev) const;

    bool on() const;
    // nothing is computed on the devices meanwhile
    void start();
    // all weights are in place again. false: there is no memory for them, or they cannot be read (it stays on)
    bool stop();

    // for the scheduler of any context that computes while it is on
    const ggml_backend_sched_weights * callbacks() const;

    // how long the passes waited for weights so far, and the time that the starts and the stops took
    int64_t waited_us() const;
    int64_t start_us() const;
    int64_t stop_us() const;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};
