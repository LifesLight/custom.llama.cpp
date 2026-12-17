#pragma once

#include "ggml-backend.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

struct llama_model;
class llama_moe_stream;

struct llama_moe_hot_params {
    size_t   headroom;        // VRAM left free on each GPU after the banks are allocated
    uint64_t update_interval; // processed tokens between replacement checks, 0 = contents fixed for the phase
    size_t   update_bytes;    // GPU upload + download bytes planned per replacement check
    size_t   inflight_bytes;  // bytes of the transfers in progress at a time
    bool     verify;          // read every upload back and compare it with its source
    bool     spill;           // an expert can be on another GPU than its layer (else only on the GPU of its layer)
    bool     layers;          // whole layers first: a layer with all its experts in the tier runs without the CPU
    size_t   max_bytes;       // the most bytes of banks on a GPU, 0 = no limit
    bool     shrinkable;      // the banks can give back memory (sparse device buffers): shrink, regrow
};

// a GPU tier for the experts of the MoE stream during decode: the most used streamed experts are executed from
// banks on the GPUs, the others keep the CPU path of the stream. the banks are allocated once per small-batch
// phase, one bank per weight layout (role, type, shape) and device, and the GGUF stays the backing store of every
// expert: the banks are released without copies
//
// the contents change without stopping decode: a thread per GPU copies the experts on its own stream while the
// batches are computed, and the maps of the graph (which expert is in which slot) only change between batches:
// - an expert is published once its upload completed
// - an expert that leaves keeps its slot until it was downloaded into the RAM slot reserved for it (if it has no RAM
//   copy); its slot is written again once the graphs computed before it left are done (an event of the compute stream)
class llama_moe_hot {
public:
    // the banks and the GPU branches of each layer are planned with the most used experts of the stream, which are
    // then uploaded in the background; call between graphs
    llama_moe_hot(const llama_model & model, const std::vector<ggml_backend_t> & backends,
            llama_moe_stream & stream, const llama_moe_hot_params & params);
    ~llama_moe_hot();

    bool empty() const;
    bool warming() const;
    int  n_devices() const;
    ggml_backend_t backend(int device) const;
    // the GPU backend that owns layer il, nullptr if the layer is not on a GPU in the tier
    ggml_backend_t home_backend(int il) const;

    // the layer has a GPU branch, on the device or on any device (-1). a branch stays once opened
    bool has_layer(int il, int device = -1) const;
    // the expert is in the tier (on any device)
    bool contains(int il, int expert) const;

    // the bank of the device with the layout of the expert tensor w, nullptr if none
    ggml_tensor * bank(const ggml_tensor * w, int device) const;

    // the bank slots on the device of the selected experts [k, n]: the slot of the experts it holds, -1 for the others
    ggml_tensor * build_ids(ggml_context * ctx, ggml_tensor * selected, int il, int device) const;

    // all the experts of the layer are in the tier (on any devices): the layer needs no CPU part. it changes only in
    // tick and drain, which then report a topology change
    bool complete(int il) const;
    // the experts of the layer that the device holds
    int  n_held(int il, int device) const;
    // build_ids computed on the device, from its copy of the slots of the layer: selected [k, n] must be contiguous
    ggml_tensor * build_ids_device(ggml_context * ctx, ggml_tensor * selected, int il, int device) const;

    // routing observations from the CPU path of the stream
    void begin_batch();
    // n_pad: rows of selected that are padding (llama_ubatch::pad), they count as no routes
    // complete: the routes of a complete layer, which no map op counts: the GPU hits are counted here
    void record_routes(int il, const ggml_tensor * selected, int64_t n_pad = 0, bool complete = false);
    void record_ram_hits(int64_t routes); // routes of the CPU path that found their expert in RAM
    void abort_batch();
    void end_batch(int64_t tokens, int64_t interval);

    // between batches: publish the completed transfers, retire the slots of the downloaded experts and start new
    // transfers. true if a GPU branch was opened (the graph topology changed)
    bool tick(llama_moe_stream & stream);
    // between batches: finish the transfers in progress, drop the planned ones. true if the topology changed
    bool drain(llama_moe_stream & stream);

    // between batches: plan the replacements (started by the next ticks)
    bool update_due() const;
    void update(llama_moe_stream & stream);

    // totals since the start: experts promoted into the GPU tier, failed transfers, bytes RAM to GPU, GPU to RAM,
    // file to RAM, experts seeded, the part of the RAM to GPU bytes that the seeding moved
    void totals(uint64_t (&v)[7]) const;
    size_t device_bytes(ggml_backend_dev_t dev) const;

    // a prompt keeps the tier: the banks give back at least bytes of the device (the least used slots, the complete
    // layers last), drained first. returns the bytes given back, 0 if the banks cannot shrink. a topology change (from
    // the drain or the unmapped layers) is reported by the next tick
    size_t shrink(ggml_backend_dev_t dev, size_t bytes);
    // the banks shrunk on the device take back up to bytes, the freed slots are seeded in the background (the layers
    // that were complete first). returns the bytes taken
    size_t regrow(ggml_backend_dev_t dev, size_t bytes);
    // the bytes the banks gave back on the device
    size_t shrunk_bytes(ggml_backend_dev_t dev) const;
    // the bank and the offset of expert e of the expert tensor w of layer il, if the device holds it (between drains)
    bool source(const ggml_tensor * w, int il, int64_t e, ggml_backend_dev_t dev, ggml_tensor ** bank, size_t * offs) const;
    // the device holds expert e of layer il, source() finds it (between drains)
    bool holds(int il, int64_t e, ggml_backend_dev_t dev) const;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};
