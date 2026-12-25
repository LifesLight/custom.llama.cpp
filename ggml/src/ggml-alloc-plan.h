#pragma once

#include "ggml.h"

#ifdef __cplusplus
extern "C" {
#endif

// memory that a graph uses from event t_begin up to event t_end (INT_MAX: until the end)
struct ggml_alloc_block {
    size_t size;
    size_t offset; // its place, chosen by ggml_alloc_plan
    int    t_begin;
    int    t_end;
};

// chooses the places of the blocks, sorted by t_begin, so that blocks in use at the same time do not overlap
// size_ok: the size of the buffer that is there (0: none). returns the size that the buffer needs, at most size_ok if they fit in it
GGML_API size_t ggml_alloc_plan(struct ggml_alloc_block * blocks, int n_blocks, size_t size_ok);

#ifdef __cplusplus
}
#endif
