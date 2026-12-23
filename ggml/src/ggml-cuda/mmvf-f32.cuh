#pragma once

#include "common-context.cuh"

// BF16 weights x F32 columns, computed in F32 (GGML_PREC_F32) without a converted copy of the weights

#define MMVF_F32_MAX_COLS 12 // columns per pass over the weights

bool ggml_cuda_can_mul_mat_vec_f32(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int warp_size);

void ggml_cuda_mul_mat_vec_f32(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
