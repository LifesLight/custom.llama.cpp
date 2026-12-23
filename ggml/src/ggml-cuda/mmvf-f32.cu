#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-math.cuh"
#include "common-reduce.cuh"
#include "mmvf-f32.cuh"

#include <algorithm>

bool ggml_cuda_can_mul_mat_vec_f32(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, const int warp_size) {
#if defined(GGML_USE_HIP)
    GGML_UNUSED_VARS(src0, src1, dst, warp_size);
    return false;
#else
    return warp_size == 32 && src0->type == GGML_TYPE_BF16 && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
        ggml_is_matrix(src0) && ggml_is_matrix(src1) && src0->nb[0] == sizeof(nv_bfloat16) && src0->ne[0] % 8 == 0 &&
        src0->nb[1] % sizeof(uint4) == 0 && (uintptr_t) src0->data % sizeof(uint4) == 0 && src1->nb[1] % sizeof(float2) == 0;
#endif // defined(GGML_USE_HIP)
}

#if !defined(GGML_USE_HIP)
// a warp computes 4 rows: every lane reads 8 weights of each of them at a time and keeps the sums of all the columns
// the reads of the weights are the limit for up to about 8 columns
// the result of a column does not depend on the number of columns
template <int ncols>
static __global__ void mul_mat_vec_f32(
        const uint4 * x_ptr, const float2 * y_ptr, float * dst_ptr,
        const int ne00_8, const int nrows, const int stride_row, const int stride_col_y, const int stride_col_dst) {
    constexpr int warp_size     = 32;
    constexpr int rows_per_warp = 4;

    const uint4  * GGML_CUDA_RESTRICT x   = x_ptr;
    const float2 * GGML_CUDA_RESTRICT y   = y_ptr;
    float        * GGML_CUDA_RESTRICT dst = dst_ptr;

    const int lane = threadIdx.x % warp_size;
    const int row0 = (blockIdx.x*(blockDim.x/warp_size) + threadIdx.x/warp_size)*rows_per_warp;

    ggml_cuda_pdl_sync();

    x += int64_t(row0)*stride_row;

    float sum[rows_per_warp][ncols] = {};

    for (int k = lane; k < ne00_8; k += warp_size) {
        uint4 xk[rows_per_warp];
#pragma unroll
        for (int r = 0; r < rows_per_warp; ++r) {
            if (row0 + r < nrows) {
                xk[r] = x[int64_t(r)*stride_row + k];
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 yk[ncols];
#pragma unroll
            for (int j = 0; j < ncols; ++j) {
                yk[j] = y[j*stride_col_y + 4*k + i];
            }
#pragma unroll
            for (int r = 0; r < rows_per_warp; ++r) {
                if (row0 + r < nrows) {
                    const uint32_t bf16x2 = i == 0 ? xk[r].x : i == 1 ? xk[r].y : i == 2 ? xk[r].z : xk[r].w;
                    const float2   xf     = make_float2(__uint_as_float(bf16x2 << 16), __uint_as_float(bf16x2 & 0xFFFF0000u));
#pragma unroll
                    for (int j = 0; j < ncols; ++j) {
                        ggml_cuda_mad(sum[r][j], xf, yk[j]);
                    }
                }
            }
        }
    }

    ggml_cuda_pdl_lc();
#pragma unroll
    for (int r = 0; r < rows_per_warp; ++r) {
        if (row0 + r < nrows) {
#pragma unroll
            for (int j = 0; j < ncols; ++j) {
                const float value = warp_reduce_sum<warp_size, true>(sum[r][j]);
                if (lane == 0) {
                    dst[j*stride_col_dst + row0 + r] = value;
                }
            }
        }
    }
}
#endif // !defined(GGML_USE_HIP)

void ggml_cuda_mul_mat_vec_f32(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
#if defined(GGML_USE_HIP)
    GGML_UNUSED_VARS(ctx, src0, src1, dst);
    GGML_ABORT("not supported");
#else
    constexpr int warps_per_block = 8;
    constexpr int rows_per_block  = 4*warps_per_block;

    const int nrows          = src0->ne[1];
    const int ne00_8         = src0->ne[0]/8;
    const int stride_row     = src0->nb[1]/sizeof(uint4);
    const int stride_col_y   = src1->nb[1]/sizeof(float2);
    const int stride_col_dst =  dst->nb[1]/sizeof(float);

    const ggml_cuda_kernel_launch_params launch_params = {
        dim3((nrows + rows_per_block - 1)/rows_per_block, 1, 1), dim3(32*warps_per_block, 1, 1), 0, ctx.stream()};

    const uint4  * x = (const uint4  *) src0->data;
    const float2 * y = (const float2 *) src1->data;
    float        * d = (float        *)  dst->data;

    for (int64_t ncols_left = src1->ne[1]; ncols_left > 0; ) {
        const int ncols = std::min<int64_t>(ncols_left, MMVF_F32_MAX_COLS);

#define LAUNCH(n) \
        case n: ggml_cuda_kernel_launch(mul_mat_vec_f32<n>, launch_params, x, y, d, ne00_8, nrows, stride_row, stride_col_y, stride_col_dst); break
        switch (ncols) {
            LAUNCH(1);
            LAUNCH(2);
            LAUNCH(3);
            LAUNCH(4);
            LAUNCH(5);
            LAUNCH(6);
            LAUNCH(7);
            LAUNCH(8);
            LAUNCH(9);
            LAUNCH(10);
            LAUNCH(11);
            LAUNCH(12);
            default: GGML_ABORT("fatal error");
        }
#undef LAUNCH

        ncols_left -= ncols;
        y += ncols*stride_col_y;
        d += ncols*stride_col_dst;
    }
#endif // defined(GGML_USE_HIP)
}
