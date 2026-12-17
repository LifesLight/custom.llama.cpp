#pragma once

#include "ggml-common.h"
#include "convert.cuh"

static __device__ __forceinline__ int best_index_int8(int n, const int8_t * val, float x) {
    if (x <= val[0]) return 0;
    if (x >= val[n-1]) return n-1;
    int ml = 0, mu = n-1;
    while (mu-ml > 1) {
        int mav = (ml+mu)/2;
        if (x < val[mav]) mu = mav; else ml = mav;
    }
    return x - val[mu-1] < val[mu] - x ? mu-1 : mu;
}

static __device__ void quantize_f32_q4_0_block(const float * __restrict__ x, block_q4_0 * __restrict__ y) {
    float amax = 0.0f;
    float vmax = 0.0f;

    for (int j = 0; j < QK4_0; ++j) {
        const float v = x[j];
        if (amax < fabsf(v)) {
            amax = fabsf(v);
            vmax = v;
        }
    }

    const float d  = vmax / -8;
    const float id = d ? 1.0f/d : 0.0f;

    y->d = d;

    for (int j = 0; j < QK4_0/2; ++j) {
        const float x0 = x[0       + j]*id;
        const float x1 = x[QK4_0/2 + j]*id;

        const uint8_t xi0 = min(15, (int8_t)(x0 + 8.5f));
        const uint8_t xi1 = min(15, (int8_t)(x1 + 8.5f));

        y->qs[j]  = xi0;
        y->qs[j] |= xi1 << 4;
    }
}

static __device__ void quantize_f32_q4_1_block(const float * __restrict__ x, block_q4_1 * __restrict__ y) {
    float vmin = FLT_MAX;
    float vmax = -FLT_MAX;

    for (int j = 0; j < QK4_1; ++j) {
        const float v = x[j];
        if (v < vmin) vmin = v;
        if (v > vmax) vmax = v;
    }

    const float d  = (vmax - vmin) / ((1 << 4) - 1);
    const float id = d ? 1.0f/d : 0.0f;

    y->dm.x = d;
    y->dm.y = vmin;

    for (int j = 0; j < QK4_1/2; ++j) {
        const float x0 = (x[0       + j] - vmin)*id;
        const float x1 = (x[QK4_1/2 + j] - vmin)*id;

        const uint8_t xi0 = min(15, (int8_t)(x0 + 0.5f));
        const uint8_t xi1 = min(15, (int8_t)(x1 + 0.5f));

        y->qs[j]  = xi0;
        y->qs[j] |= xi1 << 4;
    }
}

static __device__ void quantize_f32_q5_0_block(const float * __restrict__ x, block_q5_0 * __restrict__ y) {
    float amax = 0.0f;
    float vmax = 0.0f;

    for (int j = 0; j < QK5_0; ++j) {
        const float v = x[j];
        if (amax < fabsf(v)) {
            amax = fabsf(v);
            vmax = v;
        }
    }

    const float d  = vmax / -16;
    const float id = d ? 1.0f/d : 0.0f;

    y->d = d;

    uint32_t qh = 0;
    for (int j = 0; j < QK5_0/2; ++j) {
        const float x0 = x[0       + j]*id;
        const float x1 = x[QK5_0/2 + j]*id;

        const uint8_t xi0 = min(31, (int8_t)(x0 + 16.5f));
        const uint8_t xi1 = min(31, (int8_t)(x1 + 16.5f));

        y->qs[j]  = (xi0 & 0xf) | ((xi1 & 0xf) << 4);
        qh |= ((xi0 & 0x10u) >> 4) << (j + 0);
        qh |= ((xi1 & 0x10u) >> 4) << (j + QK5_0/2);
    }
    memcpy(y->qh, &qh, sizeof(qh));
}

static __device__ void quantize_f32_q5_1_block(const float * __restrict__ x, block_q5_1 * __restrict__ y) {
    float min = x[0];
    float max = x[0];

    for (int j = 1; j < QK5_1; ++j) {
        const float v = x[j];
        min = v < min ? v : min;
        max = v > max ? v : max;
    }

    const float d  = (max - min) / 31;
    const float id = d ? 1.0f/d : 0.0f;

    y->dm.x = d;
    y->dm.y = min;

    uint32_t qh = 0;
    for (int j = 0; j < QK5_1/2; ++j) {
        const float x0 = (x[0       + j] - min)*id;
        const float x1 = (x[QK5_1/2 + j] - min)*id;

        const uint8_t xi0 = (uint8_t)(x0 + 0.5f);
        const uint8_t xi1 = (uint8_t)(x1 + 0.5f);

        y->qs[j]  = (xi0 & 0xf) | ((xi1 & 0xf) << 4);
        qh |= ((xi0 & 0x10u) >> 4) << (j + 0);
        qh |= ((xi1 & 0x10u) >> 4) << (j + QK5_1/2);
    }
    memcpy(y->qh, &qh, sizeof(qh));
}

static __device__ void quantize_f32_q8_0_block(const float * __restrict__ x, block_q8_0 * __restrict__ y) {
    float amax = 0.0f; // absolute max

    for (int j = 0; j < QK8_0; j++) {
        const float v = x[j];
        amax = fmaxf(amax, fabsf(v));
    }

    const float d = amax / ((1 << 7) - 1);
    const float id = d ? 1.0f/d : 0.0f;

    y->d = d;

    for (int j = 0; j < QK8_0; ++j) {
        const float x0 = x[j]*id;
        y->qs[j] = roundf(x0);
    }
}

// DeepSeek-V4 reference KV formats (inference/kernel.py), every rounding to nearest even

// E2M1 code of x / scale already clamped to +-6
static __device__ __forceinline__ uint8_t ggml_cuda_fp32_to_e2m1_rne(const float x) {
    const float a = fabsf(x);
    const uint8_t q = (a > 0.25f) + (a >= 0.75f) + (a > 1.25f) + (a >= 1.75f) + (a > 2.5f) + (a >= 3.5f) + (a > 5.0f);
    return q | (x < 0.0f ? 0x8 : 0x0);
}

// window K (act_quant, ue8m0): amax at least 1e-4, scale 2^ceil(log2(amax/448)), values clamped to +-448
static __device__ void quantize_f32_mxfp8_block(const float * __restrict__ x, block_mxfp8 * __restrict__ y) {
    float amax = 1e-4f;
    for (int j = 0; j < QK_MXFP8; ++j) {
        amax = fmaxf(amax, fabsf(x[j]));
    }

    const uint32_t bits = __float_as_uint(amax*(1.0f/448.0f));
    const int      e    = (int) ((bits >> 23) & 0xFF) - 127 + ((bits & 0x7FFFFF) != 0);
    const float    inv  = __uint_as_float((uint32_t) (127 - e) << 23); // 2^-e, exact

    y->e = (uint8_t) (e + 127);
    for (int j = 0; j < QK_MXFP8; ++j) {
        y->qs[j] = isnan(x[j]) ? 0x7F : ggml_cuda_fp32_to_f8_e4m3(fminf(fmaxf(x[j]*inv, -448.0f), 448.0f));
    }
}

// compressed KV (fp4_act_quant, block 16, E4M3 scale): amax at least 6*2^-9, scale e4m3(amax/6), values clamped to +-6
static __device__ void quantize_f32_nvfp4_block(const float * __restrict__ x, block_nvfp4 * __restrict__ y) {
    for (int s = 0; s < QK_NVFP4/QK_NVFP4_SUB; ++s) {
        const float * xs = x + s*QK_NVFP4_SUB;

        float amax = 6.0f/512.0f;
        bool has_nan = false;
        for (int j = 0; j < QK_NVFP4_SUB; ++j) {
            if (isnan(xs[j])) {
                has_nan = true;
            } else {
                amax = fmaxf(amax, fabsf(xs[j]));
            }
        }
        if (has_nan) {
            y->d[s] = 0x7F;
            for (int j = 0; j < QK_NVFP4_SUB/2; ++j) {
                y->qs[s*(QK_NVFP4_SUB/2) + j] = 0;
            }
            continue;
        }

        const uint8_t sc = ggml_cuda_fp32_to_f8_e4m3(__fdiv_rn(amax, 6.0f));
        const float   d  = ggml_cuda_f8_e4m3_to_fp32(sc);

        y->d[s] = sc; // ggml's UE4M3 code: the value e4m3(sc)*e2m1(q)
        for (int j = 0; j < QK_NVFP4_SUB/2; ++j) {
            const uint8_t q0 = ggml_cuda_fp32_to_e2m1_rne(fminf(fmaxf(__fdiv_rn(xs[j],                  d), -6.0f), 6.0f));
            const uint8_t q1 = ggml_cuda_fp32_to_e2m1_rne(fminf(fmaxf(__fdiv_rn(xs[j + QK_NVFP4_SUB/2], d), -6.0f), 6.0f));
            y->qs[s*(QK_NVFP4_SUB/2) + j] = q0 | (q1 << 4);
        }
    }
}

// IEEE-754 F32 multiply without FTZ even under -use_fast_math (--ftz=true)
static __device__ __forceinline__ float ggml_cuda_fmul_rn_noftz(const float a, const float b) {
#if defined(__CUDA_ARCH__)
    float out;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(out) : "f"(a), "f"(b));
    return out;
#else
    return a * b;
#endif
}

// bit-exact sign test under -use_fast_math (--ftz=true): avoids flushing negative subnormals to -0.0f
static __device__ __forceinline__ uint8_t ggml_cuda_fp32_to_e2m1_rne_exact(const float x) {
    const float a = fabsf(x);
    const uint8_t q = (a > 0.25f) + (a >= 0.75f) + (a > 1.25f) + (a >= 1.75f) + (a > 2.5f) + (a >= 3.5f) + (a > 5.0f);
    return q | (__float_as_uint(x) > 0x80000000u ? 0x8 : 0x0);
}

// DeepSeek-V4.1 indexer keys in NVFP4 storage: 32-value groups, power-of-2 scale stored identically as UE4M3 in both halves
static __device__ void quantize_f32_nvfp4_e8m0_block(const float * __restrict__ x, block_nvfp4 * __restrict__ y) {
    constexpr int qk_grp = 32;
    for (int g = 0; g < QK_NVFP4 / qk_grp; ++g) {
        const float * xg = x + g * qk_grp;

        float amax = 6.0f / 512.0f;
        bool has_nan = false;
        for (int j = 0; j < qk_grp; ++j) {
            if (isnan(xg[j])) {
                has_nan = true;
            } else {
                amax = fmaxf(amax, fabsf(xg[j]));
            }
        }
        if (has_nan) {
            y->d[2*g + 0] = 0x7F;
            y->d[2*g + 1] = 0x7F;
            for (int j = 0; j < qk_grp / 2; ++j) {
                y->qs[g * (qk_grp / 2) + j] = 0;
            }
            continue;
        }

        const uint32_t bits = __float_as_uint(ggml_cuda_fmul_rn_noftz(amax, 1.0f / 6.0f));
        int e = (int) ((bits >> 23) & 0xFF) - 127 + ((bits & 0x7FFFFF) != 0);
        if (e > 8) {
            e = 8; // cap scale at 256
        }

        const uint8_t sc = e < -6 ? (uint8_t) (1u << (e + 9)) : (uint8_t) ((e + 7) << 3);
        const float inv = __uint_as_float((uint32_t) (127 - e) << 23);

        y->d[2*g + 0] = sc;
        y->d[2*g + 1] = sc;

        for (int h = 0; h < 2; ++h) {
            const float * xh = xg + h * QK_NVFP4_SUB;
            const int qs_off = (2*g + h) * (QK_NVFP4_SUB / 2);
            for (int j = 0; j < QK_NVFP4_SUB / 2; ++j) {
                const uint8_t q0 = ggml_cuda_fp32_to_e2m1_rne_exact(ggml_cuda_fmul_rn_noftz(xh[0 + j],                inv));
                const uint8_t q1 = ggml_cuda_fp32_to_e2m1_rne_exact(ggml_cuda_fmul_rn_noftz(xh[QK_NVFP4_SUB / 2 + j], inv));
                y->qs[qs_off + j] = q0 | (q1 << 4);
            }
        }
    }
}

static __device__ void quantize_f32_iq4_nl_block(const float * __restrict__ x, block_iq4_nl * __restrict__ y) {
    float amax = 0.0f;
    float vmax = 0.0f;

    for (int j = 0; j < QK4_NL; ++j) {
        const float v = x[j];
        if (amax < fabsf(v)) {
            amax = fabsf(v);
            vmax = v;
        }
    }

    float d = vmax / kvalues_iq4nl[0];
    const float id = d ? 1.0f/d : 0.0f;

    float sumqx = 0, sumq2 = 0;
    for (int j = 0; j < QK4_NL/2; ++j) {
        const float x0 = x[0        + j]*id;
        const float x1 = x[QK4_NL/2 + j]*id;
        const uint8_t xi0 = best_index_int8(16, kvalues_iq4nl, x0);
        const uint8_t xi1 = best_index_int8(16, kvalues_iq4nl, x1);
        y->qs[j] = xi0 | (xi1 << 4);
        const float v0 = kvalues_iq4nl[xi0];
        const float v1 = kvalues_iq4nl[xi1];
        const float w0 = x[0        + j]*x[0        + j];
        const float w1 = x[QK4_NL/2 + j]*x[QK4_NL/2 + j];
        sumqx += w0*v0*x[j] + w1*v1*x[QK4_NL/2 + j];
        sumq2 += w0*v0*v0 + w1*v1*v1;
    }

    y->d = sumq2 > 0 ? sumqx/sumq2 : d;
}

// Wrapper functions for cpy.cu compatibility
static __device__ void cpy_blck_f32_q4_0(const char * cxi, char * cdsti) {
    quantize_f32_q4_0_block((const float *)cxi, (block_q4_0 *)cdsti);
}

static __device__ void cpy_blck_f32_q4_1(const char * cxi, char * cdsti) {
    quantize_f32_q4_1_block((const float *)cxi, (block_q4_1 *)cdsti);
}

static __device__ void cpy_blck_f32_q5_0(const char * cxi, char * cdsti) {
    quantize_f32_q5_0_block((const float *)cxi, (block_q5_0 *)cdsti);
}

static __device__ void cpy_blck_f32_q5_1(const char * cxi, char * cdsti) {
    quantize_f32_q5_1_block((const float *)cxi, (block_q5_1 *)cdsti);
}

static __device__ void cpy_blck_f32_q8_0(const char * cxi, char * cdsti) {
    quantize_f32_q8_0_block((const float *)cxi, (block_q8_0 *)cdsti);
}

static __device__ void cpy_blck_f32_iq4_nl(const char * cxi, char * cdsti) {
    quantize_f32_iq4_nl_block((const float *)cxi, (block_iq4_nl *)cdsti);
}

template<typename src_t, typename dst_t>
static __device__ void cpy_1_scalar(const char * cxi, char * cdsti) {
    *(dst_t *) cdsti = ggml_cuda_cast<dst_t>(*(const src_t *) cxi);
}
