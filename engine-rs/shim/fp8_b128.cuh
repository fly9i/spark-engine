// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// FP8 E4M3 weights with one FP32 scale per 128 x 128 block (W = fp8 * s[n / 128][k / 128], the DeepSeek-V3 / Qwen4 official
// "fp8, weight_block_size [128, 128], activation_scheme dynamic" format): device building blocks shared by the decode /
// verify routed-expert kernels (fp8_b128.cu) and, later, the prefill GEMM. Model-independent.
//
// Why not ds41_mx.cu: its MMAs (kind::mxf8f6f4.block_scale) take one UE8M0 (power of two) scale per 32 k for both operands;
// an arbitrary F32 block scale does not fit that without re-rounding the weights. Here the tensor cores run with unit scale
// and every 128-wide k block is summed on its own, then promoted in FP32: acc += part * s_w[n / 128][kb] * s_a[row][kb]
// (DeepGEMM-style). What is reused from DS41 / GLM is the structure: 16-byte per-lane weight streams with the k permutation
// shared by the A and B fragments, the expert grouping (one weight read per expert for all its rows) and the combine.
//
// Activation operand (one per row and 128-wide k block, scale s_a):
//   ACT_A8  (W8A8, the official dynamic scheme = vLLM per_token_group_quant_fp8 with use_ue8m0 = False):
//           s = max(amax |x_g|, 1e-10) * (1 / 448), q = e4m3(x / s) (RN, saturating) -> e4m3 x e4m3 MMA m16n8k32.
//   ACT_A16 (W8A16: weights exact, activations not quantized): s = 2^(e - 14) with 2^e <= amax < 2^(e + 1) (exact), x / s
//           split into fp16 hi + lo (x to ~2^-22 relative) -> the weights widened to fp16 (exact) x hi / lo, MMA m16n8k16.
//   Storage per row: A8 K bytes (e4m3), A16 4K bytes (K fp16 hi, then K fp16 lo); scales [rows][K / 128] f32.
//
// Weight fragments: a warp owns 16 W rows (g, g + 8 for lane group g = lane / 4) and reads, per 64-wide k chunk, 16 bytes of
// each of its two rows at k = chunk * 64 + 16 t (t = lane % 4). Within the chunk the bytes are the MMAs' k in this order:
//   A8 : MMA 0 takes bytes 0..7 (a0 a2 = row g, a1 a3 = row g + 8), MMA 1 bytes 8..15; B = the activation bytes at the same k.
//   A16: MMA j (0..3) takes bytes 4j .. 4j + 3 as two fp16 pairs; B = the hi (then lo) fp16 at the same k.
#pragma once
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>

namespace b128 {

constexpr int BLK = 128;
enum : int { ACT_A8 = 0, ACT_A16 = 1 };

__device__ __forceinline__ void mma_e4m3(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1)
{
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_f16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1)
{
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// two e4m3 (low byte first) -> fp16x2 (low half first), exact
__device__ __forceinline__ uint32_t e4m3x2_h2(uint32_t v16)
{
    const __half2_raw r = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (v16 & 0xffffu), __NV_E4M3);
    return (uint32_t) r.x | ((uint32_t) r.y << 16);
}
// 16 e4m3 bytes -> 8 fp16x2 words (word j = bytes 2j, 2j + 1)
__device__ __forceinline__ void e4m3x16_h2(const uint4 v, uint32_t (&h)[8])
{
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
    #pragma unroll
    for (int i = 0; i < 4; ++i) { h[2 * i] = e4m3x2_h2(w[i]); h[2 * i + 1] = e4m3x2_h2(w[i] >> 16); }
}

__device__ __forceinline__ float warp_max(float v)
{
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// One warp quantizes one 128-wide group of a row (lane: elements 4 lane .. 4 lane + 3 of v): writes the operand of the group
// (dst: the row's operand storage, K its row length) and returns the group scale.
template <int MODE>
__device__ __forceinline__ float quant_group(const float (&v)[4], uint8_t* __restrict__ dst, int K, int grp, int lane)
{
    float a = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    a = warp_max(a);
    const int k = grp * BLK + 4 * lane;
    if (MODE == ACT_A8)
    {
        const float s = fmaxf(a, 1e-10f) * (1.0f / 448.0f);
        const __nv_fp8x2_storage_t q0 = __nv_cvt_float2_to_fp8x2(make_float2(__fdiv_rn(v[0], s), __fdiv_rn(v[1], s)), __NV_SATFINITE, __NV_E4M3);
        const __nv_fp8x2_storage_t q1 = __nv_cvt_float2_to_fp8x2(make_float2(__fdiv_rn(v[2], s), __fdiv_rn(v[3], s)), __NV_SATFINITE, __NV_E4M3);
        *(uint32_t*) (dst + k) = (uint32_t) q0 | ((uint32_t) q1 << 16);
        return s;
    }
    else
    {
        // power-of-two scale: |x / s| < 2^15 (fp16 normal range with room), exact
        int e = a > 0.f ? (int) ((__float_as_uint(a) >> 23) & 0xffu) - 127 : 0;
        e = max(e, -100);
        const float s = ldexpf(1.0f, e - 14), inv = ldexpf(1.0f, 14 - e);
        half* hi = (half*) dst;
        half* lo = hi + K;
        __align__(8) half h[4], l[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            const float x = v[i] * inv;
            h[i] = __float2half_rn(x);
            l[i] = __float2half_rn(x - __half2float(h[i]));
        }
        *(uint2*) (hi + k) = *(const uint2*) h;
        *(uint2*) (lo + k) = *(const uint2*) l;
        return s;
    }
}

}  // namespace b128
