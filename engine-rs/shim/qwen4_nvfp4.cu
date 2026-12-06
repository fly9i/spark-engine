// SPDX-License-Identifier: MIT
// Qwen4-35B-A3B NVFP4 / FP8 / BF16 linear & MoE kernels for GB10 (sm_121a).
//   - Load-time quantizers: BF16 -> NVFP4 (E2M1 + UE4M3/16 + F32 scale2), BF16 -> per-row FP8 E4M3
//   - Decode / verify GEMVs: NVFP4 W4A32, FP8 W8A32, BF16 W16A32 (deterministic, coalesced). They take any M in row
//     chunks of <= 8; DenseLin uses them for M <= DEC_ROWS (16), and for larger M only for weights with no BF16 copy
//     (lm_head, verify chains <= 64 rows)
//   - MoE (256 experts, top-8, H=2048, I=512, NVFP4):
//     * Router softmax + top-8 + renormalize
//     * Decode/verify (R <= 32): grouped W4A32 NVFP4 GEMV (zero activation quant error, coalesced)
//     * Prefill (R > 32): native sm_121a block-scaled FP4xFP4 TC MMA (mxf4nvf4.block_scale.scale_vec::4X.m16n8k64)
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cub/block/block_scan.cuh>
#include <cstdint>
#include <cfloat>
#include <cstdlib>

namespace q4fp4 {

constexpr int E_MAX = 256, TOPK = 8, H = 2048, I_MOE = 512;

__device__ __forceinline__ float warp_sum(float v)
{
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}
__device__ __forceinline__ float halfwarp_sum(float v)
{
    #pragma unroll
    for (int m = 8; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}

// Native pair unpack (PTX ISA 9.7.10.24 "cvt": cvt.rn.f16x2.e2m1x2 / .e4m3x2, then cvt.f32.f16; mov.b32 vector
// unpack 9.7.10.3). Every E2M1 / finite E4M3 value is exact in FP16, so the f16 hop loses nothing (-0 and NaN kept).
// Low nibble/byte -> lower f16 half -> .x; high -> upper half -> .y. Only byte 0 (b8) / bytes 0-1 (b16) are read.
__device__ __forceinline__ float2 e2m1x2_f2(uint32_t b)
{
    float2 r;
    asm("{\n\t"
        ".reg .b8 q0, q1, q2, q3;\n\t"
        ".reg .b16 lo, hi;\n\t"
        ".reg .b32 h2;\n\t"
        "mov.b32 {q0, q1, q2, q3}, %2;\n\t"
        "cvt.rn.f16x2.e2m1x2 h2, q0;\n\t"
        "mov.b32 {lo, hi}, h2;\n\t"
        "cvt.f32.f16 %0, lo;\n\t"
        "cvt.f32.f16 %1, hi;\n\t"
        "}"
        : "=f"(r.x), "=f"(r.y) : "r"(b));
    return r;
}

__device__ __forceinline__ float2 e4m3x2_f2(uint32_t b)
{
    float2 r;
    asm("{\n\t"
        ".reg .b16 p0, p1, lo, hi;\n\t"
        ".reg .b32 h2;\n\t"
        "mov.b32 {p0, p1}, %2;\n\t"
        "cvt.rn.f16x2.e4m3x2 h2, p0;\n\t"
        "mov.b32 {lo, hi}, h2;\n\t"
        "cvt.f32.f16 %0, lo;\n\t"
        "cvt.f32.f16 %1, hi;\n\t"
        "}"
        : "=f"(r.x), "=f"(r.y) : "r"(b));
    return r;
}

__device__ __forceinline__ float e4m3_f(uint8_t b)
{
    __nv_fp8_e4m3 f;
    f.__x = b;
    return (float) f;
}

// float -> E2M1 code (bits 3..0), RNE on the code index, saturating. Branch-free: 7 compares + selects.
// Unordered compares (!(a <= x), !(a < x)) make NaN count as "above" every midpoint -> index 7, sign 0.
// Ties: 0.25/1.25/2.5/5 round down (to the even index), 0.75/1.75/3.5 round up. Sign only if v < -0.25,
// i.e. v < 0 with a non-zero index, so -0, negative subnormals and [-0.25, 0) give 0x0.
// (Not cvt.rn.satfinite.e2m1x2.f32: the PTX ISA does not specify the sign of results that round to zero.)
__device__ __forceinline__ uint32_t quant_e2m1(float v)
{
    const float a = fabsf(v);
    uint32_t i = (uint32_t) !(a <= 0.25f);
    i += (uint32_t) !(a < 0.75f);
    i += (uint32_t) !(a <= 1.25f);
    i += (uint32_t) !(a < 1.75f);
    i += (uint32_t) !(a <= 2.5f);
    i += (uint32_t) !(a < 3.5f);
    i += (uint32_t) !(a <= 5.0f);
    return i | (v < -0.25f ? 8u : 0u);
}

// D += (A * SF_A) x (B * SF_B), m16n8k64 E2M1 x E2M1 -> F32, UE4M3 scale per 16 K (PTX ISA 9.7.16.3 "Block Scaling
// for mma.sync", 9.7.16.5.11 "Matrix Fragments for mma.m16n8k64", 9.7.16.5.14 "mma"). scale_vec::4X uses all 4 bytes,
// so byte-id must be 0; thread-id-a 0 -> SF_A from quad lanes 0/1 (rows g / g+8), thread-id-b 0 -> SF_B from lane 0.
// volatile: must not be elided or moved across the __syncthreads() guarding the smem B tiles. C aliases D.
__device__ __forceinline__ void mma_fp4(float (&d)[4], const uint32_t (&a)[4],
                                        uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb)
{
    const uint16_t z = 0;
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {%11, %12}, %13, {%14, %15};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
          "r"(sfa), "h"(z), "h"(z), "r"(sfb), "h"(z), "h"(z));
}

// NVFP4 block of 16: E4M3 block scale + 16 E2M1 codes (activation quantizer; SPEC S5 op order, each op FP32 RNE).
// t = (am * g) * c6 (c6 = nearest FP32 to 1/6) -> E4M3 RNE satfinite -> sf; mul = g / sf (0 if !(sf > 0)).
__device__ __forceinline__ void nvfp4_block(const float (&f)[16], float am, float g,
                                            uint32_t& word0, uint32_t& word1, uint8_t& scale)
{
    const float c6 = __uint_as_float(0x3E2AAAABu);
    const float t = __fmul_rn(__fmul_rn(am, g), c6);
    const uint8_t s8 = (uint8_t) __nv_cvt_float_to_fp8(t, __NV_SATFINITE, __NV_E4M3);
    const float sf = e4m3_f(s8);
    const float mul = sf > 0.f ? __fdiv_rn(g, sf) : 0.f;
    uint32_t w0 = 0, w1 = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i)
    {
        w0 |= quant_e2m1(__fmul_rn(f[i], mul)) << (4 * i);
        w1 |= quant_e2m1(__fmul_rn(f[8 + i], mul)) << (4 * i);
    }
    word0 = w0; word1 = w1; scale = s8;
}

// ---- Load-time quantizers ----
// BF16 [N, K] -> NVFP4: one thread per 16-element block. raw = amax / (6 * scale2) -> E4M3 RNE satfinite;
// mul = 1 / (sf * scale2). 64-bit indexing: N * K exceeds 2^31 for the largest tensors.
// Scalar BF16 loads: load-time only, and no alignment beyond 2 bytes is assumed for w.
__global__ __launch_bounds__(256) void quant_nvfp4_bf16_kernel(const __nv_bfloat16* __restrict__ w, int N, int K, float scale2,
                                                               uint8_t* __restrict__ codes, uint8_t* __restrict__ scales)
{
    const int nb = K / 16;
    const int64_t idx = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (idx >= (int64_t) N * nb) return;
    const int64_t n = idx / nb;
    const int b = (int) (idx - n * nb);
    const __nv_bfloat16* p = w + n * K + (int64_t) b * 16;
    float f[16];
    float am = 0.f;
    #pragma unroll
    for (int i = 0; i < 16; ++i)
    {
        f[i] = __bfloat162float(p[i]);
        am = fmaxf(am, fabsf(f[i]));
    }
    const float raw = scale2 > 0.f ? __fdiv_rn(am, __fmul_rn(6.0f, scale2)) : 0.f;
    const uint8_t s8 = (uint8_t) __nv_cvt_float_to_fp8(raw, __NV_SATFINITE, __NV_E4M3);
    const float sf = e4m3_f(s8);
    const float mul = (sf > 0.f && scale2 > 0.f) ? __fdiv_rn(1.0f, __fmul_rn(sf, scale2)) : 0.f;
    uint32_t w0 = 0, w1 = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i)
    {
        w0 |= quant_e2m1(__fmul_rn(f[i], mul)) << (4 * i);
        w1 |= quant_e2m1(__fmul_rn(f[8 + i], mul)) << (4 * i);
    }
    *reinterpret_cast<uint2*>(codes + n * (K / 2) + (int64_t) b * 8) = make_uint2(w0, w1);
    scales[n * nb + b] = s8;
}

__global__ __launch_bounds__(256) void quant_fp8_bf16_kernel(const __nv_bfloat16* __restrict__ w, int N, int K,
                                                             uint8_t* __restrict__ q, float* __restrict__ row_scale)
{
    __shared__ float red[8];
    int n = blockIdx.x;
    const __nv_bfloat16* src = w + (int64_t) n * K;
    float mx = 0.f;
    for (int k = threadIdx.x; k < K; k += 256) mx = fmaxf(mx, fabsf(__bfloat162float(src[k])));
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, m));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = mx;
    __syncthreads();
    if (threadIdx.x == 0)
    {
        float am = 0.f;
        for (int i = 0; i < 8; ++i) am = fmaxf(am, red[i]);
        red[0] = am > 0.f ? (am / 448.0f) : 1.0f;
        row_scale[n] = red[0];
    }
    __syncthreads();
    float inv = 1.0f / red[0];
    uint8_t* dst = q + (int64_t) n * K;
    for (int k = threadIdx.x; k < K; k += 256)
        dst[k] = __nv_fp8_e4m3(__bfloat162float(src[k]) * inv).__x;
}

// ---- Dynamic per-row NVFP4 activation quantization (for prefill MoE TC) ----
// 1-pass register-only K=2048 quantizer: 128 threads/row, each thread owns 1 block of 16 elems (x is read once).
template <typename InT>
__global__ __launch_bounds__(128) void act_quant_nvfp4_k2048_kernel(const InT* __restrict__ x, int M,
                                                                    uint8_t* __restrict__ codes, uint8_t* __restrict__ scales,
                                                                    float* __restrict__ row_scale)
{
    __shared__ float red[4];
    int r = blockIdx.x, b = threadIdx.x;
    float f[16];
    if constexpr (sizeof(InT) == 4)
    {
        const float* p = reinterpret_cast<const float*>(x) + (int64_t) r * 2048 + b * 16;
        float4 v0 = *(const float4*) (p + 0), v1 = *(const float4*) (p + 4);
        float4 v2 = *(const float4*) (p + 8), v3 = *(const float4*) (p + 12);
        f[0] = v0.x; f[1] = v0.y; f[2] = v0.z; f[3] = v0.w;
        f[4] = v1.x; f[5] = v1.y; f[6] = v1.z; f[7] = v1.w;
        f[8] = v2.x; f[9] = v2.y; f[10] = v2.z; f[11] = v2.w;
        f[12] = v3.x; f[13] = v3.y; f[14] = v3.z; f[15] = v3.w;
    }
    else
    {
        const __nv_bfloat16* p = reinterpret_cast<const __nv_bfloat16*>(x) + (int64_t) r * 2048 + b * 16;
        uint4 u0 = *reinterpret_cast<const uint4*>(p + 0);
        uint4 u1 = *reinterpret_cast<const uint4*>(p + 8);
        const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
        const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
        #pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            float2 t0 = __bfloat1622float2(b0[i]);
            float2 t1 = __bfloat1622float2(b1[i]);
            f[2 * i] = t0.x; f[2 * i + 1] = t0.y;
            f[8 + 2 * i] = t1.x; f[8 + 2 * i + 1] = t1.y;
        }
    }
    float am = 0.f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) am = fmaxf(am, fabsf(f[i]));
    float wmx = am;
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) wmx = fmaxf(wmx, __shfl_xor_sync(0xffffffffu, wmx, m));
    if ((b & 31) == 0) red[b >> 5] = wmx;
    __syncthreads();
    if (b == 0)
    {
        float rmax = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
        float rs = rmax > 0.f ? (rmax / (6.0f * 448.0f)) : 1.0f;
        red[0] = rs;
        row_scale[r] = rs;
    }
    __syncthreads();
    float g = 1.0f / red[0];
    uint32_t w0, w1;
    uint8_t s8;
    nvfp4_block(f, am, g, w0, w1, s8);
    *reinterpret_cast<uint2*>(codes + (int64_t) r * 1024 + b * 8) = make_uint2(w0, w1);
    scales[(int64_t) r * 128 + b] = s8;
}

// 1-pass warp-per-row K=512 quantizer: 8 warps/block = 8 rows, 32 lanes = 32 blocks of 16 elems (zero smem, zero syncthreads).
template <typename InT>
__global__ __launch_bounds__(256) void act_quant_nvfp4_k512_kernel(const InT* __restrict__ x, int M,
                                                                   uint8_t* __restrict__ codes, uint8_t* __restrict__ scales,
                                                                   float* __restrict__ row_scale)
{
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int r = blockIdx.x * 8 + warp;
    if (r >= M) return;
    float f[16];
    if constexpr (sizeof(InT) == 4)
    {
        const float* p = reinterpret_cast<const float*>(x) + (int64_t) r * 512 + lane * 16;
        float4 v0 = *(const float4*) (p + 0), v1 = *(const float4*) (p + 4);
        float4 v2 = *(const float4*) (p + 8), v3 = *(const float4*) (p + 12);
        f[0] = v0.x; f[1] = v0.y; f[2] = v0.z; f[3] = v0.w;
        f[4] = v1.x; f[5] = v1.y; f[6] = v1.z; f[7] = v1.w;
        f[8] = v2.x; f[9] = v2.y; f[10] = v2.z; f[11] = v2.w;
        f[12] = v3.x; f[13] = v3.y; f[14] = v3.z; f[15] = v3.w;
    }
    else
    {
        const __nv_bfloat16* p = reinterpret_cast<const __nv_bfloat16*>(x) + (int64_t) r * 512 + lane * 16;
        uint4 u0 = *reinterpret_cast<const uint4*>(p + 0);
        uint4 u1 = *reinterpret_cast<const uint4*>(p + 8);
        const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
        const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
        #pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            float2 t0 = __bfloat1622float2(b0[i]);
            float2 t1 = __bfloat1622float2(b1[i]);
            f[2 * i] = t0.x; f[2 * i + 1] = t0.y;
            f[8 + 2 * i] = t1.x; f[8 + 2 * i + 1] = t1.y;
        }
    }
    float am = 0.f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) am = fmaxf(am, fabsf(f[i]));
    float rmax = am;
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, m));
    float rs = rmax > 0.f ? (rmax / (6.0f * 448.0f)) : 1.0f;
    if (lane == 0) row_scale[r] = rs;
    float g = 1.0f / rs;
    uint32_t w0, w1;
    uint8_t s8;
    nvfp4_block(f, am, g, w0, w1, s8);
    *reinterpret_cast<uint2*>(codes + (int64_t) r * 256 + lane * 8) = make_uint2(w0, w1);
    scales[(int64_t) r * 32 + lane] = s8;
}

// ---- Dense Decode GEMVs ----

// NVFP4 W4A32 GEMV: 1 warp per output row for MT=1, or 2 output rows per warp for MT>=2 (halves the L1 x-load traffic).
// Each lane processes 16 weights = 8 bytes (uint2) + 1 E4M3 scale per step (256B coalesced warp read).
template <int MT>
__global__ __launch_bounds__(128, 6) void nvfp4_gemv_k512(const float* __restrict__ x, int M,
                                                          const uint8_t* __restrict__ w, const uint8_t* __restrict__ s,
                                                          float scale2, int K, int N, float* __restrict__ y)
{
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if constexpr (MT == 1)
    {
        int n = blockIdx.x * 4 + warp;
        if (n >= N) return;
        const uint8_t* wr = w + (int64_t) n * (K / 2);
        const uint8_t* sr = s + (int64_t) n * (K / 16);
        float acc = 0.f;
        for (int k0 = 0; k0 < K; k0 += 512)
        {
            uint2 wb = __ldg(reinterpret_cast<const uint2*>(wr + (k0 >> 1) + lane * 8));
            float sf = e4m3_f(__ldg(sr + (k0 >> 4) + lane));
            float2 f0 = e2m1x2_f2(wb.x & 0xFFu), f1 = e2m1x2_f2((wb.x >> 8) & 0xFFu);
            float2 f2 = e2m1x2_f2((wb.x >> 16) & 0xFFu), f3 = e2m1x2_f2(wb.x >> 24);
            float2 f4 = e2m1x2_f2(wb.y & 0xFFu), f5 = e2m1x2_f2((wb.y >> 8) & 0xFFu);
            float2 f6 = e2m1x2_f2((wb.y >> 16) & 0xFFu), f7 = e2m1x2_f2(wb.y >> 24);
            const float* xm = x + k0 + lane * 16;
            float4 x0 = *(const float4*) (xm + 0), x1 = *(const float4*) (xm + 4);
            float4 x2 = *(const float4*) (xm + 8), x3 = *(const float4*) (xm + 12);
            float d = x0.x * f0.x + x0.y * f0.y + x0.z * f1.x + x0.w * f1.y
                    + x1.x * f2.x + x1.y * f2.y + x1.z * f3.x + x1.w * f3.y
                    + x2.x * f4.x + x2.y * f4.y + x2.z * f5.x + x2.w * f5.y
                    + x3.x * f6.x + x3.y * f6.y + x3.z * f7.x + x3.w * f7.y;
            acc += d * sf;
        }
        float v = warp_sum(acc) * scale2;
        if (lane == 0) y[n] = v;
        return;
    }

    int n0 = (blockIdx.x * 4 + warp) * 2;
    if (n0 >= N) return;
    bool has1 = (n0 + 1) < N;
    const uint8_t* wr0 = w + (int64_t) n0 * (K / 2);
    const uint8_t* sr0 = s + (int64_t) n0 * (K / 16);
    const uint8_t* wr1 = has1 ? (wr0 + (K / 2)) : wr0;
    const uint8_t* sr1 = has1 ? (sr0 + (K / 16)) : sr0;
    float acc0[MT], acc1[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) { acc0[m] = 0.f; acc1[m] = 0.f; }
    for (int k0 = 0; k0 < K; k0 += 512)
    {
        uint2 wb0 = __ldg(reinterpret_cast<const uint2*>(wr0 + (k0 >> 1) + lane * 8));
        float sf0 = e4m3_f(__ldg(sr0 + (k0 >> 4) + lane));
        uint2 wb1 = __ldg(reinterpret_cast<const uint2*>(wr1 + (k0 >> 1) + lane * 8));
        float sf1 = e4m3_f(__ldg(sr1 + (k0 >> 4) + lane));
        float2 a0 = e2m1x2_f2(wb0.x & 0xFFu), a1 = e2m1x2_f2((wb0.x >> 8) & 0xFFu);
        float2 a2 = e2m1x2_f2((wb0.x >> 16) & 0xFFu), a3 = e2m1x2_f2(wb0.x >> 24);
        float2 a4 = e2m1x2_f2(wb0.y & 0xFFu), a5 = e2m1x2_f2((wb0.y >> 8) & 0xFFu);
        float2 a6 = e2m1x2_f2((wb0.y >> 16) & 0xFFu), a7 = e2m1x2_f2(wb0.y >> 24);
        float2 b0 = e2m1x2_f2(wb1.x & 0xFFu), b1 = e2m1x2_f2((wb1.x >> 8) & 0xFFu);
        float2 b2 = e2m1x2_f2((wb1.x >> 16) & 0xFFu), b3 = e2m1x2_f2(wb1.x >> 24);
        float2 b4 = e2m1x2_f2(wb1.y & 0xFFu), b5 = e2m1x2_f2((wb1.y >> 8) & 0xFFu);
        float2 b6 = e2m1x2_f2((wb1.y >> 16) & 0xFFu), b7 = e2m1x2_f2(wb1.y >> 24);
        int k = k0 + lane * 16;
        #pragma unroll
        for (int m = 0; m < MT; ++m)
        {
            if (m >= M) break;
            const float* xm = x + (int64_t) m * K + k;
            float4 x0 = *(const float4*) (xm + 0), x1 = *(const float4*) (xm + 4);
            float4 x2 = *(const float4*) (xm + 8), x3 = *(const float4*) (xm + 12);
            float d0 = x0.x * a0.x + x0.y * a0.y + x0.z * a1.x + x0.w * a1.y
                     + x1.x * a2.x + x1.y * a2.y + x1.z * a3.x + x1.w * a3.y
                     + x2.x * a4.x + x2.y * a4.y + x2.z * a5.x + x2.w * a5.y
                     + x3.x * a6.x + x3.y * a6.y + x3.z * a7.x + x3.w * a7.y;
            float d1 = x0.x * b0.x + x0.y * b0.y + x0.z * b1.x + x0.w * b1.y
                     + x1.x * b2.x + x1.y * b2.y + x1.z * b3.x + x1.w * b3.y
                     + x2.x * b4.x + x2.y * b4.y + x2.z * b5.x + x2.w * b5.y
                     + x3.x * b6.x + x3.y * b6.y + x3.z * b7.x + x3.w * b7.y;
            acc0[m] += d0 * sf0;
            acc1[m] += d1 * sf1;
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m)
    {
        if (m >= M) break;
        float v0 = warp_sum(acc0[m]) * scale2;
        float v1 = warp_sum(acc1[m]) * scale2;
        if (lane == 0)
        {
            y[(int64_t) m * N + n0] = v0;
            if (has1) y[(int64_t) m * N + n0 + 1] = v1;
        }
    }
}

// NVFP4 W4A32 GEMV for K = 256 (HC up [8192, 256]): 1 half-warp (16 lanes) per row, 8 rows per block.
template <int MT>
__global__ __launch_bounds__(128) void nvfp4_gemv_k256(const float* __restrict__ x, int M,
                                                       const uint8_t* __restrict__ w, const uint8_t* __restrict__ s,
                                                       float scale2, int N, float* __restrict__ y)
{
    int hw = threadIdx.x >> 4, lane = threadIdx.x & 15;
    int n = blockIdx.x * 8 + hw;
    if (n >= N) return;
    uint2 wb = __ldg(reinterpret_cast<const uint2*>(w + (int64_t) n * 128 + lane * 8));
    float sf = e4m3_f(__ldg(s + (int64_t) n * 16 + lane));
    float wf[16];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        float2 f0 = e2m1x2_f2((wb.x >> (8 * i)) & 0xFFu);
        float2 f1 = e2m1x2_f2((wb.y >> (8 * i)) & 0xFFu);
        wf[2 * i] = f0.x * sf; wf[2 * i + 1] = f0.y * sf;
        wf[8 + 2 * i] = f1.x * sf; wf[8 + 2 * i + 1] = f1.y * sf;
    }
    int k = lane * 16;
    #pragma unroll
    for (int m = 0; m < MT; ++m)
    {
        if (m >= M) break;
        const float* xm = x + (int64_t) m * 256 + k;
        float4 x0 = *(const float4*) (xm + 0), x1 = *(const float4*) (xm + 4);
        float4 x2 = *(const float4*) (xm + 8), x3 = *(const float4*) (xm + 12);
        float acc = x0.x * wf[0] + x0.y * wf[1] + x0.z * wf[2] + x0.w * wf[3]
                  + x1.x * wf[4] + x1.y * wf[5] + x1.z * wf[6] + x1.w * wf[7]
                  + x2.x * wf[8] + x2.y * wf[9] + x2.z * wf[10] + x2.w * wf[11]
                  + x3.x * wf[12] + x3.y * wf[13] + x3.z * wf[14] + x3.w * wf[15];
        float v = halfwarp_sum(acc) * scale2;
        if (lane == 0) y[(int64_t) m * N + n] = v;
    }
}

// Split-K NVFP4 GEMV for small N (< 512, e.g. HC down [260, 8192]): 2 rows/warp for MT >= 2 (halves the L1 x traffic).
template <int MT>
__global__ __launch_bounds__(128, 6) void nvfp4_gemv_splitk(const float* __restrict__ x, int M,
                                                            const uint8_t* __restrict__ w, const uint8_t* __restrict__ s,
                                                            float scale2, int K, int N, int SL, float* __restrict__ part)
{
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, sl = blockIdx.y;
    int ks = K / SL;
    int k0_start = sl * ks, k0_end = k0_start + ks;
    if constexpr (MT == 1)
    {
        int n = blockIdx.x * 4 + warp;
        if (n >= N) return;
        const uint8_t* wr = w + (int64_t) n * (K / 2);
        const uint8_t* sr = s + (int64_t) n * (K / 16);
        float acc = 0.f;
        for (int k0 = k0_start; k0 < k0_end; k0 += 512)
        {
            uint2 wb = __ldg(reinterpret_cast<const uint2*>(wr + (k0 >> 1) + lane * 8));
            float sf = e4m3_f(__ldg(sr + (k0 >> 4) + lane));
            float2 f0 = e2m1x2_f2(wb.x & 0xFFu), f1 = e2m1x2_f2((wb.x >> 8) & 0xFFu);
            float2 f2 = e2m1x2_f2((wb.x >> 16) & 0xFFu), f3 = e2m1x2_f2(wb.x >> 24);
            float2 f4 = e2m1x2_f2(wb.y & 0xFFu), f5 = e2m1x2_f2((wb.y >> 8) & 0xFFu);
            float2 f6 = e2m1x2_f2((wb.y >> 16) & 0xFFu), f7 = e2m1x2_f2(wb.y >> 24);
            const float* xm = x + k0 + lane * 16;
            float4 x0 = *(const float4*) (xm + 0), x1 = *(const float4*) (xm + 4);
            float4 x2 = *(const float4*) (xm + 8), x3 = *(const float4*) (xm + 12);
            acc += (x0.x * f0.x + x0.y * f0.y + x0.z * f1.x + x0.w * f1.y
                  + x1.x * f2.x + x1.y * f2.y + x1.z * f3.x + x1.w * f3.y
                  + x2.x * f4.x + x2.y * f4.y + x2.z * f5.x + x2.w * f5.y
                  + x3.x * f6.x + x3.y * f6.y + x3.z * f7.x + x3.w * f7.y) * sf;
        }
        float v = warp_sum(acc) * scale2;
        if (lane == 0) part[(int64_t) sl * N + n] = v;
        return;
    }

    int n0 = (blockIdx.x * 4 + warp) * 2;
    if (n0 >= N) return;
    bool has1 = (n0 + 1) < N;
    const uint8_t* wr0 = w + (int64_t) n0 * (K / 2);
    const uint8_t* sr0 = s + (int64_t) n0 * (K / 16);
    const uint8_t* wr1 = has1 ? (wr0 + (K / 2)) : wr0;
    const uint8_t* sr1 = has1 ? (sr0 + (K / 16)) : sr0;
    float acc0[MT], acc1[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) { acc0[m] = 0.f; acc1[m] = 0.f; }
    for (int k0 = k0_start; k0 < k0_end; k0 += 512)
    {
        uint2 wb0 = __ldg(reinterpret_cast<const uint2*>(wr0 + (k0 >> 1) + lane * 8));
        float sf0 = e4m3_f(__ldg(sr0 + (k0 >> 4) + lane));
        uint2 wb1 = __ldg(reinterpret_cast<const uint2*>(wr1 + (k0 >> 1) + lane * 8));
        float sf1 = e4m3_f(__ldg(sr1 + (k0 >> 4) + lane));
        float2 a0 = e2m1x2_f2(wb0.x & 0xFFu), a1 = e2m1x2_f2((wb0.x >> 8) & 0xFFu);
        float2 a2 = e2m1x2_f2((wb0.x >> 16) & 0xFFu), a3 = e2m1x2_f2(wb0.x >> 24);
        float2 a4 = e2m1x2_f2(wb0.y & 0xFFu), a5 = e2m1x2_f2((wb0.y >> 8) & 0xFFu);
        float2 a6 = e2m1x2_f2((wb0.y >> 16) & 0xFFu), a7 = e2m1x2_f2(wb0.y >> 24);
        float2 b0 = e2m1x2_f2(wb1.x & 0xFFu), b1 = e2m1x2_f2((wb1.x >> 8) & 0xFFu);
        float2 b2 = e2m1x2_f2((wb1.x >> 16) & 0xFFu), b3 = e2m1x2_f2(wb1.x >> 24);
        float2 b4 = e2m1x2_f2(wb1.y & 0xFFu), b5 = e2m1x2_f2((wb1.y >> 8) & 0xFFu);
        float2 b6 = e2m1x2_f2((wb1.y >> 16) & 0xFFu), b7 = e2m1x2_f2(wb1.y >> 24);
        int k = k0 + lane * 16;
        #pragma unroll
        for (int m = 0; m < MT; ++m)
        {
            if (m >= M) break;
            const float* xm = x + (int64_t) m * K + k;
            float4 x0 = *(const float4*) (xm + 0), x1 = *(const float4*) (xm + 4);
            float4 x2 = *(const float4*) (xm + 8), x3 = *(const float4*) (xm + 12);
            acc0[m] += (x0.x * a0.x + x0.y * a0.y + x0.z * a1.x + x0.w * a1.y
                      + x1.x * a2.x + x1.y * a2.y + x1.z * a3.x + x1.w * a3.y
                      + x2.x * a4.x + x2.y * a4.y + x2.z * a5.x + x2.w * a5.y
                      + x3.x * a6.x + x3.y * a6.y + x3.z * a7.x + x3.w * a7.y) * sf0;
            acc1[m] += (x0.x * b0.x + x0.y * b0.y + x0.z * b1.x + x0.w * b1.y
                      + x1.x * b2.x + x1.y * b2.y + x1.z * b3.x + x1.w * b3.y
                      + x2.x * b4.x + x2.y * b4.y + x2.z * b5.x + x2.w * b5.y
                      + x3.x * b6.x + x3.y * b6.y + x3.z * b7.x + x3.w * b7.y) * sf1;
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m)
    {
        if (m >= M) break;
        float v0 = warp_sum(acc0[m]) * scale2;
        float v1 = warp_sum(acc1[m]) * scale2;
        if (lane == 0)
        {
            part[((int64_t) sl * M + m) * N + n0] = v0;
            if (has1) part[((int64_t) sl * M + m) * N + n0 + 1] = v1;
        }
    }
}

__global__ void splitk_reduce_kernel(const float* __restrict__ part, int SL, int M, int N, float* __restrict__ y)
{
    int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (int64_t) M * N) return;
    float s = 0.f;
    for (int sl = 0; sl < SL; ++sl) s += part[(int64_t) sl * M * N + idx];
    y[idx] = s;
}

// Fused splitk_reduce + HC mid2: directly writes t [M, 256] = silu(v/4) and post [M, 4] = 2*sigmoid(v/4).
__global__ void splitk_reduce_hc_mid2_kernel(const float* __restrict__ part, int SL, int M, int N,
                                             float* __restrict__ t, float* __restrict__ post, int inject)
{
    int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (int64_t) M * N) return;
    int r = (int) (idx / N), o = (int) (idx % N);
    float s = 0.f;
    for (int sl = 0; sl < SL; ++sl) s += part[(int64_t) sl * M * N + idx];
    if (o < 256)
    {
        float a = s * 0.25f;
        t[(int64_t) r * 256 + o] = a / (1.0f + __expf(-a));
    }
    else if (inject && o < 260)
    {
        post[(int64_t) r * 4 + (o - 256)] = 2.0f / (1.0f + __expf(-s * 0.25f));
    }
}

// Fused HC decode up [8192, 256] NVFP4 GEMV + mix2: 1 half-warp handles all 4 streams for col i,
// so g [M, 8192] never goes to DRAM and no separate hc_mix2 launch runs (2 per layer, 80 per step).
template <int MT>
__global__ __launch_bounds__(128, 6) void hc_upmix_nvfp4_kernel(const float* __restrict__ t, int M,
                                                                const uint8_t* __restrict__ w, const uint8_t* __restrict__ sc,
                                                                float scale2, const float* __restrict__ n_in, float* __restrict__ mixed)
{
    int hw = threadIdx.x >> 4, lane = threadIdx.x & 15;
    int col = blockIdx.x * 8 + hw;
    if (col >= H) return;
    float mix_acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) mix_acc[m] = 0.f;
    int k = lane * 16;
    #pragma unroll
    for (int s_idx = 0; s_idx < 4; ++s_idx)
    {
        int row = s_idx * H + col;
        uint2 wb = __ldg(reinterpret_cast<const uint2*>(w + (int64_t) row * 128 + lane * 8));
        float sf = e4m3_f(__ldg(sc + (int64_t) row * 16 + lane));
        float2 f0 = e2m1x2_f2(wb.x & 0xFFu), f1 = e2m1x2_f2((wb.x >> 8) & 0xFFu);
        float2 f2 = e2m1x2_f2((wb.x >> 16) & 0xFFu), f3 = e2m1x2_f2(wb.x >> 24);
        float2 f4 = e2m1x2_f2(wb.y & 0xFFu), f5 = e2m1x2_f2((wb.y >> 8) & 0xFFu);
        float2 f6 = e2m1x2_f2((wb.y >> 16) & 0xFFu), f7 = e2m1x2_f2(wb.y >> 24);
        #pragma unroll
        for (int m = 0; m < MT; ++m)
        {
            if (m >= M) break;
            const float* xm = t + (int64_t) m * 256 + k;
            float4 x0 = *(const float4*) (xm + 0), x1 = *(const float4*) (xm + 4);
            float4 x2 = *(const float4*) (xm + 8), x3 = *(const float4*) (xm + 12);
            float d = (x0.x * f0.x + x0.y * f0.y + x0.z * f1.x + x0.w * f1.y
                     + x1.x * f2.x + x1.y * f2.y + x1.z * f3.x + x1.w * f3.y
                     + x2.x * f4.x + x2.y * f4.y + x2.z * f5.x + x2.w * f5.y
                     + x3.x * f6.x + x3.y * f6.y + x3.z * f7.x + x3.w * f7.y) * sf;
            float g = halfwarp_sum(d) * scale2;
            if (lane == 0)
            {
                float nv = n_in[(int64_t) m * (4 * H) + row];
                mix_acc[m] += nv / (1.0f + __expf(-g));
            }
        }
    }
    if (lane == 0)
    {
        #pragma unroll
        for (int m = 0; m < MT; ++m)
        {
            if (m >= M) break;
            mixed[(int64_t) m * H + col] = mix_acc[m] * 0.25f;
        }
    }
}

// Per-row FP8 E4M3 W8A32 GEMV: 1 row/warp for MT=1, 2 rows/warp for MT>=2 (halves the L1 x-load traffic).
template <int MT>
__global__ __launch_bounds__(128, 6) void fp8_gemv_k512(const float* __restrict__ x, int M,
                                                        const uint8_t* __restrict__ q, const float* __restrict__ row_scale,
                                                        int K, int N, float* __restrict__ y)
{
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if constexpr (MT == 1)
    {
        int n = blockIdx.x * 4 + warp;
        if (n >= N) return;
        const uint8_t* qr = q + (int64_t) n * K;
        float acc = 0.f;
        for (int k0 = 0; k0 < K; k0 += 512)
        {
            uint4 qb = __ldg(reinterpret_cast<const uint4*>(qr + k0 + lane * 16));
            float2 a0 = e4m3x2_f2(qb.x & 0xFFFFu), a1 = e4m3x2_f2(qb.x >> 16);
            float2 a2 = e4m3x2_f2(qb.y & 0xFFFFu), a3 = e4m3x2_f2(qb.y >> 16);
            float2 a4 = e4m3x2_f2(qb.z & 0xFFFFu), a5 = e4m3x2_f2(qb.z >> 16);
            float2 a6 = e4m3x2_f2(qb.w & 0xFFFFu), a7 = e4m3x2_f2(qb.w >> 16);
            const float* xm = x + k0 + lane * 16;
            float4 x0 = *(const float4*) (xm + 0), x1 = *(const float4*) (xm + 4);
            float4 x2 = *(const float4*) (xm + 8), x3 = *(const float4*) (xm + 12);
            acc += x0.x * a0.x + x0.y * a0.y + x0.z * a1.x + x0.w * a1.y
                 + x1.x * a2.x + x1.y * a2.y + x1.z * a3.x + x1.w * a3.y
                 + x2.x * a4.x + x2.y * a4.y + x2.z * a5.x + x2.w * a5.y
                 + x3.x * a6.x + x3.y * a6.y + x3.z * a7.x + x3.w * a7.y;
        }
        float v = warp_sum(acc) * __ldg(row_scale + n);
        if (lane == 0) y[n] = v;
        return;
    }

    int n0 = (blockIdx.x * 4 + warp) * 2;
    if (n0 >= N) return;
    bool has1 = (n0 + 1) < N;
    const uint8_t* qr0 = q + (int64_t) n0 * K;
    const uint8_t* qr1 = has1 ? (qr0 + K) : qr0;
    float acc0[MT], acc1[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) { acc0[m] = 0.f; acc1[m] = 0.f; }
    for (int k0 = 0; k0 < K; k0 += 512)
    {
        uint4 qb0 = __ldg(reinterpret_cast<const uint4*>(qr0 + k0 + lane * 16));
        uint4 qb1 = __ldg(reinterpret_cast<const uint4*>(qr1 + k0 + lane * 16));
        float2 a0 = e4m3x2_f2(qb0.x & 0xFFFFu), a1 = e4m3x2_f2(qb0.x >> 16);
        float2 a2 = e4m3x2_f2(qb0.y & 0xFFFFu), a3 = e4m3x2_f2(qb0.y >> 16);
        float2 a4 = e4m3x2_f2(qb0.z & 0xFFFFu), a5 = e4m3x2_f2(qb0.z >> 16);
        float2 a6 = e4m3x2_f2(qb0.w & 0xFFFFu), a7 = e4m3x2_f2(qb0.w >> 16);
        float2 b0 = e4m3x2_f2(qb1.x & 0xFFFFu), b1 = e4m3x2_f2(qb1.x >> 16);
        float2 b2 = e4m3x2_f2(qb1.y & 0xFFFFu), b3 = e4m3x2_f2(qb1.y >> 16);
        float2 b4 = e4m3x2_f2(qb1.z & 0xFFFFu), b5 = e4m3x2_f2(qb1.z >> 16);
        float2 b6 = e4m3x2_f2(qb1.w & 0xFFFFu), b7 = e4m3x2_f2(qb1.w >> 16);
        int k = k0 + lane * 16;
        #pragma unroll
        for (int m = 0; m < MT; ++m)
        {
            if (m >= M) break;
            const float* xm = x + (int64_t) m * K + k;
            float4 x0 = *(const float4*) (xm + 0), x1 = *(const float4*) (xm + 4);
            float4 x2 = *(const float4*) (xm + 8), x3 = *(const float4*) (xm + 12);
            acc0[m] += x0.x * a0.x + x0.y * a0.y + x0.z * a1.x + x0.w * a1.y
                     + x1.x * a2.x + x1.y * a2.y + x1.z * a3.x + x1.w * a3.y
                     + x2.x * a4.x + x2.y * a4.y + x2.z * a5.x + x2.w * a5.y
                     + x3.x * a6.x + x3.y * a6.y + x3.z * a7.x + x3.w * a7.y;
            acc1[m] += x0.x * b0.x + x0.y * b0.y + x0.z * b1.x + x0.w * b1.y
                     + x1.x * b2.x + x1.y * b2.y + x1.z * b3.x + x1.w * b3.y
                     + x2.x * b4.x + x2.y * b4.y + x2.z * b5.x + x2.w * b5.y
                     + x3.x * b6.x + x3.y * b6.y + x3.z * b7.x + x3.w * b7.y;
        }
    }
    float sc0 = __ldg(row_scale + n0);
    float sc1 = has1 ? __ldg(row_scale + n0 + 1) : 0.f;
    #pragma unroll
    for (int m = 0; m < MT; ++m)
    {
        if (m >= M) break;
        float v0 = warp_sum(acc0[m]) * sc0;
        float v1 = warp_sum(acc1[m]) * sc1;
        if (lane == 0)
        {
            y[(int64_t) m * N + n0] = v0;
            if (has1) y[(int64_t) m * N + n0 + 1] = v1;
        }
    }
}

template <int MT>
__global__ __launch_bounds__(128) void fp8_gemv_k256(const float* __restrict__ x, int M,
                                                     const uint8_t* __restrict__ q, const float* __restrict__ row_scale,
                                                     int N, float* __restrict__ y)
{
    int hw = threadIdx.x >> 4, lane = threadIdx.x & 15;
    int n = blockIdx.x * 8 + hw;
    if (n >= N) return;
    uint4 qb = __ldg(reinterpret_cast<const uint4*>(q + (int64_t) n * 256 + lane * 16));
    float wf[16];
    uint32_t words[4] = {qb.x, qb.y, qb.z, qb.w};
    #pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        float2 f0 = e4m3x2_f2(words[i] & 0xFFFFu);
        float2 f1 = e4m3x2_f2(words[i] >> 16);
        wf[4 * i + 0] = f0.x; wf[4 * i + 1] = f0.y;
        wf[4 * i + 2] = f1.x; wf[4 * i + 3] = f1.y;
    }
    float sc = __ldg(row_scale + n);
    int k = lane * 16;
    #pragma unroll
    for (int m = 0; m < MT; ++m)
    {
        if (m >= M) break;
        const float* xm = x + (int64_t) m * 256 + k;
        float4 x0 = *(const float4*) (xm + 0), x1 = *(const float4*) (xm + 4);
        float4 x2 = *(const float4*) (xm + 8), x3 = *(const float4*) (xm + 12);
        float acc = x0.x * wf[0] + x0.y * wf[1] + x0.z * wf[2] + x0.w * wf[3]
                  + x1.x * wf[4] + x1.y * wf[5] + x1.z * wf[6] + x1.w * wf[7]
                  + x2.x * wf[8] + x2.y * wf[9] + x2.z * wf[10] + x2.w * wf[11]
                  + x3.x * wf[12] + x3.y * wf[13] + x3.z * wf[14] + x3.w * wf[15];
        float v = halfwarp_sum(acc) * sc;
        if (lane == 0) y[(int64_t) m * N + n] = v;
    }
}

template <int MT>
__global__ __launch_bounds__(128) void fp8_gemv_splitk(const float* __restrict__ x, int M,
                                                       const uint8_t* __restrict__ q, const float* __restrict__ row_scale,
                                                       int K, int N, int SL, float* __restrict__ part)
{
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int n = blockIdx.x * 4 + warp, sl = blockIdx.y;
    if (n >= N) return;
    int ks = K / SL, k0_start = sl * ks, k0_end = k0_start + ks;
    const uint8_t* qr = q + (int64_t) n * K;
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.f;
    for (int k0 = k0_start; k0 < k0_end; k0 += 512)
    {
        uint4 qb = __ldg(reinterpret_cast<const uint4*>(qr + k0 + lane * 16));
        float wf[16];
        uint32_t words[4] = {qb.x, qb.y, qb.z, qb.w};
        #pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            float2 f0 = e4m3x2_f2(words[i] & 0xFFFFu);
            float2 f1 = e4m3x2_f2(words[i] >> 16);
            wf[4 * i + 0] = f0.x; wf[4 * i + 1] = f0.y;
            wf[4 * i + 2] = f1.x; wf[4 * i + 3] = f1.y;
        }
        int k = k0 + lane * 16;
        #pragma unroll
        for (int m = 0; m < MT; ++m)
        {
            if (m >= M) break;
            const float* xm = x + (int64_t) m * K + k;
            float4 x0 = *(const float4*) (xm + 0), x1 = *(const float4*) (xm + 4);
            float4 x2 = *(const float4*) (xm + 8), x3 = *(const float4*) (xm + 12);
            acc[m] += x0.x * wf[0] + x0.y * wf[1] + x0.z * wf[2] + x0.w * wf[3]
                    + x1.x * wf[4] + x1.y * wf[5] + x1.z * wf[6] + x1.w * wf[7]
                    + x2.x * wf[8] + x2.y * wf[9] + x2.z * wf[10] + x2.w * wf[11]
                    + x3.x * wf[12] + x3.y * wf[13] + x3.z * wf[14] + x3.w * wf[15];
        }
    }
    float sc = __ldg(row_scale + n);
    #pragma unroll
    for (int m = 0; m < MT; ++m)
    {
        if (m >= M) break;
        float v = warp_sum(acc[m]) * sc;
        if (lane == 0) part[((int64_t) sl * M + m) * N + n] = v;
    }
}

// Fused HC decode down [N = 256 | 260, 8192] per-row FP8 GEMV + split-K reduce + mid2. One block per G output rows,
// warp w = K slice w (1024 wide, the same 8 slices as fp8_gemv_splitk), so the per-output order is unchanged: lane
// partial over the slice's two 512 steps, warp_sum, * row_scale, then slices 0..7 summed from 0 in a fixed order.
// All G x 2 weight loads of a warp are issued up front; the slice partials meet in shared memory instead of a DRAM
// workspace, and t / post are written directly (no splitk_reduce / mid2 launches).
template <int MT, int G>
__global__ __launch_bounds__(256) void hc_down_fp8_mid2_kernel(const float* __restrict__ x, int M,
                                                              const uint8_t* __restrict__ q, const float* __restrict__ row_scale,
                                                              int N, float* __restrict__ t, float* __restrict__ post, int inject)
{
    constexpr int K = 8192, KS = 1024;
    __shared__ float red[8][G][MT];
    const int sl = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int n0 = blockIdx.x * G;
    uint4 qb[G][2];
    #pragma unroll
    for (int g = 0; g < G; ++g)
    {
        int n = min(n0 + g, N - 1);
        const uint8_t* qr = q + (int64_t) n * K + sl * KS + lane * 16;
        qb[g][0] = __ldg(reinterpret_cast<const uint4*>(qr));
        qb[g][1] = __ldg(reinterpret_cast<const uint4*>(qr + 512));
    }
    float acc[G][MT];
    #pragma unroll
    for (int g = 0; g < G; ++g)
        #pragma unroll
        for (int m = 0; m < MT; ++m) acc[g][m] = 0.f;
    #pragma unroll
    for (int j = 0; j < 2; ++j)
    {
        const int k = sl * KS + j * 512 + lane * 16;
        float wf[G][16];
        #pragma unroll
        for (int g = 0; g < G; ++g)
        {
            uint32_t words[4] = {qb[g][j].x, qb[g][j].y, qb[g][j].z, qb[g][j].w};
            #pragma unroll
            for (int i = 0; i < 4; ++i)
            {
                float2 f0 = e4m3x2_f2(words[i] & 0xFFFFu);
                float2 f1 = e4m3x2_f2(words[i] >> 16);
                wf[g][4 * i + 0] = f0.x; wf[g][4 * i + 1] = f0.y;
                wf[g][4 * i + 2] = f1.x; wf[g][4 * i + 3] = f1.y;
            }
        }
        #pragma unroll
        for (int m = 0; m < MT; ++m)
        {
            const float* xm = x + (int64_t) (m < M ? m : M - 1) * K + k;  // rows m >= M: computed, never stored
            float4 x0 = *(const float4*) (xm + 0), x1 = *(const float4*) (xm + 4);
            float4 x2 = *(const float4*) (xm + 8), x3 = *(const float4*) (xm + 12);
            #pragma unroll
            for (int g = 0; g < G; ++g)
                acc[g][m] += x0.x * wf[g][0] + x0.y * wf[g][1] + x0.z * wf[g][2] + x0.w * wf[g][3]
                           + x1.x * wf[g][4] + x1.y * wf[g][5] + x1.z * wf[g][6] + x1.w * wf[g][7]
                           + x2.x * wf[g][8] + x2.y * wf[g][9] + x2.z * wf[g][10] + x2.w * wf[g][11]
                           + x3.x * wf[g][12] + x3.y * wf[g][13] + x3.z * wf[g][14] + x3.w * wf[g][15];
        }
    }
    #pragma unroll
    for (int g = 0; g < G; ++g)
    {
        float sc = __ldg(row_scale + min(n0 + g, N - 1));
        #pragma unroll
        for (int m = 0; m < MT; ++m)
        {
            float v = warp_sum(acc[g][m]) * sc;
            if (lane == 0) red[sl][g][m] = v;
        }
    }
    __syncthreads();
    if (threadIdx.x < G * MT)
    {
        const int g = threadIdx.x / MT, m = threadIdx.x % MT, o = n0 + g;
        if (m >= M || o >= N) return;
        float s = 0.f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) s += red[i][g][m];
        if (o < 256)
        {
            float a = s * 0.25f;
            t[(int64_t) m * 256 + o] = a / (1.0f + __expf(-a));
        }
        else if (inject && o < 260)
        {
            post[(int64_t) m * 4 + (o - 256)] = 2.0f / (1.0f + __expf(-s * 0.25f));
        }
    }
}

// Fused HC decode up [8192, 256] per-row FP8 GEMV + mix2. Half-warp per output column i: it loads the 4 stream rows
// s * 2048 + i up front and reads each t row once for all of them; the dot products keep fp8_gemv_k256's order (lane * 16
// slice, halfwarp_sum, * row_scale; lane 0's sum is broadcast), then lane 4 m + s applies stream s's gate for row m and
// lane 4 m adds the four streams as mix2_kernel does, so g [M, 8192] never goes to memory.
template <int MT>
__global__ __launch_bounds__(128) void hc_upmix_fp8_kernel(const float* __restrict__ t, int M,
                                                          const uint8_t* __restrict__ q, const float* __restrict__ row_scale,
                                                          const float* __restrict__ n_in, float* __restrict__ mixed)
{
    constexpr int D = 2048, F = 8192, P = (MT * 4 + 15) / 16;
    const int hw = threadIdx.x >> 4, lane = threadIdx.x & 15;
    const int i = blockIdx.x * 8 + hw;
    uint4 qb[4];
    float sc[4];
    #pragma unroll
    for (int s = 0; s < 4; ++s)
    {
        const int row = s * D + i;
        qb[s] = __ldg(reinterpret_cast<const uint4*>(q + (int64_t) row * 256 + lane * 16));
        sc[s] = __ldg(row_scale + row);
    }
    // slot p of this lane: row m = (p * 16 + lane) / 4, stream lane % 4
    float nv[P], gv[P];
    #pragma unroll
    for (int p = 0; p < P; ++p)
    {
        const int m = (p * 16 + lane) >> 2;
        nv[p] = m < M ? n_in[(int64_t) m * F + (lane & 3) * D + i] : 0.f;
        gv[p] = 0.f;
    }
    float wf[4][16];
    #pragma unroll
    for (int s = 0; s < 4; ++s)
    {
        uint32_t words[4] = {qb[s].x, qb[s].y, qb[s].z, qb[s].w};
        #pragma unroll
        for (int j = 0; j < 4; ++j)
        {
            float2 f0 = e4m3x2_f2(words[j] & 0xFFFFu);
            float2 f1 = e4m3x2_f2(words[j] >> 16);
            wf[s][4 * j + 0] = f0.x; wf[s][4 * j + 1] = f0.y;
            wf[s][4 * j + 2] = f1.x; wf[s][4 * j + 3] = f1.y;
        }
    }
    const int k = lane * 16;
    #pragma unroll
    for (int m = 0; m < MT; ++m)
    {
        const float* xm = t + (int64_t) (m < M ? m : M - 1) * 256 + k;
        float4 x0 = *(const float4*) (xm + 0), x1 = *(const float4*) (xm + 4);
        float4 x2 = *(const float4*) (xm + 8), x3 = *(const float4*) (xm + 12);
        #pragma unroll
        for (int s = 0; s < 4; ++s)
        {
            const float* w = wf[s];
            float acc = x0.x * w[0] + x0.y * w[1] + x0.z * w[2] + x0.w * w[3]
                      + x1.x * w[4] + x1.y * w[5] + x1.z * w[6] + x1.w * w[7]
                      + x2.x * w[8] + x2.y * w[9] + x2.z * w[10] + x2.w * w[11]
                      + x3.x * w[12] + x3.y * w[13] + x3.z * w[14] + x3.w * w[15];
            float g = __shfl_sync(0xffffffffu, halfwarp_sum(acc), 0, 16) * sc[s];
            if (m * 4 + s == (m >> 2) * 16 + lane) gv[m >> 2] = g;  // rows m >= M: discarded (nv 0, no store)
        }
    }
    #pragma unroll
    for (int p = 0; p < P; ++p)
    {
        const int m = (p * 16 + lane) >> 2;
        float v = nv[p] / (1.0f + __expf(-gv[p]));
        float v1 = __shfl_down_sync(0xffffffffu, v, 1, 16);
        float v2 = __shfl_down_sync(0xffffffffu, v, 2, 16);
        float v3 = __shfl_down_sync(0xffffffffu, v, 3, 16);
        if ((lane & 3) == 0 && m < M) mixed[(int64_t) m * D + i] = ((v + v1) + (v2 + v3)) * 0.25f;
    }
}

// BF16 W16A32 GEMV (exact BF16 baseline, K % 256 == 0): 32 lanes x 8 bf16 (uint4) = 512B coalesced read.
template <int MT>
__global__ __launch_bounds__(128) void bf16_gemv_k256(const float* __restrict__ x, int M,
                                                      const __nv_bfloat16* __restrict__ w, int K, int N, float* __restrict__ y)
{
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int n = blockIdx.x * 4 + warp;
    if (n >= N) return;
    const __nv_bfloat16* wr = w + (int64_t) n * K;
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.f;
    for (int k0 = 0; k0 < K; k0 += 256)
    {
        uint4 wb = __ldg(reinterpret_cast<const uint4*>(wr + k0 + lane * 8));
        const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&wb);
        float2 w0 = __bfloat1622float2(bp[0]), w1 = __bfloat1622float2(bp[1]);
        float2 w2 = __bfloat1622float2(bp[2]), w3 = __bfloat1622float2(bp[3]);
        int k = k0 + lane * 8;
        #pragma unroll
        for (int m = 0; m < MT; ++m)
        {
            if (m >= M) break;
            const float* xm = x + (int64_t) m * K + k;
            float4 x0 = *(const float4*) (xm + 0), x1 = *(const float4*) (xm + 4);
            acc[m] += x0.x * w0.x + x0.y * w0.y + x0.z * w1.x + x0.w * w1.y
                    + x1.x * w2.x + x1.y * w2.y + x1.z * w3.x + x1.w * w3.y;
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m)
    {
        if (m >= M) break;
        float v = warp_sum(acc[m]);
        if (lane == 0) y[(int64_t) m * N + n] = v;
    }
}

__device__ __forceinline__ float to_f32(float v) { return v; }
__device__ __forceinline__ float to_f32(__nv_bfloat16 v) { return __bfloat162float(v); }

// ---- MoE Router (256 experts, softmax + top-8 + renormalize, ties keep lower ID) ----
template <typename InT>
__global__ __launch_bounds__(256) void moe_route_kernel(const InT* __restrict__ logits, int64_t ld, int R,
                                                        int64_t* __restrict__ idx, float* __restrict__ w)
{
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (warp >= R) return;
    const InT* l = logits + (int64_t) warp * ld;
    float v[8], mx = -FLT_MAX;
    #pragma unroll
    for (int i = 0; i < 8; ++i) { v[i] = to_f32(l[lane * 8 + i]); mx = fmaxf(mx, v[i]); }
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, m));
    float sum = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) { v[i] = __expf(v[i] - mx); sum += v[i]; }
    sum = warp_sum(sum);
    float inv = 1.0f / sum;
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] *= inv;
    // Pick top-8 iteratively across the warp (deterministic tie-break: lower expert id)
    int best_id[TOPK];
    float best_w[TOPK];
    float wsum = 0.f;
    #pragma unroll
    for (int k = 0; k < TOPK; ++k)
    {
        float lm = -1.f;
        int li = E_MAX;
        #pragma unroll
        for (int i = 0; i < 8; ++i)
        {
            if (v[i] > lm) { lm = v[i]; li = lane * 8 + i; }
        }
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1)
        {
            float om = __shfl_xor_sync(0xffffffffu, lm, m);
            int oi = __shfl_xor_sync(0xffffffffu, li, m);
            if (om > lm || (om == lm && oi < li)) { lm = om; li = oi; }
        }
        li = min(li, E_MAX - 1);   // a NaN / inf logit makes every v NaN and no lane picks; keep the id in range
        best_id[k] = li;
        best_w[k] = lm;
        wsum += lm;
        if ((li >> 3) == lane) v[li & 7] = -2.f;
    }
    if (lane < TOPK)
    {
        idx[(int64_t) warp * TOPK + lane] = best_id[lane];
        w[(int64_t) warp * TOPK + lane] = best_w[lane] / wsum;
    }
}

__global__ void silu_mul_kernel(const float* __restrict__ g, const float* __restrict__ u, float* __restrict__ h, int64_t n)
{
    int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gv = g[i];
    h[i] = (gv / (1.0f + __expf(-gv))) * u[i];
}

template <typename InT, typename OutT>
__global__ void silu_mul_packed_kernel(const InT* __restrict__ gu, OutT* __restrict__ h, int R, int I)
{
    int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (int64_t) R * I) return;
    int r = (int) (idx / I), j = (int) (idx % I);
    const InT* row = gu + (int64_t) r * (2 * I);
    float gv = to_f32(row[j]);
    float res = (gv / (1.0f + __expf(-gv))) * to_f32(row[I + j]);
    if constexpr (sizeof(OutT) == 2) h[idx] = __float2bfloat16_rn(res);
    else h[idx] = res;
}

template <typename InT>
__global__ void gate_scale_kernel(const InT* __restrict__ gl, int64_t ldg, int col, const InT* __restrict__ d,
                                  float* __restrict__ out, int R, int N)
{
    int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t) R * N) return;
    int r = (int) (i / N);
    float s = 1.0f / (1.0f + __expf(-to_f32(gl[(int64_t) r * ldg + col])));
    out[i] = to_f32(d[i]) * s;
}

// ---- Grouped NVFP4 MoE (256 experts, top-8, H=2048, I=512) ----
struct Item { int e, off, n, pad; };

// Sort the P = rows x top-k (token, expert) pairs by expert into items of <= GR rows. The order of one expert's pairs
// (the atomicAdd on fill) varies between runs; that is harmless because every pair row is computed on its own and
// pairmap / prow carry it back to its token and slot.
__global__ __launch_bounds__(256) void moe_group_kernel(const int64_t* __restrict__ idx, int P, int GR, int* __restrict__ G,
                                                        Item* __restrict__ items, int* __restrict__ pairmap, int* __restrict__ prow)
{
    __shared__ int cnt[E_MAX], fill[E_MAX], eoff[E_MAX];
    int e = threadIdx.x;
    cnt[e] = 0; fill[e] = 0;
    __syncthreads();
    for (int p = e; p < P; p += 256) atomicAdd(&cnt[(int) idx[p]], 1);
    __syncthreads();
    typedef cub::BlockScan<int, 256> Scan;
    __shared__ typename Scan::TempStorage tmp;
    const int c = cnt[e], ni = (c + GR - 1) / GR;
    int off, gi, total;
    Scan(tmp).ExclusiveSum(c, off);
    __syncthreads();
    Scan(tmp).ExclusiveSum(ni, gi, total);
    eoff[e] = off;
    for (int j = 0; j < ni; ++j) items[gi + j] = Item{e, off + j * GR, min(GR, c - j * GR), 0};
    if (e == 0) *G = total;
    __syncthreads();
    for (int p = e; p < P; p += 256)
    {
        const int ex = (int) idx[p];
        const int pos = eoff[ex] + atomicAdd(&fill[ex], 1);
        if (pairmap) pairmap[p] = pos;
        prow[pos] = p;
    }
}

// Decode MoE gate+up+SwiGLU+rw (R <= 32, items of <= 16 rows): grid (I/4 = 128, Gmax), 128 threads (4 warps = 4 cols).
// Fast paths for it.n == 1 (commonest case in decode/verify) and it.n <= 4 keep all accumulators in registers (zero local spills).
__device__ __forceinline__ float dot16_fp4(const float* __restrict__ xm, uint2 wb)
{
    float2 f0 = e2m1x2_f2(wb.x & 0xFFu), f1 = e2m1x2_f2((wb.x >> 8) & 0xFFu);
    float2 f2 = e2m1x2_f2((wb.x >> 16) & 0xFFu), f3 = e2m1x2_f2(wb.x >> 24);
    float2 f4 = e2m1x2_f2(wb.y & 0xFFu), f5 = e2m1x2_f2((wb.y >> 8) & 0xFFu);
    float2 f6 = e2m1x2_f2((wb.y >> 16) & 0xFFu), f7 = e2m1x2_f2(wb.y >> 24);
    float4 x0 = *(const float4*) (xm + 0), x1 = *(const float4*) (xm + 4);
    float4 x2 = *(const float4*) (xm + 8), x3 = *(const float4*) (xm + 12);
    return x0.x * f0.x + x0.y * f0.y + x0.z * f1.x + x0.w * f1.y
         + x1.x * f2.x + x1.y * f2.y + x1.z * f3.x + x1.w * f3.y
         + x2.x * f4.x + x2.y * f4.y + x2.z * f5.x + x2.w * f5.y
         + x3.x * f6.x + x3.y * f6.y + x3.z * f7.x + x3.w * f7.y;
}

__global__ __launch_bounds__(128, 6) void moe_up_decode_kernel(
    const float* __restrict__ x, const uint8_t* __restrict__ w1, const uint8_t* __restrict__ s1, const float* __restrict__ g1,
    const uint8_t* __restrict__ w3, const uint8_t* __restrict__ s3, const float* __restrict__ g3,
    const float* __restrict__ rw, const int* __restrict__ G, const Item* __restrict__ items, const int* __restrict__ prow,
    float* __restrict__ h)
{
    if ((int) blockIdx.y >= *G) return;
    const Item it = items[blockIdx.y];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int j = blockIdx.x * 4 + warp;
    const int64_t row_w = (int64_t) it.e * I_MOE + j;
    const uint8_t* w1r = w1 + row_w * (H / 2);
    const uint8_t* s1r = s1 + row_w * (H / 16);
    const uint8_t* w3r = w3 + row_w * (H / 2);
    const uint8_t* s3r = s3 + row_w * (H / 16);
    const float sc1 = g1[it.e], sc3 = g3[it.e];

    if (it.n == 1)
    {
        int p0 = prow[it.off];
        const float* x0 = x + (int64_t) (p0 / TOPK) * H + lane * 16;
        float ag = 0.f, au = 0.f;
        #pragma unroll 1
        for (int k0 = 0; k0 < H; k0 += 512)
        {
            uint2 b1 = __ldg(reinterpret_cast<const uint2*>(w1r + (k0 >> 1) + lane * 8));
            float sf1 = e4m3_f(__ldg(s1r + (k0 >> 4) + lane));
            uint2 b3 = __ldg(reinterpret_cast<const uint2*>(w3r + (k0 >> 1) + lane * 8));
            float sf3 = e4m3_f(__ldg(s3r + (k0 >> 4) + lane));
            ag += dot16_fp4(x0 + k0, b1) * sf1;
            au += dot16_fp4(x0 + k0, b3) * sf3;
        }
        float gv = warp_sum(ag) * sc1, uv = warp_sum(au) * sc3;
        if (lane == 0) h[(int64_t) it.off * I_MOE + j] = (gv / (1.0f + __expf(-gv))) * uv * rw[p0];
        return;
    }

    // 2-row register batches keep <= 64 regs/thread (4x the SM occupancy of a 4-row unroll).
    for (int r0 = 0; r0 < it.n; r0 += 2)
    {
        bool has1 = (r0 + 1) < it.n;
        int p0 = prow[it.off + r0];
        int p1 = has1 ? prow[it.off + r0 + 1] : p0;
        const float* x0 = x + (int64_t) (p0 / TOPK) * H + lane * 16;
        const float* x1 = x + (int64_t) (p1 / TOPK) * H + lane * 16;
        float ag0 = 0.f, ag1 = 0.f, au0 = 0.f, au1 = 0.f;
        #pragma unroll 1
        for (int k0 = 0; k0 < H; k0 += 512)
        {
            uint2 b1 = __ldg(reinterpret_cast<const uint2*>(w1r + (k0 >> 1) + lane * 8));
            float sf1 = e4m3_f(__ldg(s1r + (k0 >> 4) + lane));
            float2 f0 = e2m1x2_f2(b1.x & 0xFFu), f1 = e2m1x2_f2((b1.x >> 8) & 0xFFu);
            float2 f2 = e2m1x2_f2((b1.x >> 16) & 0xFFu), f3 = e2m1x2_f2(b1.x >> 24);
            float2 f4 = e2m1x2_f2(b1.y & 0xFFu), f5 = e2m1x2_f2((b1.y >> 8) & 0xFFu);
            float2 f6 = e2m1x2_f2((b1.y >> 16) & 0xFFu), f7 = e2m1x2_f2(b1.y >> 24);
            {
                const float* p = x0 + k0;
                float4 v0 = *(const float4*) (p + 0), v1 = *(const float4*) (p + 4);
                float4 v2 = *(const float4*) (p + 8), v3 = *(const float4*) (p + 12);
                ag0 += (v0.x * f0.x + v0.y * f0.y + v0.z * f1.x + v0.w * f1.y
                      + v1.x * f2.x + v1.y * f2.y + v1.z * f3.x + v1.w * f3.y
                      + v2.x * f4.x + v2.y * f4.y + v2.z * f5.x + v2.w * f5.y
                      + v3.x * f6.x + v3.y * f6.y + v3.z * f7.x + v3.w * f7.y) * sf1;
            }
            if (has1)
            {
                const float* p = x1 + k0;
                float4 v0 = *(const float4*) (p + 0), v1 = *(const float4*) (p + 4);
                float4 v2 = *(const float4*) (p + 8), v3 = *(const float4*) (p + 12);
                ag1 += (v0.x * f0.x + v0.y * f0.y + v0.z * f1.x + v0.w * f1.y
                      + v1.x * f2.x + v1.y * f2.y + v1.z * f3.x + v1.w * f3.y
                      + v2.x * f4.x + v2.y * f4.y + v2.z * f5.x + v2.w * f5.y
                      + v3.x * f6.x + v3.y * f6.y + v3.z * f7.x + v3.w * f7.y) * sf1;
            }
            uint2 b3 = __ldg(reinterpret_cast<const uint2*>(w3r + (k0 >> 1) + lane * 8));
            float sf3 = e4m3_f(__ldg(s3r + (k0 >> 4) + lane));
            f0 = e2m1x2_f2(b3.x & 0xFFu); f1 = e2m1x2_f2((b3.x >> 8) & 0xFFu);
            f2 = e2m1x2_f2((b3.x >> 16) & 0xFFu); f3 = e2m1x2_f2(b3.x >> 24);
            f4 = e2m1x2_f2(b3.y & 0xFFu); f5 = e2m1x2_f2((b3.y >> 8) & 0xFFu);
            f6 = e2m1x2_f2((b3.y >> 16) & 0xFFu); f7 = e2m1x2_f2(b3.y >> 24);
            {
                const float* p = x0 + k0;
                float4 v0 = *(const float4*) (p + 0), v1 = *(const float4*) (p + 4);
                float4 v2 = *(const float4*) (p + 8), v3 = *(const float4*) (p + 12);
                au0 += (v0.x * f0.x + v0.y * f0.y + v0.z * f1.x + v0.w * f1.y
                      + v1.x * f2.x + v1.y * f2.y + v1.z * f3.x + v1.w * f3.y
                      + v2.x * f4.x + v2.y * f4.y + v2.z * f5.x + v2.w * f5.y
                      + v3.x * f6.x + v3.y * f6.y + v3.z * f7.x + v3.w * f7.y) * sf3;
            }
            if (has1)
            {
                const float* p = x1 + k0;
                float4 v0 = *(const float4*) (p + 0), v1 = *(const float4*) (p + 4);
                float4 v2 = *(const float4*) (p + 8), v3 = *(const float4*) (p + 12);
                au1 += (v0.x * f0.x + v0.y * f0.y + v0.z * f1.x + v0.w * f1.y
                      + v1.x * f2.x + v1.y * f2.y + v1.z * f3.x + v1.w * f3.y
                      + v2.x * f4.x + v2.y * f4.y + v2.z * f5.x + v2.w * f5.y
                      + v3.x * f6.x + v3.y * f6.y + v3.z * f7.x + v3.w * f7.y) * sf3;
            }
        }
        float gv0 = warp_sum(ag0) * sc1, uv0 = warp_sum(au0) * sc3;
        if (lane == 0) h[(int64_t) (it.off + r0) * I_MOE + j] = (gv0 / (1.0f + __expf(-gv0))) * uv0 * rw[p0];
        if (has1)
        {
            float gv1 = warp_sum(ag1) * sc1, uv1 = warp_sum(au1) * sc3;
            if (lane == 0) h[(int64_t) (it.off + r0 + 1) * I_MOE + j] = (gv1 / (1.0f + __expf(-gv1))) * uv1 * rw[p1];
        }
    }
}

// Decode MoE down (K = I_MOE = 512: one coalesced warp load per row): 2 output cols/warp, grid (H/8 = 256, Gmax), 128 threads.
__global__ __launch_bounds__(128, 6) void moe_down_decode_kernel(
    const float* __restrict__ h, const uint8_t* __restrict__ w2, const uint8_t* __restrict__ s2, const float* __restrict__ g2,
    const int* __restrict__ G, const Item* __restrict__ items, float* __restrict__ pout)
{
    if ((int) blockIdx.y >= *G) return;
    const Item it = items[blockIdx.y];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int c0 = (blockIdx.x * 4 + warp) * 2;
    const int64_t row_w0 = (int64_t) it.e * H + c0;
    const int64_t row_w1 = row_w0 + 1;
    uint2 wb0 = __ldg(reinterpret_cast<const uint2*>(w2 + row_w0 * (I_MOE / 2) + lane * 8));
    float sc0 = g2[it.e] * e4m3_f(__ldg(s2 + row_w0 * (I_MOE / 16) + lane));
    uint2 wb1 = __ldg(reinterpret_cast<const uint2*>(w2 + row_w1 * (I_MOE / 2) + lane * 8));
    float sc1 = g2[it.e] * e4m3_f(__ldg(s2 + row_w1 * (I_MOE / 16) + lane));
    float2 a0 = e2m1x2_f2(wb0.x & 0xFFu), a1 = e2m1x2_f2((wb0.x >> 8) & 0xFFu);
    float2 a2 = e2m1x2_f2((wb0.x >> 16) & 0xFFu), a3 = e2m1x2_f2(wb0.x >> 24);
    float2 a4 = e2m1x2_f2(wb0.y & 0xFFu), a5 = e2m1x2_f2((wb0.y >> 8) & 0xFFu);
    float2 a6 = e2m1x2_f2((wb0.y >> 16) & 0xFFu), a7 = e2m1x2_f2(wb0.y >> 24);
    float2 b0 = e2m1x2_f2(wb1.x & 0xFFu), b1 = e2m1x2_f2((wb1.x >> 8) & 0xFFu);
    float2 b2 = e2m1x2_f2((wb1.x >> 16) & 0xFFu), b3 = e2m1x2_f2(wb1.x >> 24);
    float2 b4 = e2m1x2_f2(wb1.y & 0xFFu), b5 = e2m1x2_f2((wb1.y >> 8) & 0xFFu);
    float2 b6 = e2m1x2_f2((wb1.y >> 16) & 0xFFu), b7 = e2m1x2_f2(wb1.y >> 24);
    int k = lane * 16;
    for (int r = 0; r < it.n; ++r)
    {
        const float* xm = h + (int64_t) (it.off + r) * I_MOE + k;
        float4 x0 = *(const float4*) (xm + 0), x1 = *(const float4*) (xm + 4);
        float4 x2 = *(const float4*) (xm + 8), x3 = *(const float4*) (xm + 12);
        float d0 = (x0.x * a0.x + x0.y * a0.y + x0.z * a1.x + x0.w * a1.y
                  + x1.x * a2.x + x1.y * a2.y + x1.z * a3.x + x1.w * a3.y
                  + x2.x * a4.x + x2.y * a4.y + x2.z * a5.x + x2.w * a5.y
                  + x3.x * a6.x + x3.y * a6.y + x3.z * a7.x + x3.w * a7.y) * sc0;
        float d1 = (x0.x * b0.x + x0.y * b0.y + x0.z * b1.x + x0.w * b1.y
                  + x1.x * b2.x + x1.y * b2.y + x1.z * b3.x + x1.w * b3.y
                  + x2.x * b4.x + x2.y * b4.y + x2.z * b5.x + x2.w * b5.y
                  + x3.x * b6.x + x3.y * b6.y + x3.z * b7.x + x3.w * b7.y) * sc1;
        float v0 = warp_sum(d0);
        float v1 = warp_sum(d1);
        if (lane == 0)
        {
            pout[(int64_t) (it.off + r) * H + c0] = v0;
            pout[(int64_t) (it.off + r) * H + c0 + 1] = v1;
        }
    }
}

// Prefill MoE gate+up+SwiGLU+rw on the sm_121a block-scaled FP4 MMA (mxf4nvf4.block_scale.scale_vec::4X.m16n8k64).
// GR = 64 rows per item; 256 threads = 4 M-warps x 2 N-warps covering 64 rows x 32 cols.
// The block stages each 2.3 KB B tile in shared memory once for its 4 M-warps (4x fewer expert weight reads from
// DRAM / L2); h is written in BF16 (half the bytes of FP32).
__global__ __launch_bounds__(256) void moe_up_tc_kernel(
    const uint8_t* __restrict__ xc, const uint8_t* __restrict__ xs, const float* __restrict__ xrs,
    const uint8_t* __restrict__ w1, const uint8_t* __restrict__ s1, const float* __restrict__ g1,
    const uint8_t* __restrict__ w3, const uint8_t* __restrict__ s3, const float* __restrict__ g3,
    const float* __restrict__ rw, const int* __restrict__ G, const Item* __restrict__ items, const int* __restrict__ prow,
    __nv_bfloat16* __restrict__ h)
{
    if ((int) blockIdx.y >= *G) return;
    __shared__ uint32_t sw1[32][8], sw3[32][8];
    __shared__ uint32_t ss1[32], ss3[32];
    const Item it = items[blockIdx.y];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int wm = warp & 3, wn = warp >> 2;
    const int j0_blk = blockIdx.x * 32;
    const int j0 = j0_blk + wn * 16;
    // A fragment rows: this lane owns item rows mr0 (fragment row g) and mr1 (row g+8). Invalid rows use token 0 as a
    // harmless stand-in address and are never loaded. Scale row: even t -> mr0, odd t -> mr1 (thread-id-a = 0 reads
    // quad lanes 0/1; lanes 2/3 carry duplicates).
    const int mr0 = wm * 16 + g, mr1 = mr0 + 8;
    const bool v0 = mr0 < it.n, v1 = mr1 < it.n;
    const int p0 = v0 ? prow[it.off + mr0] : 0, p1 = v1 ? prow[it.off + mr1] : 0;
    const int tok0 = p0 / TOPK, tok1 = p1 / TOPK;
    const uint8_t* xc0 = xc + (int64_t) tok0 * (H / 2) + 4 * t;
    const uint8_t* xc1 = xc + (int64_t) tok1 * (H / 2) + 4 * t;
    const bool vs = (t & 1) ? v1 : v0;
    const uint8_t* xsl = xs + (int64_t) ((t & 1) ? tok1 : tok0) * (H / 16);

    const int ld_col = tid >> 3, ld_w = tid & 7;
    const int64_t ld_row = (int64_t) it.e * I_MOE + j0_blk + ld_col;
    const uint8_t* w1_ld = w1 + ld_row * (H / 2) + ld_w * 4;
    const uint8_t* w3_ld = w3 + ld_row * (H / 2) + ld_w * 4;
    const uint8_t* s1_ld = s1 + ld_row * (H / 16);
    const uint8_t* s3_ld = s3 + ld_row * (H / 16);

    float ag0[4] = {}, ag1[4] = {}, au0[4] = {}, au1[4] = {};
    for (int kg = 0; kg < H / 64; ++kg)
    {
        sw1[ld_col][ld_w] = __ldg(reinterpret_cast<const uint32_t*>(w1_ld + kg * 32));
        sw3[ld_col][ld_w] = __ldg(reinterpret_cast<const uint32_t*>(w3_ld + kg * 32));
        if (ld_w == 0)
        {
            ss1[ld_col] = __ldg(reinterpret_cast<const uint32_t*>(s1_ld + kg * 4));
            ss3[ld_col] = __ldg(reinterpret_cast<const uint32_t*>(s3_ld + kg * 4));
        }
        __syncthreads();
        if (wm * 16 < it.n)
        {
            uint32_t a[4] = {0u, 0u, 0u, 0u}, sa = 0u;
            if (v0)
            {
                a[0] = __ldg(reinterpret_cast<const uint32_t*>(xc0 + kg * 32));
                a[2] = __ldg(reinterpret_cast<const uint32_t*>(xc0 + kg * 32 + 16));
            }
            if (v1)
            {
                a[1] = __ldg(reinterpret_cast<const uint32_t*>(xc1 + kg * 32));
                a[3] = __ldg(reinterpret_cast<const uint32_t*>(xc1 + kg * 32 + 16));
            }
            if (vs) sa = __ldg(reinterpret_cast<const uint32_t*>(xsl + kg * 4));
            int cA = wn * 16 + g, cB = cA + 8;
            mma_fp4(ag0, a, sw1[cA][t], sw1[cA][t + 4], sa, ss1[cA]);
            mma_fp4(ag1, a, sw1[cB][t], sw1[cB][t + 4], sa, ss1[cB]);
            mma_fp4(au0, a, sw3[cA][t], sw3[cA][t + 4], sa, ss3[cA]);
            mma_fp4(au1, a, sw3[cB][t], sw3[cB][t + 4], sa, ss3[cB]);
        }
        __syncthreads();
    }
    const float sc1 = g1[it.e], sc3 = g3[it.e];
    auto store_row = [&](int r_local, int tok, int pair, int h_idx) {
        const float rs = xrs[tok], w_route = rw[pair];
        const float s_g = rs * sc1, s_u = rs * sc3;
        __nv_bfloat16* dst = h + (int64_t) (it.off + r_local) * I_MOE + j0 + 2 * t;
        float g0a = ag0[2 * h_idx] * s_g, g0b = ag0[2 * h_idx + 1] * s_g;
        float u0a = au0[2 * h_idx] * s_u, u0b = au0[2 * h_idx + 1] * s_u;
        __nv_bfloat162 o0 = __floats2bfloat162_rn((g0a / (1.0f + __expf(-g0a))) * u0a * w_route,
                                                 (g0b / (1.0f + __expf(-g0b))) * u0b * w_route);
        *reinterpret_cast<uint32_t*>(dst) = *reinterpret_cast<uint32_t*>(&o0);
        float g1a = ag1[2 * h_idx] * s_g, g1b = ag1[2 * h_idx + 1] * s_g;
        float u1a = au1[2 * h_idx] * s_u, u1b = au1[2 * h_idx + 1] * s_u;
        __nv_bfloat162 o1 = __floats2bfloat162_rn((g1a / (1.0f + __expf(-g1a))) * u1a * w_route,
                                                 (g1b / (1.0f + __expf(-g1b))) * u1b * w_route);
        *reinterpret_cast<uint32_t*>(dst + 8) = *reinterpret_cast<uint32_t*>(&o1);
    };
    if (v0) store_row(mr0, tok0, p0, 0);
    if (v1) store_row(mr1, tok1, p1, 1);
}

// Prefill MoE down on the sm_121a block-scaled FP4 MMA (mxf4nvf4.block_scale.scale_vec::4X.m16n8k64).
// GR = 64 rows per item; 256 threads = 4 M-warps x 2 N-warps covering 64 rows x 64 cols (4 n8 tiles per warp).
// Writes each pair's row to pout [P, H] BF16 (sorted pair order) and moe_combine_kernel adds a token's 8 rows in slot
// order, like decode, so the sum order (and greedy prefill) does not depend on block scheduling as float atomics into
// out would. BF16 rows are far below the NVFP4 error of h; FP32 rows measured 3% slower prefill. Grid (H/64 = 32, Gmax).
__global__ __launch_bounds__(256) void moe_down_tc_kernel(
    const uint8_t* __restrict__ hc, const uint8_t* __restrict__ hs, const float* __restrict__ hrs,
    const uint8_t* __restrict__ w2, const uint8_t* __restrict__ s2, const float* __restrict__ g2,
    const int* __restrict__ G, const Item* __restrict__ items, __nv_bfloat16* __restrict__ pout)
{
    if ((int) blockIdx.y >= *G) return;
    __shared__ uint32_t sw2[64][8];
    __shared__ uint32_t ss2[64];
    const Item it = items[blockIdx.y];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int wm = warp & 3, wn = warp >> 2;
    const int c0_blk = blockIdx.x * 64;
    const int c0_col = c0_blk + wn * 32;
    // A fragment rows mr0 / mr1 (fragment rows g / g+8) = pair rows r0 / r1 of hc/hs/hrs/pout. Invalid rows use
    // row 0 as a harmless stand-in address and are never loaded. Scale row: even t -> mr0, odd t -> mr1.
    const int mr0 = wm * 16 + g, mr1 = mr0 + 8;
    const bool v0 = mr0 < it.n, v1 = mr1 < it.n;
    const int r0 = it.off + mr0, r1 = it.off + mr1;
    const uint8_t* hc0 = hc + (int64_t) (v0 ? r0 : 0) * (I_MOE / 2) + 4 * t;
    const uint8_t* hc1 = hc + (int64_t) (v1 ? r1 : 0) * (I_MOE / 2) + 4 * t;
    const bool vs = (t & 1) ? v1 : v0;
    const uint8_t* hsl = hs + (int64_t) (vs ? ((t & 1) ? r1 : r0) : 0) * (I_MOE / 16);

    const int ld_col0 = tid >> 3, ld_w = tid & 7;
    const int64_t ld_row0 = (int64_t) it.e * H + c0_blk + ld_col0;
    const int64_t ld_row1 = ld_row0 + 32;
    const uint8_t* w2_ld0 = w2 + ld_row0 * (I_MOE / 2) + ld_w * 4;
    const uint8_t* w2_ld1 = w2 + ld_row1 * (I_MOE / 2) + ld_w * 4;
    const uint8_t* s2_ld0 = s2 + ld_row0 * (I_MOE / 16);
    const uint8_t* s2_ld1 = s2 + ld_row1 * (I_MOE / 16);

    float acc[4][4] = {};
    for (int kg = 0; kg < I_MOE / 64; ++kg)
    {
        sw2[ld_col0][ld_w]      = __ldg(reinterpret_cast<const uint32_t*>(w2_ld0 + kg * 32));
        sw2[ld_col0 + 32][ld_w] = __ldg(reinterpret_cast<const uint32_t*>(w2_ld1 + kg * 32));
        if (ld_w == 0)
        {
            ss2[ld_col0]      = __ldg(reinterpret_cast<const uint32_t*>(s2_ld0 + kg * 4));
            ss2[ld_col0 + 32] = __ldg(reinterpret_cast<const uint32_t*>(s2_ld1 + kg * 4));
        }
        __syncthreads();
        if (wm * 16 < it.n)
        {
            uint32_t a[4] = {0u, 0u, 0u, 0u}, sa = 0u;
            if (v0)
            {
                a[0] = __ldg(reinterpret_cast<const uint32_t*>(hc0 + kg * 32));
                a[2] = __ldg(reinterpret_cast<const uint32_t*>(hc0 + kg * 32 + 16));
            }
            if (v1)
            {
                a[1] = __ldg(reinterpret_cast<const uint32_t*>(hc1 + kg * 32));
                a[3] = __ldg(reinterpret_cast<const uint32_t*>(hc1 + kg * 32 + 16));
            }
            if (vs) sa = __ldg(reinterpret_cast<const uint32_t*>(hsl + kg * 4));
            #pragma unroll
            for (int j = 0; j < 4; ++j)
            {
                int cc = wn * 32 + j * 8 + g;
                mma_fp4(acc[j], a, sw2[cc][t], sw2[cc][t + 4], sa, ss2[cc]);
            }
        }
        __syncthreads();
    }
    const float sc2 = g2[it.e];
    if (v0)
    {
        const float s0 = hrs[r0] * sc2;
        __nv_bfloat16* dst = pout + (int64_t) r0 * H + c0_col + 2 * t;
        #pragma unroll
        for (int j = 0; j < 4; ++j) *reinterpret_cast<__nv_bfloat162*>(dst + j * 8) = __floats2bfloat162_rn(acc[j][0] * s0, acc[j][1] * s0);
    }
    if (v1)
    {
        const float s1v = hrs[r1] * sc2;
        __nv_bfloat16* dst = pout + (int64_t) r1 * H + c0_col + 2 * t;
        #pragma unroll
        for (int j = 0; j < 4; ++j) *reinterpret_cast<__nv_bfloat162*>(dst + j * 8) = __floats2bfloat162_rn(acc[j][2] * s1v, acc[j][3] * s1v);
    }
}

// out[r] = add[r] + the token's 8 expert rows of pout in router slot order (fixed sum order; add may alias out).
template <typename PT>
__global__ void moe_combine_kernel(const PT* __restrict__ pout, const int* __restrict__ pairmap,
                                   const float* add, float* out, int R)
{
    int r = blockIdx.x, c = blockIdx.y * 256 + threadIdx.x;
    if (c >= H) return;
    float s = add ? add[(int64_t) r * H + c] : 0.f;
    const int* pm = pairmap + (int64_t) r * TOPK;
    #pragma unroll
    for (int k = 0; k < TOPK; ++k) s += to_f32(pout[(int64_t) pm[k] * H + c]);
    out[(int64_t) r * H + c] = s;
}

}  // namespace q4fp4

extern "C" {

int qwen4_quant_nvfp4_bf16(const void* w, int N, int K, float scale2, void* codes, void* scales, cudaStream_t st)
{
    int64_t nblk = (int64_t) N * (K / 16);
    q4fp4::quant_nvfp4_bf16_kernel<<<(unsigned) ((nblk + 255) / 256), 256, 0, st>>>(
        (const __nv_bfloat16*) w, N, K, scale2, (uint8_t*) codes, (uint8_t*) scales);
    return (int) cudaGetLastError();
}

int qwen4_quant_fp8_bf16(const void* w, int N, int K, void* q, void* row_scale, cudaStream_t st)
{
    q4fp4::quant_fp8_bf16_kernel<<<N, 256, 0, st>>>((const __nv_bfloat16*) w, N, K, (uint8_t*) q, (float*) row_scale);
    return (int) cudaGetLastError();
}

size_t qwen4_gemv_ws_bytes(int M, int N, int K)
{
    int sl = (N < 512 && K >= 2048) ? ((K / 512) > 8 ? 8 : (K / 512)) : 1;
    return sl > 1 ? (size_t) sl * M * N * 4 + 256 : 256;
}

int qwen4_nvfp4_gemv(const void* x, int M, const void* w, const void* s, float scale2, int K, int N, void* y, void* ws, cudaStream_t st)
{
    int r0 = 0;
    while (r0 < M)
    {
        int mm = (M - r0) > 8 ? 8 : (M - r0);
        const float* xr = (const float*) x + (int64_t) r0 * K;
        float* yr = (float*) y + (int64_t) r0 * N;
        if (K == 256)
        {
            dim3 g((N + 7) / 8);
            if (mm == 1) q4fp4::nvfp4_gemv_k256<1><<<g, 128, 0, st>>>(xr, mm, (const uint8_t*) w, (const uint8_t*) s, scale2, N, yr);
            else if (mm <= 2) q4fp4::nvfp4_gemv_k256<2><<<g, 128, 0, st>>>(xr, mm, (const uint8_t*) w, (const uint8_t*) s, scale2, N, yr);
            else if (mm <= 4) q4fp4::nvfp4_gemv_k256<4><<<g, 128, 0, st>>>(xr, mm, (const uint8_t*) w, (const uint8_t*) s, scale2, N, yr);
            else q4fp4::nvfp4_gemv_k256<8><<<g, 128, 0, st>>>(xr, mm, (const uint8_t*) w, (const uint8_t*) s, scale2, N, yr);
        }
        else if (N < 512 && K >= 2048 && ws)
        {
            int sl = (K / 512) > 8 ? 8 : (K / 512);
            while (sl > 1 && (K % (sl * 512)) != 0) sl >>= 1;
            if (mm == 1) q4fp4::nvfp4_gemv_splitk<1><<<dim3((N + 3) / 4, sl), 128, 0, st>>>(xr, mm, (const uint8_t*) w, (const uint8_t*) s, scale2, K, N, sl, (float*) ws);
            else if (mm <= 2) q4fp4::nvfp4_gemv_splitk<2><<<dim3((N + 7) / 8, sl), 128, 0, st>>>(xr, mm, (const uint8_t*) w, (const uint8_t*) s, scale2, K, N, sl, (float*) ws);
            else if (mm <= 4) q4fp4::nvfp4_gemv_splitk<4><<<dim3((N + 7) / 8, sl), 128, 0, st>>>(xr, mm, (const uint8_t*) w, (const uint8_t*) s, scale2, K, N, sl, (float*) ws);
            else q4fp4::nvfp4_gemv_splitk<8><<<dim3((N + 7) / 8, sl), 128, 0, st>>>(xr, mm, (const uint8_t*) w, (const uint8_t*) s, scale2, K, N, sl, (float*) ws);
            q4fp4::splitk_reduce_kernel<<<(mm * N + 255) / 256, 256, 0, st>>>((const float*) ws, sl, mm, N, yr);
        }
        else
        {
            if (mm == 1) q4fp4::nvfp4_gemv_k512<1><<<dim3((N + 3) / 4), 128, 0, st>>>(xr, mm, (const uint8_t*) w, (const uint8_t*) s, scale2, K, N, yr);
            else if (mm <= 2) q4fp4::nvfp4_gemv_k512<2><<<dim3((N + 7) / 8), 128, 0, st>>>(xr, mm, (const uint8_t*) w, (const uint8_t*) s, scale2, K, N, yr);
            else if (mm <= 4) q4fp4::nvfp4_gemv_k512<4><<<dim3((N + 7) / 8), 128, 0, st>>>(xr, mm, (const uint8_t*) w, (const uint8_t*) s, scale2, K, N, yr);
            else q4fp4::nvfp4_gemv_k512<8><<<dim3((N + 7) / 8), 128, 0, st>>>(xr, mm, (const uint8_t*) w, (const uint8_t*) s, scale2, K, N, yr);
        }
        r0 += mm;
    }
    return (int) cudaGetLastError();
}

int qwen4_fp8_gemv(const void* x, int M, const void* q, const void* row_scale, int K, int N, void* y, void* ws, cudaStream_t st)
{
    int r0 = 0;
    while (r0 < M)
    {
        int mm = (M - r0) > 8 ? 8 : (M - r0);
        const float* xr = (const float*) x + (int64_t) r0 * K;
        float* yr = (float*) y + (int64_t) r0 * N;
        if (K == 256)
        {
            dim3 g((N + 7) / 8);
            if (mm == 1) q4fp4::fp8_gemv_k256<1><<<g, 128, 0, st>>>(xr, mm, (const uint8_t*) q, (const float*) row_scale, N, yr);
            else if (mm <= 2) q4fp4::fp8_gemv_k256<2><<<g, 128, 0, st>>>(xr, mm, (const uint8_t*) q, (const float*) row_scale, N, yr);
            else if (mm <= 4) q4fp4::fp8_gemv_k256<4><<<g, 128, 0, st>>>(xr, mm, (const uint8_t*) q, (const float*) row_scale, N, yr);
            else q4fp4::fp8_gemv_k256<8><<<g, 128, 0, st>>>(xr, mm, (const uint8_t*) q, (const float*) row_scale, N, yr);
        }
        else if (N < 512 && K >= 2048 && ws)
        {
            int sl = (K / 512) > 8 ? 8 : (K / 512);
            while (sl > 1 && (K % (sl * 512)) != 0) sl >>= 1;
            dim3 g((N + 3) / 4, sl);
            if (mm == 1) q4fp4::fp8_gemv_splitk<1><<<g, 128, 0, st>>>(xr, mm, (const uint8_t*) q, (const float*) row_scale, K, N, sl, (float*) ws);
            else if (mm <= 2) q4fp4::fp8_gemv_splitk<2><<<g, 128, 0, st>>>(xr, mm, (const uint8_t*) q, (const float*) row_scale, K, N, sl, (float*) ws);
            else if (mm <= 4) q4fp4::fp8_gemv_splitk<4><<<g, 128, 0, st>>>(xr, mm, (const uint8_t*) q, (const float*) row_scale, K, N, sl, (float*) ws);
            else q4fp4::fp8_gemv_splitk<8><<<g, 128, 0, st>>>(xr, mm, (const uint8_t*) q, (const float*) row_scale, K, N, sl, (float*) ws);
            q4fp4::splitk_reduce_kernel<<<(mm * N + 255) / 256, 256, 0, st>>>((const float*) ws, sl, mm, N, yr);
        }
        else
        {
            if (mm == 1) q4fp4::fp8_gemv_k512<1><<<dim3((N + 3) / 4), 128, 0, st>>>(xr, mm, (const uint8_t*) q, (const float*) row_scale, K, N, yr);
            else if (mm <= 2) q4fp4::fp8_gemv_k512<2><<<dim3((N + 7) / 8), 128, 0, st>>>(xr, mm, (const uint8_t*) q, (const float*) row_scale, K, N, yr);
            else if (mm <= 4) q4fp4::fp8_gemv_k512<4><<<dim3((N + 7) / 8), 128, 0, st>>>(xr, mm, (const uint8_t*) q, (const float*) row_scale, K, N, yr);
            else q4fp4::fp8_gemv_k512<8><<<dim3((N + 7) / 8), 128, 0, st>>>(xr, mm, (const uint8_t*) q, (const float*) row_scale, K, N, yr);
        }
        r0 += mm;
    }
    return (int) cudaGetLastError();
}

int qwen4_bf16_gemv(const void* x, int M, const void* w, int K, int N, void* y, cudaStream_t st)
{
    int r0 = 0;
    while (r0 < M)
    {
        int mm = (M - r0) > 8 ? 8 : (M - r0);
        const float* xr = (const float*) x + (int64_t) r0 * K;
        float* yr = (float*) y + (int64_t) r0 * N;
        dim3 g((N + 3) / 4);
        if (mm == 1) q4fp4::bf16_gemv_k256<1><<<g, 128, 0, st>>>(xr, mm, (const __nv_bfloat16*) w, K, N, yr);
        else if (mm <= 2) q4fp4::bf16_gemv_k256<2><<<g, 128, 0, st>>>(xr, mm, (const __nv_bfloat16*) w, K, N, yr);
        else if (mm <= 4) q4fp4::bf16_gemv_k256<4><<<g, 128, 0, st>>>(xr, mm, (const __nv_bfloat16*) w, K, N, yr);
        else q4fp4::bf16_gemv_k256<8><<<g, 128, 0, st>>>(xr, mm, (const __nv_bfloat16*) w, K, N, yr);
        r0 += mm;
    }
    return (int) cudaGetLastError();
}

int qwen4_moe_route(const void* logits, int64_t ld, int R, void* idx, void* w, cudaStream_t st)
{
    int blocks = (R * 32 + 255) / 256;
    q4fp4::moe_route_kernel<float><<<blocks, 256, 0, st>>>((const float*) logits, ld, R, (int64_t*) idx, (float*) w);
    return (int) cudaGetLastError();
}

int qwen4_moe_route_bf16(const void* logits, int64_t ld, int R, void* idx, void* w, cudaStream_t st)
{
    int blocks = (R * 32 + 255) / 256;
    q4fp4::moe_route_kernel<__nv_bfloat16><<<blocks, 256, 0, st>>>((const __nv_bfloat16*) logits, ld, R, (int64_t*) idx, (float*) w);
    return (int) cudaGetLastError();
}

int qwen4_hc_down_nvfp4_mid2(const void* x, int M, const void* w, const void* s, float scale2, int K, int N,
                             void* t_out, void* post_out, int inject, void* ws, cudaStream_t st)
{
    int r0 = 0;
    int sl = (K / 512) > 8 ? 8 : (K / 512);
    while (sl > 1 && (K % (sl * 512)) != 0) sl >>= 1;
    while (r0 < M)
    {
        int mm = (M - r0) > 8 ? 8 : (M - r0);
        const float* xr = (const float*) x + (int64_t) r0 * K;
        float* tr = (float*) t_out + (int64_t) r0 * 256;
        float* pr = post_out ? ((float*) post_out + (int64_t) r0 * 4) : nullptr;
        if (mm == 1) q4fp4::nvfp4_gemv_splitk<1><<<dim3((N + 3) / 4, sl), 128, 0, st>>>(xr, mm, (const uint8_t*) w, (const uint8_t*) s, scale2, K, N, sl, (float*) ws);
        else if (mm <= 2) q4fp4::nvfp4_gemv_splitk<2><<<dim3((N + 7) / 8, sl), 128, 0, st>>>(xr, mm, (const uint8_t*) w, (const uint8_t*) s, scale2, K, N, sl, (float*) ws);
        else if (mm <= 4) q4fp4::nvfp4_gemv_splitk<4><<<dim3((N + 7) / 8, sl), 128, 0, st>>>(xr, mm, (const uint8_t*) w, (const uint8_t*) s, scale2, K, N, sl, (float*) ws);
        else q4fp4::nvfp4_gemv_splitk<8><<<dim3((N + 7) / 8, sl), 128, 0, st>>>(xr, mm, (const uint8_t*) w, (const uint8_t*) s, scale2, K, N, sl, (float*) ws);
        q4fp4::splitk_reduce_hc_mid2_kernel<<<(mm * N + 255) / 256, 256, 0, st>>>((const float*) ws, sl, mm, N, tr, pr, inject);
        r0 += mm;
    }
    return (int) cudaGetLastError();
}

int qwen4_hc_upmix_nvfp4(const void* t, int M, const void* w, const void* s, float scale2, const void* n_in, void* mixed, cudaStream_t st)
{
    int r0 = 0;
    dim3 g((q4fp4::H + 7) / 8);
    while (r0 < M)
    {
        int mm = (M - r0) > 8 ? 8 : (M - r0);
        const float* tr = (const float*) t + (int64_t) r0 * 256;
        const float* nr = (const float*) n_in + (int64_t) r0 * (4 * q4fp4::H);
        float* mr = (float*) mixed + (int64_t) r0 * q4fp4::H;
        if (mm == 1) q4fp4::hc_upmix_nvfp4_kernel<1><<<g, 128, 0, st>>>(tr, mm, (const uint8_t*) w, (const uint8_t*) s, scale2, nr, mr);
        else if (mm <= 2) q4fp4::hc_upmix_nvfp4_kernel<2><<<g, 128, 0, st>>>(tr, mm, (const uint8_t*) w, (const uint8_t*) s, scale2, nr, mr);
        else if (mm <= 4) q4fp4::hc_upmix_nvfp4_kernel<4><<<g, 128, 0, st>>>(tr, mm, (const uint8_t*) w, (const uint8_t*) s, scale2, nr, mr);
        else q4fp4::hc_upmix_nvfp4_kernel<8><<<g, 128, 0, st>>>(tr, mm, (const uint8_t*) w, (const uint8_t*) s, scale2, nr, mr);
        r0 += mm;
    }
    return (int) cudaGetLastError();
}

int qwen4_hc_down_fp8_mid2(const void* x, int M, const void* q, const void* row_scale, int N,
                           void* t_out, void* post_out, int inject, cudaStream_t st)
{
    constexpr int G = 4;
    dim3 g((N + G - 1) / G);
    for (int r0 = 0; r0 < M; r0 += 8)
    {
        int mm = (M - r0) > 8 ? 8 : (M - r0);
        const float* xr = (const float*) x + (int64_t) r0 * 8192;
        float* tr = (float*) t_out + (int64_t) r0 * 256;
        float* pr = post_out ? ((float*) post_out + (int64_t) r0 * 4) : nullptr;
        const uint8_t* qq = (const uint8_t*) q;
        const float* rs = (const float*) row_scale;
        if (mm == 1) q4fp4::hc_down_fp8_mid2_kernel<1, G><<<g, 256, 0, st>>>(xr, mm, qq, rs, N, tr, pr, inject);
        else if (mm <= 2) q4fp4::hc_down_fp8_mid2_kernel<2, G><<<g, 256, 0, st>>>(xr, mm, qq, rs, N, tr, pr, inject);
        else if (mm <= 4) q4fp4::hc_down_fp8_mid2_kernel<4, G><<<g, 256, 0, st>>>(xr, mm, qq, rs, N, tr, pr, inject);
        else q4fp4::hc_down_fp8_mid2_kernel<8, G><<<g, 256, 0, st>>>(xr, mm, qq, rs, N, tr, pr, inject);
    }
    return (int) cudaGetLastError();
}

int qwen4_hc_upmix_fp8(const void* t, int M, const void* q, const void* row_scale, const void* n_in, void* mixed, cudaStream_t st)
{
    dim3 g(q4fp4::H / 8);
    for (int r0 = 0; r0 < M; r0 += 8)
    {
        int mm = (M - r0) > 8 ? 8 : (M - r0);
        const float* tr = (const float*) t + (int64_t) r0 * 256;
        const float* nr = (const float*) n_in + (int64_t) r0 * (4 * q4fp4::H);
        float* mr = (float*) mixed + (int64_t) r0 * q4fp4::H;
        const uint8_t* qq = (const uint8_t*) q;
        const float* rs = (const float*) row_scale;
        if (mm == 1) q4fp4::hc_upmix_fp8_kernel<1><<<g, 128, 0, st>>>(tr, mm, qq, rs, nr, mr);
        else if (mm <= 2) q4fp4::hc_upmix_fp8_kernel<2><<<g, 128, 0, st>>>(tr, mm, qq, rs, nr, mr);
        else if (mm <= 4) q4fp4::hc_upmix_fp8_kernel<4><<<g, 128, 0, st>>>(tr, mm, qq, rs, nr, mr);
        else q4fp4::hc_upmix_fp8_kernel<8><<<g, 128, 0, st>>>(tr, mm, qq, rs, nr, mr);
    }
    return (int) cudaGetLastError();
}

int qwen4_moe_silu_mul(const void* g, const void* u, void* h, int64_t n, cudaStream_t st)
{
    q4fp4::silu_mul_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, st>>>((const float*) g, (const float*) u, (float*) h, n);
    return (int) cudaGetLastError();
}

int qwen4_moe_silu_mul_packed(const void* gu, void* h, int R, int I, cudaStream_t st)
{
    int64_t n = (int64_t) R * I;
    q4fp4::silu_mul_packed_kernel<float, float><<<(unsigned) ((n + 255) / 256), 256, 0, st>>>((const float*) gu, (float*) h, R, I);
    return (int) cudaGetLastError();
}

int qwen4_moe_silu_mul_packed_bf16(const void* gu, void* h, int R, int I, cudaStream_t st)
{
    int64_t n = (int64_t) R * I;
    q4fp4::silu_mul_packed_kernel<__nv_bfloat16, __nv_bfloat16><<<(unsigned) ((n + 255) / 256), 256, 0, st>>>(
        (const __nv_bfloat16*) gu, (__nv_bfloat16*) h, R, I);
    return (int) cudaGetLastError();
}

int qwen4_moe_gate_scale(const void* gl, int64_t ldg, int col, const void* d, void* out, int R, int N, cudaStream_t st)
{
    int64_t n = (int64_t) R * N;
    q4fp4::gate_scale_kernel<float><<<(unsigned) ((n + 255) / 256), 256, 0, st>>>((const float*) gl, ldg, col, (const float*) d, (float*) out, R, N);
    return (int) cudaGetLastError();
}

int qwen4_moe_gate_scale_bf16(const void* gl, int64_t ldg, int col, const void* d, void* out, int R, int N, cudaStream_t st)
{
    int64_t n = (int64_t) R * N;
    q4fp4::gate_scale_kernel<__nv_bfloat16><<<(unsigned) ((n + 255) / 256), 256, 0, st>>>(
        (const __nv_bfloat16*) gl, ldg, col, (const __nv_bfloat16*) d, (float*) out, R, N);
    return (int) cudaGetLastError();
}

static size_t align256(size_t n) { return (n + 255) & ~(size_t) 255; }

int qwen4_moe_use_tc(int R)
{
    const char* tc_off = getenv("QWEN4_MOE_TC");
    return (R > 32) && !(tc_off && tc_off[0] == '0') ? 1 : 0;
}

size_t qwen4_moe_ws_bytes(int R)
{
    const int P = R * q4fp4::TOPK;
    const bool use_tc = qwen4_moe_use_tc(R) != 0;
    const int gmax = use_tc ? (P / 64 + q4fp4::E_MAX) : (P + q4fp4::E_MAX);
    size_t sz = 0;
    sz += align256(sizeof(int));                              // G
    sz += align256((size_t) gmax * sizeof(q4fp4::Item));      // items
    sz += align256((size_t) P * sizeof(int));                 // prow
    sz += align256((size_t) P * sizeof(int));                 // pairmap
    sz += align256((size_t) P * q4fp4::H * (use_tc ? 2 : 4)); // pout [P, 2048] (BF16 TC / F32 decode)
    if (use_tc)
    {
        sz += align256((size_t) P * q4fp4::I_MOE * sizeof(__nv_bfloat16)); // h BF16 [P, 512]
        sz += align256((size_t) R * (q4fp4::H / 2));          // xc
        sz += align256((size_t) R * (q4fp4::H / 16));         // xs
        sz += align256((size_t) R * sizeof(float));           // xrs
        sz += align256((size_t) P * (q4fp4::I_MOE / 2));      // hc
        sz += align256((size_t) P * (q4fp4::I_MOE / 16));     // hs
        sz += align256((size_t) P * sizeof(float));           // hrs
    }
    else sz += align256((size_t) P * q4fp4::I_MOE * sizeof(float)); // h F32 [P, 512]
    return sz + 256;
}

}  // extern "C"

// Prefill (TC) MoE body shared by the FP32 and BF16 entry points; ws laid out as in qwen4_moe_ws_bytes after pout.
template <typename InT>
static void moe_experts_tc(const InT* x, int R, const int64_t* idx, const float* rw,
                           const void* w1, const void* s1, const void* g1, const void* w3, const void* s3, const void* g3,
                           const void* w2, const void* s2, const void* g2, const float* add, float* out,
                           int* G, q4fp4::Item* items, int* prow, int* pairmap, __nv_bfloat16* pout, uint8_t* p, cudaStream_t st)
{
    const int P = R * q4fp4::TOPK, gmax = P / 64 + q4fp4::E_MAX;
    __nv_bfloat16* h = (__nv_bfloat16*) p; p += align256((size_t) P * q4fp4::I_MOE * sizeof(__nv_bfloat16));
    uint8_t* xc = p; p += align256((size_t) R * (q4fp4::H / 2));
    uint8_t* xs = p; p += align256((size_t) R * (q4fp4::H / 16));
    float* xrs = (float*) p; p += align256((size_t) R * sizeof(float));
    uint8_t* hc = p; p += align256((size_t) P * (q4fp4::I_MOE / 2));
    uint8_t* hs = p; p += align256((size_t) P * (q4fp4::I_MOE / 16));
    float* hrs = (float*) p;
    q4fp4::moe_group_kernel<<<1, 256, 0, st>>>(idx, P, 64, G, items, pairmap, prow);
    q4fp4::act_quant_nvfp4_k2048_kernel<InT><<<R, 128, 0, st>>>(x, R, xc, xs, xrs);
    q4fp4::moe_up_tc_kernel<<<dim3(q4fp4::I_MOE / 32, gmax), 256, 0, st>>>(
        xc, xs, xrs, (const uint8_t*) w1, (const uint8_t*) s1, (const float*) g1,
        (const uint8_t*) w3, (const uint8_t*) s3, (const float*) g3, rw, G, items, prow, h);
    q4fp4::act_quant_nvfp4_k512_kernel<__nv_bfloat16><<<(P + 7) / 8, 256, 0, st>>>(h, P, hc, hs, hrs);
    q4fp4::moe_down_tc_kernel<<<dim3(q4fp4::H / 64, gmax), 256, 0, st>>>(
        hc, hs, hrs, (const uint8_t*) w2, (const uint8_t*) s2, (const float*) g2, G, items, pout);
    q4fp4::moe_combine_kernel<<<dim3(R, q4fp4::H / 256), 256, 0, st>>>((const __nv_bfloat16*) pout, pairmap, add, out, R);
}

extern "C" {

int qwen4_moe_experts_nvfp4(const void* x, int R, const void* idx, const void* rw,
                            const void* w1, const void* s1, const void* g1,
                            const void* w3, const void* s3, const void* g3,
                            const void* w2, const void* s2, const void* g2,
                            const void* add, void* out, void* ws, cudaStream_t st)
{
    const int P = R * q4fp4::TOPK;
    const bool use_tc = qwen4_moe_use_tc(R) != 0;
    const int gmax = use_tc ? (P / 64 + q4fp4::E_MAX) : (R <= 64 ? P : (P / 16 + q4fp4::E_MAX));
    uint8_t* p = (uint8_t*) ws;
    int* G = (int*) p; p += align256(sizeof(int));
    q4fp4::Item* items = (q4fp4::Item*) p; p += align256((size_t) (use_tc ? (P / 64 + q4fp4::E_MAX) : (P + q4fp4::E_MAX)) * sizeof(q4fp4::Item));
    int* prow = (int*) p; p += align256((size_t) P * sizeof(int));
    int* pairmap = (int*) p; p += align256((size_t) P * sizeof(int));
    void* pout = p; p += align256((size_t) P * q4fp4::H * (use_tc ? 2 : 4));
    if (use_tc)
    {
        moe_experts_tc((const float*) x, R, (const int64_t*) idx, (const float*) rw, w1, s1, g1, w3, s3, g3, w2, s2, g2,
                       (const float*) add, (float*) out, G, items, prow, pairmap, (__nv_bfloat16*) pout, p, st);
        return (int) cudaGetLastError();
    }
    float* h = (float*) p;
    q4fp4::moe_group_kernel<<<1, 256, 0, st>>>((const int64_t*) idx, P, 16, G, items, pairmap, prow);
    q4fp4::moe_up_decode_kernel<<<dim3(q4fp4::I_MOE / 4, gmax), 128, 0, st>>>(
        (const float*) x, (const uint8_t*) w1, (const uint8_t*) s1, (const float*) g1,
        (const uint8_t*) w3, (const uint8_t*) s3, (const float*) g3,
        (const float*) rw, G, items, prow, h);
    q4fp4::moe_down_decode_kernel<<<dim3(q4fp4::H / 8, gmax), 128, 0, st>>>(
        h, (const uint8_t*) w2, (const uint8_t*) s2, (const float*) g2, G, items, (float*) pout);
    q4fp4::moe_combine_kernel<<<dim3(R, q4fp4::H / 256), 256, 0, st>>>((const float*) pout, pairmap, (const float*) add, (float*) out, R);
    return (int) cudaGetLastError();
}

int qwen4_moe_experts_nvfp4_bf16(const void* x_bf16, int R, const void* idx, const void* rw,
                                 const void* w1, const void* s1, const void* g1,
                                 const void* w3, const void* s3, const void* g3,
                                 const void* w2, const void* s2, const void* g2,
                                 const void* add, void* out, void* ws, cudaStream_t st)
{
    if (!qwen4_moe_use_tc(R)) return -1;
    const int P = R * q4fp4::TOPK;
    uint8_t* p = (uint8_t*) ws;
    int* G = (int*) p; p += align256(sizeof(int));
    q4fp4::Item* items = (q4fp4::Item*) p; p += align256((size_t) (P / 64 + q4fp4::E_MAX) * sizeof(q4fp4::Item));
    int* prow = (int*) p; p += align256((size_t) P * sizeof(int));
    int* pairmap = (int*) p; p += align256((size_t) P * sizeof(int));
    __nv_bfloat16* pout = (__nv_bfloat16*) p; p += align256((size_t) P * q4fp4::H * sizeof(__nv_bfloat16));
    moe_experts_tc((const __nv_bfloat16*) x_bf16, R, (const int64_t*) idx, (const float*) rw, w1, s1, g1, w3, s3, g3, w2, s2, g2,
                   (const float*) add, (float*) out, G, items, prow, pairmap, pout, p, st);
    return (int) cudaGetLastError();
}

}
