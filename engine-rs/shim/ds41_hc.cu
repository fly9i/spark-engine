// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// DeepSeek-V4.1-Flash manifold-constrained hyper-connections (hc_mult 4), fused (docs/07 D4). Semantics of the v0 ops
// (model.rs hc_mixes / hc_pre / hc_post, ops.rs hc_split_sinkhorn), FP32 throughout; only summation orders differ.
//
// ds41_hc_mix: h [T, 4, D] BF16, fn [24, 4D] FP32, scale [3], base [24] ->
//   m = (h_flat . fn^T) * rsqrt(mean(h_flat^2) + eps_norm);  pre = sigmoid(m[0:4] s0 + b) + eps;
//   post = 2 sigmoid(m[4:8] s1 + b);  comb = sinkhorn(softmax_k(m[8:24] s2 + b) + eps)   (comb[j][k], row j)
//   Partial kernel: CTA of 256 threads per TOK tokens and one of S slices of K (fn rows read once per CTA; S > 1 for
//   few tokens), block reduction -> part[s][t][25]; finalize: one thread per token sums the slices in order and runs
//   the 4x4 Sinkhorn (column normalization first, `iters` alternating steps as hc_split_sinkhorn).
// Shared with GLM (mhc.cu): gates, row softmax and Sinkhorn (mhc_common.cuh). Not shared: the partial sums / pre / post
// kernels (GLM keeps the residual streams in FP32 with its own bitwise-qualified fused variants: TP allreduce consumer,
// SPX rotation, packed lanes, Half rounding; here the streams are BF16, so one kernel would change one side's order).
// ds41_hc_pre: out [T, D] BF16 = sum_j pre[t][j] h[t][j]    (j ascending, FP32)
// ds41_hc_post: y [T, 4, D] BF16, y[t][k] = post[t][k] x[t] + sum_j comb[t][j][k] res[t][j]
#include "ds41_pdl.cuh"
#include "mhc_common.cuh"
#include "ds41_hc_columns.cuh"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <type_traits>

namespace {
constexpr int HC = 4, MIX = 24, THREADS = 256;

template <int TOK, int TH = THREADS>
__global__ __launch_bounds__(TH) void hc_part_kernel(const __nv_bfloat16* __restrict__ h, const float* __restrict__ fn,
    float* __restrict__ part, int T, int D) {
  pdl_entry();
  const int K = HC * D, S = gridDim.y, ks = K / S, kb = blockIdx.y * ks;
  const int t0 = blockIdx.x * TOK;
  float acc[TOK][MIX + 1];
#pragma unroll
  for (int a = 0; a < TOK; ++a)
#pragma unroll
    for (int b = 0; b <= MIX; ++b) acc[a][b] = 0.f;
  for (int k = kb + threadIdx.x * 2; k < kb + ks; k += TH * 2) {
    float2 xv[TOK];
#pragma unroll
    for (int a = 0; a < TOK; ++a) {
      const int t = t0 + a;
      xv[a] = t < T ? __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(h + (long long)t * K + k)) : make_float2(0.f, 0.f);
      acc[a][MIX] += xv[a].x * xv[a].x + xv[a].y * xv[a].y;
    }
#pragma unroll
    for (int b = 0; b < MIX; ++b) {
      const float2 f = *reinterpret_cast<const float2*>(fn + (long long)b * K + k);
#pragma unroll
      for (int a = 0; a < TOK; ++a) acc[a][b] += xv[a].x * f.x + xv[a].y * f.y;
    }
  }
  // block reduction: warp shuffle, then across the 8 warps
  __shared__ float red[TH / 32][TOK][MIX + 1];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
  for (int a = 0; a < TOK; ++a)
#pragma unroll
    for (int b = 0; b <= MIX; ++b) {
      float v = acc[a][b];
      for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      if (lane == 0) red[warp][a][b] = v;
    }
  __syncthreads();
  for (int i = threadIdx.x; i < TOK * (MIX + 1); i += TH) {
    const int a = i / (MIX + 1), b = i % (MIX + 1), t = t0 + a;
    if (t >= T) continue;
    float v = 0.f;
    for (int w = 0; w < TH / 32; ++w) v += red[w][a][b];
    part[((long long)blockIdx.y * T + t) * (MIX + 1) + b] = v;
  }
}

// Many tokens (prefill): a tiled GEMM over K. CTA = 32 tokens x the 25 outputs (24 mixes + the square sum), K in
// chunks of 128 through shared memory (x BF16 32 x 128, fn FP32 24 x 128); 256 threads, each up to 4 (token, output)
// pairs (800 pairs per CTA). Writes part[0][t][25] (S = 1).
constexpr int TT = 32, TK = 128;
__global__ __launch_bounds__(256) void hc_part_tiled(const __nv_bfloat16* __restrict__ h, const float* __restrict__ fn,
                                                    float* __restrict__ part, int T, int D) {
  __shared__ float xs[TT][TK + 1];
  __shared__ float fs[MIX][TK + 1];
  const int K = HC * D, t0 = blockIdx.x * TT, tid = threadIdx.x;
  constexpr int PAIRS = TT * (MIX + 1);
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  int pt[4], po[4];
  for (int j = 0; j < 4; ++j) { const int p = tid + 256 * j; pt[j] = p < PAIRS ? p / (MIX + 1) : -1; po[j] = p < PAIRS ? p % (MIX + 1) : 0; }
  for (int k0 = 0; k0 < K; k0 += TK) {
    for (int i = tid; i < TT * TK / 2; i += 256) {
      const int r = i / (TK / 2), c = (i % (TK / 2)) * 2, t = t0 + r;
      const float2 v = t < T ? __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(h + (long long)t * K + k0 + c)) : make_float2(0.f, 0.f);
      xs[r][c] = v.x; xs[r][c + 1] = v.y;
    }
    for (int i = tid; i < MIX * TK; i += 256) { const int r = i / TK, c = i % TK; fs[r][c] = fn[(long long)r * K + k0 + c]; }
    __syncthreads();
    for (int j = 0; j < 4; ++j) {
      if (pt[j] < 0) continue;
      const float* xr = xs[pt[j]];
      float a = acc[j];
      if (po[j] == MIX) { for (int c = 0; c < TK; ++c) a += xr[c] * xr[c]; }
      else { const float* fr = fs[po[j]]; for (int c = 0; c < TK; ++c) a += xr[c] * fr[c]; }
      acc[j] = a;
    }
    __syncthreads();
  }
  for (int j = 0; j < 4; ++j)
    if (pt[j] >= 0 && t0 + pt[j] < T) part[(long long)(t0 + pt[j]) * (MIX + 1) + po[j]] = acc[j];
}

// Many tokens (prefill), register-blocked: CTA = 64 tokens, 128 threads; thread (tg, mg) = tokens 4 tg .. 4 tg + 3 x
// mixes 3 mg .. 3 mg + 2 (12 accumulators; mg 0 also the 4 square sums). K in stages of 64 through shared memory, x
// stored K-major as FP32 (one float4 per thread per k). part[0][t][25] (S = 1). The FP32 sums run along K per
// accumulator (order differs from the generic kernel's lane/warp tree; same values up to rounding).
constexpr int RT = 64, RK = 64;
__global__ __launch_bounds__(128) void hc_part_reg(const __nv_bfloat16* __restrict__ h, const float* __restrict__ fn,
                                                  float* __restrict__ part, int T, int D) {
  pdl_entry();
  __shared__ __align__(16) float xs[RK][RT + 4];
  __shared__ float fs[RK][MIX + 1];
  const int K = HC * D, t0 = blockIdx.x * RT, tid = threadIdx.x, tg = tid >> 3, mg = tid & 7;
  // K stages of this CTA's slice (blockIdx.y of gridDim.y)
  const int nst = K / RK, st0 = blockIdx.y * nst / gridDim.y, st1 = (blockIdx.y + 1) * nst / gridDim.y;
  float acc[4][3], sq[4];
#pragma unroll
  for (int a = 0; a < 4; ++a) { sq[a] = 0.f; for (int b = 0; b < 3; ++b) acc[a][b] = 0.f; }
  for (int k0 = st0 * RK; k0 < st1 * RK; k0 += RK) {
    // x: 64 tokens x 64 k (BF16 pairs), transposed into xs[k][t]
#pragma unroll 4
    for (int i = tid; i < RT * RK / 2; i += 128) {
      const int r = i / (RK / 2), c = (i % (RK / 2)) * 2, t = t0 + r;
      const float2 v = t < T ? __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(h + (long long)t * K + k0 + c)) : make_float2(0.f, 0.f);
      xs[c][r] = v.x; xs[c + 1][r] = v.y;
    }
    for (int i = tid; i < MIX * RK; i += 128) { const int m = i / RK, c = i % RK; fs[c][m] = fn[(long long)m * K + k0 + c]; }
    __syncthreads();
#pragma unroll 8
    for (int c = 0; c < RK; ++c) {
      const float4 x = *reinterpret_cast<const float4*>(&xs[c][4 * tg]);
      const float f0 = fs[c][3 * mg], f1 = fs[c][3 * mg + 1], f2 = fs[c][3 * mg + 2];
      const float xv[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
      for (int a = 0; a < 4; ++a) {
        acc[a][0] = fmaf(xv[a], f0, acc[a][0]); acc[a][1] = fmaf(xv[a], f1, acc[a][1]); acc[a][2] = fmaf(xv[a], f2, acc[a][2]);
        if (mg == 0) sq[a] = fmaf(xv[a], xv[a], sq[a]);
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int a = 0; a < 4; ++a) {
    const int t = t0 + 4 * tg + a;
    if (t >= T) continue;
    float* pr = part + ((long long)blockIdx.y * T + t) * (MIX + 1);
    pr[3 * mg] = acc[a][0]; pr[3 * mg + 1] = acc[a][1]; pr[3 * mg + 2] = acc[a][2];
    if (mg == 0) pr[MIX] = sq[a];
  }
}

// hc_part_reg with the same FMA sequence per accumulator (3 mixes per thread, mg 0 also the square sums, the same K
// slices; fmaf along K in order: bitwise equal), latency hidden: more CTAs and threads (T = 683 gave hc_part_reg 66
// CTAs of 4 warps on 48 SMs), x kept as its BF16 rows and fn rows FP32 in shared memory, both loaded by cp.async
// R2S stages ahead (hc_part_reg loads, transposes with 8-way bank conflicts, then waits on every stage). The thread
// mapping (TPT tokens per thread) is free: each accumulator's FMA chain is the same.
constexpr int R2K = 64, R2S = 3;
__device__ __forceinline__ void hc_cp16(void* s, const void* g, bool ok) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"((unsigned)__cvta_generic_to_shared(s)), "l"(g), "r"(ok ? 16 : 0));
}
// TPT tokens per thread (thread = TPT tokens x 3 mixes): the CTA is (R2T / TPT) x 8 threads.
template <int R2T, int TPT>
__global__ __launch_bounds__(R2T / TPT * 8) void hc_part_reg2(const __nv_bfloat16* __restrict__ h, const float* __restrict__ fn,
                                                       float* __restrict__ part, int T, int D) {
  constexpr int NTH = R2T / TPT * 8, XP = R2K + 8, FP = R2K + 4;   // padded rows: x 144 bytes, fn 272 (the 8 mg lanes' rows 3 mg on distinct banks)
  pdl_entry();
  __shared__ __align__(16) __nv_bfloat16 xs[R2S][R2T][XP];
  __shared__ __align__(16) float fs[R2S][MIX][FP];
  const int K = HC * D, t0 = blockIdx.x * R2T, tid = threadIdx.x, tg = tid >> 3, mg = tid & 7;
  const int nst = K / R2K, st0 = blockIdx.y * nst / gridDim.y, st1 = (blockIdx.y + 1) * nst / gridDim.y, ns = st1 - st0;
  auto load = [&](int s, int k0) {
    for (int i = tid; i < R2T * R2K / 8; i += NTH) {        // x: 8 bf16 per 16-byte copy
      const int r = i / (R2K / 8), c = (i % (R2K / 8)) * 8, t = t0 + r;
      hc_cp16(&xs[s][r][c], h + (long long)(t < T ? t : 0) * K + k0 + c, t < T);
    }
    for (int i = tid; i < MIX * R2K / 4; i += NTH) {         // fn: 4 floats per copy
      const int m = i / (R2K / 4), c = (i % (R2K / 4)) * 4;
      hc_cp16(&fs[s][m][c], fn + (long long)m * K + k0 + c, true);
    }
  };
  float acc[TPT][3], sq[TPT];
#pragma unroll
  for (int a = 0; a < TPT; ++a) { sq[a] = 0.f; for (int b = 0; b < 3; ++b) acc[a][b] = 0.f; }
#pragma unroll
  for (int s = 0; s < R2S - 1; ++s) { if (s < ns) load(s, (st0 + s) * R2K); asm volatile("cp.async.commit_group;\n"); }
  for (int j = 0; j < ns; ++j) {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(R2S - 2) : "memory");
    __syncthreads();
    if (j + R2S - 1 < ns) load((j + R2S - 1) % R2S, (st0 + j + R2S - 1) * R2K);
    asm volatile("cp.async.commit_group;\n");
    const int s = j % R2S;
#pragma unroll 4
    for (int c = 0; c < R2K; c += 2) {
      float2 xv[TPT];
#pragma unroll
      for (int a = 0; a < TPT; ++a) xv[a] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xs[s][TPT * tg + a][c]));
      const float2 f0 = *reinterpret_cast<const float2*>(&fs[s][3 * mg][c]), f1 = *reinterpret_cast<const float2*>(&fs[s][3 * mg + 1][c]),
                   f2 = *reinterpret_cast<const float2*>(&fs[s][3 * mg + 2][c]);
#pragma unroll
      for (int a = 0; a < TPT; ++a) {
        acc[a][0] = fmaf(xv[a].x, f0.x, acc[a][0]); acc[a][1] = fmaf(xv[a].x, f1.x, acc[a][1]); acc[a][2] = fmaf(xv[a].x, f2.x, acc[a][2]);
        if (mg == 0) sq[a] = fmaf(xv[a].x, xv[a].x, sq[a]);
      }
#pragma unroll
      for (int a = 0; a < TPT; ++a) {
        acc[a][0] = fmaf(xv[a].y, f0.y, acc[a][0]); acc[a][1] = fmaf(xv[a].y, f1.y, acc[a][1]); acc[a][2] = fmaf(xv[a].y, f2.y, acc[a][2]);
        if (mg == 0) sq[a] = fmaf(xv[a].y, xv[a].y, sq[a]);
      }
    }
  }
  asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#pragma unroll
  for (int a = 0; a < TPT; ++a) {
    const int t = t0 + TPT * tg + a;
    if (t >= T) continue;
    float* pr = part + ((long long)blockIdx.y * T + t) * (MIX + 1);
    pr[3 * mg] = acc[a][0]; pr[3 * mg + 1] = acc[a][1]; pr[3 * mg + 2] = acc[a][2];
    if (mg == 0) pr[MIX] = sq[a];
  }
}


// Four rows share the same 128 weights. Use only for hc_narrow's
// decode shape. No changes to the prefill geometry or its reduction.
__global__ __launch_bounds__(64) void hc_column_kernel(
    const __nv_bfloat16* __restrict__ h, const float* __restrict__ fn,
    float* __restrict__ part, int T) {
  pdl_entry();
  ds41_columns::partial<4, 1>(h, fn, part, T, blockIdx.x * 4, blockIdx.y);
}

// hc_fn is FP32. It is not representable in TF32 for the 1214 weights.
// Finalize: component b < 25 of one token (summed over the S slices) sits in lane b of one warp; that warp computes
// pre (lanes 0-3), post (lanes 4-7) and the 4x4 Sinkhorn with one element per lane (lane & 15 = 4 j + k, row j;
// row / column sums by shuffles inside groups of 16): the alternating normalizations run in parallel.
// WIDE (few tokens, many slices): one CTA per token, warp b sums component b over the slices (fixed lane order and
// shuffle tree: deterministic); otherwise one warp per token, lane b sums component b over the slices in order.
template <bool WIDE, bool Columns = false>
__global__ void hc_fin_kernel(const float* __restrict__ part, int S, const float* __restrict__ scale, const float* __restrict__ base,
    float* __restrict__ pre, float* __restrict__ post, float* __restrict__ comb, int T, int D, float norm_eps, float eps, int iters) {
  pdl_entry();
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int t = WIDE ? blockIdx.x : blockIdx.x * (blockDim.x >> 5) + warp;
  const int K = HC * D;
  float val = 0.f;
  if constexpr (Columns) {
    // Coalesce the 25 partials per slice then transpose in shared
    // memory. Each lane sums its five slices in the original order.
    static_assert(WIDE && MIX + 1 == ds41_columns::terms);
    __shared__ float tmp[32][MIX + 1];
    __shared__ float ms[32];
    constexpr int slices = ds41_columns::slices;
#pragma unroll
    for (int i = warp; i < 32; i += 8) {
      if (lane <= MIX) {
        float v = 0.f;
#pragma unroll
        for (int r = i; r < slices; r += 32)
          v = __fadd_rn(v, part[(t * slices + r) * (MIX + 1) + lane]);
        tmp[i][lane] = v;
      }
    }
    __syncthreads();
#pragma unroll
    for (int b = warp; b <= MIX; b += 8) {
      float v = tmp[lane][b];
#pragma unroll
      for (int o = 16; o; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
      if (lane == 0) ms[b] = v;
    }
    __syncthreads();
    if (warp) return;
    val = lane <= MIX ? ms[lane] : 0.f;
  } else if (WIDE) {
    __shared__ float ms[32];
    if (warp <= MIX) {
      float v = 0.f;
      for (int s = lane; s < S; s += 32) v += part[((long long)s * T + t) * (MIX + 1) + warp];
      for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      if (lane == 0) ms[warp] = v;
    }
    __syncthreads();
    if (warp) return;
    val = lane <= MIX ? ms[lane] : 0.f;
  } else {
    if (t >= T) return;
    if (lane <= MIX) for (int s = 0; s < S; ++s) val += part[((long long)s * T + t) * (MIX + 1) + lane];
  }
  const float rs = rsqrtf(__shfl_sync(0xffffffffu, val, MIX) / K + norm_eps);
  if (lane < HC) pre[t * HC + lane] = mhc_sigmoid(val * rs * scale[0] + base[lane]) + eps;
  else if (lane < 2 * HC) post[t * HC + lane - HC] = 2.f * mhc_sigmoid(val * rs * scale[1] + base[lane]);
  const int e = lane & 15;
  const float c = __shfl_sync(0xffffffffu, val, 2 * HC + e) * rs * scale[2] + base[2 * HC + e];
  // softmax over k (row) + eps, then the Sinkhorn: `iters` iterations = 2 iters - 1 alternating steps, columns first
  // (shared with GLM: mhc_common.cuh)
  const float v = mhc_sinkhorn16(mhc_row_softmax16(c, eps), iters > 0 ? 2 * iters - 1 : 0, eps);
  if (lane < 16) comb[t * HC * HC + e] = v;
}

__global__ void hc_pre_kernel(const __nv_bfloat16* __restrict__ h, const float* __restrict__ pre, __nv_bfloat16* __restrict__ out, int T, int D) {
  pdl_entry();
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;   // pair index
  if (i >= (long long)T * D / 2) return;
  const int t = (int)(i / (D / 2)), d = (int)(i % (D / 2)) * 2;
  float2 s = make_float2(0.f, 0.f);
  for (int j = 0; j < HC; ++j) {
    const float p = pre[t * HC + j];
    const float2 v = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(h + ((long long)t * HC + j) * D + d));
    s.x += p * v.x; s.y += p * v.y;
  }
  *reinterpret_cast<__nv_bfloat162*>(out + (long long)t * D + d) = __floats2bfloat162_rn(s.x, s.y);
}

__global__ void hc_post_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ res, const float* __restrict__ post,
                               const float* __restrict__ comb, __nv_bfloat16* __restrict__ y, int T, int D) {
  pdl_entry();
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;   // pair index over [T, D/2]
  if (i >= (long long)T * D / 2) return;
  const int t = (int)(i / (D / 2)), d = (int)(i % (D / 2)) * 2;
  const float2 xv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(x + (long long)t * D + d));
  float2 r[HC];
  for (int j = 0; j < HC; ++j) r[j] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(res + ((long long)t * HC + j) * D + d));
  for (int k = 0; k < HC; ++k) {
    float2 b = make_float2(0.f, 0.f);
    for (int j = 0; j < HC; ++j) { const float c = comb[(t * HC + j) * HC + k]; b.x += c * r[j].x; b.y += c * r[j].y; }
    const float p = post[t * HC + k];
    *reinterpret_cast<__nv_bfloat162*>(y + ((long long)t * HC + k) * D + d) = __floats2bfloat162_rn(p * xv.x + b.x, p * xv.y + b.y);
  }
}

// Vectorized 16-byte (8 BF16/thread) hc_pre, hc_post, and fused hc_post_pre (L0 bit-identical to the 2-BF16 kernels).
__global__ void hc_pre_vec_kernel(const __nv_bfloat16* __restrict__ h, const float* __restrict__ pre, __nv_bfloat16* __restrict__ out, int T, int D) {
  pdl_entry();
  const int nv = D >> 3;
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (long long)T * nv) return;
  const int t = (int)(i / nv), v = (int)(i % nv);
  float pv[HC];
#pragma unroll
  for (int j = 0; j < HC; ++j) pv[j] = pre[t * HC + j];
  float2 s[4];
#pragma unroll
  for (int u = 0; u < 4; ++u) s[u] = make_float2(0.f, 0.f);
#pragma unroll
  for (int j = 0; j < HC; ++j) {
    const uint4 raw = reinterpret_cast<const uint4*>(h + ((long long)t * HC + j) * D)[v];
    const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const float2 fv = __bfloat1622float2(p2[u]);
      s[u].x += pv[j] * fv.x; s[u].y += pv[j] * fv.y;
    }
  }
  uint4 ov;
  __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
  for (int u = 0; u < 4; ++u) o2[u] = __floats2bfloat162_rn(s[u].x, s[u].y);
  reinterpret_cast<uint4*>(out + (long long)t * D)[v] = ov;
}

template <bool FUSE_PRE>
__global__ void hc_post_vec_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ res,
                                   const float* __restrict__ post, const float* __restrict__ comb, const float* __restrict__ pre,
                                   __nv_bfloat16* __restrict__ y, __nv_bfloat16* __restrict__ pre_out, int T, int D) {
  pdl_entry();
  const int nv = D >> 3;
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (long long)T * nv) return;
  const int t = (int)(i / nv), v = (int)(i % nv);
  const uint4 xraw = reinterpret_cast<const uint4*>(x + (long long)t * D)[v];
  const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xraw);
  float2 xv[4];
#pragma unroll
  for (int u = 0; u < 4; ++u) xv[u] = __bfloat1622float2(x2[u]);
  float2 r[HC][4];
#pragma unroll
  for (int j = 0; j < HC; ++j) {
    const uint4 rraw = reinterpret_cast<const uint4*>(res + ((long long)t * HC + j) * D)[v];
    const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&rraw);
#pragma unroll
    for (int u = 0; u < 4; ++u) r[j][u] = __bfloat1622float2(r2[u]);
  }
  float2 ps[4];
  if constexpr (FUSE_PRE) {
#pragma unroll
    for (int u = 0; u < 4; ++u) ps[u] = make_float2(0.f, 0.f);
  }
#pragma unroll
  for (int k = 0; k < HC; ++k) {
    float cm[HC];
#pragma unroll
    for (int j = 0; j < HC; ++j) cm[j] = comb[(t * HC + j) * HC + k];
    const float pk = post[t * HC + k];
    const float prk = FUSE_PRE ? pre[t * HC + k] : 0.f;
    uint4 yv;
    __nv_bfloat162* y2 = reinterpret_cast<__nv_bfloat162*>(&yv);
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      float2 b = make_float2(0.f, 0.f);
#pragma unroll
      for (int j = 0; j < HC; ++j) { b.x += cm[j] * r[j][u].x; b.y += cm[j] * r[j][u].y; }
      const __nv_bfloat162 q = __floats2bfloat162_rn(pk * xv[u].x + b.x, pk * xv[u].y + b.y);
      y2[u] = q;
      if constexpr (FUSE_PRE) {
        const float2 qf = __bfloat1622float2(q);
        ps[u].x += prk * qf.x; ps[u].y += prk * qf.y;
      }
    }
    reinterpret_cast<uint4*>(y + ((long long)t * HC + k) * D)[v] = yv;
  }
  if constexpr (FUSE_PRE) {
    uint4 ov;
    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
    for (int u = 0; u < 4; ++u) o2[u] = __floats2bfloat162_rn(ps[u].x, ps[u].y);
    reinterpret_cast<uint4*>(pre_out + (long long)t * D)[v] = ov;
  }
}

// Fused 3-rank BF16 rank-order sum (exact bits of arn_rows_finish_bf16r_kernel: bf16(__fadd_rn(__fadd_rn(x0, x1), x2))) + hc_post + hc_pre.
template <int NW>
__global__ void hc_post_pre_sum_vec_kernel(const __nv_bfloat16* __restrict__ x0, const __nv_bfloat16* __restrict__ x1, const __nv_bfloat16* __restrict__ x2,
                                           const __nv_bfloat16* __restrict__ res, const float* __restrict__ post, const float* __restrict__ comb, const float* __restrict__ pre,
                                           __nv_bfloat16* __restrict__ y, __nv_bfloat16* __restrict__ pre_out, int T, int D) {
  pdl_entry();
  const int nv = D >> 3;
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (long long)T * nv) return;
  const int t = (int)(i / nv), v = (int)(i % nv);
  const uint4 r0 = reinterpret_cast<const uint4*>(x0 + (long long)t * D)[v];
  const uint4 r1 = reinterpret_cast<const uint4*>(x1 + (long long)t * D)[v];
  uint4 r2;
  if constexpr (NW == 3) r2 = reinterpret_cast<const uint4*>(x2 + (long long)t * D)[v];
  const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
  const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
  const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&r2);
  float2 xv[4];
#pragma unroll
  for (int u = 0; u < 4; ++u) {
    const float2 a0 = __bfloat1622float2(p0[u]), a1 = __bfloat1622float2(p1[u]);
    float sx = __fadd_rn(a0.x, a1.x), sy = __fadd_rn(a0.y, a1.y);
    if constexpr (NW == 3) {
      const float2 a2 = __bfloat1622float2(p2[u]);
      sx = __fadd_rn(sx, a2.x); sy = __fadd_rn(sy, a2.y);
    }
    const __nv_bfloat162 sb = __floats2bfloat162_rn(sx, sy);
    xv[u] = __bfloat1622float2(sb);
  }
  float2 r[HC][4];
#pragma unroll
  for (int j = 0; j < HC; ++j) {
    const uint4 rraw = reinterpret_cast<const uint4*>(res + ((long long)t * HC + j) * D)[v];
    const __nv_bfloat162* r2p = reinterpret_cast<const __nv_bfloat162*>(&rraw);
#pragma unroll
    for (int u = 0; u < 4; ++u) r[j][u] = __bfloat1622float2(r2p[u]);
  }
  float2 ps[4];
#pragma unroll
  for (int u = 0; u < 4; ++u) ps[u] = make_float2(0.f, 0.f);
#pragma unroll
  for (int k = 0; k < HC; ++k) {
    float cm[HC];
#pragma unroll
    for (int j = 0; j < HC; ++j) cm[j] = comb[(t * HC + j) * HC + k];
    const float pk = post[t * HC + k];
    const float prk = pre[t * HC + k];
    uint4 yv;
    __nv_bfloat162* y2 = reinterpret_cast<__nv_bfloat162*>(&yv);
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      float2 b = make_float2(0.f, 0.f);
#pragma unroll
      for (int j = 0; j < HC; ++j) { b.x += cm[j] * r[j][u].x; b.y += cm[j] * r[j][u].y; }
      const __nv_bfloat162 q = __floats2bfloat162_rn(pk * xv[u].x + b.x, pk * xv[u].y + b.y);
      y2[u] = q;
      const float2 qf = __bfloat1622float2(q);
      ps[u].x += prk * qf.x; ps[u].y += prk * qf.y;
    }
    reinterpret_cast<uint4*>(y + ((long long)t * HC + k) * D)[v] = yv;
  }
  uint4 ov;
  __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
  for (int u = 0; u < 4; ++u) o2[u] = __floats2bfloat162_rn(ps[u].x, ps[u].y);
  reinterpret_cast<uint4*>(pre_out + (long long)t * D)[v] = ov;
}

// hc_post + hc_pre + the partial sums of the next hyper-connection in one pass (DS41_PF_HC_FUSE=1, SP prefill boundaries).
// The streams h are produced here and consumed from shared memory instead of being read back. K is cut in 8 slices =
// (stream j, half of D): every slice lies inside one stream, so one step over d feeds the four streams' accumulators with
// k still ascending per accumulator, and part[8][T][25] is bitwise what hc_part_reg2 gives for 8 slices of the stored h
// (same fmaf chain); y and pre_out are bitwise hc_post_vec_kernel<true> / hc_post_pre_sum_vec_kernel<NW>.
// CTA = R rows x one half of D, R * 8 threads: thread (row, mg) computes DK / 8 elements of d for the four streams of its
// row, then (after a barrier) the 3 mixes 3 mg .. 3 mg + 2 of its row over the step (mg 0 also the square sums). DK
// elements of d per step, NS cp.async stages.
template <int NW, int R, int DK, int NS>
struct HcFuseSmem {
  __nv_bfloat16 rs[NS][R][HC + NW][DK + 8];   // residual streams, then the NW inputs
  float fs[NS][HC][MIX][DK + 4];
  __nv_bfloat16 ys[R][HC][DK + 8];
};
// These small vectors may be outputs of the preceding kernel. nvcc
// can issue a non-coherent load for const restrict arguments before
// griddepcontrol.wait. Keep these 24 reads after the wait, including
// when the caller explicitly enables PDL in prefill.
__device__ __forceinline__ float hc_control(const float* p) {
  float v;
  asm volatile("ld.global.f32 %0,[%1];" : "=f"(v) : "l"(p) : "memory");
  return v;
}

template <int NW, int R, int DK, int NS>
__global__ __launch_bounds__(R * 8) void hc_post_pre_part_kernel(const __nv_bfloat16* __restrict__ x0, const __nv_bfloat16* __restrict__ x1,
    const __nv_bfloat16* __restrict__ x2, const __nv_bfloat16* __restrict__ res, const float* __restrict__ post, const float* __restrict__ comb,
    const float* __restrict__ pre, const float* __restrict__ fn, __nv_bfloat16* __restrict__ y, __nv_bfloat16* __restrict__ pre_out,
    float* __restrict__ part, int T, int D) {
  constexpr int NTH = R * 8, UP = DK / 16;   // UP: BF16 pairs of d per thread and step
  static_assert((DK == 32 || DK == 64) && NS >= 2, "hc_post_pre_part");
  using V = std::conditional_t<DK == 64, uint4, uint2>;
  const auto pr = [](const V& v, int u) { return __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(&v)[u]); };
  pdl_entry();
  extern __shared__ __align__(16) unsigned char hf_smem[];
  auto& sm = *reinterpret_cast<HcFuseSmem<NW, R, DK, NS>*>(hf_smem);
  const int tid = threadIdx.x, row = tid >> 3, mg = tid & 7, t0 = blockIdx.x * R, t = t0 + row;
  const int half = blockIdx.y, d0 = half * (D / 2), nst = D / 2 / DK;
  const bool live = t < T;
  const __nv_bfloat16* const xp[3] = {x0, x1, x2};
  auto load = [&](int s, int d) {
    for (int i = tid; i < R * (HC + NW) * (DK / 8); i += NTH) {
      const int c = (i % (DK / 8)) * 8, u = i / (DK / 8), r = u / (HC + NW), j = u % (HC + NW), tr = t0 + r;
      const bool ok = tr < T;
      const long long tt = ok ? tr : 0;
      hc_cp16(&sm.rs[s][r][j][c], (j < HC ? res + (tt * HC + j) * D : xp[j - HC] + tt * D) + d + c, ok);
    }
    for (int i = tid; i < HC * MIX * (DK / 4); i += NTH) {
      const int c = (i % (DK / 4)) * 4, u = i / (DK / 4), j = u / MIX, m = u % MIX;
      hc_cp16(&sm.fs[s][j][m][c], fn + ((long long)m * HC + j) * D + d + c, true);
    }
  };
  float cm[HC][HC], pk[HC], prk[HC];   // cm[k][j] = comb[j][k]
#pragma unroll
  for (int k = 0; k < HC; ++k) {
    pk[k] = live ? hc_control(post + t * HC + k) : 0.f;
    prk[k] = live ? hc_control(pre + t * HC + k) : 0.f;
#pragma unroll
    for (int j = 0; j < HC; ++j) cm[k][j] = live ? hc_control(comb + (t * HC + j) * HC + k) : 0.f;
  }
  float acc[HC][3], sq[HC];
#pragma unroll
  for (int k = 0; k < HC; ++k) { sq[k] = 0.f; acc[k][0] = acc[k][1] = acc[k][2] = 0.f; }
#pragma unroll
  for (int s = 0; s < NS - 1; ++s) { if (s < nst) load(s, d0 + s * DK); asm volatile("cp.async.commit_group;\n"); }
  for (int n = 0; n < nst; ++n) {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(NS - 2) : "memory");
    __syncthreads();
    if (n + NS - 1 < nst) load((n + NS - 1) % NS, d0 + (n + NS - 1) * DK);
    asm volatile("cp.async.commit_group;\n");
    const int s = n % NS, d = d0 + n * DK;
    {
      // this thread's UP pairs of d: whole 4 UP-byte vectors to memory, as the separate kernels (4-byte stores cost L2 writes)
      const int c0 = mg * UP * 2;
      const auto rd = [&](int j) { return *reinterpret_cast<const V*>(&sm.rs[s][row][j][c0]); };
      float2 xv[UP], r[HC][UP], ps[UP];
      {
        const V a0 = rd(HC);
        const V a1 = NW >= 2 ? rd(HC + (NW >= 2 ? 1 : 0)) : a0, a2 = NW == 3 ? rd(HC + (NW == 3 ? 2 : 0)) : a0;
#pragma unroll
        for (int u = 0; u < UP; ++u) {
          xv[u] = pr(a0, u); ps[u] = make_float2(0.f, 0.f);
          if constexpr (NW >= 2) {
            const float2 b1 = pr(a1, u);
            float sx = __fadd_rn(xv[u].x, b1.x), sy = __fadd_rn(xv[u].y, b1.y);
            if constexpr (NW == 3) { const float2 b2 = pr(a2, u); sx = __fadd_rn(sx, b2.x); sy = __fadd_rn(sy, b2.y); }
            xv[u] = __bfloat1622float2(__floats2bfloat162_rn(sx, sy));
          }
        }
      }
#pragma unroll
      for (int j = 0; j < HC; ++j) {
        const V v = rd(j);
#pragma unroll
        for (int u = 0; u < UP; ++u) r[j][u] = pr(v, u);
      }
#pragma unroll
      for (int k = 0; k < HC; ++k) {
        V o;
#pragma unroll
        for (int u = 0; u < UP; ++u) {
          float2 b = make_float2(0.f, 0.f);
#pragma unroll
          for (int j = 0; j < HC; ++j) { b.x += cm[k][j] * r[j][u].x; b.y += cm[k][j] * r[j][u].y; }
          const __nv_bfloat162 q = __floats2bfloat162_rn(pk[k] * xv[u].x + b.x, pk[k] * xv[u].y + b.y);
          reinterpret_cast<__nv_bfloat162*>(&o)[u] = q;
          const float2 qf = __bfloat1622float2(q);
          ps[u].x += prk[k] * qf.x; ps[u].y += prk[k] * qf.y;
        }
        *reinterpret_cast<V*>(&sm.ys[row][k][c0]) = o;
        if (live) __stcs(reinterpret_cast<V*>(y + ((long long)t * HC + k) * D + d + c0), o);
      }
      V o;
#pragma unroll
      for (int u = 0; u < UP; ++u) reinterpret_cast<__nv_bfloat162*>(&o)[u] = __floats2bfloat162_rn(ps[u].x, ps[u].y);
      if (live) *reinterpret_cast<V*>(pre_out + (long long)t * D + d + c0) = o;
    }
    // All 8 threads (mg = 0..7) of `row = tid >> 3` reside in the same warp: __syncwarp() replaces CTA-wide __syncthreads()!
    __syncwarp(0xffffffffu);
#pragma unroll 4
    for (int c = 0; c < DK; c += 4) {
#pragma unroll
      for (int k = 0; k < HC; ++k) {
        const uint2 yv = *reinterpret_cast<const uint2*>(&sm.ys[row][k][c]);
        const float2 v0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yv.x));
        const float2 v1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yv.y));
#pragma unroll
        for (int b = 0; b < 3; ++b) {
          const float4 f = *reinterpret_cast<const float4*>(&sm.fs[s][k][3 * mg + b][c]);
          acc[k][b] = fmaf(v0.y, f.y, fmaf(v0.x, f.x, acc[k][b]));
          acc[k][b] = fmaf(v1.y, f.w, fmaf(v1.x, f.z, acc[k][b]));
        }
        if (mg == 0) {
          sq[k] = fmaf(v0.y, v0.y, fmaf(v0.x, v0.x, sq[k]));
          sq[k] = fmaf(v1.y, v1.y, fmaf(v1.x, v1.x, sq[k]));
        }
      }
    }
  }
  asm volatile("cp.async.wait_group 0;\n" ::: "memory");
  if (!live) return;
#pragma unroll
  for (int k = 0; k < HC; ++k) {
    float* pr = part + ((long long)(2 * k + half) * T + t) * (MIX + 1);
    pr[3 * mg] = acc[k][0]; pr[3 * mg + 1] = acc[k][1]; pr[3 * mg + 2] = acc[k][2];
    if (mg == 0) pr[MIX] = sq[k];
  }
}
template <int NW, int R, int DK, int NS>
int launch_hc_fuse(const void* const* x, const void* res, const float* post, const float* comb, const float* pre, const float* fn,
                   void* y, void* pre_out, float* part, int T, int D, cudaStream_t st) {
  constexpr int SM = sizeof(HcFuseSmem<NW, R, DK, NS>);
  static const bool ok = cudaFuncSetAttribute(hc_post_pre_part_kernel<NW, R, DK, NS>, cudaFuncAttributeMaxDynamicSharedMemorySize, SM) == cudaSuccess;
  if (!ok || D % (2 * DK)) { cudaGetLastError(); return 2; }
  return (int)pdl_launch((hc_post_pre_part_kernel<NW, R, DK, NS>), dim3((T + R - 1) / R, 2), dim3(R * 8), SM, st, (const __nv_bfloat16*)x[0],
                         (const __nv_bfloat16*)x[1], (const __nv_bfloat16*)x[2], (const __nv_bfloat16*)res, post, comb, pre, fn,
                         (__nv_bfloat16*)y, (__nv_bfloat16*)pre_out, part, T, D);
}

// XOR-swizzled bank-conflict-free compact R=32 DK=64 NS=2 boundary kernel for NW=1 (88.0 KiB SMEM <= 99 KiB,
// 8 warps/CTA, 2x fn L2 reuse, 0 spills, reuses rs[s][row][0..3] in-place for ys, 100% L0 bit-exact to R=16).
template <int R, int DK, int NS, bool Direct, bool Split = false>
struct HcFuseSmemSwz1 {
  // A zero minimum block count leaves the original default launch
  // bounds intact. Direct residuals are read into registers. The split pipeline only
  // needs storage for four *outputs* and two half-panels of weights.
  __nv_bfloat16 rs[Direct ? 1 : NS][R][Split ? HC : HC + 1][DK];
  float fs[NS][HC][MIX][Split ? DK / 2 : DK];
};
// SP-prefill residuals only. Each lane owns eight columns from each of
// the four streams. In each 64-column group the planes are 8 uint4
// vectors wide. Keep all low bytes (planes 0/1) and pack the sign and
// three low exponent bits (plane 2). The missing exponent nibble is
// normally 7. A lane with any other nibble writes all 32 in plane 3.
// Space is reserved for the worst case; only memory traffic is saved.
// A byte after the planes, per row/group, gives the live lanes of plane 3.
// The group owner writes it even when zero, including on allocator reuse.
__device__ __forceinline__ void hc_pack12(__nv_bfloat16* dst, int T, int t, int d, int lane,
                                         bool live, const uint4 (&out)[4]) {
  uint4 a, b, code, spill;
  unsigned diff = 0;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const auto x = out[k];
    const unsigned u = __byte_perm(x.x, x.y, 0x7531), v = __byte_perm(x.z, x.w, 0x7531);
    reinterpret_cast<unsigned*>(&a)[k] = __byte_perm(x.x, x.y, 0x6420);
    reinterpret_cast<unsigned*>(&b)[k] = __byte_perm(x.z, x.w, 0x6420);
    reinterpret_cast<unsigned*>(&code)[k] = (u & 0x87878787u) | ((v & 0x07070707u) << 4) | ((v & 0x80808080u) >> 4);
    const unsigned ex = ((u >> 3) & 0x0f0f0f0fu) | ((v << 1) & 0xf0f0f0f0u);
    reinterpret_cast<unsigned*>(&spill)[k] = ex;
    diff |= ex ^ 0x77777777u;
  }
  // All 32 lanes participate even in a partially filled CTA.
  const unsigned m = __ballot_sync(0xffffffffu, live && diff);
  if (live) {
    auto* meta = reinterpret_cast<unsigned char*>(dst + size_t(T) * 5120 * 4);
    if (lane == 0) meta[t * 80 + d / 64] = static_cast<unsigned char>(m >> (threadIdx.x & 24));
    auto* p = reinterpret_cast<uint4*>(dst) + (size_t(t) * 5120 + d) / 2 + lane;
    __stcs(p, a);
    __stcs(p + 8, b);
    __stcs(p + 16, code);
    if (diff) __stcs(p + 24, spill);
  }
}

__device__ __forceinline__ void hc_unpack12(const __nv_bfloat16* src, int T, int t, int d, int lane,
                                            bool live, uint4 (&out)[4]) {
  const auto* p = reinterpret_cast<const uint4*>(src) + (size_t(live ? t : 0) * 5120 + d) / 2 + lane;
  const auto* meta = reinterpret_cast<const unsigned char*>(src + size_t(T) * 5120 * 4);
  const unsigned flag = live ? meta[t * 80 + d / 64] : 0;
  const uint4 a = __ldcs(p), b = __ldcs(p + 8), code = __ldcs(p + 16);
  constexpr unsigned h = 0x77777777;
  const uint4 ex = (flag & (1u << lane)) ? __ldcs(p + 24) : make_uint4(h, h, h, h);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const auto u = reinterpret_cast<const unsigned*>(&a)[k], v = reinterpret_cast<const unsigned*>(&b)[k];
    const auto q = reinterpret_cast<const unsigned*>(&code)[k], e = reinterpret_cast<const unsigned*>(&ex)[k];
    const unsigned hi0 = (q & 0x87878787u) | ((e & 0x0f0f0f0fu) << 3);
    const unsigned hi1 = ((q >> 4) & 0x07070707u) | ((q & 0x08080808u) << 4) | ((e & 0xf0f0f0f0u) >> 1);
    out[k] = make_uint4(__byte_perm(u, hi0, 0x5140), __byte_perm(u, hi0, 0x7362),
                        __byte_perm(v, hi1, 0x5140), __byte_perm(v, hi1, 0x7362));
  }
}

// Escape hatch when the next boundary cannot be fused. No FP conversion.
__global__ void hc_expand12_kernel(const __nv_bfloat16* x, __nv_bfloat16* y, int T) {
  const int t = blockIdx.x, lane = threadIdx.x & 7, d = (blockIdx.y * 32 + (threadIdx.x >> 3)) * 64;
  if (d >= 5120) return;
  uint4 a[4];
  hc_unpack12(x, T, t, d, lane, true, a);
  const size_t at = size_t(t) * 5120 * 4 + d + lane * 8;
#pragma unroll
  for (int k = 0; k < 4; ++k) *reinterpret_cast<uint4*>(y + at + 5120 * k) = a[k];
}

enum class HcOp { Normal, Defer, Replay, Lookup };
struct HcIndex {
  const int64_t* map;
  int width;
};
struct HcReplay {
  const __nv_bfloat16* x;
  const float* post;
  const float* comb;
};
template<HcOp Op> struct HcArg { using type = HcReplay; };
template<> struct HcArg<HcOp::Lookup> { using type = HcIndex; };

template <int R, int DK, int NS, bool Direct, bool PackedIn = false, bool PackedOut = false, HcOp Op = HcOp::Normal, int Tile = 0>
__global__ __launch_bounds__(R * 8, Tile ? (R == 32 ? 2 : 1) : 0) void hc_post_pre_part_swz1_kernel(
    const __nv_bfloat16* __restrict__ x0, const __nv_bfloat16* __restrict__ res,
    const float* __restrict__ post, const float* __restrict__ comb,
    const float* __restrict__ pre, const float* __restrict__ fn,
    __nv_bfloat16* __restrict__ y, __nv_bfloat16* __restrict__ pre_out,
    float* __restrict__ part, int T, int D, typename HcArg<Op>::type prior) {
  constexpr int NTH = R * 8, UP = DK / 16;
  static_assert(DK == 64 && NS == 2, "hc_post_pre_part_swz1");
  static_assert(R % 4 == 0, "a warp owns exactly four rows");
  static_assert(Direct || !(PackedIn || PackedOut));
  static_assert(Op == HcOp::Normal || (Direct && PackedIn) || (Direct && !PackedIn && Op == HcOp::Lookup));
  static_assert(Op != HcOp::Defer || !PackedOut);
  if constexpr (Direct && (R == 48 || PackedIn || PackedOut || Op == HcOp::Lookup)) D = 5120;
  using V = uint4;
  const auto pr = [](const V& v, int u) { return __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(&v)[u]); };
  pdl_entry();
  extern __shared__ __align__(16) unsigned char hf_smem[];
  constexpr bool Split = Tile > 0;
  static_assert(!Split || Direct);
  constexpr int F4 = Split ? 8 : 16;
  auto& sm = *reinterpret_cast<HcFuseSmemSwz1<R, DK, NS, Direct, Split>*>(hf_smem);
  const int tid = threadIdx.x, row = tid >> 3, mg = tid & 7, t0 = blockIdx.x * R, t = t0 + row;
  const int half = blockIdx.y, d0 = half * (D / 2), nst = D / 2 / DK;
  const bool live = t < T;
  auto load = [&](int s, int d) {
    if (!Direct) for (int i = tid; i < R * (HC + 1) * (DK / 8); i += NTH) {
      const int c8 = i & 7, u = i >> 3, r = u / (HC + 1), j = u % (HC + 1), tr = t0 + r;
      const bool ok = tr < T;
      const long long tt = ok ? tr : 0;
      const int cs = (c8 ^ (r & 7)) * 8;
      hc_cp16(&sm.rs[s][r][j][cs], (j < HC ? res + (tt * HC + j) * D : x0 + tt * D) + d + c8 * 8, ok);
    }
    for (int i = tid; i < HC * MIX * F4; i += NTH) {
      const int c4 = i % F4, u = i / F4, j = u / MIX, m = u % MIX;
      const int cs = (c4 ^ (m & 7)) * 4;
      hc_cp16(&sm.fs[s][j][m][cs], fn + ((long long)m * HC + j) * D + d + c4 * 4, true);
    }
  };
  float cm[HC][HC], pk[HC], prk[HC];
#pragma unroll
  for (int k = 0; k < HC; ++k) {
    pk[k] = live ? hc_control(post + t * HC + k) : 0.f;
    prk[k] = live ? hc_control(pre + t * HC + k) : 0.f;
#pragma unroll
    for (int j = 0; j < HC; ++j) cm[k][j] = live ? hc_control(comb + (t * HC + j) * HC + k) : 0.f;
  }
  // Initial streams have one bit-identical embedding per row. Gather
  // once, but still perform all four ordered products and additions.
  int64_t id = -1;
  if constexpr (Op == HcOp::Lookup) {
    if (live) id = prior.map[t];
    if (id < -1 || id >= prior.width) __trap();
  }
  float old_pk[HC], old_cm[HC][HC];
  if constexpr (Op == HcOp::Replay) {
#pragma unroll
    for (int k = 0; k < HC; ++k) {
      old_pk[k] = live ? hc_control(prior.post + t * HC + k) : 0.f;
#pragma unroll
      for (int j = 0; j < HC; ++j)
        old_cm[k][j] = live ? hc_control(prior.comb + (t * HC + j) * HC + k) : 0.f;
    }
  }
  float acc[HC][3], sq[HC];
#pragma unroll
  for (int k = 0; k < HC; ++k) { sq[k] = 0.f; acc[k][0] = acc[k][1] = acc[k][2] = 0.f; }
  if (nst > 0) { load(0, d0); asm volatile("cp.async.commit_group;\n"); }
  const int rswz = row & 7;
  const int c0_swz = (mg ^ rswz) * 8;
  for (int n = 0; n < nst; ++n) {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    __syncthreads();
    const int s = Split ? 0 : n & 1, d = d0 + n * DK, rs = Direct ? 0 : s;
    if constexpr (Split) {
      load(1, d + DK / 2);
      asm volatile("cp.async.commit_group;\n");
    } else if (n + 1 < nst) {
      load(s ^ 1, d + DK);
      asm volatile("cp.async.commit_group;\n");
    }
    {
      const int c0 = mg * 8;
      // Only the owning thread needs these five vectors. The warp shares
      // rounded y for the second dot product, so keep just one copy of it.
      V words[HC];
      if constexpr (PackedIn) hc_unpack12(res, T, t, d, mg, live, words);
      if constexpr (Op == HcOp::Lookup) {
        words[0] = id >= 0 ? __ldg(reinterpret_cast<const V*>(res + id * D + d + c0))
                           : make_uint4(0, 0, 0, 0);
      }
      const auto rd = [&](int j) {
        if constexpr (PackedIn) { if (j < HC) return words[j]; }
        if constexpr (Op == HcOp::Lookup) { if (j < HC) return words[0]; }
        if constexpr (Direct) {
          const auto* base = j < HC ? res + ((long long)(live ? t : 0) * HC + j) * D
                                    : x0 + (long long)(live ? t : 0) * D;
          return live ? __ldcs(reinterpret_cast<const V*>(base + d + c0)) : make_uint4(0,0,0,0);
        }
        return *reinterpret_cast<const V*>(&sm.rs[s][row][j][c0_swz]);
      };
      float2 xv[UP], r[HC][UP], ps[UP];
      {
        const V a0 = rd(HC);
#pragma unroll
        for (int u = 0; u < UP; ++u) { xv[u] = pr(a0, u); ps[u] = make_float2(0.f, 0.f); }
      }
#pragma unroll
      for (int j = 0; j < HC; ++j) {
        const V v = rd(j);
#pragma unroll
        for (int u = 0; u < UP; ++u) r[j][u] = pr(v, u);
      }
      if constexpr (Op == HcOp::Replay) {
        // Recreate the previous y locally. Its BF16 rounding is observable
        // both here and in the previous part and pre outputs. Never combine
        // the two 4x4 matrices or contract the ordered additions into FMAs.
        const V a = live ? __ldcs(reinterpret_cast<const V*>(prior.x + (long long)t * D + d + c0))
                         : make_uint4(0,0,0,0);
#pragma unroll
        for (int u = 0; u < UP; ++u) {
          const float2 value = pr(a, u);
          float2 carry[HC];
#pragma unroll
          for (int k = 0; k < HC; ++k) {
            float2 b = make_float2(0.f, 0.f);
#pragma unroll
            for (int j = 0; j < HC; ++j) {
              b.x += old_cm[k][j] * r[j][u].x;
              b.y += old_cm[k][j] * r[j][u].y;
            }
            carry[k] = __bfloat1622float2(__floats2bfloat162_rn(
                old_pk[k] * value.x + b.x, old_pk[k] * value.y + b.y));
          }
#pragma unroll
          for (int k = 0; k < HC; ++k) r[k][u] = carry[k];
        }
      }
#pragma unroll
      for (int k = 0; k < HC; ++k) {
        V o;
#pragma unroll
        for (int u = 0; u < UP; ++u) {
          float2 b = make_float2(0.f, 0.f);
#pragma unroll
          for (int j = 0; j < HC; ++j) { b.x += cm[k][j] * r[j][u].x; b.y += cm[k][j] * r[j][u].y; }
          const __nv_bfloat162 q = __floats2bfloat162_rn(pk[k] * xv[u].x + b.x, pk[k] * xv[u].y + b.y);
          reinterpret_cast<__nv_bfloat162*>(&o)[u] = q;
          const float2 qf = __bfloat1622float2(q);
          ps[u].x += prk[k] * qf.x; ps[u].y += prk[k] * qf.y;
        }
        *reinterpret_cast<V*>(&sm.rs[rs][row][k][c0_swz]) = o;
        if constexpr (PackedOut) words[k] = o;
        else if constexpr (Op != HcOp::Defer) {
          if (live) __stcs(reinterpret_cast<V*>(y + ((long long)t * HC + k) * D + d + c0), o);
        }
      }
      if constexpr (PackedOut) hc_pack12(y, T, t, d, mg, live, words);
      V o;
#pragma unroll
      for (int u = 0; u < UP; ++u) reinterpret_cast<__nv_bfloat162*>(&o)[u] = __floats2bfloat162_rn(ps[u].x, ps[u].y);
      if (live) *reinterpret_cast<V*>(pre_out + (long long)t * D + d + c0) = o;
    }
    __syncwarp(0xffffffffu);
    constexpr int kUnroll = Tile ? Tile : (R == 32 && Op == HcOp::Normal && (PackedIn || PackedOut) ? 2 : 4);
    // Keep the original x[0]..x[63] FMA order. Each barrier follows a
    // wait for this phase and protects the buffer about to be refilled.
#pragma unroll
    for (int phase = 0; phase < (Split ? 2 : 1); ++phase) {
      if (phase) {
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();
        if (n + 1 < nst) { load(0, d + DK); asm volatile("cp.async.commit_group;\n"); }
      }
#pragma unroll kUnroll
      for (int i = 0; i < F4; ++i) {
        const int c4 = i + phase * F4;
        const int c8 = c4 >> 1, sub = (c4 & 1) * 4;
        const int ry_off = (c8 ^ rswz) * 8 + sub;
#pragma unroll
        for (int k = 0; k < HC; ++k) {
          const uint2 yv = *reinterpret_cast<const uint2*>(&sm.rs[rs][row][k][ry_off]);
          const float2 v0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yv.x));
          const float2 v1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yv.y));
#pragma unroll
          for (int b = 0; b < 3; ++b) {
            const int m = 3 * mg + b;
            const float4 f = *reinterpret_cast<const float4*>(&sm.fs[s ^ phase][k][m][(i ^ (m & 7)) * 4]);
            acc[k][b] = fmaf(v0.y, f.y, fmaf(v0.x, f.x, acc[k][b]));
            acc[k][b] = fmaf(v1.y, f.w, fmaf(v1.x, f.z, acc[k][b]));
          }
          if (mg == 0) {
            sq[k] = fmaf(v0.y, v0.y, fmaf(v0.x, v0.x, sq[k]));
            sq[k] = fmaf(v1.y, v1.y, fmaf(v1.x, v1.x, sq[k]));
          }
        }
      }
    }
    // The barrier after the next wait is before any overwrite of y
    // or the fn buffer consumed here. The final iteration has no reuse.
    if constexpr (!Direct) __syncthreads();
  }
  if (!live) return;
#pragma unroll
  for (int k = 0; k < HC; ++k) {
    float* pr = part + ((long long)(2 * k + half) * T + t) * (MIX + 1);
    pr[3 * mg] = acc[k][0]; pr[3 * mg + 1] = acc[k][1]; pr[3 * mg + 2] = acc[k][2];
    if (mg == 0) pr[MIX] = sq[k];
  }
}
template<int R, bool Direct, bool PackedIn = false, bool PackedOut = false, HcOp Op = HcOp::Normal, int Tile = 0>
int launch_hc_rows(const void* x0, const void* res, const float* post, const float* comb, const float* pre, const float* fn,
                        void* y, void* pre_out, float* part, int T, int D, cudaStream_t st, typename HcArg<Op>::type prior = {}) {
  constexpr int DK = 64, NS = 2;
  constexpr int SM = sizeof(HcFuseSmemSwz1<R, DK, NS, Direct, (Tile > 0)>);
  static const bool ok = cudaFuncSetAttribute(hc_post_pre_part_swz1_kernel<R, DK, NS, Direct, PackedIn, PackedOut, Op, Tile>, cudaFuncAttributeMaxDynamicSharedMemorySize, SM) == cudaSuccess;
  if (!ok || D % (2 * DK)) { cudaGetLastError(); return 2; }
  return (int)pdl_launch((hc_post_pre_part_swz1_kernel<R, DK, NS, Direct, PackedIn, PackedOut, Op, Tile>), dim3((T + R - 1) / R, 2), dim3(R * 8), SM, st,
                         (const __nv_bfloat16*)x0, (const __nv_bfloat16*)res, post, comb, pre, fn,
                         (__nv_bfloat16*)y, (__nv_bfloat16*)pre_out, part, T, D, prior);
}
template<int R>
int launch_hc_packed(int io, const void* x0, const void* res, const float* post, const float* comb, const float* pre,
                     const float* fn, void* y, void* pre_out, float* part, int T, int D, cudaStream_t st, HcReplay prior, HcIndex idx) {
  static const bool tiles = [] {
    const char* e = std::getenv("DS41_HC_TILES");
    return e && e[0] == '1' && e[1] == 0;
  }();
  if (tiles && (io == 5 || io == 11)) {
    constexpr int A = R == 48 ? 44 : 60;
    constexpr int B = R == 48 ? 48 : 32;
    constexpr int UA = R == 48 ? 2 : 2;
    constexpr int UB = R == 48 ? 0 : 2;
    int rc = io == 5
        ? launch_hc_rows<A, true, true, false, HcOp::Defer, UA>(x0, res, post, comb, pre, fn, y, pre_out, part, T, D, st)
        : launch_hc_rows<B, true, true, true, HcOp::Replay, UB>(x0, res, post, comb, pre, fn, y, pre_out, part, T, D, st, prior);
    if (rc == 0) {
      static const int report = std::fprintf(stderr, "[ds41] mHC tiles rows=%d,%d unroll=%d,%d\n", A, B, UA, UB);
      (void)report;
    }
    if (rc != 2) return rc;
  }
  switch (io) {
    case 16: return launch_hc_rows<R, true, false, false, HcOp::Lookup>(x0, res, post, comb, pre, fn, y, pre_out, part, T, D, st, idx);
    case 18: return launch_hc_rows<R, true, false, true, HcOp::Lookup>(x0, res, post, comb, pre, fn, y, pre_out, part, T, D, st, idx);
    case 1: return launch_hc_rows<R, true, true, false>(x0, res, post, comb, pre, fn, y, pre_out, part, T, D, st);
    case 2: return launch_hc_rows<R, true, false, true>(x0, res, post, comb, pre, fn, y, pre_out, part, T, D, st);
    case 3: return launch_hc_rows<R, true, true, true>(x0, res, post, comb, pre, fn, y, pre_out, part, T, D, st);
    case 5: return launch_hc_rows<R, true, true, false, HcOp::Defer>(x0, res, post, comb, pre, fn, y, pre_out, part, T, D, st);
    case 9: return launch_hc_rows<R, true, true, false, HcOp::Replay>(x0, res, post, comb, pre, fn, y, pre_out, part, T, D, st, prior);
    case 11: return launch_hc_rows<R, true, true, true, HcOp::Replay>(x0, res, post, comb, pre, fn, y, pre_out, part, T, D, st, prior);
    default: return 1;
  }
}
int launch_hc_fuse_swz1(const void* x0, const void* res, const float* post, const float* comb, const float* pre, const float* fn,
                        void* y, void* pre_out, float* part, int T, int D, cudaStream_t st) {
  static const bool direct = std::getenv("DS41_HC_REG_LOAD") && std::getenv("DS41_HC_REG_LOAD")[0] == '1';
  if (direct && D == 5120) {
    if (T == 1024) return launch_hc_rows<48,true>(x0,res,post,comb,pre,fn,y,pre_out,part,T,D,st);
    if (T == 1366) return launch_hc_rows<32,true>(x0,res,post,comb,pre,fn,y,pre_out,part,T,D,st);
  }
  return launch_hc_rows<32,false>(x0,res,post,comb,pre,fn,y,pre_out,part,T,D,st);
}
int g_hc_s8 = -1, g_hc_fuse_shape = -1;
int hc_env(const char* n, int d) { const char* e = std::getenv(n); return e && *e ? std::atoi(e) : d; }
// DS41_PF_HC_S8=1 (L1 above 1728 rows, where the default is 6 .. 1 slices; the same bits below): 8 slices of K for every
// register-blocked call, so that each lies in one stream. Implied by DS41_PF_HC_FUSE.
bool hc_s8() { if (g_hc_s8 < 0) g_hc_s8 = hc_env("DS41_PF_HC_S8", 0) == 1 || hc_env("DS41_PF_HC_FUSE", 0) > 0; return g_hc_s8 > 0; }
// The first mHC receives four bitwise copies of each vocabulary row.
// With S=8, slices 2*j and 2*j+1 visit the two halves of copy j in
// column order. Keep the coefficient streams and their FP32 products
// separate. Reuse just the BF16 conversions and the sum of squares.
template<int R, int G, int DK>
struct SeedSmem {
  __nv_bfloat16 xs[2][R][DK];
  float fs[2][G][MIX][DK];
};

template<int R, int G, int DK, int U>
__global__ __launch_bounds__(R * 8) void hc_seed_part_kernel(
    const __nv_bfloat16* __restrict__ table, const float* __restrict__ fn,
    __nv_bfloat16* __restrict__ hp, float* __restrict__ part, int T) {
  constexpr int D=5120, Steps=D/2/DK, NTH=R*8;
  static_assert((DK==32 || DK==64) && (G==1 || G==2 || G==4) && R%4==0);
  pdl_entry();
  extern __shared__ __align__(16) unsigned char seed_smem[];
  auto& sm=*reinterpret_cast<SeedSmem<R,G,DK>*>(seed_smem);
  const int tid=threadIdx.x, row=tid>>3, mg=tid&7;
  const int t0=blockIdx.x*R, t=t0+row, k0=(blockIdx.y>>1)*G;
  const int half=blockIdx.y&1, d0=half*(D/2);
  auto copy=[&](int s,int d){
    if (tid<R*(DK/8)) {
      const int r=tid/(DK/8), u=tid%(DK/8), h=t0+r;
      const bool valid=h<T-1;
      const int dst=(u^(r%(DK/8)))*8;
      hc_cp16(&sm.xs[s][r][dst],table+(long long)(valid?h:0)*D+d+u*8,valid);
    }
    for(int i=tid;i<G*MIX*(DK/4);i+=NTH){
      const int u=i%(DK/4), a=i/(DK/4), j=a/MIX, m=a%MIX;
      hc_cp16(&sm.fs[s][j][m][(u^(m&7))*4],
          fn+((long long)m*HC+k0+j)*D+d+u*4,true);
    }
  };
  float acc[G][3]={}, sq=0.f;
  copy(0,d0);
  asm volatile("cp.async.commit_group;\n");
  for(int n=0;n<Steps;++n){
    const int s=n&1,d=d0+n*DK;
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    __syncthreads();
    if(n+1<Steps){
      copy(s^1,d+DK);
      asm volatile("cp.async.commit_group;\n");
    }
    // The original [1,0,0,0] dot includes +0 and 0*x. Retain both,
    // including signed zeros, infinities and NaNs. No dense streams
    // and no separate pre-mix array are materialized for this layer.
    if(k0==0 && t<T && mg<DK/8){
      auto v=*reinterpret_cast<const uint4*>(&sm.xs[s][row][(mg^(row%(DK/8)))*8]);
      uint4 out;
#pragma unroll
      for(int u=0;u<4;++u){
        auto a=__bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(&v)[u]);
        float x=0.f,y=0.f;
#pragma unroll
        for(int j=0;j<4;++j){
          float p=j?0.f:1.f;
          x+=p*a.x;
          y+=p*a.y;
        }
        reinterpret_cast<__nv_bfloat162*>(&out)[u]=__floats2bfloat162_rn(x,y);
      }
      *reinterpret_cast<uint4*>(hp+(long long)t*D+d+mg*8)=out;
    }
#pragma unroll U
    for(int i=0;i<DK/4;++i){
      const int off=((i/2)^(row%(DK/8)))*8+(i&1)*4;
      const uint2 v=*reinterpret_cast<const uint2*>(&sm.xs[s][row][off]);
      const float2 x=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
      const float2 y=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
#pragma unroll
      for(int j=0;j<G;++j){
#pragma unroll
        for(int b=0;b<3;++b){
          const int m=3*mg+b;
          auto f=*reinterpret_cast<const float4*>(&sm.fs[s][j][m][(i^(m&7))*4]);
          acc[j][b]=fmaf(x.y,f.y,fmaf(x.x,f.x,acc[j][b]));
          acc[j][b]=fmaf(y.y,f.w,fmaf(y.x,f.z,acc[j][b]));
        }
      }
      if(!mg){
        sq=fmaf(x.y,x.y,fmaf(x.x,x.x,sq));
        sq=fmaf(y.y,y.y,fmaf(y.x,y.x,sq));
      }
    }
  }
  if(t<T){
#pragma unroll
    for(int j=0;j<G;++j){
      auto* p=part+((long long)(2*(k0+j)+half)*T+t)*(MIX+1);
      p[3*mg]=acc[j][0];p[3*mg+1]=acc[j][1];p[3*mg+2]=acc[j][2];
      if(!mg)p[MIX]=sq;
    }
  }
}

template<int R, int G, int DK, int U>
int launch_hc_seed(const void* table, const float* fn, void* hp, float* part, int T, cudaStream_t st) {
  constexpr int bytes = sizeof(SeedSmem<R, G, DK>);
  static const bool ok = cudaFuncSetAttribute(hc_seed_part_kernel<R, G, DK, U>,
      cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) == cudaSuccess;
  if (!ok) { cudaGetLastError(); return 2; }
  return (int)pdl_launch((hc_seed_part_kernel<R, G, DK, U>), dim3((T + R - 1) / R, 8 / G),
      dim3(R * 8), bytes, st, static_cast<const __nv_bfloat16*>(table), fn, static_cast<__nv_bfloat16*>(hp), part, T);
}

} // namespace

extern "C" {
// slices of K for T tokens (K / S must stay a multiple of 2 * THREADS)
// few tokens: 160 slices of 64 threads (160 CTAs: the fn rows stream from all SMs; 40 x 256 left 8 idle and took 15 us
// per call at T = 1), else 40 / 8 / 1 slices of 256 threads
// DS41_HC32=1 (default off): up to 32 tokens too (multi-sequence verify rounds of 17..32 rows). The 160-slice part
// kernel is one CTA per (token, slice) and the S > 8 finalize one CTA per token, so a token's result is the same in any
// call of <= 32 tokens: those rounds get the bits of the <= 16-row path (today they take hc_part_kernel<4> with 8 slices)
// Only inside a decode / verify forward: the host sets the limit around Model::rows_graph (ds41_hc_narrow_max, from
// kern::WideScope); prefill chunks of 17..32 rows keep hc_part_kernel<4>.
static int g_hc_narrow_max = 16;
extern "C" void ds41_hc_narrow_max(int v) { g_hc_narrow_max = v; }
static bool hc_narrow(int T, int D) {
  return T <= g_hc_narrow_max && (HC * D) % (160 * 2 * 64) == 0 && !std::getenv("DS41_HC_WIDE_PART");
}
// many tokens (register-blocked path): K split so that the 64-token CTAs number about 192
static bool hc_reg(int T, int D) { return T > 64 && (HC * D) % RK == 0 && !std::getenv("DS41_HC_PART4"); }
// DS41_HC_REG1=1: hc_part_reg (hc_part_reg2 is bitwise equal)
static bool hc_reg2() { static const bool on = !(std::getenv("DS41_HC_REG1") && std::getenv("DS41_HC_REG1")[0] == '1'); return on; }
// hc_part_reg2 shapes by T (bitwise equal whichever; measured, random rows, D 5120): T <= 256 32 tokens x 2 per thread
// (the replay's 128: 157 -> 44 us), T <= 1536 16 x 1 (a part's 683 local rows: 356 -> 180 us, 1366: 736 -> 341),
// above 64 x 2 (2048: 501 -> 502, hc_part_reg's level)
static void hc_part_launch(const void* h, const float* fn, float* part, int T, int D, int S, cudaStream_t st) {
  const __nv_bfloat16* x = (const __nv_bfloat16*)h;
  if (!hc_reg2()) pdl_launch(hc_part_reg, dim3(dim3((T + RT - 1) / RT, S)), dim3(128), 0, st, x, fn, part, T, D);
  else if (T <= 256) pdl_launch((hc_part_reg2<32, 2>), dim3(dim3((T + 31) / 32, S)), dim3(128), 0, st, x, fn, part, T, D);
  else if (T <= 1536) pdl_launch((hc_part_reg2<16, 1>), dim3(dim3((T + 15) / 16, S)), dim3(128), 0, st, x, fn, part, T, D);
  else pdl_launch((hc_part_reg2<64, 2>), dim3(dim3((T + 63) / 64, S)), dim3(256), 0, st, x, fn, part, T, D);
}
static int hc_reg_slices(int T) { if (hc_s8()) return 8; const int blocks = (T + RT - 1) / RT; const int s = (192 + blocks - 1) / blocks; return s < 1 ? 1 : s > 8 ? 8 : s; }
int ds41_hc_slices(int T, int D) {
  if (hc_narrow(T, D)) return 160;
  if (hc_reg(T, D)) return hc_reg_slices(T);
  const int K = HC * D; int S = T <= 16 ? 40 : T <= 64 ? 8 : 1; while (S > 1 && K % (S * 2 * THREADS)) --S; return S;
}
int ds41_hc_seed(const void* table, const float* fn, const float* scale, const float* base,
                 float* pre, float* post, float* comb, void* hp, float* part, int T, int rows,
                 float norm_eps, float eps, int iters, cudaStream_t st) {
  constexpr int D = 5120;
  if (T < 2 || !table || (uintptr_t(table) & 15u) || (uintptr_t(fn) & 15u)
      || !hc_s8() || !hc_reg(rows, D) || !hc_reg2()) return 1;
  auto run = [=](auto kernel) { return kernel(table, fn, hp, part, T, st); };
  const int rc = T <= 384 ? run(launch_hc_seed<16, 1, 64, 4>)
                 : T <= 1792 ? run(launch_hc_seed<24, 2, 64, 4>)
                 : run(launch_hc_seed<44, 4, 32, 4>);
  if (rc) return rc;
  pdl_launch((hc_fin_kernel<false>), dim3((T + 3) / 4), dim3(128), 0, st, part, 8,
             scale, base, pre, post, comb, T, D, norm_eps, eps, iters);
  return (int)cudaGetLastError();
}

// part: workspace of ds41_hc_slices(T, D) * T * 25 floats
// ds41_hc_mix of T rows exactly as a call over `rows` rows would compute them (the kernel and K slices that `rows` select;
// sequence-parallel prefill: each rank's share of a chunk keeps the full chunk's sums). Only the register-blocked path
// (rows > 64): its per-token result depends on S alone. part: S(rows) * T * 25 floats.
int ds41_hc_mix_as(const void* h, const float* fn, const float* scale, const float* base, float* pre, float* post, float* comb,
                   float* part, int T, int rows, int D, float norm_eps, float eps, int iters, cudaStream_t st) {
  if (T < 1 || D % 2 || !hc_reg(rows, D)) return 1;
  const int S = hc_reg_slices(rows);
  hc_part_launch(h, fn, part, T, D, S, st);
  pdl_launch((hc_fin_kernel<false>), dim3((T + 3) / 4), dim3(128), 0, st, part, S, scale, base, pre, post, comb, T, D, norm_eps, eps, iters);
  return (int)cudaGetLastError();
}
int ds41_hc_mix(const void* h, const float* fn, const float* scale, const float* base, float* pre, float* post, float* comb,
                float* part, int T, int D, float norm_eps, float eps, int iters, cudaStream_t st) {
  if (T < 1 || D % 2) return 1;
  const int S = ds41_hc_slices(T, D);
  if (T > 16 && T <= 64 && D == ds41_columns::dim && S == ds41_columns::slices && hc_narrow(T, D)) {
    static const bool columns = [] {
      const char* p = std::getenv("DS41_HC_COLUMNS");
      return p && p[0] == '1' && !p[1];
    }();
    if (columns) {
      auto rc = pdl_launch(hc_column_kernel, dim3((T + 3) / 4, S), dim3(64), 0, st,
                           (const __nv_bfloat16*)h, fn, part, T);
      if (rc != cudaSuccess) return (int)rc;
      return (int)pdl_launch((hc_fin_kernel<true, true>), dim3(T), dim3(256), 0, st,
                             part, S, scale, base, pre, post, comb, T, D, norm_eps, eps, iters);
    }
  }
  if (hc_narrow(T, D)) pdl_launch((hc_part_kernel<1, 64>), dim3(dim3(T, S)), dim3(64), 0, st, (const __nv_bfloat16*)h, fn, part, T, D);
  else if (T <= 16) pdl_launch((hc_part_kernel<1>), dim3(dim3(T, S)), dim3(THREADS), 0, st, (const __nv_bfloat16*)h, fn, part, T, D);
  else if (hc_reg(T, D))   // many tokens: register-blocked, K split in S slices
    hc_part_launch(h, fn, part, T, D, S, st);
  else if (T <= 256) pdl_launch((hc_part_kernel<4>), dim3(dim3((T + 3) / 4, S)), dim3(THREADS), 0, st, (const __nv_bfloat16*)h, fn, part, T, D);
  else if (std::getenv("DS41_HC_TILED")) hc_part_tiled<<<(T + TT - 1) / TT, 256, 0, st>>>((const __nv_bfloat16*)h, fn, part, T, D);
  else pdl_launch((hc_part_kernel<4>), dim3(dim3((T + 3) / 4, S)), dim3(THREADS), 0, st, (const __nv_bfloat16*)h, fn, part, T, D);
  if (S > 8) pdl_launch((hc_fin_kernel<true>), dim3(T), dim3(1024), 0, st, part, S, scale, base, pre, post, comb, T, D, norm_eps, eps, iters);
  else pdl_launch((hc_fin_kernel<false>), dim3((T + 3) / 4), dim3(128), 0, st, part, S, scale, base, pre, post, comb, T, D, norm_eps, eps, iters);
  return (int)cudaGetLastError();
}
// tests / benches: DS41_PF_HC_S8 forced (0 / 1; -1: the environment again) and the fused kernel's shape (-1: the default)
void ds41_hc_test(int s8, int shape) { g_hc_s8 = s8; g_hc_fuse_shape = shape; }
int ds41_hc_expand12(const void* x, void* y, int T, cudaStream_t st) {
  if (T != 1024 && T != 1366) return 1;
  hc_expand12_kernel<<<dim3(T, 3), 256, 0, st>>>((const __nv_bfloat16*)x, (__nv_bfloat16*)y, T);
  return (int)cudaGetLastError();
}
// io bits: 1 reads a packed residual, 2 writes one, 4 defers one
// store, 8 replays that boundary, 16 reads a dictionary. Never use those
// buffers with the generic shaped or multi-input kernels.
// hc_post(_sum) + hc_pre with (post, comb, pre) of the hyper-connection being closed, then ds41_hc_mix_as of the result with
// (fn, scale, base) of the next one, in one pass over the streams: see hc_post_pre_part_kernel. x1 / x2 may be null. `rows`
// as in ds41_hc_mix_as. part: 8 * T * 25 floats. 1: not this path (nothing ran), 2: no shared memory.
int ds41_hc_boundary(const void* x0, const void* x1, const void* x2, const void* res, const float* post, const float* comb, const float* pre,
                     void* y, void* pre_out, const float* fn, const float* scale, const float* base, float* npre, float* npost, float* ncomb,
                     float* part, int T, int rows, int D, float norm_eps, float eps, int iters, int io,
                     const void* prior_x, const float* prior_post, const float* prior_comb, const int64_t* lookup, int width, cudaStream_t st) {
  if (T < 1 || !hc_s8() || !hc_reg(rows, D) || D % 128 || (x2 && !x1)) return 1;
  const void* x[3] = {x0, x1, x2};
  static const int env_shape = hc_env("DS41_PF_HC_SHAPE", 0);
  const int sh = g_hc_fuse_shape >= 0 ? g_hc_fuse_shape : env_shape;
  if ((io & 8) && !(prior_x && prior_post && prior_comb)) return 1;
  if ((io == 5) != (y == nullptr)) return 1;
  if ((io & 16) && (!lookup || ((uintptr_t)lookup & 7) || width <= 0 || width > (1<<20))) return 1;
  HcIndex idx{lookup, width};
  HcReplay prior{static_cast<const __nv_bfloat16*>(prior_x), prior_post, prior_comb};
  if (io && (sh || x1 || x2 || D != 5120 || (T != 1024 && T != 1366))) return 1;
#define HF(R, DK, NS) (x2 ? launch_hc_fuse<3, R, DK, NS>(x, res, post, comb, pre, fn, y, pre_out, part, T, D, st) \
                       : x1 ? launch_hc_fuse<2, R, DK, NS>(x, res, post, comb, pre, fn, y, pre_out, part, T, D, st) \
                            : launch_hc_fuse<1, R, DK, NS>(x, res, post, comb, pre, fn, y, pre_out, part, T, D, st))
  const int rc = io ? (T == 1024 ? launch_hc_packed<48>(io, x0, res, post, comb, pre, fn, y, pre_out, part, T, D, st, prior, idx)
                                 : launch_hc_packed<32>(io, x0, res, post, comb, pre, fn, y, pre_out, part, T, D, st, prior, idx))
               : sh == 1 ? HF(32, 32, 2) : sh == 2 ? HF(16, 32, 2) : sh == 3 ? HF(16, 32, 3)
               : (!x1 && !x2 && T >= 256) ? launch_hc_fuse_swz1(x0, res, post, comb, pre, fn, y, pre_out, part, T, D, st)
               : HF(16, 64, 2);
#undef HF
  if (rc) return rc;
  pdl_launch((hc_fin_kernel<false>), dim3((T + 3) / 4), dim3(128), 0, st, part, 8, scale, base, npre, npost, ncomb, T, D, norm_eps, eps, iters);
  return (int)cudaGetLastError();
}
static bool hc_vec_on() { static const bool on = !(std::getenv("DS41_HC_VEC") && std::getenv("DS41_HC_VEC")[0] == '0'); return on; }
int ds41_hc_pre(const void* h, const float* pre, void* out, int T, int D, cudaStream_t st) {
  if (hc_vec_on() && (D & 7) == 0) {
    const long long n = (long long)T * (D >> 3);
    pdl_launch(hc_pre_vec_kernel, dim3((unsigned)((n + 255) / 256)), dim3(256), 0, st, (const __nv_bfloat16*)h, pre, (__nv_bfloat16*)out, T, D);
    return (int)cudaGetLastError();
  }
  const long long n = (long long)T * D / 2;
  pdl_launch(hc_pre_kernel, dim3((unsigned)((n + 255) / 256)), dim3(256), 0, st, (const __nv_bfloat16*)h, pre, (__nv_bfloat16*)out, T, D);
  return (int)cudaGetLastError();
}
int ds41_hc_post(const void* x, const void* res, const float* post, const float* comb, void* y, int T, int D, cudaStream_t st) {
  if (hc_vec_on() && (D & 7) == 0) {
    const long long n = (long long)T * (D >> 3);
    pdl_launch((hc_post_vec_kernel<false>), dim3((unsigned)((n + 255) / 256)), dim3(256), 0, st,
               (const __nv_bfloat16*)x, (const __nv_bfloat16*)res, post, comb, (const float*)nullptr, (__nv_bfloat16*)y, (__nv_bfloat16*)nullptr, T, D);
    return (int)cudaGetLastError();
  }
  const long long n = (long long)T * D / 2;
  pdl_launch(hc_post_kernel, dim3((unsigned)((n + 255) / 256)), dim3(256), 0, st, (const __nv_bfloat16*)x, (const __nv_bfloat16*)res, post, comb, (__nv_bfloat16*)y, T, D);
  return (int)cudaGetLastError();
}
int ds41_hc_post_pre(const void* x, const void* res, const float* post, const float* comb, const float* pre, void* y, void* pre_out, int T, int D, cudaStream_t st) {
  if (hc_vec_on() && (D & 7) == 0) {
    const long long n = (long long)T * (D >> 3);
    pdl_launch((hc_post_vec_kernel<true>), dim3((unsigned)((n + 255) / 256)), dim3(256), 0, st,
               (const __nv_bfloat16*)x, (const __nv_bfloat16*)res, post, comb, pre, (__nv_bfloat16*)y, (__nv_bfloat16*)pre_out, T, D);
    return (int)cudaGetLastError();
  }
  int rc = ds41_hc_post(x, res, post, comb, y, T, D, st);
  return rc ? rc : ds41_hc_pre(y, pre, pre_out, T, D, st);
}
int ds41_hc_post_pre_sum(const void* x0, const void* x1, const void* x2, const void* res, const float* post, const float* comb, const float* pre,
                         void* y, void* pre_out, int T, int D, cudaStream_t st) {
  if ((D & 7) != 0) return 1;
  const long long n = (long long)T * (D >> 3);
  if (x2) pdl_launch((hc_post_pre_sum_vec_kernel<3>), dim3((unsigned)((n + 255) / 256)), dim3(256), 0, st,
                     (const __nv_bfloat16*)x0, (const __nv_bfloat16*)x1, (const __nv_bfloat16*)x2,
                     (const __nv_bfloat16*)res, post, comb, pre, (__nv_bfloat16*)y, (__nv_bfloat16*)pre_out, T, D);
  else pdl_launch((hc_post_pre_sum_vec_kernel<2>), dim3((unsigned)((n + 255) / 256)), dim3(256), 0, st,
                  (const __nv_bfloat16*)x0, (const __nv_bfloat16*)x1, (const __nv_bfloat16*)nullptr,
                  (const __nv_bfloat16*)res, post, comb, pre, (__nv_bfloat16*)y, (__nv_bfloat16*)pre_out, T, D);
  return (int)cudaGetLastError();
}
}
