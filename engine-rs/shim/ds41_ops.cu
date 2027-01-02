// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// DeepSeek-V4.1-Flash small fused ops (docs/07 D4), replacing chains of libtorch elementwise kernels in decode:
// ds41_rms_norm: y = bf16(w * (x * rsqrt(mean(x^2) + eps))) per row, FP32 math (ops.rs rms_norm; BF16 x and w).
// ds41_rope: rotate the last rd dims of every row [n, H, d] (BF16) as adjacent complex pairs by pos[i] * freqs[j]
//   (cos/sin in FP32 like Rope::at), products and sums rounded separately like the libtorch expression
//   re*c - im*s, re*s + im*c (inverse: s -> -s); the first d - rd dims are copied. Out of place.
#include "ds41_pdl.cuh"
#include "gumbel.cuh"
#include "ablate_clamp.cuh"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
__global__ void rms_norm_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w, __nv_bfloat16* __restrict__ y,
                                int n, float eps) {
  pdl_entry();
  const __nv_bfloat16* xr = x + (long long)blockIdx.x * n;
  __nv_bfloat16* yr = y + (long long)blockIdx.x * n;
  float s = 0.f;
  for (int i = threadIdx.x; i < n; i += blockDim.x) { const float v = __bfloat162float(xr[i]); s += v * v; }
  __shared__ float red[32];
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
  __syncthreads();
  if (threadIdx.x < 32) {
    float v = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.f;
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (threadIdx.x == 0) red[0] = rsqrtf(v / n + eps);
  }
  __syncthreads();
  const float r = red[0];
  for (int i = threadIdx.x; i < n; i += blockDim.x)
    yr[i] = __float2bfloat16(__fmul_rn(__bfloat162float(w[i]), __fmul_rn(__bfloat162float(xr[i]), r)));
}

// rms_norm for n % 8 == 0, n <= 8 * 2 * 512: every thread keeps up to two 8-element vectors of the row in registers
// (one read of x; the generic kernel above reads it twice), 16-byte loads and stores. With a clamp (docs/abliteration.md
// §3, the GLM FUSE=2 approach): the row's normalized fp32 values are clamped in registers before the BF16 store --
// per-thread partial dots c_j = z . d_j, the block reduction + count gate of shim/ablate_clamp.cuh, then the update
// subtracted on a second (L2-cached) read of d. Zero extra kernels, no fp32 round-trip of z; cl.d == null is the
// original kernel (same fmuls, same rounding).
__global__ void rms_norm_vec_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w, __nv_bfloat16* __restrict__ y,
                                    int n, float eps, SparkClamp cl) {
  pdl_entry();
  const int nv = n / 8;
  const uint4* xr = reinterpret_cast<const uint4*>(x + (long long)blockIdx.x * n);
  uint4* yr = reinterpret_cast<uint4*>(y + (long long)blockIdx.x * n);
  uint4 v[2];
  float s = 0.f;
#pragma unroll
  for (int u = 0; u < 2; ++u) {
    const int i = threadIdx.x + u * blockDim.x;
    v[u] = i < nv ? xr[i] : make_uint4(0, 0, 0, 0);
    const __nv_bfloat16* e = reinterpret_cast<const __nv_bfloat16*>(&v[u]);
#pragma unroll
    for (int j = 0; j < 8; ++j) { const float f = __bfloat162float(e[j]); s += f * f; }
  }
  __shared__ float red[32];
  __shared__ float cred[SPARK_CLAMP_MAX_K * 32];
  __shared__ float ce[SPARK_CLAMP_MAX_K];
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
  __syncthreads();
  if (threadIdx.x < 32) {
    float t = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.f;
    for (int o = 16; o; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
    if (threadIdx.x == 0) red[0] = rsqrtf(t / n + eps);
  }
  __syncthreads();
  const float r = red[0];
  float acc[SPARK_CLAMP_MAX_K];
  float zf[2][8];
#pragma unroll
  for (int j = 0; j < SPARK_CLAMP_MAX_K; ++j) acc[j] = 0.f;
#pragma unroll
  for (int u = 0; u < 2; ++u) {
    const int i = threadIdx.x + u * blockDim.x;
    const bool live = i < nv;
    const uint4 wv = live ? reinterpret_cast<const uint4*>(w)[i] : make_uint4(0, 0, 0, 0);
    const __nv_bfloat16* e = reinterpret_cast<const __nv_bfloat16*>(&v[u]);
    const __nv_bfloat16* we = reinterpret_cast<const __nv_bfloat16*>(&wv);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float z = live ? __fmul_rn(__bfloat162float(we[j]), __fmul_rn(__bfloat162float(e[j]), r)) : 0.f;
      zf[u][j] = z;
      if (live && cl.d) {
#pragma unroll
        for (int q = 0; q < SPARK_CLAMP_MAX_K; ++q) if (q < cl.k) acc[q] += z * __ldg(cl.d + (long long)q * n + i * 8 + j);
      }
    }
  }
  if (cl.d) spark_clamp_reduce(cl, acc, cred, ce, blockIdx.x);   // contains __syncthreads; uniform (cl.d is block-uniform)
#pragma unroll
  for (int u = 0; u < 2; ++u) {
    const int i = threadIdx.x + u * blockDim.x;
    if (i >= nv) break;
    uint4 o; __nv_bfloat16* oe = reinterpret_cast<__nv_bfloat16*>(&o);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      float z = zf[u][j];
      if (cl.d) {
#pragma unroll
        for (int q = 0; q < SPARK_CLAMP_MAX_K; ++q) if (q < cl.k) z -= ce[q] * __ldg(cl.d + (long long)q * n + i * 8 + j);
      }
      oe[j] = __float2bfloat16(z);
    }
    yr[i] = o;
  }
}

// The clamped sublayer norm for decode-sized calls (DS41_RMS_CLP, default on): rms_norm_vec_kernel (R = 1) /
// rms_norm_cl2_kernel (R = 2) with the k <= KM clamp directions and w loaded into registers (16-byte loads) before the
// PDL wait -- they are constants -- instead of 2 x 16 x k scalar loads per thread inside the dot and update loops (a
// chain of L2 round trips: 14-16 us for one row, on the critical path twice per layer). Per row the same arithmetic in
// the same order and expression forms (sums of squares, reductions, acc[q] += z * d in (u, j, q) order, block reduction
// + count gate row by row, z -= e[q] * d, roundings): bitwise both kernels (ds41-kernel-test).
template <int KM, int R>
__global__ void __launch_bounds__(320) rms_norm_clp_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
                                                           __nv_bfloat16* __restrict__ y, int rows, int n, float eps, SparkClamp cl) {
  pdl_trigger();
  const int nv = n / 8;
  float dv[KM][2][8];
  uint4 wv[2];
#pragma unroll
  for (int u = 0; u < 2; ++u) {
    const int i = threadIdx.x + u * blockDim.x;
    const bool live = i < nv;
    wv[u] = live ? __ldg(reinterpret_cast<const uint4*>(w) + i) : make_uint4(0, 0, 0, 0);
#pragma unroll
    for (int q = 0; q < KM; ++q) {
      float4 a = make_float4(0.f, 0.f, 0.f, 0.f), b = a;
      if (live && q < cl.k) { a = __ldg(reinterpret_cast<const float4*>(cl.d + (long long)q * n + i * 8)); b = __ldg(reinterpret_cast<const float4*>(cl.d + (long long)q * n + i * 8 + 4)); }
      dv[q][u][0] = a.x; dv[q][u][1] = a.y; dv[q][u][2] = a.z; dv[q][u][3] = a.w; dv[q][u][4] = b.x; dv[q][u][5] = b.y; dv[q][u][6] = b.z; dv[q][u][7] = b.w;
    }
  }
  pdl_wait();
  const int r0 = blockIdx.x * R;
  uint4 v[R][2];
  float s[R];
#pragma unroll
  for (int rr = 0; rr < R; ++rr) {
    const int row = (r0 + rr < rows) ? r0 + rr : r0;
    const uint4* xr = reinterpret_cast<const uint4*>(x + (long long)row * n);
    s[rr] = 0.f;
#pragma unroll
    for (int u = 0; u < 2; ++u) { const int i = threadIdx.x + u * blockDim.x; v[rr][u] = i < nv ? xr[i] : make_uint4(0, 0, 0, 0); }
  }
#pragma unroll
  for (int u = 0; u < 2; ++u)
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
      for (int rr = 0; rr < R; ++rr) { const float f = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(&v[rr][u])[j]); s[rr] += f * f; }
  __shared__ float red[R][32];
  __shared__ float cred[SPARK_CLAMP_MAX_K * 32];
  __shared__ float ce[SPARK_CLAMP_MAX_K];
  for (int o = 16; o; o >>= 1)
#pragma unroll
    for (int rr = 0; rr < R; ++rr) s[rr] += __shfl_xor_sync(0xffffffffu, s[rr], o);
  if ((threadIdx.x & 31) == 0)
#pragma unroll
    for (int rr = 0; rr < R; ++rr) red[rr][threadIdx.x >> 5] = s[rr];
  __syncthreads();
  if (threadIdx.x < 32) {
    float t[R];
#pragma unroll
    for (int rr = 0; rr < R; ++rr) t[rr] = threadIdx.x < (blockDim.x >> 5) ? red[rr][threadIdx.x] : 0.f;
    for (int o = 16; o; o >>= 1)
#pragma unroll
      for (int rr = 0; rr < R; ++rr) t[rr] += __shfl_xor_sync(0xffffffffu, t[rr], o);
    __syncwarp();
    if (threadIdx.x == 0)
#pragma unroll
      for (int rr = 0; rr < R; ++rr) red[rr][0] = rsqrtf(t[rr] / n + eps);
  }
  __syncthreads();
  float rr_[R];
#pragma unroll
  for (int rr = 0; rr < R; ++rr) rr_[rr] = red[rr][0];
  float acc[R][KM];
  float zf[R][2][8];
#pragma unroll
  for (int rr = 0; rr < R; ++rr)
#pragma unroll
    for (int q = 0; q < KM; ++q) acc[rr][q] = 0.f;
#pragma unroll
  for (int u = 0; u < 2; ++u) {
    const int i = threadIdx.x + u * blockDim.x;
    const bool live = i < nv;
    const __nv_bfloat16* we = reinterpret_cast<const __nv_bfloat16*>(&wv[u]);
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
      for (int rr = 0; rr < R; ++rr) {
        const float z = live ? __fmul_rn(__bfloat162float(we[j]), __fmul_rn(__bfloat162float(reinterpret_cast<const __nv_bfloat16*>(&v[rr][u])[j]), rr_[rr])) : 0.f;
        zf[rr][u][j] = z;
#pragma unroll
        for (int q = 0; q < KM; ++q) if (q < cl.k) acc[rr][q] += z * dv[q][u][j];
      }
  }
  float e[R][KM];
#pragma unroll
  for (int rr = 0; rr < R; ++rr) {
    if (rr > 0 && r0 + rr >= rows) { for (int q = 0; q < KM; ++q) e[rr][q] = 0.f; continue; }
    spark_clamp_reduce(cl, acc[rr], cred, ce, r0 + rr);
#pragma unroll
    for (int q = 0; q < KM; ++q) e[rr][q] = q < cl.k ? ce[q] : 0.f;
    if (R > 1) __syncthreads();   // ce is rewritten by the next row's reduction
  }
#pragma unroll
  for (int rr = 0; rr < R; ++rr) {
    if (r0 + rr >= rows) break;
    uint4* yr = reinterpret_cast<uint4*>(y + (long long)(r0 + rr) * n);
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int i = threadIdx.x + u * blockDim.x;
      if (i >= nv) break;
      uint4 o; __nv_bfloat16* oe = reinterpret_cast<__nv_bfloat16*>(&o);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        float z = zf[rr][u][j];
#pragma unroll
        for (int q = 0; q < KM; ++q) if (q < cl.k) z -= e[rr][q] * dv[q][u][j];
        oe[j] = __float2bfloat16(z);
      }
      yr[i] = o;
    }
  }
}

// rms_norm_vec_kernel with a clamp of at most KM directions for two rows per CTA (DS41_RMS_CL2, default on): each
// direction element read once for both rows (the clamp's d reads, not x, dominated: 2 x K x n FP32 per row). Per row
// exactly rms_norm_vec_kernel's arithmetic: the same thread -> element mapping, sums of squares, reductions, partial
// dots in (u, j) order, block reduction + count gate (row by row), updates and roundings.
template <int KM>
__global__ void rms_norm_cl2_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w, __nv_bfloat16* __restrict__ y,
                                    int rows, int n, float eps, SparkClamp cl) {
  pdl_entry();
  const int nv = n / 8;
  const int r0 = blockIdx.x * 2;
  const bool has1 = r0 + 1 < rows;
  const uint4* xr0 = reinterpret_cast<const uint4*>(x + (long long)r0 * n);
  const uint4* xr1 = reinterpret_cast<const uint4*>(x + (long long)(has1 ? r0 + 1 : r0) * n);
  uint4 v0[2], v1[2];
  float s0 = 0.f, s1 = 0.f;
#pragma unroll
  for (int u = 0; u < 2; ++u) {
    const int i = threadIdx.x + u * blockDim.x;
    v0[u] = i < nv ? xr0[i] : make_uint4(0, 0, 0, 0);
    v1[u] = i < nv ? xr1[i] : make_uint4(0, 0, 0, 0);
    const __nv_bfloat16* e0 = reinterpret_cast<const __nv_bfloat16*>(&v0[u]);
    const __nv_bfloat16* e1 = reinterpret_cast<const __nv_bfloat16*>(&v1[u]);
#pragma unroll
    for (int j = 0; j < 8; ++j) { const float f0 = __bfloat162float(e0[j]); s0 += f0 * f0; const float f1 = __bfloat162float(e1[j]); s1 += f1 * f1; }
  }
  __shared__ float red[2][32];
  __shared__ float cred[SPARK_CLAMP_MAX_K * 32];
  __shared__ float ce[SPARK_CLAMP_MAX_K];
  for (int o = 16; o; o >>= 1) { s0 += __shfl_xor_sync(0xffffffffu, s0, o); s1 += __shfl_xor_sync(0xffffffffu, s1, o); }
  if ((threadIdx.x & 31) == 0) { red[0][threadIdx.x >> 5] = s0; red[1][threadIdx.x >> 5] = s1; }
  __syncthreads();
  if (threadIdx.x < 32) {
    float t0 = threadIdx.x < (blockDim.x >> 5) ? red[0][threadIdx.x] : 0.f, t1 = threadIdx.x < (blockDim.x >> 5) ? red[1][threadIdx.x] : 0.f;
    for (int o = 16; o; o >>= 1) { t0 += __shfl_xor_sync(0xffffffffu, t0, o); t1 += __shfl_xor_sync(0xffffffffu, t1, o); }
    __syncwarp();
    if (threadIdx.x == 0) { red[0][0] = rsqrtf(t0 / n + eps); red[1][0] = rsqrtf(t1 / n + eps); }
  }
  __syncthreads();
  const float rr0 = red[0][0], rr1 = red[1][0];
  float acc0[KM], acc1[KM];
  float zf0[2][8], zf1[2][8];
#pragma unroll
  for (int j = 0; j < KM; ++j) acc0[j] = acc1[j] = 0.f;
#pragma unroll
  for (int u = 0; u < 2; ++u) {
    const int i = threadIdx.x + u * blockDim.x;
    const bool live = i < nv;
    const uint4 wv = live ? reinterpret_cast<const uint4*>(w)[i] : make_uint4(0, 0, 0, 0);
    const __nv_bfloat16* e0 = reinterpret_cast<const __nv_bfloat16*>(&v0[u]);
    const __nv_bfloat16* e1 = reinterpret_cast<const __nv_bfloat16*>(&v1[u]);
    const __nv_bfloat16* we = reinterpret_cast<const __nv_bfloat16*>(&wv);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float z0 = live ? __fmul_rn(__bfloat162float(we[j]), __fmul_rn(__bfloat162float(e0[j]), rr0)) : 0.f;
      const float z1 = live ? __fmul_rn(__bfloat162float(we[j]), __fmul_rn(__bfloat162float(e1[j]), rr1)) : 0.f;
      zf0[u][j] = z0; zf1[u][j] = z1;
#pragma unroll
      for (int q = 0; q < KM; ++q) if (live && q < cl.k) { const float dv = __ldg(cl.d + (long long)q * n + i * 8 + j); acc0[q] += z0 * dv; acc1[q] += z1 * dv; }
    }
  }
  float ce0[KM], ce1[KM];
  spark_clamp_reduce(cl, acc0, cred, ce, r0);
#pragma unroll
  for (int q = 0; q < KM; ++q) ce0[q] = q < cl.k ? ce[q] : 0.f;
  if (has1) {
    spark_clamp_reduce(cl, acc1, cred, ce, r0 + 1);
#pragma unroll
    for (int q = 0; q < KM; ++q) ce1[q] = q < cl.k ? ce[q] : 0.f;
  }
  uint4* yr0 = reinterpret_cast<uint4*>(y + (long long)r0 * n);
  uint4* yr1 = reinterpret_cast<uint4*>(y + (long long)(r0 + 1) * n);
#pragma unroll
  for (int u = 0; u < 2; ++u) {
    const int i = threadIdx.x + u * blockDim.x;
    if (i >= nv) break;
    uint4 o0, o1; __nv_bfloat16* oe0 = reinterpret_cast<__nv_bfloat16*>(&o0); __nv_bfloat16* oe1 = reinterpret_cast<__nv_bfloat16*>(&o1);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      float z0 = zf0[u][j], z1 = zf1[u][j];
#pragma unroll
      for (int q = 0; q < KM; ++q) if (q < cl.k) { const float dv = __ldg(cl.d + (long long)q * n + i * 8 + j); z0 -= ce0[q] * dv; z1 -= ce1[q] * dv; }
      oe0[j] = __float2bfloat16(z0); oe1[j] = __float2bfloat16(z1);
    }
    yr0[i] = o0;
    if (has1) yr1[i] = o1;
  }
}


// The prefill clamp has three directions. Use one row per CTA and keep
// their 48 coefficients per thread until the gate is known. The lane,
// warp and cross-warp reduction trees are identical to rms_norm_cl2_q8.
// Consume the rows from the end, where the producer left cache lines.
namespace rms3 {
__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
  for (int d = 16; d; d >>= 1) x += __shfl_xor_sync(0xffffffffu, x, d);
  return x;
}

template<bool Write>
__global__ __launch_bounds__(320) void norm_q8(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y, uint8_t* __restrict__ yq, uint8_t* __restrict__ ys,
    int rows, float eps, SparkClamp cl) {
  constexpr int N = 5120, W = 320, K = 3;
  pdl_entry();
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  const int row = (int)gridDim.x - 1 - (int)blockIdx.x;
  const int base = row * (N / 8);
  const bool live = row < rows;
  __shared__ float sums[10], inv, partial[K][10], excess[K];
  uint4 xx[2];
#pragma unroll
  for (int u = 0; u < 2; ++u)
    xx[u] = live ? reinterpret_cast<const uint4*>(x)[base + t + u * W] : make_uint4(0, 0, 0, 0);
  float s = 0.f;
#pragma unroll
  for (int u = 0; u < 2; ++u) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      float a = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(&xx[u])[j]);
      s += a * a;
    }
  }
  s = warp_sum(s);
  if (lane == 0) sums[warp] = s;
  __syncthreads();
  if (!warp) {
    const float sum = warp_sum(lane < 10 ? sums[lane] : 0.f);
    if (!lane) inv = rsqrtf(sum / N + eps);
  }
  __syncthreads();
  float z[2][8], acc[K] = {};
  float4 dirs[2][K][2];
#pragma unroll
  for (int u = 0; u < 2; ++u) {
    const int i = t + u * W;
    const uint4 ww = reinterpret_cast<const uint4*>(w)[i];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float a = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(&xx[u])[j]);
      const float b = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(&ww)[j]);
      z[u][j] = __fmul_rn(b, __fmul_rn(a, inv));
    }
#pragma unroll
    for (int k = 0; k < K; ++k) {
#pragma unroll
      for (int f = 0; f < 2; ++f) {
        float4 d = __ldg(reinterpret_cast<const float4*>(cl.d + k * N + i * 8) + f);
        dirs[u][k][f] = d;
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[k] += z[u][4 * f + j] * reinterpret_cast<const float*>(&d)[j];
      }
    }
  }
#pragma unroll
  for (int k = 0; k < K; ++k) {
    const float p = warp_sum(acc[k]);
    if (!lane) partial[k][warp] = p;
  }
  __syncthreads();
  if (!warp && live) {
    float e[K];
    bool hit = false;
#pragma unroll
    for (int k = 0; k < K; ++k) {
      const float c = warp_sum(lane < 10 ? partial[k][lane] : 0.f);
      if (!lane) {
        hit |= c > cl.tau[k] || c < cl.lo[k];
        e[k] = spark_clamp_excess(cl, k, c);
      }
    }
    if (!lane) {
      bool allow = true;
      if (cl.count) {
        const int count = (cl.reset ? 0 : cl.count[row]) + static_cast<int>(hit);
        cl.count[row] = count;
        allow = count >= cl.min;
      }
#pragma unroll
      for (int k = 0; k < K; ++k) excess[k] = allow ? e[k] : 0.f;
    }
  }
  __syncthreads();
#pragma unroll
  for (int u = 0; u < 2; ++u) {
    const int ix = base + t + u * W;
    if (live) {
      // Keep zero products, signed zeros and the original subtraction order.
#pragma unroll
      for (int k = 0; k < K; ++k) {
#pragma unroll
        for (int j = 0; j < 8; ++j)
          z[u][j] -= excess[k] * reinterpret_cast<const float*>(&dirs[u][k][j / 4])[j & 3];
      }
    }
    float v[8], a = 0.f;
    uint4 b;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const __nv_bfloat16 h = __float2bfloat16(live ? z[u][j] : 0.f);
      reinterpret_cast<__nv_bfloat16*>(&b)[j] = h;
      v[j] = __bfloat162float(h);
      a = fmaxf(a, fabsf(v[j]));
    }
    if constexpr (Write) reinterpret_cast<uint4*>(y)[ix] = b;
    a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 1));
    a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 2));
    const unsigned bits = __float_as_uint(fmaxf(a, 1.e-4f) * (1.f / 448.f));
    const unsigned e = ((bits >> 23) & 255u) + ((bits & 0x7fffff) != 0);
    // s is a positive power of two or +Inf. Its reciprocal is exact,
    // including the subnormal at e=254. This file is built without FTZ.
    const float ri = __frcp_rn(__uint_as_float(e << 23));
    uint2 result;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float a0 = fminf(fmaxf(__fmul_rn(v[2*j], ri), -448.f), 448.f);
      const float a1 = fminf(fmaxf(__fmul_rn(v[2*j+1], ri), -448.f), 448.f);
      reinterpret_cast<uint16_t*>(&result)[j] = __nv_fp8x2_e4m3(make_float2(a0, a1)).__x;
    }
    reinterpret_cast<uint2*>(yq)[ix] = result;
    if ((lane & 3) == 0) ys[ix >> 2] = static_cast<uint8_t>(e);
  }
}
} // namespace rms3

// Fused rms_norm_cl2 + MXFP8 act_quant_fp8 (DS41_NORM_Q8=1): exact bitwise match to rms_norm_cl2_kernel followed by
// act_quant_fp8_kernel. When WRITE_Y=true also writes BF16 y (for FfnQ8 where router still reads BF16); when WRITE_Y=false
// skips BF16 write (for attn_norm -> qakv). Handles pad_rows >= rows by writing zero-quantized tail rows.
template <int KM, bool WRITE_Y>
__global__ void rms_norm_cl2_q8_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
                                       __nv_bfloat16* __restrict__ y, uint8_t* __restrict__ yq, uint8_t* __restrict__ ys,
                                       int rows, int pad_rows, int n, float eps, SparkClamp cl) {
  pdl_entry();
  const int nv = n / 8;
  const int r0 = blockIdx.x * 2;
  const bool live0 = r0 < rows, live1 = r0 + 1 < rows;
  const bool pad0 = !live0 && r0 < pad_rows, pad1 = !live1 && (r0 + 1) < pad_rows;
  if (!live0 && !live1 && !pad0 && !pad1) return;
  const uint4* xr0 = reinterpret_cast<const uint4*>(x + (long long)(live0 ? r0 : 0) * n);
  const uint4* xr1 = reinterpret_cast<const uint4*>(x + (long long)(live1 ? r0 + 1 : 0) * n);
  uint4 v0[2], v1[2];
  float s0 = 0.f, s1 = 0.f;
  if (live0 || live1) {
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int i = threadIdx.x + u * blockDim.x;
      v0[u] = (live0 && i < nv) ? xr0[i] : make_uint4(0, 0, 0, 0);
      v1[u] = (live1 && i < nv) ? xr1[i] : make_uint4(0, 0, 0, 0);
      const __nv_bfloat16* e0 = reinterpret_cast<const __nv_bfloat16*>(&v0[u]);
      const __nv_bfloat16* e1 = reinterpret_cast<const __nv_bfloat16*>(&v1[u]);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float f0 = __bfloat162float(e0[j]); s0 += f0 * f0;
        const float f1 = __bfloat162float(e1[j]); s1 += f1 * f1;
      }
    }
  }
  __shared__ float red[2][32];
  __shared__ float cred[SPARK_CLAMP_MAX_K * 32];
  __shared__ float ce[SPARK_CLAMP_MAX_K];
  for (int o = 16; o; o >>= 1) { s0 += __shfl_xor_sync(0xffffffffu, s0, o); s1 += __shfl_xor_sync(0xffffffffu, s1, o); }
  if ((threadIdx.x & 31) == 0) { red[0][threadIdx.x >> 5] = s0; red[1][threadIdx.x >> 5] = s1; }
  __syncthreads();
  if (threadIdx.x < 32) {
    float t0 = threadIdx.x < (blockDim.x >> 5) ? red[0][threadIdx.x] : 0.f;
    float t1 = threadIdx.x < (blockDim.x >> 5) ? red[1][threadIdx.x] : 0.f;
    for (int o = 16; o; o >>= 1) { t0 += __shfl_xor_sync(0xffffffffu, t0, o); t1 += __shfl_xor_sync(0xffffffffu, t1, o); }
    __syncwarp();
    if (threadIdx.x == 0) { red[0][0] = rsqrtf(t0 / n + eps); red[1][0] = rsqrtf(t1 / n + eps); }
  }
  __syncthreads();
  const float rr0 = red[0][0], rr1 = red[1][0];
  float acc0[KM], acc1[KM];
  float zf0[2][8], zf1[2][8];
#pragma unroll
  for (int j = 0; j < KM; ++j) acc0[j] = acc1[j] = 0.f;
  if (live0 || live1) {
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int i = threadIdx.x + u * blockDim.x;
      const bool live = i < nv;
      const uint4 wv = live ? reinterpret_cast<const uint4*>(w)[i] : make_uint4(0, 0, 0, 0);
      const __nv_bfloat16* e0 = reinterpret_cast<const __nv_bfloat16*>(&v0[u]);
      const __nv_bfloat16* e1 = reinterpret_cast<const __nv_bfloat16*>(&v1[u]);
      const __nv_bfloat16* we = reinterpret_cast<const __nv_bfloat16*>(&wv);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float z0 = (live && live0) ? __fmul_rn(__bfloat162float(we[j]), __fmul_rn(__bfloat162float(e0[j]), rr0)) : 0.f;
        const float z1 = (live && live1) ? __fmul_rn(__bfloat162float(we[j]), __fmul_rn(__bfloat162float(e1[j]), rr1)) : 0.f;
        zf0[u][j] = z0; zf1[u][j] = z1;
#pragma unroll
        for (int q = 0; q < KM; ++q) if (live && q < cl.k) { const float dv = __ldg(cl.d + (long long)q * n + i * 8 + j); acc0[q] += z0 * dv; acc1[q] += z1 * dv; }
      }
    }
  }
  float ce0[KM], ce1[KM];
#pragma unroll
  for (int q = 0; q < KM; ++q) ce0[q] = ce1[q] = 0.f;
  if (cl.k > 0) {
    if (live0) {
      spark_clamp_reduce(cl, acc0, cred, ce, r0);
#pragma unroll
      for (int q = 0; q < KM; ++q) ce0[q] = q < cl.k ? ce[q] : 0.f;
    }
    if (live1) {
      spark_clamp_reduce(cl, acc1, cred, ce, r0 + 1);
#pragma unroll
      for (int q = 0; q < KM; ++q) ce1[q] = q < cl.k ? ce[q] : 0.f;
    }
  }
  auto emit_q8 = [&](int row, bool is_live, float (&zf)[2][8], const float (&ceq)[KM]) {
    uint4* yr = WRITE_Y ? reinterpret_cast<uint4*>(y + (long long)row * n) : nullptr;
    uint8_t* yqr = yq + (long long)row * n;
    uint8_t* ysr = ys + (long long)row * (n / 32);
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int i = threadIdx.x + u * blockDim.x;
      if (i >= nv) break;
      uint4 o = make_uint4(0, 0, 0, 0);
      __nv_bfloat16* oe = reinterpret_cast<__nv_bfloat16*>(&o);
      float vf[8];
      float am = 0.f;
      if (is_live) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          float z = zf[u][j];
#pragma unroll
          for (int q = 0; q < KM; ++q) if (q < cl.k) { z -= ceq[q] * __ldg(cl.d + (long long)q * n + i * 8 + j); }
          oe[j] = __float2bfloat16(z);
          vf[j] = __bfloat162float(oe[j]);
          am = fmaxf(am, fabsf(vf[j]));
        }
      } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) vf[j] = 0.f;
      }
      if constexpr (WRITE_Y) yr[i] = o;
      am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
      am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
      const float amc = fmaxf(am, 1e-4f);
      const unsigned bits = __float_as_uint(amc * (1.0f / 448.0f));
      const uint32_t e = (unsigned)((int)((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0));
      const float sc = __uint_as_float(e << 23);
      uint8_t qb[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) qb[j] = __nv_fp8_e4m3(fminf(fmaxf(vf[j] / sc, -448.f), 448.f)).__x;
      *reinterpret_cast<uint2*>(yqr + i * 8) = *reinterpret_cast<const uint2*>(qb);
      if ((threadIdx.x & 3) == 0) ysr[i >> 2] = (uint8_t)e;
    }
  };
  if (live0 || pad0) emit_q8(r0, live0, zf0, ce0);
  if (live1 || pad1) emit_q8(r0 + 1, live1, zf1, ce1);
}

// Fast 1-CTA-per-row fused rms_norm + MXFP8 act_quant_fp8 for decode/verify (rows <= 32 or strided x_ld != n).
// Full SM occupancy across small batch sizes, zero clamp register pressure when HAS_CLAMP=false, and supports
// 16-byte-aligned strided 2D slices (e.g., qakv.narrow(1, 0, 1280)) without a contiguous() copy.
// 100% bitwise identical to rms_norm_vec_kernel followed by act_quant_fp8_kernel.
template <bool HAS_CLAMP, int KM, bool WRITE_Y, int SHARE = 0>
__global__ void rms_norm_q8_1row_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
                                        __nv_bfloat16* __restrict__ y, uint8_t* __restrict__ yq, uint8_t* __restrict__ ys,
                                        int rows, int pad_rows, int n, int x_ld, float eps, SparkClamp cl) {
  pdl_entry();
  const int row = blockIdx.x;
  if (row >= pad_rows) return;
  const int nv = n / 8;
  const bool is_live = row < rows;
  uint4 v[2];
  float s = 0.f;
  if (is_live) {
    const uint4* xr = reinterpret_cast<const uint4*>(x + (long long)row * x_ld);
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int i = threadIdx.x + u * blockDim.x;
      // AG is [rank, row, share]. Only the address changes, never the logical
      // vector index or the original lane's order of accumulation.
      int offset = i;
      if constexpr (SHARE != 0) offset += (i / (SHARE / 8)) * ((rows - 1) * (SHARE / 8));
      v[u] = i < nv ? xr[offset] : make_uint4(0, 0, 0, 0);
      const __nv_bfloat16* e = reinterpret_cast<const __nv_bfloat16*>(&v[u]);
#pragma unroll
      for (int j = 0; j < 8; ++j) { const float f = __bfloat162float(e[j]); s += f * f; }
    }
  }
  __shared__ float red[32];
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
  __syncthreads();
  if (threadIdx.x < 32) {
    float t = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.f;
    for (int o = 16; o; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
    if (threadIdx.x == 0) red[0] = rsqrtf(t / n + eps);
  }
  __syncthreads();
  const float rr = red[0];
  float zf[2][8];
  float ceq[HAS_CLAMP ? KM : 1];
  if constexpr (HAS_CLAMP) {
    __shared__ float cred[SPARK_CLAMP_MAX_K * 32];
    __shared__ float ce[SPARK_CLAMP_MAX_K];
    float acc[KM];
#pragma unroll
    for (int q = 0; q < KM; ++q) { acc[q] = 0.f; ceq[q] = 0.f; }
    if (is_live) {
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int i = threadIdx.x + u * blockDim.x;
        const bool live = i < nv;
        const uint4 wv = live ? reinterpret_cast<const uint4*>(w)[i] : make_uint4(0, 0, 0, 0);
        const __nv_bfloat16* e = reinterpret_cast<const __nv_bfloat16*>(&v[u]);
        const __nv_bfloat16* we = reinterpret_cast<const __nv_bfloat16*>(&wv);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          zf[u][j] = live ? __fmul_rn(__bfloat162float(we[j]), __fmul_rn(__bfloat162float(e[j]), rr)) : 0.f;
        }
        if (live) {
#pragma unroll
          for (int q = 0; q < KM; ++q) if (q < cl.k) {
            const float4* d4 = reinterpret_cast<const float4*>(cl.d + (long long)q * n);
            const float4 a4 = __ldg(d4 + i * 2);
            const float4 b4 = __ldg(d4 + i * 2 + 1);
            acc[q] += zf[u][0] * a4.x; acc[q] += zf[u][1] * a4.y; acc[q] += zf[u][2] * a4.z; acc[q] += zf[u][3] * a4.w;
            acc[q] += zf[u][4] * b4.x; acc[q] += zf[u][5] * b4.y; acc[q] += zf[u][6] * b4.z; acc[q] += zf[u][7] * b4.w;
          }
        }
      }
      spark_clamp_reduce(cl, acc, cred, ce, row);
#pragma unroll
      for (int q = 0; q < KM; ++q) ceq[q] = q < cl.k ? ce[q] : 0.f;
    }
  } else {
    ceq[0] = 0.f;
  }
  bool any_ce = false;
  if constexpr (HAS_CLAMP) {
#pragma unroll
    for (int q = 0; q < KM; ++q) if (q < cl.k && ceq[q] != 0.f) any_ce = true;
  }
  uint4* yr = WRITE_Y ? reinterpret_cast<uint4*>(y + (long long)row * n) : nullptr;
  uint8_t* yqr = yq + (long long)row * n;
  uint8_t* ysr = ys + (long long)row * (n / 32);
#pragma unroll
  for (int u = 0; u < 2; ++u) {
    const int i = threadIdx.x + u * blockDim.x;
    if (i >= nv) break;
    uint4 o = make_uint4(0, 0, 0, 0);
    __nv_bfloat16* oe = reinterpret_cast<__nv_bfloat16*>(&o);
    float vf[8];
    float am = 0.f;
    if (is_live) {
      if constexpr (HAS_CLAMP) {
        if (any_ce) {
          float zz[8];
#pragma unroll
          for (int j = 0; j < 8; ++j) zz[j] = zf[u][j];
#pragma unroll
          for (int q = 0; q < KM; ++q) if (q < cl.k && ceq[q] != 0.f) {
            const float4* d4 = reinterpret_cast<const float4*>(cl.d + (long long)q * n);
            const float4 a4 = __ldg(d4 + i * 2);
            const float4 b4 = __ldg(d4 + i * 2 + 1);
            zz[0] -= ceq[q] * a4.x; zz[1] -= ceq[q] * a4.y; zz[2] -= ceq[q] * a4.z; zz[3] -= ceq[q] * a4.w;
            zz[4] -= ceq[q] * b4.x; zz[5] -= ceq[q] * b4.y; zz[6] -= ceq[q] * b4.z; zz[7] -= ceq[q] * b4.w;
          }
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            oe[j] = __float2bfloat16(zz[j]);
            vf[j] = __bfloat162float(oe[j]);
            am = fmaxf(am, fabsf(vf[j]));
          }
        } else {
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            oe[j] = __float2bfloat16(zf[u][j]);
            vf[j] = __bfloat162float(oe[j]);
            am = fmaxf(am, fabsf(vf[j]));
          }
        }
      } else {
        const uint4 wv = reinterpret_cast<const uint4*>(w)[i];
        const __nv_bfloat16* e = reinterpret_cast<const __nv_bfloat16*>(&v[u]);
        const __nv_bfloat16* we = reinterpret_cast<const __nv_bfloat16*>(&wv);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const float z = __fmul_rn(__bfloat162float(we[j]), __fmul_rn(__bfloat162float(e[j]), rr));
          oe[j] = __float2bfloat16(z);
          vf[j] = __bfloat162float(oe[j]);
          am = fmaxf(am, fabsf(vf[j]));
        }
      }
    } else {
#pragma unroll
      for (int j = 0; j < 8; ++j) vf[j] = 0.f;
    }
    if constexpr (WRITE_Y) yr[i] = o;
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
    const float amc = fmaxf(am, 1e-4f);
    const unsigned bits = __float_as_uint(amc * (1.0f / 448.0f));
    const uint32_t e = (unsigned)((int)((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0));
    const float sc = __uint_as_float(e << 23);
    uint8_t qb[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) qb[j] = __nv_fp8_e4m3(fminf(fmaxf(vf[j] / sc, -448.f), 448.f)).__x;
    *reinterpret_cast<uint2*>(yqr + i * 8) = *reinterpret_cast<const uint2*>(qb);
    if ((threadIdx.x & 3) == 0) ysr[i >> 2] = (uint8_t)e;
  }
}

// Fused FP32 -> BF16-rounded MXFP8 (q E4M3, s UE8M0) quantization: bitwise identical to bf16(x) + act_quant_fp8.
// Eliminates intermediate BF16 write/read and cast kernel between grouped wo_a (FP32) and wo_b (MXFP8 GEMV).
__global__ void f32_to_act_quant_fp8_kernel(const float* __restrict__ x, uint8_t* __restrict__ q, uint8_t* __restrict__ s_out, long long blocks) {
  pdl_entry();
  const long long blk = (long long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (blk >= blocks) return;
  const long long e = blk * 32 + lane;
  const float v = __bfloat162float(__float2bfloat16(x[e]));
  float a = fabsf(v);
  for (int o = 16; o; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
  a = fmaxf(a, 1e-4f);
  const unsigned bits = __float_as_uint(a * (1.0f / 448.0f));
  const unsigned eb = (unsigned)((int)((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0));
  const float sc = __uint_as_float(eb << 23);
  q[e] = __nv_fp8_e4m3(fminf(fmaxf(v / sc, -448.f), 448.f)).__x;
  if (lane == 0) s_out[blk] = (uint8_t)eb;
}

// Fused strided RMSNorm + RoPE + act_quant32 for head_dim <= 1024 (d % 32 == 0, rd % 2 == 0; DS41 d=512, rd=64).
// 1 CTA (d threads = d/32 warps of 32 elements) per row; reads strided x[row * x_ld + j] directly with zero copy.
__global__ void rmsn_rope_act_quant_row_kernel(const __nv_bfloat16* __restrict__ x, int x_ld, const __nv_bfloat16* __restrict__ w,
                                               const int64_t* __restrict__ pos, const float* __restrict__ freqs,
                                               __nv_bfloat16* __restrict__ out, int rows, int d, int rd, float eps, int inverse) {
  pdl_entry();
  const int row = blockIdx.x;
  if (row >= rows) return;
  const int j = threadIdx.x;
  const int lane = j & 31, warp = j >> 5, nwarps = d >> 5;
  const float f = __bfloat162float(x[(long long)row * x_ld + j]);
  float s = f * f;
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  __shared__ float sm[32];
  if (lane == 0) sm[warp] = s;
  __syncthreads();
  if (warp == 0) {
    float t = lane < nwarps ? sm[lane] : 0.f;
    for (int o = 16; o; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
    if (lane == 0) sm[0] = rsqrtf(t / (float)d + eps);
  }
  __syncthreads();
  const float r = sm[0];
  float v = __bfloat162float(__float2bfloat16(__fmul_rn(__bfloat162float(w[j]), __fmul_rn(f, r))));
  const int plain = d - rd;
  if (j >= plain) {
    const int k = j - plain;
    const int pair = k >> 1, odd = k & 1;
    const float other = __shfl_xor_sync(0xffffffffu, v, 1);
    const float re = odd ? other : v;
    const float im = odd ? v : other;
    const float ang = __fmul_rn((float)pos[row], freqs[pair]);
    const float cs = cosf(ang), sn = inverse ? -sinf(ang) : sinf(ang);
    v = __bfloat162float(odd ? __float2bfloat16(__fadd_rn(__fmul_rn(re, sn), __fmul_rn(im, cs)))
                             : __float2bfloat16(__fsub_rn(__fmul_rn(re, cs), __fmul_rn(im, sn))));
  }
  float a = fabsf(v);
  for (int o = 16; o; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
  a = fmaxf(a, 1e-4f);
  const unsigned bits = __float_as_uint(a * (1.0f / 448.0f));
  const int ex = (int)((bits >> 23) & 0xFF) - 127 + ((bits & 0x7FFFFF) != 0);
  const float sc = __uint_as_float((unsigned)(ex + 127) << 23);
  const __nv_fp8_e4m3 f8(fminf(fmaxf(v / sc, -448.f), 448.f));
  out[(long long)row * d + j] = __float2bfloat16(float(f8) * sc);
}

// Single-launch MTP seed KV norm + RoPE + act_quant32 + ring-buffer scatter across up to 4 MTP layers.
// Replaces arange + remainder + n_mtp * (narrow + rmsn + rope + act_quant + index_copy_) with 1 kernel!
struct MtpSeedDesc {
  const __nv_bfloat16* w[4];
  const float* freqs[4];
  __nv_bfloat16* win[4];
};
__global__ void mtp_seed_kv_commit_kernel(const __nv_bfloat16* __restrict__ kv_all, MtpSeedDesc desc,
                                          int rows, int n_mtp, int d, int rd, int64_t pos0, int64_t window, float eps) {
  pdl_entry();
  const int row = blockIdx.x;
  const int li = blockIdx.y;
  if (row >= rows || li >= n_mtp) return;
  const int j = threadIdx.x;
  const int lane = j & 31, warp = j >> 5, nwarps = d >> 5;
  const float f = __bfloat162float(kv_all[(long long)row * (n_mtp * d) + li * d + j]);
  float s = f * f;
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  __shared__ float sm[32];
  if (lane == 0) sm[warp] = s;
  __syncthreads();
  if (warp == 0) {
    float t = lane < nwarps ? sm[lane] : 0.f;
    for (int o = 16; o; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
    if (lane == 0) sm[0] = rsqrtf(t / (float)d + eps);
  }
  __syncthreads();
  const __nv_bfloat16* wl = (li == 0) ? desc.w[0] : (li == 1) ? desc.w[1] : (li == 2) ? desc.w[2] : desc.w[3];
  const float* fl = (li == 0) ? desc.freqs[0] : (li == 1) ? desc.freqs[1] : (li == 2) ? desc.freqs[2] : desc.freqs[3];
  __nv_bfloat16* winl = (li == 0) ? desc.win[0] : (li == 1) ? desc.win[1] : (li == 2) ? desc.win[2] : desc.win[3];
  const float r = sm[0];
  float v = __bfloat162float(__float2bfloat16(__fmul_rn(__bfloat162float(wl[j]), __fmul_rn(f, r))));
  const int plain = d - rd;
  const int64_t pos = pos0 + row;
  if (j >= plain) {
    const int k = j - plain;
    const int pair = k >> 1, odd = k & 1;
    const float other = __shfl_xor_sync(0xffffffffu, v, 1);
    const float re = odd ? other : v;
    const float im = odd ? v : other;
    const float ang = __fmul_rn((float)pos, fl[pair]);
    const float cs = cosf(ang), sn = sinf(ang);
    v = __bfloat162float(odd ? __float2bfloat16(__fadd_rn(__fmul_rn(re, sn), __fmul_rn(im, cs)))
                             : __float2bfloat16(__fsub_rn(__fmul_rn(re, cs), __fmul_rn(im, sn))));
  }
  float a = fabsf(v);
  for (int o = 16; o; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
  a = fmaxf(a, 1e-4f);
  const unsigned bits = __float_as_uint(a * (1.0f / 448.0f));
  const int ex = (int)((bits >> 23) & 0xFF) - 127 + ((bits & 0x7FFFFF) != 0);
  const float sc = __uint_as_float((unsigned)(ex + 127) << 23);
  const __nv_fp8_e4m3 f8(fminf(fmaxf(v / sc, -448.f), 448.f));
  const int64_t slot = pos % window;
  winl[slot * d + j] = __float2bfloat16(float(f8) * sc);
}

// Each warp applies the same 32 rotary pairs to R consecutive heads
// of a token. The plain prefix is untouched. Do not contract the
// independent products into FMAs or move the final BF16 rounding.
template<int R>
__global__ void rope_share(__nv_bfloat16* x, const int64_t* __restrict__ pos,
                           const float* __restrict__ freqs, int rows, int heads, int d, int inverse) {
  pdl_entry();
  const int pair = threadIdx.x & 31;
  const int tile = (blockDim.x * blockIdx.x + threadIdx.x) >> 5;
  const int per = (heads + R-1) / R;
  const int row = tile / per, start = (tile - row*per)*R;
  if (row >= rows) return;
  const auto angle = __fmul_rn(float(pos[row]), freqs[pair]);
  const float cs = cosf(angle), sn = inverse ? -sinf(angle) : sinf(angle);
  auto* p = reinterpret_cast<__nv_bfloat162*>(x +
      ((long long)row*heads + start)*d + (d-64)) + pair;
  __nv_bfloat162 v[R];
#pragma unroll
  for (int h = 0; h < R; ++h)
    if (start + h < heads) v[h] = p[h*(d/2)];
#pragma unroll
  for (int h = 0; h < R; ++h) {
    if (start + h >= heads) continue;
    const float2 z = __bfloat1622float2(v[h]);
    p[h*(d/2)] = __floats2bfloat162_rn(
        __fsub_rn(__fmul_rn(z.x, cs), __fmul_rn(z.y, sn)),
        __fadd_rn(__fmul_rn(z.x, sn), __fmul_rn(z.y, cs)));
  }
}


// grid (rows, H): one CTA per (row, head), one thread per rotary pair; the plain dims are copied
__global__ void rope_kernel(const __nv_bfloat16* x, const int64_t* __restrict__ pos, const float* __restrict__ freqs,
                            __nv_bfloat16* y, int H, int d, int rd, int inverse) {
  pdl_entry();
  const int i = blockIdx.x;
  const long long base = ((long long)i * H + blockIdx.y) * d;
  const int plain = d - rd;
  if (x != y)   // (in place: the plain dims stay)
    for (int e = threadIdx.x * 8; e < plain; e += blockDim.x * 8)
      *reinterpret_cast<uint4*>(y + base + e) = *reinterpret_cast<const uint4*>(x + base + e);
  const int j = threadIdx.x;
  if (j < rd / 2) {
    const float p = (float)pos[i];
    const float ang = __fmul_rn(p, freqs[j]);
    const float cs = cosf(ang), sn = inverse ? -sinf(ang) : sinf(ang);
    const long long o = base + plain + 2 * j;
    const float re = __bfloat162float(x[o]), im = __bfloat162float(x[o + 1]);
    y[o] = __float2bfloat16(__fsub_rn(__fmul_rn(re, cs), __fmul_rn(im, sn)));
    y[o + 1] = __float2bfloat16(__fadd_rn(__fmul_rn(re, sn), __fmul_rn(im, cs)));
  }
}
// rope_kernel then act_quant32 (shim/ds41.cu: per 32 elements, UE8M0 scale, E4M3 rounding, dequantized BF16) in one
// pass (attention output before wo_a: the inverse rotation and the quantization each read and wrote all of o): one warp
// per 32-block, the rotary pairs computed exactly as rope_kernel (both elements of a pair lie in one block).
__global__ void rope_act_quant_kernel(const __nv_bfloat16* __restrict__ x, const int64_t* __restrict__ pos, const float* __restrict__ freqs,
                                      __nv_bfloat16* __restrict__ out, long long blocks, int H, int d, int rd, int inverse) {
  pdl_entry();
  const long long b = (long long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (b >= blocks) return;
  const long long e = b * 32 + lane;
  const int c = (int)(e % d), plain = d - rd;
  float v;
  if (c < plain) v = __bfloat162float(x[e]);
  else {
    const int j = (c - plain) / 2, odd = (c - plain) & 1;
    const long long o = e - odd;
    const float p = (float)pos[e / ((long long)H * d)];
    const float ang = __fmul_rn(p, freqs[j]);
    const float cs = cosf(ang), sn = inverse ? -sinf(ang) : sinf(ang);
    const float re = __bfloat162float(x[o]), im = __bfloat162float(x[o + 1]);
    v = __bfloat162float(odd ? __float2bfloat16(__fadd_rn(__fmul_rn(re, sn), __fmul_rn(im, cs))) : __float2bfloat16(__fsub_rn(__fmul_rn(re, cs), __fmul_rn(im, sn))));
  }
  float a = fabsf(v);
  for (int k = 16; k; k >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, k));
  a = fmaxf(a, 1e-4f);
  const float t = a * (1.0f / 448.0f);
  const unsigned bits = __float_as_uint(t);
  const int ex = (int)((bits >> 23) & 0xFF) - 127 + ((bits & 0x7FFFFF) != 0);
  const float sc = __uint_as_float((unsigned)(ex + 127) << 23);
  const float q = fminf(fmaxf(v / sc, -448.f), 448.f);
  const __nv_fp8_e4m3 f8(q);
  out[e] = __float2bfloat16(float(f8) * sc);
}
__global__ void rope_act_quant_q8_kernel(const __nv_bfloat16* __restrict__ x, const int64_t* __restrict__ pos, const float* __restrict__ freqs,
                                         uint8_t* __restrict__ oq, uint8_t* __restrict__ os, long long blocks, int H, int d, int rd, int inverse) {
  pdl_entry();
  const long long b = (long long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (b >= blocks) return;
  const long long e = b * 32 + lane;
  const int c = (int)(e % d), plain = d - rd;
  float v;
  if (c < plain) v = __bfloat162float(x[e]);
  else {
    const int j = (c - plain) / 2, odd = (c - plain) & 1;
    const long long o = e - odd;
    const float p = (float)pos[e / ((long long)H * d)];
    const float ang = __fmul_rn(p, freqs[j]);
    const float cs = cosf(ang), sn = inverse ? -sinf(ang) : sinf(ang);
    const float re = __bfloat162float(x[o]), im = __bfloat162float(x[o + 1]);
    v = __bfloat162float(odd ? __float2bfloat16(__fadd_rn(__fmul_rn(re, sn), __fmul_rn(im, cs))) : __float2bfloat16(__fsub_rn(__fmul_rn(re, cs), __fmul_rn(im, sn))));
  }
  float a = fabsf(v);
  for (int k = 16; k; k >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, k));
  a = fmaxf(a, 1e-4f);
  const unsigned bits = __float_as_uint(a * (1.0f / 448.0f));
  const unsigned eb = (unsigned)((int)((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0));
  const float sc = __uint_as_float(eb << 23);
  oq[e] = __nv_fp8_e4m3(fminf(fmaxf(v / sc, -448.f), 448.f)).__x;
  if (lane == 0) os[b] = (uint8_t)eb;
}
// For a finite score, ordered is its monotone IEEE-754 order key, with
// both zeros equal. Keep all 32 bits of the peak. Each other score is
// the unsigned distance to that peak, followed by the nine-bit id.
// This is exact even across exponents or signs. Distances >= 2^23
// sort after every encodable expert. A sentinel inside the requested
// prefix, or any non-finite value, sends the row to the original path.
template<int Count>
__device__ __forceinline__ bool route_words(const float (&scores)[12], unsigned& peak,
                                             unsigned& mine, unsigned& sixth, unsigned& last) {
  static_assert(Count == 6 || Count == 7);
  constexpr unsigned full = 0xffffffffu;
  const unsigned lane = threadIdx.x & 31;
  bool finite = true;
  unsigned words[12];
  peak = 0;
#pragma unroll
  for (int j = 0; j < 12; ++j) {
    const float v = scores[j];
    finite &= isfinite(v);
    const unsigned raw = __float_as_uint(v == 0.f ? 0.f : v);
    words[j] = raw ^ ((raw >> 31) ? full : 0x80000000u);
    peak = max(peak, words[j]);
  }
  if (!__all_sync(full, finite)) return false;
  peak = __reduce_max_sync(full, peak);
#pragma unroll
  for (int j = 0; j < 12; ++j) {
    const unsigned d = peak - words[j];
    const unsigned id = lane + 32 * j;
    words[j] = d < (1u << 23) ? (d << 9) | id : full;
  }
  mine = 0;
#pragma unroll
  for (int k = 0; k < Count; ++k) {
    unsigned x[4] = {words[0], words[1], words[2], words[3]};
#pragma unroll
    for (int j = 4; j < 12; ++j) x[j & 3] = min(x[j & 3], words[j]);
    last = __reduce_min_sync(full, min(min(x[0], x[1]), min(x[2], x[3])));
#pragma unroll
    for (int j = 0; j < 12; ++j) if (words[j] == last) words[j] = full;
    if (lane == (unsigned)k) mine = last;
    if (k == 5) sixth = last;
  }
  // Even the largest valid distance and expert 383 leave 128 spare codes.
  return last != full;
}

__device__ __forceinline__ float route_value(unsigned peak, unsigned word) {
  const unsigned key = peak - (word >> 9);
  return __uint_as_float(key ^ ((key >> 31) ? 0x80000000u : 0xffffffffu));
}

constexpr int kRouteWarps = 2;

inline bool route_prefill(int t, int e, int k) {
  static const bool use = std::getenv("DS41_ROUTE_PREFILL") && std::getenv("DS41_ROUTE_PREFILL")[0] == '1';
  if (!use || t <= 32 || e != 384 || k != 6) return false;
  static const int notice = fprintf(stderr, "ds41: prefill route with exact peak distance\n");
  (void)notice;
  return true;
}

// For malformed rows, keep ids unique and in range. Rank NaNs with
// -infinity, after all finite scores. Poison only already selected keys
// with a NaN so comparisons skip them even when all other scores are
// -infinity. With K <= E the lowest unselected id always beats every
// padding slot. Leave the raw weights untouched: nonfinite inputs may
// still produce nonfinite weights and must not silently become zeros.
__device__ __forceinline__ int route_take(float (&b)[12], int lane) {
  float bv = -INFINITY;
  int bi = 0x7fffffff;
#pragma unroll
  for (int m = 0; m < 12; ++m) {
    const int e = lane + 32 * m;
    if (b[m] > bv || (b[m] == bv && e < bi)) { bv = b[m]; bi = e; }
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) {
    const float v = __shfl_xor_sync(0xffffffffu, bv, o);
    const int e = __shfl_xor_sync(0xffffffffu, bi, o);
    if (v > bv || (v == bv && e < bi)) { bv = v; bi = e; }
  }
  return bi;
}

// MoE routing (model.py Gate, sqrtsoftplus): s = sqrt(softplus(logit)) (softplus threshold 20 like torch), experts =
// top-k of s + bias (descending; lower index first on ties), weights = s[experts] / (sum + 1e-20) (k > 1) * scale.
// One warp per row, E <= 384 (12 per lane), k <= 8.
template <bool MASKED, bool R32 = false, bool Words = false>
__global__ void route_kernel(const float* __restrict__ logits, const float* __restrict__ bias, int64_t* __restrict__ idx,
                             float* __restrict__ wts, int T, int E, int K, float scale,
                             const float* __restrict__ visual, const uint8_t* __restrict__ mask) {
  pdl_entry();
  const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (row >= T) return;
  if constexpr (Words) { E = 384; K = 6; }
  if constexpr (MASKED) { if (mask[row]) bias = visual; }
  constexpr int PER = 12;
  __shared__ float tile[Words ? kRouteWarps * 384 : 1];
  float* scratch = tile + (Words ? (threadIdx.x >> 5) * 384 : 0);
  float sc[PER], b[PER];
#pragma unroll
  for (int i = 0; i < PER; ++i) {
    const int e = lane + 32 * i;
    if (e < E) {
      const float x = logits[(long long)row * E + e];
      sc[i] = sqrtf(x > 20.f ? x : log1pf(expf(x)));
      b[i] = sc[i] + bias[e];
      if constexpr (Words) scratch[e] = sc[i];
    } else { sc[i] = 0.f; b[i] = -INFINITY; }
  }
  if constexpr (Words) {
    constexpr unsigned full = 0xffffffffu;
    unsigned peak, mine, sixth, last;
    if (route_words<6>(b, peak, mine, sixth, last)) {
      const unsigned id = lane < 6 ? (mine & 511u) : 0;
      float my_score = 0.f;
      __syncwarp();
      my_score = scratch[id];
      float sum = 0.f;
#pragma unroll
      for (int k = 0; k < 6; ++k) sum += __shfl_sync(full, my_score, k);
      const float weight = (my_score / (sum + 1e-20f)) * scale;
      if constexpr (R32) {
        uint32_t* out = reinterpret_cast<uint32_t*>(idx) + row * 8;
        const unsigned y = __shfl_down_sync(full, id, 1);
        const unsigned z = __shfl_down_sync(full, id, 2);
        if (lane < 6) out[lane] = __float_as_uint(weight);
        if (lane == 0 || lane == 3) out[6 + lane / 3] = id | (y << 9) | (z << 18);
      } else if (lane < 6) {
        idx[(long long)row * 6 + lane] = id;
        wts[(long long)row * 6 + lane] = weight;
      }
      return;
    }
  }
  // Retain the original shuffle reduction for wide or exceptional rows.
#pragma unroll
  for (int i = 0; i < PER; ++i) b[i] = fmaxf(b[i], -INFINITY);
  float picked[8]; int pid[8];
  for (int k = 0; k < K; ++k) {
    const int bi = route_take(b, lane);
    pid[k] = bi;
    float s = 0.f;
    // (static indices: a dynamic index would put sc / b in local memory)
#pragma unroll
    for (int i = 0; i < PER; ++i) if (lane + 32 * i == bi) { s = sc[i]; b[i] = __int_as_float(0x7fc00000); }
    picked[k] = __shfl_sync(0xffffffffu, s, bi & 31);
  }
  if (lane == 0) {
    float sum = 0.f;
    for (int k = 0; k < K; ++k) sum += picked[k];
    for (int k = 0; k < K; ++k) {
      const float weight = (K > 1 ? picked[k] / (sum + 1e-20f) : picked[k]) * scale;
      if constexpr (R32) {
        // Six unchanged FP32 words plus two triples of expert IDs, 9 bits each.
        auto* dst = reinterpret_cast<uint32_t*>(idx) + row * 8;
        dst[k] = __float_as_uint(weight);
        if (k == 2 || k == 5) dst[6 + k / 3] = pid[k-2] | (pid[k-1] << 9) | (pid[k] << 18);
      } else {
        idx[(long long)row * K + k] = pid[k];
        wts[(long long)row * K + k] = weight;
      }
    }
  }
}
template<bool Mask, bool R32 = false>
inline int route_many(const float* x, const float* b, int64_t* ids, float* weights, int t,
                      float scale, const float* visual, const uint8_t* mask, cudaStream_t st) {
  const dim3 grid((t - 1) / kRouteWarps + 1);
  return (int)pdl_launch((route_kernel<Mask, R32, true>), grid, dim3(kRouteWarps * 32), 0, st,
                         x, b, ids, weights, t, 384, 6, scale, visual, mask);
}
// Fast decode/verify route kernel (T <= 32, E <= 384, K <= 8): 1 warp (32 threads) per row,
// Unpack only real rows after all in-order gathers. The optional set is the
// sorted-unique cache input, reduced to 12 words per rank per layer.
template<bool SET>
__global__ void r32_unpack(const uint32_t* src, int64_t* ids, uint32_t* w, uint32_t* bits, int n) {
  __shared__ uint32_t seen[12];
  if constexpr (SET) {
    if (threadIdx.x < 12) seen[threadIdx.x] = 0;
    __syncthreads();
  }
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    const int r = i / 6, k = i % 6;
    const int id = (src[r * 8 + 6 + k / 3] >> (9 * (k % 3))) & 511;
    ids[i] = id;
    w[i] = src[r * 8 + k];
    if constexpr (SET) { if (id < 384) atomicOr(&seen[id / 32], 1u << (id % 32)); }
  }
  if constexpr (SET) {
    __syncthreads();
    if (threadIdx.x < 12 && seen[threadIdx.x]) atomicOr(&bits[threadIdx.x], seen[threadIdx.x]);
  }
}

// One warp, 384 experts, no score truncation. Only reduce the index among
// ties for the winning float. Normalize both zeros to the same sortable key.
// Keep the original fallback for NaNs, infinities and other shapes.
template<bool Mirror, bool Advice = false>
__device__ __forceinline__ bool route_six(const float (&sc)[12], const float (&bb)[12], int row,
    int64_t* idx, float* wts, float scale, int64_t* ih, float* wh) {
  constexpr unsigned full = 0xffffffffu;
  const int lane = threadIdx.x;
  bool valid = true;
#pragma unroll
  for (int m = 0; m < 12; ++m) valid &= isfinite(bb[m]);
  if (!__all_sync(full, valid)) return false;
  unsigned bits[12];
#pragma unroll
  for (int m = 0; m < 12; ++m) {
    const unsigned raw = __float_as_uint(bb[m] == 0.0f ? 0.0f : bb[m]);
    bits[m] = raw ^ ((raw >> 31) ? full : 0x80000000u);
  }
  float sum = 0.f, mine = 0.f, boundary = 0.f;
  int id = 0;
#pragma unroll 1
  for (int k = 0; k < 6; ++k) {
    unsigned v[4] = {};
    int p[4] = {};
#pragma unroll
    for (int m = 0; m < 12; ++m) {
      const int i = m & 3;
      if (bits[m] > v[i]) p[i] = lane + m * 32;
      v[i] = max(v[i], bits[m]);
    }
    const unsigned key = __reduce_max_sync(full, max(max(v[0], v[1]), max(v[2], v[3])));
    int local = 384;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      if (v[i] == key) local = min(local, p[i]);
    }
    const int win = __reduce_min_sync(full, local);
    float own = 0.f;
#pragma unroll
    for (int m = 0; m < 12; ++m) {
      if (lane + m * 32 == win) {
        own = sc[m];
        bits[m] = 0;
      }
    }
    float value;
    if constexpr (Advice) {
      value = __uint_as_float(key ^ ((key >> 31) ? 0x80000000u : full));
      boundary = value;
    } else {
      value = __shfl_sync(full, own, win & 31);
      sum += value;
    }
    if (lane == k) {
      id = win;
      mine = value;
    }
  }
  if constexpr (Advice) {
    // The next largest key is the best rejected expert. No index or
    // seventh output is needed. Write the signed gap only to the host.
    unsigned next = 0;
#pragma unroll
    for (int i = 0; i < 12; ++i) next = max(next, bits[i]);
    const unsigned key = __reduce_max_sync(full, next);
    const float seventh = __uint_as_float(key ^ ((key >> 31) ? 0x80000000u : full));
    if (lane < 6) {
      ih[row * 6 + lane] = id;
      wh[row * 6 + lane] = mine - (0.5f * boundary + 0.5f * seventh);
    }
    return true;
  }
  if (lane < 6) {
    const int at = row * 6 + lane;
    const float weight = (mine / (sum + 1e-20f)) * scale;
    idx[at] = id;
    wts[at] = weight;
    if constexpr (Mirror) {
      ih[at] = id;
      wh[at] = weight;
    }
  }
  return true;
}

inline bool route_redux(int E, int K) {
  static const bool use = std::getenv("DS41_ROUTE_REDUX") && std::getenv("DS41_ROUTE_REDUX")[0] == '1';
  return use && E == 384 && K == 6;
}

// One history slice per graph and layer. While predicting, all CTAs read
// the completed residual [0,384). Only CTA zero writes the uncorrected
// forecast [384,768). The real router consumes it on the same stream.
__device__ __forceinline__ void route_ahead_row(
    const float* logits, const float* bias, int64_t* ih, float* wh, float* history, int out) {
  const int row = blockIdx.x, lane = threadIdx.x;
  float sc[12], bb[12];
#pragma unroll
  for (int m = 0; m < 12; ++m) {
    const int e = lane + 32 * m;
    const float x = static_cast<const volatile float*>(logits)[row * 384 + e];
    const float s = sqrtf(x > 20.f ? x : log1pf(expf(x)));
    sc[m] = s;
    const float error = history ? static_cast<const volatile float*>(history)[e] : 0.f;
    bb[m] = (s + __ldg(bias + e)) + error;
    if (history && row == 0) history[384 + e] = s;
  }
  if (!route_six<false, true>(sc, bb, out, nullptr, nullptr, 1.f, ih, wh) && lane < 6) {
    ih[out * 6 + lane] = -1;
    wh[out * 6 + lane] = 0.f;
  }
}

__global__ __launch_bounds__(32) void route_ahead_kernel(
    const float* logits, const float* bias, int64_t* ih, float* wh, float* history) {
  pdl_entry();
  route_ahead_row(logits, bias, ih, wh, history, blockIdx.x);
}

// During CED replay mark real demand independently of every prediction.
// A block per row. 12 bitmap words + 384 non-negative FP32 maxima in a
// single buffer replace the prior T*6 int64 download. Duplicate expert
// suggestions commute. A non-finite suggestion cannot hide a real id.
__global__ __launch_bounds__(32) void route_window_kernel(
    const int64_t* top, const float* logits, const float* bias,
    unsigned* packet, int rows, bool last) {
  pdl_entry();
  const int row = blockIdx.x, lane = threadIdx.x;
  if (lane < 6) {
    const int64_t id = static_cast<const volatile int64_t*>(top)[row*6 + lane];
    if (id >= 0 && id < 384) atomicOr(packet + (id >> 5), 1u << (id & 31));
  }
  if (last && row + 1 != rows) return;
  // Each lane consumes exactly the element it produced. The staging
  // arrays are per CTA and never alias the actual route.
  __shared__ int64_t ids[6];
  __shared__ float gap[6];
  route_ahead_row(logits, bias, ids, gap, nullptr, 0);
  if (lane < 6 && ids[lane] >= 0 && ids[lane] < 384 && gap[lane] > 0.f && isfinite(gap[lane]))
    atomicMax(packet + 12 + ids[lane], __float_as_uint(gap[lane]));
}


// All target layers are adjacent columns of a single projection.
// Use integer reductions so the order of row CTAs cannot affect a tie.
// Each producer consumes its own element. No cross-lane shared access.
__global__ __launch_bounds__(32) void route_bridge_kernel(
    const float* logits, const float* bias, unsigned* packet, int layers) {
  pdl_entry();
  const int layer = blockIdx.x % layers, lane = threadIdx.x;
  __shared__ int64_t ids[6];
  __shared__ float gap[6];
  route_ahead_row(logits, bias + layer*384, ids, gap, nullptr, 0);
  if (lane < 6 && ids[lane] >= 0 && ids[lane] < 384 && gap[lane] > 0.f && isfinite(gap[lane])) {
    const int k = layer*384 + ids[lane];
    const unsigned q = __float2uint_rn(fminf(65535.f, gap[lane]*4096.f));
    atomicMax(packet + k, q);
    atomicAdd(packet + layers*384 + k, q);
  }
}

template<bool Mirror, bool Redux, bool Observe = false, bool Enter = true>
__device__ __forceinline__ void route_pick(const float* __restrict__ logits, const float* __restrict__ bias,
                                                         int64_t* __restrict__ idx, float* __restrict__ wts,
                                                         int T, int E, int K, float scale, int64_t* ih, float* wh, float* history = nullptr) {
  if constexpr (Enter) pdl_entry();
  const int row = blockIdx.x;
  if (row >= T) return;
  const int lane = threadIdx.x;
  float sc[12], bb[12];
#pragma unroll
  for (int m = 0; m < 12; ++m) {
    const int e = lane + m * 32;
    if (e < E) {
      const float x = static_cast<const volatile float*>(logits)[(long long)row * E + e];
      const float s = sqrtf(x > 20.f ? x : log1pf(expf(x)));
      sc[m] = s;
      bb[m] = s + __ldg(bias + e);
    } else {
      sc[m] = 0.f;
      bb[m] = -INFINITY;
    }
  }
  if constexpr (Observe) {
    // Do not modify the actual router's scores, order or output buffer.
    if (row == 0) {
#pragma unroll
      for (int m = 0; m < 12; ++m) {
        const int e = lane + 32 * m;
        const volatile float* prev = history;
        const float delta = sc[m] - prev[384 + e];
        const float v = 0.875f * prev[e] + 0.125f * delta;
        history[e] = isfinite(v) ? v : 0.f;
      }
    }
  }
  if constexpr (Redux) {
    if (E == 384 && K == 6 && route_six<Mirror>(sc, bb, row, idx, wts, scale, ih, wh)) return;
  }
  // Give every input (including NaN, tied with -inf) a nonzero
  // ordered word. Zero is exclusively for a removed or padded id.
  // A strict comparison within a lane keeps the lowest physical id.
  constexpr unsigned full = 0xffffffffu;
  unsigned words[12];
#pragma unroll
  for (int m = 0; m < 12; ++m) {
    const float v = fmaxf(bb[m], -INFINITY);
    const unsigned raw = __float_as_uint(v == 0.f ? 0.f : v);
    const unsigned word = raw ^ ((raw >> 31) ? full : 0x80000000u);
    words[m] = lane + 32 * m < E ? word : 0u;
  }
  __shared__ int pid[8];
  __shared__ float picked[8];
  for (int k = 0; k < K; ++k) {
    unsigned best = words[0];
    int local = lane;
#pragma unroll
    for (int m = 1; m < 12; ++m) {
      if (words[m] > best) local = lane + 32 * m;
      best = max(best, words[m]);
    }
    const unsigned peak = __reduce_max_sync(full, best);
    const int win = __reduce_min_sync(full, best == peak ? local : 384);
    float my_sc = 0.f;
    if ((win & 31) == lane) {
      const int wm = win >> 5;
#pragma unroll
      for (int m = 0; m < 12; ++m) {
        if (m == wm) { my_sc = sc[m]; words[m] = 0; }
      }
    }
    const float pk = __shfl_sync(0xffffffffu, my_sc, win & 31);
    if (lane == 0) { pid[k] = win; picked[k] = pk; }
  }
  if constexpr (Mirror) {
    // Preserve the order of the original K serial FP32 additions. The same
    // computed register is written to the device and pinned memory.
    __syncwarp();
    if (lane < K) {
      float sum = 0.f;
      for (int k = 0; k < K; ++k) sum += picked[k];
      const long long at = (long long)row * K + lane;
      const float v = (K > 1 ? picked[lane] / (sum + 1e-20f) : picked[lane]) * scale;
      idx[at] = ih[at] = pid[lane];
      wts[at] = wh[at] = v;
    }
  } else if (lane == 0) {
    float sum = 0.f;
    for (int k = 0; k < K; ++k) sum += picked[k];
    for (int k = 0; k < K; ++k) {
      idx[(long long)row * K + k] = pid[k];
      wts[(long long)row * K + k] = (K > 1 ? picked[k] / (sum + 1e-20f) : picked[k]) * scale;
    }
  }
}

template<bool Redux>
__global__ __launch_bounds__(32) void route_small_kernel(const float* logits, const float* bias, int64_t* idx,
                                                         float* w, int T, int E, int K, float scale) {
  route_pick<false, Redux>(logits,bias,idx,w,T,E,K,scale,nullptr,nullptr);
}
template<bool Redux>
__global__ __launch_bounds__(32) void route_mirror_kernel(const float* logits, const float* bias, int64_t* idx,
                                                          float* w, int T, int E, int K, float scale,
                                                          int64_t* ih, float* wh) {
  route_pick<true, Redux>(logits,bias,idx,w,T,E,K,scale,ih,wh);
}
__global__ __launch_bounds__(32) void route_observe_kernel(const float* logits, const float* bias,
      int64_t* idx, float* w, int T, float scale, int64_t* ih, float* wh, float* history) {
  route_pick<true, true, true>(logits, bias, idx, w, T, 384, 6, scale, ih, wh, history);
}
// Read-only bases for predicting optional reads of the next layer.
// A route scale of 1.5 is checked by the loader, so 4*w is six
// times the normalized gate weight. Nothing is added to actual logits.
struct RoutePrior {
  const int64_t* ids;
  const float* weights;
  const __nv_bfloat16* coeff;
};
__device__ __forceinline__ float route_correct(float x, int row, int e, RoutePrior p) {
  const volatile int64_t* ids = p.ids + row * 6;
  const volatile float* weights = p.weights + row * 6;
  __shared__ int chosen[6];
  __shared__ float gain[6];
  const int lane = e;
  if (lane < 6) {
    const auto raw = static_cast<uint64_t>(ids[lane]);
    const float w = weights[lane] * 4.f;
    chosen[lane] = raw < 384 ? int(raw) : 0;
    gain[lane] = raw < 384 && isfinite(w) ? w * w : 0.f;
  }
  __syncthreads();
  float r = 0.f;
#pragma unroll
  for (int k = 0; k < 6; ++k) {
    const int id = chosen[k];
    const float factor = gain[k];
    r += __bfloat162float(__ldg(p.coeff + id * 384 + e)) * factor;
  }
  return x + r;
}

// Decode: parallelize all 384 sqrt-softplus evaluations for each row.
// The first warp selects and sums in the original top-six order. Only
// the residual owner writes a given history slot, even on fallback.
template<bool Advice, bool Mirror, bool Prior = false>
__global__ __launch_bounds__(384) void route_block_kernel(
    const float* logits, const float* bias, int64_t* idx, float* wts,
    int T, float scale, int64_t* ih, float* wh, float* history, RoutePrior prior) {
  static_assert(!Prior || Advice);
  constexpr unsigned full = 0xffffffffu;
  __shared__ float score[Advice ? 1 : 384];
  __shared__ float joined[384];
  const int row = blockIdx.x, e = threadIdx.x;
  pdl_entry();
  float x = static_cast<const volatile float*>(logits)[row * 384 + e];
  if constexpr (Prior) x = route_correct(x, row, e, prior);
  const float sc = sqrtf(x > 20.f ? x : log1pf(expf(x)));
  float v = sc + __ldg(bias + e);
  if constexpr (Advice) {
    const float err = history ? static_cast<const volatile float*>(history)[e] : 0.f;
    v += err;
    if (history && row == 0) history[384 + e] = sc;
  } else {
    score[e] = sc;
    if (history && row == 0) {
      const volatile float* h = history;
      const float r = .875f * h[e] + .125f * (sc - h[384 + e]);
      history[e] = isfinite(r) ? r : 0.f;
    }
  }
  joined[e] = v;
  __syncthreads();
  if (e >= 32) return;
  float biased[12];
#pragma unroll
  for (int j = 0; j < 12; ++j) biased[j] = joined[e + 32 * j];
  unsigned peak, mine, sixth, last;
  if (route_words<Advice ? 7 : 6>(biased, peak, mine, sixth, last)) {
    const unsigned id = e < 6 ? (mine & 511u) : 0;
    const int at = row * 6 + e;
    if constexpr (Advice) {
      if (e < 6) {
        ih[at] = id;
        wh[at] = route_value(peak, mine) - (.5f * route_value(peak, sixth) + .5f * route_value(peak, last));
      }
    } else {
      const float s = score[id];
      float sum = 0.f;
#pragma unroll
      for (int i = 0; i < 6; ++i) sum += __shfl_sync(full, s, i);
      if (e < 6) {
        const float w = (s / (sum + 1e-20f)) * scale;
        idx[at] = id;
        wts[at] = w;
        if constexpr (Mirror) { ih[at] = id; wh[at] = w; }
      }
    }
    return;
  }
  float raw[12];
#pragma unroll
  for (int j = 0; j < 12; ++j) raw[j] = Advice ? 0.f : score[e + 32 * j];
  if (!route_six<Mirror, Advice>(raw, biased, row, idx, wts, scale, ih, wh)) {
    if constexpr (Advice) {
      if (e < 6) { ih[row * 6 + e] = -1; wh[row * 6 + e] = 0.f; }
    } else {
      route_pick<Mirror, false, false, false>(logits, bias, idx, wts, T, 384, 6, scale, ih, wh);
    }
  }
}

inline bool route_block() {
  static const bool use = std::getenv("DS41_ROUTE_BLOCK") && std::getenv("DS41_ROUTE_BLOCK")[0] == '1';
  if (!use || !route_redux(384, 6)) return false;
  static const int notice = fprintf(stderr, "ds41: 384-way route with exact peak distance\n");
  (void)notice;
  return true;
}

__global__ void route_transfer_kernel(const int64_t* __restrict__ idx, const float* __restrict__ w,
                                       int64_t* __restrict__ ih, float* __restrict__ wh, int n) {
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    ih[i] = idx[i];
    wh[i] = w[i];
  }
}

// Shared-expert SwiGLU on the stacked w1/w3 output gu [T, 2 I] (FP32 GEMV sums): gate / up rounded to BF16 like the
// Linear outputs, clamp (gate <= lim, |up| <= lim), silu(gate) * up rounded to BF16, then act_quant (UE8M0 per 32).
// One warp per 32 outputs.
__global__ void swiglu_quant_kernel(const float* __restrict__ gu, __nv_bfloat16* __restrict__ out, int T, int I, float lim) {
  pdl_entry();
  const long long blk = (long long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (blk >= (long long)T * (I / 32)) return;
  const int row = (int)(blk / (I / 32)), j = (int)(blk % (I / 32)) * 32 + lane;
  float g = __bfloat162float(__float2bfloat16(gu[(long long)row * 2 * I + j]));
  float u = __bfloat162float(__float2bfloat16(gu[(long long)row * 2 * I + I + j]));
  if (lim > 0.f) { g = fminf(g, lim); u = fminf(fmaxf(u, -lim), lim); }
  const float v = __bfloat162float(__float2bfloat16(g / (1.f + expf(-g)) * u));
  float a = fabsf(v);
  for (int o = 16; o; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
  a = fmaxf(a, 1e-4f);
  const unsigned bits = __float_as_uint(a * (1.0f / 448.0f));
  const int e = (int)((bits >> 23) & 0xFF) - 127 + ((bits & 0x7FFFFF) != 0);
  const float sc = __uint_as_float((unsigned)(e + 127) << 23);
  const __nv_fp8_e4m3 f8(fminf(fmaxf(v / sc, -448.f), 448.f));
  out[(long long)row * I + j] = __float2bfloat16(float(f8) * sc);
}
// Direct E4M3 + UE8M0 output of swiglu_quant (eliminates BF16 round-trip + redundant act_quant_fp8_kernel).
// Bitwise identical to act_quant_fp8(swiglu_quant(gu, lim)).
__global__ void swiglu_quant_fp8_b16_kernel(const __nv_bfloat16* __restrict__ gu, uint8_t* __restrict__ q, uint8_t* __restrict__ s_out, int T, int I, float lim) {
  pdl_entry();
  const long long blk = (long long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (blk >= (long long)T * (I / 32)) return;
  const int row = (int)(blk / (I / 32)), j = (int)(blk % (I / 32)) * 32 + lane;
  float g = __bfloat162float(gu[(long long)row * 2 * I + j]);
  float u = __bfloat162float(gu[(long long)row * 2 * I + I + j]);
  if (lim > 0.f) { g = fminf(g, lim); u = fminf(fmaxf(u, -lim), lim); }
  const float v = __bfloat162float(__float2bfloat16(g / (1.f + expf(-g)) * u));
  float a = fabsf(v);
  for (int o = 16; o; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
  a = fmaxf(a, 1e-4f);
  const unsigned bits = __float_as_uint(a * (1.0f / 448.0f));
  const unsigned eb = (unsigned)((int)((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0));
  const float sc = __uint_as_float(eb << 23);
  const __nv_fp8_e4m3 f8(fminf(fmaxf(v / sc, -448.f), 448.f));
  q[(long long)row * I + j] = f8.__x;
  if (lane == 0) s_out[blk] = (uint8_t)eb;
}
__global__ void swiglu_quant_fp8_kernel(const float* __restrict__ gu, uint8_t* __restrict__ q, uint8_t* __restrict__ s_out, int T, int I, float lim) {
  pdl_entry();
  const long long blk = (long long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (blk >= (long long)T * (I / 32)) return;
  const int row = (int)(blk / (I / 32)), j = (int)(blk % (I / 32)) * 32 + lane;
  float g = __bfloat162float(__float2bfloat16(gu[(long long)row * 2 * I + j]));
  float u = __bfloat162float(__float2bfloat16(gu[(long long)row * 2 * I + I + j]));
  if (lim > 0.f) { g = fminf(g, lim); u = fminf(fmaxf(u, -lim), lim); }
  const float v = __bfloat162float(__float2bfloat16(g / (1.f + expf(-g)) * u));
  float a = fabsf(v);
  for (int o = 16; o; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
  a = fmaxf(a, 1e-4f);
  const unsigned bits = __float_as_uint(a * (1.0f / 448.0f));
  const unsigned eb = (unsigned)((int)((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0));
  const float sc = __uint_as_float(eb << 23);
  const __nv_fp8_e4m3 f8(fminf(fmaxf(v / sc, -448.f), 448.f));
  q[(long long)row * I + j] = f8.__x;
  if (lane == 0) s_out[blk] = (uint8_t)eb;
}
// FP4 E2M1 fake quantization per `block` (16 or 32) of BF16 x (ops.rs fp4_quant): e4m3 = 0: UE8M0 scale
// 2^ceil(log2(max(amax, 6 * 2^-126) / 6)), 1: E4M3 scale e4m3(max(amax, 6 * 2^-9) / 6); q = e2m1(clamp(x / s, -6, 6))
// (ties as to_e2m1: up at 0.75, 1.75, 3.5, down at 0.25, 1.25, 2.5, 5); out = bf16(q * s). The scalar divisions are
// multiplications by the FP32 reciprocal like libtorch's division by a CPU scalar. One thread per element.
__global__ void fp4_quant_kernel(const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ y, long long n, int block, int e4m3) {
  pdl_entry();
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  const float v = i < n ? __bfloat162float(x[i]) : 0.f;
  float a = fabsf(v);
  for (int o = block >> 1; o; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
  if (i >= n) return;
  float s;
  if (e4m3) {
    const float t = fmaxf(a, 6.f * 0x1p-9f) * (1.0f / 6.0f);
    s = float(__nv_fp8_e4m3(t));
  } else {
    const unsigned bits = __float_as_uint(fmaxf(a, 6.f * 0x1p-126f) * (1.0f / 6.0f));
    const int e = (int)((bits >> 23) & 0xFF) - 127 + ((bits & 0x7FFFFF) != 0);
    s = __uint_as_float((unsigned)(e + 127) << 23);
  }
  const float c = fminf(fmaxf(v / s, -6.f), 6.f);
  const float m = fabsf(c);
  float q = 0.f;
  if (m > 0.25f) q = 0.5f;
  if (m >= 0.75f) q = 1.f;
  if (m > 1.25f) q = 1.5f;
  if (m >= 1.75f) q = 2.f;
  if (m > 2.5f) q = 3.f;
  if (m >= 3.5f) q = 4.f;
  if (m > 5.f) q = 6.f;
  y[i] = __float2bfloat16(copysignf(q, c) * s);
}

// Physically packed FP4 E2M1 KV rows (DS41_KV_PACKED=1): per row [D] BF16 -> [row_bytes] Uint8:
//   [0 .. D/2): packed 4-bit E2M1 nibbles (low = col 2b, high = col 2b+1; bit 3 = signbit(c), bits 2..0 = magnitude idx)
//   [D/2 .. D/2 + D/block): per-block scale byte (E4M3 __x when e4m3=1, UE8M0 biased exponent when e4m3=0)
//   [D/2 + D/block .. row_bytes): zero padding (e.g. 4 bytes for ikv 68 -> 72 B 8-byte alignment).
// Bitwise identical on unpack to fp4_quant_kernel for every BF16 input (including -0.0 and zero rows).
__device__ __forceinline__ float fp4_e2m1_lut(unsigned nib) {
  static constexpr float LUT[16] = {
    0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
    -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f
  };
  return LUT[nib & 15u];
}
__global__ void fp4_pack_kernel(const __nv_bfloat16* __restrict__ x, uint8_t* __restrict__ y, long long rows, int D, int block, int e4m3, int row_bytes) {
  pdl_entry();
  const long long n = rows * (long long)D;
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  const float v = i < n ? __bfloat162float(x[i]) : 0.f;
  float a = fabsf(v);
  for (int o = block >> 1; o; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
  unsigned nib = 0u;
  uint8_t sbyte = 0u;
  if (i < n) {
    float s;
    if (e4m3) {
      const float t = fmaxf(a, 6.f * 0x1p-9f) * (1.0f / 6.0f);
      const __nv_fp8_e4m3 f8(t);
      s = float(f8);
      sbyte = f8.__x;
    } else {
      const unsigned bits = __float_as_uint(fmaxf(a, 6.f * 0x1p-126f) * (1.0f / 6.0f));
      const int e = (int)((bits >> 23) & 0xFF) - 127 + ((bits & 0x7FFFFF) != 0);
      sbyte = (uint8_t)(e + 127);
      s = __uint_as_float((unsigned)sbyte << 23);
    }
    const float c = fminf(fmaxf(v / s, -6.f), 6.f);
    const float m = fabsf(c);
    unsigned q = 0u;
    if (m > 0.25f) q = 1u;
    if (m >= 0.75f) q = 2u;
    if (m > 1.25f) q = 3u;
    if (m >= 1.75f) q = 4u;
    if (m > 2.5f) q = 5u;
    if (m >= 3.5f) q = 6u;
    if (m > 5.f) q = 7u;
    nib = q | (signbit(c) ? 8u : 0u);
  }
  const unsigned partner = __shfl_xor_sync(0xffffffffu, nib, 1);
  if (i >= n) return;
  const long long r = i / D;
  const int col = (int)(i % D);
  uint8_t* yrow = y + r * (long long)row_bytes;
  if ((col & 1) == 0) yrow[col >> 1] = (uint8_t)(nib | (partner << 4));
  if ((col & (block - 1)) == 0) yrow[(D >> 1) + (col / block)] = sbyte;
  const int tail0 = (D >> 1) + (D / block);
  if (col == 0 && row_bytes > tail0) {
    for (int p = tail0; p < row_bytes; ++p) yrow[p] = 0u;
  }
}
__global__ void fp4_unpack_kernel(const uint8_t* __restrict__ x, __nv_bfloat16* __restrict__ y, long long rows, int D, int block, int e4m3, int row_bytes) {
  pdl_entry();
  const long long n = rows * (long long)D;
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const long long r = i / D;
  const int col = (int)(i % D);
  const uint8_t* xrow = x + r * (long long)row_bytes;
  const uint8_t byte = xrow[col >> 1];
  const unsigned nib = (col & 1) ? (byte >> 4) : (byte & 0xFu);
  const uint8_t sbyte = xrow[(D >> 1) + (col / block)];
  float s;
  if (e4m3) {
    __nv_fp8_e4m3 f8;
    f8.__x = sbyte;
    s = float(f8);
  } else {
    s = __uint_as_float((unsigned)sbyte << 23);
  }
  y[i] = __float2bfloat16(fp4_e2m1_lut(nib) * s);
}

// Engram gate (model.rs Model::engram after the wkv projection): per (row t, stream c) of h [T, hc, D] BF16 with
// key = kv[t, c D : (c + 1) D], value = kv[t, hc D :] (BF16): rstd = rsqrt(mean(h^2) + eps) rsqrt(mean(key^2) + eps),
// dot = sum(h qk key) rstd / sqrt(D), gate = sigmoid(sign(dot) sqrt(max(|dot|, 1e-6))), out = bf16(h + gate value).
// One CTA per (t, c), fixed summation order: a row's result does not depend on T (libtorch's reductions do).
__global__ void engram_gate_kernel(const __nv_bfloat16* __restrict__ h, const __nv_bfloat16* __restrict__ kv, const float* __restrict__ qk,
                                   int qk_stride, __nv_bfloat16* __restrict__ out, int hc, int D, float eps, float inv_sqrt_d) {
  pdl_entry();
  const int t = blockIdx.x / hc, c = blockIdx.x % hc;
  const __nv_bfloat16* hr = h + ((long long)t * hc + c) * D;
  const __nv_bfloat16* kr = kv + (long long)t * (hc + 1) * D + (long long)c * D;
  const __nv_bfloat16* vr = kv + (long long)t * (hc + 1) * D + (long long)hc * D;
  const float* q = qk + (long long)c * qk_stride;
  float sh = 0.f, sk = 0.f, sd = 0.f;
  for (int i = threadIdx.x; i < D; i += blockDim.x) {
    const float a = __bfloat162float(hr[i]), k = __bfloat162float(kr[i]);
    sh = __fadd_rn(sh, __fmul_rn(a, a)); sk = __fadd_rn(sk, __fmul_rn(k, k)); sd = __fadd_rn(sd, __fmul_rn(__fmul_rn(a, q[i]), k));
  }
  __shared__ float red[3][32];
  for (int o = 16; o; o >>= 1) {
    sh += __shfl_xor_sync(0xffffffffu, sh, o); sk += __shfl_xor_sync(0xffffffffu, sk, o); sd += __shfl_xor_sync(0xffffffffu, sd, o);
  }
  const int wid = threadIdx.x >> 5, nw = blockDim.x >> 5;
  if ((threadIdx.x & 31) == 0) { red[0][wid] = sh; red[1][wid] = sk; red[2][wid] = sd; }
  __syncthreads();
  if (threadIdx.x == 0) {
    float a = 0.f, b = 0.f, d = 0.f;
    for (int w = 0; w < nw; ++w) { a += red[0][w]; b += red[1][w]; d += red[2][w]; }
    const float rstd = rsqrtf(a * (1.f / D) + eps) * rsqrtf(b * (1.f / D) + eps);
    const float dot = d * rstd * inv_sqrt_d;
    const float g = copysignf(sqrtf(fmaxf(fabsf(dot), 1e-6f)), dot);
    red[0][0] = 1.f / (1.f + expf(-g));
  }
  __syncthreads();
  const float gate = red[0][0];
  __nv_bfloat16* orow = out + ((long long)t * hc + c) * D;
  for (int i = threadIdx.x; i < D; i += blockDim.x)
    orow[i] = __float2bfloat16(__fadd_rn(__bfloat162float(hr[i]), __fmul_rn(gate, __bfloat162float(vr[i]))));
}
// Window commit (model.rs attn_mid): ring[pos[i] % w] = kv[i] for the last min(t, w) rows i, d % 8 == 0. grid rows.
__global__ void win_commit_kernel(__nv_bfloat16* __restrict__ ring, const __nv_bfloat16* __restrict__ kv, const int64_t* __restrict__ pos,
                                  int t, int w, int d) {
  pdl_entry();
  const int i = t - min(t, w) + blockIdx.x;
  const long long slot = pos[i] % w;
  for (int c = threadIdx.x * 8; c < d; c += blockDim.x * 8)
    *reinterpret_cast<uint4*>(ring + slot * d + c) = *reinterpret_cast<const uint4*>(kv + (long long)i * d + c);
}
// DS41_RING_FUSED: the speculative checkpoint / rollback of a sequence's window rings (one [w, row] BF16 ring per layer,
// slot = position % w) in one launch each instead of an index_select / index_copy per layer. save: rows of positions
// pos0 .. pos0 + n of every ring -> out [L, n, row]; restore: rows j0 .. n of the saved block back to their slots.
// Plain 16-byte copies (the same bytes as the per-layer ops).
struct RingPtrs { void* p[64]; };
__global__ void ring_save_kernel(RingPtrs r, uint4* __restrict__ out, long long pos0, int n, int w, int row16) {
  const int l = blockIdx.x, j = blockIdx.y;
  const uint4* src = (const uint4*)r.p[l] + ((pos0 + j) % w) * row16;
  uint4* dst = out + ((long long)l * n + j) * row16;
  pdl_wait();
  for (int i = threadIdx.x; i < row16; i += blockDim.x) dst[i] = src[i];
  pdl_trigger();
}
__global__ void ring_restore_kernel(RingPtrs r, const uint4* __restrict__ saved, long long pos0, int n, int j0, int w, int row16) {
  const int l = blockIdx.x, j = j0 + blockIdx.y;
  uint4* dst = (uint4*)r.p[l] + ((pos0 + j) % w) * row16;
  const uint4* src = saved + ((long long)l * n + j) * row16;
  pdl_wait();
  for (int i = threadIdx.x; i < row16; i += blockDim.x) dst[i] = src[i];
  pdl_trigger();
}
// A verified linear prefix already has its KV in each layer's distinct graph output.
// Pass pointers by value: no device descriptor allocation or separate upload.
__global__ void ring_prefix_kernel(RingPtrs rings, RingPtrs kv, long long pos0, int w, int row16) {
  const int l = blockIdx.x, j = blockIdx.y;
  uint4* dst = (uint4*)rings.p[l] + ((pos0 + j) % w) * row16;
  const uint4* src = (const uint4*)kv.p[l] + j * row16;
  pdl_wait();
  for (int i = threadIdx.x; i < row16; i += blockDim.x) dst[i] = src[i];
  pdl_trigger();
}
// DS41_MID_GRAPH: win_commit_kernel for the rows of several sequences in one launch (row i of kv into its sequence's
// ring rings[i], slot pos[i] % w; at most 16 rows, all of them kept); rings is a device array rewritten before each replay
__global__ void win_commit_rows_kernel(const unsigned long long* __restrict__ rings, const __nv_bfloat16* __restrict__ kv,
                                       const int64_t* __restrict__ pos, int w, int d) {
  pdl_entry();
  const int i = blockIdx.x;
  __nv_bfloat16* ring = reinterpret_cast<__nv_bfloat16*>(rings[i]);
  if (!ring) return;
  const long long slot = pos[i] % w;
  for (int c = threadIdx.x * 8; c < d; c += blockDim.x * 8)
    *reinterpret_cast<uint4*>(ring + slot * d + c) = *reinterpret_cast<const uint4*>(kv + (long long)i * d + c);
}
} // namespace

extern "C" {
// pinned host memory for staged uploads (cudaHostAlloc: torch's pin_memory(device) warns on every call)
void* ds41_host_alloc(size_t n) { void* p = nullptr; return cudaHostAlloc(&p, n, cudaHostAllocDefault) ? nullptr : p; }
int ds41_host_free(void* p) { return (int)cudaFreeHost(p); }
// dst <- src (n bytes) by the GPU; src may be pinned host memory (GB10: the GPU reads it in place, where cudaMemcpyAsync
// from pinned memory kept the calling thread for the copy's duration)
}  // extern "C"
template <class V>
__global__ void copy_vec_kernel(V* __restrict__ d, const V* __restrict__ s, long long n) {
  for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) d[i] = s[i];
}
template <class V>
static void copy_vec(void* dst, const void* src, long long n, cudaStream_t st) {
  if (n <= 0) return;
  const long long b = (n + 255) / 256;
  copy_vec_kernel<V><<<(int)(b < 4096 ? b : 4096), 256, 0, st>>>((V*)dst, (const V*)src, n);
}
extern "C" {
int ds41_copy_bytes(void* dst, const void* src, long long n, cudaStream_t st) {
  if (n <= 0) return 0;
  // the widest unit dst and src share the alignment of: bytes up to src's boundary, that unit, bytes for the rest
  const uintptr_t x = (uintptr_t)dst ^ (uintptr_t)src;
  const int u = (x & 15) == 0 ? 16 : (x & 7) == 0 ? 8 : (x & 3) == 0 ? 4 : 1;
  long long h = (u - ((uintptr_t)src & (u - 1))) & (u - 1);
  if (h > n) h = n;
  const long long nv = (n - h) / u, tail = (n - h) - nv * u;
  char* d = (char*)dst; const char* s = (const char*)src;
  copy_vec<unsigned char>(d, s, h, st);
  if (u == 16) copy_vec<uint4>(d + h, s + h, nv, st);
  else if (u == 8) copy_vec<uint2>(d + h, s + h, nv, st);
  else if (u == 4) copy_vec<unsigned int>(d + h, s + h, nv, st);
  else copy_vec<unsigned char>(d + h, s + h, nv, st);
  copy_vec<unsigned char>(d + h + nv * u, s + h + nv * u, tail, st);
  return (int)cudaGetLastError();
}
int ds41_win_commit_rows(const void* rings, const void* kv, const int64_t* pos, int t, int w, int d, cudaStream_t st) {
  if (t < 1 || t > w || d % 8) return 1;
  pdl_launch(win_commit_rows_kernel, dim3(t), dim3(64), 0, st, (const unsigned long long*)rings, (const __nv_bfloat16*)kv, pos, w, d);
  return (int)cudaGetLastError();
}
int ds41_ring_prefix(void* const* rings, void* const* kv, int L, long long pos0, int n, int w, long long row_bytes, cudaStream_t st) {
  if (L < 1 || L > 64 || n < 1 || n > w || row_bytes % 16 || row_bytes < 16) return 1;
  RingPtrs r{}, k{};
  for (int l = 0; l < L; ++l) {
    if (((uintptr_t)rings[l] | (uintptr_t)kv[l]) & 15) return 2;
    r.p[l] = rings[l];
    k.p[l] = kv[l];
  }
  pdl_launch(ring_prefix_kernel, dim3(L, n), dim3(64), 0, st, r, k, pos0, w, (int)(row_bytes / 16));
  return (int)cudaGetLastError();
}
int ds41_ring_save(void* const* rings, int L, void* out, long long pos0, int n, int w, long long row_bytes, cudaStream_t st) {
  if (L < 1 || L > 64 || n < 1 || n > w || row_bytes % 16 || ((uintptr_t)out & 15)) return 1;
  RingPtrs r; for (int l = 0; l < L; ++l) { if ((uintptr_t)rings[l] & 15) return 2; r.p[l] = rings[l]; }
  pdl_launch(ring_save_kernel, dim3(L, n), dim3(64), 0, st, r, (uint4*)out, pos0, n, w, (int)(row_bytes / 16));
  return (int)cudaGetLastError();
}
int ds41_ring_restore(void* const* rings, int L, const void* saved, long long pos0, int n, int j0, int w, long long row_bytes, cudaStream_t st) {
  if (L < 1 || L > 64 || n < 1 || n > w || j0 < 0 || row_bytes % 16 || ((uintptr_t)saved & 15)) return 1;
  if (j0 >= n) return 0;
  RingPtrs r; for (int l = 0; l < L; ++l) { if ((uintptr_t)rings[l] & 15) return 2; r.p[l] = rings[l]; }
  pdl_launch(ring_restore_kernel, dim3(L, n - j0), dim3(64), 0, st, r, (const uint4*)saved, pos0, n, j0, w, (int)(row_bytes / 16));
  return (int)cudaGetLastError();
}
int ds41_route_vl(const float* logits, const float* bias, const float* visual, const uint8_t* mask,
                  int64_t* idx, float* w, int T, int E, int K, float scale, cudaStream_t st) {
  if (T < 1) return 0;
  if (E > 384 || K > 8 || K < 1 || K > E) return 1;
  if (route_prefill(T, E, K)) return route_many<true>(logits, bias, idx, w, T, scale, visual, mask, st);
  pdl_launch((route_kernel<true>), dim3((T + 3) / 4), dim3(128), 0, st, logits, bias, idx, w, T, E, K, scale, visual, mask);
  return (int)cudaGetLastError();
}
int ds41_route_r32(const float* x, const float* b, const float* vis, const uint8_t* mask,
                   int64_t* out, int t, int rows, float scale, cudaStream_t st) {
  if (t < 1 || t > rows || ((vis == nullptr) != (mask == nullptr))) return 1;
  if (rows > t) {
    cudaError_t err = cudaMemsetAsync(out + t * 4, 0, (rows - t) * 32, st);
    if (err != cudaSuccess) return (int)err;
  }
  if (route_prefill(t, 384, 6)) {
    if (vis) return route_many<true, true>(x, b, out, nullptr, t, scale, vis, mask, st);
    return route_many<false, true>(x, b, out, nullptr, t, scale, nullptr, nullptr, st);
  }
  if (vis) pdl_launch((route_kernel<true, true>), dim3((t+3)/4), dim3(128), 0, st,
                      x,b,out,(float*)nullptr,t,384,6,scale,vis,mask);
  else pdl_launch((route_kernel<false, true>), dim3((t+3)/4), dim3(128), 0, st,
                  x,b,out,(float*)nullptr,t,384,6,scale,vis,mask);
  return (int)cudaGetLastError();
}
int ds41_r32_unpack(const uint32_t* src,int64_t* ids,uint32_t* w,uint32_t* bits,int rows,cudaStream_t st) {
  if (rows < 1) return 1;
  const int n = rows * 6;
  if (bits) r32_unpack<true><<<(n+255)/256,256,0,st>>>(src,ids,w,bits,n);
  else r32_unpack<false><<<(n+255)/256,256,0,st>>>(src,ids,w,nullptr,n);
  return (int)cudaGetLastError();
}
// Only request an alias of a cudaHostAlloc buffer before capture.
// A platform without host mapping continues to use asynchronous D2H.
uint8_t* ds41_route_alias(uint8_t* p) {
  void* alias = nullptr;
  const cudaError_t e = cudaHostGetDevicePointer(&alias, p, 0);
  if (e != cudaSuccess) {
    if (e == cudaErrorNotSupported || e == cudaErrorInvalidValue) (void)cudaGetLastError();
    return nullptr;
  }
  return static_cast<uint8_t*>(alias);
}
int ds41_route_bridge(const float* logits, const float* bias, unsigned* packet,
                      int rows, int layers, cudaStream_t st) {
  if (!packet || !logits || !bias || rows != 127 || (layers != 8 && layers != 12)) return 1;
  return (int)pdl_launch(route_bridge_kernel, dim3(rows * layers), dim3(32), 0, st,
                         logits, bias, packet, layers);
}

int ds41_route_window(const int64_t* top, const float* logits, const float* bias,
                       unsigned* packet, int rows, int last, cudaStream_t st) {
  if (!top || !packet || !logits || !bias || rows < 65 || rows > 128) return 1;
  return (int)pdl_launch(route_window_kernel, dim3(rows), dim3(32), 0, st,
                         top, logits, bias, packet, rows, last != 0);
}

int ds41_route_ahead(const float* logits, const float* bias, int64_t* ih, float* wh,
                      int t, float* history, cudaStream_t st) {
  if (!ih || !wh || !logits || !bias || t < 1 || t > 32) return 1;
  if (route_block()) {
    return (int)pdl_launch((route_block_kernel<true, false>), dim3(t), dim3(384), 0, st, logits, bias,
                           static_cast<int64_t*>(nullptr), static_cast<float*>(nullptr), t, 1.f, ih, wh, history, RoutePrior{});
  }
  return (int)pdl_launch(route_ahead_kernel, dim3(t), dim3(32), 0, st, logits, bias, ih, wh, history);
}
int ds41_route_prior(const float* logits, const float* bias, int64_t* ih, float* wh, int t,
                      float* history, const int64_t* ids, const float* weights, const uint8_t* table, cudaStream_t st) {
  if (!ih || !wh || !logits || !bias || !ids || !weights || !table || t < 1 || t > 32 || !route_block()) return 1;
  RoutePrior prior{ids, weights, reinterpret_cast<const __nv_bfloat16*>(table)};
  return (int)pdl_launch((route_block_kernel<true, false, true>), dim3(t), dim3(384), 0, st, logits, bias,
                         static_cast<int64_t*>(nullptr), static_cast<float*>(nullptr), t, 1.f, ih, wh, history, prior);
}
int ds41_route_mirror(const float* logits, const float* bias, int64_t* idx, float* w,
                      int T, int E, int K, float scale, int64_t* ih, float* wh, float* history, cudaStream_t st) {
  if (!ih || !wh || T < 1 || T > 32 || E > 384 || K > 8 || K < 1 || K > E) return 1;
  if (E == 384 && K == 6 && route_block()) {
    return (int)pdl_launch((route_block_kernel<false, true>), dim3(T), dim3(384), 0, st,
                           logits, bias, idx, w, T, scale, ih, wh, history, RoutePrior{});
  }
  if (history) {
    if (E != 384 || K != 6 || !route_redux(E, K)) return 1;
    return (int)pdl_launch(route_observe_kernel, dim3(T), dim3(32), 0, st,
                           logits, bias, idx, w, T, scale, ih, wh, history);
  }
  pdl_launch((route_redux(E, K) ? route_mirror_kernel<true> : route_mirror_kernel<false>), dim3(T), dim3(32), 0, st, logits, bias, idx, w, T, E, K, scale, ih, wh);
  return (int)cudaGetLastError();
}
int ds41_route_transfer(const int64_t* idx, const float* w, int64_t* ih, float* wh, int n, cudaStream_t st) {
  if (!ih || !wh || n < 1 || n > 512) return 1;
  route_transfer_kernel<<<1,128,0,st>>>(idx,w,ih,wh,n);
  return (int)cudaGetLastError();
}
int ds41_route(const float* logits, const float* bias, int64_t* idx, float* w, int T, int E, int K, float scale, cudaStream_t st) {
  if (T < 1) return 0;
  if (E > 384 || K > 8 || K < 1 || K > E) return 1;
  static const bool fast_route = !(std::getenv("DS41_ROUTE_FAST") && std::getenv("DS41_ROUTE_FAST")[0] == '0');
  if (fast_route && T <= 32) {
    if (E == 384 && K == 6 && route_block()) {
      return (int)pdl_launch((route_block_kernel<false, false>), dim3(T), dim3(384), 0, st, logits, bias,
                             idx, w, T, scale, static_cast<int64_t*>(nullptr), static_cast<float*>(nullptr),
                             static_cast<float*>(nullptr), RoutePrior{});
    }
    pdl_launch((route_redux(E, K) ? route_small_kernel<true> : route_small_kernel<false>), dim3(T), dim3(32), 0, st, logits, bias, idx, w, T, E, K, scale);
  } else {
    if (route_prefill(T, E, K)) return route_many<false>(logits, bias, idx, w, T, scale, nullptr, nullptr, st);
    pdl_launch((route_kernel<false>), dim3((T + 3) / 4), dim3(128), 0, st, logits, bias, idx, w, T, E, K, scale, (const float*)nullptr, (const uint8_t*)nullptr);
  }
  return (int)cudaGetLastError();
}
// Fused vocab-sliced embedding gather into FP32 (out-of-slice tokens -> 0.f) for ar_bf16 / rs_allreduce_b16.
// 1 launch + BF16-on-wire RDMA allreduce (100% bitwise identical since exactly 1 rank owns each token ID).
__global__ void embed_slice_f32_kernel(const __nv_bfloat16* __restrict__ emb, const int64_t* __restrict__ ids,
                                       float* __restrict__ out, int T, int D4, int64_t v0, int64_t vlen) {
  const int r = blockIdx.x;
  if (r >= T) return;
  const int64_t loc = ids[r] - v0;
  const bool ok = (loc >= 0 && loc < vlen);
  const uint2* src = ok ? reinterpret_cast<const uint2*>(emb + loc * (long long)D4 * 4) : nullptr;
  float4* dst = reinterpret_cast<float4*>(out + (long long)r * D4 * 4);
  for (int i = threadIdx.x; i < D4; i += blockDim.x) {
    if (ok) {
      const uint2 u = src[i];
      const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
      const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
      dst[i] = make_float4(a.x, a.y, b.x, b.y);
    } else {
      dst[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    }
  }
}
__global__ void embed_slice_b16_kernel(const __nv_bfloat16* __restrict__ emb, const int64_t* __restrict__ ids,
                                       __nv_bfloat16* __restrict__ out, int T, int D8, int64_t v0, int64_t vlen) {
  const int r = blockIdx.x;
  if (r >= T) return;
  const int64_t loc = ids[r] - v0;
  const bool ok = (loc >= 0 && loc < vlen);
  const uint4* src = ok ? reinterpret_cast<const uint4*>(emb + loc * (long long)D8 * 8) : nullptr;
  uint4* dst = reinterpret_cast<uint4*>(out + (long long)r * D8 * 8);
  const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
  for (int i = threadIdx.x; i < D8; i += blockDim.x) dst[i] = ok ? src[i] : zero;
}
int ds41_embed_slice_b16(const void* emb, const int64_t* ids, void* out, int T, int D, int64_t v0, int64_t vlen, cudaStream_t st) {
  if (T < 1 || D % 8) return 1;
  embed_slice_b16_kernel<<<T, 256, 0, st>>>((const __nv_bfloat16*)emb, ids, (__nv_bfloat16*)out, T, D / 8, v0, vlen);
  return (int)cudaGetLastError();
}
int ds41_embed_slice_f32(const void* emb, const int64_t* ids, float* out, int T, int D, int64_t v0, int64_t vlen, cudaStream_t st) {
  if (T < 1 || D % 4) return 1;
  embed_slice_f32_kernel<<<T, 256, 0, st>>>((const __nv_bfloat16*)emb, ids, out, T, D / 4, v0, vlen);
  return (int)cudaGetLastError();
}
int ds41_swiglu_quant_fp8_b16(const void* gu, void* q, void* s_out, int T, int I, float lim, cudaStream_t st) {
  if (T < 1 || I % 32) return 1;
  const long long blks = (long long)T * (I / 32);
  pdl_launch(swiglu_quant_fp8_b16_kernel, dim3((unsigned)((blks + 7) / 8)), dim3(256), 0, st, (const __nv_bfloat16*)gu, (uint8_t*)q, (uint8_t*)s_out, T, I, lim);
  return (int)cudaGetLastError();
}
int ds41_swiglu_quant_fp8(const float* gu, void* q, void* s_out, int T, int I, float lim, cudaStream_t st) {
  if (T < 1 || I % 32) return 1;
  const long long blks = (long long)T * (I / 32);
  pdl_launch(swiglu_quant_fp8_kernel, dim3((unsigned)((blks + 7) / 8)), dim3(256), 0, st, gu, (uint8_t*)q, (uint8_t*)s_out, T, I, lim);
  return (int)cudaGetLastError();
}
int ds41_swiglu_quant(const float* gu, void* out, int T, int I, float lim, cudaStream_t st) {
  if (T < 1) return 0;
  if (I % 32) return 1;
  const long long blocks = (long long)T * (I / 32);
  pdl_launch(swiglu_quant_kernel, dim3((unsigned)((blocks + 7) / 8)), dim3(256), 0, st, gu, (__nv_bfloat16*)out, T, I, lim);
  return (int)cudaGetLastError();
}
int ds41_fp4_quant(const void* x, void* y, long long n, int block, int e4m3, cudaStream_t st) {
  if (n < 1) return 0;
  if ((block != 16 && block != 32) || n % block) return 1;
  pdl_launch(fp4_quant_kernel, dim3((unsigned)((n + 255) / 256)), dim3(256), 0, st, (const __nv_bfloat16*)x, (__nv_bfloat16*)y, n, block, e4m3);
  return (int)cudaGetLastError();
}
int ds41_fp4_pack(const void* x, void* y, long long rows, int D, int block, int e4m3, int row_bytes, cudaStream_t st) {
  if (rows < 1) return 0;
  if ((block != 16 && block != 32) || D % block || row_bytes < (D >> 1) + (D / block)) return 1;
  const long long n = rows * (long long)D;
  pdl_launch(fp4_pack_kernel, dim3((unsigned)((n + 255) / 256)), dim3(256), 0, st, (const __nv_bfloat16*)x, (uint8_t*)y, rows, D, block, e4m3, row_bytes);
  return (int)cudaGetLastError();
}
int ds41_fp4_unpack(const void* x, void* y, long long rows, int D, int block, int e4m3, int row_bytes, cudaStream_t st) {
  if (rows < 1) return 0;
  if ((block != 16 && block != 32) || D % block || row_bytes < (D >> 1) + (D / block)) return 1;
  const long long n = rows * (long long)D;
  pdl_launch(fp4_unpack_kernel, dim3((unsigned)((n + 255) / 256)), dim3(256), 0, st, (const uint8_t*)x, (__nv_bfloat16*)y, rows, D, block, e4m3, row_bytes);
  return (int)cudaGetLastError();
}
int ds41_engram_gate(const void* h, const void* kv, const float* qk, int qk_stride, void* out, int T, int hc, int D, float eps, cudaStream_t st) {
  if (T < 1) return 0;
  pdl_launch(engram_gate_kernel, dim3(T * hc), dim3(256), 0, st, (const __nv_bfloat16*)h, (const __nv_bfloat16*)kv, qk, qk_stride,
             (__nv_bfloat16*)out, hc, D, eps, 1.f / sqrtf((float)D));
  return (int)cudaGetLastError();
}
int ds41_win_commit(void* ring, const void* kv, const int64_t* pos, int t, int w, int d, cudaStream_t st) {
  if (t < 1) return 0;
  if (d % 8) return 1;
  pdl_launch(win_commit_kernel, dim3(t < w ? t : w), dim3(64), 0, st, (__nv_bfloat16*)ring, (const __nv_bfloat16*)kv, pos, t, w, d);
  return (int)cudaGetLastError();
}
int ds41_rms_norm(const void* x, const void* w, void* y, int rows, int n, float eps, cudaStream_t st) {
  if (rows < 1) return 0;
  if (n % 8 == 0 && n <= 8 * 2 * 512 && !std::getenv("DS41_RMS_GENERIC")) {
    const int nv = n / 8, threads = ((nv + 1) / 2 + 31) / 32 * 32;
    pdl_launch(rms_norm_vec_kernel, dim3(rows), dim3(threads), 0, st, (const __nv_bfloat16*)x, (const __nv_bfloat16*)w, (__nv_bfloat16*)y, n, eps, SparkClamp{});
    return (int)cudaGetLastError();
  }
  const int threads = n >= 2048 ? 512 : n >= 512 ? 256 : 128;
  pdl_launch(rms_norm_kernel, dim3(rows), dim3(threads), 0, st, (const __nv_bfloat16*)x, (const __nv_bfloat16*)w, (__nv_bfloat16*)y, n, eps);
  return (int)cudaGetLastError();
}
/// The clamped-site variant (docs/abliteration.md §3): BF16 x/w and a vec-eligible n (the 5120 sublayer-input shapes),
/// else -1 and the caller falls back to the row kernel. `cl`'s count pointer may be offset to the caller's row base
/// (the encoder two-micro-batch path).
int ds41_rms_norm_cl(const void* x, const void* w, void* y, int rows, int n, float eps, const SparkClamp* cl, cudaStream_t st) {
  if (rows < 1) return 0;
  if (!cl || !cl->d || n % 8 || n > 8 * 2 * 512 || std::getenv("DS41_RMS_GENERIC")) return -1;
  const int nv = n / 8, threads = ((nv + 1) / 2 + 31) / 32 * 32;
  const SparkClamp c = *cl;
  static const bool two = !(std::getenv("DS41_RMS_CL2") && std::getenv("DS41_RMS_CL2")[0] == '0');
  static const bool clp = !(std::getenv("DS41_RMS_CLP") && std::getenv("DS41_RMS_CLP")[0] == '0');
  // one row per CTA (the R = 2 instance agreed bitwise in the stand-alone test but made batched decode nondeterministic
  // under PDL in the clamp golden, cause not found: not used)
  if (clp && c.k <= 4 && threads <= 320 && rows <= 16) {
    pdl_launch((rms_norm_clp_kernel<4, 1>), dim3(rows), dim3(threads), 0, st, (const __nv_bfloat16*)x, (const __nv_bfloat16*)w, (__nv_bfloat16*)y, rows, n, eps, c);
    return (int)cudaGetLastError();
  }
  if (two && c.k <= 4 && rows >= 2) {
    pdl_launch(rms_norm_cl2_kernel<4>, dim3((rows + 1) / 2), dim3(threads), 0, st, (const __nv_bfloat16*)x, (const __nv_bfloat16*)w, (__nv_bfloat16*)y, rows, n, eps, c);
    return (int)cudaGetLastError();
  }
  pdl_launch(rms_norm_vec_kernel, dim3(rows), dim3(threads), 0, st, (const __nv_bfloat16*)x, (const __nv_bfloat16*)w, (__nv_bfloat16*)y, n, eps, c);
  return (int)cudaGetLastError();
}
int ds41_rms_shards_q8(const void* x, const void* w, void* y, void* yq, void* ys, int rows, int share, float eps, cudaStream_t st) {
  if (rows < 2 || rows > 32 || (share != 608 && share != 896)) return -1;
  static const bool on = !(std::getenv("DS41_NORM_Q8") && std::getenv("DS41_NORM_Q8")[0] == '0');
  if (!on || std::getenv("DS41_RMS_GENERIC")) return -1;
  SparkClamp c{};
  if (share == 608)
    pdl_launch((rms_norm_q8_1row_kernel<false, 1, true, 608>), dim3(rows), dim3(96), 0, st, (const __nv_bfloat16*)x, (const __nv_bfloat16*)w, (__nv_bfloat16*)y, (uint8_t*)yq, (uint8_t*)ys, rows, rows, 1280, share, eps, c);
  else
    pdl_launch((rms_norm_q8_1row_kernel<false, 1, true, 896>), dim3(rows), dim3(96), 0, st, (const __nv_bfloat16*)x, (const __nv_bfloat16*)w, (__nv_bfloat16*)y, (uint8_t*)yq, (uint8_t*)ys, rows, rows, 1280, share, eps, c);
  return (int)cudaGetLastError();
}
int ds41_rms_norm_cl_q8(const void* x, const void* w, void* y, void* yq, void* ys, int rows, int pad_rows, int n, int x_ld, float eps, const SparkClamp* cl, cudaStream_t st) {
  if (pad_rows < rows || pad_rows < 1) return 0;
  static const bool on = !(std::getenv("DS41_NORM_Q8") && std::getenv("DS41_NORM_Q8")[0] == '0');
  if (!on || n % 32 || x_ld % 8 || x_ld < n || n > 8 * 2 * 512 || std::getenv("DS41_RMS_GENERIC")) return -1;
  const int nv = n / 8, threads = ((nv + 1) / 2 + 31) / 32 * 32;
  SparkClamp c{};
  if (cl && cl->d) c = *cl;
  if (c.k > 4) return -1;
  if (pad_rows <= 64 || x_ld != n) {
    const bool has_cl = (c.d != nullptr && c.k > 0);
    if (!has_cl) {
      if (y) pdl_launch((rms_norm_q8_1row_kernel<false, 1, true>), dim3(pad_rows), dim3(threads), 0, st, (const __nv_bfloat16*)x, (const __nv_bfloat16*)w, (__nv_bfloat16*)y, (uint8_t*)yq, (uint8_t*)ys, rows, pad_rows, n, x_ld, eps, c);
      else pdl_launch((rms_norm_q8_1row_kernel<false, 1, false>), dim3(pad_rows), dim3(threads), 0, st, (const __nv_bfloat16*)x, (const __nv_bfloat16*)w, (__nv_bfloat16*)nullptr, (uint8_t*)yq, (uint8_t*)ys, rows, pad_rows, n, x_ld, eps, c);
    } else {
      if (y) pdl_launch((rms_norm_q8_1row_kernel<true, 4, true>), dim3(pad_rows), dim3(threads), 0, st, (const __nv_bfloat16*)x, (const __nv_bfloat16*)w, (__nv_bfloat16*)y, (uint8_t*)yq, (uint8_t*)ys, rows, pad_rows, n, x_ld, eps, c);
      else pdl_launch((rms_norm_q8_1row_kernel<true, 4, false>), dim3(pad_rows), dim3(threads), 0, st, (const __nv_bfloat16*)x, (const __nv_bfloat16*)w, (__nv_bfloat16*)nullptr, (uint8_t*)yq, (uint8_t*)ys, rows, pad_rows, n, x_ld, eps, c);
    }
    return (int)cudaGetLastError();
  }
  static const bool rows3 = [] {
    const char* e = std::getenv("DS41_NORM_ROWS");
    return e && e[0] == '1' && !e[1];
  }();
  if (rows3 && n == 5120 && rows > 0 && pad_rows <= (1 << 20) && c.k == 3 &&
      c.tau && c.lo && !(reinterpret_cast<uintptr_t>(c.d) & 15)) {
    if (y)
      pdl_launch((rms3::norm_q8<true>), dim3(pad_rows), dim3(320), 0, st,
                 (const __nv_bfloat16*)x, (const __nv_bfloat16*)w, (__nv_bfloat16*)y, (uint8_t*)yq,
                 (uint8_t*)ys, rows, eps, c);
    else
      pdl_launch((rms3::norm_q8<false>), dim3(pad_rows), dim3(320), 0, st,
                 (const __nv_bfloat16*)x, (const __nv_bfloat16*)w, (__nv_bfloat16*)nullptr, (uint8_t*)yq,
                 (uint8_t*)ys, rows, eps, c);
    static const int report = std::fprintf(stderr, "[ds41] ordered RMSNorm K=3, 5120 columns\n");
    (void)report;
    return (int)cudaGetLastError();
  }
  if (y) pdl_launch((rms_norm_cl2_q8_kernel<4, true>), dim3((pad_rows + 1) / 2), dim3(threads), 0, st, (const __nv_bfloat16*)x, (const __nv_bfloat16*)w, (__nv_bfloat16*)y, (uint8_t*)yq, (uint8_t*)ys, rows, pad_rows, n, eps, c);
  else pdl_launch((rms_norm_cl2_q8_kernel<4, false>), dim3((pad_rows + 1) / 2), dim3(threads), 0, st, (const __nv_bfloat16*)x, (const __nv_bfloat16*)w, (__nv_bfloat16*)nullptr, (uint8_t*)yq, (uint8_t*)ys, rows, pad_rows, n, eps, c);
  return (int)cudaGetLastError();
}
int ds41_f32_to_act_quant_fp8(const float* x, void* q, void* s, int rows, int n, cudaStream_t st) {
  if (rows < 1) return 0;
  if (n % 32) return -1;
  const long long blocks = (long long)rows * (n / 32);
  pdl_launch(f32_to_act_quant_fp8_kernel, dim3((unsigned)((blocks + 7) / 8)), dim3(256), 0, st, x, (uint8_t*)q, (uint8_t*)s, blocks);
  return (int)cudaGetLastError();
}
int ds41_rmsn_rope_act_quant_strided(const void* x, int x_ld, const void* w, const int64_t* pos, const float* freqs, void* out, int rows, int d, int rd, float eps, int inverse, cudaStream_t st) {
  if (rows < 1) return 0;
  if (d < 32 || d > 1024 || (d & 31) != 0 || (rd & 1) != 0 || rd > d || x_ld < d) return -1;
  pdl_launch(rmsn_rope_act_quant_row_kernel, dim3(rows), dim3(d), 0, st, (const __nv_bfloat16*)x, x_ld, (const __nv_bfloat16*)w, pos, freqs, (__nv_bfloat16*)out, rows, d, rd, eps, inverse);
  return (int)cudaGetLastError();
}
int ds41_mtp_seed_kv_commit(const void* kv_all, const void* const* ws, const float* const* freqs, void* const* wins,
                            int rows, int n_mtp, int d, int rd, int64_t pos0, int64_t window, float eps, cudaStream_t st) {
  if (rows < 1 || n_mtp < 1 || n_mtp > 4) return -1;
  if (d < 32 || d > 1024 || (d & 31) != 0 || (rd & 1) != 0 || rd > d || window < 1) return -1;
  MtpSeedDesc desc{};
  for (int i = 0; i < n_mtp; ++i) {
    desc.w[i] = (const __nv_bfloat16*)ws[i];
    desc.freqs[i] = freqs[i];
    desc.win[i] = (__nv_bfloat16*)wins[i];
  }
  pdl_launch(mtp_seed_kv_commit_kernel, dim3(rows, n_mtp), dim3(d), 0, st, (const __nv_bfloat16*)kv_all, desc, rows, n_mtp, d, rd, pos0, window, eps);
  return (int)cudaGetLastError();
}
int ds41_rope(const void* x, const int64_t* pos, const float* freqs, void* y, int rows, int H, int d, int rd, int inverse, cudaStream_t st) {
  if (rows < 1) return 0;
  if (rd % 2 || rd > d || d % 8 || (d - rd) % 8 || rd / 2 > 128) return 1;
  static const bool share = std::getenv("DS41_ROPE_SHARE") &&
                            std::getenv("DS41_ROPE_SHARE")[0] == '1';
  // Restrict the fast path to the large, in-place rotations. Separate
  // CTAs per head still win on small decode batches. Even row strides
  // and an aligned base are required for paired BF16 accesses.
  if (share && x == y && rd == 64 && d <= 512 && H >= 4 && H <= 64 &&
      rows >= (H >= 16 ? 128 : 256) && rows <= (1 << 22) &&
      (reinterpret_cast<uintptr_t>(y) & 3) == 0) {
    static const bool logged = [] {
      std::fprintf(stderr, "[ds41] RoPE reuses angles across heads\n");
      return true;
    }();
    (void)logged;
    auto* out = static_cast<__nv_bfloat16*>(y);
    const int r = H >= 32 ? 16 : (H >= 8 ? 8 : 4);
    const int tiles = rows * ((H + r - 1) / r);
    const dim3 grid((tiles + 3) / 4), block(128);
    if (r == 16)
      pdl_launch(rope_share<16>, grid, block, 0, st, out, pos, freqs, rows, H, d, inverse);
    else if (r == 8)
      pdl_launch(rope_share<8>, grid, block, 0, st, out, pos, freqs, rows, H, d, inverse);
    else
      pdl_launch(rope_share<4>, grid, block, 0, st, out, pos, freqs, rows, H, d, inverse);
    return (int)cudaGetLastError();
  }
  pdl_launch(rope_kernel, dim3(dim3(rows, H)), dim3(128), 0, st, (const __nv_bfloat16*)x, pos, freqs, (__nv_bfloat16*)y, H, d, rd, inverse);
  return (int)cudaGetLastError();
}
// act_quant32(rope(x)) [rows, H, d] -> y (rope_act_quant_kernel; bitwise the two kernels in turn)
int ds41_rope_act_quant(const void* x, const int64_t* pos, const float* freqs, void* y, int rows, int H, int d, int rd, int inverse, cudaStream_t st) {
  if (rows < 1) return 0;
  if (rd % 2 || rd > d || (d - rd) % 8 || d % 32) return 1;
  const long long blocks = (long long)rows * H * d / 32;
  pdl_launch(rope_act_quant_kernel, dim3((unsigned)((blocks + 7) / 8)), dim3(256), 0, st, (const __nv_bfloat16*)x, pos, freqs, (__nv_bfloat16*)y, blocks, H, d, rd, inverse);
  return (int)cudaGetLastError();
}
__global__ void bias_silu_bf16_kernel(const float* __restrict__ x, const float* __restrict__ b, __nv_bfloat16* __restrict__ out, int rows, int cols) {
  pdl_entry();
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = rows * cols;
  if (idx >= total) return;
  const float v = x[idx] + b[idx % cols];
  out[idx] = __float2bfloat16(v / (1.0f + expf(-v)));
}

__global__ void axpy_bias_kernel(const float* __restrict__ base, const float* __restrict__ delta, const float* __restrict__ b, float* __restrict__ out, float alpha, int rows, int cols) {
  pdl_entry();
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = rows * cols;
  if (idx >= total) return;
  out[idx] = base[idx] * alpha + delta[idx] + b[idx % cols];
}

int ds41_bias_silu_bf16(const float* x, const float* b, void* out, int rows, int cols, cudaStream_t st) {
  const int n = rows * cols;
  if (n <= 0) return 0;
  pdl_launch(bias_silu_bf16_kernel, dim3((unsigned)((n + 255) / 256)), dim3(256), 0, st, x, b, (__nv_bfloat16*)out, rows, cols);
  return (int)cudaGetLastError();
}

int ds41_axpy_bias(const float* base, const float* delta, const float* b, float* out, float alpha, int rows, int cols, cudaStream_t st) {
  const int n = rows * cols;
  if (n <= 0) return 0;
  pdl_launch(axpy_bias_kernel, dim3((unsigned)((n + 255) / 256)), dim3(256), 0, st, base, delta, b, out, alpha, rows, cols);
  return (int)cudaGetLastError();
}

int ds41_rope_act_quant_q8(const void* x, const int64_t* pos, const float* freqs, void* oq, void* os, int rows, int H, int d, int rd, int inverse, cudaStream_t st) {
  if (rows < 1) return 0;
  if (rd % 2 || rd > d || (d - rd) % 8 || d % 32) return 1;
  const long long blocks = (long long)rows * H * d / 32;
  pdl_launch(rope_act_quant_q8_kernel, dim3((unsigned)((blocks + 7) / 8)), dim3(256), 0, st, (const __nv_bfloat16*)x, pos, freqs, (uint8_t*)oq, (uint8_t*)os, blocks, H, d, rd, inverse);
  return (int)cudaGetLastError();
}
}

// PDL suspended during prefill (ds41_pdl.cuh): returns the previous value
extern "C" int ds41_pdl_suspend = 0;
extern "C" int ds41_pdl_prefill(int on) { const int was = ds41_pdl_suspend; ds41_pdl_suspend = on; return was; }

// ds41-kernel-test: the clamped norm kernels on random rows, thresholds tight enough that the clamp and the count gate
// trigger: old vec (1 row / CTA), old cl2 (2 rows / CTA), clp<4,1>, clp<4,2>; outputs and counts compared bitwise
// (mismatching elements returned: [0] clp1 vs vec, [1] clp2 vs vec, [2] cl2 vs vec, [3] count mismatches)
extern "C" int ds41_rms_clp_selftest(int rows, int n, int k, int minc, long long* out) {
  const int nv = n / 8, threads = ((nv + 1) / 2 + 31) / 32 * 32;
  std::vector<__nv_bfloat16> hx((size_t)rows * n), hw(n);
  std::vector<float> hd((size_t)k * n), ht(k), hl(k);
  unsigned s = 12345;
  auto rnd = [&]() { s = s * 1664525u + 1013904223u; return ((s >> 8) & 0xffff) / 32768.f - 1.f; };
  for (auto& v : hx) v = __float2bfloat16(rnd() * 3.f);
  for (auto& v : hw) v = __float2bfloat16(1.f + 0.2f * rnd());
  for (auto& v : hd) v = rnd() * 0.02f;
  for (int j = 0; j < k; ++j) { ht[j] = 0.05f * (j - 1); hl[j] = -0.05f; }
  __nv_bfloat16 *x, *w, *y[4]; float *d, *t, *l; int* cnt[4];
  cudaMalloc(&x, hx.size() * 2); cudaMalloc(&w, n * 2); cudaMalloc(&d, hd.size() * 4); cudaMalloc(&t, k * 4); cudaMalloc(&l, k * 4);
  for (int i = 0; i < 4; ++i) { cudaMalloc(&y[i], hx.size() * 2); cudaMalloc(&cnt[i], rows * 4); cudaMemset(cnt[i], 0, rows * 4); }
  cudaMemcpy(x, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice); cudaMemcpy(w, hw.data(), n * 2, cudaMemcpyHostToDevice);
  cudaMemcpy(d, hd.data(), hd.size() * 4, cudaMemcpyHostToDevice); cudaMemcpy(t, ht.data(), k * 4, cudaMemcpyHostToDevice); cudaMemcpy(l, hl.data(), k * 4, cudaMemcpyHostToDevice);
  for (int pass = 0; pass < 3; ++pass)   // three sites of a pass: reset on the first, the count accumulates
    for (int i = 0; i < 4; ++i) {
      SparkClamp c{d, t, l, nullptr, k, cnt[i], minc, pass == 0};
      if (i == 0) rms_norm_vec_kernel<<<rows, threads>>>(x, w, y[i], n, 1e-6f, c);
      if (i == 1) rms_norm_clp_kernel<4, 1><<<rows, threads>>>(x, w, y[i], rows, n, 1e-6f, c);
      if (i == 2) rms_norm_clp_kernel<4, 2><<<(rows + 1) / 2, threads>>>(x, w, y[i], rows, n, 1e-6f, c);
      if (i == 3) rms_norm_cl2_kernel<4><<<(rows + 1) / 2, threads>>>(x, w, y[i], rows, n, 1e-6f, c);
    }
  if (cudaDeviceSynchronize()) return 1;
  std::vector<uint16_t> hy[4]; std::vector<int> hc[4];
  for (int i = 0; i < 4; ++i) { hy[i].resize(hx.size()); hc[i].resize(rows); cudaMemcpy(hy[i].data(), y[i], hx.size() * 2, cudaMemcpyDeviceToHost); cudaMemcpy(hc[i].data(), cnt[i], rows * 4, cudaMemcpyDeviceToHost); }
  for (int i = 0; i < 4; ++i) out[i] = 0;
  for (size_t e = 0; e < hx.size(); ++e) { out[0] += hy[1][e] != hy[0][e]; out[1] += hy[2][e] != hy[0][e]; out[2] += hy[3][e] != hy[0][e]; }
  for (int r = 0; r < rows; ++r) out[3] += (hc[1][r] != hc[0][r]) + (hc[2][r] != hc[0][r]) + (hc[3][r] != hc[0][r]);
  long long trig = 0; for (int r = 0; r < rows; ++r) trig += hc[0][r];
  out[4] = trig;
  cudaFree(x); cudaFree(w); cudaFree(d); cudaFree(t); cudaFree(l); for (int i = 0; i < 4; ++i) { cudaFree(y[i]); cudaFree(cnt[i]); }
  return 0;
}

// Fused DSpark Markov step finalize: picks winning token across TP ranks from packet [world, B, 2],
// computes cf = cf_x[b * blk + j] + dot(emb[b], conf_m), writes next_out[b] (int64) and out_j[b, 0..2].
// Replaces ~12 tiny kernels per Markov step (60 launches / draft round) with 1 warp/seq.
__global__ __launch_bounds__(32) void markov_step_fin_kernel(
    const float* __restrict__ packet, int world, int B,
    const __nv_bfloat16* __restrict__ emb, const float* __restrict__ conf_m, int rank_dim,
    const float* __restrict__ cf_x, int blk, int j,
    int64_t* __restrict__ next_out, float* __restrict__ out_j) {
  pdl_entry();
  const int b = blockIdx.x, lane = threadIdx.x;
  if (b >= B) return;
  float sum = 0.f;
  const __nv_bfloat16* erow = emb + (long long)b * rank_dim;
  for (int i = lane; i < rank_dim; i += 32) sum += __bfloat162float(erow[i]) * conf_m[i];
#pragma unroll
  for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
  if (lane == 0) {
    float best_v = packet[b * 2 + 0];
    float best_t = packet[b * 2 + 1];
    for (int r = 1; r < world; ++r) {
      const float v = packet[(r * B + b) * 2 + 0];
      if (v > best_v) { best_v = v; best_t = packet[(r * B + b) * 2 + 1]; }
    }
    next_out[b] = (int64_t)best_t;
    out_j[b * 2 + 0] = best_t;
    out_j[b * 2 + 1] = cf_x[b * blk + j] + sum;
  }
}

extern "C" int ds41_markov_step_fin(const float* packet, int world, int B, const void* emb, const float* conf_m, int rank_dim,
                                    const float* cf_x, int blk, int j, int64_t* next_out, float* out_j, cudaStream_t st) {
  if (B < 1 || world < 1 || rank_dim < 1) return 1;
  pdl_launch(markov_step_fin_kernel, dim3(B), dim3(32), 0, st, packet, world, B, (const __nv_bfloat16*)emb, conf_m, rank_dim, cf_x, blk, j, next_out, out_j);
  return (int)cudaGetLastError();
}


// Greedy DS41 draft. The rank-local top pair is already in the TP
// packet. Keep the confidence reduction identical to markov_step_fin.
// One warp per sequence, no materialized confidence products or stack.
__global__ __launch_bounds__(32) void ds41_margin_fin_kernel(
    const float* __restrict__ packet, int world, int B,
    const __nv_bfloat16* __restrict__ emb, const float* __restrict__ conf_m, int rank_dim,
    const float* __restrict__ cf_x, int blk, int j,
    int64_t* __restrict__ next_out, float* __restrict__ out_j) {
  pdl_entry();
  const int b = blockIdx.x, lane = threadIdx.x;
  float sum = 0.f;
  const __nv_bfloat16* erow = emb + (long long)b * rank_dim;
  for (int i = lane; i < rank_dim; i += 32) sum += __bfloat162float(erow[i]) * conf_m[i];
#pragma unroll
  for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
  if (lane == 0) {
    // Preserve strict '>' across ranks exactly, including signed zero
    // and ties. The winning local runner-up is the only second element
    // that can still beat another rank's first.
    const int row = b * 4;
    int win = 0;
    float first = packet[row];
    for (int r = 1; r < world; ++r) {
      const float v = packet[(r * B + b) * 4];
      if (v > first) { first = v; win = r; }
    }
    const float* w = packet + (win * B + b) * 4;
    float second = w[2], id = w[3];
    for (int r = 0; r < world; ++r) {
      if (r == win) continue;
      const float* p = packet + (r * B + b) * 4;
      if (p[1] >= 0.f && (id < 0.f || gumbel_better(p[0], (int)p[1], second, (int)id))) {
        second = p[0]; id = p[1];
      }
    }
    next_out[b] = (int64_t)w[1];
    out_j[row] = w[1];
    out_j[row + 1] = cf_x[b * blk + j] + sum;
    out_j[row + 2] = id;
    out_j[row + 3] = id >= 0.f && isfinite(first) && isfinite(second) ? (first - second) : 1e30f;
  }
}

extern "C" int ds41_margin_fin(const float* packet, int world, int B, const void* emb, const float* conf_m, int rank_dim,
                               const float* cf_x, int blk, int j, int64_t* next_out, float* out_j, cudaStream_t st) {
  if (B < 1 || world < 1 || rank_dim < 1 || j < 0 || j >= blk) return 1;
  pdl_launch(ds41_margin_fin_kernel, dim3(B), dim3(32), 0, st, packet, world, B, (const __nv_bfloat16*)emb,
             conf_m, rank_dim, cf_x, blk, j, next_out, out_j);
  return (int)cudaGetLastError();
}

// Checkpoint -> MX. Each half warp permutes one 4x4 block of 32-bit words.
namespace {
__global__ void mx_swizzle(const uint32_t* src, uint32_t* dst, int words) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < words) dst[i] = src[(i & ~15) | ((i & 3) << 2) | ((i & 12) >> 2)];
}

// One warp owns a tile. Four lanes per row, no tensor-sized temporaries.
// Raw indices are local to this blob. Ordering is immaterial to the reader.
__global__ void mx_s2_encode(const uint8_t* src, uint8_t* dst, int nt, int steps, int cap, int* stats) {
  const int t = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, l = threadIdx.x & 31;
  if (t >= nt) return;
  constexpr unsigned full = 0xffffffffu;
  int lo = 255, hi = 0;
  const uint8_t* x = src + t * steps * 32 + l;
  for (int s=0; s<steps; ++s) {
    const int b = x[s*32];
    lo = min(lo,b);
    hi = max(hi,b);
  }
  for (int j=1; j<=2; j*=2) {
    lo = min(lo,__shfl_xor_sync(full,lo,j));
    hi = max(hi,__shfl_xor_sync(full,hi,j));
  }
  const bool raw = __any_sync(full,hi-lo > 3);
  int ri = -1;
  if (raw && !l) ri = atomicAdd(stats,1);
  ri = __shfl_sync(full,ri,0);
  if (ri >= cap) return; // host retries with the exact count
  auto* d = dst + t * 16;
  if (!(l & 3)) d[l/4] = lo;
  if (!l) { reinterpret_cast<int*>(d)[2] = ri; reinterpret_cast<int*>(d)[3] = 0; }
  auto* codes = dst + nt * 16;
  for (int s=0; s<steps; ++s) {
    const int b = x[s*32];
    int c = min(3,b-lo) << ((l & 3)*2);
    c |= __shfl_xor_sync(full,c,1);
    c |= __shfl_xor_sync(full,c,2);
    if (!(l & 3)) codes[(t*steps+s)*8+l/4] = c;
    if (raw) codes[nt*steps*8+(ri*steps+s)*32+l] = b;
  }
}

// Read the actual blob back, including raw offsets. No second decoded tensor.
__global__ void mx_s2_check(const uint8_t* src, const uint8_t* dst, int nt, int steps, int cap, int* stats) {
  if (stats[0] > cap) return;
  const int t = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, l = threadIdx.x & 31;
  if (t >= nt) return;
  const auto* d = dst+t*16;
  const auto* codes = dst+nt*16;
  const int ri = reinterpret_cast<const int*>(d)[2];
  if (ri < -1 || ri >= stats[0]) { atomicExch(stats+1,1); return; }
  int mismatch = 0;
  for (int s=0; s<steps; ++s) {
    const int val = ri < 0 ? d[l/4] + ((codes[(t*steps+s)*8+l/4] >> (2*(l&3))) & 3)
                           : codes[nt*steps*8+(ri*steps+s)*32+l];
    mismatch |= val != src[(t*steps+s)*32+l];
  }
  if (mismatch) atomicExch(stats+1,1);
}
}
extern "C" int ds41_mx_swizzle(const uint32_t* src,uint32_t* dst,int words,cudaStream_t st) {
  if (words < 16 || words%16) return 1;
  mx_swizzle<<<(words+255)/256,256,0,st>>>(src,dst,words);
  return (int)cudaGetLastError();
}
extern "C" int ds41_mx_encode(const uint8_t* src,uint8_t* dst,int nt,int steps,int cap,int* stats,cudaStream_t st) {
  if (nt <= 0 || steps <= 0 || cap < 0 || cap > nt) return 1;
  mx_s2_encode<<<(nt+7)/8,256,0,st>>>(src,dst,nt,steps,cap,stats);
  auto err = cudaGetLastError();
  if (err != cudaSuccess) return (int)err;
  mx_s2_check<<<(nt+7)/8,256,0,st>>>(src,dst,nt,steps,cap,stats);
  return (int)cudaGetLastError();
}

// TOA compressor, two consecutive rows per group, 512 FP32 values
// followed by 512 FP32 scores per row. Match rtorch_small softmax,
// independent products, and reduce_dim_small from +0. In particular,
// do not replace the divisions with a sigmoid or merge the multiply-add.
namespace {
__device__ __forceinline__ __nv_bfloat16 toa_collapse(float a, float sa, float b, float sb) {
  float mx = -INFINITY;
  if (sa > mx) mx = sa;
  if (sb > mx) mx = sb;
  const float u = expf(sa - mx), v = expf(sb - mx);
  const float den = __fadd_rn(__fadd_rn(0.f, u), v);
  const float wa = __fmul_rn(a, u / den);
  const float wb = __fmul_rn(b, v / den);
  const float z = __fadd_rn(__fadd_rn(0.f, wa), wb);
  return __float2bfloat16_rn(z);
}
__global__ void toa_pair_kernel(const float* __restrict__ x,
                                __nv_bfloat16* __restrict__ out) {
  pdl_entry();
  const int group = blockIdx.x >> 1;
  const int col = (blockIdx.x & 1) * 256 + threadIdx.x;
  const float* p = x + (long long)group * 2048 + col;
  const float a = p[0], sa = p[512], b = p[1024], sb = p[1536];
  out[(long long)group * 512 + col] = toa_collapse(a, sa, b, sb);
}
}
extern "C" int ds41_toa_pair(const float* x, void* out, int rows, cudaStream_t stream) {
  if (rows <= 0 || (rows & 1)) return (int)cudaErrorInvalidValue;
  return (int)pdl_launch(toa_pair_kernel, dim3(rows), dim3(256), 0, stream, x, (__nv_bfloat16*)out);
}

// Preserve the raw FP32 inputs of an unpaired head/tail, cross-rank
// boundaries and odd checkpoint cuts. Each escape consists of one
// 1024-float [values|scores] row packed as four 512-BF16 rows. The
// all-gather moves bytes, so this never converts FP32 to BF16.
namespace {
struct PairPacket {
  int n, l, world, phase, count;
  int cuts[8];
  __host__ __device__ int pairs() const { return l / 2; }
  __host__ __device__ int width() const { return pairs() + 4 * (2 + count); }
  bool valid() const {
    if ((world != 2 && world != 3) || n < 1 || n > (1 << 20) ||
        l != (n + world - 1) / world || l <= 64 || phase < 0 || phase > 1 ||
        count < 0 || count > 8 || width() >= 4 * l) return false;
    for (int i = 0; i < count; ++i) {
      if (cuts[i] < 0 || cuts[i] >= n - 1 || ((cuts[i] + phase) & 1)) return false;
    }
    return true;
  }
};
static_assert(sizeof(PairPacket) == 13 * sizeof(int));

__global__ void toa_pack_edges(const float* __restrict__ x,
                               __nv_bfloat16* __restrict__ dst, PairPacket g, int rank) {
  pdl_entry();
  const int lo = rank * g.l;
  const int nr = min(g.l, g.n - lo);
  const int tid = threadIdx.x;
  const int b = blockIdx.x;
  if (b < 2 * g.pairs()) {
    const int j = ((lo + g.phase) & 1) + 2 * (b >> 1);
    const int col = (b & 1) * 256 + tid;
    __nv_bfloat16 z = __float2bfloat16_rn(0.f);
    if (j + 1 < nr) {
      const float* p = x + (long long)j * 1024 + col;
      z = toa_collapse(p[0], p[512], p[1024], p[1536]);
    }
    dst[(long long)(b >> 1) * 512 + col] = z;
  } else {
    const int escape = b - 2 * g.pairs();
    const int j = escape == 0 ? 0 : (escape == 1 ? nr - 1 : g.cuts[escape - 2] - lo);
    auto* out = reinterpret_cast<uint4*>(dst + (long long)g.pairs() * 512);
    // Clear unowned cuts explicitly; never transmit allocator bytes.
    out[escape * 256 + tid] = (j >= 0 && j < nr)
        ? reinterpret_cast<const uint4*>(x + (long long)j * 1024)[tid]
        : make_uint4(0,0,0,0);
  }
}

__global__ void toa_unpack_edges(const __nv_bfloat16* __restrict__ packets,
                                 const float* __restrict__ k, const float* __restrict__ s,
                                 __nv_bfloat16* __restrict__ out, PairPacket g) {
  pdl_entry();
  const int i = blockIdx.x >> 1;
  const int col = (blockIdx.x & 1) * 256 + threadIdx.x;
  const int first = 2 * i - g.phase;
  const int rank = first < 0 ? 0 : first / g.l;
  const int loc = first - rank * g.l;
  const auto* p = packets + (long long)rank * g.width() * 512;
  __nv_bfloat16 z;
  if (first >= 0 && loc + 1 < g.l) {
    z = p[(long long)(loc / 2) * 512 + col];
  } else {
    const auto* left = reinterpret_cast<const float*>(p + (long long)g.pairs() * 512) + col;
    const auto* right = first < 0 ? left : left + g.width() * 256;
    const float a = first < 0 ? k[col] : left[1024];
    const float sa = first < 0 ? s[col] : left[1536];
    z = toa_collapse(a, sa, right[0], right[512]);
  }
  out[(long long)i * 512 + col] = z;
}
}
extern "C" int ds41_toa_pack_edges(const float* x, void* dst, const PairPacket* plan, int rank, cudaStream_t st) {
  if (!plan || !plan->valid() || rank < 0 || rank >= plan->world || !x || !dst) return (int)cudaErrorInvalidValue;
  return (int)pdl_launch(toa_pack_edges, dim3(2 * plan->pairs() + 2 + plan->count), dim3(256), 0, st,
                         x, (__nv_bfloat16*)dst, *plan, rank);
}
extern "C" int ds41_toa_unpack_edges(const void* src, const float* k, const float* s, void* dst,
                                     const PairPacket* plan, cudaStream_t st) {
  if (!plan || !plan->valid() || !src || !k || !s || !dst) return (int)cudaErrorInvalidValue;
  const int pairs = (plan->phase + plan->n) / 2;
  return (int)pdl_launch(toa_unpack_edges, dim3(2 * pairs), dim3(256), 0, st,
                         (const __nv_bfloat16*)src, k, s, (__nv_bfloat16*)dst, *plan);
}

// Expand a destination's reduced token dictionary directly to the
// encoder streams. Padded rows must be positive zero in every stream.
namespace {
__global__ void ds41_embed_expand_kernel(const uint4* __restrict__ dict,
                                         const int64_t* __restrict__ lookup,
                                         uint4* __restrict__ out,int width) {
  constexpr int D=640;
  const auto id=lookup[blockIdx.x];
  if(id < -1 || id >= width) __trap();
  auto* row=out+(long long)blockIdx.x*4*D;
  #pragma unroll
  for(int i=threadIdx.x;i<D;i+=320){
    uint4 v=id>=0?dict[id*D+i]:make_uint4(0,0,0,0);
    #pragma unroll
    for(int j=0;j<4;++j)row[j*D+i]=v;
  }
}
} // namespace
extern "C" int ds41_embed_expand(const void* emb,const void* index,void* out,
                                  int n,int width,cudaStream_t st) {
  if(!emb||!index||!out||n<=0||n>(1<<20)||width<=0||width>(1<<20)||
     ((uintptr_t(emb)|uintptr_t(out))&15)||(uintptr_t(index)&7))return 1;
  ds41_embed_expand_kernel<<<n,320,0,st>>>(static_cast<const uint4*>(emb),
      static_cast<const int64_t*>(index),static_cast<uint4*>(out),width);
  return (int)cudaGetLastError();
}

// Exact refinement of the token dictionary for projected, *unrotated* Q.
// A split reduction in QAKV can give different BF16 values to identical
// inputs even in one matrix. Retain every exception in position order.
// QAKV is never moved before that projection. KV stays at its original row.
namespace {
__global__ void first_q_diff(const uint4* __restrict__ qa, const int64_t* __restrict__ index,
                             const int64_t* __restrict__ first, int* __restrict__ differs,
                             int m, int padded, int real, int live) {
  const int tid = threadIdx.x, lane = tid & 31;
  const int row = blockIdx.x * 8 + (tid >> 5);
  if (row >= m) return;
  if (row % padded >= real) {
    if (!lane) differs[row] = 0;
    return;
  }
  const int64_t key = index[row];
  const int64_t ref = (key >= 0 && key < live) ? first[key] : -1;
  if (ref < 0 || ref >= m || ref % padded >= real) {
    if (!lane) differs[row] = -1;
    return;
  }
  unsigned diff = 0;
  if (row != ref) {
#pragma unroll
    for (int i = 0; i < 5; ++i) {
      const uint4 a = qa[row * 224 + lane + 32 * i], b = qa[ref * 224 + lane + 32 * i];
      diff |= (a.x ^ b.x) | (a.y ^ b.y) | (a.z ^ b.z) | (a.w ^ b.w);
    }
  }
  const int any = __any_sync(0xffffffffu, diff != 0);
  if (!lane) differs[row] = any;
}

// Each block of 256 flags has its own exclusive scan. All eight
// warp totals are ready before any warp advances the block base.
__global__ void first_q_order(const int64_t* __restrict__ index, const int64_t* __restrict__ first,
                              const int* __restrict__ differs, int64_t* __restrict__ ord,
                              int64_t* __restrict__ source, int* __restrict__ count,
                              int m, int padded, int real, int live) {
  __shared__ int sums[8];
  const int t=threadIdx.x, lane=t&31, warp=t>>5;
  int base=live;
  for (int i=t; i<live; i+=256) source[i]=first[i];
  // Padding slots of the last GEMM read row zero. Its values are never consumed.
  for (int i=live+t; i<m; i+=256) source[i]=0;
  __syncthreads();
  for (int off=0;off<m;off+=256) {
    const int row=off+t;
    const int flag=row<m?differs[row]:0;
    if (__syncthreads_or(flag<0)) { if (!t) *count=-1; return; }
    const unsigned mask=__ballot_sync(0xffffffffu,flag!=0);
    if (!lane) sums[warp]=__popc(mask);
    __syncthreads();
    int prefix=0, total=0;
#pragma unroll
    for (int j=0;j<8;++j) {
      const int n=sums[j];
      if(j<warp) prefix+=n;
      total+=n;
    }
    if (row<m) {
      if (flag) {
        const int dst=base+prefix+__popc(mask&((1u<<lane)-1));
        if (dst<m) source[dst]=row;
        ord[row]=dst;
      } else {
        ord[row]=row%padded<real ? index[row] : 0;
      }
    }
    base+=total;
    __syncthreads();
  }
  if (!t) *count = base<=m ? base : -1;
}
}
extern "C" int ds41_first_query_map(const void* qa, const void* index, const void* first,
                                     void* flags, void* ord, void* source, void* count,
                                     int m, int padded, int real, int live, cudaStream_t st) {
  if (!qa || !index || !first || !flags || !ord || !source || !count ||
      m<=0 || m>32768 || padded<1 || m%padded || real<1 || real>padded ||
      live<1 || live>(m/padded)*real || ((uintptr_t)qa&15u)) return -1;
  first_q_diff<<<(m+7)/8,256,0,st>>>((const uint4*)qa,(const int64_t*)index,
       (const int64_t*)first,(int*)flags,m,padded,real,live);
  if (auto e=cudaGetLastError();e!=cudaSuccess) return (int)e;
  first_q_order<<<1,256,0,st>>>((const int64_t*)index,(const int64_t*)first,
       (const int*)flags,(int64_t*)ord,(int64_t*)source,(int*)count,m,padded,real,live);
  return (int)cudaGetLastError();
}

// Fused ratio=2 KV-compressor softmax + weighted sum + BF16 cast + RMSNorm (n = 512, 1 warp/group) + race-free
// in-warp cstate update (with optional pre-overwrite backup for keep==0 rollback). Bitwise identical (0-ULP) to
// rtorch softmax(1, Float) -> kv*sc -> sum(1) -> bf16 -> ds41_rms_norm (rms_norm_vec_kernel, 32 threads for n=512).
static constexpr int COMP_R2_MAX = 32;
struct CompR2Item {
  const float* kv0;    // nullptr => tail-only cstate write (no latent output)
  const float* sc0;
  const float* kv1;
  const float* sc1;
  float* ks_dst;       // nullptr => no cstate update
  float* ss_dst;
  const float* kv_rem; // valid iff ks_dst != nullptr
  const float* sc_rem;
  float* ks_bak;       // optional: save old kv0/sc0 before overwriting ks_dst (pre==1 && rem==1)
  float* ss_bak;
  int out_row;         // row index in y [out_rows, 512], valid iff kv0 != nullptr
  int _pad;
};
struct CompR2Desc {
  CompR2Item items[COMP_R2_MAX];
};

__global__ __launch_bounds__(32) void compress_r2_rmsn_kernel(
    const __grid_constant__ CompR2Desc desc,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    float eps) {
  pdl_entry();
  const CompR2Item item = desc.items[blockIdx.x];
  const int lane = threadIdx.x;
  if (!item.kv0) {
    if (item.ks_dst) {
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int f4 = (lane + u * 32) * 2;
        reinterpret_cast<float4*>(item.ks_dst)[f4]     = reinterpret_cast<const float4*>(item.kv_rem)[f4];
        reinterpret_cast<float4*>(item.ks_dst)[f4 + 1] = reinterpret_cast<const float4*>(item.kv_rem)[f4 + 1];
        reinterpret_cast<float4*>(item.ss_dst)[f4]     = reinterpret_cast<const float4*>(item.sc_rem)[f4];
        reinterpret_cast<float4*>(item.ss_dst)[f4 + 1] = reinterpret_cast<const float4*>(item.sc_rem)[f4 + 1];
      }
    }
    return;
  }
  uint4 v[2];
  float s = 0.f;
#pragma unroll
  for (int u = 0; u < 2; ++u) {
    const int i = lane + u * 32;
    const int f4 = i * 2;
    const float4 k0a = reinterpret_cast<const float4*>(item.kv0)[f4];
    const float4 k0b = reinterpret_cast<const float4*>(item.kv0)[f4 + 1];
    const float4 s0a = reinterpret_cast<const float4*>(item.sc0)[f4];
    const float4 s0b = reinterpret_cast<const float4*>(item.sc0)[f4 + 1];
    const float4 k1a = reinterpret_cast<const float4*>(item.kv1)[f4];
    const float4 k1b = reinterpret_cast<const float4*>(item.kv1)[f4 + 1];
    const float4 s1a = reinterpret_cast<const float4*>(item.sc1)[f4];
    const float4 s1b = reinterpret_cast<const float4*>(item.sc1)[f4 + 1];
    if (item.ks_bak) {
      reinterpret_cast<float4*>(item.ks_bak)[f4]     = k0a;
      reinterpret_cast<float4*>(item.ks_bak)[f4 + 1] = k0b;
      reinterpret_cast<float4*>(item.ss_bak)[f4]     = s0a;
      reinterpret_cast<float4*>(item.ss_bak)[f4 + 1] = s0b;
    }
    const float k0v[8] = {k0a.x, k0a.y, k0a.z, k0a.w, k0b.x, k0b.y, k0b.z, k0b.w};
    const float s0v[8] = {s0a.x, s0a.y, s0a.z, s0a.w, s0b.x, s0b.y, s0b.z, s0b.w};
    const float k1v[8] = {k1a.x, k1a.y, k1a.z, k1a.w, k1b.x, k1b.y, k1b.z, k1b.w};
    const float s1v[8] = {s1a.x, s1a.y, s1a.z, s1a.w, s1b.x, s1b.y, s1b.z, s1b.w};
    uint4 bv;
    __nv_bfloat16* be = reinterpret_cast<__nv_bfloat16*>(&bv);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      float mx = -INFINITY;
      if (s0v[j] > mx) mx = s0v[j];
      if (s1v[j] > mx) mx = s1v[j];
      const float e0 = expf(s0v[j] - mx);
      const float e1 = expf(s1v[j] - mx);
      float sm = 0.f;
      sm += e0;
      sm += e1;
      const float w0 = e0 / sm;
      const float w1 = e1 / sm;
      float acc = 0.f;
      acc += k0v[j] * w0;
      acc += k1v[j] * w1;
      const __nv_bfloat16 b = __float2bfloat16_rn(acc);
      be[j] = b;
      const float f = __bfloat162float(b);
      s += f * f;
    }
    v[u] = bv;
  }
  if (item.ks_dst) {
    __syncwarp();
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int f4 = (lane + u * 32) * 2;
      reinterpret_cast<float4*>(item.ks_dst)[f4]     = reinterpret_cast<const float4*>(item.kv_rem)[f4];
      reinterpret_cast<float4*>(item.ks_dst)[f4 + 1] = reinterpret_cast<const float4*>(item.kv_rem)[f4 + 1];
      reinterpret_cast<float4*>(item.ss_dst)[f4]     = reinterpret_cast<const float4*>(item.sc_rem)[f4];
      reinterpret_cast<float4*>(item.ss_dst)[f4 + 1] = reinterpret_cast<const float4*>(item.sc_rem)[f4 + 1];
    }
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  const float r = __shfl_sync(0xffffffffu, rsqrtf(s / 512.f + eps), 0);
  uint4* yr = reinterpret_cast<uint4*>(y + (long long)item.out_row * 512);
#pragma unroll
  for (int u = 0; u < 2; ++u) {
    const int i = lane + u * 32;
    const uint4 wv = reinterpret_cast<const uint4*>(w)[i];
    const __nv_bfloat16* e = reinterpret_cast<const __nv_bfloat16*>(&v[u]);
    const __nv_bfloat16* we = reinterpret_cast<const __nv_bfloat16*>(&wv);
    uint4 o;
    __nv_bfloat16* oe = reinterpret_cast<__nv_bfloat16*>(&o);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float z = __fmul_rn(__bfloat162float(we[j]), __fmul_rn(__bfloat162float(e[j]), r));
      oe[j] = __float2bfloat16(z);
    }
    yr[i] = o;
  }
}

extern "C" int ds41_compress_r2_rmsn(const CompR2Item* items, int n_items, const void* w, void* y, float eps, cudaStream_t st) {
  if (n_items < 1) return 0;
  for (int off = 0; off < n_items; off += COMP_R2_MAX) {
    const int cnt = (n_items - off) < COMP_R2_MAX ? (n_items - off) : COMP_R2_MAX;
    CompR2Desc desc{};
    for (int i = 0; i < cnt; ++i) desc.items[i] = items[off + i];
    pdl_launch(compress_r2_rmsn_kernel, dim3(cnt), dim3(32), 0, st, desc, (const __nv_bfloat16*)w, (__nv_bfloat16*)y, eps);
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;
  }
  return 0;
}
