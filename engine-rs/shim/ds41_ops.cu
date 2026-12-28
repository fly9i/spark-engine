// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// DeepSeek-V4.1-Flash small fused ops (docs/07 D4), replacing chains of libtorch elementwise kernels in decode:
// ds41_rms_norm: y = bf16(w * (x * rsqrt(mean(x^2) + eps))) per row, FP32 math (ops.rs rms_norm; BF16 x and w).
// ds41_rope: rotate the last rd dims of every row [n, H, d] (BF16) as adjacent complex pairs by pos[i] * freqs[j]
//   (cos/sin in FP32 like Rope::at), products and sums rounded separately like the libtorch expression
//   re*c - im*s, re*s + im*c (inverse: s -> -s); the first d - rd dims are copied. Out of place.
#include "ds41_pdl.cuh"
#include "ablate_clamp.cuh"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>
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
template <bool HAS_CLAMP, int KM, bool WRITE_Y>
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
      v[u] = i < nv ? xr[i] : make_uint4(0, 0, 0, 0);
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
// MoE routing (model.py Gate, sqrtsoftplus): s = sqrt(softplus(logit)) (softplus threshold 20 like torch), experts =
// top-k of s + bias (descending; lower index first on ties), weights = s[experts] / (sum + 1e-20) (k > 1) * scale.
// One warp per row, E <= 384 (12 per lane), k <= 8.
__global__ void route_kernel(const float* __restrict__ logits, const float* __restrict__ bias, int64_t* __restrict__ idx,
                             float* __restrict__ wts, int T, int E, int K, float scale) {
  pdl_entry();
  const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (row >= T) return;
  constexpr int PER = 12;
  float sc[PER], b[PER];
#pragma unroll
  for (int i = 0; i < PER; ++i) {
    const int e = lane + 32 * i;
    if (e < E) {
      const float x = logits[(long long)row * E + e];
      sc[i] = sqrtf(x > 20.f ? x : log1pf(expf(x)));
      b[i] = sc[i] + bias[e];
    } else { sc[i] = 0.f; b[i] = -INFINITY; }
  }
  float picked[8]; int pid[8];
  for (int k = 0; k < K; ++k) {
    float bv = -INFINITY; int bi = 0x7fffffff;
#pragma unroll
    for (int i = 0; i < PER; ++i) { const int e = lane + 32 * i; if (b[i] > bv || (b[i] == bv && e < bi)) { bv = b[i]; bi = e; } }
    for (int o = 16; o; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, o); const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    pid[k] = bi;
    float s = 0.f;
    // (static indices: a dynamic index would put sc / b in local memory)
#pragma unroll
    for (int i = 0; i < PER; ++i) if (lane + 32 * i == bi) { s = sc[i]; b[i] = -INFINITY; }
    picked[k] = __shfl_sync(0xffffffffu, s, bi & 31);
  }
  if (lane == 0) {
    float sum = 0.f;
    for (int k = 0; k < K; ++k) sum += picked[k];
    for (int k = 0; k < K; ++k) {
      idx[(long long)row * K + k] = pid[k];
      wts[(long long)row * K + k] = (K > 1 ? picked[k] / (sum + 1e-20f) : picked[k]) * scale;
    }
  }
}
// Fast decode/verify route kernel (T <= 32, E <= 384, K <= 8): 1 warp (32 threads) per row,
// 12 experts per lane in registers -> ZERO __syncthreads(), ZERO smem, STACK:0, 100% bitwise identical to route_kernel.
__global__ __launch_bounds__(32) void route_small_kernel(const float* __restrict__ logits, const float* __restrict__ bias,
                                                         int64_t* __restrict__ idx, float* __restrict__ wts,
                                                         int T, int E, int K, float scale) {
  pdl_entry();
  const int row = blockIdx.x;
  if (row >= T) return;
  const int lane = threadIdx.x;
  float sc[12], bb[12];
#pragma unroll
  for (int m = 0; m < 12; ++m) {
    const int e = lane + m * 32;
    if (e < E) {
      const float x = __ldg(logits + (long long)row * E + e);
      const float s = sqrtf(x > 20.f ? x : log1pf(expf(x)));
      sc[m] = s;
      bb[m] = s + __ldg(bias + e);
    } else {
      sc[m] = 0.f;
      bb[m] = -INFINITY;
    }
  }
  __shared__ int pid[8];
  __shared__ float picked[8];
  for (int k = 0; k < K; ++k) {
    float bv = bb[0]; int bi = lane;
#pragma unroll
    for (int m = 1; m < 12; ++m) {
      if (bb[m] > bv) { bv = bb[m]; bi = lane + m * 32; }
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    const int win = bi;
    float my_sc = 0.f;
    if ((win & 31) == lane) {
      const int wm = win >> 5;
#pragma unroll
      for (int m = 0; m < 12; ++m) {
        if (m == wm) { my_sc = sc[m]; bb[m] = -INFINITY; }
      }
    }
    const float pk = __shfl_sync(0xffffffffu, my_sc, win & 31);
    if (lane == 0) { pid[k] = win; picked[k] = pk; }
  }
  if (lane == 0) {
    float sum = 0.f;
    for (int k = 0; k < K; ++k) sum += picked[k];
    for (int k = 0; k < K; ++k) {
      idx[(long long)row * K + k] = pid[k];
      wts[(long long)row * K + k] = (K > 1 ? picked[k] / (sum + 1e-20f) : picked[k]) * scale;
    }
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
int ds41_route(const float* logits, const float* bias, int64_t* idx, float* w, int T, int E, int K, float scale, cudaStream_t st) {
  if (T < 1) return 0;
  if (E > 384 || K > 8 || K < 1) return 1;
  static const bool fast_route = !(std::getenv("DS41_ROUTE_FAST") && std::getenv("DS41_ROUTE_FAST")[0] == '0');
  if (fast_route && T <= 32) {
    pdl_launch(route_small_kernel, dim3(T), dim3(32), 0, st, logits, bias, idx, w, T, E, K, scale);
  } else {
    pdl_launch(route_kernel, dim3((T + 3) / 4), dim3(128), 0, st, logits, bias, idx, w, T, E, K, scale);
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
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = rows * cols;
  if (idx >= total) return;
  const float v = x[idx] + b[idx % cols];
  out[idx] = __float2bfloat16(v / (1.0f + expf(-v)));
}

__global__ void axpy_bias_kernel(const float* __restrict__ base, const float* __restrict__ delta, const float* __restrict__ b, float* __restrict__ out, float alpha, int rows, int cols) {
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
