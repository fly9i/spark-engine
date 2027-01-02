// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// DS41 mHC decode. This path is valid only for the 160-slice, 5120-wide
// reduction. It does not change the shape or the arithmetic of prefill.
#pragma once
#include <cuda_bf16.h>

namespace ds41_columns {
constexpr int dim = 5120;
constexpr int slices = 160;
constexpr int terms = 25;  // 24 mix logits plus the squared norm

// Reproduce lane 0's XOR tree for each column in its own lane. At stride S
// keep the subtree for which column bit S matches lane bit S. A high
// lane needs the low lane's result on the left, even for signed zeros.
template<int S>
__device__ __forceinline__ void reduce(float (&v)[32], int lane) {
#pragma unroll
  for (int i = 0; i < S; ++i) {
    const bool high = lane & S;
    const float lo = v[i], hi = v[i + S];
    const float other = __shfl_xor_sync(0xffffffffu, high ? lo : hi, S);
    v[i] = high ? __fadd_rn(other, hi) : __fadd_rn(lo, other);
  }
  if constexpr (S > 1) reduce<S / 2>(v, lane);
}

// Each 64-thread group owns a slice. Reuse the same weights over N
// tokens. All threads participate, including the tail of the final tile.
// Store [token][slice][term] and keep the same 160 * T * 25 scratch.
template<int N, int Groups>
__device__ __forceinline__ void partial(
    const __nv_bfloat16* __restrict__ h, const float* __restrict__ fn,
    float* __restrict__ part, int T, int token, int slice_base) {
  static_assert(N == 2 || N == 4);
  constexpr int K = 4 * dim;
  static_assert(K == slices * 128);
  const int tid = threadIdx.x & 63, lane = tid & 31, g = threadIdx.x >> 6;
  const int slice = slice_base + g, k = slice * 128 + tid * 2;
  float2 x[N];
#pragma unroll
  for (int i = 0; i < N; ++i) {
    x[i] = token + i < T
        ? __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(h + (token + i) * K + k))
        : make_float2(0.f, 0.f);
  }
  float v[N][32] = {};
#pragma unroll
  for (int b = 0; b < terms - 1; ++b) {
    const float2 f = *reinterpret_cast<const float2*>(fn + b * K + k);
#pragma unroll
    for (int i = 0; i < N; ++i) {
      const float dot = __fadd_rn(__fmul_rn(x[i].x, f.x), __fmul_rn(x[i].y, f.y));
      v[i][b] = __fadd_rn(0.f, dot);
    }
  }
  __shared__ float first[Groups][N][32];
#pragma unroll
  for (int i = 0; i < N; ++i) {
    const float norm = __fadd_rn(__fmul_rn(x[i].x, x[i].x), __fmul_rn(x[i].y, x[i].y));
    v[i][terms - 1] = __fadd_rn(0.f, norm);
    reduce<16>(v[i], lane);
    if (tid < 32) first[g][i][lane] = v[i][0];
  }
  __syncthreads();
  if (tid >= 32 && lane < terms) {
#pragma unroll
    for (int i = 0; i < N; ++i) {
      if (token + i >= T) continue;
      const int out = ((token + i) * slices + slice) * terms + lane;
      part[out] = __fadd_rn(__fadd_rn(0.f, first[g][i][lane]), v[i][0]);
    }
  }
}
}  // namespace ds41_columns
