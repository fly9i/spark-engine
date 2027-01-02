// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Optional DS41 verify head. Only the proposal and conservative upper
// bounds use this matrix. Exact seed, rescoring, overflow and sampling
// use the saved C12 matrix and retain their original evaluation order.
#pragma once
#include <type_traits>
namespace ds41_head6 {
constexpr int K = 5120;

__device__ __forceinline__ int code(float x, float scale) {
  return max(-31, min(31, __float2int_rn(x / scale)));
}

__device__ __forceinline__ double sum256(double x, double* tmp) {
  const int tid = threadIdx.x;
  for (int s = 16; s; s >>= 1) x += __shfl_xor_sync(0xffffffffu, x, s);
  if (!(tid & 31)) tmp[tid >> 5] = x;
  __syncthreads();
  double value = 0;
  for (int i = 0; i < 8; i++) value += tmp[i];
  __syncthreads();
  return value;
}

// Alternating nearest code and least-squares scale. The fit is only
// for proposal quality. Measure every residual again after clipping.
// For the rounded input h and S = scale * code, use
//   |x.W - h.S| <= ||x|| ||W-S|| + ||x-h|| ||S||.
// Keep the C6 inflation on both norms. Budget 2^-10 of the larger
// weight norm for arithmetic error (twice the existing C6 allowance).
__global__ void fit(const __nv_bfloat16* src, float* sc, float2* bnd, unsigned* bad) {
  const int row = blockIdx.x;
  const auto* w = src + (long long)row * K;
  __shared__ double tmp[8];
  double w2 = 0;
  for (int i = threadIdx.x; i < K; i += 256) {
    const double x = __bfloat162float(w[i]);
    w2 += x * x;
  }
  w2 = sum256(w2, tmp);
  // Unsupported weights are reported to the caller at model load.
  if (!isfinite(w2) || w2 > 0x1p40 || (w2 > 0 && w2 < 0x1p-120)) {
    if (!threadIdx.x) { atomicOr(bad, 1u); sc[row] = 1.f; bnd[row] = make_float2(0.f, 0.f); }
    return;
  }
  float scale = w2 > 0 ? float(3.25 * sqrt(w2 / K) / 31.) : 1.f;
#pragma unroll 1
  for (int s = 0; s < 5; s++) {
    double xq = 0, qq = 0;
    for (int i = threadIdx.x; i < K; i += 256) {
      const float x = __bfloat162float(w[i]);
      const int q = code(x, scale);
      xq += double(x) * q;
      qq += q * q;
    }
    xq = sum256(xq, tmp);
    qq = sum256(qq, tmp);
    if (qq > 0) scale = float(xq / qq);
  }
  double e2 = 0, q2 = 0;
  for (int i = threadIdx.x; i < K; i += 256) {
    const float x = __bfloat162float(w[i]);
    const double d = double(code(x, scale)) * scale;
    e2 += (double(x) - d) * (double(x) - d);
    q2 += d * d;
  }
  e2 = sum256(e2, tmp);
  q2 = sum256(q2, tmp);
  if (!threadIdx.x) {
    double b = sqrt(e2) + ldexp(1., -10) * sqrt(fmax(w2, q2));
    sc[row] = scale;
    bnd[row] = make_float2(float(b * (1.+1e-5)) * (1.f+1e-5f),
                           float(sqrt(q2) * (1.+1e-3)) * (1.f+1e-5f));
  }
}

// Each warp consumes 32 vocabulary rows x 64 columns. Its two
// subtiles each contain 32 pairs of (16B vector, 8B vector).
// Within a lane, even and odd elements are two parallel bit streams.
// The same shifts/mask recover both half mantissas in one register.
struct Fragment {
  unsigned w[6];
  __device__ __forceinline__ unsigned pair(int p) const {
    const int wi = p * 6 / 16, sh = p * 6 % 16;
    unsigned v = w[wi] >> sh;
    if (sh + 6 > 16) {
      v &= ((1u << (16-sh)) - 1u) * 0x10001u;
      v |= (w[wi+1] & (((1u << (sh-10)) - 1u) * 0x10001u)) << (16-sh);
    }
    const unsigned u = (v & 0x003f003fu) | 0x64006400u;
    const auto y = __hsub2(*reinterpret_cast<const __half2*>(&u), __floats2half2_rn(1056.f, 1056.f));
    return *reinterpret_cast<const unsigned*>(&y);
  }
  __device__ __forceinline__ void load(const unsigned* src, int lane) {
    const auto a = __ldcs(reinterpret_cast<const uint4*>(src) + lane);
    const auto b = __ldcs(reinterpret_cast<const uint2*>(src + 128) + lane);
    w[0] = a.x; w[1] = a.y; w[2] = a.z; w[3] = a.w; w[4] = b.x; w[5] = b.y;
  }
  __device__ __forceinline__ uint4 row(int r) const {
    return make_uint4(pair(4*r), pair(4*r+1), pair(4*r+2), pair(4*r+3));
  }
};

__global__ void pack(const __nv_bfloat16* src, int V, const float* scale, unsigned* dst, unsigned* bad) {
  const int id = blockIdx.x * blockDim.x + threadIdx.x;
  const int lane = id % 32, g = lane >> 2, t = lane & 3;
  const int tile = id / 32, r0 = (tile / (K/64)) * 32, k0 = tile % (K/64) * 64 + 16*t;
  if (r0 >= V) return;
#pragma unroll
  for (int h = 0; h < 2; h++) {
    Fragment v{};
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const int r = r0 + 8*i + g;
      const auto* w = src + (long long)r * K + k0 + 8*h;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int p = 4*i+j, b = p*6, sh = b%16, wi = b/16;
        const unsigned a = 32 + code(__bfloat162float(w[2*j]), scale[r]);
        const unsigned c = 32 + code(__bfloat162float(w[2*j+1]), scale[r]);
        v.w[wi] |= ((a << sh) & 0xffffu) | (c << (sh+16));
        if (sh+6 > 16) v.w[wi+1] |= (a >> (16-sh)) | ((c >> (16-sh)) << 16);
        const unsigned u = v.pair(p);
        const float2 xy = __half22float2(*reinterpret_cast<const __half2*>(&u));
        if (xy.x != int(a)-32 || xy.y != int(c)-32) atomicOr(bad, 2u);
      }
    }
    unsigned* dest = dst + (2*tile+h)*32*6;
    reinterpret_cast<uint4*>(dest)[lane] = make_uint4(v.w[0], v.w[1], v.w[2], v.w[3]);
    reinterpret_cast<uint2*>(dest+128)[lane] = make_uint2(v.w[4], v.w[5]);
  }
}
} // namespace ds41_head6
