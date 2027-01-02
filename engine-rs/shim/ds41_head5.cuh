// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// DS41's optional four- or five-bit *screening* matrix. The saved C12 matrix is
// still used for every lower bound, final score and full fallback.
#pragma once
#include <type_traits>
#include "ds41_head6.cuh"

namespace ds41_head4 {
// Nonzero midrise levels. Starting eight binary16 increments
// below 2048, take steps of two and subtract 2039. The larger ULP
// above 2048 gives magnitudes 1,3,5,7,9,13,17,21. Both signs fit.
__device__ __forceinline__ int code(float x, float scale) {
  const float z = fminf(21.f, fabsf(x / scale));
  const int i = max(0, __float2int_rn(z > 9.f ? (z+7.f)*.25f : (z-1.f)*.5f));
  const int q = 1 + 2*i + 2*max(0, i-4);
  return x < 0.f ? -q : q;
}
__device__ __forceinline__ unsigned magnitude(int v) {
  const int a = (abs(v)-1)/2;
  return unsigned(a - max(0, a-4)/2) | (v < 0 ? 8u : 0u);
}
struct Fragment {
  unsigned w[4];
  __device__ __forceinline__ unsigned pair(int p) const {
    const unsigned v = w[p >> 2] >> (4 * (p & 3));
    const unsigned bits = 0x67f867f8u + ((v << 1) & 0x000e000eu);
    const auto half = __hsub2(*reinterpret_cast<const __half2*>(&bits), __float2half2_rn(2039.f));
    return *reinterpret_cast<const unsigned*>(&half) | ((v << 12) & 0x80008000u);
  }
  __device__ __forceinline__ void load(const unsigned* src, int lane) {
    const auto a = __ldcs(reinterpret_cast<const uint4*>(src) + lane);
    w[0] = a.x; w[1] = a.y; w[2] = a.z; w[3] = a.w;
  }
  __device__ __forceinline__ uint4 row(int r) const {
    return make_uint4(pair(4*r), pair(4*r+1), pair(4*r+2), pair(4*r+3));
  }
};

// Keep the same order of both reductions, the four bytes per word and
// the same outward rounding for the fused and standalone input paths.
template<int K, typename Load>
__device__ __forceinline__ void quantize_residual(int r, float norm, double* tmp,
                                                  int* q, float4* params, Load load) {
  const int t = threadIdx.x;
  const float h = fmaxf(norm*.00053f, 0x1p-46f);
  double err = 0., sum = 0.;
  int qs = 0;
#pragma unroll 1
  for (int j = 0; j < K/1024; ++j) {
    unsigned word = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int k = j*1024 + 128*(t/32) + 32*i + t%32;
      const double z = load(k);
      const int u = __float2int_rn(fminf(127.f, fmaxf(-127.f, float(z)/h)));
      word |= (unsigned(u)&255u) << (8*i);
      err += fabs(z - double(u)*h);
      sum += z*z;
      qs += u;
    }
    q[r*(K/4)+j*256+t] = int(word);
  }
  sum = ds41_head6::sum256(sum, tmp);
  err = ds41_head6::sum256(err, tmp);
  const double total = ds41_head6::sum256(qs, tmp);
  if (!t) {
    // xn.x also includes 2^-13*|a|_1. This margin covers roundoff
    // in the four FP64 subtractions even for inputs close to Da.
    const double guard = double(norm)*1.e-6;
    params[r] = make_float4(h, __double2float_ru(err*1.0002 + guard),
        __double2float_rd(fmax(0., sqrt(sum)*.9999 - guard)), float(total));
  }
}
} // namespace ds41_head4

namespace ds41_head5 {
constexpr int K = ds41_head6::K;
constexpr int M = 32;
constexpr int Turn = 10;
using ds41_head6::sum256;

// The 16 nonnegative levels are 0..10,12,14,16,18,20. Crossing the
// binary16 exponent boundary at 2048 doubles the spacing automatically.
__device__ __forceinline__ int code(float v, float scale) {
  const float z = fminf(20.f, fabsf(v / scale));
  const int a = z > Turn ? Turn + __float2int_rn((z - Turn) * .5f) : __float2int_rn(z);
  const int q = a + max(a - Turn, 0);
  return v < 0.f ? -q : q;
}

__device__ __forceinline__ unsigned magnitude(int v) {
  const int a = abs(v);
  return unsigned(a - max(a - Turn, 0) / 2);
}

struct Fragment {
  unsigned w[5];

  __device__ __forceinline__ unsigned pair(int p) const {
    const unsigned mag = (w[p >> 2] >> (4 * (p & 3))) & 0x000f000fu;
    const unsigned bits = (0x6800u - Turn) * 0x10001u + mag;
    const unsigned sign = (w[4] << (15 - p)) & 0x80008000u;
    const auto v = __hsub2(*reinterpret_cast<const __half2*>(&bits),
                           __floats2half2_rn(2048.f - Turn, 2048.f - Turn));
    return *reinterpret_cast<const unsigned*>(&v) | sign;
  }
  __device__ __forceinline__ void load(const unsigned* src, int lane) {
    const auto a = __ldcs(reinterpret_cast<const uint4*>(src) + lane);
    w[0] = a.x; w[1] = a.y; w[2] = a.z; w[3] = a.w;
    w[4] = __ldcs(src + 128 + lane);
  }
  __device__ __forceinline__ uint4 row(int r) const {
    return make_uint4(pair(4*r), pair(4*r+1), pair(4*r+2), pair(4*r+3));
  }
};

// For row W, actual decoded S = scale * code, E = W - S and four
// preloaded columns D, store ||E||, max(||S||,||W||), D^T E (in two
// float2 planes). D only helps the bound. It does not model the logits.
template<bool Four>
__device__ __forceinline__ int level(float v, float scale) {
  return Four ? ds41_head4::code(v, scale) : code(v, scale);
}

template<bool Four, bool OnlyScale=false>
__global__ void fit(const __nv_bfloat16* src, const float* dir, float* sc,
                    float2* bnd, int v, unsigned* bad) {
  const int r = blockIdx.x;
  const auto* w = src + (long long)r * K;
  __shared__ double tmp[8];
  double w2 = 0;
  for (int i = threadIdx.x; i < K; i += 256) {
    const double x = __bfloat162float(w[i]);
    w2 += x * x;
  }
  w2 = sum256(w2, tmp);
  if (!isfinite(w2) || w2 > 0x1p40 || (w2 > 0 && w2 < 0x1p-40)) {
    if (!threadIdx.x) { atomicOr(bad, 1u); sc[r] = 1.f; }
    return;
  }

  float scale = w2 > 0 ? float(Four ? 3.05 * sqrt(w2 / K) / 21. : 3.322 * sqrt(w2 / K) / 20.) : 1.f;
#pragma unroll 1
  for (int iter = 0; iter < 5; ++iter) {
    double xq = 0, qq = 0;
    for (int i = threadIdx.x; i < K; i += 256) {
      const float x = __bfloat162float(w[i]);
      const int q = level<Four>(x, scale);
      xq += double(x) * q;
      qq += q * q;
    }
    xq = sum256(xq, tmp);
    qq = sum256(qq, tmp);
    if (qq > 0) scale = float(xq / qq);
  }

  if constexpr (OnlyScale) {
    if (!threadIdx.x) {
      if (!(scale > 0.f) || !isfinite(scale)) atomicOr(bad, 1u);
      sc[r] = scale;
    }
    return;
  }
  double e2 = 0, s2 = 0, projection[4] = {};
  for (int i = threadIdx.x; i < K; i += 256) {
    const float x = __bfloat162float(w[i]);
    const double s = double(level<Four>(x, scale)) * scale;
    const double e = double(x) - s;
    e2 += e * e;
    s2 += s * s;
#pragma unroll
    for (int j = 0; j < 4; ++j) projection[j] += e * dir[4*i+j];
  }
  e2 = sum256(e2, tmp);
  s2 = sum256(s2, tmp);
#pragma unroll
  for (int j = 0; j < 4; ++j) projection[j] = sum256(projection[j], tmp);
  if (!threadIdx.x) {
    if (!isfinite(e2 + s2) || !(scale > 0.f)) atomicOr(bad, 1u);
    sc[r] = scale;
    bnd[r] = make_float2(float(sqrt(e2) * 1.0001), float(sqrt(fmax(w2, s2)) * 1.001));
    bnd[v+r] = make_float2(float(projection[0]), float(projection[1]));
    bnd[2*v+r] = make_float2(float(projection[2]), float(projection[3]));
  }
}

// As in PACK6, every consumed code is checked at load time. Each
// sub-tile is 32 vectors of 16 B and, only in PACK5, 32 sign words.
template<bool Four>
__global__ void pack(const __nv_bfloat16* src, int v, const float* scale, unsigned* dst, unsigned* bad) {
  const int id = blockIdx.x * blockDim.x + threadIdx.x;
  const int lane = id % 32, g = lane >> 2, t = lane & 3;
  const int tile = id / 32, r0 = (tile / (K/64)) * 32, k0 = tile % (K/64) * 64 + 16*t;
  if (r0 >= v) return;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    std::conditional_t<Four, ds41_head4::Fragment, Fragment> f{};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int r = r0 + 8*i + g;
      const auto* w = src + (long long)r * K + k0 + 8*h;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int p = 4*i + j;
        const int x = level<Four>(__bfloat162float(w[2*j]), scale[r]);
        const int y = level<Four>(__bfloat162float(w[2*j+1]), scale[r]);
        if constexpr (Four) {
          f.w[i] |= (ds41_head4::magnitude(x) | (ds41_head4::magnitude(y) << 16)) << (4*j);
        } else {
          f.w[i] |= (magnitude(x) | (magnitude(y) << 16)) << (4*j);
          f.w[4] |= (unsigned(x < 0) | (unsigned(y < 0) << 16)) << p;
        }
        const unsigned u = f.pair(p);
        const auto xy = __half22float2(*reinterpret_cast<const __half2*>(&u));
        if (xy.x != x || xy.y != y) atomicOr(bad, 2u);
      }
    }
    unsigned* dest = dst + (2*tile+h) * 32 * (Four ? 4 : 5);
    reinterpret_cast<uint4*>(dest)[lane] = make_uint4(f.w[0], f.w[1], f.w[2], f.w[3]);
    if constexpr (!Four) dest[128 + lane] = f.w[4];
  }
}

// For any computed coefficients a, h = half(x), let z = x - Da.
// x.W = h.S + a.(D^T E) + z.E + (x-h).S. Compute ||z|| directly
// in FP64 using the *same* FP32 coefficients as the scoring kernel.
// No assumption of orthogonality, training quality or hit rate enters
// the two Cauchy bounds. The 2^-10 arithmetic budget uses the full
// input norm. For ||D_j|| <= 1.01 the added correction is bounded by
// 1.01 ||a||_1 ||E||; reserve another 2^-13 of ||a||_1 ||E|| for
// its projection, multiply-add and storage roundoff.
template<bool Eager>
__global__ void prep(const __nv_bfloat16* x, const float* dir, int m, int world,
                     __half* xh, float2* xn, int* cnt, unsigned long long* keys,
                     int* overflow, float* packet, int* residual) {
  const int r = blockIdx.x;
  __shared__ double saved[Eager ? K : 1];
  __shared__ double tmp[8];
  float a[4] = {};
  double x2 = 0, h2 = 0, z2 = 0, l1 = 0;
  for (int k = threadIdx.x; k < K; k += 256) {
    const float v = __bfloat162float(x[r*K+k]);
    const __half hv = __float2half_rn(v);
    xh[r*K+k] = hv;
    const double d = double(v) - __half2float(hv);
    x2 += double(v) * v;
    h2 += d * d;
#pragma unroll
    for (int j = 0; j < 4; ++j) a[j] += v * dir[4*k+j];
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    a[j] = float(sum256(double(a[j]), tmp));
    l1 += fabs(double(a[j]));
  }
  for (int k = threadIdx.x; k < K; k += 256) {
    double z = __bfloat162float(x[r*K+k]);
#pragma unroll
    for (int j = 0; j < 4; ++j) z -= double(a[j]) * dir[4*k+j];
    if constexpr (Eager) saved[k] = z;
    z2 += z * z;
  }
  x2 = sum256(x2, tmp);
  h2 = sum256(h2, tmp);
  z2 = sum256(z2, tmp);
  const float norm = float((sqrt(z2) + l1 * 0x1p-13) * 1.0011);
  if constexpr (Eager) {
    // The block barriers in sum256 published all K residuals. The
    // packed buffer survives both the screen and the TP reduction.
    auto* params = reinterpret_cast<float4*>(residual + m*K/4);
    ds41_head4::quantize_residual<K>(r, norm, tmp, residual, params,
                                     [&](int k) { return saved[k]; });
  }
  if (!threadIdx.x) {
    const bool bad = !isfinite(x2 + h2 + z2 + l1) || (x2 > 0 && x2 < 0x1p-40);
    xn[r] = make_float2(norm, float((sqrt(h2) + sqrt(x2) * 0x1p-10) * 1.0011));
    xn[M+r] = make_float2(a[0], a[1]);
    xn[2*M+r] = make_float2(a[2], a[3]);
    cnt[r] = 0;
    // As in the FP8 path, atomicMax preserves the invalid-input marker.
    keys[r] = bad ? ~0ULL : 0ULL;
    if (r == 0) *overflow = 0;
  }
  if (r == 0) {
    for (int i = threadIdx.x; i < world*m*2; i += 256) packet[i] = 0.f;
  }
}

__device__ __forceinline__ float adjust(const float2* bnd, int v, int row, const float2* xn, int r) {
  const float2 p = bnd[v+row], q = bnd[2*v+row];
  const float2 a = xn[M+r], b = xn[2*M+r];
  return p.x * a.x + p.y * a.y + q.x * b.x + q.y * b.y;
}
} // namespace ds41_head5
