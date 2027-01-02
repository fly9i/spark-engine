// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// UE8M0 for the natural expert down projection only. Included after
// ScaleV and s_word. No change to the on-disk weights, K order or MMA.
#pragma once

constexpr int kDownS1 = 1024;

// Down projection. 6 steps use 24 parity bits plus an exception
// position. 9 steps use 36 bits plus two positions. 31/63 mean
// absent. 119 and 122 have opposite correction signs, determined
// by parity. All other cases preserve an exact slow path.
template<int N, int Style = 2>
struct S1Row {
  static_assert(N == 6 || N == 9);
  unsigned word, fix, hi, fixhi, row;
  bool escape;
  const uint8_t* side;
  const unsigned* raw;
  __device__ __forceinline__ void read(ScaleV v, int i) {
    row = i;
    raw = reinterpret_cast<const unsigned*>(v.raw);
    if constexpr (N == 9) {
      // Each set of 32 rows occupies the existing 288-byte S2
      // code budget. Low words first, then 5 byte planes.
      side = v.code + (i >> 5) * 288;
      auto* a = reinterpret_cast<const unsigned*>(side) + (i & 31);
      auto* b = reinterpret_cast<const unsigned short*>(v.desc) + i;
      word = (Style & 1) ? __ldg(a) : __ldcs(a);
      hi = (Style & 1) ? __ldg(b) : __ldcs(b);
      const unsigned f = (hi >> 4) & 63u, g = hi >> 10;
      escape = (g-61u) < 2u;
      const auto mask = (1ull << f) | (1ull << g);
      fix = unsigned(mask);
      fixhi = unsigned(mask >> 32);
    } else {
      const auto* p = reinterpret_cast<const unsigned*>(v.code);
      word = (Style & 1) ? __ldg(p+i) : __ldcs(p+i);
      escape = word >> 31;
      fix = 1u << ((word >> 24) & 31);
      fixhi = hi = 0;
    }
  }
  __device__ __forceinline__ unsigned decode(int s) const {
    unsigned x = (s == 8 ? hi : word) >> (4 * (s & 7));
    unsigned h = (s == 8 ? fixhi : fix) >> (4 * (s & 7));
    x = 0x78787878u | (((x & 15u) * 0x204081u) & 0x01010101u);
    h = ((h & 15u) * 0x204081u) & 0x01010101u;
    // Toggle bit 1 for 120 -> 122, bits 1..3 for 121 -> 119.
    if constexpr (Style & 2) x ^= (h << 1) | ((x & h) * 12u);
    else x += (h << 1) - ((h & x) << 2);
    if (escape) {
      if constexpr (N == 6) return __ldg(raw + (word & 0x7fffffffu) * 6 + s);
      if (hi >> 10 == 62) return __ldg(raw + word + s * 8);
      unsigned code = s < 4 ? (word >> (s * 8)) & 255u : __ldg(side + s * 32 + (row & 31));
      return (hi & 255u) * 0x01010101u + s2_spread(code);
    }
    return x;
  }
};

// Input row i in the source expert, output row j in the pool.
// Each row owns 4 + 5 + 2 bytes, even if every row is an exception.
__device__ __forceinline__ unsigned s1_gather_even(unsigned x) {
  x &= 0x55555555u;
  x = (x | (x >> 1)) & 0x33333333u;
  x = (x | (x >> 2)) & 0x0f0f0f0fu;
  x = (x | (x >> 4)) & 0x00ff00ffu;
  return (x | (x >> 8)) & 65535u;
}

__device__ __forceinline__ void s1_encode9(ScaleV src, int i, ScaleV dst, int j) {
  uint4 d = __ldg(src.desc + (i >> 3));
  const unsigned g = i & 7;
  unsigned lo, hi;
  auto* p = const_cast<uint8_t*>(dst.code) + (j >> 5) * 288;
  if (int(d.z) >= 0) {
    lo = d.z * 72 + g;
    hi = 62u << 10;
  } else {
    const auto base = ((g < 4 ? d.x : d.y) >> (8 * (g & 3))) & 255u;
    auto* a = src.code + (i >> 3) * 72 + g;
    unsigned c[9];
#pragma unroll
    for (int s = 0; s < 9; ++s) c[s] = __ldg(a + s * 8);
    const unsigned x = c[0] | (c[1] << 8) | (c[2] << 16) | (c[3] << 24);
    const unsigned y = c[4] | (c[5] << 8) | (c[6] << 16) | (c[7] << 24);
    const unsigned z = c[8];
    // The two code planes give parity and distance from the centre.
    const unsigned bottom = s1_gather_even(x) | (s1_gather_even(y) << 16);
    const unsigned top = s1_gather_even(x >> 1) | (s1_gather_even(y >> 1) << 16);
    const unsigned long long mask = (1ull << 36)-1;
    const auto l = bottom | (uint64_t(s1_gather_even(z)) << 32);
    const auto h = top | (uint64_t(s1_gather_even(z >> 1)) << 32);
    const auto bits = base == 120 ? l : l ^ mask;
    auto diff = base == 119 ? ((l ^ h) ^ mask) : (base == 120 ? h : h | l);
    const bool other = base - 119u > 2 || (base == 120 && (l & h)) || (base == 121 && h);
    if (other || __popcll(diff) > 2) {
      lo = x;
      hi = (61u << 10) | base;
#pragma unroll
      for (int s = 4; s < 9; ++s) p[s * 32 + (j & 31)] = uint8_t(c[s]);
    } else {
      const unsigned first = diff ? __ffsll(diff)-1 : 63;
      diff &= diff-1;
      const unsigned second = diff ? __ffsll(diff)-1 : 63;
      lo = unsigned(bits);
      hi = unsigned(bits >> 32) | (first << 4) | (second << 10);
    }
  }
  __stcs(reinterpret_cast<unsigned*>(p) + (j & 31), lo);
  __stcs(reinterpret_cast<unsigned short*>(const_cast<uint4*>(dst.desc)) + j, (unsigned short)hi);
}

template <int Steps, bool C2>
struct DownScale {
  S1Row<Steps> value;
  __device__ __forceinline__ void read(ScaleV s, long long tile, int steps, int g) {
    value.read(s, int(tile * 8 + g));
  }
  __device__ __forceinline__ unsigned at(int step) const { return value.decode(step); }
};

template <bool C2>
struct DownScale<0, C2> {
  SSrc value;
  __device__ __forceinline__ void read(ScaleV s, long long tile, int steps, int g) {
    value = s_src<C2>(s, tile, steps, 0, g);
  }
  __device__ __forceinline__ unsigned at(int step) const { return s_word(value, step); }
};

// Resident six-step matrices use a separate tail. While packing, count
// all exceptional rows even on overflow, and never write past capacity.
__global__ void s1_encode6(const unsigned* src, unsigned* dst, int rows, int capacity, unsigned* stats) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows) return;
  unsigned word = 0, diff = 0;
  bool other = false;
  unsigned v[6];
#pragma unroll
  for (int s = 0; s < 6; ++s) {
    v[s] = src[(i/8) * 48 + 8*s + (i&7)];
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      const unsigned u = (v[s] >> (8*b)) & 255u;
      other |= u - 119u > 3;
      word |= (u & 1u) << (4*s+b);
      diff |= unsigned(u - 120u > 1) << (4*s+b);
    }
  }
  if (other || __popc(diff) > 1) {
    unsigned k = atomicAdd(stats, 1u);
    if (k >= unsigned(capacity)) return;
    word = 0x80000000u | k;
#pragma unroll
    for (int s = 0; s < 6; ++s) dst[rows + k * 6 + s] = v[s];
  } else {
    word |= (diff ? unsigned(__ffs(diff)-1) : 31u) << 24;
  }
  dst[i] = word;
}

inline ScaleV s1_view6(const void* ptr, int rows) {
  auto* p = static_cast<const uint8_t*>(ptr);
  return ScaleV{p + 4 * rows, p, nullptr};
}

__global__ void s1_check6(const unsigned* src, ScaleV dst, int rows, int capacity, unsigned* stats) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows || stats[0] > unsigned(capacity)) return;
  S1Row<6> v;
  v.read(dst, i);
  if (v.escape && (v.word & 0x7fffffffu) >= stats[0]) {
    atomicAdd(stats + 1, 1u);
    return;
  }
#pragma unroll
  for (int s = 0; s < 6; ++s)
    if (v.decode(s) != src[(i/8)*48 + 8*s + (i&7)]) atomicAdd(stats + 1, 1u);
}

// Only for the seeded kernel test. Real slot producers encode while
// scattering or installing, so they never read a partially written slot.
__global__ void s1_test9(ScaleV src, ScaleV dst, int rows) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < rows) s1_encode9(src, i, dst, i);
}
