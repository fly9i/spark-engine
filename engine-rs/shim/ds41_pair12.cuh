// Internal MoE scratch format. Four BF16s keep their four low bytes.
// In each high byte, translate magnitudes [55,62] into three bits and
// retain the sign. The common path consumes twelve bits per value.
//
// A zero *first nibble* is reserved. On overflow or collision, reuse
// the other 12 bits of the tag verbatim, write 16 bits to the side
// plane, and share a last byte with the adjacent packet (4 bits each).
// Thus any BF16 tuple is representable with a fixed 17-bit reservation.
// Only escapes read the side planes. No prefix sums or atomics.
#pragma once
#include <cuda_runtime.h>
#include <cstdint>

namespace ds41_pair12 {
constexpr unsigned kBias = 55;
// The low two bits of the ARN header select operands. The pair count
// uses bits 2..19, leaving bit 20 for the scratch format of this matrix.
constexpr int kFolded = 1 << 20;
static_assert((32768 * 6 << 2) < kFolded);
constexpr size_t extra(size_t elements) { return elements / 8; }

// The producer calls from the full warp, even for partial tiles. Each
// four-lane group owns consecutive packet offsets in order 0,2,1,3.
// Lanes differing in bit 1 have the same row predicate and share a byte.
__device__ __forceinline__ void store(uint8_t* raw, int n, int j, uint32_t a, uint32_t b, bool valid) {
  const uint32_t hi = __byte_perm(a, b, 0x7531);
  const uint32_t lo = __byte_perm(a, b, 0x6420);
  // Prevent borrows across adjacent bytes with a per-byte high bit.
  const uint32_t x = (hi | 0x80808080u) - (0x01010101u * kBias);
  const uint32_t c = (x & 0x07070707u) | ((hi >> 4) & 0x08080808u);
  const uint32_t z = __byte_perm(c | (c >> 4), 0, 0x4420);
  const bool escape = valid && ((z & 15u) == 0 || (x & 0x78787878u) != 0);
  const uint16_t tag = escape ? hi & ~15u : z;
  if (valid) {
    __stcs(reinterpret_cast<uint32_t*>(raw) + j, lo);
    __stcs(reinterpret_cast<uint16_t*>(raw + n) + j, tag);
    if (escape) __stcs(reinterpret_cast<uint16_t*>(raw + n + n / 2) + j, uint16_t(hi >> 16));
  }
  const unsigned t = (hi & 15u) | (escape ? 256u : 0u);
  const unsigned peer = __shfl_xor_sync(0xffffffffu, t, 2);
  if ((j & 1) == 0 && ((t | peer) & 256u))
    raw[2L * n + j / 2] = uint8_t(t | (peer << 4));
}


// After a whole tile is in shared memory, a single lane can own two
// consecutive 4-tuples and the byte they share. The default representation
// is identical to store(). Fold uses one escape for all eight values.
template<bool Fold=false>
__device__ __forceinline__ void store8(uint8_t* raw, int n, int j, uint4 v) {
  auto encode = [](unsigned a, unsigned b, bool first) {
    const uint32_t hi = __byte_perm(a, b, 0x7531);
    const uint32_t lo = __byte_perm(a, b, 0x6420);
    const uint32_t x = (hi | 0x80808080u) - (0x01010101u * kBias);
    const uint32_t c = (x & 0x07070707u) | ((hi >> 4) & 0x08080808u);
    const uint32_t z = __byte_perm(c | (c >> 4), 0, 0x4420);
    const bool escape = ((!Fold || first) && (z & 15u) == 0) || (x & 0x78787878u) != 0;
    const uint16_t tag = !Fold && escape ? hi & ~15u : z;
    return make_uint4(lo, tag, hi, escape);
  };
  const auto a = encode(v.x, v.y, true);
  const auto b = encode(v.z, v.w, false);
  __stcs(reinterpret_cast<uint2*>(raw) + j, make_uint2(a.x, b.x));
  if constexpr (Fold) {
    unsigned tag = a.y | (b.y << 16);
    if (a.w || b.w) {
      // A zero low nibble is the common escape marker. If bit six in
      // A[0] and every B byte was clear, distribute the removed nibble
      // into those four B bits. Otherwise preserve all five bytes.
      const bool hard = ((a.z & 64u) | (b.z & 0x40404040u)) != 0;
      tag = (a.z & 0xfffffff0u) | (hard ? 64u : 0u);
      const unsigned bits = ((a.z & 15u) * 0x08102040u) & 0x40404040u;
      __stcs(reinterpret_cast<uint32_t*>(raw + n + n / 2) + j, hard ? b.z : b.z | bits);
      if (hard) raw[2L * n + j] = uint8_t(a.z);
    }
    __stcs(reinterpret_cast<uint32_t*>(raw + n) + j, tag);
    return;
  }
  __stcs(reinterpret_cast<uint32_t*>(raw + n) + j, a.y | (b.y << 16));
  if (a.w || b.w) {
    __stcs(reinterpret_cast<uint32_t*>(raw + n + n / 2) + j, (a.z >> 16) | (b.z & 0xffff0000u));
    raw[2L * n + j] = uint8_t((a.z & 15u) | (b.z << 4));
  }
}

__device__ __forceinline__ uint32_t high(unsigned z) {
  const uint32_t v = __byte_perm(z, z, 0x1100);
  const uint32_t q = (v & 0x000f000fu) | ((v >> 4) & 0x0f000f00u);
  return ((q & 0x07070707u) + (0x01010101u * kBias)) | ((q << 4) & 0x80808080u);
}

__device__ __forceinline__ uint4 load8(const uint8_t* raw, int n, int j, bool folded=false) {
  const unsigned z = reinterpret_cast<const uint32_t*>(raw + n)[j];
  const uint2 lo = reinterpret_cast<const uint2*>(raw)[j];
  auto a = high(z & 65535u);
  auto b = high(z >> 16);
  const bool ea = (z & 15u) == 0;
  const bool eb = (z & (15u << 16)) == 0;
  if (folded && ea) {
    b = reinterpret_cast<const uint32_t*>(raw + n + n / 2)[j];
    if (z & 64u) {
      a = (z & ~255u) | raw[2L * n + j];
    } else {
      const unsigned bits = (b >> 6) & 0x01010101u;
      a = (z & ~15u) | ((bits * 0x01020408u) >> 24);
      b &= ~0x40404040u;
    }
  } else if (!folded && (ea || eb)) {
    const auto* side = reinterpret_cast<const uint16_t*>(raw + n + n / 2) + j * 2;
    const unsigned t = raw[2L * n + j];
    if (ea) a = (uint32_t(side[0]) << 16) | (z & 65535u) | (t & 15u);
    if (eb) b = (uint32_t(side[1]) << 16) | (z >> 16) | (t >> 4);
  }
  return make_uint4(__byte_perm(lo.x, a, 0x5140), __byte_perm(lo.x, a, 0x7362),
                    __byte_perm(lo.y, b, 0x5140), __byte_perm(lo.y, b, 0x7362));
}
}  // namespace ds41_pair12
