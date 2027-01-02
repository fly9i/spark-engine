// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Lossless FP8 decode layout, local to DS41's MX kernels. FP8 scale tensors are unchanged.
// One warp owns 8 rows x 128 columns. Each lane holds 32 bytes, already in MMA
// register order. Store the sign and (magnitude - 58) mod 64. Restoring 58
// recovers exactly the original byte, except for bit 6 outside [58,121].
// Seven 32-bit words carry the eighth word in the seven unused bit planes.
// Correction masks use bit (word + 8*byte), so a single shift aligns
// each byte's correction with bit 6. There is no nibble multiplication.
// Lane (960 B) stores a 16-bit code with up to three positions per lane.
// Warp (928 B) shares 32 position codes and stores each lane's inclusive
// end mod 8. Excess corrections use an exact, stable-order spill table.
// Triple (layout 2) assumes bit 6 set, without changing any original bit.
// For a 128+64 slice it folds the literal tail into the same correction
// code as the first two spans. One 16-bit tag addresses three of 48 bits
// or a pair of spill masks. Other layouts retain their literal tails.
// Never move a dot product across a slice boundary.
namespace {
constexpr uint32_t C7_BIT = 0x40404040u;
template<bool Warp> constexpr unsigned C7_CAP = Warp ? (1u << 20) : 32767u;
struct C7Plan {
  int ns, slices, pairs, pitch, saved, extra;
  // Layout 5 keeps all correction headers in logical order. Within
  // each wide 8-row strip, store the next tile of all eight warps
  // together. Each warp still owns its original contiguous K slice.
  bool interleave = false;
  __host__ __device__ explicit C7Plan(int k, bool warp = false, bool triple = false, bool quads = false) : ns(k / 64), slices(k == 768 ? 4 : 8),
      pairs(ns < slices * 4 ? slices : ns / 2), pitch(ns * 512 - pairs * (warp ? 96 : 64)), saved(warp ? 96 : 64),
      extra(triple ? 32 : 0) {
    if (quads) {
      pitch = ns * 448;
      saved = 128;
      extra = 64;
    } else pitch -= (ns - 2 * pairs) * extra;
  }
  // Layout 6 has no fixed suffix plane. Headers travel with the
  // interleaved data so all eight warps read nearby suffixes.
  __host__ __device__ void stream_layout() {
    interleave = true;
    pitch = ns * 384;
    saved = 256;
  }
  __host__ __device__ bool small() const { return pairs == slices; }
  __host__ __device__ bool valid() const {
    return (ns >= 2 * slices && ns <= 3 * slices) || (ns >= 4 * slices && ns % (2 * slices) == 0);
  }
};
struct C7Tile {
  int row, span, offset;
  bool tail;
  __device__ C7Tile(C7Plan plan, int id) {
    row = id / plan.pairs;
    int j = id - row * plan.pairs;
    span = plan.small() ? j * plan.ns / plan.slices : 2 * j;
    offset = row * plan.pitch + span * 512 - j * plan.saved - (span - 2 * j) * plan.extra;
    if (plan.interleave) {
      const int steps = plan.pairs / 8;
      offset = row * plan.pitch + (j % steps * 8 + j / steps) * (1024 - plan.saved);
    }
    tail = plan.small() && (j + 1) * plan.ns / plan.slices > span + 2;
  }
};
struct C7Frag { uint4 a; uint2 b; unsigned c, d; };
template<bool Warp>
__device__ __forceinline__ C7Frag c7_load(const uint8_t* p, int lane) {
  const unsigned d = Warp ? (unsigned)__ldcs(p + 896 + lane) : (unsigned)__ldcs((const uint16_t*)(p + 896) + lane);
  return {__ldcs((const uint4*)p + lane), __ldcs((const uint2*)(p + 512) + lane),
          __ldcs((const uint32_t*)(p + 768) + lane), d};
}

template<bool Triple>
__device__ __forceinline__ unsigned warp_corrections(unsigned code, const unsigned* spill, bool paired) {
  const unsigned f = ~0u, lane = threadIdx.x & 31;
  unsigned end = code >> 5;
  unsigned last = __shfl_up_sync(f, end, 1);
  if (!lane) last = 0;
  const unsigned carry = __ballot_sync(f, end < last);
  // At most 32 positions => at most four wraps. Five consecutive wraps
  // mark a spill. Its 15-bit warp index lives in lanes 0, 1 and 2.
  if ((carry & 62u) == 62u) {
    unsigned idx = __shfl_sync(f, code, 0) & 31u;
    idx |= (__shfl_sync(f, code, 1) & 31u) << 5;
    idx |= (__shfl_sync(f, code, 2) & 31u) << 10;
    if constexpr (Triple) {
      if (paired) {
        // A preceding 192-column tile may contribute a nonmultiple of 32.
        idx |= (__shfl_sync(f, code, 3) & 31u) << 15;
        return __ldg(spill + 2 * (idx + lane));
      }
    }
    return __ldg(spill + idx * 32 + lane);
  }
  const unsigned pos = last + __popc(carry & ((1u << lane) - 1u)) * 8;
  const unsigned count = (end - last) & 7;
  unsigned mask = 0;
#pragma unroll
  for (int j = 0; j < 3; ++j) {
    unsigned bit = __shfl_sync(f, code, pos + j);
    mask |= unsigned(j < count) << (bit & 31);
  }
  if (__any_sync(f, count > 3)) {
#pragma unroll
    for (int j = 3; j < 7; ++j) {
      unsigned bit = __shfl_sync(f, code, pos + j);
      if (j < count) mask |= 1u << (bit & 31);
    }
  }
  return mask;
}
__device__ __forceinline__ void c7_unpack(C7Frag v,unsigned mask,uint32_t (&w)[8]) {
  const unsigned a[7] = {v.a.x,v.a.y,v.a.z,v.a.w,v.b.x,v.b.y,v.c};
  unsigned z = 0;
#pragma unroll
  for (int j = 0; j < 7; ++j) {
    unsigned b = a[j] & C7_BIT;
    z |= b >> (6 - j);
    w[j] = a[j];
  }
  w[7] = (z & 0x3f3f3f3fu) | ((z & C7_BIT) << 1);
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const unsigned delta = j == 7 ? mask >> 1 : mask << (6 - j);
    w[j] = (w[j] & ~C7_BIT) | (~delta & C7_BIT);
  }
}
__device__ __forceinline__ uint4 c7_triple(const uint8_t* p, int lane, const unsigned* spill, uint32_t (&w)[8]) {
  C7Frag v = {__ldcs((const uint4*)p + lane), __ldcs((const uint2*)(p + 512) + lane),
              __ldcs((const uint32_t*)(p + 768) + lane), 0u};
  const uint4 y=__ldcs((const uint4*)(p+896)+lane);
  // The high nibble indexes sorted triples of 16-bit groups, in
  // lexicographic order 000,001,002,011,012,022,111,112,122,222.
  // Code A maps to 333 (no bits). A repeat fills a short triple.
  const unsigned d = y.w >> 16, sh = (d >> 12) * 2;
  unsigned lo,hi;
  if(d>=0xc000u) {
    const uint2 m = __ldg((const uint2*)spill + (d & 0x3fffu));
    lo=m.x;hi=m.y;
  } else {
    const unsigned p0=((d>>0)&15u) | (((0xfff95000u>>sh)&3u)<<4);
    const unsigned p1=((d>>4)&15u) | (((0xfffa5940u>>sh)&3u)<<4);
    const unsigned p2=((d>>8)&15u) | (((0xfffa9a64u>>sh)&3u)<<4);
    // PTX shl clamps a shift >=32 to 32. No C++ overshift.
    auto one=[](unsigned pos) { unsigned out; asm("shl.b32 %0, 1, %1;" : "=r"(out) : "r"(pos)); return out; };
    lo=one(p0)|one(p1)|one(p2); hi=one(p0-32)|one(p1-32)|one(p2-32);
  }
  c7_unpack(v,lo,w);
  const unsigned b[4]={y.x&C7_BIT,y.y&C7_BIT,y.z&C7_BIT,y.w&0x4040u};
  unsigned z=b[3];
#pragma unroll
  for(int i=0;i<3;++i) z|=(b[i]>>(6-2*i)) | (b[i]>>(21-2*i));
  const unsigned edge=(y.w & 0xffffu) | ((z&0x3f3fu)<<16) | ((z&0x4040u)<<17);
  const unsigned m=(hi&0xffffu)|((hi&0xfffeu)<<15);
  return make_uint4((y.x & ~C7_BIT) | (~(m<<6)&C7_BIT),
                    (y.y & ~C7_BIT) | (~(m<<4)&C7_BIT),
                    (y.z & ~C7_BIT) | (~(m<<2)&C7_BIT),
                    (edge & ~C7_BIT) | (~m&C7_BIT));
}

template<bool Warp, bool Triple>
__device__ __forceinline__ void c7_decode(C7Frag v, const unsigned* spill, bool paired, uint32_t (&w)[8]) {
  if constexpr (Triple) {
    c7_unpack(v,warp_corrections<true>(v.d, spill, paired),w);
    return;
  }
  const unsigned a[7] = {v.a.x,v.a.y,v.a.z,v.a.w,v.b.x,v.b.y,v.c};
  unsigned z = 0;
#pragma unroll
  for (int j = 0; j < 7; ++j) {
    unsigned b = a[j] & C7_BIT;
    z |= j == 6 ? b << 1 : b >> (6 - j);
    w[j] = (a[j] & ~C7_BIT) + 0x3a3a3a3au;
  }
  w[7] = z + 0x3a3a3a3au;
  unsigned e = v.d, mask = 0;
  if constexpr (Warp) mask = warp_corrections<false>(e, spill, false);
  else if (e >= 32768u) mask = (1u << (e & 31)) | (1u << ((e >> 5) & 31)) | (1u << ((e >> 10) & 31));
  else if (e) mask = __ldg(spill + e - 1);
#pragma unroll
  for (int j = 0; j < 8; ++j) w[j] ^= (j == 7 ? mask >> 1 : mask << (6 - j)) & C7_BIT;
}
// Each centered magnitude uses an uncompressed low nibble and three high
// bits. Encode the four high fields from one MMA register as one symbol.
// The primary alphabet covers the 240 most frequent tuples of the fitted
// product distribution. Prefixes 240..255 plus an escape byte represent
// *every* 12-bit tuple. The table changes size and speed only, never values.
// Both maps are compile-time global data, shared across streams and graphs.
struct C7QuadTable {
  unsigned words[240 + 4096];
  unsigned short primary[4096];
  constexpr C7QuadTable() : words{}, primary{} {
    const unsigned short frequent[240] = {
      2925, 2926, 2933, 2989, 3437, 2997, 3445, 3501, 2934, 2990, 3438, 2413, 2861, 2917, 2924, 2998,
      3446, 3502, 3509, 3510, 2414, 2421, 2477, 2862, 2869, 2918, 2932, 2981, 2988, 3373, 3429, 3436,
      2422, 2478, 2485, 2870, 2982, 2996, 3374, 3381, 3430, 3444, 3493, 3500, 2349, 2405, 2412, 2853,
      2860, 2916, 3494, 2486, 3382, 3508, 1901, 2797, 2909, 2923, 2350, 2357, 2406, 2420, 2469, 2476,
      2854, 2868, 2980, 3365, 3372, 3428, 1902, 2798, 2910, 2987, 3435, 1909, 1965, 2805, 2931, 2973,
      3309, 3421, 2470, 3366, 2358, 2484, 3380, 3492, 2341, 2348, 2404, 2852, 1966, 1973, 3310, 3317,
      3485, 1910, 2806, 2974, 2995, 3422, 3443, 3499, 1900, 2796, 2908, 1837, 1893, 2285, 2397, 2411,
      2789, 2845, 2859, 2915, 3486, 3507, 1974, 3318, 2342, 2356, 2468, 3364, 1389, 2733, 2901, 2922,
      1908, 2475, 2804, 3371, 1838, 1845, 1894, 1957, 1964, 2286, 2293, 2398, 2419, 2461, 2790, 2846,
      2867, 2972, 2979, 3301, 3308, 3357, 3420, 3427, 1390, 1397, 1453, 2734, 2741, 2902, 2930, 2965,
      2986, 3245, 3413, 3434, 2340, 1846, 1958, 2294, 2462, 3302, 3358, 1972, 2483, 3316, 3379, 3484,
      3491, 2347, 1829, 1836, 1892, 2277, 2284, 2333, 2396, 2403, 2788, 2844, 2851, 1398, 2742, 2994,
      3442, 3477, 3498, 1454, 1461, 2966, 3246, 3253, 3414, 1899, 2795, 2907, 1773, 1885, 2781, 1325,
      2221, 2389, 2837, 1381, 1388, 2410, 2725, 2732, 2858, 2900, 2914, 3506, 1462, 3254, 3478, 1830,
      1956, 2278, 2334, 2355, 2467, 3300, 3363, 1844, 2292, 2460, 3356, 2921, 877, 2669, 2893, 1781,
    };
    for (unsigned i = 0; i < 240 + 4096; ++i) {
      unsigned h = i < 240 ? frequent[i] : i - 240;
      if (i < 240) primary[h] = i + 1;
      for (unsigned j = 0; j < 4; ++j)
        words[i] |= ((((h >> (3*j)) & 7u) << 4) + 11u) << (8*j);
    }
  }
};
__device__ const C7QuadTable c7_quad_table{};

__device__ __forceinline__ unsigned c7_before(unsigned count, unsigned lane) {
  unsigned n = count;
#pragma unroll
  for (unsigned d = 1; d < 32; d *= 2) {
    unsigned step = __shfl_up_sync(0xffffffffu, n, d);
    if (lane >= d) n += step;
  }
  return n - count;
}
#include "ds41_n4.cuh"
#include "ds41_n4_stream.cuh"

__device__ __forceinline__ unsigned c7_prefix_bits(unsigned v) {
  unsigned pairs = v & (v << 1);
  return (pairs & (pairs << 2)) & 0x80808080u;
}
// A 128-wide portion stores 8 words per lane. A 192-wide portion
// appends 4 more, with the same dictionary and one shared exception list.
// The 64-column suffix accounts for 256 low, 64 sign and 128 index bytes.
template<bool Small>
__device__ __forceinline__ void c7_quad_pack(uint8_t* p, unsigned lane, unsigned id, const unsigned (&first)[8],
                                             unsigned* masks, unsigned* ballots, const uint8_t* src, bool tail) {
  unsigned a[12] = {};
#pragma unroll
  for (int j = 0; j < 8; ++j) a[j] = first[j];
  if (Small && tail) {
    a_split(*(const uint2*)(src+128),a[8],a[9]);
    a_split(*(const uint2*)(src+160),a[10],a[11]);
  }
  unsigned part[6] = {}, sign = 0, sign2 = 0, idx[3] = {}, ext[12], count = 0;
#pragma unroll
  for (int j = 0; j < (Small ? 12 : 8); ++j) {
    if (j >= 8 && !tail) { ext[j] = 256u; continue; }
    unsigned high = 0;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      unsigned v = ((a[j] >> (8*t)) - 11) & 127u;
      high |= (v >> 4) << (t*3);
      if (j < 8) part[j%4] |= (v & 15) << (t*8 + (j/4)*4);
      else {
        part[4+(j&1)] |= (v & 15) << (8*t + ((j-8)/2)*4);
        sign2 |= ((a[j] >> (8*t+7)) & 1u) << (4*t+j-8);
      }
    }
    if (j < 8) sign |= (a[j] & 0x80808080u) >> (7-j);
    unsigned symbol = c7_quad_table.primary[high];
    unsigned code = symbol ? symbol - 1 : 240 + (high >> 8);
    idx[j/4] |= code << ((j&3)*8);
    ext[j] = symbol ? 256u : (high & 255u);
    count += !symbol;
  }
  ((uint4*)p)[lane] = make_uint4(part[0],part[1],part[2],part[3]);
  ((unsigned*)(p+512))[lane] = sign;
  ((uint2*)(p+640))[lane] = make_uint2(idx[0],idx[1]);
  if (Small && tail) {
    ((uint2*)(p+896))[lane] = make_uint2(part[4],part[5]);
    ((unsigned short*)(p+1152))[lane] = sign2;
    ((unsigned*)(p+1216))[lane] = idx[2];
  }

  // Clear padding before byte writes. The prefix counts 16-byte records
  // for 192-wide portions (up to 24), 8-byte records otherwise (up to 32).
  unsigned* words = masks + id*(Small ? 96 : 64);
#pragma unroll
  for (int i = 0; i < (Small ? 3 : 2); ++i) words[32*i+lane] = 0;
  unsigned pos = c7_before(count,lane);
  __syncwarp();
#pragma unroll
  for (int j = 0; j < (Small ? 12 : 8); ++j)
    if (ext[j] != 256u) ((uint8_t*)words)[pos++] = ext[j];
  if (lane == 31) {
    unsigned n = Small ? (pos+15) >> 4 : (pos+7) >> 3;
    ballots[id] = n == 32 ? 0xffffffffu : (1u << n) - 1u;
  }
}

template<bool Small>
__device__ __forceinline__ uint4 c7_quad_load(const uint8_t* p, unsigned lane, const unsigned* spill,
                                              unsigned id, unsigned (&a)[8], bool tail = false) {
  const unsigned* header = spill + id;
  unsigned entry = __ldg(header);
  uint2 idx = __ldcs((const uint2*)(p+640) + lane);
  uint4 v = __ldcs((const uint4*)p + lane);
  unsigned sign = __ldcs((const unsigned*)(p+512) + lane);
  unsigned part[4] = {v.x,v.y,v.z,v.w};
  unsigned count = __popc(c7_prefix_bits(idx.x)) + __popc(c7_prefix_bits(idx.y));
  unsigned first = count, idx2 = 0, s = 0;
  uint2 v2 = {};
  if (Small && tail) {
    v2 = __ldcs((const uint2*)(p+896) + lane);
    s = __ldcs((const unsigned short*)(p+1152) + lane);
    idx2 = __ldcs((const unsigned*)(p+1216) + lane);
    count += __popc(c7_prefix_bits(idx2));
  }
  unsigned pos = c7_before(count,lane);
  unsigned lo = 0, hi = 0;
  if (count) {
    // Up to eight successive bytes, possibly unaligned. The last tile
    // includes four guard words. Only count bytes are consumed.
    const unsigned* q = header + entry + (pos >> 2);
    unsigned a0 = __ldg(q), a1 = __ldg(q+1), a2 = __ldg(q+2), shift = (pos & 3)*8;
    lo = __funnelshift_r(a0,a1,shift);
    hi = __funnelshift_r(a1,a2,shift);
  }
  auto decode = [&](unsigned code, unsigned low, unsigned signs) {
    unsigned high = __ldg(c7_quad_table.words + code);
    if (code >= 240u) {
      high = __ldg(c7_quad_table.words + 240 + ((code-240u) << 8) + (lo & 255u));
      lo = __funnelshift_r(lo,hi,8);
      hi >>= 8;
    }
    // No cross-byte carry. The largest per-byte sum is 112 + 11 + 15.
    return ((high + (low & 0x0f0f0f0fu)) & 0x7f7f7f7fu) | (signs & 0x80808080u);
  };
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    unsigned code = ((j < 4 ? idx.x : idx.y) >> (8*(j%4))) & 255u;
    a[j] = decode(code,part[j&3] >> ((j/4)*4),sign << (7-j));
  }
  if (Small && tail) {
    // The suffix starts at a known byte count. Load it independently so
    // the first eight decodes only carry a 64-bit sliding window.
    if (count != first) {
      pos += first;
      const unsigned* q = header + entry + (pos >> 2);
      lo = __funnelshift_r(__ldg(q),__ldg(q+1),(pos & 3)*8);
    }
    hi = 0;
    unsigned sign2 = (s&15) | ((s&240)<<4) | ((s&3840)<<8) | ((s&61440)<<12);
    unsigned b[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      b[j] = decode((idx2 >> (8*j)) & 255u,(j&1 ? v2.y : v2.x) >> ((j/2)*4),sign2 << (7-j));
    }
    return make_uint4(b[0],b[1],b[2],b[3]);
  }
  return {};
}

template<bool Small, bool N4, bool Direct = false>
__device__ __forceinline__ uint4 c7_read(const uint8_t* p, unsigned lane, const unsigned* spill,
                                         unsigned id, unsigned (&a)[8], bool tail = false) {
  if constexpr (N4) return c7_n4_load<Small,Direct>(p, lane, spill, id, a, tail);
  else return c7_quad_load<Small>(p, lane, spill, id, a, tail);
}
// The 192-column path shares its prefix stream with the first 128 columns.
// For each tile allocate room even when every input uses a literal.
template<bool N4>
__host__ __device__ constexpr int c7_words(bool small) {
  return N4 ? (small ? 144 : 96) : (small ? 96 : 64);
}
template<bool Warp, bool Triple, bool Quads, bool N4 = false, bool Stream = false>
__global__ void c7_pack(const uint8_t* w, uint8_t* data, unsigned* masks, unsigned* ballots, int tiles, C7Plan plan) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x, id = tid >> 5, lane = tid & 31;
  if (id >= tiles) return;
  C7Tile tile(plan, id);
  int k = 64 * plan.ns;
  const uint8_t* src = w + (tile.row * 8 + (lane >> 2)) * k + 64 * tile.span + 8 * (lane & 3);
  uint8_t* p = data + tile.offset;
  uint32_t a[8], mask = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) a_split(*(const uint2*)(src + 32 * j), a[2*j], a[2*j+1]);
  if constexpr (Stream) {
    c7_stream_pack(p, lane, tile.offset / 768, a, masks, ballots);
    return;
  } else if constexpr (N4) {
    if (plan.small()) c7_n4_pack<true>(p,lane,id,a,masks,ballots,src,tile.tail);
    else c7_n4_pack<false>(p,lane,id,a,masks,ballots,src,false);
    return;
  } else if constexpr (Quads) {
    if (plan.small()) c7_quad_pack<true>(p,lane,id,a,masks,ballots,src,tile.tail);
    else c7_quad_pack<false>(p,lane,id,a,masks,ballots,src,false);
    return;
  }
  if (!Triple && tile.tail) {
    uint4 v;
    a_split(*(const uint2*)(src + 128), v.x, v.y);
    a_split(*(const uint2*)(src + 160), v.z, v.w);
    ((uint4*)(p + (Warp ? 928 : 960)))[lane] = v;
  }
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    unsigned b = 0;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
      unsigned q = (a[j] >> (8 * l)) & 255u, v = q & 127u;
      constexpr unsigned center = Triple ? 64 : 58;
      mask |= unsigned(v < center || v >= center+64) << (j + 8 * l);
      b |= ((q & 128u) | ((v - center) & 63u)) << (8 * l);
    }
    a[j] = b;
  }
  const unsigned f = ~0u;
  int count = __popc(mask);
  unsigned d = 0;
  if (Triple && tile.tail) {
    uint32_t y[4], b[8], mh=0;
    a_split(*(const uint2*)(src + 128), y[0], y[1]);
    a_split(*(const uint2*)(src + 160), y[2], y[3]);
#pragma unroll
    for(int j=0;j<8;++j) {
      unsigned v=(y[j/2]>>(16*(j&1))) & 65535u;
      b[j] = v & 0xbfbfu;
      mh |= ((~v>>6)&1u)<<j;
      mh |= ((~v>>14)&1u)<<(j+8);
    }
#pragma unroll
    for(int j=0;j<7;++j) b[j] |= (j==6 ? b[7]>>1 : b[7]<<(6-j)) & 0x4040u;
    const bool large = (count + __popc(mh)) > 3;
    const unsigned votes = __ballot_sync(f,large);
    if (!lane) ballots[id]=votes;
    if (large) {
      masks[tid]=mask;
      d=mh;
    } else if (!(mask|mh)) d=0xa000;
    else {
      uint64_t u=mask|((uint64_t)mh<<32);
      unsigned p[3];
#pragma unroll
      for(int t=0;t<3;++t) {
        p[t]=__ffsll((long long)u)-1;
        if (u&(u-1)) u&=u-1;
      }
      const unsigned x0=p[0]>>4, x1=p[1]>>4, x2=p[2]>>4;
      const unsigned cls=x0 ? (x0==2 ? 9 : x1==2 ? 8 : 5+x2)
                            : (x1==2 ? 5 : x1==1 ? 2+x2 : x2);
      d=(cls<<12)|(p[0]&15)|((p[1]&15)<<4)|((p[2]&15)<<8);
    }
    ((uint4*)(p+896))[lane]=make_uint4(b[0]|(b[1]<<16), b[2]|(b[3]<<16), b[4]|(b[5]<<16), b[6]|(d<<16));
  } else if constexpr (Warp) {
    int end = count;
#pragma unroll
    for (int step = 1; step < 32; step *= 2) {
      const int v = __shfl_up_sync(f, end, step);
      if (lane >= step) end += v;
    }
    const bool spill = __any_sync(f, end > 32 || count > 7);
    if (!lane) ballots[id] = spill ? f : 0u;
    if (spill) masks[tid] = mask;
    else {
      uint8_t* pos = p + 896;
      pos[lane] = 0;
      __syncwarp();
      for (int j = 0; j < count; ++j) {
        pos[end - count + j] = (uint8_t)(__ffs(mask) - 1);
        mask &= mask - 1;
      }
      __syncwarp();
      d = ((end & 7u) << 5) | pos[lane];
    }
  } else {
    const unsigned vote = __ballot_sync(f, count > 3);
    if (!lane) ballots[id] = vote;
    if (count > 3) masks[tid] = mask;
    else if (mask) {
      d = 0x8000;
      for (int j = 0; j < 3; ++j) {
        d |= (__ffs(mask) - 1) << (5 * j);
        if (mask & (mask - 1)) mask &= mask - 1;
      }
    }
  }
#pragma unroll
  for (int j = 0; j < 7; ++j) a[j] |= (j == 6 ? a[7] >> 1 : a[7] << (6 - j)) & C7_BIT;
  ((uint4*)p)[lane] = make_uint4(a[0],a[1],a[2],a[3]);
  ((uint2*)(p + 512))[lane] = make_uint2(a[4],a[5]);
  ((uint32_t*)(p + 768))[lane] = a[6];
  if (Triple && tile.tail) return;
  if constexpr (Warp) p[896 + lane] = (uint8_t)d;
  else ((uint16_t*)(p + 896))[lane] = (uint16_t)d;
}
// Load-time stable prefix in warp order. Only the tiny per-tile ballot array
// is scanned. Never assign spill addresses in nondeterministic atomic order.
__global__ void c7_prefix(const unsigned* ballots, unsigned* prefix, int tiles, unsigned* total, bool paired, bool quads, bool n4 = false, bool stream = false) {
  using Scan = cub::BlockScan<unsigned,256>;
  __shared__ typename Scan::TempStorage storage;
  unsigned n = 0;
  for (int base = 0; base < tiles; base += 256) {
    int i = base + threadIdx.x;
    unsigned off, count;
    Scan(storage).ExclusiveSum(i < tiles ? (stream ? ballots[i] : __popc(ballots[i])) : 0u, off, count);
    if (i < tiles) prefix[i] = n + off;
    n += count;
    __syncthreads();
  }
  if (!threadIdx.x) {
    const int stride = (paired ? 4 : 2) * (n4 ? 2 : 1);
    *total = stream ? tiles + n + 32 : quads ? tiles + stride*n + (n4 && paired ? 8 : 4) : paired ? 2*n : n;
  }
}
template<bool Warp, bool Triple, bool Quads, bool N4 = false, bool Stream = false>
__global__ void c7_spills(uint8_t* data, const unsigned* masks, const unsigned* ballots,
                          const unsigned* prefix, unsigned* out, int tiles, C7Plan plan) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x, id = tid >> 5, lane = tid & 31;
  if (id >= tiles) return;
  unsigned vote = ballots[id], bit = 1u << lane;
  if constexpr (Stream) {
    // The prefix scan, counts and header order are all physical.
    const unsigned off = tiles + prefix[id];
    if (!lane && id < C7_CAP<Warp>) out[id] = off - id;
    if (id == tiles - 1 && off + vote + lane < C7_CAP<Warp>) out[off + vote + lane] = 0;
    for (unsigned j = lane; j < vote; j += 32) {
      if (off + j < C7_CAP<Warp>) out[off + j] = __brev(masks[96*id + j]);
    }
    return;
  } else if constexpr (Quads) {
    // Index the spill stream relative to each tile's header. A row view
    // advances header and data pointers, without rewriting any offsets.
    int stride = (plan.small() ? 4 : 2) * (N4 ? 2 : 1);
    int reserved = 0;
    if constexpr (N4) {
      C7Tile tile(plan, id);
      reserved = tile.tail ? 48 : 32;
      unsigned* dst = (unsigned*)(data + tile.offset + (tile.tail ? 1152 : 768));
      const unsigned* src = masks + id * c7_words<N4>(plan.small());
      // Reverse the extension once here. Both fast-path words and
      // spill words must use the same bit order.
      for (int j = lane; j < reserved; j += 32) dst[j] = __brev(src[j]);
    }
    unsigned off = tiles + stride*prefix[id];
    if (!lane && id < C7_CAP<Warp>) out[id] = off - id;
    if (id == tiles-1 && lane < (N4 && plan.small() ? 8 : 4)) {
      unsigned last = off + stride*__popc(vote) + lane;
      if (last < C7_CAP<Warp>) out[last] = 0;
    }
    if (!(vote & bit)) return;
    unsigned j = off + stride*lane;
    if (j + stride <= C7_CAP<Warp>) {
      unsigned base = c7_words<N4>(plan.small())*id + reserved + stride*lane;
      for (int i = 0; i < stride; ++i) out[j+i] = N4 ? __brev(masks[base+i]) : masks[base+i];
    }
    return;
  }
  if (!(vote & bit)) return;
  unsigned i = prefix[id] + __popc(vote & (bit - 1));
  if (i >= C7_CAP<Warp>) return;  // Host keeps the original matrix on overflow.
  C7Tile tile(plan, id);
  uint8_t* pos = data + tile.offset + 896;
  if (Triple && plan.small()) {
    if (i >= 16384) return;
    out[2*i] = masks[tid];
    if (tile.tail) {
      // The packing pass left the upper 16 mask bits in the tag slot.
      uint16_t* tag = (uint16_t*)(pos + 16*lane + 14);
      out[2*i+1] = *tag;
      *tag = 0xc000u | i;
    } else {
      out[2*i+1] = 0;
      pos[lane] = (uint8_t)(((7 - (lane & 7)) << 5) | (((i-lane) >> (5 * (lane % 4))) & 31u));
    }
    return;
  }
  out[i] = masks[tid];
  if constexpr (Warp) {
    const unsigned group = i >> 5;
    pos[lane] = (uint8_t)(((7 - (lane & 7)) << 5) | ((group >> (5 * (lane % 3))) & 31u));
  } else ((uint16_t*)pos)[lane] = (uint16_t)(i + 1);
}
template<bool Check, bool Warp, bool Triple, bool Quads, bool N4 = false, bool Columns = false, bool Stream = false>
__global__ void c7_expand(const uint8_t* data, const unsigned* spill, const uint8_t* ref, uint8_t* dst,
                          int tiles, C7Plan plan, unsigned* status, int stride = 0) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x, id = tid >> 5, lane = tid & 31;
  if (id >= tiles || (Check && status[0] > (Triple && !Quads && plan.small() ? 32768u : C7_CAP<Warp>))) return;
  C7Tile tile(plan,id);
  const uint8_t* p = data + tile.offset;
  int at = (tile.row * 8 + (lane >> 2)) * (Columns ? stride : 64 * plan.ns) + 64 * tile.span + 8 * (lane & 3);
  uint32_t a[8];
  uint4 tail{};  // Only the 192-column formats produce a tail.
  if constexpr (Stream) c7_stream_load(p, lane, spill, tile.offset / 768, a);
  else if constexpr (Quads) {
    if (plan.small()) tail = c7_read<true,N4>(p,lane,spill,id,a,tile.tail);
    else c7_read<false,N4>(p,lane,spill,id,a);
  }
  else if (Triple && tile.tail) tail = c7_triple(p,lane,spill,a);
  else c7_decode<Warp,Triple>(c7_load<Warp>(p,lane),spill,plan.small(),a);
  auto emit = [&](int j, unsigned ev, unsigned od) {
    const uint2 v = make_uint2(__byte_perm(ev,od,0x5140), __byte_perm(ev,od,0x7362));
    if constexpr (Check) {
      auto r = *(const uint2*)(ref + at + j * 32);
      if (r.x != v.x || r.y != v.y) atomicExch(status+1,1u);
    } else *(uint2*)(dst + at + j * 32) = v;
  };
#pragma unroll
  for (int j = 0; j < 4; ++j) emit(j,a[2*j],a[2*j+1]);
  if (!Stream && tile.tail) {
    const uint4 v = Triple ? tail : ((const uint4*)(p + (Warp ? 928 : 960)))[lane];
    emit(4,v.x,v.y); emit(5,v.z,v.w);
  }
}

// Identical MX instruction and S-way left fold to fp8_gemv_mx. One warp
// still accumulates its own contiguous K subrange. Never move an odd span
// across a boundary. Grouped wo_a changes the activation row stride only.
template<int S, int MT, int U, bool Small, bool Warp, bool Triple, bool Quads, bool N4 = false, bool Interleave = false, bool Rows8 = false, bool Plain = false, bool Stream = false, bool Live = false, bool Neighbor = false>
__global__ __launch_bounds__(256) void c7_gemv(const uint8_t* __restrict__ aq, const uint8_t* __restrict__ as,
    const uint8_t* __restrict__ data, const unsigned* __restrict__ spill, const uint8_t* __restrict__ ws,
    void* __restrict__ y, int m, int n, C7Plan plan, int xs, int rpg, int b16, HcJob job) {
  pdl_trigger();
  static_assert(!Stream || (N4 && Interleave && !Small && U == 2));
  static_assert(!Plain || (Rows8 && N4 && Quads && Triple && Warp));
  if constexpr (!Plain) {
    if constexpr (!Neighbor) {
      if (hcj::run(job)) return;
    }
  } else if constexpr (Small) {
    // Only the two fixed down projections dispatch Plain + Small.
    // Don't force the wide loop to unroll.
    plan = C7Plan(S == 4 ? 768 : 1152, true, true, true);
    xs = plan.ns * 64;
  }
  static_assert(!Live || (Rows8 && Interleave && !Small && S == 8 && MT == 1 && U == 2));
  if constexpr (Live && Stream) {
    // The stream format is only valid for K = 5120. Keep that pitch
    // and the five iterations per slice out of the parameter loads.
    plan = C7Plan(5120, true, true, true);
    plan.stream_layout();
    xs = 5120;
  }
  int bx;
  if constexpr (Neighbor) {
    static_assert(S == 8 && Interleave && !Rows8 && !Small && !Plain && !Stream);
    // Same 8 K-slices per output. Consecutive CTAs consume adjacent
    // batches of activations at the same weight tile. No shared state.
    constexpr int rows = MT * 16;
    const int groups = (m + rows - 1) / rows;
    bx = blockIdx.x / groups;
    const int off = (blockIdx.x % groups) * rows;
    aq += off * xs;
    as += off * (xs / 32);
    y = (uint8_t*)y + off * n * (b16 ? 2 : 4);
    m = min(m - off, rows);
  } else {
    bx = blockIdx.x - (!Plain && job.kind ? job.ctas : 0);
  }
  const int lane = threadIdx.x & 31, g = lane >> 2, q = lane & 3, wid = threadIdx.x >> 5, slice = wid % S;
  const int n0 = (bx * (8/S) + wid / S) * 8;
  // n is a multiple of 32. c7_ok also guarantees a whole number of
  // 128-column pairs per wide slice. Short slices still need their tail.
  static_assert(!Rows8 || (MT == 1 && N4 && (Small || U == 2)));
  constexpr bool Whole = Rows8 && !Small;
  const int lo = Whole ? slice * (plan.ns / S) : slice * plan.ns / S;
  const int hi = Whole ? lo + plan.ns / S : (slice + 1) * plan.ns / S;
  const uint8_t* base = data + (n0 / 8) * plan.pitch;
  const uint16_t* sc = reinterpret_cast<const uint16_t*>(ws) + (n0 >> 5) * plan.ns;
  auto load = [&](uint4* v, unsigned* b, int first) {
#pragma unroll
    for (int j=0; j<U; ++j) {
      const int sp = first + j;
      if (Whole || (sp < hi && (Rows8 || n0 < n))) {
        b[j] = __ldg(sc + sp);
        if (j % 2 == 0) {
          if (Small && j == 2) {
            if constexpr (Triple) continue;
            v[j] = __ldcs((const uint4*)(base + lo * 512 - slice * (Warp ? 96 : 64) + (Warp ? 928 : 960)) + lane);
          } else {
            const int physical = Interleave ? ((sp-lo) >> 1) * 8 + slice : sp >> 1;
            const uint8_t* p = Small ?
                base + (Quads ? lo * 448
                              : lo * 512 - slice * (Warp ? 96 : 64) - (lo - 2*slice) * (Triple ? 32 : 0)) :
                base + physical * (Stream ? 768 : Quads ? 896 : Warp ? 928 : 960);
            unsigned a[8];
            if constexpr (Stream) {
              c7_stream_load(p, lane, spill, (n0/8) * plan.pairs + physical, a);
            } else if constexpr (Quads && Small) {
              uint4 tail = c7_read<true,N4,true>(p,lane,spill,(n0/8)*plan.pairs+slice,a,hi-lo == 3);
              if (hi-lo == 3) v[2] = tail;
            } else if constexpr (Triple && Small) {
              if (hi-lo == 3) v[2] = c7_triple(p,lane,spill,a);
              else c7_decode<Warp,true>(c7_load<Warp>(p,lane),spill,true,a);
            } else if constexpr (Quads) c7_read<false,N4,true>(p,lane,spill,(n0/8)*plan.pairs+(sp>>1),a);
            else c7_decode<Warp,Triple>(c7_load<Warp>(p,lane),spill,false,a);
            v[j] = make_uint4(a[0],a[1],a[2],a[3]);
            if (j+1<U) v[j+1] = make_uint4(a[4],a[5],a[6],a[7]);
          }
        }
      }
    }
  };
  uint4 v[U]; unsigned sb[U];
  load(v,sb,lo);
  pdl_wait();
  float acc[MT][4] = {};
  if (Rows8 || n0 < n) {
    const int grp = !Rows8 && rpg ? n0 / rpg : 0;
    const int offset = grp * plan.ns * 64;
    const uint8_t* ap[MT][2]; const uint16_t* asp[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) {
      const int r = g+16*t, rs = r+8*(q&1);
      ap[t][0] = aq + offset + (r < m ? r : 0) * xs + 8*q;
      ap[t][1] = aq + offset + (r+8 < m ? r+8 : 0) * xs + 8*q;
      asp[t] = (const uint16_t*)as + (offset + (rs < m ? rs : 0) * xs) / 64;
    }
    for (int first = lo; first < hi; first += U) {
      uint2 a[MT][U][2][2]; unsigned sa[MT][U];
#pragma unroll
      for (int j=0; j<U; ++j) {
        int sp = first + j;
        if (Whole || sp < hi) {
#pragma unroll
          for (int t=0; t<MT; ++t) {
            // At K = 5120 every slice starts on an even 64-column
            // span and the row stride is 160 scale bytes. The two
            // spans share a single word, with byte ID 2*j+c below.
            if constexpr (Live) sa[t][j] = __ldg(reinterpret_cast<const unsigned*>(asp[t]) + (first >> 1));
            else sa[t][j] = asp[t][sp];
#pragma unroll
            for (int c=0; c<2; ++c) {
#pragma unroll
              for (int h=0; h<(Live ? 1 : 2); ++h)
                a[t][j][c][h] = Live && g >= m ? make_uint2(0, 0)
                    : *reinterpret_cast<const uint2*>(ap[t][h] + 64 * sp + 32 * c);
            }
          }
        }
      }
      uint4 next[U]; unsigned nsb[U];
      if (!Small && first + U < hi) load(next,nsb,first+U);
#pragma unroll
      for (int j=0; j<U; ++j) {
        if (!Whole && first+j >= hi) break;
#pragma unroll
        for (int c=0; c<2; ++c) {
          unsigned b0 = c ? v[j].z : v[j].x, b1 = c ? v[j].w : v[j].y;
#pragma unroll
          for (int t=0; t<MT; ++t) {
            uint32_t a0,a1,a2,a3;
            a_split(a[t][j][c][0],a0,a2);
            // A1/A3 feed rows g+8. The warp still executes every
            // MMA, including lanes that supply weights for live rows.
            if constexpr (Live) { a1 = a3 = 0; }
            else a_split(a[t][j][c][1],a1,a3);
            mma_e4_bid(acc[t],a0,a1,a2,a3,b0,b1,sa[t][j],(uint16_t)(Live ? 2*j+c : c),sb[j],(uint16_t)c);
          }
        }
      }
      if (Small || first + U >= hi) break;
#pragma unroll
      for (int j=0; j<U; ++j) if (Whole || first+U+j < hi) { v[j]=next[j]; sb[j]=nsb[j]; }
    }
  }
  // Leave both MMA halves intact. For at most eight live rows only
  // the first two accumulators participate in the ordered slice sum.
  using Partial = typename std::conditional<Rows8, float2, float4>::type;
  __shared__ Partial red[MT][8][32];
#pragma unroll
  for (int t=0; t<MT; ++t) {
    if constexpr (Rows8) red[t][wid][lane]=make_float2(acc[t][0],acc[t][1]);
    else red[t][wid][lane]=make_float4(acc[t][0],acc[t][1],acc[t][2],acc[t][3]);
  }
  __syncthreads();
  if (slice || (!Rows8 && n0 >= n)) return;
#pragma unroll
  for (int t=0; t<MT; ++t) {
#pragma unroll
    for (int j=1; j<S; ++j) {
      const auto b=red[t][wid+j][lane];
      acc[t][0]+=b.x; acc[t][1]+=b.y;
      if constexpr (!Rows8) { acc[t][2]+=b.z; acc[t][3]+=b.w; }
    }
#pragma unroll
    for (int h=0; h<(Rows8 ? 1 : 2); ++h) {
      int r=g+16*t+8*h;
      if (r < m) {
        int at=(r*n+n0+2*q)/2;
        if (b16) ((__nv_bfloat162*)y)[at]=__floats2bfloat162_rn(acc[t][2*h],acc[t][2*h+1]);
        else ((float2*)y)[at]=make_float2(acc[t][2*h],acc[t][2*h+1]);
      }
    }
  }
}
inline bool c7_ok(int n,int k) {
  return n > 0 && n % 32 == 0 && k > 0 && k % 128 == 0 &&
         (long long)n*k <= 0x3fffffff && C7Plan(k).valid();
}
} // namespace

extern "C" int ds41_c7_bytes(int n,int k,int warp) {
  if (warp == 6) return k == 5120 && c7_ok(n,k) ? n*(k/4*3) : 0;
  if (warp < 0 || warp > 5 || (warp == 5 && k < 2048)) return 0;
  return c7_ok(n,k) ? (n/8)*C7Plan(k, warp != 0, warp >= 2, warp >= 3).pitch : 0;
}
template<bool Warp, bool Triple = false, bool Quads = false, bool N4 = false, bool Stream = false>
static int c7_pack_impl(const uint8_t* w, uint8_t* data, unsigned* scratch, unsigned* spill, unsigned* status,
                              int n, int k, cudaStream_t st, bool interleave = false) {
  if (!c7_ok(n,k)) return 1;
  C7Plan p(k, Warp, Triple, Quads);
  p.interleave = interleave;
  if constexpr (Stream) p.stream_layout();
  const int nt = (n/8)*p.pairs, grid = (nt+7)/8;
  unsigned* ballots = scratch + (Quads ? c7_words<N4>(p.small()) : 32) * nt;
  unsigned* prefix = ballots + nt;
  c7_pack<Warp,Triple,Quads,N4,Stream><<<grid,256,0,st>>>(w,data,scratch,ballots,nt,p);
  c7_prefix<<<1,256,0,st>>>(ballots,prefix,nt,status,Triple && p.small(),Quads,N4,Stream);
  c7_spills<Warp,Triple,Quads,N4,Stream><<<grid,256,0,st>>>(data,scratch,ballots,prefix,spill,nt,p);
  c7_expand<true,Warp,Triple,Quads,N4,false,Stream><<<grid,256,0,st>>>(data,spill,w,nullptr,nt,p,status);
  return (int)cudaGetLastError();
}
template<bool Warp, bool Triple = false, bool Quads = false, bool N4 = false, bool Stream = false>
static int c7_expand_impl(const uint8_t* data, const unsigned* spill, uint8_t* dst, int n,int k,cudaStream_t st, bool interleave = false) {
  if (!c7_ok(n,k)) return 1;
  C7Plan p(k, Warp, Triple, Quads);
  p.interleave = interleave;
  if constexpr (Stream) p.stream_layout();
  const int nt = (n/8)*p.pairs;
  c7_expand<false,Warp,Triple,Quads,N4,false,Stream><<<(nt+7)/8,256,0,st>>>(data,spill,nullptr,dst,nt,p,nullptr);
  return (int)cudaGetLastError();
}
template<bool Warp, bool Triple = false, bool Quads = false, bool N4 = false, bool Interleave = false, bool Stream = false>
static int c7_gemv_impl(const uint8_t* aq,const uint8_t* as,const uint8_t* data,const unsigned* spill,
                              const uint8_t* ws, void* y,int m,int n,int k,int xs,int rpg,int b16,const HcJob* jp,cudaStream_t st) {
  if (!c7_ok(n,k) || m < 1 || m > 32 || !aq || !as || rpg < 0 ||
      (rpg ? (rpg % 8 || n % rpg || (long long)n / rpg * k != xs) : xs != k)) return 1;
  HcJob job{};
  if (jp) job = *jp;
  job.ctas = hcj::ctas(job.kind,job.T);
  if (!hcj::valid(job)) return 1;
  C7Plan p(k, Warp, Triple, Quads);
  if constexpr (Stream) p.stream_layout();
#define C7_ROWS(S,MT,U,SMALL,EIGHT,PLAIN) pdl_launch((c7_gemv<S,MT,U,SMALL,Warp,Triple,Quads,N4,Interleave,EIGHT,PLAIN,Stream>), dim3(n / (8 * (8/S)) + job.ctas), dim3(256), 0, st, aq, as, data, spill, ws, y, m, n, p, xs, rpg, b16, job)
#define C7_LAUNCH(S,MT,U,SMALL) C7_ROWS(S,MT,U,SMALL,false,false)
  if constexpr (N4) {
    static const int rows8 = [] {
      const char* p = std::getenv("DS41_C7_ROWS");
      return p && (p[0] == '1' || p[0] == '2') && !p[1] ? p[0] - '0' : 0;
    }();
    if (rows8 && m <= 8 && !rpg && (job.kind || !job.ctas) && (k == 5120 || (!Interleave && (k == 768 || k == 1152)))) {
      static const bool logged = [] {
        std::fprintf(stderr, "[ds41-c7] live rows in short reductions\n");
        return true;
      }();
      (void)logged;
      if constexpr (Interleave) {
        // Only this K and alignment combination allows paired scales.
        // Retain the halfword path for a caller with a 2-byte offset.
        if (rows8 == 2 && !(reinterpret_cast<uintptr_t>(as) & 3)) {
          static const bool used = [] {
            std::fprintf(stderr, "[ds41-c7] compact short rows layout=%d\n", Stream ? 6 : 5);
            return true;
          }();
          (void)used;
#define C7_LIVE(PLAIN) pdl_launch((c7_gemv<8,1,2,false,Warp,Triple,Quads,N4,Interleave,true,PLAIN,Stream,true>), dim3(n / 8 + job.ctas), dim3(256), 0, st, aq, as, data, spill, ws, y, m, n, p, xs, rpg, b16, job)
          if (job.kind) C7_LIVE(false);
          else C7_LIVE(true);
#undef C7_LIVE
          return (int)cudaGetLastError();
        }
      }
      // Both paths use a single input group. A queued HC job must
      // retain its leading CTAs and the original programmatic barrier.
#define C7_SHORT_ROWS(S,U,SMALL) do { \
        if (job.kind) C7_ROWS(S,1,U,SMALL,true,false); \
        else C7_ROWS(S,1,U,SMALL,true,true); \
      } while (0)
      if constexpr (Interleave) C7_SHORT_ROWS(8,2,false);
      else if (k == 768) C7_SHORT_ROWS(4,3,true);
      else if (k == 1152) C7_SHORT_ROWS(8,3,true);
      else C7_SHORT_ROWS(8,2,false);
#undef C7_SHORT_ROWS
      return (int)cudaGetLastError();
    }
  }
  if constexpr (Interleave) {
    static_assert(N4);
    if (m > 16) C7_LAUNCH(8,2,2,false);
    else C7_LAUNCH(8,1,2,false);
  } else if (p.small()) {
    if (p.slices == 4) {
      if (m <= 16) C7_LAUNCH(4,1,3,true);
      else C7_LAUNCH(4,2,3,true);
    } else {
      if (m <= 16) C7_LAUNCH(8,1,3,true);
      else C7_LAUNCH(8,2,3,true);
    }
  } else if (m > 16) C7_LAUNCH(8,2,2,false);
  else if (N4 || k == 5120 || k == 6144) C7_LAUNCH(8,1,2,false);
  else C7_LAUNCH(8,1,4,false);
#undef C7_LAUNCH
#undef C7_ROWS
  return (int)cudaGetLastError();
}
extern "C" int ds41_c7_pack(const uint8_t* w, uint8_t* data, unsigned* scratch, unsigned* spill, unsigned* status,
                              int n, int k, int warp, cudaStream_t st) {
  if (warp == 6 && k == 5120) return c7_pack_impl<true,true,true,true,true>(w,data,scratch,spill,status,n,k,st);
  if (warp < 0 || warp > 5 || (warp == 5 && k < 2048)) return 1;
  if (warp == 5) return c7_pack_impl<true,true,true,true>(w,data,scratch,spill,status,n,k,st,true);
  if (warp == 4) return c7_pack_impl<true,true,true,true>(w,data,scratch,spill,status,n,k,st);
  if (warp == 3) return c7_pack_impl<true,true,true>(w,data,scratch,spill,status,n,k,st);
  if (warp >= 2) return c7_pack_impl<true,true>(w,data,scratch,spill,status,n,k,st);
  if (warp) return c7_pack_impl<true>(w,data,scratch,spill,status,n,k,st);
  return c7_pack_impl<false>(w,data,scratch,spill,status,n,k,st);
}
extern "C" int ds41_c7_expand_columns(const uint8_t* data, const unsigned* spill, uint8_t* dst, int n, int k,
                                       int layout, int start, int stride, cudaStream_t st) {
  if (!data || !spill || !dst || k < 2048 || !c7_ok(n,k) || (layout != 4 && layout != 5 && !(layout == 6 && k == 5120)) ||
      start < 0 || start % 128 || stride < k || stride % 128 || start > stride - k ||
      (long long)n * stride > 0x7fffffff) return int(cudaErrorInvalidValue);
  C7Plan p(k, true, true, true);
  p.interleave = layout == 5;
  const int nt = (n/8)*p.pairs;
  if (layout == 6) {
    p.stream_layout();
    c7_expand<false,true,true,true,true,true,true><<<(nt+7)/8,256,0,st>>>(data,spill,nullptr,dst+start,nt,p,nullptr,stride);
  } else c7_expand<false,true,true,true,true,true><<<(nt+7)/8,256,0,st>>>(data,spill,nullptr,dst+start,nt,p,nullptr,stride);
  return int(cudaGetLastError());
}
extern "C" int ds41_c7_expand(const uint8_t* data, const unsigned* spill, uint8_t* dst, int n,int k,int warp, cudaStream_t st) {
  if (warp == 6 && k == 5120) return c7_expand_impl<true,true,true,true,true>(data,spill,dst,n,k,st);
  if (warp < 0 || warp > 5 || (warp == 5 && k < 2048)) return 1;
  if (warp == 5) return c7_expand_impl<true,true,true,true>(data,spill,dst,n,k,st,true);
  if (warp == 4) return c7_expand_impl<true,true,true,true>(data,spill,dst,n,k,st);
  if (warp == 3) return c7_expand_impl<true,true,true>(data,spill,dst,n,k,st);
  if (warp >= 2) return c7_expand_impl<true,true>(data,spill,dst,n,k,st);
  if (warp) return c7_expand_impl<true>(data,spill,dst,n,k,st);
  return c7_expand_impl<false>(data,spill,dst,n,k,st);
}
extern "C" int ds41_c7_gemv(const uint8_t* aq,const uint8_t* as,const uint8_t* data,const unsigned* spill,
                              const uint8_t* ws, void* y,int m,int n,int k,int xs,int rpg,int b16,const HcJob* jp,int warp,int neighbor,cudaStream_t st) {
  if (neighbor) {
    if (warp != 5 || m < 17 || m > 64 || rpg || jp || !c7_ok(n,k) || xs != k ||
        !aq || !as || !data || !ws || !y || (b16 != 0 && b16 != 1) ||
        !((k == 5120 && (n == 896 || (n == 608 && m > 32))) ||
           (n == 5120 && m > 32 && (k == 2048 || k == 3072 || k == 4096)))) return 1;
    C7Plan p(k,true,true,true);
    // 3 groups for 33..48. At 49+ rows share two 32-row tiles on
    // output projections. The narrower projection keeps 16-row tiles.
    auto run = [&](auto mt) {
      constexpr int width = decltype(mt)::value;
      constexpr int tile = 16 * width;
      HcJob none{};
      return (int)pdl_launch((c7_gemv<8,width,2,false,true,true,true,true,true,false,false,false,false,true>),
                             dim3((n/8)*((m+tile-1)/tile)),dim3(256),0,st,
                             aq,as,data,spill,ws,y,m,n,p,xs,0,b16,none);
    };
    if (m <= 48 || k == 5120) return run(std::integral_constant<int,1>{});
    return run(std::integral_constant<int,2>{});
  }
  if (warp == 6 && k == 5120) return c7_gemv_impl<true,true,true,true,true,true>(aq,as,data,spill,ws,y,m,n,k,xs,rpg,b16,jp,st);
  if (warp < 0 || warp > 5 || (warp == 5 && k < 2048)) return 1;
  if (warp == 5) return c7_gemv_impl<true,true,true,true,true>(aq,as,data,spill,ws,y,m,n,k,xs,rpg,b16,jp,st);
  if (warp == 4) return c7_gemv_impl<true,true,true,true>(aq,as,data,spill,ws,y,m,n,k,xs,rpg,b16,jp,st);
  if (warp == 3) return c7_gemv_impl<true,true,true>(aq,as,data,spill,ws,y,m,n,k,xs,rpg,b16,jp,st);
  if (warp >= 2) return c7_gemv_impl<true,true>(aq,as,data,spill,ws,y,m,n,k,xs,rpg,b16,jp,st);
  if (warp) return c7_gemv_impl<true>(aq,as,data,spill,ws,y,m,n,k,xs,rpg,b16,jp,st);
  return c7_gemv_impl<false>(aq,as,data,spill,ws,y,m,n,k,xs,rpg,b16,jp,st);
}
