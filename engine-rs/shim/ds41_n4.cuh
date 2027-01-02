// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Included inside the DS41 MX anonymous namespace, after c7_before.
// Layout 4. Four FP8 bytes retain all signs and four low magnitude bits.
// Recenter mod 128 by 4 so the other twelve bits are concentrated around
// a small set of symbols. A four-bit prefix encodes the extra length:
//   0..7   ranks   0..7       no extension
//   8..13  ranks   8..103     one nibble
//   14     ranks 104..359     two nibbles
//   15     literal high parts three nibbles
// The table is a compression hint only. An unseen tuple is always exact.
struct C7NibbleTable {
  unsigned words[8192];
  unsigned short primary[4096];
  constexpr C7NibbleTable() : words{}, primary{} {
    const unsigned short frequent[360] = {
      3510, 3509, 2998, 3446, 3502, 2934, 2990, 2997, 3438, 3445, 3501, 2926, 2933, 2989, 3437, 2486,
      3382, 3508, 3494, 2925, 2422, 2478, 2870, 2982, 2996, 3374, 3430, 3444, 3493, 3500, 2485, 3381,
      3511, 3574, 4022, 3518, 2421, 2477, 2869, 2981, 3373, 3429, 2414, 2862, 2918, 2932, 2988, 3436,
      3062, 3503, 3566, 3958, 4014, 2999, 3006, 3447, 3454, 3517, 3573, 4021, 1974, 3318, 3507, 3486,
      2413, 2861, 2917, 2924, 2935, 2942, 2991, 3005, 3054, 3061, 3439, 3453, 3565, 3950, 3957, 4013,
      2358, 2470, 2484, 3366, 3380, 3492, 1910, 1966, 1973, 2806, 2974, 2995, 3310, 3317, 3422, 3443,
      3485, 3499, 2927, 2941, 3053, 3949, 2350, 2357, 2406, 2420, 2469, 2476, 2854, 2868, 2980, 3365,
      3372, 3428, 1909, 2805, 2910, 2973, 2987, 3421, 3435, 1902, 1965, 2798, 2931, 3309, 3558, 4006,
      2487, 2494, 2550, 3383, 3390, 3495, 3516, 3572, 3894, 4020, 2349, 2405, 2412, 2853, 2860, 2916,
      1462, 3254, 3478, 3506, 2909, 1901, 2797, 2923, 3519, 3575, 3582, 4023, 4030, 4086, 2423, 2430,
      2479, 2493, 2542, 2549, 2871, 2878, 2983, 3004, 3046, 3060, 3375, 3389, 3431, 3452, 3557, 3564,
      3886, 3893, 3942, 3956, 4005, 4012, 1846, 1958, 1972, 2294, 3302, 3316, 3484, 3491, 2462, 2483,
      3358, 3379, 1398, 1454, 1461, 2742, 2966, 2994, 3246, 3253, 3414, 3442, 3477, 3498, 2919, 2415,
      2429, 2541, 2863, 2877, 2940, 3045, 3052, 3885, 3941, 3948, 3007, 3063, 3070, 3455, 3567, 3581,
      3959, 3966, 4015, 4029, 4078, 4085, 2342, 2356, 2468, 3364, 1838, 1845, 1894, 1908, 1957, 1964,
      2286, 2293, 2398, 2419, 2461, 2475, 2790, 2804, 2846, 2867, 2972, 2979, 3301, 3308, 3357, 3371,
      3420, 3427, 1390, 1397, 1453, 2734, 2741, 2902, 2930, 2986, 3245, 3434, 2965, 3413, 1975, 1982,
      2038, 3319, 3326, 3487, 3515, 3550, 3571, 3830, 3998, 4019, 2341, 2348, 2404, 2852, 1837, 1893,
      1900, 2285, 2411, 2789, 2796, 2859, 2908, 2915, 2397, 2845, 2943, 3069, 3965, 4077, 3055, 3951,
      950, 3190, 3470, 3505, 1389, 2733, 2901, 2922, 2359, 2366, 2471, 2492, 2534, 2548, 3367, 3388,
      3556, 3878, 3892, 4004, 1911, 1918, 1967, 1981, 2030, 2037, 2807, 2814, 2975, 3003, 3038, 3059,
      3311, 3325, 3423, 3451, 3549, 3563, 3822, 3829, 3934, 3955, 3997, 4011, 1782, 1950, 1971, 3294,
      3315, 3483, 1334, 1446, 1460, 2230, 2454, 2482,
    };
    for (unsigned i = 0; i < 360 + 4096; ++i) {
      unsigned h = i < 360 ? frequent[i] : i - 360;
      if (i < 360) primary[h] = i + 1;
      // 16 - prefix followed by the extension, MSB first. Each length
      // lands in a disjoint range: 9..16, 48..143, 512..767, 4096..8191.
      const unsigned sym = i < 8 ? i : i < 104 ? 8 + ((i-8) >> 4) : i < 360 ? 14 : 15;
      const unsigned length = 4*((sym >= 8) + (sym >= 14) + (sym == 15));
      const unsigned digit = i < 8 ? 0 : i < 104 ? (i-8)&15 : i < 360 ? i-104 : i-360;
      unsigned off = 16 - sym;
      for (unsigned k = 0; k < length; ++k) off = (off << 1) | ((digit >> k) & 1u);
      for (unsigned j = 0; j < 4; ++j)
        words[off] |= ((((h >> (3*j)) & 7u) << 4) + 4u) << (8*j);
    }
  }
};
__device__ const C7NibbleTable c7_n4_table{};

template<bool Small>
__device__ __forceinline__ void c7_n4_pack(uint8_t* p, unsigned lane, unsigned id,
    const unsigned (&input)[8], unsigned* masks, unsigned* ballots, const uint8_t* src, bool tail) {
  constexpr int groups = Small ? 12 : 8;
  constexpr int words = groups * 12;  // 32 lanes, up to 12 bits per group
  unsigned a[12] = {}, part[6] = {}, sign = 0, idx = 0, sign2 = 0, idx2 = 0;
  unsigned ext[groups], len[groups] = {}, count = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j) a[j] = input[j];
  if (Small && tail) {
    a_split(*(const uint2*)(src + 128), a[8], a[9]);
    a_split(*(const uint2*)(src + 160), a[10], a[11]);
  }
#pragma unroll
  for (int j = 0; j < groups; ++j) {
    if (j >= 8 && !tail) continue;
    unsigned high = 0;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      unsigned v = ((a[j] >> (8*t)) - 4u) & 127u;
      high |= (v >> 4) << (t*3);
      if (j < 8) part[j&3] |= (v & 15) << (t*8 + (j>>2)*4);
      else {
        part[4+(j&1)] |= (v & 15) << (t*8 + ((j-8)>>1)*4);
        sign2 |= ((a[j] >> (t*8+7)) & 1u) << (t*4+j-8);
      }
    }
    // Zero in the reverse table deliberately underflows into the literal class.
    unsigned rank = c7_n4_table.primary[high] - 1u;
    unsigned sym = rank < 8 ? rank : rank < 104 ? 8 + ((rank-8)>>4) : rank < 360 ? 14 : 15;
    if (j < 8) {
      sign |= (a[j] & 0x80808080u) >> (7-j);
      idx |= sym << (4*j);
    } else idx2 |= sym << (4*(j-8));
    ext[j] = rank < 8 ? 0 : rank < 104 ? (rank-8)&15 : rank < 360 ? rank-104 : high;
    len[j] = (sym >= 8) + (sym >= 14) + (sym == 15);
    count += len[j];
  }
  ((uint4*)p)[lane] = make_uint4(part[0], part[1], part[2], part[3]);
  ((unsigned*)(p + 512))[lane] = sign;
  ((unsigned*)(p + 640))[lane] = idx;
  if (Small && tail) {
    ((uint2*)(p + 768))[lane] = make_uint2(part[4], part[5]);
    ((unsigned*)(p + 1024))[lane] = idx2 | (sign2 << 16);
  }
  // The prefix sum assigns disjoint bit ranges. Neighboring lanes may
  // touch the same word. Zero the full area (including padding) first.
  unsigned* dst = masks + id * words;
  for (int i = lane; i < words; i += 32) dst[i] = 0;
  unsigned pos = c7_before(count, lane);
  __syncwarp();
#pragma unroll
  for (int j = 0; j < groups; ++j) {
    if (!len[j]) continue;
    const unsigned shift = (pos & 7)*4, t = pos >> 3;
    atomicOr(dst + t, ext[j] << shift);
    if ((pos & 7) + len[j] > 8) atomicOr(dst + t + 1, ext[j] >> (32-shift));
    pos += len[j];
  }
  // The last lane assigns only overflow to the variable-size stream.
  // Per tile 128 or 192 bytes are already reserved after the main planes.
  if (lane == 31) {
    const unsigned cap = Small && tail ? 384 : 256;  // nibbles
    const unsigned extra = pos > cap ? pos - cap : 0;
    ballots[id] = (1u << (Small ? ((extra+63)>>6) : ((extra+31)>>5))) - 1u;
  }
}

// Each four-bit field gets as many set bits as extension nibbles.
// 1xxx, 111x and 1111 are the three independent thresholds.
__device__ __forceinline__ unsigned c7_n4_mask(unsigned idx) {
  unsigned b = idx & 0x88888888u, c = b & (idx<<1) & (idx<<2), d = c & (idx<<3);
  return b | (c >> 1) | (d >> 2);
}

// Pack four group totals per half-warp, one byte per group. Even the
// longest tail consumes at most 4 * 12 * 3 = 144 nibbles per group,
// so addition cannot carry into the next group. A second packed prefix
// of the four individual counts finishes the lane offset.
__device__ __forceinline__ unsigned c7_n4_before(unsigned count, unsigned lane) {
  constexpr unsigned all = 0xffffffffu, ones = 0x01010101u;
  const unsigned group = (lane >> 2) & 3u;
  const unsigned packed = count << (group * 8);
  const unsigned left = __reduce_add_sync(all, lane < 16 ? packed : 0u);
  const unsigned right = __reduce_add_sync(all, lane >= 16 ? packed : 0u);
  const unsigned mask = ((1u << (group * 8)) - 1u) & ones;
  const unsigned outer = __dp4a(left, lane < 16 ? mask : ones,
                                __dp4a(right, lane < 16 ? 0u : mask, 0u));
  const unsigned shift = (lane & 3u) * 8;
  unsigned lanes = count << shift;
  lanes += __shfl_xor_sync(all, lanes, 1);
  lanes += __shfl_xor_sync(all, lanes, 2);
  return __dp4a(lanes, ((1u << shift) - 1u) & ones, outer);
}

// Extension lengths in bits, four bits per symbol (0, 4, 8 or 12).
__device__ __forceinline__ unsigned c7_n4_lengths(unsigned h) {
  const unsigned b = h & 0x88888888u, c = b & (h << 1) & (h << 2), d = c & (h << 3);
  return c | (((b ^ c) | d) >> 1);
}

template<bool Small, bool Direct = false>
__device__ __forceinline__ uint4 c7_n4_load(const uint8_t* p, unsigned lane, const unsigned* spill,
                                             unsigned id, unsigned (&a)[8], bool tail = false) {
  const unsigned* h = spill + id;
  // Fetch all three main planes and the common extensions in one
  // pass over a contiguous tile. Usually no access to spill is needed.
  const unsigned quota = Small && tail ? 48 : 32;
  const unsigned* ext = (const unsigned*)(p + (Small && tail ? 1152 : 768));
  unsigned first = __ldcs(ext + lane);
  unsigned second = Small && tail && lane < 16 ? __ldcs(ext + 32 + lane) : 0;
  unsigned idx = __ldcs((const unsigned*)(p + 640) + lane);
  uint4 v = __ldcs((const uint4*)p + lane);
  unsigned sign = __ldcs((const unsigned*)(p + 512) + lane);
  unsigned part[6] = {v.x, v.y, v.z, v.w, 0, 0}, idx2 = 0, sign2 = 0;
  if (Small && tail) {
    uint2 hi = __ldcs((const uint2*)(p + 768) + lane);
    part[4] = hi.x;
    part[5] = hi.y;
    unsigned aux = __ldcs((const unsigned*)(p + 1024) + lane);
    idx2 = aux & 65535u;
    sign2 = __byte_perm(aux, 0, 0x3322);
    sign2 = (sign2 & 0x000f000fu) | ((sign2 >> 4) & 0x0f000f00u);
  }
  unsigned mask = c7_n4_mask(idx), mask2 = c7_n4_mask(idx2);
  const unsigned count = __popc(mask) + __popc(mask2);
  const unsigned pos = Direct ? c7_n4_before(count, lane) : c7_before(count, lane);
  const unsigned wlen = Direct ? c7_n4_lengths(idx) : 0, wlen2 = Direct ? c7_n4_lengths(idx2) : 0;
  const unsigned word = pos >> 3, shift = (pos & 7)*4;
  const bool over = __reduce_add_sync(0xffffffffu, count) > quota*8;
  const unsigned* rest = over ? h + __ldg(h) : h;
  // All lanes execute the same shuffles, even for empty suffixes. At
  // the very end an empty lane can fetch guard words (4 or 8 allocated).
  auto get = [&](unsigned i) {
    unsigned x = __shfl_sync(0xffffffffu, first, i & 31);
    if (Small && tail) {
      unsigned y = __shfl_sync(0xffffffffu, second, i & 31);
      if (i >= 32) x = y;
    }
    if (over && i >= quota) x = __ldg(rest + (i - quota));
    return x;
  };
  unsigned s0 = get(word), s1 = get(word+1), s2 = get(word+2), s3 = get(word+3);
  unsigned l = __funnelshift_l(s1, s0, shift), u = __funnelshift_l(s2, s1, shift);
  unsigned t = __funnelshift_l(s3, s2, shift), f = 0, o = 0, z[4] = {};
  if (Small && tail) {
    unsigned s4 = get(word+4), s5 = get(word+5);
    f = __funnelshift_l(s4, s3, shift);
    o = __funnelshift_l(s5, s4, shift);
  }
  // Two adjacent symbols consume at most 24 bits of one 32-bit window.
  constexpr int step = Direct ? 2 : 1;
#pragma unroll
  for (int g = 0; g < (Small ? 12 : 8); g += step) {
    if (g >= 8 && !tail) continue;
    const unsigned bit = g < 8 ? __popc(mask & ((1u << (4*g))-1))*4
                                : (__popc(mask) + __popc(mask2 & ((1u << (4*(g-8)))-1)))*4;
    // Each group advances by at most 12 bits. The 3rd and 6th still
    // start in the first and second word respectively, or earlier.
    // The ninth can cross 96, so only short tail groups need f and o.
    const unsigned r0 = __funnelshift_l(u, l, bit);
    const unsigned r1 = __funnelshift_l(t, u, bit);
    const unsigned r2 = g < 8 ? t << (bit & 31) : __funnelshift_l(f, t, bit);
    unsigned r = g <= 2 || bit < 32 ? r0
                     : g <= 5 || bit < 64 ? r1
                     : g < 8 || bit < 96 ? r2
                     : bit < 128 ? __funnelshift_l(o, f, bit) : o << (bit & 31);
#pragma unroll
    for (int j = g; j < g + step; ++j) {
      const unsigned s = j < 8 ? (idx >> (4*j)) & 15u : (idx2 >> (4*(j-8))) & 15u;
      const unsigned len = Direct ? ((j < 8 ? wlen : wlen2) >> (4*(j&7))) & 15u
                                  : __popc(((j < 8 ? mask : mask2) >> (4*(j&7))) & 15u) * 4;
      const unsigned addr = __funnelshift_l(r, 16 - s, len);
      const unsigned hi = __ldg(c7_n4_table.words + addr);
      const unsigned low = (j < 8 ? part[j&3] >> ((j>>2)*4)
                                  : part[4+(j&1)] >> (((j-8)>>1)*4)) & 0x0f0f0f0fu;
      const unsigned x = ((hi + low) & 0x7f7f7f7fu) | (((j < 8 ? sign : sign2) << (7-(j&7))) & 0x80808080u);
      if (j < 8) a[j] = x;
      else z[j-8] = x;
      if constexpr (Direct) r <<= len;
    }
  }
  return make_uint4(z[0], z[1], z[2], z[3]);
}
