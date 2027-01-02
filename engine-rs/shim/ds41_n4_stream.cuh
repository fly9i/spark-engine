// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Included after ds41_n4.cuh. Layout 6, 5120-wide interleaved tiles.
// The fixed planes occupy exactly 768 bytes (six bits per FP8 value).
// Prefixes 0..5, 6..11, 12..13, 14 and 15 consume 0/3/6/9/12 extra
// bits for a group of four bytes. Prefix 15 carries the tuple literally.
// Allocate suffix words by physical tile, without fixed padding per tile.
// A header is the distance from itself to its first suffix word. The last
// 32 zero guard words cover a full warp read even on an empty final tile.
struct C7StreamTable {
  unsigned words[8192];
  unsigned short primary[4096];
  unsigned char code[128];

  __host__ __device__ static constexpr unsigned prefix(unsigned rank) {
    return rank < 6 ? rank : rank < 54 ? 6 + ((rank-6) >> 3) :
           rank < 182 ? 12 + ((rank-54) >> 6) : rank < 694 ? 14 : 15;
  }
  __host__ __device__ static constexpr unsigned digit(unsigned rank, unsigned high) {
    return rank < 6 ? 0 : rank < 54 ? (rank-6) & 7u :
           rank < 182 ? (rank-54) & 63u : rank < 694 ? rank-182 : high;
  }
  __host__ __device__ static constexpr unsigned length(unsigned sym) {
    return 3 * ((sym >= 6) + (sym >= 12) + (sym >= 14) + (sym == 15));
  }
  constexpr C7StreamTable() : words{}, primary{}, code{} {
    // Class 5 joins [88,95] and [112,119]. Bit 7 on its base enables
    // setting bit 4 after adding the low nibble. Class 7 wraps at 128.
    const unsigned base[8] = {8, 24, 40, 56, 72, 216, 96, 120};
    for (unsigned i = 0; i < 128; ++i) {
      const unsigned h = base[i >> 4];
      code[((h + (i & 15u)) | ((h >> 3) & 16u)) & 127u] = i;
    }
    const unsigned short frequent[694] = {
      3510, 2998, 3446, 3502, 3509, 2990, 2997, 3438, 3445, 2934, 3501, 2486, 3382, 3494, 3508, 2926,
      2933, 2989, 3437, 2422, 2478, 2485, 2870, 2982, 2996, 3374, 3381, 3430, 3444, 3493, 3500, 2925,
      2414, 2421, 2477, 2862, 2869, 2918, 2932, 2981, 2988, 3373, 3429, 3436, 1974, 3318, 3486, 3507,
      2358, 2470, 2484, 3366, 3380, 3492, 2413, 2861, 2917, 2924, 1910, 1966, 1973, 2806, 2974, 2995,
      3310, 3317, 3422, 3443, 3485, 3499, 2350, 2357, 2406, 2420, 2469, 2476, 2854, 2868, 2980, 3365,
      3372, 3428, 3511, 3518, 3574, 4022, 1902, 1909, 1965, 2798, 2805, 2910, 2931, 2973, 2987, 3309,
      3421, 3435, 1462, 3254, 3478, 3506, 2349, 2916, 2405, 2412, 2853, 2860, 1846, 1958, 1972, 2294,
      2462, 2483, 3302, 3316, 3358, 3379, 3484, 3491, 2999, 3006, 3062, 3447, 3454, 3503, 3517, 3566,
      3573, 3958, 4014, 4021, 2342, 2356, 2468, 3364, 1901, 2797, 2909, 2923, 1398, 1454, 1461, 2742,
      2966, 2994, 3246, 3253, 3414, 3442, 3477, 3498, 1838, 1845, 1894, 1908, 1957, 1964, 2286, 2293,
      2398, 2419, 2461, 2475, 2790, 2804, 2846, 2867, 2972, 2979, 3301, 3308, 3357, 3371, 3420, 3427,
      2935, 2942, 2991, 3005, 3054, 3061, 3439, 3453, 3565, 3950, 3957, 4013, 2341, 2348, 2404, 2852,
      2550, 3495, 3516, 3894, 2487, 2494, 3383, 3390, 3558, 3572, 4006, 4020, 1390, 1397, 1453, 2734,
      2741, 2902, 2930, 2965, 2986, 3245, 3413, 3434, 950, 3190, 3470, 3505, 2927, 2941, 3053, 3949,
      1837, 1893, 1900, 2285, 2397, 2411, 2789, 2796, 2845, 2859, 2908, 2915, 1782, 1950, 1971, 3294,
      3315, 3483, 1334, 1446, 1460, 2230, 2454, 2482, 3238, 3252, 3350, 3378, 3476, 3490, 1830, 1844,
      1956, 2278, 2292, 2334, 2355, 2460, 2467, 3300, 3356, 3363, 2340, 2423, 2430, 2479, 2493, 2542,
      2549, 2871, 2878, 2983, 3004, 3046, 3060, 3375, 3389, 3431, 3452, 3557, 3564, 3886, 3893, 3942,
      3956, 4005, 4012, 1389, 2733, 2901, 2922, 886, 942, 949, 2678, 2958, 2993, 3182, 3189, 3406,
      3441, 3469, 3497, 1886, 1907, 1949, 1963, 2782, 2803, 3293, 3307, 1774, 1781, 2971, 3419, 1326,
      1333, 1382, 1396, 1445, 1452, 2222, 2229, 2390, 2418, 2453, 2474, 2726, 2740, 2838, 2866, 2964,
      2978, 3237, 3244, 3349, 3370, 3412, 3426, 1829, 1836, 1892, 2277, 2284, 2333, 2347, 2396, 2403,
      2788, 2844, 2851, 2415, 2429, 2541, 2863, 2877, 2919, 2940, 3045, 3052, 3885, 3941, 3948, 1975,
      1982, 2038, 3319, 3326, 3487, 3515, 3550, 3571, 3830, 3998, 4019, 878, 885, 941, 2670, 2677,
      2894, 2929, 2957, 2985, 3181, 3405, 3433, 438, 3126, 3462, 3504, 2359, 2366, 2471, 2492, 2534,
      2548, 3367, 3388, 3556, 3878, 3892, 4004, 1773, 1885, 1899, 2781, 2795, 2907, 1325, 1381, 1388,
      2221, 2389, 2410, 2725, 2732, 2837, 2858, 2900, 2914, 1270, 1438, 1459, 1718, 1942, 1970, 3230,
      3251, 3286, 3314, 3475, 3482, 822, 934, 948, 2166, 2446, 2481, 3174, 3188, 3342, 3377, 3468,
      3489, 1766, 1780, 1822, 1843, 1948, 1955, 2270, 2291, 2459, 3292, 3299, 3355, 1318, 1332, 1444,
      2214, 2228, 2326, 2354, 2452, 2466, 3236, 3348, 3362, 1828, 2276, 2332, 2339, 1911, 1918, 1967,
      1981, 2030, 2037, 2807, 2814, 2975, 3003, 3038, 3059, 3311, 3325, 3423, 3451, 3549, 3563, 3822,
      3829, 3934, 3955, 3997, 4011, 877, 2669, 2893, 2921, 3519, 3575, 3582, 4023, 4030, 4086, 2351,
      2365, 2407, 2428, 2533, 2540, 2855, 2876, 3044, 3877, 3884, 3940, 374, 430, 437, 2614, 2950,
      2992, 3118, 3125, 3398, 3440, 3461, 3496, 1262, 1269, 1374, 1395, 1437, 1451, 1710, 1717, 1878,
      1906, 1941, 1962, 2718, 2739, 2774, 2802, 2963, 2970, 3229, 3243, 3285, 3306, 3411, 3418, 814,
      821, 870, 884, 2158, 2165, 2445, 2473, 2662, 2676, 2956, 2977, 3341, 3369, 3404, 3425, 933,
      940, 2382, 2417, 2830, 2865, 3173, 3180, 1765, 1772, 1821, 1835, 1884, 1891, 2269, 2283, 2395,
      2780, 2787, 2843, 1317, 1324, 1380, 2213, 2220, 2325, 2346, 2388, 2402, 2724, 2836, 2850, 1903,
      1917, 2029, 2799, 2813, 2911, 2939, 3037, 3051, 3821, 3933, 3947, 3007, 3455, 4078, 4085, 3063,
      3070, 3567, 3581, 3959, 3966, 4015, 4029, 1463, 1470, 1526, 3255, 3262, 3479, 3514, 3542, 3570,
      3766, 3990, 4018, 366, 373, 429, 2606, 2613, 2886, 2928, 2949, 2984, 3117, 3397, 3432, 1847,
      1854, 1959, 1980, 2022, 2036, 2295, 2302, 2463, 2491, 2526, 2547, 3303, 3324, 3359, 3387, 3548,
      3555, 3814, 3828, 3870, 3891, 3996, 4003, 1261, 1373, 1387, 1709, 1877, 1898, 2717, 2731, 2773,
      2794, 2899, 2906, 813, 869, 876,
    };
    for (unsigned rank = 0; rank < 694 + 4096; ++rank) {
      const unsigned high = rank < 694 ? frequent[rank] : rank - 694;
      if (rank < 694) primary[high] = rank + 1;
      const unsigned sym = prefix(rank), bits = digit(rank, high);
      unsigned off = 16 - sym;
      for (unsigned k = 0; k < length(sym); ++k) off = 2*off + ((bits >> k) & 1u);
      for (unsigned j = 0; j < 4; ++j) words[off] |= base[(high >> (3*j)) & 7u] << (8*j);
    }
  }
};
__device__ const C7StreamTable c7_stream_table{};

__device__ __forceinline__ void c7_stream_pack(uint8_t* p, unsigned lane, unsigned id,
    const unsigned (&a)[8], unsigned* masks, unsigned* counts) {
  unsigned part[4] = {}, sign = 0, idx = 0;
  unsigned ext[8], len[8], count = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    unsigned high = 0;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const unsigned v = c7_stream_table.code[(a[j] >> (8*t)) & 127u];
      high |= (v >> 4) << (t*3);
      part[j&3] |= (v & 15) << (t*8 + (j>>2)*4);
    }
    // Zero in the reverse table deliberately underflows to the literal class.
    const unsigned rank = c7_stream_table.primary[high] - 1u;
    const unsigned sym = C7StreamTable::prefix(rank);
    sign |= (a[j] & 0x80808080u) >> (7-j);
    idx |= sym << (4*j);
    ext[j] = C7StreamTable::digit(rank, high);
    len[j] = C7StreamTable::length(sym);
    count += len[j];
  }
  ((uint4*)p)[lane] = make_uint4(part[0], part[1], part[2], part[3]);
  ((unsigned*)(p + 512))[lane] = sign;
  ((unsigned*)(p + 640))[lane] = idx;
  // 32 lanes * 8 groups * 12 bits. Adjacent fields can share a word.
  unsigned* dst = masks + id * 96;
  for (int j = lane; j < 96; j += 32) dst[j] = 0;
  unsigned pos = c7_before(count, lane);
  __syncwarp();
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    if (!len[j]) continue;
    const unsigned shift = pos & 31, t = pos >> 5;
    atomicOr(dst + t, ext[j] << shift);
    if (shift + len[j] > 32) atomicOr(dst + t + 1, ext[j] >> (32-shift));
    pos += len[j];
  }
  if (lane == 31) counts[id] = (pos + 31) >> 5;
}

// Unary mask and lengths of eight prefixes at once. Each reached
// threshold contributes one unit of three bits. The packed prefix sum
// fits in c7_n4_before (at most 4 * 8 * 4 = 128 units per group).
__device__ __forceinline__ void c7_stream_load(const uint8_t* p, unsigned lane, const unsigned* spill,
                                               unsigned id, unsigned (&a)[8]) {
  const unsigned* h = spill + id;
  const unsigned* ext = h + __ldg(h);
  const unsigned first = __ldcs(ext + lane);
  const unsigned idx = __ldcs((const unsigned*)(p + 640) + lane);
  const uint4 v = __ldcs((const uint4*)p + lane);
  const unsigned sign = __ldcs((const unsigned*)(p + 512) + lane);
  const unsigned part[4] = {v.x, v.y, v.z, v.w};
  const unsigned b = idx & 0x88888888u, c = b & (idx << 1);
  const unsigned d = c & (idx << 2), e = d & (idx << 3);
  const unsigned g = b | ((idx << 1) & (idx << 2) & 0x88888888u);
  const unsigned mask = g | (c >> 1) | (d >> 2) | (e >> 3);
  const unsigned lens = (((g^c^d^e) >> 3) | ((c^e) >> 2) | (e >> 1)) * 3u;
  const unsigned count = __popc(mask), pos = 3 * c7_n4_before(count, lane);
  const unsigned word = pos >> 5, shift = pos & 31;
  const bool over = __any_sync(0xffffffffu, pos + 3 * count > 1024);
  auto get = [&](unsigned i) {
    unsigned x = __shfl_sync(0xffffffffu, first, i & 31);
    if (over && i >= 32) x = __ldg(ext + i);
    return x;
  };
  const unsigned s0 = get(word), s1 = get(word+1), s2 = get(word+2), s3 = get(word+3);
  const unsigned l = __funnelshift_l(s1, s0, shift), u = __funnelshift_l(s2, s1, shift);
  const unsigned t = __funnelshift_l(s3, s2, shift);
  // Two symbols consume at most 24 bits. No gather beyond the 96-bit
  // window is needed, even when the last symbol is a literal.
#pragma unroll
  for (int i = 0; i < 8; i += 2) {
    const unsigned bit = 3 * __popc(mask & ((1u << (4*i)) - 1u));
    unsigned r = i <= 2 || bit < 32 ? __funnelshift_l(u, l, bit)
               : i <= 4 || bit < 64 ? __funnelshift_l(t, u, bit) : t << (bit & 31);
#pragma unroll
    for (int j = i; j < i+2; ++j) {
      const unsigned sym = (idx >> (4*j)) & 15u, len = (lens >> (4*j)) & 15u;
      const unsigned addr = __funnelshift_l(r, 16 - sym, len);
      const unsigned hi = __ldg(c7_stream_table.words + addr);
      const unsigned low = (part[j&3] >> ((j>>2)*4)) & 0x0f0f0f0fu;
      const unsigned mag = ((hi + low) | ((hi >> 3) & 0x10101010u)) & 0x7f7f7f7fu;
      a[j] = mag | ((sign << (7-j)) & 0x80808080u);
      r <<= len;
    }
  }
}
