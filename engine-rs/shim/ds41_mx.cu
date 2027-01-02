// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// DeepSeek-V4.1-Flash kernels on the native block-scaled tensor-core MMA of GB10 (sm_121a; docs/07 D4):
//   mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0
// A = activations as E4M3 bytes with one UE8M0 scale per 32 along K (exactly the official act_quant), B = the routed
// experts' MXFP4 (E2M1, one UE8M0 per 32 along K, as stored), FP32 accumulation. One instruction covers one 32-wide
// scale block of both operands, so every product and scale is applied exactly; only the summation order differs from
// the dequantize + FP32 reference (L1). Measured on GB10: an E2M1 operand sits in bits [5:2] of its byte container;
// scale threads: A's row of lane l is l/4 + 8 (l & 1), B's column of lane l is l/4 (CUTLASS SM120 SFA/SFB layouts).
//
// Routed experts (ds41_moe_mx): the semantics of ds41_moe.cu (grouping by expert, gate/up + SwiGLU + act_quant, down,
// slot-order combine) with these operands:
// - weights in the "mx" tile layout (kern::moe_pack_mx): per tile of 8 rows and 128-wide K step 512 bytes, lane (g, q)
//   of the warp reads 16 contiguous bytes: word b = bytes [16 b + 4 q, +4) of row g's 64-byte step chunk (32-block b,
//   K positions 8 q .. 8 q + 7 of it); scales per tile and step: 8 rows x 4 blocks (lane reads its row's word);
// - in a 32-block, the lane's 8 K positions split into the even ones (low nibbles: B fragment register 0, A bytes
//   0, 2, 4, 6) and the odd ones (high nibbles: register 1, A bytes 1, 3, 5, 7): A and B use the same K mapping;
// - x and the intermediate h as E4M3 bytes + UE8M0 bytes per 32 (ds41_act_quant_fp8; up's epilogue writes h so).
#include <atomic>
#include <mutex>
#include <map>
#include <tuple>
#include <type_traits>
#include <cstdio>
#include "ds41_pdl.cuh"
#include "ds41_hc_job.cuh"
#include <cuda_runtime.h>
#include <cstdlib>
#include <cstdio>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cub/block/block_scan.cuh>
#include <cub/block/block_radix_sort.cuh>
#include <cstdint>

namespace {
constexpr int EMAX = 384, H = 5120;

__device__ __forceinline__ void mma_mx(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1,
                                       uint32_t sfa, uint32_t sfb) {
  asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
               "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
                 "r"(sfa), "h"((uint16_t)0), "h"((uint16_t)0), "r"(sfb), "h"((uint16_t)0), "h"((uint16_t)0));
}
__device__ __forceinline__ void mma_mx_bid(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1,
                                           uint32_t sfa, uint16_t bid_a, uint32_t sfb, uint16_t bid_b,
                                           uint16_t tid_a = 0, uint16_t tid_b = 0) {
  asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
               "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
                 "r"(sfa), "h"(bid_a), "h"(tid_a), "r"(sfb), "h"(bid_b), "h"(tid_b));
}
__device__ __forceinline__ float bf16r(float v) { return __bfloat162float(__float2bfloat16(v)); }
// UE8M0 scale byte and E4M3 byte of act_quant (kernel.py: amax >= 1e-4, scale = 2^ceil(log2(amax / 448)))
__device__ __forceinline__ uint32_t aq_scale(float amax) {
  amax = fmaxf(amax, 1e-4f);
  const unsigned bits = __float_as_uint(amax * (1.0f / 448.0f));
  return (unsigned)((int)((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0));   // biased exponent = UE8M0 byte
}
__device__ __forceinline__ uint8_t aq_byte(float v, uint32_t e) {
  const float s = __uint_as_float(e << 23);
  const __nv_fp8_e4m3 f8(fminf(fmaxf(v / s, -448.f), 448.f));
  return f8.__x;
}
// A fragment of one 32-block: the lane's 8 bytes (K 8q .. 8q+7) split into even / odd positions
__device__ __forceinline__ void a_split(uint2 v, uint32_t& even, uint32_t& odd) {
  even = __byte_perm(v.x, v.y, 0x6420);
  odd = __byte_perm(v.x, v.y, 0x7531);
}
// B fragment of one 32-block from the lane's packed word (8 E2M1): low nibbles (even K) and high nibbles (odd K), in
// bits [5:2] of their bytes
__device__ __forceinline__ void b_split(uint32_t w, uint32_t& even, uint32_t& odd) {
  even = (w & 0x0F0F0F0Fu) << 2;
  odd = ((w >> 4) & 0x0F0F0F0Fu) << 2;
}

// ---- Routed-expert scales in a 2-bit coding (DS41_MX_S2, default on; lossless, the MMA gets the same scale bytes).
// The checkpoint's expert E8M0 scales are nearly constant (99.9% are 120 or 121; within a row of a rank's slice the
// span exceeds 3 for ~4e-5 of the rows), so per tile (8 weight rows) the coding keeps a base byte per row and per
// 128-wide K step one byte of four 2-bit offsets per row (one per 32-block): 8 bytes per tile and step instead of 32
// (expert bytes read -4.4%, scale memory / 4). A tile with any row spanning more than 3 keeps its raw words.
// Blob for T tiles of S steps (kern::moe_scales_s2): desc [T] x 16 bytes (bytes 0-7 the rows' bases, 8-11 the raw
// index (int32, -1: coded)), codes [T][S][8 rows] (byte = c0 | c1 << 2 | c2 << 4 | c3 << 6), raw [n_raw][S][8][4] (the
// raw layout of those tiles). The word of 4 scales of a row (block b in byte b) = base * 0x01010101 + spread(code).
struct ScaleV { const uint8_t* raw; const uint8_t* code; const uint4* desc; };
inline ScaleV scale_v(const void* s, bool c2, long long tiles, int steps) {
  const uint8_t* b = (const uint8_t*)s;
  if (!c2) return ScaleV{b, nullptr, nullptr};
  return ScaleV{b + tiles * 16 + tiles * steps * 8, b + tiles * 16, (const uint4*)b};
}
__device__ __forceinline__ uint32_t s2_spread(uint32_t c) { return (c & 3u) | ((c & 0xCu) << 6) | ((c & 0x30u) << 12) | ((c & 0xC0u) << 18); }
// where row g's scale words of a tile come from, steps from s0 on: raw (p: words, 32 bytes per step) or coded (p: code
// bytes, 8 per step; bmul = base * 0x01010101)
struct SSrc { const uint8_t* p; uint32_t bmul; bool raw; };
template <bool C2> __device__ __forceinline__ SSrc s_src(const ScaleV& v, long long tile, int steps, int s0, int g) {
  if (!C2) return SSrc{v.raw + (tile * steps + s0) * 32 + g * 4, 0u, true};
  const uint4 d = __ldg(v.desc + tile);
  const int ri = (int)d.z;
  if (ri >= 0) return SSrc{v.raw + ((long long)ri * steps + s0) * 32 + g * 4, 0u, true};
  return SSrc{v.code + (tile * steps + s0) * 8 + g, (((g < 4 ? d.x : d.y) >> (8 * (g & 3))) & 0xFFu) * 0x01010101u, false};
}
__device__ __forceinline__ uint32_t s_word(const SSrc& c, int s) {
  return c.raw ? __ldcs(reinterpret_cast<const uint32_t*>(c.p + s * 32)) : c.bmul + s2_spread(__ldcs(c.p + s * 8));
}

#include "ds41_s1.cuh"

struct Item { int e, off, n, pad; };

// A page-aligned full S2 expert in a mapped, fixed IO buffer. Bit 30 in
// the first word distinguishes a direct address from a device pool slot.
// Only group construction can set this bit. Raw exceptions stay global.
constexpr int kDirectExpert = 1 << 30;
__device__ __forceinline__ const uint8_t* expert_page(const Item& it) {
  const uint64_t p = (uint64_t(unsigned(it.e) & 0x3fffffff) << 32) | unsigned(it.pad);
  return reinterpret_cast<const uint8_t*>(p);
}
__device__ __forceinline__ void point_matrix(const uint8_t* p, int n, const uint8_t*& w, ScaleV& s) {
  w = p;
  s.desc = reinterpret_cast<const uint4*>(p + H * 1152 / 2);
  s.code = p + H * 1152 / 2 + n * 2;
}
constexpr int kDirectMatrix = 5120 * 1152 / 2 + 1152 * 2 + 5120 * 1152 / 128;
static_assert(H == 5120);
__device__ __forceinline__ void mapped_up(Item& it, const uint8_t*& w1, ScaleV& s1, const uint8_t*& w3, ScaleV& s3) {
  if (it.e & kDirectExpert) {
    const uint8_t* p = expert_page(it);
    point_matrix(p, 1152, w1, s1);
    point_matrix(p + kDirectMatrix, 1152, w3, s3);
    it.e = 0;
  }
}
__device__ __forceinline__ void mapped_down(Item& it, const uint8_t*& w2, ScaleV& s2) {
  if (it.e & kDirectExpert) {
    point_matrix(expert_page(it) + 2 * kDirectMatrix, H, w2, s2);
    it.e = 0;
  }
}



__global__ void test_expert_pages(const int* slots, uint4* out, size_t count) {
  const int i = blockIdx.y;
  const Item it{slots[i], 0, 0, slots[i + 384]};
  const auto* p = reinterpret_cast<const uint4*>(expert_page(it));
  for (size_t j = blockIdx.x * 256 + threadIdx.x; j < count; j += gridDim.x * 256)
    out[i * count + j] = p[j];
}

// For a regular 64-row tile the fourth word is otherwise unused. Both
// distances are known during the existing per-expert scan. Direct pages
// still need all 32 address bits. Small tiles never use the new order.
__device__ __forceinline__ int expert_run(int se, int page, int gr, int j, int length) {
  if (se >= kDirectExpert || gr != 64 || unsigned(length) >= 65536) return page;
  return int((unsigned(length) << 16) | unsigned(j));
}

// Append the cold half of a split expert lookup on the same stream.
// G, items, prow, hq and hs can be reused. Hot pairs occupy the beginning
// of out. Place each cold expert's rows at [P - off - c, P - off), where
// off is its exclusive prefix of cold counts. These disjoint ranges cover
// the tail exactly. Keep hot pairmap entries for the original combine.
// FullMap mode uses the final slot map for the second pass. The
// completed pair positions are the hot membership test. Both count
// and write skip them, including repeated routes to the same expert.
template<bool Append, bool FullMap=false>
__global__ __launch_bounds__(1024) void group_kernel(const int64_t* __restrict__ idx, int P, int GR, int E, int* __restrict__ G,
                                                    Item* __restrict__ items, int* __restrict__ pairmap, int* __restrict__ prow,
                                                    const int32_t* __restrict__ slot_of_e) {
  pdl_entry();
  __shared__ int cnt[EMAX], fill[EMAX], eoff[EMAX];
  for (int e = threadIdx.x; e < E; e += blockDim.x) { cnt[e] = 0; fill[e] = 0; }
  __syncthreads();
  for (int p = threadIdx.x; p < P; p += blockDim.x) {
    const int e = (int)idx[p];
    if (e >= 0 && (!FullMap || pairmap[p] < 0) && (!slot_of_e || slot_of_e[e] >= 0)) atomicAdd(&cnt[e], 1);
  }
  __syncthreads();
  {
    typedef cub::BlockScan<int, 1024> Scan;
    __shared__ typename Scan::TempStorage tmp;
    const int e = threadIdx.x;
    const int c = e < E ? cnt[e] : 0, ni = (c + GR - 1) / GR;
    int off, gi, total;
    Scan(tmp).ExclusiveSum(c, off);
    if constexpr (Append) off = P - off - c;
    __syncthreads();
    Scan(tmp).ExclusiveSum(ni, gi, total);
    if (e < E) {
      eoff[e] = off;
      const int se = slot_of_e ? slot_of_e[e] : e;
      const int lo = se >= kDirectExpert ? slot_of_e[E + e] : 0;
      for (int j = 0; j < ni; ++j) items[gi + j] = Item{se, off + j * GR, min(GR, c - j * GR), expert_run(se, lo, GR, j, ni)};
    }
    if (e == 0) *G = total;
  }
  __syncthreads();
  for (int p = threadIdx.x; p < P; p += blockDim.x) {
    const int e = (int)idx[p];
    if constexpr (FullMap) { if (pairmap[p] >= 0) continue; }
    // A dead CED pair belongs to neither hot nor cold. The combine
    // skips a negative entry. Never index a slot map with the sentinel.
    if (e < 0) {
      if constexpr (!Append) pairmap[p] = -1;
      continue;
    }
    if (slot_of_e && slot_of_e[e] < 0) {
      if constexpr (Append) {
        if (pairmap[p] < 0) asm volatile("trap;");
      } else {
        pairmap[p] = -1;
      }
    } else {
      if constexpr (Append) {
        if (pairmap[p] >= 0) asm volatile("trap;");
      }
      const int pos = eoff[e] + atomicAdd(&fill[e], 1);
      pairmap[p] = pos;
      prow[pos] = p;
    }
  }
}
// Fast decode/verify group kernel for P <= 192 (R <= 32) and E <= NT (256 or 512): pure warp-shuffle scan, zero cub::BlockScan<1024>.
template <int NT, bool Append, bool FullMap=false>
__global__ __launch_bounds__(NT) void group_small_kernel(const int64_t* __restrict__ idx, int P, int GR, int E, int* __restrict__ G,
                                                         Item* __restrict__ items, int* __restrict__ pairmap, int* __restrict__ prow,
                                                         const int32_t* __restrict__ slot_of_e) {
  pdl_entry();
  constexpr int NW = NT / 32;
  __shared__ int cnt[NT], fill[NT], eoff[NT], wc_sum[NW], wg_sum[NW];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  cnt[tid] = 0; fill[tid] = 0;
  __syncthreads();
  if (tid < P) {
    const int e = (int)idx[tid];
    // Match group_kernel: a negative id deliberately masks this pair.
    // Never use a sentinel as an expert or shared-memory index.
    if (e >= 0 && (!FullMap || pairmap[tid] < 0) && (!slot_of_e || slot_of_e[e] >= 0)) atomicAdd(&cnt[e], 1);
  }
  __syncthreads();
  const int c = tid < E ? cnt[tid] : 0;
  const int ni = (c + GR - 1) / GR;
  int sc = c, sg = ni;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    int vc = __shfl_up_sync(0xffffffffu, sc, o); if (lane >= o) sc += vc;
    int vg = __shfl_up_sync(0xffffffffu, sg, o); if (lane >= o) sg += vg;
  }
  if (lane == 31) { wc_sum[warp] = sc; wg_sum[warp] = sg; }
  __syncthreads();
  if (warp == 0) {
    int wsc = lane < NW ? wc_sum[lane] : 0;
    int wsg = lane < NW ? wg_sum[lane] : 0;
#pragma unroll
    for (int o = 1; o < NW; o <<= 1) {
      int vc = __shfl_up_sync(0xffffffffu, wsc, o); if (lane >= o) wsc += vc;
      int vg = __shfl_up_sync(0xffffffffu, wsg, o); if (lane >= o) wsg += vg;
    }
    if (lane < NW) { wc_sum[lane] = wsc; wg_sum[lane] = wsg; }
    if (lane == NW - 1) *G = wsg;
  }
  __syncthreads();
  int off = (warp > 0 ? wc_sum[warp - 1] : 0) + sc - c;
  if constexpr (Append) off = P - off - c;
  const int gi  = (warp > 0 ? wg_sum[warp - 1] : 0) + sg - ni;
  if (tid < E) {
    eoff[tid] = off;
    if (ni > 0) {
      const int se = slot_of_e ? slot_of_e[tid] : tid;
      const int lo = se >= kDirectExpert ? slot_of_e[E + tid] : 0;
      for (int j = 0; j < ni; ++j) items[gi + j] = Item{se, off + j * GR, min(GR, c - j * GR), lo};
    }
  }
  __syncthreads();
  if (tid < P) {
    const int e = (int)idx[tid];
    if (e < 0) {
      if constexpr (!Append) pairmap[tid] = -1;
    } else if (FullMap && pairmap[tid] >= 0) {
      // Retain the hot result at its original index.
    } else if (slot_of_e && slot_of_e[e] < 0) {
      if constexpr (Append) {
        if (pairmap[tid] < 0) asm volatile("trap;");
      } else {
        pairmap[tid] = -1;
      }
    } else {
      if constexpr (Append) {
        if (pairmap[tid] >= 0) asm volatile("trap;");
      }
      const int pos = eoff[e] + atomicAdd(&fill[e], 1);
      pairmap[tid] = pos;
      prow[pos] = tid;
    }
  }
}
template<bool Append, bool FullMap=false>
inline void launch_group_kernel(const int64_t* idx, int P, int GR, int E, int* G, Item* items, int* pairmap, int* prow, const int32_t* slot_of_e, cudaStream_t st) {
  static const bool sm = !(std::getenv("DS41_GROUP_SMALL") && std::getenv("DS41_GROUP_SMALL")[0] == '0');
  if (sm && P <= 128 && E <= 256) pdl_launch((group_small_kernel<256, Append, FullMap>), dim3(1), dim3(256), 0, st, idx, P, GR, E, G, items, pairmap, prow, slot_of_e);
  else if (sm && P <= 192 && E <= 512) pdl_launch((group_small_kernel<512, Append, FullMap>), dim3(1), dim3(512), 0, st, idx, P, GR, E, G, items, pairmap, prow, slot_of_e);
  else pdl_launch(group_kernel<Append, FullMap>, dim3(1), dim3(1024), 0, st, idx, P, GR, E, G, items, pairmap, prow, slot_of_e);
}

#include "ds41_route_segments.cuh"

// At most 768 CED pairs or 192 verification pairs. Assign each live pair its
// permanent row, including pairs whose weights are still on disk. One
// int2 per logical expert survives the hot GEMM. A later pass only scans
// the 384 intervals and issues work for this disjoint batch of slots.
// The six-term combine still walks the original routing order.
template<bool First, int NT, bool Install = false>
__global__ __launch_bounds__(NT) void window_groups(const int64_t* __restrict__ idx, const int* __restrict__ slot,
                              int P, int GR, int* __restrict__ G, Item* __restrict__ items,
                              int* __restrict__ pairmap, int* __restrict__ prow,
                              int2* __restrict__ bounds) {
  pdl_entry();
  constexpr int NE = 384;
  static_assert(NT >= NE);
  using Scan = cub::BlockScan<int, NT>;
  __shared__ typename Scan::TempStorage temp;
  __shared__ int starts[First ? NE : 1];
  const int i = threadIdx.x;
  int e = -1;
  if constexpr (First) {
    if (i < NE) starts[i] = 0;
    __syncthreads();
    if (i < P) {
      e = int(idx[i]);
      if (e >= NE) asm volatile("trap;");
      if (e >= 0) atomicAdd(starts + e, 1);
    }
    __syncthreads();
  }
  int2 run = make_int2(0, 0);
  if (i < NE) {
    if constexpr (First) run.y = starts[i];
    else run = bounds[i];
  }
  const int se = i < NE ? slot[i] : -1;
  const int ng = se >= 0 ? (run.y + GR - 1) / GR : 0;
  // Neither the pair count nor the item count can exceed P.
  int before, total;
  Scan(temp).ExclusiveSum((ng << 16) | (First ? run.y : 0), before, total);
  if (!i) G[0] = total >> 16;
  if constexpr (First) {
    if (i < NE) {
      run.x = before & 65535;
      bounds[i] = run;
      starts[i] = run.x;
    }
  }
  if constexpr (Install) {
    // Planes hold a reserved physical slot and the two halves of
    // the transient IO address. Every arriving expert must be used
    // once, with at most eight rows. A duplicate install would race.
    static_assert(!First);
    if (se >= 0) {
      if (se >= (1 << 20) || run.y < 1 || run.y > 8 || ng != 1 ||
          (unsigned)slot[i + 2 * NE] >= kDirectExpert ||
          (slot[i + NE] & 15) != 0 || !(slot[i + NE] | slot[i + 2 * NE]))
        asm volatile("trap;");
      items[before >> 16] = Item{kDirectExpert | slot[i + 2 * NE], run.x, (se << 8) | run.y, slot[i + NE]};
    }
  } else {
    for (int j = 0; j < ng; ++j)
      items[(before >> 16) + j] = Item{se, run.x + j * GR, min(GR, run.y - j * GR), 0};
  }
  if constexpr (First) {
    __syncthreads();
    if (i < P) {
      const int pos = e < 0 ? -1 : atomicAdd(starts + e, 1);
      pairmap[i] = pos;
      if (pos >= 0) prow[pos] = i;
    }
  }
}


// Batched scatter copy of staged experts (GB10 PageBuf contiguous [w1|s1|w3|s3|w2|s2]) into global GPU cache pool slots.
// Each block copies one chunk of `uint4` (16 B) across all `n` staged experts in one launch.
struct ExpertCopyDesc {
  const uint4* src;
  int32_t slot;
  int32_t pad;
};
// Natural-K S2 up projections. The four 32-bit words in a group
// contain all 32 weights sharing one exponent. Pair k with k+16,
// rotate by two so each first sign/magnitude already occupies bits
// 2..5. No value, padding bit of an MMA operand, or scale is dropped.
__device__ __forceinline__ uint32_t natural_word(uint32_t a, uint32_t b, int half) {
  const uint32_t x = __byte_perm(a, b, half ? 0x7362 : 0x5140);
  const uint32_t mask = (x ^ (x >> 4)) & 0x00f000f0u;
  const uint32_t v = x ^ mask ^ (mask << 4);
  return __funnelshift_l(v, v, 2);
}

template <int Stride>
__device__ __forceinline__ uint32_t natural_lane(uint32_t v) {
  // Stride 4 before the resident tile transpose, 1 on an incoming
  // already-transposed disk record. Every active group is complete.
  const int q = (threadIdx.x / Stride) & 3;
  const int first = (threadIdx.x & (Stride - 1)) + (q >> 1) * Stride;
  const uint32_t a = __shfl_sync(0xffffffff, v, first, 4 * Stride);
  const uint32_t b = __shfl_sync(0xffffffff, v, first + 2 * Stride, 4 * Stride);
  return natural_word(a, b, q & 1);
}

// W1 and W3 only. Interleave sixteen 8-channel tiles at a given
// K step. Each warp still reads a single continuous 512-byte tile.
// Experts have 96 or 144 such tiles, so no stripe crosses an expert.
// S2 descriptors and escape offsets stay in their original order.
template<bool Striped>
struct UpTiles {
  static constexpr int steps = H / 128;
  static constexpr int tile_bytes = Striped ? 512 : steps * 512;
  static constexpr int step_bytes = Striped ? 16 * 512 : 512;
  __device__ static __forceinline__ long long offset(long long tile, int step = 0) {
    if constexpr (Striped)
      return ((tile & ~15LL) * steps + (tile & 15) + 16 * step) * 512;
    return (tile * steps + step) * 512;
  }
  // Units per 512 bytes are 128 for resident packing, 32 for slot writes.
  // Only the two supported shapes use this path; indices fit in unsigned.
  template<unsigned Units>
  __device__ static __forceinline__ size_t dest(size_t i) {
    if constexpr (!Striped) return i;
    const unsigned block = (unsigned)i / Units;
    const unsigned tile = block / steps;
    const unsigned to = (tile & ~15u) * steps + (tile & 15u) + 16 * (block % steps);
    return to * Units + ((unsigned)i % Units);
  }
};
template<bool Striped>
__global__ void pack_natural_up(const uint32_t* __restrict__ src,
                                uint32_t* __restrict__ dst, int words) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= words) return;
  const int from = (i & ~15) | ((i & 3) << 2) | ((i >> 2) & 3);
  dst[UpTiles<Striped>::template dest<128>(i)] = natural_lane<4>(__ldg(src + from));
}

__device__ __forceinline__ uint4 natural_vec(uint4 v) {
  return make_uint4(natural_lane<1>(v.x), natural_lane<1>(v.y),
                    natural_lane<1>(v.z), natural_lane<1>(v.w));
}

__device__ __forceinline__ void natural_split(uint32_t v, uint32_t& lo, uint32_t& hi) {
  lo = v & 0x3c3c3c3cu;
  hi = __funnelshift_r(v, v, 4) & 0x3c3c3c3cu;
}

__device__ __forceinline__ void natural_matrix(const uint8_t* p, uint32_t* a) {
  const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(p));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(addr));
}

template <bool Natural = false, bool Striped = false>
__device__ __forceinline__ void copy_u4_stream(uint4* __restrict__ dst, const uint4* __restrict__ src, size_t n16) {
  const size_t step = (size_t)gridDim.x * blockDim.x;
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  for (; i + step < n16; i += 2 * step) {
    const uint4 v0 = __ldcs(src + i);
    const uint4 v1 = __ldcs(src + i + step);
    __stcs(dst + UpTiles<Striped>::template dest<32>(i), Natural ? natural_vec(v0) : v0);
    __stcs(dst + UpTiles<Striped>::template dest<32>(i + step), Natural ? natural_vec(v1) : v1);
  }
  if (i < n16) {
    const uint4 v = __ldcs(src + i);
    __stcs(dst + UpTiles<Striped>::template dest<32>(i), Natural ? natural_vec(v) : v);
  }
}

__global__ void scatter_expert_slots_kernel(
    const ExpertCopyDesc* __restrict__ descs, int n,
    uint4* __restrict__ w1, uint4* __restrict__ s1,
    uint4* __restrict__ w3, uint4* __restrict__ s3,
    uint4* __restrict__ w2, uint4* __restrict__ s2,
    size_t bw16, size_t bs16) {
  const int ei = blockIdx.y;
  if (ei >= n) return;
  const uint4* src = descs[ei].src;
  const size_t slot = (size_t)descs[ei].slot;
  copy_u4_stream(w1 + slot * bw16, src, bw16); src += bw16;
  copy_u4_stream(s1 + slot * bs16, src, bs16); src += bs16;
  copy_u4_stream(w3 + slot * bw16, src, bw16); src += bw16;
  copy_u4_stream(s3 + slot * bs16, src, bs16); src += bs16;
  copy_u4_stream(w2 + slot * bw16, src, bw16); src += bw16;
  copy_u4_stream(s2 + slot * bs16, src, bs16);
}

template <bool Natural, bool Striped = false, bool Compact = false>
__global__ void scatter_expert_slots_s2_kernel(
    const ExpertCopyDesc* __restrict__ descs, int n,
    uint4* __restrict__ w1, uint4* __restrict__ d1, uint4* __restrict__ c1,
    uint4* __restrict__ w3, uint4* __restrict__ d3, uint4* __restrict__ c3,
    uint4* __restrict__ w2, uint4* __restrict__ d2, uint4* __restrict__ c2,
    size_t bw16, size_t d1_16, size_t c1_16, size_t d2_16, size_t c2_16) {
  const int ei = blockIdx.y;
  if (ei >= n) return;
  const uint4* src = descs[ei].src;
  const size_t slot = (size_t)descs[ei].slot;
  copy_u4_stream<Natural, Striped>(w1 + slot * bw16, src, bw16); src += bw16;
  copy_u4_stream(d1 + slot * d1_16, src, d1_16); src += d1_16;
  copy_u4_stream(c1 + slot * c1_16, src, c1_16); src += c1_16;
  copy_u4_stream<Natural, Striped>(w3 + slot * bw16, src, bw16); src += bw16;
  copy_u4_stream(d3 + slot * d1_16, src, d1_16); src += d1_16;
  copy_u4_stream(c3 + slot * c1_16, src, c1_16); src += c1_16;
  copy_u4_stream(w2 + slot * bw16, src, bw16); src += bw16;
  if constexpr (Compact) {
    const ScaleV from{nullptr, (const uint8_t*)(src + d2_16), src};
    const ScaleV to{nullptr, (const uint8_t*)c2, d2};
    constexpr int nt = 32;
    if (threadIdx.x >= nt) return;
    for (int i = blockIdx.x * nt + threadIdx.x; i < H; i += gridDim.x * nt)
      s1_encode9(from, i, to, int(slot) * H + i);
  } else {
    copy_u4_stream(d2 + slot * d2_16, src, d2_16); src += d2_16;
    copy_u4_stream(c2 + slot * c2_16, src, c2_16);
  }
}

// Expand one S2 byte in two non-overlapping stages, first into the two
// low nibbles of each halfword, then a pair of 2-bit fields per halfword.
__device__ __forceinline__ uint32_t paired_spread(uint32_t c) {
  return (((c * 4097u) & 0x000f000fu) * 65u) & 0x03030303u;
}
// For a natural S2 item, put 8 gate and 8 value channels on the
// FP4 A side. Each FP8 B fragment then covers exactly eight tokens.
// Keep the K order, eight partials and the final BF16 rounding points.
__device__ __forceinline__ void mx8_mma(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                        uint32_t b0, uint32_t b1, uint32_t sa, uint32_t sb, uint16_t id,
                                        uint16_t ta = 0) {
  asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m1.e4m3.f32.ue8m0 "
               "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
                 "r"(sa), "h"(id), "h"(ta), "r"(sb), "h"(id), "h"((uint16_t)0));
}
__device__ __forceinline__ uint32_t mx8_at(uint4 v, int b) {
  return b == 0 ? v.x : b == 1 ? v.y : b == 2 ? v.z : v.w;
}
// The small verification matmuls can consume an IO page directly.
// Their ordinary W1/W3 and W2 reads also populate the reserved slot.
// Each CTA owns disjoint scale descriptors and code intervals. Escape
// offsets already refer to the shared immutable raw table for the rank.
constexpr int kInstallBytes = H * 1152 / 2;
template<int Rows, int Tiles>
__device__ __forceinline__ void install_scales(ScaleV dst, ScaleV src, int slot) {
  constexpr int descs = Rows / 8;
  constexpr int bytes = kInstallBytes / 64;
  constexpr int blocks = descs / Tiles;
  static_assert(descs % Tiles == 0 && bytes % (blocks * 16) == 0);
  constexpr int per = bytes / (blocks * 16);
  const int tid = threadIdx.x;
  if (tid < Tiles) {
    const int i = blockIdx.x * Tiles + tid;
    __stcs(const_cast<uint4*>(dst.desc) + slot * descs + i, __ldg(src.desc + i));
  }
  auto* out = reinterpret_cast<uint4*>(const_cast<uint8_t*>(dst.code) + size_t(slot) * bytes);
  for (int j = tid; j < per; j += blockDim.x) {
    const int i = blockIdx.x * per + j;
    __stcs(out + i, __ldg(reinterpret_cast<const uint4*>(src.code) + i));
  }
}

template<bool Select, bool Striped = false, bool Install = false, bool Words = false, bool Reuse = false>
__global__ __launch_bounds__(256, 2) void natural_up8(
    const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs,
    const uint8_t* __restrict__ w1_pool_ptr, ScaleV s1, const uint8_t* __restrict__ w3_pool_ptr, ScaleV s3, int I,
    const float* __restrict__ rw, const int* __restrict__ G, const Item* __restrict__ items, const int* __restrict__ prow,
    uint8_t* __restrict__ hq, uint8_t* __restrict__ hs) {
  pdl_entry();
  if ((int)blockIdx.y >= *(const volatile int*)G) return;
  Item it = items[blockIdx.y];
  const uint8_t *w1 = w1_pool_ptr, *w3 = w3_pool_ptr;
  const int slot = it.n >> 8;
  const auto dst1 = s1, dst3 = s3;
  mapped_up(it, w1, s1, w3, s3);
  if constexpr (Install) {
    it.n &= 255;
    install_scales<1152,4>(dst1, s1, slot);
    install_scales<1152,4>(dst3, s3, slot);
  }
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, q = lane & 3;
  const int j0 = blockIdx.x * 32;
  constexpr int ALL = H / 128, STEPS = ALL / 8;
  const int s0 = warp * STEPS;
  const long long tile0 = Install ? j0 / 8 : ((long long)it.e * I + j0) / 8;
  constexpr long long stride = UpTiles<Striped && !Install>::tile_bytes;
  const long long base = UpTiles<Striped && !Install>::offset(tile0, s0) + lane * 16;
  const auto* wa = w1 + base;
  const auto* wb = w3 + base;
  // Adjacent tiles share a scale register. For each pair of tiles
  // the low bit selects gate/value and the high bit selects the tile.
  static_assert(!Words || (Select && !Install && ALL == 40));
  constexpr int Groups = Select ? 2 : 4;
  static_assert(!Reuse || Words);
  constexpr int Unroll = Reuse ? 1 : Words ? 2 : (Select && !Install ? STEPS : 1);
  SSrc ss[Groups];
  uint32_t codes[Groups], last[Groups];
#pragma unroll
  for (int t = 0; t < Groups; ++t) {
    const auto& v = q & 1 ? s3 : s1;
    const auto tile = tile0 + (Select ? 2*t+(q>>1) : t);
    if constexpr (Words) {
      // Each lane supplies a word from one of four K steps. Use the
      // other lanes with the same q to gather the four bytes for g.
      // Even an exception has a full code plane. All lanes must take
      // part in the exchange before selecting their raw escape.
      const uint4 desc = __ldg(v.desc + tile);
      const bool raw = int(desc.z) >= 0;
      const uint32_t base = (((g < 4 ? desc.x : desc.y) >> (8 * (g & 3))) & 255u) * 0x01010101u;
      const auto* aux = raw ? v.raw + (size_t(desc.z)*ALL+s0)*32 + g*4 : nullptr;
      ss[t] = {aux, base, raw};
      const auto* p = v.code + (tile*ALL+s0)*8;
      const uint32_t w = __ldcs(reinterpret_cast<const uint32_t*>(p) + g);
      const unsigned here = q + (g & 4), mux = 0x40 + (g & 3)*0x11;
      const unsigned lo = __byte_perm(__shfl_sync(0xffffffffu,w,here),
                                      __shfl_sync(0xffffffffu,w,here+8),mux);
      const unsigned hi = __byte_perm(__shfl_sync(0xffffffffu,w,here+16),
                                      __shfl_sync(0xffffffffu,w,here+24),mux);
      codes[t] = __byte_perm(lo,hi,0x5410);
      last[t] = __ldcs(p + 32 + g);
    } else {
      ss[t] = s_src<true>(v, tile, ALL, s0, g);
    }
  }
  __shared__ float2 part[8][8][32];
  do {
    const float coeff = Words && warp < it.n ? rw[prow[it.off + warp]] : 0.f;
    const int row = g < it.n ? prow[it.off + g] / 6 : 0;
    const auto* act = xq + (long long)row * H + s0 * 128 + q * 4;
    const auto* scl = xs + (long long)row * (H / 32) + s0 * 4;
    float acc[4][4] = {};
#pragma unroll Unroll
    for (int s = 0; s < STEPS; ++s) {
      uint4 fw[4], vw[4];
      uint32_t sw[Groups];
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        const long long off = t * stride + s * UpTiles<Striped && !Install>::step_bytes;
        // A skewed 9..16-row item uses the same W1/W3 for two rounds.
        // Keep the first round in cache. Stream single-use reads, including
        // the last round. The two rounds share no accumulators.
        const bool keep = Reuse && it.n > 8;
        const auto* gate = reinterpret_cast<const uint4*>(wa + off);
        const auto* value = reinterpret_cast<const uint4*>(wb + off);
        fw[t] = keep ? __ldg(gate) : __ldcs(gate);
        vw[t] = keep ? __ldg(value) : __ldcs(value);
        if constexpr (Install) {
          fw[t] = natural_vec(fw[t]);
          vw[t] = natural_vec(vw[t]);
          const auto to = size_t(slot) * kInstallBytes + (Striped
              ? UpTiles<true>::offset(tile0 + t, s0 + s) + lane * 16
              : base + off);
          __stcs((uint4*)(w1_pool_ptr + to), fw[t]);
          __stcs((uint4*)(w3_pool_ptr + to), vw[t]);
        }
        if (t < Groups) {
          const auto& src = ss[t];
          if constexpr (Words) {
            const unsigned code = s < 4 ? (codes[t] >> (8*s)) & 255u : last[t];
            sw[t] = src.raw ? __ldcs(reinterpret_cast<const uint32_t*>(src.p + s * 32))
                            : src.bmul + paired_spread(code);
          } else {
            sw[t] = src.raw ? __ldcs(reinterpret_cast<const uint32_t*>(src.p + s * 32))
                            : src.bmul + paired_spread(__ldcs(src.p + s * 8));
          }
        }
      }
      const uint32_t sx = *reinterpret_cast<const uint32_t*>(scl + 4 * s);
      uint32_t even[4], odd[4];
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        const auto* a = reinterpret_cast<const uint32_t*>(act + s * 128 + b * 32);
        even[b] = a[0];
        odd[b] = a[4];
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int t = Select ? j : i, b = Select ? i : j;
          uint32_t f0, f1, v0, v1;
          natural_split(mx8_at(fw[t], b), f0, f1);
          natural_split(mx8_at(vw[t], b), v0, v1);
          mx8_mma(acc[t], f0, v0, f1, v1, even[b], odd[b], sw[Select ? t/2 : t],
                  sx, (uint16_t)b, Select ? t&1 : 0);
        }
      }
    }
#pragma unroll
    for (int z = 0; z < 2; ++z) {
      const int r = q * 2 + z;
      if (r < it.n) {
#pragma unroll
        for (int t = 0; t < 4; ++t) part[warp][r][g + 8 * ((t + q) & 3)] = make_float2(acc[t][z], acc[t][2 + z]);
      }
    }
    __syncthreads();
    if (warp < it.n) {
      const int col = (lane + (warp >> 1) * 8) & 31;
      float2 val = part[0][warp][col];
#pragma unroll
      for (int w = 1; w < 8; ++w) {
        const float2 u = part[w][warp][col];
        val.x += u.x;
        val.y += u.y;
      }
      const float gt = fminf(bf16r(val.x), 10.f);
      const float up = fminf(fmaxf(bf16r(val.y), -10.f), 10.f);
      const float mult = Words ? coeff : rw[prow[it.off + warp]];
      const float y = bf16r(gt / (1.f + expf(-gt)) * up * mult);
      float a = fabsf(y);
      if constexpr (Words) {
        // Absolute finite values have the unsigned order. NaN and zero
        // are absorbed by the original positive floor in aq_scale.
        a = __uint_as_float(__reduce_max_sync(0xffffffffu,__float_as_uint(fmaxf(0.f,a))));
      } else {
#pragma unroll
        for (int i = 16; i > 0; i /= 2) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, i));
      }
      const unsigned e = aq_scale(a);
      hq[(long long)(it.off + warp) * I + j0 + lane] = aq_byte(y, e);
      if (lane == 0) hs[(long long)(it.off + warp) * (I / 32) + j0 / 32] = (uint8_t)e;
    }
    // All lanes see the same n. Finish the consumer warps before
    // reusing the partials for the second half of a skewed item.
    if (it.n <= 8) break;
    __syncthreads();
    it.off += 8;
    it.n -= 8;
  } while (true);
}

// Short routed down projection. Feed two eight-channel W2 tiles to A,
// eight activation rows to B. The four lanes of each group supply all
// four tiles' scale words. Each MMA picks its own pair by thread id.
// Neither operand's K order changes. The ordinary S2 page is used in
// place, including raw scale escapes and directly mapped expert pages.
template<int Compact = 0>
__global__ __launch_bounds__(256, 1) void down_mx8(
    const uint8_t* __restrict__ hq, const uint8_t* __restrict__ hs,
    const uint8_t* __restrict__ w2_pool_ptr, ScaleV s2, int I,
    const int* __restrict__ G, const Item* __restrict__ items, float* __restrict__ out) {
  pdl_entry();
  const int bi = blockIdx.y;
  if (bi >= *G) return;
  Item it = items[bi];
  const auto* w2 = w2_pool_ptr;
  mapped_down(it, w2, s2);
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, q = lane & 3;
  const int col = blockIdx.x * 256 + warp * 32;
  const long long tile = ((long long)it.e * H + col) / 8;
  constexpr int Unroll = Compact ? Compact : 3;
  const int steps = Compact ? Compact : I / 128;
  DownScale<Compact, true> src;
  src.read(s2, tile + q, steps, g);
  const uint8_t* ptrs[2];
#pragma unroll
  for (int t = 0; t < 2; ++t) ptrs[t] = w2 + (tile + 2 * t) * steps * 512 + lane * 16;
  // A repeated route could still create an item of up to 16 rows.
  for (int first = 0; first < it.n; first += 8) {
    const long long row = it.off + first + (first + g < it.n ? g : 0);
    const auto* act = hq + row * I + 8 * q;
    const auto* sc = reinterpret_cast<const uint32_t*>(hs + row * (I / 32));
    float acc[2][4] = {};
#pragma unroll Unroll
    for (int s = 0; s < steps; ++s) {
      uint4 w[4];
#pragma unroll
      for (int t = 0; t < 4; ++t)
        w[t] = __ldcs(reinterpret_cast<const uint4*>(ptrs[t/2] + ((t%2) * steps + s) * 512));
      const auto sa = src.at(s);
      const auto sb = __ldg(sc + s);
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        uint32_t x0, x1;
        a_split(*reinterpret_cast<const uint2*>(act + s * 128 + b * 32), x0, x1);
#pragma unroll
        for (int t = 0; t < 2; ++t) {
          uint32_t a0, a1, a2, a3;
          b_split(mx8_at(w[2*t], b), a0, a2);
          b_split(mx8_at(w[2*t+1], b), a1, a3);
          mx8_mma(acc[t], a0, a1, a2, a3, x0, x1, sa, sb, (uint16_t)b, (uint16_t)t);
        }
      }
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int r = first + 2 * q + h;
      if (r < it.n) {
        float* dst = out + (long long)(it.off + r) * H + col + g;
#pragma unroll
        for (int t = 0; t < 2; ++t) {
          dst[16*t] = acc[t][h];
          dst[16*t+8] = acc[t][2+h];
        }
      }
    }
  }
}

// gate/up + SwiGLU + act_quant -> h E4M3 [P, I] + scales [P, I/32]. 4 warps, MT m16 tiles; KS = 1: grid (I / 128, Gmax),
// warp = 32 columns over all of K; KS = 4 (decode): grid (I / 32, Gmax), warps split K, warp 0 sums in warp order.
template <int MT, int KS, bool C2, bool Rows = false, bool Natural = false, bool Striped = false>
__global__ __launch_bounds__(KS > 4 ? 32 * KS : 128) void up_mx(const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs, const uint8_t* __restrict__ w1_pool_ptr,
    ScaleV s1, const uint8_t* __restrict__ w3_pool_ptr, ScaleV s3, int I,
    const float* __restrict__ rw, const int* __restrict__ G, const Item* __restrict__ items, const int* __restrict__ prow,
    uint8_t* __restrict__ hq, uint8_t* __restrict__ hs, int topk) {
  pdl_entry();
  if ((int)blockIdx.y >= *G) return;
  Item it = items[blockIdx.y];
  const uint8_t* w1 = w1_pool_ptr;
  const uint8_t* w3 = w3_pool_ptr;
  if constexpr (C2) mapped_up(it, w1, s1, w3, s3);
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, q = lane & 3;
  const int j0 = KS == 1 ? blockIdx.x * 128 + warp * 32 : blockIdx.x * 32;
  constexpr int ALL = H / 128, STEPS = ALL / KS;
  const int s0 = KS == 1 ? 0 : warp * STEPS;
  const long long tile0 = ((long long)it.e * I + j0) / 8;
  constexpr long long TSTRIDE = UpTiles<Striped>::tile_bytes;
  const uint8_t* const w1_b = w1 + UpTiles<Striped>::offset(tile0, s0) + (g * 4 + q) * 16;
  const uint8_t* const w3_b = w3 + UpTiles<Striped>::offset(tile0, s0) + (g * 4 + q) * 16;
  SSrc sr[8];
  for (int t = 0; t < 8; ++t) {
    sr[t] = s_src<C2>(t < 4 ? s1 : s3, tile0 + (t & 3), ALL, s0, g);
  }
  auto ld_up_w = [&](int t, int step) -> uint4 {
    const uint8_t* base = (t < 4 ? w1_b : w3_b) + (long long)(t & 3) * TSTRIDE + step * UpTiles<Striped>::step_bytes;
    return __ldcs(reinterpret_cast<const uint4*>(base));
  };
  // A rows (source token of the pair; rows past the item read row 0 and are not stored), and the scale row this lane
  // provides for each m tile
  const uint8_t* xa[MT][2]; const uint8_t* xsa[MT];
  for (int m = 0; m < MT; ++m) {
    for (int hh = 0; hh < 2; ++hh) {
      const int r = m * 16 + hh * 8 + g;
      xa[m][hh] = xq + (long long)(r < it.n ? prow[it.off + r] / topk : 0) * H + s0 * 128 + (Natural ? 4 : 8) * q;
    }
    const int rs = m * 16 + (lane >> 2) + 8 * (lane & 1);
    xsa[m] = xs + (long long)(rs < it.n ? prow[it.off + rs] / topk : 0) * (H / 32) + s0 * 4;
  }
  float acc[MT][8][4];
  for (int m = 0; m < MT; ++m) for (int t = 0; t < 8; ++t) for (int c = 0; c < 4; ++c) acc[m][t][c] = 0.f;
  auto scale = [&](int t, int step) {
    if constexpr (!Rows) return s_word(sr[t], step);
    const auto& c = sr[t];
    if (c.raw) return __ldcs(reinterpret_cast<const uint32_t*>(c.p + step * 32));
    const uint32_t a = __ldcs(c.p + step * 8);
    return c.bmul + ((((a * 4097u) & 0x000f000fu) * 65u) & 0x03030303u);
  };
  uint4 bw[8]; uint32_t bs[8];
  for (int t = 0; t < 8; ++t) { bw[t] = ld_up_w(t, 0); bs[t] = scale(t, 0); }
  constexpr bool PF = (MT <= 2) && (KS < 8);   // KS==8 (256 threads): keep <= 128 regs/thread for 2 CTAs/SM occupancy
  for (int s = 0; s < STEPS; ++s) {
    uint4 nw[PF ? 8 : 1]; uint32_t ns[PF ? 8 : 1];
    if (PF && s + 1 < STEPS)
      for (int t = 0; t < 8; ++t) { nw[t] = ld_up_w(t, s + 1); ns[t] = s_word(sr[t], s + 1); }
    if (!PF && s > 0)
      for (int t = 0; t < 8; ++t) { bw[t] = ld_up_w(t, s); bs[t] = scale(t, s); }
    uint32_t sfa4[MT];
    for (int m = 0; m < MT; ++m) sfa4[m] = *reinterpret_cast<const uint32_t*>(xsa[m] + s * 4);
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      uint32_t a[MT][4];
      for (int m = 0; m < MT; ++m) {
        if constexpr (Natural) {
          const auto* r0 = reinterpret_cast<const uint32_t*>(xa[m][0] + s * 128 + b * 32);
          const auto* r1 = reinterpret_cast<const uint32_t*>(xa[m][1] + s * 128 + b * 32);
          a[m][0] = r0[0]; a[m][1] = r1[0]; a[m][2] = r0[4]; a[m][3] = r1[4];
        } else {
          const uint2 r0 = *reinterpret_cast<const uint2*>(xa[m][0] + s * 128 + b * 32);
          const uint2 r1 = *reinterpret_cast<const uint2*>(xa[m][1] + s * 128 + b * 32);
          a_split(r0, a[m][0], a[m][2]);
          a_split(r1, a[m][1], a[m][3]);
        }
      }
#pragma unroll
      for (int t = 0; t < 8; ++t) {
        const uint32_t w = b == 0 ? bw[t].x : b == 1 ? bw[t].y : b == 2 ? bw[t].z : bw[t].w;
        uint32_t b0, b1;
        if constexpr (Natural) natural_split(w, b0, b1);
        else b_split(w, b0, b1);
        for (int m = 0; m < MT; ++m) mma_mx_bid(acc[m][t], a[m][0], a[m][1], a[m][2], a[m][3], b0, b1, sfa4[m], (uint16_t)b, bs[t], (uint16_t)b);
      }
    }
    if (PF && s + 1 < STEPS) for (int t = 0; t < 8; ++t) { bw[t] = nw[t]; bs[t] = ns[t]; }
  }
  if constexpr (Rows) {
    // GR=16. Store just the live rows of the eight partials, rotated
    // by the row number so each warp can read 32 adjacent channels.
    // Sum the original eight slices in order, then one warp owns the
    // entire quantization block (including a second row if n > 8).
    static_assert(MT==1 && KS==8);
    __shared__ float2 rp[8][16][32];
#pragma unroll
    for(int hh=0;hh<2;hh++){
      const int r=hh*8+g;
      if(r<it.n) {
#pragma unroll
       for(int t=0;t<8;t++)rp[warp][r][((g+t)&7)*4+q]=make_float2(acc[0][t][2*hh],acc[0][t][2*hh+1]);
      }
    }
    __syncthreads();
    for(int r=warp;r<it.n;r+=8) {
      const int ix=(lane+warp*8)&63;
      float gt=reinterpret_cast<const float*>(rp[0][r])[ix];
      float u=reinterpret_cast<const float*>(rp[0][r])[ix^32];
#pragma unroll
      for(int w=1;w<8;w++){
        gt+=reinterpret_cast<const float*>(rp[w][r])[ix];
        u+=reinterpret_cast<const float*>(rp[w][r])[ix^32];
      }
      gt=fminf(bf16r(gt),10.f);
      u=fminf(fmaxf(bf16r(u),-10.f),10.f);
      const float y=bf16r(gt/(1.f+expf(-gt))*u*rw[prow[it.off+r]]);
      float a=fabsf(y);
#pragma unroll
      for(int i=16;i>0;i/=2)a=fmaxf(a,__shfl_xor_sync(0xffffffffu,a,i));
      unsigned e=aq_scale(a);
      hq[(long long)(it.off+r)*I+j0+lane]=aq_byte(y,e);
      if(lane==0)hs[(long long)(it.off+r)*(I/32)+j0/32]=(uint8_t)e;
    }
    return;
  }
  if (KS > 1) {
    __shared__ float red[KS > 1 ? KS - 1 : 1][MT * 32][32];
    if (warp > 0)
      for (int m = 0; m < MT; ++m) for (int t = 0; t < 8; ++t) for (int c = 0; c < 4; ++c) red[warp - 1][(m * 8 + t) * 4 + c][lane] = acc[m][t][c];
    __syncthreads();
    if (warp > 0) return;
    for (int w = 0; w < KS - 1; ++w)
      for (int m = 0; m < MT; ++m) for (int t = 0; t < 8; ++t) for (int c = 0; c < 4; ++c) acc[m][t][c] += red[w][(m * 8 + t) * 4 + c][lane];
  }
  for (int m = 0; m < MT; ++m)
    for (int hh = 0; hh < 2; ++hh) {
      const int r = m * 16 + hh * 8 + g;
      const float wgt = r < it.n ? rw[prow[it.off + r]] : 0.f;
      float v[8], amax = 0.f;
      for (int t = 0; t < 4; ++t)
        for (int c = 0; c < 2; ++c) {
          const float gt = fminf(bf16r(acc[m][t][hh * 2 + c]), 10.f);
          const float up = fminf(fmaxf(bf16r(acc[m][t + 4][hh * 2 + c]), -10.f), 10.f);
          const float y = bf16r(gt / (1.f + expf(-gt)) * up * wgt);
          v[t * 2 + c] = y;
          amax = fmaxf(amax, fabsf(y));
        }
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
      const uint32_t e = aq_scale(amax);
      if (r < it.n) {
        uint8_t* hr = hq + (long long)(it.off + r) * I + j0 + 2 * q;
        for (int t = 0; t < 4; ++t)
          *reinterpret_cast<uint16_t*>(hr + 8 * t) = (uint16_t)aq_byte(v[2 * t], e) | ((uint16_t)aq_byte(v[2 * t + 1], e) << 8);
        if (q == 0) hs[(long long)(it.off + r) * (I / 32) + j0 / 32] = (uint8_t)e;
      }
    }
}

// Decode/verify up_mx (MT = 1, 2 col-halves x 4 K-slices = 8 warps = 256 threads):
// Each warp owns 16 cols (only 4 tiles: 2 w1 + 2 w3) over 10 contiguous K-steps with full PF=true double-buffered
// prefetch and <= 96 regs/thread (2-3 CTAs/SM), 12.3 KB smem (vs 29.7 KB), 2 parallel epilogue warps sharing
// the 32-col amax -> 100% bitwise identical to up_mx<1, 4, C2>.
template <bool C2>
__global__ __launch_bounds__(256) void up_mx_2x4(const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs, const uint8_t* __restrict__ w1_pool_ptr,
    ScaleV s1, const uint8_t* __restrict__ w3_pool_ptr, ScaleV s3, int I,
    const float* __restrict__ rw, const int* __restrict__ G, const Item* __restrict__ items, const int* __restrict__ prow,
    uint8_t* __restrict__ hq, uint8_t* __restrict__ hs, int topk) {
  pdl_entry();
  if ((int)blockIdx.y >= *G) return;
  Item it = items[blockIdx.y];
  const uint8_t* w1 = w1_pool_ptr;
  const uint8_t* w3 = w3_pool_ptr;
  if constexpr (C2) mapped_up(it, w1, s1, w3, s3);
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, q = lane & 3;
  const int ch = warp >> 2, ks = warp & 3;   // ch in {0,1}: 16 cols each; ks in {0..3}: 4 K-slices of 10 steps
  const int j0 = blockIdx.x * 32;
  constexpr int ALL = H / 128, STEPS = ALL / 4;
  const int s0 = ks * STEPS;
  const long long tile0 = ((long long)it.e * I + j0) / 8 + 2 * ch;
  constexpr long long TSTRIDE = (long long)ALL * 512;
  const uint8_t* const w1_b = w1 + (tile0 * ALL + s0) * 512 + (g * 4 + q) * 16;
  const uint8_t* const w3_b = w3 + (tile0 * ALL + s0) * 512 + (g * 4 + q) * 16;
  SSrc sr[4];
#pragma unroll
  for (int t = 0; t < 4; ++t) {
    sr[t] = s_src<C2>(t < 2 ? s1 : s3, tile0 + (t & 1), ALL, s0, g);
  }
  auto ld_w = [&](int t, int step) -> uint4 {
    const uint8_t* base = (t < 2 ? w1_b : w3_b) + (long long)(t & 1) * TSTRIDE + step * 512;
    return __ldcs(reinterpret_cast<const uint4*>(base));
  };
  const uint8_t* xa0 = xq + (long long)(g < it.n ? prow[it.off + g] / topk : 0) * H + s0 * 128 + 8 * q;
  const uint8_t* xa1 = xq + (long long)(8 + g < it.n ? prow[it.off + 8 + g] / topk : 0) * H + s0 * 128 + 8 * q;
  const int rs = (lane >> 2) + 8 * (lane & 1);
  const uint8_t* xsa = xs + (long long)(rs < it.n ? prow[it.off + rs] / topk : 0) * (H / 32) + s0 * 4;
  float acc[4][4];
#pragma unroll
  for (int t = 0; t < 4; ++t) acc[t][0] = acc[t][1] = acc[t][2] = acc[t][3] = 0.f;
  uint4 bw[4]; uint32_t bs[4];
#pragma unroll
  for (int t = 0; t < 4; ++t) { bw[t] = ld_w(t, 0); bs[t] = s_word(sr[t], 0); }
  for (int s = 0; s < STEPS; ++s) {
    uint4 nw[4]; uint32_t ns[4];
    if (s + 1 < STEPS) {
#pragma unroll
      for (int t = 0; t < 4; ++t) { nw[t] = ld_w(t, s + 1); ns[t] = s_word(sr[t], s + 1); }
    }
    const uint32_t sfa4 = *reinterpret_cast<const uint32_t*>(xsa + s * 4);
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      const uint2 r0 = *reinterpret_cast<const uint2*>(xa0 + s * 128 + b * 32);
      const uint2 r1 = *reinterpret_cast<const uint2*>(xa1 + s * 128 + b * 32);
      uint32_t a0, a1, a2, a3;
      a_split(r0, a0, a2);
      a_split(r1, a1, a3);
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        const uint32_t w = b == 0 ? bw[t].x : b == 1 ? bw[t].y : b == 2 ? bw[t].z : bw[t].w;
        uint32_t b0, b1;
        b_split(w, b0, b1);
        mma_mx_bid(acc[t], a0, a1, a2, a3, b0, b1, sfa4, (uint16_t)b, bs[t], (uint16_t)b);
      }
    }
    if (s + 1 < STEPS) {
#pragma unroll
      for (int t = 0; t < 4; ++t) { bw[t] = nw[t]; bs[t] = ns[t]; }
    }
  }
  __shared__ float red[2][3][16][32];
  __shared__ float smax[2][16];
  if (ks > 0) {
#pragma unroll
    for (int t = 0; t < 4; ++t)
#pragma unroll
      for (int c = 0; c < 4; ++c) red[ch][ks - 1][t * 4 + c][lane] = acc[t][c];
  }
  __syncthreads();
  float v[2][4];
  if (ks == 0) {
    for (int w = 0; w < 3; ++w)
#pragma unroll
      for (int t = 0; t < 4; ++t)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[t][c] += red[ch][w][t * 4 + c][lane];
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const int r = hh * 8 + g;
      const float wgt = r < it.n ? rw[prow[it.off + r]] : 0.f;
      float amax = 0.f;
#pragma unroll
      for (int t = 0; t < 2; ++t)
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          const float gt = fminf(bf16r(acc[t][hh * 2 + c]), 10.f);
          const float up = fminf(fmaxf(bf16r(acc[t + 2][hh * 2 + c]), -10.f), 10.f);
          const float y = bf16r(gt / (1.f + expf(-gt)) * up * wgt);
          v[hh][t * 2 + c] = y;
          amax = fmaxf(amax, fabsf(y));
        }
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
      if (q == 0) smax[ch][r] = amax;
    }
  }
  __syncthreads();
  if (ks == 0) {
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const int r = hh * 8 + g;
      if (r < it.n) {
        const uint32_t e = aq_scale(fmaxf(smax[0][r], smax[1][r]));
        uint8_t* hr = hq + (long long)(it.off + r) * I + j0 + 16 * ch + 2 * q;
        *reinterpret_cast<uint16_t*>(hr) = (uint16_t)aq_byte(v[hh][0], e) | ((uint16_t)aq_byte(v[hh][1], e) << 8);
        *reinterpret_cast<uint16_t*>(hr + 8) = (uint16_t)aq_byte(v[hh][2], e) | ((uint16_t)aq_byte(v[hh][3], e) << 8);
        if (ch == 0 && q == 0) hs[(long long)(it.off + r) * (I / 32) + j0 / 32] = (uint8_t)e;
      }
    }
  }
}

// down: out [P, H] FP32 = h . w2_e^T. grid (H / 128, Gmax), 4 warps of 32 output columns.
template <int MT, bool C2, bool Install = false, int Compact = 0>
__global__ __launch_bounds__(128) void down_mx(const uint8_t* __restrict__ hq, const uint8_t* __restrict__ hs, const uint8_t* __restrict__ w2_pool_ptr,
    ScaleV s2, int I, const int* __restrict__ G, const Item* __restrict__ items, float* __restrict__ out) {
  pdl_entry();
  const int bi = blockIdx.y, bc = blockIdx.x;
  if (bi >= *G) return;
  Item it = items[bi];
  const uint8_t* w2 = w2_pool_ptr;
  const int slot = it.n >> 8;
  const auto dst2 = s2;
  if constexpr (C2) mapped_down(it, w2, s2);
  if constexpr (Install) {
    it.n &= 255;
    if constexpr (Compact) {
      static_assert(Compact == 9);
      const int i = blockIdx.x * 128 + threadIdx.x;
      s1_encode9(s2, i, dst2, slot * H + i);
    } else {
      install_scales<5120,16>(dst2, s2, slot);
    }
  }
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, q = lane & 3;
  const int n0 = bc * 128 + warp * 32;
  const int steps = Install ? 9 : I / 128;
  auto read = [&](const uint8_t* src) {
    const uint4 a = __ldcs(reinterpret_cast<const uint4*>(src));
    if constexpr (Install)
      __stcs((uint4*)(w2_pool_ptr + size_t(slot) * kInstallBytes + (src - w2)), a);
    return a;
  };
  // Installation reads the staged S2 page while filling the compact
  // destination. Later reads of that slot use the new representation.
  const uint8_t* wr[4];
  DownScale<Install ? 0 : Compact, C2> sr[4];
  for (int t = 0; t < 4; ++t) {
    const long long tile = ((long long)it.e * H + n0 + 8 * t) / 8;
    wr[t] = w2 + tile * steps * 512 + (g * 4 + q) * 16;
    sr[t].read(s2, tile, steps, g);
  }
  const uint8_t* ha[MT][2]; const uint8_t* hsa[MT];
  for (int m = 0; m < MT; ++m) {
    for (int hh = 0; hh < 2; ++hh) {
      const int r = m * 16 + hh * 8 + g;
      ha[m][hh] = hq + (long long)(it.off + (r < it.n ? r : 0)) * I + 8 * q;
    }
    const int rs = m * 16 + (lane >> 2) + 8 * (lane & 1);
    hsa[m] = hs + (long long)(it.off + (rs < it.n ? rs : 0)) * (I / 32);
  }
  float acc[MT][4][4];
  for (int m = 0; m < MT; ++m) for (int t = 0; t < 4; ++t) for (int c = 0; c < 4; ++c) acc[m][t][c] = 0.f;
  // the next step's weights load while this step computes (MT <= 2; registers)
  constexpr bool PF = MT <= 2;
  uint4 bw[4]; uint32_t bs[4];
  for (int t = 0; t < 4; ++t) { bw[t] = read(wr[t]); bs[t] = sr[t].at(0); }
  for (int s = 0; s < steps; ++s) {
    uint4 nw[PF ? 4 : 1]; uint32_t ns[PF ? 4 : 1];
    if (PF && s + 1 < steps)
      for (int t = 0; t < 4; ++t) { nw[t] = read(wr[t] + (s + 1) * 512); ns[t] = sr[t].at(s + 1); }
    if (!PF && s > 0)
      for (int t = 0; t < 4; ++t) { bw[t] = read(wr[t] + s * 512); bs[t] = sr[t].at(s); }
    uint32_t sfa4[MT];
    for (int m = 0; m < MT; ++m) sfa4[m] = *reinterpret_cast<const uint32_t*>(hsa[m] + s * 4);
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      uint32_t a[MT][4];
      for (int m = 0; m < MT; ++m) {
        const uint2 r0 = *reinterpret_cast<const uint2*>(ha[m][0] + s * 128 + b * 32);
        const uint2 r1 = *reinterpret_cast<const uint2*>(ha[m][1] + s * 128 + b * 32);
        a_split(r0, a[m][0], a[m][2]);
        a_split(r1, a[m][1], a[m][3]);
      }
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        const uint32_t w = b == 0 ? bw[t].x : b == 1 ? bw[t].y : b == 2 ? bw[t].z : bw[t].w;
        uint32_t b0, b1;
        b_split(w, b0, b1);
        for (int m = 0; m < MT; ++m) mma_mx_bid(acc[m][t], a[m][0], a[m][1], a[m][2], a[m][3], b0, b1, sfa4[m], (uint16_t)b, bs[t], (uint16_t)b);
      }
    }
    if (PF && s + 1 < steps) for (int t = 0; t < 4; ++t) { bw[t] = nw[t]; bs[t] = ns[t]; }
  }
  for (int m = 0; m < MT; ++m)
    for (int hh = 0; hh < 2; ++hh) {
      const int r = m * 16 + hh * 8 + g;
      if (r >= it.n) continue;
      float* o = out + (long long)(it.off + r) * H + n0 + 2 * q;
      for (int t = 0; t < 4; ++t) *reinterpret_cast<float2*>(o + 8 * t) = make_float2(acc[m][t][hh * 2], acc[m][t][hh * 2 + 1]);
    }
}

// Decode/verify up_mx<MT=1, KS=8> with ZERO-extra-register w1/w3 alternating software pipeline + 16 KB tree reduction:
// Keeps <= 128 regs/thread (2 CTAs/SM) while overlapping w1(s+1) loads with w3(s) MMAs and w3(s+1) loads with w1(s+1) MMAs.
// Tree reduction cuts shared memory from 29.7 KB -> 17.4 KB (freeing L1 for activations) and reduces warp-0 serial adds 7 -> 3.
template <bool C2>
__global__ __launch_bounds__(256, 2) void up_mx_pipe(const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs, const uint8_t* __restrict__ w1_pool_ptr,
    ScaleV s1, const uint8_t* __restrict__ w3_pool_ptr, ScaleV s3, int I,
    const float* __restrict__ rw, const int* __restrict__ G, const Item* __restrict__ items, const int* __restrict__ prow,
    uint8_t* __restrict__ hq, uint8_t* __restrict__ hs, int topk) {
  pdl_entry();
  if ((int)blockIdx.y >= *G) return;
  Item it = items[blockIdx.y];
  const uint8_t* w1 = w1_pool_ptr;
  const uint8_t* w3 = w3_pool_ptr;
  if constexpr (C2) mapped_up(it, w1, s1, w3, s3);
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, q = lane & 3;
  const int j0 = blockIdx.x * 32;
  constexpr int ALL = H / 128, STEPS = ALL / 8;
  const int s0 = warp * STEPS;
  const long long tile0 = ((long long)it.e * I + j0) / 8;
  constexpr long long TSTRIDE = (long long)ALL * 512;
  const uint8_t* const w1_b = w1 + (tile0 * ALL + s0) * 512 + (g * 4 + q) * 16;
  const uint8_t* const w3_b = w3 + (tile0 * ALL + s0) * 512 + (g * 4 + q) * 16;
  SSrc sr[8];
#pragma unroll
  for (int t = 0; t < 8; ++t) sr[t] = s_src<C2>(t < 4 ? s1 : s3, tile0 + (t & 3), ALL, s0, g);
  auto ld_up_w = [&](int t, int step) -> uint4 {
    const uint8_t* base = (t < 4 ? w1_b : w3_b) + (long long)(t & 3) * TSTRIDE + step * 512;
    return __ldcs(reinterpret_cast<const uint4*>(base));
  };
  const uint8_t* xa0 = xq + (long long)(g < it.n ? prow[it.off + g] / topk : 0) * H + s0 * 128 + 8 * q;
  const uint8_t* xa1 = xq + (long long)(8 + g < it.n ? prow[it.off + 8 + g] / topk : 0) * H + s0 * 128 + 8 * q;
  const int rs = (lane >> 2) + 8 * (lane & 1);
  const uint8_t* xsa = xs + (long long)(rs < it.n ? prow[it.off + rs] / topk : 0) * (H / 32) + s0 * 4;
  float acc[8][4];
#pragma unroll
  for (int t = 0; t < 8; ++t) acc[t][0] = acc[t][1] = acc[t][2] = acc[t][3] = 0.f;
  uint4 bw[8]; uint32_t bs[8];
#pragma unroll
  for (int t = 0; t < 8; ++t) { bw[t] = ld_up_w(t, 0); bs[t] = s_word(sr[t], 0); }
#pragma unroll 1
  for (int s = 0; s < STEPS; ++s) {
    const uint32_t sfa4 = *reinterpret_cast<const uint32_t*>(xsa + s * 4);
    // Half 0: w1 (t = 0..3), then immediately prefetch w1(s+1) into bw[0..3]
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      uint32_t a0, a1, a2, a3;
      a_split(*reinterpret_cast<const uint2*>(xa0 + s * 128 + b * 32), a0, a2);
      a_split(*reinterpret_cast<const uint2*>(xa1 + s * 128 + b * 32), a1, a3);
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        const uint32_t w = b == 0 ? bw[t].x : b == 1 ? bw[t].y : b == 2 ? bw[t].z : bw[t].w;
        uint32_t b0, b1; b_split(w, b0, b1);
        mma_mx_bid(acc[t], a0, a1, a2, a3, b0, b1, sfa4, (uint16_t)b, bs[t], (uint16_t)b);
      }
    }
    if (s + 1 < STEPS) {
#pragma unroll
      for (int t = 0; t < 4; ++t) { bw[t] = ld_up_w(t, s + 1); bs[t] = s_word(sr[t], s + 1); }
    }
    // Half 1: w3 (t = 4..7) runs while w1(s+1) is in flight, then prefetch w3(s+1) into bw[4..7]
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      uint32_t a0, a1, a2, a3;
      a_split(*reinterpret_cast<const uint2*>(xa0 + s * 128 + b * 32), a0, a2);
      a_split(*reinterpret_cast<const uint2*>(xa1 + s * 128 + b * 32), a1, a3);
#pragma unroll
      for (int t = 4; t < 8; ++t) {
        const uint32_t w = b == 0 ? bw[t].x : b == 1 ? bw[t].y : b == 2 ? bw[t].z : bw[t].w;
        uint32_t b0, b1; b_split(w, b0, b1);
        mma_mx_bid(acc[t], a0, a1, a2, a3, b0, b1, sfa4, (uint16_t)b, bs[t], (uint16_t)b);
      }
    }
    if (s + 1 < STEPS) {
#pragma unroll
      for (int t = 4; t < 8; ++t) { bw[t] = ld_up_w(t, s + 1); bs[t] = s_word(sr[t], s + 1); }
    }
  }
  __shared__ float red[7][32][32];
  if (warp > 0) {
#pragma unroll
    for (int t = 0; t < 8; ++t) for (int c = 0; c < 4; ++c) red[warp - 1][t * 4 + c][lane] = acc[t][c];
  }
  __syncthreads();
  if (warp > 0) return;
#pragma unroll
  for (int w = 0; w < 7; ++w)
    for (int t = 0; t < 8; ++t) for (int c = 0; c < 4; ++c) acc[t][c] += red[w][t * 4 + c][lane];
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const int r = hh * 8 + g;
    const float wgt = r < it.n ? rw[prow[it.off + r]] : 0.f;
    float v[8], amax = 0.f;
#pragma unroll
    for (int t = 0; t < 4; ++t)
      for (int c = 0; c < 2; ++c) {
        const float gt = fminf(bf16r(acc[t][hh * 2 + c]), 10.f);
        const float up = fminf(fmaxf(bf16r(acc[4 + t][hh * 2 + c]), -10.f), 10.f);
        const float z = bf16r(gt / (1.f + expf(-gt)) * up * wgt);
        v[2 * t + c] = z; amax = fmaxf(amax, fabsf(z));
      }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    const uint32_t e = aq_scale(amax);
    if (r < it.n) {
      uint8_t* hr = hq + (long long)(it.off + r) * I + j0 + 2 * q;
#pragma unroll
      for (int t = 0; t < 4; ++t)
        *reinterpret_cast<uint16_t*>(hr + 8 * t) = (uint16_t)aq_byte(v[2 * t], e) | ((uint16_t)aq_byte(v[2 * t + 1], e) << 8);
      if (q == 0) hs[(long long)(it.off + r) * (I / 32) + j0 / 32] = (uint8_t)e;
    }
  }
}

// Decode/verify down_mx<MT=1> with ZERO-extra-register half-split software pipeline:
// Drops nw[4]+ns[4] (20 regs) -> <= 96 regs/thread -> 5-6 CTAs/SM occupancy while hiding LPDDR5X latency!
template <bool C2>
__global__ __launch_bounds__(128, 5) void down_mx_pipe(const uint8_t* __restrict__ hq, const uint8_t* __restrict__ hs, const uint8_t* __restrict__ w2_pool_ptr,
    ScaleV s2, int I, const int* __restrict__ G, const Item* __restrict__ items, float* __restrict__ out) {
  pdl_entry();
  const int bi = blockIdx.y, bc = blockIdx.x;
  if (bi >= *G) return;
  Item it = items[bi];
  const uint8_t* w2 = w2_pool_ptr;
  if constexpr (C2) mapped_down(it, w2, s2);
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, q = lane & 3;
  const int n0 = bc * 128 + warp * 32;
  const int steps = I / 128;
  const long long tile0 = ((long long)it.e * H + n0) / 8;
  const long long tstride = (long long)steps * 512;
  const uint8_t* const w2_b = w2 + tile0 * tstride + (g * 4 + q) * 16;
  SSrc sr[4];
#pragma unroll
  for (int t = 0; t < 4; ++t) sr[t] = s_src<C2>(s2, tile0 + t, steps, 0, g);
  auto ld_dn_w = [&](int t, int step) -> uint4 {
    return __ldcs(reinterpret_cast<const uint4*>(w2_b + (long long)t * tstride + step * 512));
  };
  const uint8_t* ha0 = hq + (long long)(it.off + (g < it.n ? g : 0)) * I + 8 * q;
  const uint8_t* ha1 = hq + (long long)(it.off + (8 + g < it.n ? 8 + g : 0)) * I + 8 * q;
  const int rs = (lane >> 2) + 8 * (lane & 1);
  const uint8_t* hsa = hs + (long long)(it.off + (rs < it.n ? rs : 0)) * (I / 32);
  float acc[4][4];
#pragma unroll
  for (int t = 0; t < 4; ++t) acc[t][0] = acc[t][1] = acc[t][2] = acc[t][3] = 0.f;
  uint4 bw[4]; uint32_t bs[4];
#pragma unroll
  for (int t = 0; t < 4; ++t) { bw[t] = ld_dn_w(t, 0); bs[t] = s_word(sr[t], 0); }
  for (int s = 0; s < steps; ++s) {
    const uint32_t sfa4 = *reinterpret_cast<const uint32_t*>(hsa + s * 4);
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      uint32_t a0, a1, a2, a3;
      a_split(*reinterpret_cast<const uint2*>(ha0 + s * 128 + b * 32), a0, a2);
      a_split(*reinterpret_cast<const uint2*>(ha1 + s * 128 + b * 32), a1, a3);
#pragma unroll
      for (int t = 0; t < 2; ++t) {
        const uint32_t w = b == 0 ? bw[t].x : b == 1 ? bw[t].y : b == 2 ? bw[t].z : bw[t].w;
        uint32_t b0, b1; b_split(w, b0, b1);
        mma_mx_bid(acc[t], a0, a1, a2, a3, b0, b1, sfa4, (uint16_t)b, bs[t], (uint16_t)b);
      }
    }
    if (s + 1 < steps) {
#pragma unroll
      for (int t = 0; t < 2; ++t) { bw[t] = ld_dn_w(t, s + 1); bs[t] = s_word(sr[t], s + 1); }
    }
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      uint32_t a0, a1, a2, a3;
      a_split(*reinterpret_cast<const uint2*>(ha0 + s * 128 + b * 32), a0, a2);
      a_split(*reinterpret_cast<const uint2*>(ha1 + s * 128 + b * 32), a1, a3);
#pragma unroll
      for (int t = 2; t < 4; ++t) {
        const uint32_t w = b == 0 ? bw[t].x : b == 1 ? bw[t].y : b == 2 ? bw[t].z : bw[t].w;
        uint32_t b0, b1; b_split(w, b0, b1);
        mma_mx_bid(acc[t], a0, a1, a2, a3, b0, b1, sfa4, (uint16_t)b, bs[t], (uint16_t)b);
      }
    }
    if (s + 1 < steps) {
#pragma unroll
      for (int t = 2; t < 4; ++t) { bw[t] = ld_dn_w(t, s + 1); bs[t] = s_word(sr[t], s + 1); }
    }
  }
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const int r = hh * 8 + g;
    if (r >= it.n) continue;
    float* o = out + (long long)(it.off + r) * H + n0 + 2 * q;
#pragma unroll
    for (int t = 0; t < 4; ++t) *reinterpret_cast<float2*>(o + 8 * t) = make_float2(acc[t][hh * 2], acc[t][hh * 2 + 1]);
  }
}

// (columns [c0, c0 + hn) of y; out holds those columns of every pair, hn per row; P = __nv_bfloat16: the pairs rounded
// to BF16 by down_gemm, DS41_MOE_PAIR_BF16)
__device__ __forceinline__ float4 ld_pair4(const float* p) { return *reinterpret_cast<const float4*>(p); }
__device__ __forceinline__ float4 ld_pair4(const __nv_bfloat16* p) {
  const uint2 u = *reinterpret_cast<const uint2*>(p);
  const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x)), b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
  return make_float4(a.x, a.y, b.x, b.y);
}
template <class P>
__global__ void combine_kernel(const P* __restrict__ out, const int* __restrict__ pairmap, const float* __restrict__ add,
                               float* __restrict__ y, int R, int topk, int c0, int hn) {
  pdl_entry();
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (long long)R * (hn / 4)) return;
  const int r = (int)(i / (hn / 4)), c = c0 + (int)(i % (hn / 4)) * 4;
  float4 acc = add ? *reinterpret_cast<const float4*>(add + (long long)r * H + c) : make_float4(0.f, 0.f, 0.f, 0.f);
  float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
  for (int k = 0; k < topk; ++k) {
    const int pm = pairmap[r * topk + k];
    if (pm < 0) continue;
    const float4 v = ld_pair4(out + (long long)pm * hn + (c - c0));
    s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w;
  }
  acc.x += s.x; acc.y += s.y; acc.z += s.z; acc.w += s.w;
  *reinterpret_cast<float4*>(y + (long long)r * H + c) = acc;
}
template <class P>
__global__ void combine_kernel_b16(const P* __restrict__ out, const int* __restrict__ pairmap, const float* __restrict__ add,
                                   __nv_bfloat16* __restrict__ y, int R, int topk, int c0, int hn) {
  pdl_entry();
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (long long)R * (hn / 4)) return;
  const int r = (int)(i / (hn / 4)), c = c0 + (int)(i % (hn / 4)) * 4;
  float4 acc = add ? *reinterpret_cast<const float4*>(add + (long long)r * H + c) : make_float4(0.f, 0.f, 0.f, 0.f);
  float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
  for (int k = 0; k < topk; ++k) {
    const int pm = pairmap[r * topk + k];
    if (pm < 0) continue;
    const float4 v = ld_pair4(out + (long long)pm * hn + (c - c0));
    s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w;
  }
  acc.x += s.x; acc.y += s.y; acc.z += s.z; acc.w += s.w;
  const __nv_bfloat162 b0 = __floats2bfloat162_rn(acc.x, acc.y);
  const __nv_bfloat162 b1 = __floats2bfloat162_rn(acc.z, acc.w);
  uint2 u;
  u.x = *reinterpret_cast<const uint32_t*>(&b0);
  u.y = *reinterpret_cast<const uint32_t*>(&b1);
  *reinterpret_cast<uint2*>(y + (long long)r * H + c) = u;
}

// act_quant of BF16 rows into E4M3 bytes + UE8M0 bytes per 32 (one warp per block of 32)
__global__ void act_quant_fp8_kernel(const __nv_bfloat16* __restrict__ x, uint8_t* __restrict__ q, uint8_t* __restrict__ s, long long blocks) {
  pdl_entry();
  const long long b = (long long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (b >= blocks) return;
  const float v = __bfloat162float(x[b * 32 + lane]);
  float a = fabsf(v);
  for (int o = 16; o; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
  const uint32_t e = aq_scale(a);
  q[b * 32 + lane] = aq_byte(v, e);
  if (lane == 0) s[b] = (uint8_t)e;
}

// act_quant of rows stored as E4M3 bytes + E8M0 bytes per 32 (the engram tables): the value is the stored byte times
// the scale built from its exponent bits (ops::e8m0: byte 0 gives 0), rounded to BF16 as engram::upload's dequantize
// did, then act_quant_fp8_kernel's scale and byte. The prefill GEMM gets the operands act_quant gives the dequantized
// BF16 rows, without that FP32 / BF16 round trip through memory (26 MB read + written per 4K-token engram layer
// instead of ~450 MB).
__device__ __forceinline__ void requant_group(const uint8_t* wq, const uint8_t* ws, long long src,
                                                 uint8_t* q, uint8_t* s, long long b, int lane) {
  __nv_fp8_e4m3 f;
  f.__x = wq[src * 32 + lane];
  const float v = __bfloat162float(__float2bfloat16((float)f * __uint_as_float((uint32_t)ws[src] << 23)));
  float a = fabsf(v);
  for (int o = 16; o; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
  const uint32_t e = aq_scale(a);
  q[b * 32 + lane] = aq_byte(v, e);
  if (lane == 0) s[b] = (uint8_t)e;
}
__global__ void requant_fp8_kernel(const uint8_t* __restrict__ wq, const uint8_t* __restrict__ ws, uint8_t* __restrict__ q,
                                   uint8_t* __restrict__ s, long long blocks) {
  pdl_entry();
  const long long b = (long long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (b >= blocks) return;
  requant_group(wq, ws, b, q, s, b, lane);
}
struct EngramShards {
  const uint8_t *w[3], *s[3];
};

// Each block consumes one packed row. Index bytes and eight E8M0 groups
// come from the same immutable reply. Never materialize an expanded input.
__global__ void requant_shards_kernel(EngramShards d, const uint32_t* __restrict__ rows, uint8_t* __restrict__ q,
                                      uint8_t* __restrict__ s) {
  pdl_entry();
  const uint32_t v = rows[blockIdx.x];
  const unsigned int owner = v >> 28;
  const long long src = (long long)(v & 0x0fffffff) * 8 + (threadIdx.x >> 5);
  const long long b = (long long)blockIdx.x * 8 + (threadIdx.x >> 5);
  // Fixed-index pointer selection keeps the small descriptor in parameters.
  const auto w = owner == 0 ? d.w[0] : (owner == 1 ? d.w[1] : d.w[2]);
  const auto sc = owner == 0 ? d.s[0] : (owner == 1 ? d.s[1] : d.s[2]);
  requant_group(w, sc, src, q, s, b, threadIdx.x & 31);
}

// rows per work item: 16 for decode / verify, 32 otherwise

// ---- FP8 GEMM on the block-scaled MMA (prefill linears): y [M, N] FP32 = A . W^T with A E4M3 [M, K] + UE8M0 [M, K/32]
// (act_quant of the input) and W E4M3 [N, K] + E8M0 per 32x32 block [ceil(N/32), K/32] (the checkpoint's FP8 linears).
// CTA 128 x 128, 8 warps as 2 (M) x 4 (N), warp 64 x 32 = 4 m16 x 4 n8 tiles; K in steps of 64 (two scale blocks)
// through shared memory, cp.async double-buffered. Per 32-block the same even / odd K split as the experts (A and B
// bytes through __byte_perm), so every product and scale is exact; FP32 accumulation.
__device__ __forceinline__ void mma_e4(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1,
                                       uint32_t sfa, uint32_t sfb) {
  asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
               "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
                 "r"(sfa), "h"((uint16_t)0), "h"((uint16_t)0), "r"(sfb), "h"((uint16_t)0), "h"((uint16_t)0));
}
__device__ __forceinline__ void cp16(void* smem, const void* g, bool ok) {
  const unsigned a = (unsigned)__cvta_generic_to_shared(smem);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(a), "l"(g), "r"(ok ? 16 : 0));
}
constexpr int GM = 128, GN = 128, GK = 64, GP = GK + 16;   // tile, K step, padded smem row (bytes)
// B16: y is BF16 (each FP32 sum rounded to nearest, as converting the FP32 output afterwards: same bits, one pass less)
template <bool B16>
__global__ __launch_bounds__(256) void fp8_gemm_mx(const uint8_t* __restrict__ aq, const uint8_t* __restrict__ as_,
    const uint8_t* __restrict__ w, const uint8_t* __restrict__ ws, void* __restrict__ yv, int M, int N, int K) {
  float* y = reinterpret_cast<float*>(yv);
  __shared__ __align__(16) uint8_t sa[2][GM * GP], sb[2][GN * GP];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, q = lane & 3;
  const int wm = warp >> 2, wn = warp & 3;
  const int m0 = blockIdx.x * GM, n0 = blockIdx.y * GN;
  const int nk = K / GK, kb = K / 32;
  auto load = [&](int stage, int k0) {
    // 128 rows x 64 bytes per operand = 512 chunks of 16 bytes: 2 per thread each
    for (int i = tid; i < GM * GK / 16; i += 256) {
      const int r = i >> 2, c = (i & 3) * 16;
      const int gm = m0 + r, gn = n0 + r;
      cp16(&sa[stage][r * GP + c], aq + (long long)(gm < M ? gm : 0) * K + k0 + c, gm < M);
      cp16(&sb[stage][r * GP + c], w + (long long)(gn < N ? gn : 0) * K + k0 + c, gn < N);
    }
    asm volatile("cp.async.commit_group;\n");
  };
  float acc[4][4][4];
  for (int a = 0; a < 4; ++a) for (int b = 0; b < 4; ++b) for (int c = 0; c < 4; ++c) acc[a][b][c] = 0.f;
  // this lane's scale rows / columns
  int arow[4]; for (int mt = 0; mt < 4; ++mt) arow[mt] = min(m0 + wm * 64 + mt * 16 + (lane >> 2) + 8 * (lane & 1), M - 1);
  int bcol[4]; for (int nt = 0; nt < 4; ++nt) bcol[nt] = min(n0 + wn * 32 + nt * 8 + (lane >> 2), N - 1);
  load(0, 0);
  for (int ks = 0; ks < nk; ++ks) {
    const int st = ks & 1;
    if (ks + 1 < nk) { load(st ^ 1, (ks + 1) * GK); asm volatile("cp.async.wait_group 1;\n"); }
    else asm volatile("cp.async.wait_group 0;\n");
    __syncthreads();
#pragma unroll
    for (int b = 0; b < 2; ++b) {
      const int kblk = ks * 2 + b;
      uint32_t a[4][4];
      for (int mt = 0; mt < 4; ++mt) {
        const uint8_t* p0 = &sa[st][(wm * 64 + mt * 16 + g) * GP + b * 32 + 8 * q];
        const uint2 r0 = *reinterpret_cast<const uint2*>(p0), r1 = *reinterpret_cast<const uint2*>(p0 + 8 * GP);
        a_split(r0, a[mt][0], a[mt][2]);
        a_split(r1, a[mt][1], a[mt][3]);
      }
      uint32_t sfa[4]; for (int mt = 0; mt < 4; ++mt) sfa[mt] = __ldg(as_ + (long long)arow[mt] * kb + kblk);
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const uint2 rb = *reinterpret_cast<const uint2*>(&sb[st][(wn * 32 + nt * 8 + g) * GP + b * 32 + 8 * q]);
        uint32_t b0, b1;
        a_split(rb, b0, b1);
        const uint32_t sfb = __ldg(ws + (long long)(bcol[nt] >> 5) * kb + kblk);
        for (int mt = 0; mt < 4; ++mt) mma_e4(acc[mt][nt], a[mt][0], a[mt][1], a[mt][2], a[mt][3], b0, b1, sfa[mt], sfb);
      }
    }
    __syncthreads();
  }
  for (int mt = 0; mt < 4; ++mt)
    for (int hh = 0; hh < 2; ++hh) {
      const int r = m0 + wm * 64 + mt * 16 + hh * 8 + g;
      if (r >= M) continue;
      for (int nt = 0; nt < 4; ++nt) {
        const int c = n0 + wn * 32 + nt * 8 + 2 * q;
        if (c < N) {
          if (B16) *reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<__nv_bfloat16*>(yv) + (long long)r * N + c) = __floats2bfloat162_rn(acc[mt][nt][hh * 2], acc[mt][nt][hh * 2 + 1]);
          else *reinterpret_cast<float2*>(y + (long long)r * N + c) = make_float2(acc[mt][nt][hh * 2], acc[mt][nt][hh * 2 + 1]);
        }
      }
    }
}

// fp8_gemm_mx with the same MMA sequence per output (32-blocks in K order, the same fragments and scales: bitwise
// equal) and: the scales one K step ahead in registers (two adjacent UE8M0 bytes per row / column block in one 16-bit
// load; fp8_gemm_mx reads them from global memory per 32-block inside the MMA loop, B's once per n tile though all of a
// warp's 32 columns share one), one barrier per K step (load the next step after the barrier that ends the previous
// step's reads), a warp tile of 64 x 8 NT (WMW x WNW warps).
template <bool B16, int WMW, int WNW, int NT>
__global__ __launch_bounds__(32 * WMW * WNW) void fp8_gemm_mx2(const uint8_t* __restrict__ aq, const uint8_t* __restrict__ as_,
    const uint8_t* __restrict__ w, const uint8_t* __restrict__ ws, void* __restrict__ yv, int M, int N, int K) {
  constexpr int BM = 64 * WMW, BN = 8 * NT * WNW, NTH = 32 * WMW * WNW, NB = NT / 4;   // NB: 32-col scale blocks per warp
  __shared__ __align__(16) uint8_t sa[2][BM * GP], sb[2][BN * GP];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, q = lane & 3;
  const int wm = warp / WNW, wn = warp % WNW;
  const int m0 = blockIdx.x * BM, n0 = blockIdx.y * BN;
  const int nk = K / GK, kb = K / 32;
  auto load = [&](int stage, int k0) {
    for (int i = tid; i < BM * GK / 16; i += NTH) {
      const int r = i >> 2, c = (i & 3) * 16, gm = m0 + r;
      cp16(&sa[stage][r * GP + c], aq + (long long)(gm < M ? gm : 0) * K + k0 + c, gm < M);
    }
    for (int i = tid; i < BN * GK / 16; i += NTH) {
      const int r = i >> 2, c = (i & 3) * 16, gn = n0 + r;
      cp16(&sb[stage][r * GP + c], w + (long long)(gn < N ? gn : 0) * K + k0 + c, gn < N);
    }
    asm volatile("cp.async.commit_group;\n");
  };
  float acc[4][NT][4];
#pragma unroll
  for (int a = 0; a < 4; ++a)
#pragma unroll
    for (int b = 0; b < NT; ++b)
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[a][b][c] = 0.f;
  const uint16_t* pa[4];
#pragma unroll
  for (int mt = 0; mt < 4; ++mt) pa[mt] = reinterpret_cast<const uint16_t*>(as_ + (long long)min(m0 + wm * 64 + mt * 16 + g + 8 * (lane & 1), M - 1) * kb);
  const uint16_t* pb[NB];
#pragma unroll
  for (int j = 0; j < NB; ++j) pb[j] = reinterpret_cast<const uint16_t*>(ws + (long long)(min(n0 + wn * 8 * NT + j * 32 + g, N - 1) >> 5) * kb);
  uint16_t ca[4], cb[NB];
#pragma unroll
  for (int mt = 0; mt < 4; ++mt) ca[mt] = __ldg(pa[mt]);
#pragma unroll
  for (int j = 0; j < NB; ++j) cb[j] = __ldg(pb[j]);
  load(0, 0);
  for (int ks = 0; ks < nk; ++ks) {
    const int st = ks & 1;
    asm volatile("cp.async.wait_group 0;\n");
    __syncthreads();
    if (ks + 1 < nk) load(st ^ 1, (ks + 1) * GK);
    uint16_t na[4], nb[NB];
    const int kn = ks + 1 < nk ? ks + 1 : ks;
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) na[mt] = __ldg(pa[mt] + kn);
#pragma unroll
    for (int j = 0; j < NB; ++j) nb[j] = __ldg(pb[j] + kn);
#pragma unroll
    for (int b = 0; b < 2; ++b) {
      uint32_t a[4][4];
#pragma unroll
      for (int mt = 0; mt < 4; ++mt) {
        const uint8_t* p0 = &sa[st][(wm * 64 + mt * 16 + g) * GP + b * 32 + 8 * q];
        const uint2 r0 = *reinterpret_cast<const uint2*>(p0), r1 = *reinterpret_cast<const uint2*>(p0 + 8 * GP);
        a_split(r0, a[mt][0], a[mt][2]);
        a_split(r1, a[mt][1], a[mt][3]);
      }
      uint32_t sfa[4];
#pragma unroll
      for (int mt = 0; mt < 4; ++mt) sfa[mt] = (ca[mt] >> (8 * b)) & 0xFF;
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        const uint2 rb = *reinterpret_cast<const uint2*>(&sb[st][(wn * 8 * NT + nt * 8 + g) * GP + b * 32 + 8 * q]);
        uint32_t b0, b1;
        a_split(rb, b0, b1);
        const uint32_t sfb = (cb[nt / 4] >> (8 * b)) & 0xFF;
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) mma_e4(acc[mt][nt], a[mt][0], a[mt][1], a[mt][2], a[mt][3], b0, b1, sfa[mt], sfb);
      }
    }
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) ca[mt] = na[mt];
#pragma unroll
    for (int j = 0; j < NB; ++j) cb[j] = nb[j];
  }
#pragma unroll
  for (int mt = 0; mt < 4; ++mt)
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const int r = m0 + wm * 64 + mt * 16 + hh * 8 + g;
      if (r >= M) continue;
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        const int c = n0 + wn * 8 * NT + nt * 8 + 2 * q;
        if (c < N) {
          if (B16) *reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<__nv_bfloat16*>(yv) + (long long)r * N + c) = __floats2bfloat162_rn(acc[mt][nt][hh * 2], acc[mt][nt][hh * 2 + 1]);
          else *reinterpret_cast<float2*>(reinterpret_cast<float*>(yv) + (long long)r * N + c) = make_float2(acc[mt][nt][hh * 2], acc[mt][nt][hh * 2 + 1]);
        }
      }
    }
}
// fp8_gemm_mx2 (the same MMA sequence per output: bitwise equal) with the operand rows PB bytes apart in shared memory
// and NS stages (dynamic shared memory). fp8_gemm_mx2's 80-byte rows (GP): the 64-bit fragment loads of a half warp
// (rows g = 0..3, 8 bytes at 8 q) fall on 4-byte banks 20 g + 2 q + {0, 1}, so rows 0 and 3 share banks 0-3 (two-way
// conflicts); 96-byte rows (banks 24 g + ..) are conflict-free.
// PB == 0: 64-byte rows (no padding) with the 16-byte chunks of rows with bit 1 set swapped in pairs (chunk ^ 2): a half
// warp's rows g = 0..3 then cover banks 0-7, 16-23, 8-15, 24-31 (conflict-free), a third less shared memory than 96.
template <bool B16, int WMW, int WNW, int NT, int NS, int PB>
__global__ __launch_bounds__(32 * WMW * WNW) void fp8_gemm_mx3(const uint8_t* __restrict__ aq, const uint8_t* __restrict__ as_,
    const uint8_t* __restrict__ w, const uint8_t* __restrict__ ws, void* __restrict__ yv, int M, int N, int K, int lda, int ldy, int panel) {
  constexpr int BM = 64 * WMW, BN = 8 * NT * WNW, NTH = 32 * WMW * WNW, NB = NT / 4, RB = PB ? PB : GK;
  // (grouped calls, blockIdx.z = group g: A columns [g K, +K) of rows lda bytes apart, weight g's [N, K] block, output
  // columns [g N, +N) of rows ldy apart; one group: lda = K, ldy = N)
  {
    const int gz = blockIdx.z;
    aq += (long long)gz * K; as_ += (long long)gz * (K / 32); w += (long long)gz * N * K; ws += (long long)gz * (N / 32) * (K / 32);
    yv = B16 ? (void*)(reinterpret_cast<__nv_bfloat16*>(yv) + (long long)gz * N) : (void*)(reinterpret_cast<float*>(yv) + (long long)gz * N);
  }
  // byte offset of (row r, byte c of the K step) in a stage
  auto at = [](int r, int c) { return PB ? r * PB + c : r * GK + ((((c >> 4) ^ (((r >> 1) & 1) << 1))) << 4) + (c & 15); };
  extern __shared__ __align__(16) uint8_t g3_smem[];
  uint8_t* const sa0 = g3_smem;                     // [NS][BM * RB]
  uint8_t* const sb0 = g3_smem + NS * BM * RB;      // [NS][BN * RB]
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, q = lane & 3;
  const int wm = warp / WNW, wn = warp % WNW;
  int bx = blockIdx.x, by = blockIdx.y;
  if (panel > 1) {
    const int gm = gridDim.x, gn = gridDim.y;
    const int lin = by * gm + bx;
    const int p0 = (lin / (gm * panel)) * panel;
    const int pw = min(panel, gn - p0);
    const int rem = lin - p0 * gm;
    by = p0 + (rem % pw);
    bx = rem / pw;
  }
  const int m0 = bx * BM, n0 = by * BN;
  const int nk = K / GK, kb = K / 32;
  auto load = [&](int stage, int k0) {
    uint8_t* sa = sa0 + stage * BM * RB;
    uint8_t* sb = sb0 + stage * BN * RB;
    for (int i = tid; i < BM * GK / 16; i += NTH) {
      const int r = i >> 2, c = (i & 3) * 16, gm = m0 + r;
      cp16(&sa[at(r, c)], aq + (long long)(gm < M ? gm : 0) * lda + k0 + c, gm < M);
    }
    for (int i = tid; i < BN * GK / 16; i += NTH) {
      const int r = i >> 2, c = (i & 3) * 16, gn = n0 + r;
      cp16(&sb[at(r, c)], w + (long long)(gn < N ? gn : 0) * K + k0 + c, gn < N);
    }
  };
  float acc[4][NT][4];
#pragma unroll
  for (int a = 0; a < 4; ++a)
#pragma unroll
    for (int b = 0; b < NT; ++b)
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[a][b][c] = 0.f;
  const uint16_t* pa[4];
#pragma unroll
  for (int mt = 0; mt < 4; ++mt) pa[mt] = reinterpret_cast<const uint16_t*>(as_ + (long long)min(m0 + wm * 64 + mt * 16 + g + 8 * (lane & 1), M - 1) * (lda / 32));
  const uint16_t* pb[NB];
#pragma unroll
  for (int j = 0; j < NB; ++j) pb[j] = reinterpret_cast<const uint16_t*>(ws + (long long)(min(n0 + wn * 8 * NT + j * 32 + g, N - 1) >> 5) * kb);
  uint16_t ca[4], cb[NB];
#pragma unroll
  for (int mt = 0; mt < 4; ++mt) ca[mt] = __ldg(pa[mt]);
#pragma unroll
  for (int j = 0; j < NB; ++j) cb[j] = __ldg(pb[j]);
#pragma unroll
  for (int s = 0; s < NS - 1; ++s) { if (s < nk) load(s, s * GK); asm volatile("cp.async.commit_group;\n"); }
  for (int ks = 0; ks < nk; ++ks) {
    const int st = ks % NS;
    asm volatile("cp.async.wait_group %0;\n" :: "n"(NS - 2) : "memory");
    __syncthreads();
    if (ks + NS - 1 < nk) load((ks + NS - 1) % NS, (ks + NS - 1) * GK);
    asm volatile("cp.async.commit_group;\n");
    const uint8_t* sa = sa0 + st * BM * RB;
    const uint8_t* sb = sb0 + st * BN * RB;
    uint16_t na[4], nb[NB];
    const int kn = ks + 1 < nk ? ks + 1 : ks;
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) na[mt] = __ldg(pa[mt] + kn);
#pragma unroll
    for (int j = 0; j < NB; ++j) nb[j] = __ldg(pb[j] + kn);
#pragma unroll
    for (int b = 0; b < 2; ++b) {
      uint32_t a[4][4];
#pragma unroll
      for (int mt = 0; mt < 4; ++mt) {
        const int ra = wm * 64 + mt * 16 + g;   // (ra + 8: the same swizzle)
        const uint2 r0 = *reinterpret_cast<const uint2*>(&sa[at(ra, b * 32 + 8 * q)]), r1 = *reinterpret_cast<const uint2*>(&sa[at(ra + 8, b * 32 + 8 * q)]);
        a_split(r0, a[mt][0], a[mt][2]);
        a_split(r1, a[mt][1], a[mt][3]);
      }
      uint32_t sfa[4];
#pragma unroll
      for (int mt = 0; mt < 4; ++mt) sfa[mt] = (ca[mt] >> (8 * b)) & 0xFF;
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        const uint2 rb = *reinterpret_cast<const uint2*>(&sb[at(wn * 8 * NT + nt * 8 + g, b * 32 + 8 * q)]);
        uint32_t b0, b1;
        a_split(rb, b0, b1);
        const uint32_t sfb = (cb[nt / 4] >> (8 * b)) & 0xFF;
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) mma_e4(acc[mt][nt], a[mt][0], a[mt][1], a[mt][2], a[mt][3], b0, b1, sfa[mt], sfb);
      }
    }
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) ca[mt] = na[mt];
#pragma unroll
    for (int j = 0; j < NB; ++j) cb[j] = nb[j];
  }
  asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#pragma unroll
  for (int mt = 0; mt < 4; ++mt)
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const int r = m0 + wm * 64 + mt * 16 + hh * 8 + g;
      if (r >= M) continue;
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        const int c = n0 + wn * 8 * NT + nt * 8 + 2 * q;
        if (c < N) {
          if (B16) *reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<__nv_bfloat16*>(yv) + (long long)r * ldy + c) = __floats2bfloat162_rn(acc[mt][nt][hh * 2], acc[mt][nt][hh * 2 + 1]);
          else *reinterpret_cast<float2*>(reinterpret_cast<float*>(yv) + (long long)r * ldy + c) = make_float2(acc[mt][nt][hh * 2], acc[mt][nt][hh * 2 + 1]);
        }
      }
    }
}
template <int WMW, int WNW, int NT, int NS, int PB>
int launch_g3(const void* aq, const void* as_, const void* w, const void* ws, void* y, int M, int N, int K, int bf16out, cudaStream_t st, int groups = 1) {
  constexpr int BM = 64 * WMW, BN = 8 * NT * WNW, SM = NS * (BM + BN) * (PB ? PB : GK);
  static const bool attr = cudaFuncSetAttribute(fp8_gemm_mx3<true, WMW, WNW, NT, NS, PB>, cudaFuncAttributeMaxDynamicSharedMemorySize, SM) == cudaSuccess &&
                           cudaFuncSetAttribute(fp8_gemm_mx3<false, WMW, WNW, NT, NS, PB>, cudaFuncAttributeMaxDynamicSharedMemorySize, SM) == cudaSuccess;
  if (!attr) return 3;
  static const int g3_panel = std::getenv("DS41_G3_SWIZZLE") ? std::atoi(std::getenv("DS41_G3_SWIZZLE")) : 4;
  const dim3 gr((M + BM - 1) / BM, (N + BN - 1) / BN, groups);
  if (bf16out) fp8_gemm_mx3<true, WMW, WNW, NT, NS, PB><<<gr, 32 * WMW * WNW, SM, st>>>((const uint8_t*)aq, (const uint8_t*)as_, (const uint8_t*)w, (const uint8_t*)ws, y, M, N, K, groups * K, groups * N, g3_panel);
  else fp8_gemm_mx3<false, WMW, WNW, NT, NS, PB><<<gr, 32 * WMW * WNW, SM, st>>>((const uint8_t*)aq, (const uint8_t*)as_, (const uint8_t*)w, (const uint8_t*)ws, y, M, N, K, groups * K, groups * N, g3_panel);
  return (int)cudaGetLastError();
}


__device__ __forceinline__ void mma_e4_bid(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                           uint32_t b0, uint32_t b1,
                                           uint32_t sfa, uint16_t bid_a, uint32_t sfb, uint16_t bid_b) {
  asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
               "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
                 "r"(sfa), "h"(bid_a), "h"((uint16_t)0), "r"(sfb), "h"(bid_b), "h"((uint16_t)0));
}
__device__ __forceinline__ void ldsm_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
  const uint32_t addr = (uint32_t)__cvta_generic_to_shared(smem_ptr);
  asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

// Division by a normal power of two is exact exponent adjustment.
// Keep aq_byte for any exceptional scale and original NaN saturation.
__device__ __forceinline__ uint16_t woa_pair_bytes(float x, float y, uint32_t e) {
  if (e == 0 || e >= 254)
    return uint16_t(aq_byte(x,e)) | (uint16_t(aq_byte(y,e)) << 8);
  const float inv = __uint_as_float((254u - e) << 23);
  const float a = fminf(fmaxf(x * inv, -448.f), 448.f);
  const float b = fminf(fmaxf(y * inv, -448.f), 448.f);
  return __nv_fp8x2_e4m3(make_float2(a,b)).__x;
}

// fp8_gemm_mx4: BK=128 swizzled SMEM + ldmatrix.x4 + hardware UE8M0 scale byte selector (K % 128 == 0).
// OUT: 0 FP32, 1 BF16, 2 MXFP8 (E4M3 in yv, UE8M0 per 32 columns in ysc, row stride ldy): the BF16 result's act_quant,
// bitwise act_quant_fp8 of OUT = 1 (a warp's 8 NT columns hold whole 32-blocks: NT % 4 == 0)
template <int OUT, int WMW, int WNW, int MT, int NT, int NS, bool WOA = false>
__global__ __launch_bounds__(32 * WMW * WNW) void fp8_gemm_mx4(const uint8_t* __restrict__ aq, const uint8_t* __restrict__ as_,
    const uint8_t* __restrict__ w, const uint8_t* __restrict__ ws, void* __restrict__ yv, uint8_t* __restrict__ ysc, int M, int N, int K, int lda, int ldy, int panel) {
  // Whole 1024-column groups. M is still the real row count, including
  // TP3 shards with a partial final tile. Do not pad or change K order.
  if constexpr (WOA) {
    static_assert(OUT == 2 && 1024 % (8 * NT * WNW) == 0);
    K = 4096;
    N = 1024;
  }
  constexpr int BK = 128, BM = 16 * MT * WMW, BN = 8 * NT * WNW, NTH = 32 * WMW * WNW, NB = (NT + 3) / 4;
  {
    const int gz = blockIdx.z;
    aq += (long long)gz * K; as_ += (long long)gz * (K / 32); w += (long long)gz * N * K; ws += (long long)gz * (N / 32) * (K / 32);
    yv = OUT == 2 ? (void*)(reinterpret_cast<uint8_t*>(yv) + (long long)gz * N)
       : OUT == 1 ? (void*)(reinterpret_cast<__nv_bfloat16*>(yv) + (long long)gz * N) : (void*)(reinterpret_cast<float*>(yv) + (long long)gz * N);
    if (OUT == 2) ysc += (long long)gz * (N / 32);
  }
  auto at128 = [](int r, int c) { return r * 128 + ((((c >> 4) ^ (r & 7)) << 4)); };
  extern __shared__ __align__(16) uint8_t g4_smem[];
  uint8_t* const sa0 = g4_smem;
  uint8_t* const sb0 = g4_smem + NS * BM * BK;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, q = lane & 3;
  const int wm = warp / WNW, wn = warp % WNW;
  int bx = blockIdx.x, by = blockIdx.y;
  if (panel > 1) {
    const int gm = gridDim.x, gn = gridDim.y;
    const int lin = by * gm + bx;
    const int p0 = (lin / (gm * panel)) * panel;
    const int pw = min(panel, gn - p0);
    const int rem = lin - p0 * gm;
    by = p0 + (rem % pw);
    bx = rem / pw;
  }
  const int m0 = bx * BM, n0 = by * BN;
  const int nk = K / BK, kb = K / 32;
  auto load = [&](int stage, int k0) {
    uint8_t* sa = sa0 + stage * BM * BK;
    uint8_t* sb = sb0 + stage * BN * BK;
    for (int i = tid; i < BM * (BK / 16); i += NTH) {
      const int r = i >> 3, c = (i & 7) << 4, gm = m0 + r;
      cp16(&sa[at128(r, c)], aq + (long long)(gm < M ? gm : 0) * lda + k0 + c, gm < M);
    }
    for (int i = tid; i < BN * (BK / 16); i += NTH) {
      const int r = i >> 3, c = (i & 7) << 4, gn = n0 + r;
      if constexpr (WOA) cp16(&sb[at128(r, c)], w + (long long)gn * K + k0 + c, true);
      else cp16(&sb[at128(r, c)], w + (long long)(gn < N ? gn : 0) * K + k0 + c, gn < N);
    }
  };
  float acc[MT][NT][4];
#pragma unroll
  for (int a = 0; a < MT; ++a)
#pragma unroll
    for (int b = 0; b < NT; ++b)
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[a][b][c] = 0.f;
  const uint32_t* pa[MT];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) pa[mt] = reinterpret_cast<const uint32_t*>(as_ + (long long)min(m0 + wm * (16 * MT) + mt * 16 + g + 8 * (lane & 1), M - 1) * (lda / 32));
  const uint32_t* pb[NB];
#pragma unroll
  for (int j = 0; j < NB; ++j) pb[j] = reinterpret_cast<const uint32_t*>(ws + (long long)(min(n0 + wn * (8 * NT) + j * 32 + g, N - 1) >> 5) * kb);
  uint32_t ca[MT], cb[NB];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) ca[mt] = __ldg(pa[mt]);
#pragma unroll
  for (int j = 0; j < NB; ++j) cb[j] = __ldg(pb[j]);
  const int la_m = lane & 15, la_k = ((lane >> 4) & 1) * 16;
  const int lb_n = ((lane >> 4) & 1) * 8 + (lane & 7), lb_k = ((lane >> 3) & 1) * 16;
#pragma unroll
  for (int s = 0; s < NS - 1; ++s) { if (s < nk) load(s, s * BK); asm volatile("cp.async.commit_group;\n"); }
  for (int ks = 0; ks < nk; ++ks) {
    const int st = ks % NS;
    asm volatile("cp.async.wait_group %0;\n" :: "n"(NS - 2) : "memory");
    __syncthreads();
    if (ks + NS - 1 < nk) load((ks + NS - 1) % NS, (ks + NS - 1) * BK);
    asm volatile("cp.async.commit_group;\n");
    const uint8_t* sa = sa0 + st * BM * BK;
    const uint8_t* sb = sb0 + st * BN * BK;
    uint32_t na[MT], nb[NB];
    const int kn = ks + 1 < nk ? ks + 1 : ks;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) na[mt] = __ldg(pa[mt] + kn);
#pragma unroll
    for (int j = 0; j < NB; ++j) nb[j] = __ldg(pb[j] + kn);
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      const int ck = b * 32;
      uint32_t a[MT][4];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        ldsm_x4(a[mt][0], a[mt][1], a[mt][2], a[mt][3], &sa[at128(wm * (16 * MT) + mt * 16 + la_m, ck + la_k)]);
      }
#pragma unroll
      for (int nt = 0; nt < NT; nt += 2) {
        uint32_t b00, b01, b10, b11;
        ldsm_x4(b00, b01, b10, b11, &sb[at128(wn * (8 * NT) + nt * 8 + lb_n, ck + lb_k)]);
        const uint32_t sfb = cb[nt / 4];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          mma_e4_bid(acc[mt][nt], a[mt][0], a[mt][1], a[mt][2], a[mt][3], b00, b01, ca[mt], (uint16_t)b, sfb, (uint16_t)b);
          mma_e4_bid(acc[mt][nt + 1], a[mt][0], a[mt][1], a[mt][2], a[mt][3], b10, b11, ca[mt], (uint16_t)b, sfb, (uint16_t)b);
        }
      }
    }
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) ca[mt] = na[mt];
#pragma unroll
    for (int j = 0; j < NB; ++j) cb[j] = nb[j];
  }
  asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const int r = m0 + wm * (16 * MT) + mt * 16 + hh * 8 + g;
      if constexpr (OUT == 2) {
        static_assert(NT % 4 == 0, "fp8_gemm_mx4 OUT 2");
#pragma unroll
        for (int bl = 0; bl < NT / 4; ++bl) {
          const int c0 = n0 + wn * (8 * NT) + bl * 32;
          float v[8], am = 0.f;
#pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
            v[2 * nt] = bf16r(acc[mt][bl * 4 + nt][hh * 2]); v[2 * nt + 1] = bf16r(acc[mt][bl * 4 + nt][hh * 2 + 1]);
            am = fmaxf(am, fmaxf(fabsf(v[2 * nt]), fabsf(v[2 * nt + 1])));
          }
          am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
          am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
          const uint32_t e = aq_scale(am);
          if (r < M && (WOA || c0 < N)) {
            uint8_t* yr = reinterpret_cast<uint8_t*>(yv) + (long long)r * ldy + c0 + 2 * q;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
              const float lo = v[2 * nt], hi = v[2 * nt + 1];
              *reinterpret_cast<uint16_t*>(yr + 8 * nt) = WOA ? woa_pair_bytes(lo, hi, e)
                  : uint16_t(aq_byte(lo, e) | (uint16_t(aq_byte(hi, e)) << 8));
            }
            if (q == 0) ysc[(long long)r * (ldy / 32) + c0 / 32] = (uint8_t)e;
          }
        }
        continue;
      }
      if (r >= M) continue;
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        const int c = n0 + wn * (8 * NT) + nt * 8 + 2 * q;
        if (c < N) {
          if (OUT == 1) *reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<__nv_bfloat16*>(yv) + (long long)r * ldy + c) = __floats2bfloat162_rn(acc[mt][nt][hh * 2], acc[mt][nt][hh * 2 + 1]);
          else *reinterpret_cast<float2*>(reinterpret_cast<float*>(yv) + (long long)r * ldy + c) = make_float2(acc[mt][nt][hh * 2], acc[mt][nt][hh * 2 + 1]);
        }
      }
    }
}

template <int OUT, int WMW, int WNW, int MT, int NT, int NS, bool WOA = false>
bool g4_attr() {
  static const bool ok = cudaFuncSetAttribute(fp8_gemm_mx4<OUT, WMW, WNW, MT, NT, NS, WOA>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                              NS * (16 * MT * WMW + 8 * NT * WNW) * 128) == cudaSuccess;
  return ok;
}
template <int OUT, int WMW, int WNW, int MT, int NT, int NS, bool WOA = false>
int launch_g4_out(const void* aq, const void* as_, const void* w, const void* ws, void* y, void* ysc, int M, int N, int K, cudaStream_t st, int groups, int ldy) {
  constexpr int BM = 16 * MT * WMW, BN = 8 * NT * WNW, SM = NS * (BM + BN) * 128;
  if (!g4_attr<OUT, WMW, WNW, MT, NT, NS, WOA>()) return 3;
  static const int g3_panel = std::getenv("DS41_G3_SWIZZLE") ? std::atoi(std::getenv("DS41_G3_SWIZZLE")) : 4;
  const dim3 gr((M + BM - 1) / BM, (N + BN - 1) / BN, groups);
  fp8_gemm_mx4<OUT, WMW, WNW, MT, NT, NS, WOA><<<gr, 32 * WMW * WNW, SM, st>>>((const uint8_t*)aq, (const uint8_t*)as_, (const uint8_t*)w, (const uint8_t*)ws, y, (uint8_t*)ysc, M, N, K, groups * K, ldy, g3_panel);
  return (int)cudaGetLastError();
}
template <int WMW, int WNW, int MT, int NT, int NS>
int launch_g4(const void* aq, const void* as_, const void* w, const void* ws, void* y, int M, int N, int K, int bf16out, cudaStream_t st, int groups = 1) {
  if (!g4_attr<0, WMW, WNW, MT, NT, NS>() || !g4_attr<1, WMW, WNW, MT, NT, NS>()) return 3;   // (both at the first call: not allowed inside a graph capture)
  return bf16out ? launch_g4_out<1, WMW, WNW, MT, NT, NS>(aq, as_, w, ws, y, nullptr, M, N, K, st, groups, groups * N)
                 : launch_g4_out<0, WMW, WNW, MT, NT, NS>(aq, as_, w, ws, y, nullptr, M, N, K, st, groups, groups * N);
}

int g_gemm_version = 0;   // 0: default; ds41_gemm_version (benches) forces one

// ---- Prefill gate/up as a grouped GEMM: items of up to 64 rows (one expert), block = 64 rows x 128 intermediate
// columns (16 w1 + 16 w3 tiles of 8), 8 warps (2 row halves x 4 groups of 32 columns: the up_mx<2, 1> warp tile). K in
// steps of 128 through shared memory, UG_NS stages in flight (cp.async): every weight byte is read once per block for
// all its rows (up_mx: once per 32 rows, into registers, one step ahead). Packed weight blocks keep the lane order of
// the global layout (lane l's 16 bytes of a tile/step block), A rows are gathered by prow. Same MMA sequence per
// output as up_mx<2, 1> (bitwise equal), same epilogue.
constexpr int UG_AP = 144;
// RT rows per block (64, or 128: an expert's rows up to 128 share one read of its weights), RT / 32 row groups x 8 / (RT
// / 32) column groups of warps (the 64-row block: 2 x 4 warps of 32 rows x 32 columns, up_mx<2, 1>'s tile); NS stages.
template <int RT, int BN = 128> struct UgStageT { uint8_t a[RT][UG_AP]; uint32_t as[RT]; uint4 b[BN / 4][32]; uint32_t bs[BN / 4][8]; uint8_t bc[BN / 4][8]; };   // bc: 2-bit codes (C2)
using UgStage = UgStageT<64, 128>;
__device__ __forceinline__ void cpa16(void* dst, const void* src, bool valid) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"((unsigned)__cvta_generic_to_shared(dst)), "l"(src), "r"(valid ? 16 : 0));
}
__device__ __forceinline__ void cpa4(void* dst, const void* src, bool valid) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"((unsigned)__cvta_generic_to_shared(dst)), "l"(src), "r"(valid ? 4 : 0));
}
__device__ __forceinline__ void cpa8(void* dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"((unsigned)__cvta_generic_to_shared(dst)), "l"(src));
}
__device__ __forceinline__ void cpa_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cpa_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }

template <int RT, int BN, int NS, bool C2, bool Natural = false, bool Striped = false>
__global__ __launch_bounds__(256, 1) void up_gemm(const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs, const uint8_t* __restrict__ w1_pool_ptr,
    ScaleV s1, const uint8_t* __restrict__ w3_pool_ptr, ScaleV s3, int I,
    const float* __restrict__ rw, const int* __restrict__ G, const Item* __restrict__ items, const int* __restrict__ prow,
    uint8_t* __restrict__ hq, uint8_t* __restrict__ hs, int topk, int panel) {
  constexpr int NT = BN / 8, WMR = RT / 32, WNC = 8 / WMR, TPW = NT / WNC, AJ = RT * 8 / 256, BJ = (2 * NT * 32) / 256, BS_TH = 4 * NT;
  int bx = blockIdx.x, by = blockIdx.y;
  if (panel > 1) {
    const int nx = gridDim.x, ny = gridDim.y;
    const int lin = by * nx + bx;
    const int g0 = (lin / (nx * panel)) * panel;
    const int gw = min(panel, ny - g0);
    const int rem = lin - g0 * nx;
    by = g0 + (rem % gw);
    bx = rem / gw;
  }
  pdl_entry();
  if (by >= *(const volatile int*)G) return;
  extern __shared__ __align__(16) unsigned char ug_smem[];
  UgStageT<RT, BN>* st = reinterpret_cast<UgStageT<RT, BN>*>(ug_smem);
  Item it = items[by];
  const uint8_t* w1 = w1_pool_ptr;
  const uint8_t* w3 = w3_pool_ptr;
  if constexpr (C2) mapped_up(it, w1, s1, w3, s3);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, q = lane & 3;
  const int wm = warp / WNC, wn = warp % WNC;
  const int jb = bx * BN;
  constexpr int ALL = H / 128;
  // this thread's load jobs: A rows (AJ x 16 B), A scales (threads < RT), B blocks (BJ x 16 B), B scales (threads < BS_TH)
  int a_row[AJ]; const uint8_t* a_src[AJ]; bool a_ok[AJ];
  for (int j = 0; j < AJ; ++j) {
    const int i = tid + 256 * j, r = i >> 3;
    a_row[j] = r; a_ok[j] = r < it.n;
    a_src[j] = xq + (long long)(a_ok[j] ? prow[it.off + r] / topk : 0) * H + (i & 7) * 16;
  }
  const uint8_t* as_src = xs + (long long)(tid < RT && tid < it.n ? prow[it.off + tid] / topk : 0) * (H / 32);
  const uint8_t* b_src[BJ];
  for (int j = 0; j < BJ; ++j) {
    const int i = tid + 256 * j, t = i >> 5, l = i & 31;
    const long long tile = ((long long)it.e * I + jb + 8 * (t & (NT - 1))) / 8;
    b_src[j] = (t < NT ? w1 : w3) + UpTiles<Striped>::offset(tile) + l * 16;
  }
  // B scales: raw words (threads < BS_TH: half a tile's 32 bytes each) or a coded tile's 8 code bytes (even threads)
  const uint8_t* bs_src = nullptr; bool bs_raw = true;
  if (tid < BS_TH) {
    const int t = tid >> 1;
    const long long tile = ((long long)it.e * I + jb + 8 * (t & (NT - 1))) / 8;
    const ScaleV& v = t < NT ? s1 : s3;
    if (!C2) bs_src = v.raw + tile * ALL * 32 + (tid & 1) * 16;
    else {
      const int ri = (int)__ldg(v.desc + tile).z;
      bs_raw = ri >= 0;
      bs_src = bs_raw ? v.raw + (long long)ri * ALL * 32 + (tid & 1) * 16 : v.code + tile * ALL * 8;
    }
  }
  auto load = [&](int s, UgStageT<RT, BN>& b) {
    for (int j = 0; j < AJ; ++j) cpa16(&b.a[a_row[j]][((tid + 256 * j) & 7) * 16], a_src[j] + s * 128, a_ok[j]);
    if (tid < RT) cpa4(&b.as[tid], as_src + s * 4, tid < it.n);
    for (int j = 0; j < BJ; ++j) { const int i = tid + 256 * j; cpa16(&b.b[i >> 5][i & 31], b_src[j] + s * UpTiles<Striped>::step_bytes, true); }
    if (tid < BS_TH) {
      if (bs_raw) cpa16(reinterpret_cast<uint8_t*>(&b.bs[tid >> 1][0]) + (tid & 1) * 16, bs_src + s * 32, true);
      else if (!(tid & 1)) cpa8(&b.bc[tid >> 1][0], bs_src + s * 8);
    }
  };
  // this lane's row base (x 0x01010101) of each of its tiles, and which of them are raw
  uint32_t bmul[2 * TPW]; uint32_t rawm = 0;
  if (C2)
    for (int t = 0; t < 2 * TPW; ++t) {
      const int tb = (t < TPW ? 0 : NT) + wn * TPW + (t % TPW);
      const long long tile = ((long long)it.e * I + jb + 8 * (tb & (NT - 1))) / 8;
      const uint4 d = __ldg((tb < NT ? s1 : s3).desc + tile);
      if ((int)d.z >= 0) rawm |= 1u << t;
      bmul[t] = (((g < 4 ? d.x : d.y) >> (8 * (g & 3))) & 0xFFu) * 0x01010101u;
    }
  float acc[2][2 * TPW][4];
  for (int m = 0; m < 2; ++m) for (int t = 0; t < 2 * TPW; ++t) for (int c = 0; c < 4; ++c) acc[m][t][c] = 0.f;
#pragma unroll
  for (int s = 0; s < NS - 1; ++s) { load(s, st[s]); cpa_commit(); }
  for (int s = 0; s < ALL; ++s) {
    cpa_wait<NS - 2>();
    __syncthreads();
    if (s + NS - 1 < ALL) load(s + NS - 1, st[(s + NS - 1) % NS]);
    cpa_commit();
    const UgStageT<RT, BN>& b = st[s % NS];
    uint4 bw[2 * TPW]; uint32_t bsc[2 * TPW];
#pragma unroll
    for (int t = 0; t < 2 * TPW; ++t) {
      const int tb = (t < TPW ? 0 : NT) + wn * TPW + (t % TPW);
      bw[t] = b.b[tb][lane]; bsc[t] = (!C2 || ((rawm >> t) & 1)) ? b.bs[tb][g] : bmul[t] + s2_spread(b.bc[tb][g]);
    }
    uint32_t sfa4[2];
    for (int m = 0; m < 2; ++m) sfa4[m] = b.as[wm * 32 + m * 16 + (lane >> 2) + 8 * (lane & 1)];
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      uint32_t a[2][4];
#pragma unroll
      for (int m = 0; m < 2; ++m) {
        if constexpr (Natural) {
          const int r0 = wm * 32 + m * 16 + (lane & 15);
          natural_matrix(&b.a[r0][kb * 32 + (lane & 16)], a[m]);
        } else {
          const int r0 = wm * 32 + m * 16 + g;
          a_split(*reinterpret_cast<const uint2*>(&b.a[r0][kb * 32 + 8 * q]), a[m][0], a[m][2]);
          a_split(*reinterpret_cast<const uint2*>(&b.a[r0 + 8][kb * 32 + 8 * q]), a[m][1], a[m][3]);
        }
      }
#pragma unroll
      for (int t = 0; t < 2 * TPW; ++t) {
        const uint32_t w = kb == 0 ? bw[t].x : kb == 1 ? bw[t].y : kb == 2 ? bw[t].z : bw[t].w;
        uint32_t b0, b1;
        if constexpr (Natural) natural_split(w, b0, b1);
        else b_split(w, b0, b1);
        for (int m = 0; m < 2; ++m) mma_mx_bid(acc[m][t], a[m][0], a[m][1], a[m][2], a[m][3], b0, b1, sfa4[m], (uint16_t)kb, bsc[t], (uint16_t)kb);
      }
    }
  }
  cpa_wait<0>();
  // epilogue (up_mx): SwiGLU of gate / up rounded to BF16, routing weight, act_quant per 32 columns (TPW / 4 groups)
#pragma unroll
  for (int gq = 0; gq < TPW / 4; ++gq) {
    const int j0 = jb + wn * 8 * TPW + gq * 32;
    for (int m = 0; m < 2; ++m)
      for (int hh = 0; hh < 2; ++hh) {
        const int r = wm * 32 + m * 16 + hh * 8 + g;
        const float wgt = r < it.n ? rw[prow[it.off + r]] : 0.f;
        float v[8], amax = 0.f;
        for (int t = 0; t < 4; ++t)
          for (int c = 0; c < 2; ++c) {
            const float gt = fminf(bf16r(acc[m][gq * 4 + t][hh * 2 + c]), 10.f);
            const float up = fminf(fmaxf(bf16r(acc[m][TPW + gq * 4 + t][hh * 2 + c]), -10.f), 10.f);
            const float y = bf16r(gt / (1.f + expf(-gt)) * up * wgt);
            v[t * 2 + c] = y;
            amax = fmaxf(amax, fabsf(y));
          }
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        const uint32_t e = aq_scale(amax);
        if (r < it.n) {
          uint8_t* hr = hq + (long long)(it.off + r) * I + j0 + 2 * q;
          for (int t = 0; t < 4; ++t)
            *reinterpret_cast<uint16_t*>(hr + 8 * t) = (uint16_t)aq_byte(v[2 * t], e) | ((uint16_t)aq_byte(v[2 * t + 1], e) << 8);
          if (q == 0) hs[(long long)(it.off + r) * (I / 32) + j0 / 32] = (uint8_t)e;
        }
      }
  }
}


// Paired 64-row prefill kernels. Keep both intermediates within the original
// [P,I] and [P,I/32] allocations, including for a cold append at a nonzero off.
// A logical vector of 32 bytes is stored as [16 even, 16 odd] in hq. Each
// consecutive 16-byte half feeds an aligned ldmatrix, with exactly the same
// register order as four a_split calls. Within each item, hs is [I/128,n,4].
// The stride is n (never 64 for the tail). No padding or reads across items.
constexpr int kPairXsStride = 44;  // 40 words and 4 for shared-memory bank rotation
constexpr int kPairBs = 16 * (H / 128) * 8;  // scale words for 8 gate and 8 up tiles
constexpr int kPairUpBytes = 2 * 64 * 128 + (kPairBs + 64 * kPairXsStride) * 4;
static_assert(kPairUpBytes <= 48 * 1024, "two resident blocks");
// TP3: a four-group ring of 16-byte activation scale strips frees
// enough space for one more full activation stage within 48 KiB.
constexpr int kPairRingBytes = 3 * 64 * 128 + (kPairBs + 64 * 16) * 4;
static_assert(kPairRingBytes <= 48 * 1024);
__device__ __forceinline__ int pair_strip(int row, int step) {
  return kPairBs + (step & 12) * 64 + row * 4 + (step & 3);
}

__device__ __forceinline__ uint32_t paired_base(uint4 d, int row) {
  return ((((row & 4) ? d.y : d.x) >> (8 * (row & 3))) & 255u) * 0x01010101u;
}
// One 16-lane group per tile. Stage the entire K extent of the weight
// scales once, so no descriptor test or raw-code branch in the MMA loop.
// Complementary halves of the quad may supply different S2 tiles.
// Use the same bijection in the store and the selected tile load.
__device__ __forceinline__ int pair_scale_addr(int tile, int word) {
  return tile * (H / 128) * 8 + (word ^ ((tile & 1) << 3) ^ ((tile & 8) << 1));
}
template<bool Rotate>
__device__ __forceinline__ void paired_scales(uint32_t* dst, ScaleV s1, ScaleV s3, int tile) {
  constexpr int words = (H / 128) * 8;
  const int group = threadIdx.x / 16, lane = threadIdx.x & 15;
  const ScaleV v = group < 8 ? s1 : s3;
  const int pos = tile + (group & 7);
  const uint4 d = __ldg(v.desc + pos);
  const int raw = (int)d.z;
  const uint32_t base = paired_base(d, lane);
#pragma unroll
  for (int j = 0; j < words; j += 16) {
    const int i = j + lane;
    const int at = Rotate ? pair_scale_addr(group, i) : group * words + i;
    dst[at] = raw >= 0 ? __ldg(reinterpret_cast<const uint32_t*>(v.raw) + raw * words + i)
                                      : base + paired_spread(__ldg(v.code + pos * words + i));
  }
}

// The prefill gate already rounds its input to BF16 before SiLU. Evaluate
// each of the 65536 possible inputs once with the original CUDA formula.
// Each engine process uses one CUDA runtime context per device. Populate
// the immutable table while loading the model, before graph capture.
__device__ float paired_silu[65536];
__global__ void init_paired_silu() {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  const float gt = fminf(__uint_as_float(i << 16), 10.f);
  paired_silu[i] = gt / (1.f + expf(-gt));
}

bool paired_store_enabled() {
  static const bool on = [] {
    const char* p = std::getenv("DS41_MX_QUAD_STORE");
    return p && p[0] == '1' && p[1] == 0;
  }();
  return on;
}

std::atomic<uint64_t> mx_initialized{0};

bool paired_store_ready() {
  if (!paired_store_enabled()) return false;
  int device;
  return cudaGetDevice(&device) == cudaSuccess && unsigned(device) < 64 &&
         (mx_initialized.load(std::memory_order_acquire) & (uint64_t(1) << device));
}

// Four neighboring lanes have consecutive bytes at offsets 0,16,4,20
// within the same row. Exchange inside that quad, then store one full
// aligned word per lane. Other rows in the warp may already be inactive.
__device__ __forceinline__ unsigned paired_transpose(unsigned word, int q, int g) {
  const unsigned mask = 15u << (4 * g);
  word = __byte_perm(word, __shfl_xor_sync(mask, word, 1, 4), (q & 1) ? 0x3715 : 0x6240);
  return __byte_perm(word, __shfl_xor_sync(mask, word, 2, 4), (q & 2) ? 0x3276 : 0x5410);
}

__device__ __forceinline__ unsigned paired_quant(const float* v, unsigned e) {
  // aq_scale takes a BF16 maximum clamped to at least 1e-4, hence
  // 105 <= e <= 247 or +inf. The finite reciprocal is a normal, exact
  // power of two. Division by +inf is multiplication by positive zero
  // with the same signed-zero and NaN behavior before the two clamps.
  const float inv = __uint_as_float((e < 254 ? 254 - e : 0) << 23);
  auto norm = [=](float x) { return fminf(fmaxf(x * inv, -448.f), 448.f); };
  unsigned lo = __nv_cvt_float2_to_fp8x2(make_float2(norm(v[0]), norm(v[1])), __NV_SATFINITE, __NV_E4M3);
  unsigned hi = __nv_cvt_float2_to_fp8x2(make_float2(norm(v[2]), norm(v[3])), __NV_SATFINITE, __NV_E4M3);
  return lo | (hi << 16);
}

// Each boundary may move by at most eight groups in either direction.
// Full panels are at least 26 groups, so no two internal edges cross.
// A short last panel can disappear. Assign its work to the previous
// panel, and derive each (column, group) exactly once from the interval.
__device__ __forceinline__ void paired_panel(const Item* items, int n, int panel, int& bx, int& by) {
  const int row = by, nx = gridDim.x;
  auto edge = [&](int x) {
    if (x <= 0 || x >= n) return min(max(x, 0), n);
    if (items[x].e & kDirectExpert) return x;
    const unsigned meta = unsigned(__ldg(&items[x].pad));
    const int left = meta & 65535, right = int(meta >> 16) - left;
    const int d = left <= right ? -left : right;
    return abs(d) <= 8 ? x + d : x;
  };
  int part = row / panel;
  int start = edge(part * panel), end = edge((part + 1) * panel);
  if (row < start) {
    end = start;
    --part;
    start = edge(part * panel);
  } else if (row >= end) {
    start = end;
    ++part;
    end = edge((part + 1) * panel);
  }
  const int width = end - start;
  const int off = (row - start) * nx + bx;
  by = start + off % width;
  bx = off / width;
  if (part & 1) bx = nx - 1 - bx;
}

// Narrow tiles give a warp all live rows and one 8-column tile. Full
// tiles split rows between two warp groups and process 16 columns each.
template <bool C2, bool Paired, int Unroll, bool Ring, bool Ahead, bool Narrow, int MM, int Layout, bool Select, bool Quad, bool Striped>
__device__ __forceinline__ void up_gemm_tile(const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs,
    const uint8_t* __restrict__ w1_pool_ptr, ScaleV s1, const uint8_t* __restrict__ w3_pool_ptr, ScaleV s3,
    int I, const float* __restrict__ rw, Item it, int bx,
    const int* __restrict__ prow, uint8_t* __restrict__ hq, uint8_t* __restrict__ hs, int topk, uint8_t* sA) {
  constexpr bool Natural = Layout != 0;
  // Four warps cover the same 64x64 work item. Use every B scale
  // selector in a quad, including the value matrix in lanes 2 and 3.
  constexpr bool Four = Layout == 4;
  static_assert(!Four || (Paired && Select && !Narrow && (MM == 1 || MM == 4)));
  constexpr bool SelectB = Select && Layout == 3;
  static_assert(!Select || (Paired && !Ring && Ahead && (Layout == 2 || Layout == 3 || Four)));
  static_assert(!Natural || Ahead);
  // Layout 3 assigns the full item to each column warp. The third
  // fragment changes the register plan, so use exactly 1, 2 or 4.
  static_assert(Four || MM == 1 || MM == 2 || (MM == 4 && Layout == 3 && Narrow && Paired));
  constexpr int AStride = Layout >= 3 ? 64 : 32;
  constexpr int RT = 64, BN = 64, NS = Paired && !Ring ? 2 : 3, TPW = Narrow ? 1 : 2;
  constexpr int AJ = Four ? MM : Narrow && MM <= 2 ? 1 : 2, ALL = H / 128;
  constexpr bool Prefetch = Ahead && (!Narrow || MM == 4);
  const uint8_t* w1 = w1_pool_ptr;
  const uint8_t* w3 = w3_pool_ptr;
  if constexpr (C2) mapped_up(it, w1, s1, w3, s3);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, q = lane & 3;
  const int wm = (Narrow || Four) ? 0 : Layout == 2 ? (warp & 1) : (warp >> 2);
  const int wn = (Narrow || Four) ? warp : Layout == 2 ? (warp >> 1) : (warp & 3);
  const int jb = bx * BN;

  const int c8_a = tid & 7, r0_a = tid >> 3;
  // A lane reads 8 bytes. Swizzle a group of four lanes as a unit so
  // all 32 words in each 128-byte subtransaction reach distinct banks.
  const int mask = Natural ? (((r0_a & 3) << 1) ^ ((r0_a >> 2) & 1))
                           : Ahead ? (r0_a & 3) << 1 : r0_a & 7;
  const uint32_t swz0 = (uint32_t)(r0_a * 128 + ((c8_a ^ mask) << 4));
  const uint8_t* a_src[AJ];
  uint32_t* bs = reinterpret_cast<uint32_t*>(sA + NS * RT * 128);
  bool a_ok[AJ];
  const uint8_t* strips[AJ];
#pragma unroll
  for (int j = 0; j < AJ; ++j) {
    const int r = r0_a + (Four ? 16 : 32) * j;
    a_ok[j] = r < it.n;
    const int row = a_ok[j] ? prow[it.off + r] / topk : 0;
    a_src[j] = xq + (long long)row * H + c8_a * 16;
    if constexpr (Ring) {
      strips[j] = xs + (long long)row * (H / 32);
      if (c8_a == 0) cpa16(bs + pair_strip(r, 0), strips[j], a_ok[j]);
    } else if constexpr (Paired) {
      // The same row index serves both payloads. Stage each 160 B strip
      // once together with the first A block for all four column warps.
      const uint8_t* src = xs + row * (H / 32) + c8_a * 16;
      // A 32-row group is now eight quads. Consecutive lanes load
      // different rows, each providing two consecutive K steps.
      const int scale_row = Select ? (r & 32) + (r & 7)*4 + ((r >> 3) & 3) : r;
      uint32_t* dst = bs + (Four ? 0 : kPairBs) + scale_row * kPairXsStride + c8_a * 4;
      cpa16(dst, src, a_ok[j]);
      if (c8_a < 2) cpa16(dst + 32, src + 128, a_ok[j]);
    }
  }
  const uint8_t* xs_row[MM];
#pragma unroll
  for (int m = 0; m < MM; ++m) {
    const int rs = wm * 32 + m * 16 + (lane >> 2) + 8 * (lane & 1);
    if constexpr (!Paired) xs_row[m] = (rs < it.n) ? (xs + (long long)(prow[it.off + rs] / topk) * (H / 32)) : nullptr;
  }
  const long long tile0 = ((long long)it.e * I + jb + wn * TPW * 8) / 8;
  const uint8_t* const w1_base = w1 + UpTiles<Striped>::offset(tile0) + lane * 16;
  const uint8_t* const w3_base = w3 + UpTiles<Striped>::offset(tile0) + lane * 16;

  int ri1[C2 ? TPW : 1], ri3[C2 ? TPW : 1];
  uint32_t bm1[C2 ? TPW : 1], bm3[C2 ? TPW : 1];
  // The column group (g) also selects one of eight rows of a tile.
  // For compressed scales each group of eight lanes with the same q
  // loads all 8*4 bytes of four K steps. Both S2 encoders fill the
  // complete code plane, including raw tiles. Use the raw table for
  // those tiles after the warp-wide shuffle.
  ScaleV matrix{};
  int tile = 0, raw = 0;
  uint32_t base = 0, packed = 0;
  if constexpr (Four) {
    matrix = (q & 2) ? s3 : s1;
    tile = int(tile0) + (q & 1);
    const uint4 d = __ldg(matrix.desc + tile);
    raw = int(d.z);
    base = paired_base(d, g);
  } else if constexpr (Paired) {
    paired_scales<SelectB>(bs, s1, s3, (int)tile0 - wn * TPW);
  } else if constexpr (C2) {
#pragma unroll
    for (int t = 0; t < TPW; ++t) {
      const uint4 d1 = __ldg(s1.desc + tile0 + t);
      ri1[t] = (int)d1.z;
      bm1[t] = (ri1[t] >= 0) ? 0u : ((((g < 4 ? d1.x : d1.y) >> (8 * (g & 3))) & 0xFFu) * 0x01010101u);
      const uint4 d3 = __ldg(s3.desc + tile0 + t);
      ri3[t] = (int)d3.z;
      bm3[t] = (ri3[t] >= 0) ? 0u : ((((g < 4 ? d3.x : d3.y) >> (8 * (g & 3))) & 0xFFu) * 0x01010101u);
    }
  }
  auto load_a = [&](int s, uint8_t* dst) {
#pragma unroll
    for (int j = 0; j < AJ; ++j) cpa16(dst + swz0 + j * ((Four ? 16 : 32) * 128), a_src[j] + s * 128, a_ok[j]);
    if constexpr (Ring) {
      // The first activation of each group prefetches the next four
      // exponents-per-step words. This slot was last used at s - 9.
      if (s + 4 < ALL && !(s & 3) && c8_a == 0) {
#pragma unroll
        for (int j = 0; j < AJ; ++j)
          cpa16(bs + pair_strip(r0_a + 32 * j, s + 4), strips[j] + (s + 4) * 4, a_ok[j]);
      }
    }
  };
  float acc[MM][2 * TPW][4];
#pragma unroll
  for (int m = 0; m < MM; ++m)
#pragma unroll
    for (int t = 0; t < 2 * TPW; ++t)
      acc[m][t][0] = acc[m][t][1] = acc[m][t][2] = acc[m][t][3] = 0.f;

#pragma unroll
  for (int s = 0; s < NS - 1; ++s) { load_a(s, sA + (size_t)s * RT * 128); cpa_commit(); }
  if constexpr (Ring) {
    // Shared scale reads move ahead of the activation wait. The initial
    // group includes the first scale strip and all weight scales.
    cpa_wait<NS - 2>();
    __syncthreads();
  }
  // Each lane needs a single uint4 per matrix and tile at this K step.
  // Issue the next read before the following activation wait. The last
  // iteration never dereferences the next tile or expert.
  auto weight = [](const uint4* p) {
    if constexpr (Layout == 1 || Layout == 3 || Four) return __ldcs(p);
    else return __ldg(p);
  };
  uint4 ahead[2 * TPW];
  auto fetch_b = [&](int s) {
#pragma unroll
    for (int t = 0; t < TPW; ++t) {
      ahead[t]       = weight(reinterpret_cast<const uint4*>(w1_base + (long long)t * UpTiles<Striped>::tile_bytes + s * UpTiles<Striped>::step_bytes));
      ahead[TPW + t] = weight(reinterpret_cast<const uint4*>(w3_base + (long long)t * UpTiles<Striped>::tile_bytes + s * UpTiles<Striped>::step_bytes));
    }
  };
  if constexpr (Prefetch) fetch_b(0);
  uint2 stripe[(MM+1)/2];
  constexpr int unroll_k = Paired ? Unroll : 1;
#pragma unroll unroll_k
  for (int s = 0; s < ALL; ++s) {
    auto next_a = [&]() {
      cpa_wait<NS - 2>();
      __syncthreads();
      if (s + NS - 1 < ALL) load_a(s + NS - 1, sA + (size_t)((s + NS - 1) % NS) * RT * 128);
      cpa_commit();
    };
    if constexpr (!Ring) next_a();
    uint32_t sfa4[MM];
    if constexpr (Select) {
      // For each m16, choose lanes {0,1} or {2,3} within each quad
      // directly in MMA. One uint2 feeds two steps and up to 32 rows.
      if ((s & 1) == 0) {
#pragma unroll
        for (int r = 0; r < (MM+1)/2; ++r) {
          const int row = (wm + r)*32 + g*4 + (MM == 1 ? (q & 1) : q);
          stripe[r] = *reinterpret_cast<const uint2*>(bs + (Four ? 0 : kPairBs) + row*kPairXsStride + s);
        }
      }
#pragma unroll
      for (int m = 0; m < MM; ++m)
        sfa4[m] = (s & 1) ? stripe[m/2].y : stripe[m/2].x;
    } else if constexpr (Paired) {
#pragma unroll
      for (int m = 0; m < MM; ++m) {
        const int row = wm * 32 + m * 16 + g + 8 * (lane & 1);
        sfa4[m] = bs[Ring ? pair_strip(row, s) : kPairBs + row * kPairXsStride + s];
      }
    } else {
      sfa4[0] = xs_row[0] ? __ldg(reinterpret_cast<const uint32_t*>(xs_row[0] + s * 4)) : 0u;
      sfa4[1] = xs_row[1] ? __ldg(reinterpret_cast<const uint32_t*>(xs_row[1] + s * 4)) : 0u;
    }
    uint4 bw[2 * TPW];
    uint32_t unified = 0;
    if constexpr (Four) {
      static_assert(ALL % 4 == 0);
      if (!(s & 3))
        packed = __ldg(reinterpret_cast<const uint32_t*>(matrix.code + tile * ALL * 8) + s * 2 + g);
      // One shuffle delivers up to four adjacent channels. All lanes
      // participate, including lanes using the original raw-scale table.
      const int src = (s & 3) * 8 + (g >> 2) * 4 + q;
      const uint32_t word = __shfl_sync(0xffffffffu, packed, src);
      unified = raw >= 0
          ? __ldg(reinterpret_cast<const uint32_t*>(matrix.raw) + (long long)raw * ALL * 8 + s * 8 + g)
          : base + paired_spread((word >> (8 * (g & 3))) & 255u);
    }
    uint32_t bsc[2 * TPW];
#pragma unroll
    for (int t = 0; t < TPW; ++t) {
      if constexpr (Prefetch) {
        bw[t] = ahead[t];
        bw[TPW + t] = ahead[TPW + t];
      } else {
        bw[t]       = weight(reinterpret_cast<const uint4*>(w1_base + (long long)t * UpTiles<Striped>::tile_bytes + s * UpTiles<Striped>::step_bytes));
        bw[TPW + t] = weight(reinterpret_cast<const uint4*>(w3_base + (long long)t * UpTiles<Striped>::tile_bytes + s * UpTiles<Striped>::step_bytes));
      }
      if constexpr (Four) {
        bsc[t] = bsc[TPW + t] = unified;
      } else if constexpr (SelectB) {
        static_assert(TPW == 1);
        const int tile = wn + (q & 1) * 8;
        bsc[0] = bsc[1] = bs[pair_scale_addr(tile, g + s*8)];
      } else if constexpr (Paired) {
        bsc[t] = bs[(wn * TPW + t) * ALL * 8 + g + s * 8];
        bsc[TPW + t] = bs[(8 + wn * TPW + t) * ALL * 8 + g + s * 8];
      } else if constexpr (!C2) {
        bsc[t]       = __ldg(reinterpret_cast<const uint32_t*>(s1.raw + (tile0 + t) * ALL * 32 + g * 4 + s * 32));
        bsc[TPW + t] = __ldg(reinterpret_cast<const uint32_t*>(s3.raw + (tile0 + t) * ALL * 32 + g * 4 + s * 32));
      } else {
        bsc[t]       = (ri1[t] >= 0) ? __ldg(reinterpret_cast<const uint32_t*>(s1.raw + (long long)ri1[t] * ALL * 32 + g * 4 + s * 32))
                                     : (bm1[t] + s2_spread(__ldg(s1.code + (tile0 + t) * ALL * 8 + g + s * 8)));
        bsc[TPW + t] = (ri3[t] >= 0) ? __ldg(reinterpret_cast<const uint32_t*>(s3.raw + (long long)ri3[t] * ALL * 32 + g * 4 + s * 32))
                                     : (bm3[t] + s2_spread(__ldg(s3.code + (tile0 + t) * ALL * 8 + g + s * 8)));
      }
    }
    // For s >= 4 the strip was committed with activation floor(s/4)*4-4.
    // Even the wait in the preceding iteration has retired that group.
    if constexpr (Ring) next_a();
    const uint8_t* const a_cur = sA + (size_t)(s % NS) * RT * 128;
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      const int c8 = kb * 2 + (q >> 1);
      const int off = Ahead ? ((kb ^ (g & 3)) << 5) + (q << 3) : ((c8 ^ g) << 4) + ((q & 1) << 3);
      uint32_t a[MM][4];
#pragma unroll
      for (int m = 0; m < MM; ++m) {
        if constexpr (Natural) {
          // Row-major input already matches the paired weight halves.
          const int r0 = wm * 32 + m * 16 + (lane & 15);
          const int pos = ((kb ^ (lane & 3)) << 5) + ((lane & 16) ^ ((lane & 4) << 2));
          natural_matrix(a_cur + r0 * 128 + pos, a[m]);
        } else {
          const int r0 = wm * 32 + m * 16 + g;
          a_split(*reinterpret_cast<const uint2*>(a_cur + r0 * 128 + off), a[m][0], a[m][2]);
          a_split(*reinterpret_cast<const uint2*>(a_cur + (r0 + 8) * 128 + off), a[m][1], a[m][3]);
        }
      }
#pragma unroll
      for (int t = 0; t < 2 * TPW; ++t) {
        const uint32_t w = kb == 0 ? bw[t].x : kb == 1 ? bw[t].y : kb == 2 ? bw[t].z : bw[t].w;
        uint32_t b0, b1;
        if constexpr (Natural) natural_split(w, b0, b1);
        else b_split(w, b0, b1);
#pragma unroll
        for (int m = 0; m < MM; ++m)
          mma_mx_bid(acc[m][t], a[m][0], a[m][1], a[m][2], a[m][3], b0, b1, sfa4[m], (uint16_t)kb,
                     bsc[t], (uint16_t)kb, Select ? (m & 1) : 0, (SelectB || Four) ? t : 0);
      }
    }
    if constexpr (Prefetch) if (s + 1 < ALL) fetch_b(s + 1);
  }
  cpa_wait<0>();
  __syncthreads();
  // Two 16-column warps or four 8-column warps share a 32-value scale.
  float* s_amax = reinterpret_cast<float*>(sA);
  float vy[MM][2][2 * TPW];
  const int j0 = jb + wn * (TPW * 8);
  for (int m = 0; m < MM; ++m) {
    for (int hh = 0; hh < 2; ++hh) {
      const int r = wm * 32 + m * 16 + hh * 8 + g;
      const float wgt = r < it.n ? rw[prow[it.off + r]] : 0.f;
      float amax = 0.f;
      for (int t = 0; t < TPW; ++t) {
        for (int c = 0; c < 2; ++c) {
          const float gate = acc[m][t][hh * 2 + c];
          float act;
          if constexpr (Quad) {
            act = __ldg(paired_silu + __bfloat16_as_ushort(__float2bfloat16(gate)));
          } else {
            const float gt = fminf(bf16r(gate), 10.f);
            act = gt / (1.f + expf(-gt));
          }
          const float up = fminf(fmaxf(bf16r(acc[m][TPW + t][hh * 2 + c]), -10.f), 10.f);
          const float y = bf16r(act * up * wgt);
          vy[m][hh][t * 2 + c] = y;
          amax = fmaxf(amax, fabsf(y));
        }
      }
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
      if (q == 0) s_amax[Narrow ? wn * AStride + r : r * 4 + wn] = amax;
    }
  }
  __syncthreads();
  for (int m = 0; m < MM; ++m) {
    for (int hh = 0; hh < 2; ++hh) {
      const int r = wm * 32 + m * 16 + hh * 8 + g;
      if (r < it.n) {
        float am;
        if constexpr (Narrow) {
          const float* z = s_amax + (wn & ~3) * AStride + r;
          am = fmaxf(fmaxf(z[0], z[AStride]), fmaxf(z[2 * AStride], z[3 * AStride]));
        } else {
          am = fmaxf(s_amax[r * 4 + (wn & ~1)], s_amax[r * 4 + (wn | 1)]);
        }
        const uint32_t e = aq_scale(am);
        if constexpr (Paired) {
          uint8_t* hr = hq + (long long)(it.off + r) * I + (j0 & ~31) + (j0 & 31) / 2;
          if constexpr (Quad) {
            static_assert(Four && TPW == 2);
            const unsigned word = paired_transpose(paired_quant(vy[m][hh], e), q, g);
            __stcs(reinterpret_cast<unsigned*>(hr + 4 * (q >> 1) + 16 * (q & 1)), word);
          } else {
#pragma unroll
            for (int t = 0; t < TPW; ++t) {
              hr[q + 4 * t] = aq_byte(vy[m][hh][2 * t], e);
              hr[q + 4 * t + 16] = aq_byte(vy[m][hh][2 * t + 1], e);
            }
          }
          if ((wn & (Narrow ? 3 : 1)) == 0 && q == 0)
            hs[(it.off * (I / 128) + it.n * (j0 / 128) + r) * 4 + ((j0 / 32) & 3)] = (uint8_t)e;
        } else {
          uint8_t* hr = hq + (long long)(it.off + r) * I + j0 + 2 * q;
          for (int t = 0; t < TPW; ++t)
            *reinterpret_cast<uint16_t*>(hr + 8 * t) = (uint16_t)aq_byte(vy[m][hh][2 * t], e) | ((uint16_t)aq_byte(vy[m][hh][2 * t + 1], e) << 8);
          if ((wn & 1) == 0 && q == 0) hs[(long long)(it.off + r) * (I / 32) + j0 / 32] = (uint8_t)e;
        }
      }
    }
  }
}

template <bool C2, bool Paired = false, int Unroll = 2, bool Ring = false, bool Ahead = false, bool Trim = false, int Layout = 0, bool Select = false, bool Quad = false, bool Striped = false>
__global__ __launch_bounds__((Layout == 4 ? 128 : 256), (Layout == 4 ? 3 : 2)) void up_gemm_v2_64(const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs,
    const uint8_t* __restrict__ w1_pool_ptr, ScaleV s1, const uint8_t* __restrict__ w3_pool_ptr, ScaleV s3,
    int I, const float* __restrict__ rw, const int* __restrict__ G, const Item* __restrict__ items,
    const int* __restrict__ prow, uint8_t* __restrict__ hq, uint8_t* __restrict__ hs, int topk, int panel) {
  static_assert(!Paired || C2);
  static_assert(!Ahead || (Paired && !Ring && H == 5120));
  static_assert(!Trim || Ahead);
  static_assert(!Ring || (Paired && H == 5120));
  int bx = blockIdx.x, by = blockIdx.y;
  if constexpr (Quad) {
    static_assert(Layout == 4);
    pdl_entry();
    const int n = *(const volatile int*)G;
    if (by >= n) return;
    if (panel >= 26) paired_panel(items, n, panel, bx, by);
  } else {
    if (panel > 1) {
      const int nx = gridDim.x, ny = gridDim.y;
      const int lin = by * nx + bx;
      const int g0 = (lin / (nx * panel)) * panel;
      const int gw = min(panel, ny - g0);
      const int rem = lin - g0 * nx;
      by = g0 + (rem % gw);
      bx = rem / gw;
    }
    pdl_entry();
    if (by >= *(const volatile int*)G) return;
  }
  extern __shared__ __align__(16) uint8_t sA[];
  Item it = items[by];
  auto tile = [&](auto narrow, auto count) {
    constexpr int rounds = decltype(count)::value;
    constexpr int width = Layout == 4 && rounds != 4 ? 2 : Unroll;
    up_gemm_tile<C2, Paired, width, Ring, Ahead, decltype(narrow)::value, rounds, Layout, Select, Quad, Striped>(
        xq, xs, w1_pool_ptr, s1, w3_pool_ptr, s3, I, rw, it, bx, prow, hq, hs, topk, sA);
  };
  if constexpr (Trim && Layout == 4) {
    // A one-tile tail can omit three quarters of the m16 updates.
    // Keep the column partition, K order and rowwise rounding intact.
    static_assert(Quad);
    if (it.n <= 16) return tile(std::false_type{}, std::integral_constant<int, 1>{});
  } else if constexpr (Trim) {
    // Uniform within the CTA. No second grid or item-list traversal.
    if (it.n <= 16) return tile(std::true_type{}, std::integral_constant<int, 1>{});
    if (it.n <= 32) return tile(std::true_type{}, std::integral_constant<int, 2>{});
  }
  if constexpr (Layout == 4) {
    static_assert(Ahead);
    tile(std::false_type{}, std::integral_constant<int, 4>{});
  } else if constexpr (Layout == 3) {
    static_assert(Ahead && Trim);
    tile(std::true_type{}, std::integral_constant<int, 4>{});
  } else {
    tile(std::false_type{}, std::integral_constant<int, 2>{});
  }
}

// Each warp owns 64 rows x 16 output columns. Reusing B across all four
// m16 tiles halves the B loads vs two independent 32-row warp groups.
// Decode each weight scale once per CTA and stage activation scales
// once per live row. Both widths keep exactly the same MMA K order.
constexpr int paired_down_bytes(int steps, bool select = false) {
  return 3 * 64 * 128 + (select ? 64 : 16 * 8 + 64) * steps * sizeof(uint32_t);
}
#include "ds41_pair12.cuh"

// All warps have consumed the last A tile. Reuse its storage to turn
// m16n8 fragments from eight warps into one coalesced 128-column panel.
// There are 64 u32 per row, so the XOR below preserves 16-byte alignment.
template<bool Fold, int MM>
__device__ __forceinline__ void down_store_panel(float (&acc)[MM][2][4], uint8_t* shared, uint8_t* out,
                                                 int elements, Item it, int bx) {
  static_assert(MM >= 1 && MM <= 4);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  auto* buf = reinterpret_cast<uint32_t*>(shared);
  auto address = [&](int r, int c) { return buf + r * 64 + (c ^ ((r & 7) * 4)); };
  __syncthreads();
#pragma unroll
  for (int m = 0; m < MM; ++m) {
    auto pair = [&](int t, int h) {
      const auto p = __floats2bfloat162_rn(acc[m][t][2*h], acc[m][t][2*h+1]);
      return uint32_t(__bfloat16_as_ushort(p.x)) | (uint32_t(__bfloat16_as_ushort(p.y)) << 16);
    };
    // Four 8x8 matrices: top-left, bottom-left, top-right, bottom-right.
    auto* dst = address(m * 16 + (lane & 15), warp * 8 + 4 * (lane >> 4));
    const auto p = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0],{%1,%2,%3,%4};"
                 :: "r"(p), "r"(pair(0,0)), "r"(pair(0,1)), "r"(pair(1,0)), "r"(pair(1,1)) : "memory");
  }
  __syncthreads();
#pragma unroll
  for (int m = 0; m < MM; ++m) {
    const int row = m * 16 + tid / 16, col = lane & 15;
    if (row < it.n) {
      const int j = ((it.off + row) * H + bx * 128) / 8 + col;
      ds41_pair12::store8<Fold>(out, elements, j, *reinterpret_cast<const uint4*>(address(row, 4 * col)));
    }
  }
}

template <int Steps, bool Packet = false, bool Trim = false, bool Select = false, bool Align = false,
          bool StorePanel = false, bool Fold = false, bool Compact = false>
__global__ __launch_bounds__(256, 2) void down_gemm_paired(
    const uint8_t* __restrict__ hq, const uint8_t* __restrict__ hs, const uint8_t* __restrict__ w2_pool_ptr, ScaleV s2,
    const int* __restrict__ G, const Item* __restrict__ items, __nv_bfloat16* __restrict__ out, int panel, int elements) {
  static_assert(!Compact || Select);
  constexpr int I = Steps * 128, stage = 64 * 128;
  int bx = blockIdx.x, by = blockIdx.y;
  if constexpr (Align) {
    static_assert(Packet && Select);
    pdl_entry();
    const int n = *(const volatile int*)G;
    if (by >= n) return;
    paired_panel(items, n, 64, bx, by);
  } else {
    if (panel > 1) {
      const int nx = gridDim.x, ny = gridDim.y;
      const int lin = by * nx + bx;
      const int g0 = (lin / (nx * panel)) * panel;
      const int gw = min(panel, ny - g0);
      const int rem = lin - g0 * nx;
      by = g0 + rem % gw;
      bx = rem / gw;
    }
    pdl_entry();
    if (by >= *(const volatile int*)G) return;
  }
  extern __shared__ __align__(16) uint8_t sA[];
  Item it = items[by];
  const uint8_t* w2 = w2_pool_ptr;
  mapped_down(it, w2, s2);
  const int tid = threadIdx.x, warp = tid / 32, lane = tid & 31, g = lane / 4, q = lane & 3;
  const int nb = bx * 128 + warp * 16;
  const int tile = (it.e * H + nb) / 8;
  const uint8_t* wb = w2 + (long long)tile * Steps * 512 + lane * 16;
  // One CTA owns an item. All threads see the same length after pdl_entry.
  // Keep the previous reduction depth and shared-memory strides, but skip
  // complete 16-row fragments of the last item of each expert.
  auto project = [&](auto rows) {
    constexpr int MM = decltype(rows)::value;
    // Issue two stages before the scalar loads. The first CTA barrier
    // below publishes both scale arrays before any warp consumes them.
    auto load_a = [&](int s) {
      const int r0 = tid / 8, c = tid & 7;
#pragma unroll
      for (int j = 0; j < (MM + 1) / 2; ++j) {
        const int r = r0 + 32 * j;
        if (r >= MM * 16) continue;
        const bool live = r < it.n;
        cpa16(sA + (s % 3) * stage + r * 128 + (c ^ (r & 7)) * 16,
              hq + (it.off + (live ? r : 0)) * I + s * 128 + c * 16, live);
      }
    };

    // One register per two steps, with the two selectors identifying
    // the time step and the tile. Clamp the unused half of odd Steps.
    constexpr bool SelectA = Select && Steps == 6;
    uint32_t dw[(Steps+1)/2];
    if constexpr (Select) {
      int t = tile + (q&1);
      if constexpr (Compact) {
        S1Row<Steps, Steps == 6 ? 1 : 2> code;
        code.read(s2, t*8 + g);
#pragma unroll
        for (int j = 0; j < (Steps+1)/2; ++j) {
          if constexpr (Steps == 6)
            dw[j] = __byte_perm(code.decode(2*j), code.decode(2*j+1), q&2 ? 0x7654 : 0x3210);
          else
            dw[j] = code.decode(min(2*j+(q>>1), Steps-1));
        }
      } else {
        uint4 info = __ldg(s2.desc + t);
        int raw = (int)info.z;
        uint32_t base = paired_base(info,g);
#pragma unroll
        for (int j = 0; j < (Steps+1)/2; ++j) {
          int pos = min(2*j+(q>>1),Steps-1)*8 + g;
          dw[j] = raw >= 0 ? __ldg(reinterpret_cast<const uint32_t*>(s2.raw) + raw*Steps*8 + pos)
                           : base + paired_spread(__ldg(s2.code + t*Steps*8 + pos));
        }
      }
    }
    load_a(0);
    cpa_commit();
    load_a(1);
    cpa_commit();
    const uint32_t* hsp = reinterpret_cast<const uint32_t*>(hs) + it.off * Steps;
    uint32_t* sc = reinterpret_cast<uint32_t*>(sA + 3 * stage);
    uint32_t* act_scales = Select ? sc : sc + 16 * Steps * 8;
#pragma unroll
    for (int u = tid; u < Steps * 64; u += 256) {
      const int r = u & 63;
      act_scales[u] = r < it.n ? __ldg(hsp + (u >> 6) * it.n + r) : 0u;
    }
    if constexpr (!Select) {
      const int tile_base = tile - warp * 2;
#pragma unroll
      for (int u = tid; u < 16 * Steps * 8; u += 256) {
        const int t = u / (Steps * 8), v = u % (Steps * 8);
        const uint4 d = __ldg(s2.desc + tile_base + t);
        const int raw = (int)d.z;
        sc[u] = raw >= 0 ? __ldg(reinterpret_cast<const uint32_t*>(s2.raw) + raw * Steps * 8 + v)
                         : paired_base(d, v) + paired_spread(__ldg(s2.code + tile_base * Steps * 8 + u));
      }
    }

    float acc[MM][2][4] = {};
#pragma unroll
    for (int s = 0; s < Steps; ++s) {
      cpa_wait<1>();
      __syncthreads();
      if (s + 2 < Steps) load_a(s + 2);
      cpa_commit();
      uint32_t sa[4], sb[2];
      uint4 bw[2];
#pragma unroll
      for (int m = 0; m < (SelectA ? (MM+1)/2 : MM); ++m) {
        const int r = SelectA ? m*32 + g + 8*q : m*16 + g + 8*(lane&1);
        sa[m] = act_scales[s * 64 + r];
      }
#pragma unroll
      for (int t = 0; t < 2; ++t) {
        bw[t] = __ldg(reinterpret_cast<const uint4*>(wb + (t * Steps + s) * 512));
        sb[t] = Select ? dw[s/2] : sc[(2 * warp + t) * Steps * 8 + s * 8 + g];
      }
#pragma unroll
      for (int kb = 0; kb < 4; ++kb) {
        uint32_t a[4][4];
#pragma unroll
        for (int m = 0; m < MM; ++m) {
          const int row = m * 16 + (lane & 15);
          const uint8_t* p = sA + (s % 3) * stage + row * 128 + ((kb * 2 + lane / 16) ^ (row & 7)) * 16;
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                       : "=r"(a[m][0]), "=r"(a[m][1]), "=r"(a[m][2]), "=r"(a[m][3])
                       : "r"((unsigned)__cvta_generic_to_shared(p)));
        }
#pragma unroll
        for (int t = 0; t < 2; ++t) {
          const uint32_t w = kb == 0 ? bw[t].x : kb == 1 ? bw[t].y : kb == 2 ? bw[t].z : bw[t].w;
          uint32_t b0, b1;
          b_split(w, b0, b1);
#pragma unroll
          for (int m = 0; m < MM; ++m)
            mma_mx_bid(acc[m][t], a[m][0], a[m][1], a[m][2], a[m][3], b0, b1,
                       sa[SelectA ? m/2 : m], (uint16_t)kb, sb[t], (uint16_t)kb,
                       SelectA ? (m&1) : 0, Select ? t + 2*(s&1) : 0);
        }
      }
    }
    cpa_wait<0>();
    if constexpr (StorePanel) {
      static_assert(Packet && Select);
      down_store_panel<Fold>(acc, sA, reinterpret_cast<uint8_t*>(out), elements, it, bx);
      return;
    }
#pragma unroll
    for (int m = 0; m < MM; ++m) {
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const int r = m * 16 + hh * 8 + g;
        auto pair = [&](int t) {
          const __nv_bfloat162 z = __floats2bfloat162_rn(acc[m][t][hh * 2], acc[m][t][hh * 2 + 1]);
          return (uint32_t)__bfloat16_as_ushort(z.x) | ((uint32_t)__bfloat16_as_ushort(z.y) << 16);
        };
        const uint32_t u = pair(0), v = pair(1);
        if constexpr (Packet) {
          // Neighboring lanes each own a pair of columns from both halves.
          // Put four consecutive columns in the same lane before encoding.
          const bool odd = q & 1;
          const uint32_t peer = __shfl_xor_sync(0xffffffffu, odd ? u : v, 1);
          const int group = ((it.off + r) * H + nb) / 4 + int(odd) * 2 + q / 2;
          ds41_pair12::store(reinterpret_cast<uint8_t*>(out), elements, group,
                            odd ? peer : u, odd ? v : peer, r < it.n);
        } else if constexpr (Steps == 9) {
          // Exchange one word with the adjacent row. Active lanes then write
          // a full aligned 32 B sector. Shuffle before any row predicate.
          const bool odd = g & 1;
          const uint32_t peer = __shfl_xor_sync(0xffffffffu, odd ? u : v, 4);
          const int even = r & ~1;
          auto* p = reinterpret_cast<uint32_t*>(out + (long long)it.off * H + nb + 8 * odd + 2 * q);
          if (even < it.n) __stcs(p + even * (H / 2), odd ? peer : u);
          if (even + 1 < it.n) __stcs(p + (even + 1) * (H / 2), odd ? v : peer);
        } else if (r < it.n) {
          auto* p = reinterpret_cast<uint32_t*>(out + (long long)(it.off + r) * H + nb + 2 * q);
          __stcs(p, u);
          __stcs(p + 4, v);
        }
      }
    }
  };
  if constexpr (Trim) {
    if constexpr (Steps == 6 || !Packet) {
      if (it.n <= 16) return project(std::integral_constant<int, 1>{});
    }
    if (it.n <= 32) return project(std::integral_constant<int, 2>{});
    if constexpr (Steps == 6 || !Packet) {
      if (it.n <= 48) return project(std::integral_constant<int, 3>{});
    }
  }
  project(std::integral_constant<int, 4>{});
}

// ---- Prefill down as a grouped GEMM (the up_gemm scheme): block = one item's 64 rows x 128 output columns (16 w2 tiles
// of 8), 8 warps (2 row halves x 4 groups of 32 columns), I in steps of 128 through shared memory, UG_NS stages in flight.
// down_mx<4> reads the item's A rows from global memory in every warp and the weights into registers without prefetch;
// here each block loads both once per step. Same MMA sequence per output as down_mx (bitwise equal).
template <int RT, int BN = 128> struct DgStageT { uint8_t a[RT][UG_AP]; uint32_t as[RT]; uint4 b[BN / 8][32]; uint32_t bs[BN / 8][8]; uint8_t bc[BN / 8][8]; };
template <int RT, int BN, int NS, bool C2, class OT = float>
__global__ __launch_bounds__(256, (((RT == 64 && BN == 128) || (RT == 128 && BN == 64)) && NS == 2) ? 2 : 1) void down_gemm(const uint8_t* __restrict__ hq, const uint8_t* __restrict__ hs, const uint8_t* __restrict__ w2_pool_ptr,
    ScaleV s2, int I, const int* __restrict__ G, const Item* __restrict__ items, OT* __restrict__ out, int c0, int ldo, int panel, int stcs) {
  constexpr int NT = BN / 8, WMR = RT / 32, WNC = 8 / WMR, TPW = NT / WNC, AJ = RT * 8 / 256, BJ = (NT * 32) / 256, BS_TH = 2 * NT;
  int bx = blockIdx.x, by = blockIdx.y;
  if (panel > 1) {
    const int nx = gridDim.x, ny = gridDim.y;
    const int lin = by * nx + bx;
    const int g0 = (lin / (nx * panel)) * panel;
    const int gw = min(panel, ny - g0);
    const int rem = lin - g0 * nx;
    by = g0 + (rem % gw);
    bx = rem / gw;
  }
  pdl_entry();
  if (by >= *(const volatile int*)G) return;
  extern __shared__ __align__(16) unsigned char dg_smem[];
  DgStageT<RT, BN>* st = reinterpret_cast<DgStageT<RT, BN>*>(dg_smem);
  Item it = items[by];
  const uint8_t* w2 = w2_pool_ptr;
  if constexpr (C2) mapped_down(it, w2, s2);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, q = lane & 3;
  const int wm = warp / WNC, wn = warp % WNC;
  const int nb = c0 + bx * BN;   // output columns [c0, ..) into out rows of ldo (a column pass, see moe_mx)
  const int steps = I / 128;
  // load jobs: A rows (AJ x 16 B), A scales (threads < RT), B blocks (BJ x 16 B), B scales (threads < BS_TH)
  int a_row[AJ]; const uint8_t* a_src[AJ]; bool a_ok[AJ];
  for (int j = 0; j < AJ; ++j) {
    const int i = tid + 256 * j, r = i >> 3;
    a_row[j] = r; a_ok[j] = r < it.n;
    a_src[j] = hq + (long long)(it.off + (a_ok[j] ? r : 0)) * I + (i & 7) * 16;
  }
  const uint8_t* as_src = hs + (long long)(it.off + (tid < RT && tid < it.n ? tid : 0)) * (I / 32);
  const uint8_t* b_src[BJ];
  for (int j = 0; j < BJ; ++j) {
    const int i = tid + 256 * j, t = i >> 5, l = i & 31;
    const long long tile = ((long long)it.e * H + nb + 8 * t) / 8;
    b_src[j] = w2 + tile * steps * 512 + l * 16;
  }
  const uint8_t* bs_src = nullptr; bool bs_raw = true;   // (as up_gemm)
  if (tid < BS_TH) {
    const int t = tid >> 1;
    const long long tile = ((long long)it.e * H + nb + 8 * t) / 8;
    if (!C2) bs_src = s2.raw + tile * steps * 32 + (tid & 1) * 16;
    else {
      const int ri = (int)__ldg(s2.desc + tile).z;
      bs_raw = ri >= 0;
      bs_src = bs_raw ? s2.raw + (long long)ri * steps * 32 + (tid & 1) * 16 : s2.code + tile * steps * 8;
    }
  }
  auto load = [&](int s, DgStageT<RT, BN>& b) {
    for (int j = 0; j < AJ; ++j) cpa16(&b.a[a_row[j]][((tid + 256 * j) & 7) * 16], a_src[j] + s * 128, a_ok[j]);
    if (tid < RT) cpa4(&b.as[tid], as_src + s * 4, tid < it.n);
    for (int j = 0; j < BJ; ++j) { const int i = tid + 256 * j; cpa16(&b.b[i >> 5][i & 31], b_src[j] + s * 512, true); }
    if (tid < BS_TH) {
      if (bs_raw) cpa16(reinterpret_cast<uint8_t*>(&b.bs[tid >> 1][0]) + (tid & 1) * 16, bs_src + s * 32, true);
      else if (!(tid & 1)) cpa8(&b.bc[tid >> 1][0], bs_src + s * 8);
    }
  };
  uint32_t bmul[TPW]; uint32_t rawm = 0;
  if (C2)
    for (int t = 0; t < TPW; ++t) {
      const long long tile = ((long long)it.e * H + nb + 8 * (wn * TPW + t)) / 8;
      const uint4 d = __ldg(s2.desc + tile);
      if ((int)d.z >= 0) rawm |= 1u << t;
      bmul[t] = (((g < 4 ? d.x : d.y) >> (8 * (g & 3))) & 0xFFu) * 0x01010101u;
    }
  float acc[2][TPW][4];
  for (int m = 0; m < 2; ++m) for (int t = 0; t < TPW; ++t) for (int c = 0; c < 4; ++c) acc[m][t][c] = 0.f;
#pragma unroll
  for (int s = 0; s < NS - 1; ++s) { if (s < steps) load(s, st[s]); cpa_commit(); }
  for (int s = 0; s < steps; ++s) {
    cpa_wait<NS - 2>();
    __syncthreads();
    if (s + NS - 1 < steps) load(s + NS - 1, st[(s + NS - 1) % NS]);
    cpa_commit();
    const DgStageT<RT, BN>& b = st[s % NS];
    uint4 bw[TPW]; uint32_t bsc[TPW];
#pragma unroll
    for (int t = 0; t < TPW; ++t) {
      bw[t] = b.b[wn * TPW + t][lane];
      bsc[t] = (!C2 || ((rawm >> t) & 1)) ? b.bs[wn * TPW + t][g] : bmul[t] + s2_spread(b.bc[wn * TPW + t][g]);
    }
    uint32_t sfa4[2];
    for (int m = 0; m < 2; ++m) sfa4[m] = b.as[wm * 32 + m * 16 + (lane >> 2) + 8 * (lane & 1)];
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      uint32_t a[2][4];
#pragma unroll
      for (int m = 0; m < 2; ++m) {
        const int r0 = wm * 32 + m * 16 + g;
        a_split(*reinterpret_cast<const uint2*>(&b.a[r0][kb * 32 + 8 * q]), a[m][0], a[m][2]);
        a_split(*reinterpret_cast<const uint2*>(&b.a[r0 + 8][kb * 32 + 8 * q]), a[m][1], a[m][3]);
      }
#pragma unroll
      for (int t = 0; t < TPW; ++t) {
        const uint32_t w = kb == 0 ? bw[t].x : kb == 1 ? bw[t].y : kb == 2 ? bw[t].z : bw[t].w;
        uint32_t b0, b1;
        b_split(w, b0, b1);
        for (int m = 0; m < 2; ++m) mma_mx_bid(acc[m][t], a[m][0], a[m][1], a[m][2], a[m][3], b0, b1, sfa4[m], (uint16_t)kb, bsc[t], (uint16_t)kb);
      }
    }
  }
  cpa_wait<0>();
  const int n0 = nb + wn * 8 * TPW;
  for (int m = 0; m < 2; ++m)
    for (int hh = 0; hh < 2; ++hh) {
      const int r = wm * 32 + m * 16 + hh * 8 + g;
      if (r >= it.n) continue;
      OT* o = out + (long long)(it.off + r) * ldo + (n0 - c0) + 2 * q;
      for (int t = 0; t < TPW; ++t) {
        if constexpr (std::is_same<OT, float>::value) {
          const float2 v = make_float2(acc[m][t][hh * 2], acc[m][t][hh * 2 + 1]);
          if (stcs) __stcs(reinterpret_cast<float2*>(o + 8 * t), v);
          else *reinterpret_cast<float2*>(o + 8 * t) = v;
        } else {
          const __nv_bfloat162 v = __floats2bfloat162_rn(acc[m][t][hh * 2], acc[m][t][hh * 2 + 1]);
          if (stcs) __stcs(reinterpret_cast<uint32_t*>(o + 8 * t), *reinterpret_cast<const uint32_t*>(&v));
          else *reinterpret_cast<__nv_bfloat162*>(o + 8 * t) = v;
        }
      }
    }
}


// ---- Wave 1B: 2-CTA/SM zero-bank-conflict zero-spill down_gemm_v2 (DS41_DOWN_V2=1, L0 bit-exact to down_gemm) ----
template <int RT, int BN, int NS, bool C2, class OT = float, int Compact = 0>
__global__ __launch_bounds__(256, 2) void down_gemm_v2(const uint8_t* __restrict__ hq, const uint8_t* __restrict__ hs,
    const uint8_t* __restrict__ w2_pool_ptr, ScaleV s2, int I, const int* __restrict__ G, const Item* __restrict__ items,
    OT* __restrict__ out, int c0, int ldo, int panel, int stcs) {
  constexpr int NT = BN / 8;                  // 16 for BN=128
  constexpr int M_TILES = (RT / 2) / 16;      // 4 for RT=128, 2 for RT=64
  constexpr int TPW = NT / 4;                 // 4 for BN=128
  constexpr int AJ = (RT * 8) / 256;          // 4 for RT=128, 2 for RT=64
  int bx = blockIdx.x, by = blockIdx.y;
  if (panel > 1) {
    const int nx = gridDim.x, ny = gridDim.y;
    const int lin = by * nx + bx;
    const int g0 = (lin / (nx * panel)) * panel;
    const int gw = min(panel, ny - g0);
    const int rem = lin - g0 * nx;
    by = g0 + (rem % gw);
    bx = rem / gw;
  }
  pdl_entry();
  if (by >= *(const volatile int*)G) return;
  extern __shared__ __align__(16) uint8_t sA[];   // [NS][RT][128]
  Item it = items[by];
  const uint8_t* w2 = w2_pool_ptr;
  if constexpr (C2) mapped_down(it, w2, s2);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, q = lane & 3;
  const int wm = warp >> 2, wn = warp & 3;
  const int nb = c0 + bx * BN;
  const int steps = I / 128;

  const int c8_a = tid & 7, r0_a = tid >> 3;
  const uint32_t swz0 = (uint32_t)(r0_a * 128 + ((c8_a ^ (r0_a & 7)) << 4));
  const uint8_t* const hq_off = hq + (long long)it.off * I + c8_a * 16;
  const uint8_t* const hs_off = hs + (long long)it.off * (I / 32);

  const long long tile0 = ((long long)it.e * H + nb + wn * TPW * 8) / 8;
  const uint8_t* const w2_base = w2 + tile0 * steps * 512 + lane * 16;
  const uint8_t* const s2_raw0 = C2 ? nullptr : s2.raw + tile0 * steps * 32 + g * 4;

  int c2_ri[C2 ? TPW : 1];
  uint32_t c2_bmul[C2 ? TPW : 1];
  DownScale<Compact, C2> packed[Compact ? TPW : 1];
  if constexpr (Compact) {
#pragma unroll
    for (int t = 0; t < TPW; ++t) packed[t].read(s2, tile0 + t, steps, g);
  } else if constexpr (C2) {
#pragma unroll
    for (int t = 0; t < TPW; ++t) {
      const uint4 d = __ldg(s2.desc + tile0 + t);
      c2_ri[t] = (int)d.z;
      c2_bmul[t] = (c2_ri[t] >= 0) ? 0u : ((((g < 4 ? d.x : d.y) >> (8 * (g & 3))) & 0xFFu) * 0x01010101u);
    }
  }

  auto load_a = [&](int s, uint8_t* dst) {
    const uint8_t* const base = hq_off + s * 128;
#pragma unroll
    for (int j = 0; j < AJ; ++j) {
      const int r = r0_a + 32 * j;
      const bool ok = r < it.n;
      cpa16(dst + swz0 + j * (32 * 128), base + (long long)(ok ? r : 0) * I, ok);
    }
  };

  float acc[M_TILES][TPW][4];
#pragma unroll
  for (int m = 0; m < M_TILES; ++m)
#pragma unroll
    for (int t = 0; t < TPW; ++t)
      acc[m][t][0] = acc[m][t][1] = acc[m][t][2] = acc[m][t][3] = 0.f;

#pragma unroll
  for (int s = 0; s < NS - 1; ++s) { if (s < steps) load_a(s, sA + (size_t)s * RT * 128); cpa_commit(); }

  for (int s = 0; s < steps; ++s) {
    cpa_wait<NS - 2>();
    __syncthreads();
    if (s + NS - 1 < steps) load_a(s + NS - 1, sA + (size_t)((s + NS - 1) % NS) * RT * 128);
    cpa_commit();

    uint32_t sfa4[M_TILES];
#pragma unroll
    for (int m = 0; m < M_TILES; ++m) {
      const int rs = wm * (M_TILES * 16) + m * 16 + (lane >> 2) + 8 * (lane & 1);
      sfa4[m] = (rs < it.n) ? __ldg(reinterpret_cast<const uint32_t*>(hs_off + (long long)rs * (I / 32) + s * 4)) : 0u;
    }

    uint4 bw[TPW];
    uint32_t bsc[TPW];
#pragma unroll
    for (int t = 0; t < TPW; ++t) {
      bw[t] = __ldg(reinterpret_cast<const uint4*>(w2_base + (long long)t * steps * 512 + s * 512));
      if constexpr (!C2) {
        bsc[t] = __ldg(reinterpret_cast<const uint32_t*>(s2_raw0 + (long long)t * steps * 32 + s * 32));
      } else if constexpr (Compact) {
        bsc[t] = packed[t].at(s);
      } else {
        bsc[t] = (c2_ri[t] >= 0)
            ? __ldg(reinterpret_cast<const uint32_t*>(s2.raw + (long long)c2_ri[t] * steps * 32 + g * 4 + s * 32))
            : (c2_bmul[t] + s2_spread(__ldg(s2.code + (tile0 + t) * steps * 8 + g + s * 8)));
      }
    }

    const uint8_t* const a_cur = sA + (size_t)(s % NS) * RT * 128;
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      const int c8 = kb * 2 + (q >> 1);
      const int off = ((c8 ^ g) << 4) + ((q & 1) << 3);
      uint32_t a[M_TILES][4];
#pragma unroll
      for (int m = 0; m < M_TILES; ++m) {
        const int r0 = wm * (M_TILES * 16) + m * 16 + g;
        a_split(*reinterpret_cast<const uint2*>(a_cur + r0 * 128 + off), a[m][0], a[m][2]);
        a_split(*reinterpret_cast<const uint2*>(a_cur + (r0 + 8) * 128 + off), a[m][1], a[m][3]);
      }
#pragma unroll
      for (int t = 0; t < TPW; ++t) {
        const uint32_t w = kb == 0 ? bw[t].x : kb == 1 ? bw[t].y : kb == 2 ? bw[t].z : bw[t].w;
        uint32_t b0, b1;
        b_split(w, b0, b1);
#pragma unroll
        for (int m = 0; m < M_TILES; ++m)
          mma_mx_bid(acc[m][t], a[m][0], a[m][1], a[m][2], a[m][3], b0, b1, sfa4[m], (uint16_t)kb, bsc[t], (uint16_t)kb);
      }
    }
  }
  cpa_wait<0>();

  const int n0 = nb + wn * 8 * TPW;
  for (int m = 0; m < M_TILES; ++m)
    for (int hh = 0; hh < 2; ++hh) {
      const int r = wm * (M_TILES * 16) + m * 16 + hh * 8 + g;
      if (r >= it.n) continue;
      OT* o = out + (long long)(it.off + r) * ldo + (n0 - c0) + 2 * q;
#pragma unroll
      for (int t = 0; t < TPW; ++t) {
        if constexpr (std::is_same<OT, float>::value) {
          const float2 v = make_float2(acc[m][t][hh * 2], acc[m][t][hh * 2 + 1]);
          if (stcs) __stcs(reinterpret_cast<float2*>(o + 8 * t), v);
          else *reinterpret_cast<float2*>(o + 8 * t) = v;
        } else {
          *reinterpret_cast<__nv_bfloat162*>(o + 8 * t) = __floats2bfloat162_rn(acc[m][t][hh * 2], acc[m][t][hh * 2 + 1]);
        }
      }
    }
}

// (Not GLM's fp8.cu / fp8_skinny.cuh: those take FP32 / Half activations and one scale per weight row; DeepSeek's FP8
// linears are act_quant E4M3 activations and 32x32 E8M0 weight blocks, the block-scaled MMA's own operands.)
// ---- FP8 GEMV for a few rows (decode batches, speculative verify) on the block-scaled MMA: y [m, n] FP32 = A . W^T,
// m <= 16 (one m16 tile, rows >= m are zeros), A E4M3 + UE8M0 per 32 (act_quant), W E4M3 [n, k] + E8M0 per 32x32.
// Warp = one n8 tile (8 weight rows). Weights stream like the CUDA-core GEMV: every lane reads 16 contiguous bytes of
// its row per 64-byte span (two 32-blocks; lanes q = 0, 1 hold block 0, q = 2, 3 block 1), and one shuffle with lane
// q ^ 2 gives every lane the 8 bytes of each block the MMA wants from it (block 0: q -> bytes [8 q, 8 q + 8) of the
// block, from lane q >> 1's chunk half q & 1; block 1 likewise from lanes 2, 3). The cost hardly depends on m (the
// CUDA-core GEMV's grows linearly: 1.85x at m = 2, 3.6x at m = 4).
// S > 1 (few weight rows: too few warps to stream at full bandwidth): the block's 8 warps take 8 / S row tiles, the S
// warps of a tile each a contiguous 1 / S of the K spans, summed in shared memory in slice order (deterministic; S
// depends on the shape only, so a row's result does not depend on m).
// MT m16 tiles (DS41_GEMV32: MT = 2 for 17..32 rows): the weight fragment of a span feeds one MMA per tile; tile t's
// rows 16 t + r get exactly the MMA / slice / reduction sequence that row r gets with MT = 1 (bitwise a <= 16-row call).
template <int U, int S, int MT = 1>
// aq null: x BF16 [m, k] is act-quantized by the CTA into shared memory first (one warp per 32-block, the same scale
// and bytes as act_quant_fp8_kernel; dynamic shared memory m k + m k / 32 bytes), so no separate quantization kernel;
// else aq / as_ are the quantized input in global memory. ob16: y is BF16 (rounded sums).
// job: an mHC mix job run by the grid's first job.ctas CTAs (ds41_hc_job.cuh; kind 0: none)
__global__ __launch_bounds__(256) void fp8_gemv_mx(const __nv_bfloat16* __restrict__ x, const uint8_t* aq, const uint8_t* as_,
    const uint8_t* __restrict__ w, const uint8_t* __restrict__ ws, void* __restrict__ yv, int m, int n, int k, int ob16, HcJob job) {
  float* y = reinterpret_cast<float*>(yv);
  extern __shared__ __align__(16) uint8_t gq_smem[];
  pdl_trigger();
  if (hcj::run(job)) return;
  const int bx = blockIdx.x - (job.kind ? job.ctas : 0);
  const int lane = threadIdx.x & 31, g = lane >> 2, q = lane & 3;
  const int wid = threadIdx.x >> 5, slice = wid % S;
  const int n0 = (bx * (8 / S) + wid / S) * 8;
  const int kb = k / 32;
  const int ns = kb / 2, s_lo = slice * ns / S, s_hi = (slice + 1) * ns / S;
  float acc[MT][4];
#pragma unroll
  for (int t = 0; t < MT; ++t) { acc[t][0] = 0.f; acc[t][1] = 0.f; acc[t][2] = 0.f; acc[t][3] = 0.f; }
  const int row = min(n0 + g, n - 1);
  const uint8_t* wr = w + (long long)row * k + 16 * q;
  const uint8_t* wsr = ws + (long long)(min(n0, n - 8) >> 5) * kb;
  // weights of U spans (and their scales) into registers
  auto ldw = [&](uint4* wv, uint32_t (*sb)[2], int sp0) {
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const int sp = sp0 + u;
      if (sp < s_hi) {
        wv[u] = __ldcs(reinterpret_cast<const uint4*>(wr + sp * 64));
        sb[u][0] = __ldg(wsr + 2 * sp); sb[u][1] = __ldg(wsr + 2 * sp + 1);
      }
    }
  };
  // the first weights load while the previous kernel still runs (PDL); activations only after the wait
  uint4 wv[U]; uint32_t sb[U][2];
  if (n0 < n) ldw(wv, sb, s_lo);
  pdl_wait();
  if (!aq) {
    uint8_t* qs = gq_smem;
    uint8_t* ss = gq_smem + (long long)m * k;
    // 4 lanes per 32-block, 8 values each: 64 blocks per pass of the CTA
    const int nb = m * kb;
    for (int b0 = (threadIdx.x >> 2); b0 < ((nb + 63) / 64) * 64; b0 += 64) {
      const bool ok = b0 < nb;
      const uint4 raw = ok ? *reinterpret_cast<const uint4*>(x + (long long)b0 * 32 + 8 * (threadIdx.x & 3)) : make_uint4(0, 0, 0, 0);
      const __nv_bfloat16* hv = reinterpret_cast<const __nv_bfloat16*>(&raw);
      float f[8], a = 0.f;
#pragma unroll
      for (int j = 0; j < 8; ++j) { f[j] = __bfloat162float(hv[j]); a = fmaxf(a, fabsf(f[j])); }
      a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 1));
      a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 2));
      const uint32_t e = aq_scale(a);
      uint32_t lo = 0, hi = 0;
#pragma unroll
      for (int j = 0; j < 4; ++j) { lo |= (uint32_t)aq_byte(f[j], e) << (8 * j); hi |= (uint32_t)aq_byte(f[j + 4], e) << (8 * j); }
      if (ok) {
        *reinterpret_cast<uint2*>(qs + (long long)b0 * 32 + 8 * (threadIdx.x & 3)) = make_uint2(lo, hi);
        if ((threadIdx.x & 3) == 0) ss[b0] = (uint8_t)e;
      }
    }
    __syncthreads();
    aq = qs; as_ = ss;
  }
  if (n0 < n) {
    const uint8_t* a0p[MT]; const uint8_t* a1p[MT]; const uint8_t* asp[MT]; bool z0[MT], z1[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) {
      const int r0 = g + 16 * t, r1 = g + 8 + 16 * t, rs = (lane >> 2) + 8 * (lane & 1) + 16 * t;
      a0p[t] = aq + (long long)(r0 < m ? r0 : 0) * k + 8 * q;
      a1p[t] = aq + (long long)(r1 < m ? r1 : 0) * k + 8 * q;
      z0[t] = r0 >= m; z1[t] = r1 >= m;
      asp[t] = as_ + (long long)(rs < m ? rs : 0) * kb;
    }
    // per 64-byte span: lane holds bytes [16 q, 16 q + 16); block c (0, 1) of the span needs, at lane q, bytes
    // [8 q, 8 q + 8) of the block = span bytes [32 c + 8 q, +8): held by lane 2 c + (q >> 1), half q & 1
    const int src_hi = q >> 1;                                  // which lane of the block's pair holds my bytes
    const int half = q & 1;
    for (int sp0 = s_lo; sp0 < s_hi; sp0 += U) {
      uint2 x0[MT][U][2], x1[MT][U][2]; uint32_t sa[MT][U][2];
  #pragma unroll
      for (int u = 0; u < U; ++u) {
        const int sp = sp0 + u;
        if (sp < s_hi) {
          for (int c = 0; c < 2; ++c) {
            const int b = 2 * sp + c;
  #pragma unroll
            for (int t = 0; t < MT; ++t) {
              x0[t][u][c] = z0[t] ? make_uint2(0, 0) : *reinterpret_cast<const uint2*>(a0p[t] + b * 32);
              x1[t][u][c] = z1[t] ? make_uint2(0, 0) : *reinterpret_cast<const uint2*>(a1p[t] + b * 32);
              sa[t][u][c] = asp[t][b];
            }
          }
        }
      }
      // the next U spans' weights load while these compute
      uint4 nw[U]; uint32_t nsb[U][2];
      if (sp0 + U < s_hi) ldw(nw, nsb, sp0 + U);
  #pragma unroll
      for (int u = 0; u < U; ++u) {
        if (sp0 + u >= s_hi) break;
  #pragma unroll
        for (int c = 0; c < 2; ++c) {
          // my 8 bytes of block c sit in quad lane 2 c + (q >> 1), half q & 1 (every lane shuffles: uniform)
          const int src = (lane & ~3) + 2 * c + src_hi;
          const uint32_t vx = __shfl_sync(0xffffffffu, wv[u].x, src), vy = __shfl_sync(0xffffffffu, wv[u].y, src);
          const uint32_t vz = __shfl_sync(0xffffffffu, wv[u].z, src), vw = __shfl_sync(0xffffffffu, wv[u].w, src);
          const uint32_t lo = half ? vz : vx, hi = half ? vw : vy;
          uint32_t bb0, bb1;
          a_split(make_uint2(lo, hi), bb0, bb1);
  #pragma unroll
          for (int t = 0; t < MT; ++t) {
            uint32_t a0, a1, a2, a3;
            a_split(x0[t][u][c], a0, a2);
            a_split(x1[t][u][c], a1, a3);
            mma_e4(acc[t], a0, a1, a2, a3, bb0, bb1, sa[t][u][c], sb[u][c]);
          }
        }
      }
#pragma unroll
      for (int u = 0; u < U; ++u) { wv[u] = nw[u]; sb[u][0] = nsb[u][0]; sb[u][1] = nsb[u][1]; }
    }
  }
  if (S > 1) {
    __shared__ float4 red[MT][8][32];
#pragma unroll
    for (int t = 0; t < MT; ++t) red[t][wid][lane] = make_float4(acc[t][0], acc[t][1], acc[t][2], acc[t][3]);
    __syncthreads();
    if (slice) return;
#pragma unroll
    for (int t = 0; t < MT; ++t)
      for (int j = 1; j < S; ++j) {
        const float4 o = red[t][wid + j][lane];
        acc[t][0] += o.x; acc[t][1] += o.y; acc[t][2] += o.z; acc[t][3] += o.w;
      }
  }
  if (n0 >= n) return;
  const int c = n0 + 2 * q;
  if (c < n) {
#pragma unroll
    for (int t = 0; t < MT; ++t) {
      const int r0 = g + 16 * t, r1 = g + 8 + 16 * t;
      if (ob16) {
        __nv_bfloat16* yb = reinterpret_cast<__nv_bfloat16*>(yv);
        if (r0 < m) *reinterpret_cast<__nv_bfloat162*>(yb + (long long)r0 * n + c) = __floats2bfloat162_rn(acc[t][0], acc[t][1]);
        if (r1 < m) *reinterpret_cast<__nv_bfloat162*>(yb + (long long)r1 * n + c) = __floats2bfloat162_rn(acc[t][2], acc[t][3]);
      } else {
        if (r0 < m) *reinterpret_cast<float2*>(y + (long long)r0 * n + c) = make_float2(acc[t][0], acc[t][1]);
        if (r1 < m) *reinterpret_cast<float2*>(y + (long long)r1 * n + c) = make_float2(acc[t][2], acc[t][3]);
      }
    }
  }
}

// ---- Dense MXFP4 (E2M1 + per-32 UE8M0) quantizer & block-scaled MMA GEMV (L2 draft head / MTP dense projections):
// Same tile layout as routed experts (`up_mx`): per (tile = n0/8, sp = 0..K/128), 512 packed weight bytes where
// lane (g, q) holds uint4 {b0, b1, b2, b3} (each uint32_t = 8 E2M1 nibbles for K [128*sp + 32*b + 8*q .. +7], low
// nibble even K, high nibble odd K) and 32 scale bytes where row g holds uint32_t {s_b0, s_b1, s_b2, s_b3}.
__device__ __forceinline__ uint32_t quant_e2m1_nib(float v) {
  const uint32_t sign = v < 0.f ? 8u : 0u;
  const float a = fabsf(v);
  uint32_t mag;
  if (a <= 0.25f) mag = 0u;
  else if (a < 0.75f) mag = 1u;
  else if (a <= 1.25f) mag = 2u;
  else if (a < 1.75f) mag = 3u;
  else if (a <= 2.50f) mag = 4u;
  else if (a < 3.50f) mag = 5u;
  else if (a <= 5.00f) mag = 6u;
  else mag = 7u;
  return sign | mag;
}
__device__ __forceinline__ uint32_t mxfp4_scale_byte(float amax) {
  if (!(amax > 0.f)) return 0u;
  const float ratio = fmaxf(amax * (1.0f / 6.0f), 1e-30f);
  const unsigned bits = __float_as_uint(ratio);
  int e = (int)((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0);
  if (e < 0) e = 0;
  if (e > 254) e = 254;
  return (uint32_t)e;
}
// Grid: ((N / 8) * (K / 128)), 128 threads/CTA: g = tid >> 4 (row 0..7), b = (tid >> 2) & 3 (32-block 0..3), q = tid & 3.
template <bool IS_FP8>
__global__ __launch_bounds__(128) void quant_mxfp4_dense_kernel(
    const void* __restrict__ w_src, const uint8_t* __restrict__ s_fp8,
    uint8_t* __restrict__ w_pack, uint8_t* __restrict__ s_pack, int n, int k) {
  const int ns = k >> 7;
  const int tile = blockIdx.x / ns;
  const int sp = blockIdx.x - tile * ns;
  const int tid = threadIdx.x;
  const int g = tid >> 4, b = (tid >> 2) & 3, q = tid & 3;
  const int r = tile * 8 + g;
  const int k0 = (sp << 7) + (b << 5) + (q << 3);
  float f[8], amax = 0.f;
  if constexpr (IS_FP8) {
    const int kb = k >> 5;
    const uint8_t sb = s_fp8[(long long)(r >> 5) * kb + (sp << 2) + b];
    const float sc = __uint_as_float((uint32_t)sb << 23);
    const uint2 raw = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint8_t*>(w_src) + (long long)r * k + k0);
    const uint32_t ww[2] = {raw.x, raw.y};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(ww[i >> 1] >> (16 * (i & 1))), __NV_E4M3);
      const float2 fv = __half22float2(*reinterpret_cast<const __half2*>(&hr));
      f[2 * i] = fv.x * sc;
      f[2 * i + 1] = fv.y * sc;
      amax = fmaxf(amax, fmaxf(fabsf(f[2 * i]), fabsf(f[2 * i + 1])));
    }
  } else {
    const uint4 raw = *reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(w_src) + (long long)r * k + k0);
    const __nv_bfloat16* hv = reinterpret_cast<const __nv_bfloat16*>(&raw);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      f[i] = __bfloat162float(hv[i]);
      amax = fmaxf(amax, fabsf(f[i]));
    }
  }
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
  const uint32_t e = mxfp4_scale_byte(amax);
  const float inv_s = (e > 0u) ? (1.0f / __uint_as_float(e << 23)) : 0.f;
  uint32_t word = 0u;
#pragma unroll
  for (int t = 0; t < 4; ++t) {
    const uint32_t lo = quant_e2m1_nib(f[2 * t] * inv_s);
    const uint32_t hi = quant_e2m1_nib(f[2 * t + 1] * inv_s);
    word |= ((hi << 4) | lo) << (8 * t);
  }
  const long long blk_idx = (long long)tile * ns + sp;
  *reinterpret_cast<uint32_t*>(w_pack + blk_idx * 512 + (g * 4 + q) * 16 + b * 4) = word;
  if (q == 0) s_pack[blk_idx * 32 + g * 4 + b] = (uint8_t)e;
}

// Dense MXFP4 GEMV on sm_121a mma_mx (m <= 32, n % 8 == 0, k % 128 == 0): half the weight bytes of fp8_gemv_mx,
// zero B-fragment shuffles, PDL + HcJob support, inline shared-memory act_quant when !aq.
template <int U, int S, int MT = 1>
__global__ __launch_bounds__(256) void mxfp4_gemv_mx(const __nv_bfloat16* __restrict__ x, const uint8_t* aq, const uint8_t* as_,
    const uint8_t* __restrict__ w, const uint8_t* __restrict__ ws, void* __restrict__ yv, int m, int n, int k, int ob16, HcJob job) {
  float* y = reinterpret_cast<float*>(yv);
  extern __shared__ __align__(16) uint8_t m4_smem[];
  pdl_trigger();
  if (hcj::run(job)) return;
  const int bx = blockIdx.x - (job.kind ? job.ctas : 0);
  const int lane = threadIdx.x & 31, g = lane >> 2, q = lane & 3;
  const int wid = threadIdx.x >> 5, slice = wid % S;
  const int n0 = (bx * (8 / S) + wid / S) * 8;
  const int kb = k >> 5, ns = k >> 7;
  const int s_lo = slice * ns / S, s_hi = (slice + 1) * ns / S;
  float acc[MT][4];
#pragma unroll
  for (int t = 0; t < MT; ++t) { acc[t][0] = 0.f; acc[t][1] = 0.f; acc[t][2] = 0.f; acc[t][3] = 0.f; }
  const long long tile = (long long)min(n0, n - 8) >> 3;
  const uint8_t* wr = w + (tile * ns) * 512 + (g * 4 + q) * 16;
  const uint8_t* wsr = ws + (tile * ns) * 32 + g * 4;
  auto ldw = [&](uint4* wv, uint32_t* sb, int sp0) {
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const int sp = sp0 + u;
      if (sp < s_hi) {
        wv[u] = __ldg(reinterpret_cast<const uint4*>(wr + (long long)sp * 512));
        sb[u] = __ldg(reinterpret_cast<const uint32_t*>(wsr + (long long)sp * 32));
      }
    }
  };
  uint4 wv[U]; uint32_t sb[U];
  if (n0 < n) ldw(wv, sb, s_lo);
  pdl_wait();
  if (!aq) {
    uint8_t* qs = m4_smem;
    uint8_t* ss = m4_smem + (long long)m * k;
    const int nb = m * kb;
    for (int b0 = (threadIdx.x >> 2); b0 < ((nb + 63) / 64) * 64; b0 += 64) {
      const bool ok = b0 < nb;
      const uint4 raw = ok ? *reinterpret_cast<const uint4*>(x + (long long)b0 * 32 + 8 * (threadIdx.x & 3)) : make_uint4(0, 0, 0, 0);
      const __nv_bfloat16* hv = reinterpret_cast<const __nv_bfloat16*>(&raw);
      float f[8], a = 0.f;
#pragma unroll
      for (int j = 0; j < 8; ++j) { f[j] = __bfloat162float(hv[j]); a = fmaxf(a, fabsf(f[j])); }
      a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 1));
      a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 2));
      const uint32_t e = aq_scale(a);
      uint32_t lo = 0, hi = 0;
#pragma unroll
      for (int j = 0; j < 4; ++j) { lo |= (uint32_t)aq_byte(f[j], e) << (8 * j); hi |= (uint32_t)aq_byte(f[j + 4], e) << (8 * j); }
      if (ok) {
        *reinterpret_cast<uint2*>(qs + (long long)b0 * 32 + 8 * (threadIdx.x & 3)) = make_uint2(lo, hi);
        if ((threadIdx.x & 3) == 0) ss[b0] = (uint8_t)e;
      }
    }
    __syncthreads();
    aq = qs; as_ = ss;
  }
  if (n0 < n) {
    const uint8_t* a0p[MT]; const uint8_t* a1p[MT]; const uint8_t* asp[MT]; bool z0[MT], z1[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) {
      const int r0 = g + 16 * t, r1 = g + 8 + 16 * t, rs = (lane >> 2) + 8 * (lane & 1) + 16 * t;
      a0p[t] = aq + (long long)(r0 < m ? r0 : 0) * k + 8 * q;
      a1p[t] = aq + (long long)(r1 < m ? r1 : 0) * k + 8 * q;
      z0[t] = r0 >= m; z1[t] = r1 >= m;
      asp[t] = as_ + (long long)(rs < m ? rs : 0) * kb;
    }
    for (int sp0 = s_lo; sp0 < s_hi; sp0 += U) {
      uint4 nw[U]; uint32_t nsb[U];
      if (sp0 + U < s_hi) ldw(nw, nsb, sp0 + U);
#pragma unroll
      for (int u = 0; u < U; ++u) {
        const int sp = sp0 + u;
        if (sp >= s_hi) break;
        uint32_t sfa4[MT];
#pragma unroll
        for (int t = 0; t < MT; ++t) sfa4[t] = *reinterpret_cast<const uint32_t*>(asp[t] + sp * 4);
#pragma unroll
        for (int b = 0; b < 4; ++b) {
          const uint32_t wb = b == 0 ? wv[u].x : b == 1 ? wv[u].y : b == 2 ? wv[u].z : wv[u].w;
          uint32_t b0, b1;
          b_split(wb, b0, b1);
          const uint32_t sfb = (sb[u] >> (8 * b)) & 0xFFu;
#pragma unroll
          for (int t = 0; t < MT; ++t) {
            const uint2 r0 = z0[t] ? make_uint2(0, 0) : *reinterpret_cast<const uint2*>(a0p[t] + sp * 128 + b * 32);
            const uint2 r1 = z1[t] ? make_uint2(0, 0) : *reinterpret_cast<const uint2*>(a1p[t] + sp * 128 + b * 32);
            uint32_t a0, a1, a2, a3;
            a_split(r0, a0, a2);
            a_split(r1, a1, a3);
            mma_mx(acc[t], a0, a1, a2, a3, b0, b1, (sfa4[t] >> (8 * b)) & 0xFFu, sfb);
          }
        }
      }
#pragma unroll
      for (int u = 0; u < U; ++u) { wv[u] = nw[u]; sb[u] = nsb[u]; }
    }
  }
  if (S > 1) {
    __shared__ float4 red[MT][8][32];
#pragma unroll
    for (int t = 0; t < MT; ++t) red[t][wid][lane] = make_float4(acc[t][0], acc[t][1], acc[t][2], acc[t][3]);
    __syncthreads();
    if (slice) return;
#pragma unroll
    for (int t = 0; t < MT; ++t)
      for (int j = 1; j < S; ++j) {
        const float4 o = red[t][wid + j][lane];
        acc[t][0] += o.x; acc[t][1] += o.y; acc[t][2] += o.z; acc[t][3] += o.w;
      }
  }
  if (n0 >= n) return;
  const int c = n0 + 2 * q;
  if (c < n) {
#pragma unroll
    for (int t = 0; t < MT; ++t) {
      const int r0 = g + 16 * t, r1 = g + 8 + 16 * t;
      if (ob16) {
        __nv_bfloat16* yb = reinterpret_cast<__nv_bfloat16*>(yv);
        if (r0 < m) *reinterpret_cast<__nv_bfloat162*>(yb + (long long)r0 * n + c) = __floats2bfloat162_rn(acc[t][0], acc[t][1]);
        if (r1 < m) *reinterpret_cast<__nv_bfloat162*>(yb + (long long)r1 * n + c) = __floats2bfloat162_rn(acc[t][2], acc[t][3]);
      } else {
        if (r0 < m) *reinterpret_cast<float2*>(y + (long long)r0 * n + c) = make_float2(acc[t][0], acc[t][1]);
        if (r1 < m) *reinterpret_cast<float2*>(y + (long long)r1 * n + c) = make_float2(acc[t][2], acc[t][3]);
      }
    }
  }
}


// ---- BF16 GEMV for a few rows (vocabulary head of verify / draft rows): y [m, n] FP32 = x . W^T, x BF16 [m, k] (m <=
// 16), W BF16 [n, k]: BF16 MMA m16n8k16 (exact products, FP32 sums). Warp = 8 weight rows; per 32-wide K span every
// lane reads 16 bytes (K 8q .. 8q+7) of its row and of the x rows and feeds two MMAs (K 8q .. 8q+3, then 8q+4 .. 8q+7
// as the logical (2q, 2q+1, 2q+8, 2q+9)): A and B use the same mapping.
__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
template <int U>
__global__ __launch_bounds__(256) void bf16_gemv_mx(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
                                                   float* __restrict__ y, int m, int n, int k) {
  pdl_entry();
  const int lane = threadIdx.x & 31, g = lane >> 2, q = lane & 3;
  const int n0 = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * 8;
  if (n0 >= n) return;
  const int r0 = g, r1 = g + 8;
  const bool z0 = r0 >= m, z1 = r1 >= m;
  const __nv_bfloat16* x0p = x + (long long)(z0 ? 0 : r0) * k + 8 * q;
  const __nv_bfloat16* x1p = x + (long long)(z1 ? 0 : r1) * k + 8 * q;
  const __nv_bfloat16* wr = w + (long long)min(n0 + g, n - 1) * k + 8 * q;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  const int spans = k / 32;
  for (int s0 = 0; s0 < spans; s0 += U) {
    uint4 wv[U], a[U], b[U];
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const int sp = s0 + u;
      if (sp < spans) {
        wv[u] = __ldg(reinterpret_cast<const uint4*>(wr + sp * 32));
        a[u] = z0 ? make_uint4(0, 0, 0, 0) : *reinterpret_cast<const uint4*>(x0p + sp * 32);
        b[u] = z1 ? make_uint4(0, 0, 0, 0) : *reinterpret_cast<const uint4*>(x1p + sp * 32);
      }
    }
#pragma unroll
    for (int u = 0; u < U; ++u) {
      if (s0 + u >= spans) break;
      mma_bf16(acc, a[u].x, b[u].x, a[u].y, b[u].y, wv[u].x, wv[u].y);
      mma_bf16(acc, a[u].z, b[u].z, a[u].w, b[u].w, wv[u].z, wv[u].w);
    }
  }
  const int c = n0 + 2 * q;
  if (c < n) {
    if (!z0) *reinterpret_cast<float2*>(y + (long long)r0 * n + c) = make_float2(acc[0], acc[1]);
    if (!z1) *reinterpret_cast<float2*>(y + (long long)r1 * n + c) = make_float2(acc[2], acc[3]);
  }
}

// ---- FP8 weight x BF16 activations for a few rows (wo_a: the official BF16 einsum with an FP8 weight): y [m, n] FP32,
// m <= 16, x BF16 rows of stride xs elements; rpg > 0: weight row r reads input elements [(r / rpg) k, +k) of its row
// (block-diagonal groups in one launch). W E4M3 [n, k] + E8M0 per 32x32, converted to BF16 times its scale in registers
// (exact: 3 mantissa bits, a power-of-two scale), BF16 MMA m16n8k16 (exact products, FP32 sums). Warp = one n8 tile;
// per 64-wide span every lane reads 16 bytes (K 16 q .. 16 q + 15) of its weight row and the same K of its two x rows
// and feeds four MMAs (K 16q + 4j .. +3 as the logical 2q, 2q+1, 2q+8, 2q+9, A and B alike). S warps split K as in
// fp8_gemv_mx (summed in slice order; S depends on the shape only, so a row's result does not depend on m). Before,
// a CUDA-core GEMV whose cost grew with m (decode B = 4: 62 -> 140 us per layer).
template <int S, int T = 1>
__global__ __launch_bounds__(256) void fp8_gemv_bx(const __nv_bfloat16* __restrict__ x, const uint8_t* __restrict__ w, const uint8_t* __restrict__ ws,
                                                  float* __restrict__ y, int m, int n, int k, int xs, int rpg) {
  pdl_trigger();
  constexpr int U = 4;
  const int lane = threadIdx.x & 31, g = lane >> 2, q = lane & 3;
  const int wid = threadIdx.x >> 5, slice = wid % S;
  const int n0 = (blockIdx.x * (8 / S) + wid / S) * 8;
  const int kb = k / 32, ns = k / 64, s_lo = slice * ns / S, s_hi = (slice + 1) * ns / S;
  const uint8_t* wr = w + (long long)min(n0 + g, n - 1) * k + 16 * q;
  const uint8_t* wsr = ws + (long long)(min(n0, n - 8) >> 5) * kb + (q >> 1);
  auto ldw = [&](uint4* wv, uint32_t* sb, int sp0) {
#pragma unroll
    for (int u = 0; u < U; ++u)
      if (sp0 + u < s_hi) { wv[u] = __ldcs(reinterpret_cast<const uint4*>(wr + (sp0 + u) * 64)); sb[u] = __ldcs(wsr + 2 * (sp0 + u)); }
  };
  uint4 wv[U]; uint32_t sb[U];
  if (n0 < n) ldw(wv, sb, s_lo);
  pdl_wait();
  float acc[T][4];
#pragma unroll
  for (int tt = 0; tt < T; ++tt) { acc[tt][0] = 0.f; acc[tt][1] = 0.f; acc[tt][2] = 0.f; acc[tt][3] = 0.f; }
  if (n0 < n) {
    const long long xo = (rpg ? (long long)(n0 / rpg) * k : 0) + 16 * q;
    if constexpr (T == 1) {
      const int r0 = g, r1 = g + 8;
      const bool z0 = r0 >= m, z1 = r1 >= m;
      const __nv_bfloat16* x0p = x + (long long)(z0 ? 0 : r0) * xs + xo;
      const __nv_bfloat16* x1p = x + (long long)(z1 ? 0 : r1) * xs + xo;
      for (int sp0 = s_lo; sp0 < s_hi; sp0 += U) {
        uint4 a[U][2], b[U][2];
#pragma unroll
        for (int u = 0; u < U; ++u)
          if (sp0 + u < s_hi)
            for (int h = 0; h < 2; ++h) {
              a[u][h] = z0 ? make_uint4(0, 0, 0, 0) : *reinterpret_cast<const uint4*>(x0p + (sp0 + u) * 64 + 8 * h);
              b[u][h] = z1 ? make_uint4(0, 0, 0, 0) : *reinterpret_cast<const uint4*>(x1p + (sp0 + u) * 64 + 8 * h);
            }
        uint4 nw[U]; uint32_t nsb[U];
        if (sp0 + U < s_hi) ldw(nw, nsb, sp0 + U);
#pragma unroll
        for (int u = 0; u < U; ++u) {
          if (sp0 + u >= s_hi) break;
          const float sc = __uint_as_float(sb[u] << 23);
          const uint32_t ww[4] = {wv[u].x, wv[u].y, wv[u].z, wv[u].w};
          uint32_t wb[8];
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            const __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(ww[j >> 1] >> (16 * (j & 1))), __NV_E4M3);
            const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&hr));
            const __nv_bfloat162 v = __floats2bfloat162_rn(f.x * sc, f.y * sc);
            wb[j] = *reinterpret_cast<const uint32_t*>(&v);
          }
          const uint32_t aw[8] = {a[u][0].x, a[u][0].y, a[u][0].z, a[u][0].w, a[u][1].x, a[u][1].y, a[u][1].z, a[u][1].w};
          const uint32_t bw[8] = {b[u][0].x, b[u][0].y, b[u][0].z, b[u][0].w, b[u][1].x, b[u][1].y, b[u][1].z, b[u][1].w};
#pragma unroll
          for (int j = 0; j < 4; ++j) mma_bf16(acc[0], aw[2 * j], bw[2 * j], aw[2 * j + 1], bw[2 * j + 1], wb[2 * j], wb[2 * j + 1]);
        }
#pragma unroll
        for (int u = 0; u < U; ++u) { wv[u] = nw[u]; sb[u] = nsb[u]; }
      }
    } else {
      const __nv_bfloat16* x0p[T];
      const __nv_bfloat16* x1p[T];
      bool z0[T], z1[T];
#pragma unroll
      for (int tt = 0; tt < T; ++tt) {
        const int r0 = tt * 16 + g, r1 = r0 + 8;
        z0[tt] = r0 >= m; z1[tt] = r1 >= m;
        x0p[tt] = x + (long long)(z0[tt] ? 0 : r0) * xs + xo;
        x1p[tt] = x + (long long)(z1[tt] ? 0 : r1) * xs + xo;
      }
      for (int sp0 = s_lo; sp0 < s_hi; sp0 += U) {
        uint4 nw[U]; uint32_t nsb[U];
        if (sp0 + U < s_hi) ldw(nw, nsb, sp0 + U);
#pragma unroll
        for (int u = 0; u < U; ++u) {
          if (sp0 + u >= s_hi) break;
          const float sc = __uint_as_float(sb[u] << 23);
          const uint32_t ww[4] = {wv[u].x, wv[u].y, wv[u].z, wv[u].w};
          uint32_t wb[8];
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            const __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(ww[j >> 1] >> (16 * (j & 1))), __NV_E4M3);
            const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&hr));
            const __nv_bfloat162 v = __floats2bfloat162_rn(f.x * sc, f.y * sc);
            wb[j] = *reinterpret_cast<const uint32_t*>(&v);
          }
#pragma unroll
          for (int tt = 0; tt < T; ++tt) {
            const uint4 a0 = z0[tt] ? make_uint4(0, 0, 0, 0) : *reinterpret_cast<const uint4*>(x0p[tt] + (sp0 + u) * 64);
            const uint4 a1 = z0[tt] ? make_uint4(0, 0, 0, 0) : *reinterpret_cast<const uint4*>(x0p[tt] + (sp0 + u) * 64 + 8);
            const uint4 b0 = z1[tt] ? make_uint4(0, 0, 0, 0) : *reinterpret_cast<const uint4*>(x1p[tt] + (sp0 + u) * 64);
            const uint4 b1 = z1[tt] ? make_uint4(0, 0, 0, 0) : *reinterpret_cast<const uint4*>(x1p[tt] + (sp0 + u) * 64 + 8);
            const uint32_t aw[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            const uint32_t bw[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) mma_bf16(acc[tt], aw[2 * j], bw[2 * j], aw[2 * j + 1], bw[2 * j + 1], wb[2 * j], wb[2 * j + 1]);
          }
        }
#pragma unroll
        for (int u = 0; u < U; ++u) { wv[u] = nw[u]; sb[u] = nsb[u]; }
      }
    }
  }
  if (S > 1) {
    __shared__ float4 red[8][32];
#pragma unroll
    for (int tt = 0; tt < T; ++tt) {
      red[wid][lane] = make_float4(acc[tt][0], acc[tt][1], acc[tt][2], acc[tt][3]);
      __syncthreads();
      if (!slice) {
        for (int j = 1; j < S; ++j) {
          const float4 o = red[wid + j][lane];
          acc[tt][0] += o.x; acc[tt][1] += o.y; acc[tt][2] += o.z; acc[tt][3] += o.w;
        }
      }
      if (tt + 1 < T) __syncthreads();
    }
    if (slice) return;
  }
  if (n0 >= n) return;
  const int c = n0 + 2 * q;
#pragma unroll
  for (int tt = 0; tt < T; ++tt) {
    const int r0 = tt * 16 + g, r1 = r0 + 8;
    if (r0 < m) *reinterpret_cast<float2*>(y + (long long)r0 * n + c) = make_float2(acc[tt][0], acc[tt][1]);
    if (r1 < m) *reinterpret_cast<float2*>(y + (long long)r1 * n + c) = make_float2(acc[tt][2], acc[tt][3]);
  }
}


// Grouped block-scaled MXFP8 GEMV for `wo_a` with fused `f32 -> bf16 -> act_quant_fp8` epilogue!
// Input `aq [m, xs]` (E4M3) and `as_ [m, xs/32]` (UE8M0) hold already-quantized grouped attention outputs
// (`xs = gl * k`, group `g = c0 / rpg` reads `[g * k, +k)`). Each CTA computes 32 consecutive output columns
// (4 pairs of S=2 K-split warps = 8 warps = 256 threads, all inside one group since `rpg % 32 == 0`), reduces
// across S=2, rounds to BF16, and emits exact MXFP8 `(yq [m, n], ys [m, n/32])` directly for `wo_b.mm_bf16_q`.
// Zero software FP8->BF16 weight dequant, zero intermediate FP32 global write/read, zero extra quant launch.
template <int U, int MT = 1>
__global__ __launch_bounds__(256) void fp8_gemv_mx_grouped_q8(
    const uint8_t* __restrict__ aq, const uint8_t* __restrict__ as_,
    const uint8_t* __restrict__ w, const uint8_t* __restrict__ ws,
    uint8_t* __restrict__ yq, uint8_t* __restrict__ ys,
    int m, int n, int k, int xs, int rpg) {
  pdl_trigger();
  constexpr int S = 2;
  const int lane = threadIdx.x & 31, g = lane >> 2, q = lane & 3;
  const int wid = threadIdx.x >> 5, pair = wid >> 1, slice = wid & 1;
  const int c0 = blockIdx.x * 32;
  const int n0 = c0 + pair * 8;
  const int grp = c0 / rpg;
  const int kb = k >> 5, ns = kb >> 1;
  const int s_lo = slice * ns / S, s_hi = (slice + 1) * ns / S;
  float acc[MT][4];
#pragma unroll
  for (int t = 0; t < MT; ++t) { acc[t][0] = 0.f; acc[t][1] = 0.f; acc[t][2] = 0.f; acc[t][3] = 0.f; }
  const int row = min(n0 + g, n - 1);
  const uint8_t* wr = w + (long long)row * k + 16 * q;
  const uint8_t* wsr = ws + (long long)(c0 >> 5) * kb;
  auto ldw = [&](uint4* wv, uint32_t (*sb)[2], int sp0) {
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const int sp = sp0 + u;
      if (sp < s_hi) {
        wv[u] = __ldcs(reinterpret_cast<const uint4*>(wr + sp * 64));
        sb[u][0] = __ldg(wsr + 2 * sp);
        sb[u][1] = __ldg(wsr + 2 * sp + 1);
      }
    }
  };
  uint4 wv[U]; uint32_t sb[U][2];
  if (n0 < n) ldw(wv, sb, s_lo);
  pdl_wait();
  if (n0 < n) {
    const int xs_b = xs >> 5;
    const long long grp_off = (long long)grp * k;
    const long long grp_boff = (long long)grp * kb;
    const uint8_t* a0p[MT]; const uint8_t* a1p[MT]; const uint8_t* asp[MT];
    bool z0[MT], z1[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) {
      const int r0 = g + 16 * t, r1 = g + 8 + 16 * t, rs = (lane >> 2) + 8 * (lane & 1) + 16 * t;
      a0p[t] = aq + (long long)(r0 < m ? r0 : 0) * xs + grp_off + 8 * q;
      a1p[t] = aq + (long long)(r1 < m ? r1 : 0) * xs + grp_off + 8 * q;
      z0[t] = r0 >= m; z1[t] = r1 >= m;
      asp[t] = as_ + (long long)(rs < m ? rs : 0) * xs_b + grp_boff;
    }
    const int src_hi = q >> 1, half = q & 1;
    for (int sp0 = s_lo; sp0 < s_hi; sp0 += U) {
      uint2 x0[MT][U][2], x1[MT][U][2]; uint32_t sa[MT][U][2];
#pragma unroll
      for (int u = 0; u < U; ++u) {
        const int sp = sp0 + u;
        if (sp < s_hi) {
          for (int c = 0; c < 2; ++c) {
            const int b = 2 * sp + c;
#pragma unroll
            for (int t = 0; t < MT; ++t) {
              x0[t][u][c] = z0[t] ? make_uint2(0, 0) : *reinterpret_cast<const uint2*>(a0p[t] + b * 32);
              x1[t][u][c] = z1[t] ? make_uint2(0, 0) : *reinterpret_cast<const uint2*>(a1p[t] + b * 32);
              sa[t][u][c] = asp[t][b];
            }
          }
        }
      }
      uint4 nw[U]; uint32_t nsb[U][2];
      if (sp0 + U < s_hi) ldw(nw, nsb, sp0 + U);
#pragma unroll
      for (int u = 0; u < U; ++u) {
        if (sp0 + u >= s_hi) break;
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          const int src = (lane & ~3) + 2 * c + src_hi;
          const uint32_t vx = __shfl_sync(0xffffffffu, wv[u].x, src), vy = __shfl_sync(0xffffffffu, wv[u].y, src);
          const uint32_t vz = __shfl_sync(0xffffffffu, wv[u].z, src), vw = __shfl_sync(0xffffffffu, wv[u].w, src);
          const uint32_t lo = half ? vz : vx, hi = half ? vw : vy;
          uint32_t bb0, bb1;
          a_split(make_uint2(lo, hi), bb0, bb1);
#pragma unroll
          for (int t = 0; t < MT; ++t) {
            uint32_t a0, a1, a2, a3;
            a_split(x0[t][u][c], a0, a2);
            a_split(x1[t][u][c], a1, a3);
            mma_e4(acc[t], a0, a1, a2, a3, bb0, bb1, sa[t][u][c], sb[u][c]);
          }
        }
      }
#pragma unroll
      for (int u = 0; u < U; ++u) { wv[u] = nw[u]; sb[u][0] = nsb[u][0]; sb[u][1] = nsb[u][1]; }
    }
  }
  __shared__ float4 rbuf[MT][4][32];
  if (slice == 1) {
#pragma unroll
    for (int t = 0; t < MT; ++t) rbuf[t][pair][lane] = make_float4(acc[t][0], acc[t][1], acc[t][2], acc[t][3]);
  }
  __syncthreads();
  __shared__ float out_sm[16 * MT][33];
  if (slice == 0) {
    const int col = pair * 8 + 2 * q;
#pragma unroll
    for (int t = 0; t < MT; ++t) {
      const float4 o = rbuf[t][pair][lane];
      const int r0 = g + 16 * t, r1 = g + 8 + 16 * t;
      if (r0 < m) {
        out_sm[r0][col]     = bf16r(acc[t][0] + o.x);
        out_sm[r0][col + 1] = bf16r(acc[t][1] + o.y);
      }
      if (r1 < m) {
        out_sm[r1][col]     = bf16r(acc[t][2] + o.z);
        out_sm[r1][col + 1] = bf16r(acc[t][3] + o.w);
      }
    }
  }
  __syncthreads();
  for (int r = wid; r < m; r += 8) {
    const float v = out_sm[r][lane];
    float a = fabsf(v);
#pragma unroll
    for (int o = 16; o; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    const uint32_t eb = aq_scale(a);
    yq[(long long)r * n + c0 + lane] = aq_byte(v, eb);
    if (lane == 0) ys[(long long)r * (n >> 5) + blockIdx.x] = (uint8_t)eb;
  }
}


// Grouped block-scaled MXFP8 GEMV with S=8 split-K (384 blocks on TP3 wo_a [3072, 4096] = 8 blocks/SM,
// matching fp8_gemv_mx peak ~233 GB/s DRAM bandwidth; writes FP32 y [m, n] directly into f32_to_act_quant_fp8).
template <int U, int S, int MT = 1>
__global__ __launch_bounds__(256) void fp8_gemv_mx_grouped_f32(
    const uint8_t* __restrict__ aq, const uint8_t* __restrict__ as_,
    const uint8_t* __restrict__ w, const uint8_t* __restrict__ ws,
    float* __restrict__ y, int m, int n, int k, int xs, int rpg) {
  pdl_trigger();
  const int lane = threadIdx.x & 31, g = lane >> 2, q = lane & 3;
  const int wid = threadIdx.x >> 5, slice = wid % S;
  const int n0 = (blockIdx.x * (8 / S) + wid / S) * 8;
  const int grp = n0 / rpg;
  const int kb = k >> 5, ns = kb >> 1;
  const int s_lo = slice * ns / S, s_hi = (slice + 1) * ns / S;
  float acc[MT][4];
#pragma unroll
  for (int t = 0; t < MT; ++t) { acc[t][0] = 0.f; acc[t][1] = 0.f; acc[t][2] = 0.f; acc[t][3] = 0.f; }
  const int row = min(n0 + g, n - 1);
  const uint8_t* wr = w + (long long)row * k + 16 * q;
  const uint8_t* wsr = ws + (long long)(min(n0, n - 8) >> 5) * kb;
  auto ldw = [&](uint4* wv, uint32_t (*sb)[2], int sp0) {
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const int sp = sp0 + u;
      if (sp < s_hi) {
        wv[u] = __ldcs(reinterpret_cast<const uint4*>(wr + sp * 64));
        sb[u][0] = __ldg(wsr + 2 * sp);
        sb[u][1] = __ldg(wsr + 2 * sp + 1);
      }
    }
  };
  uint4 wv[U]; uint32_t sb[U][2];
  if (n0 < n) ldw(wv, sb, s_lo);
  pdl_wait();
  if (n0 < n) {
    const int xs_b = xs >> 5;
    const long long grp_off = (long long)grp * k;
    const long long grp_boff = (long long)grp * kb;
    const uint8_t* a0p[MT]; const uint8_t* a1p[MT]; const uint8_t* asp[MT];
    bool z0[MT], z1[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) {
      const int r0 = g + 16 * t, r1 = g + 8 + 16 * t, rs = (lane >> 2) + 8 * (lane & 1) + 16 * t;
      a0p[t] = aq + (long long)(r0 < m ? r0 : 0) * xs + grp_off + 8 * q;
      a1p[t] = aq + (long long)(r1 < m ? r1 : 0) * xs + grp_off + 8 * q;
      z0[t] = r0 >= m; z1[t] = r1 >= m;
      asp[t] = as_ + (long long)(rs < m ? rs : 0) * xs_b + grp_boff;
    }
    const int src_hi = q >> 1, half = q & 1;
    for (int sp0 = s_lo; sp0 < s_hi; sp0 += U) {
      uint2 x0[MT][U][2], x1[MT][U][2]; uint32_t sa[MT][U][2];
#pragma unroll
      for (int u = 0; u < U; ++u) {
        const int sp = sp0 + u;
        if (sp < s_hi) {
          for (int c = 0; c < 2; ++c) {
            const int b = 2 * sp + c;
#pragma unroll
            for (int t = 0; t < MT; ++t) {
              x0[t][u][c] = z0[t] ? make_uint2(0, 0) : *reinterpret_cast<const uint2*>(a0p[t] + b * 32);
              x1[t][u][c] = z1[t] ? make_uint2(0, 0) : *reinterpret_cast<const uint2*>(a1p[t] + b * 32);
              sa[t][u][c] = asp[t][b];
            }
          }
        }
      }
      uint4 nw[U]; uint32_t nsb[U][2];
      if (sp0 + U < s_hi) ldw(nw, nsb, sp0 + U);
#pragma unroll
      for (int u = 0; u < U; ++u) {
        if (sp0 + u >= s_hi) break;
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          const int src = (lane & ~3) + 2 * c + src_hi;
          const uint32_t vx = __shfl_sync(0xffffffffu, wv[u].x, src), vy = __shfl_sync(0xffffffffu, wv[u].y, src);
          const uint32_t vz = __shfl_sync(0xffffffffu, wv[u].z, src), vw = __shfl_sync(0xffffffffu, wv[u].w, src);
          const uint32_t lo = half ? vz : vx, hi = half ? vw : vy;
          uint32_t bb0, bb1;
          a_split(make_uint2(lo, hi), bb0, bb1);
#pragma unroll
          for (int t = 0; t < MT; ++t) {
            uint32_t a0, a1, a2, a3;
            a_split(x0[t][u][c], a0, a2);
            a_split(x1[t][u][c], a1, a3);
            mma_e4(acc[t], a0, a1, a2, a3, bb0, bb1, sa[t][u][c], sb[u][c]);
          }
        }
      }
#pragma unroll
      for (int u = 0; u < U; ++u) { wv[u] = nw[u]; sb[u][0] = nsb[u][0]; sb[u][1] = nsb[u][1]; }
    }
  }
  if (S > 1) {
    __shared__ float4 red[MT][8][32];
#pragma unroll
    for (int t = 0; t < MT; ++t) red[t][wid][lane] = make_float4(acc[t][0], acc[t][1], acc[t][2], acc[t][3]);
    __syncthreads();
    if (slice) return;
#pragma unroll
    for (int t = 0; t < MT; ++t)
      for (int j = 1; j < S; ++j) {
        const float4 o = red[t][wid + j][lane];
        acc[t][0] += o.x; acc[t][1] += o.y; acc[t][2] += o.z; acc[t][3] += o.w;
      }
  }
  if (n0 >= n) return;
  const int c = n0 + 2 * q;
  if (c < n) {
#pragma unroll
    for (int t = 0; t < MT; ++t) {
      const int r0 = g + 16 * t, r1 = g + 8 + 16 * t;
      if (r0 < m) *reinterpret_cast<float2*>(y + (long long)r0 * n + c) = make_float2(acc[t][0], acc[t][1]);
      if (r1 < m) *reinterpret_cast<float2*>(y + (long long)r1 * n + c) = make_float2(acc[t][2], acc[t][3]);
    }
  }
}

// prefill (R > 64): 64-row items for the grouped GEMM (up_gemm; DS41_MOE_GEMM=0 the earlier 32-row up_mx items)
inline bool moe_gemm(int R) { static const bool on = !(std::getenv("DS41_MOE_GEMM") && std::getenv("DS41_MOE_GEMM")[0] == '0'); return on && R > 64; }
// DS41_MOE_ROWS (prefill items, 64 default, or 128: an expert's rows up to 128 share one read of its weights; measured no faster)
// DS41_MOE_ROWS: 64 (default) or 128 (zero-spill up_gemm<128,64,3> + down_gemm<128,128,2>).
inline int gemm_rows_env() { static const int r = std::getenv("DS41_MOE_ROWS") ? std::atoi(std::getenv("DS41_MOE_ROWS")) : 64; return r; }
inline int gemm_rows_for(int R, int topk, int E) {
  const int r = gemm_rows_env();
  if (r == 128) return (long long)R * topk >= 96LL * E ? 128 : 64;
  return 64;
}
// rows up to which the routed experts take 16-row items with the K-split gate/up kernel (8; ds41_moe_gr16_max: 32 inside
// a DS41_BATCH_INVARIANT / DS41_INV_MOE16 decode / verify forward, so every row gets its <= 8-row call's sums)
static int g_gr16_max = 8;
inline int gr_of(int R, int topk, int E) { return R <= g_gr16_max ? 16 : moe_gemm(R) ? gemm_rows_for(R, topk, E) : 32; }   // (64-row up_mx items: register-bound, 2.4x slower)
inline int gmax_of(int R, int topk, int E) { const int P = R * topk; return (P < E ? P : E) + P / gr_of(R, topk, E) + 1; }
inline size_t al(size_t b) { return (b + 255) & ~(size_t)255; }
// DS41_DOWN_GEMM=0: down_mx<4> instead of down_gemm for one-pass 64-row items (the same MMA sequence per output)
inline bool down_gemm_on() { static const bool dg = !(std::getenv("DS41_DOWN_GEMM") && std::getenv("DS41_DOWN_GEMM")[0] == '0'); return dg; }
// DS41_MOE_PAIR_BF16=1 (L1, default off): the grouped-GEMM calls (prefill, R > 64) keep every pair's down output as
// BF16 (rounded from the FP32 MMA sum) instead of FP32: half the bytes down_gemm writes and the combine reads (8192
// rows: 1 GB of each per layer); each sum still in FP32 in the same order. p2 golden KL vs reference 0.0236 -> 0.0213,
// top-1 0.957 -> 0.956 (noise floor 0.0224 / 0.955); 32k prefill 5713 -> 5400 ms; but the drafter verifies more per
// round (ds41-spec p2: 2.91 -> 3.22 drafts, also with only the encoder's calls) and the service decode ABBA loses
// 1.8% (geomean of 12 workloads, greedy text identical): kept off (2026-10-30)
inline bool pair_b16(int R, int topk, int E) {
  static const bool on = std::getenv("DS41_MOE_PAIR_BF16") && std::getenv("DS41_MOE_PAIR_BF16")[0] == '1';
  return on && down_gemm_on() && (gr_of(R, topk, E) == 64 || gr_of(R, topk, E) == 128);
}
inline size_t pair_bytes(int R, int topk, int E) { return pair_b16(R, topk, E) ? 2 : 4; }
inline bool down_v2_on() { static const bool on = !(std::getenv("DS41_DOWN_V2") && std::getenv("DS41_DOWN_V2")[0] == '0'); return on; }
} // namespace

// DS41_MX_S2: the routed-expert scales handed to ds41_moe_mx* are 2-bit coded blobs (set by the loader)
static int g_s2 = 0;

inline bool folded_packet(int rows) {
  static const int mode = [] {
    const char* e = std::getenv("DS41_MX_DOWN_FOLD");
    return e && (e[0]=='1' || e[0]=='2') && !e[1] ? e[0]-'0' : 0;
  }();
  return rows >= 4096 && rows <= 32768 && (mode == 2 || (mode == 1 && rows > 16384));
}
inline bool paired_v2(int R, int I, int topk, int gr, bool bf16, int passes) {
  static const bool paired = std::getenv("DS41_MX_PAIRED") && std::getenv("DS41_MX_PAIRED")[0] == '1';
  static const bool up_v2 = !(std::getenv("DS41_UP_V2") && std::getenv("DS41_UP_V2")[0] == '0');
  return paired && up_v2 && down_gemm_on() && down_v2_on() && gr == 64 && bf16 && passes == 1 &&
         topk == 6 && R >= 4096 && R <= 32768 && (I == 768 || I == 1152);
}
// Synchronous host descriptor. All pointer arguments to the submit
// function use the existing BF16 reduce-scatter ABI. The callback is
// the shim itself, on the current producer stream, never a device callback.
using FrontSubmit = int (*)(const void*, int, const int*, const float*, int, int,
                            void*, int64_t, int64_t, int);
struct FrontRequest {
  FrontSubmit submit;
  int* scratch;
  const float* add;
  void* result;
  int rows, local_rows, cut, flags, handle, capacity, budget;

  DownLists lists() const { return {scratch, (rows * 6 + 4095) / 4096, cut, budget}; }
  bool valid(int R, int E, int topk, int GR, int Gm, bool packet) const {
    return submit && scratch && add && result && handle == -1 && local_rows > 0 &&
           rows > 0 && rows < R && R >= 4096 && R <= 32768 && topk == 6 &&
           E == 384 && GR == 64 && cut > 0 && capacity >= Gm && packet &&
           budget >= 0 && budget <= std::max(0, R * 6 / 64 - lists().early_chunks * 64);
  }
};
static_assert(sizeof(FrontRequest) == 64);

// With a hot/late cache bind the hot suffix lives in its own list,
// and the second pass does not touch its hq/hs or weight slots.
enum class FrontStage { Single, Hot, Bind };

// the expert kernels of one ds41_moe_mx_ex call (C2: the scales in the 2-bit coding)
template <bool C2, int Compact = 0>
int moe_launch(const uint8_t* X, const uint8_t* XS, int R, const float* rw, const uint8_t* W1, ScaleV S1, const uint8_t* W3, ScaleV S3,
               const uint8_t* W2, ScaleV S2, int I, const float* add, float* y, int topk, int GR, int Gm, int np, int hn, const int* G,
               const Item* items, const int* pairmap, const int* prow, uint8_t* hq, uint8_t* hs, void* outv, int pb16, bool packet, bool natural, bool striped, cudaStream_t st,
               FrontRequest* front, FrontStage stage) {
  static_assert(!Compact || (C2 && (Compact == 6 || Compact == 9)));
  if constexpr (Compact) {
    if (!natural || I != Compact * 128 || !down_v2_on()) return 1;
  }
  // Never fall back to a different layout under a packed consumer.
  if (striped && !natural) return 1;
  if (natural && (!C2 || (I != 768 && I != 1152))) return 1;
  if (packet && (!C2 || !paired_v2(R, I, topk, GR, pb16, np))) return 1;
  float* out = (float*)outv;
  // R = 1: 8 warps per block split K (decode 31.8 -> 31.3 ms; DS41_UP_KS=4 the earlier 4)
  static const int up_ks = std::getenv("DS41_UP_KS") ? std::atoi(std::getenv("DS41_UP_KS")) : 8;
  static const bool up_rows = std::getenv("DS41_UP_ROWS") && std::getenv("DS41_UP_ROWS")[0] == '1';
  static const bool up_2x4 = std::getenv("DS41_UP_2X4") && std::getenv("DS41_UP_2X4")[0] == '1';
  static const bool up_pipe = std::getenv("DS41_UP_PIPE") && std::getenv("DS41_UP_PIPE")[0] == '1';
  static const bool dn_pipe = std::getenv("DS41_DOWN_PIPE") && std::getenv("DS41_DOWN_PIPE")[0] == '1';
  if constexpr (Compact) {
    if (dn_pipe) return 1;
  }
  if (GR == 16) {
    static const bool x8 = [] {
      const char* p = std::getenv("DS41_MX_X8");
      return p && p[0] == '1' && p[1] == 0;
    }();
    if (natural && x8) {
      static const bool logged = [] { std::fprintf(stderr, "[ds41-mx] natural FP4 gate/value x8\n"); return true; }();
      (void)logged;
      static const bool select8 = [] {
        const char* p = std::getenv("DS41_MX_X8_SELECT");
        if (!p || p[0] != '1' || p[1] != 0) return false;
        std::fprintf(stderr, "[ds41-mx] x8 adjacent tile scales\n");
        return true;
      }();
      auto small = striped ? (select8 ? natural_up8<true, true> : natural_up8<false, true>)
                           : (select8 ? natural_up8<true> : natural_up8<false>);
      static const bool words = [] {
        const char* p = std::getenv("DS41_MX_X8_WORDS");
        return p && p[0] == '1' && !p[1];
      }();
      if (select8 && striped && words) {
        static const bool logged_once = [] {
          std::fprintf(stderr, "[ds41-mx] x8 register S2 transpose\n");
          return true;
        }();
        (void)logged_once;
        static const bool reuse = [] {
          const char* p = std::getenv("DS41_MX_X8_REUSE");
          return p && p[0] == '1' && !p[1];
        }();
        if (reuse && R > 8) {
          static const bool once = [] {
            std::fprintf(stderr, "[ds41-mx] x8 conditional cache read\n");
            return true;
          }();
          (void)once;
          small = natural_up8<true,true,false,true,true>;
        } else {
          small = natural_up8<true,true,false,true>;
        }
      }
      auto rc = pdl_launch(small, dim3(I / 32, Gm), dim3(256), 0, st,
                           X, XS, W1, S1, W3, S3, I, rw, G, items, prow, hq, hs);
      if (rc != cudaSuccess) return (int)rc;
    } else if (natural) pdl_launch(((striped ? up_mx<1, 8, true, true, true, true> : up_mx<1, 8, true, true, true>)), dim3(dim3(I / 32, Gm)), dim3(256), 0, st, X, XS, W1, S1, W3, S3, I, rw, G, items, prow, hq, hs, topk);
    else if (up_2x4) pdl_launch((up_mx_2x4<C2>), dim3(dim3(I / 32, Gm)), dim3(256), 0, st, X, XS, W1, S1, W3, S3, I, rw, G, items, prow, hq, hs, topk);
    else if (up_ks == 8 && up_pipe) pdl_launch((up_mx_pipe<C2>), dim3(dim3(I / 32, Gm)), dim3(256), 0, st, X, XS, W1, S1, W3, S3, I, rw, G, items, prow, hq, hs, topk);
    else if (up_ks == 8 && up_rows && C2) pdl_launch((up_mx<1, 8, C2, true>), dim3(dim3(I / 32, Gm)), dim3(256), 0, st, X, XS, W1, S1, W3, S3, I, rw, G, items, prow, hq, hs, topk);
    else if (up_ks == 8) pdl_launch((up_mx<1, 8, C2>), dim3(dim3(I / 32, Gm)), dim3(256), 0, st, X, XS, W1, S1, W3, S3, I, rw, G, items, prow, hq, hs, topk);
    else pdl_launch((up_mx<1, 4, C2>), dim3(dim3(I / 32, Gm)), dim3(128), 0, st, X, XS, W1, S1, W3, S3, I, rw, G, items, prow, hq, hs, topk);
    if constexpr (C2) {
      static const bool flip = [] {
        const char* p = std::getenv("DS41_MX_DOWN_X8");
        return p && p[0] == '1' && !p[1];
      }();
      if (flip && natural && x8 && !dn_pipe && topk == 6 && R <= 8) {
        static const bool once = [] {
          std::fprintf(stderr, "[ds41-mx] down x8 shared scale words\n");
          return true;
        }();
        (void)once;
        return (int)pdl_launch(down_mx8<Compact>, dim3(H / 256, Gm), dim3(256), 0, st,
                               hq, hs, W2, S2, I, G, items, out);
      }
    }
    if (dn_pipe) pdl_launch((down_mx_pipe<C2>), dim3(dim3(H / 128, Gm)), dim3(128), 0, st, hq, hs, W2, S2, I, G, items, out);
    else pdl_launch((down_mx<1, C2, false, Compact>), dim3(dim3(H / 128, Gm)), dim3(128), 0, st, hq, hs, W2, S2, I, G, items, out);
  } else if (GR == 64 || GR == 128) {
    // DS41_DOWN_GEMM=0: down_mx<4> (the same MMA sequence per output, bitwise equal; 64-row items only)
    const bool dg = down_gemm_on();
    static const int moe_swz = std::getenv("DS41_MOE_SWIZZLE") ? std::atoi(std::getenv("DS41_MOE_SWIZZLE")) : 2;
    static const int down_ns = std::getenv("DS41_DOWN_NS") ? std::atoi(std::getenv("DS41_DOWN_NS")) : 2;
    static const int down_stcs = !(std::getenv("DS41_DOWN_STCS") && std::getenv("DS41_DOWN_STCS")[0] == '0');
    static const int b16_stcs = (std::getenv("DS41_DOWN_B16_STCS") && std::getenv("DS41_DOWN_B16_STCS")[0] == '1') ? 1 : 0;
    const bool use_dn_v2 = down_v2_on();
    static const bool use_up_v2 = !(std::getenv("DS41_UP_V2") && std::getenv("DS41_UP_V2")[0] == '0');
    if constexpr (C2) {
      if (paired_v2(R, I, topk, GR, pb16, np)) {
        // No producer/consumer mismatch on fallback. Both kernels cover
        // exactly the items supplied by this call. Only hq/hs are private.
        static const bool tune = std::getenv("DS41_MX_PANELS") && std::getenv("DS41_MX_PANELS")[0] == '1';
        const bool short_grid = R <= 16384;
        static const bool ahead = [] {
          const char* v = std::getenv("DS41_MX_AHEAD");
          if (!v || v[0] != '1') return false;
          std::fprintf(stderr, "[ds41-mx] paired ahead with 32-row tail\n");
          return true;
        }();
        const int panel = !tune ? 4 : short_grid ? ((ahead || natural) ? 32 : 28) : I == 768 ? 18 : 26;
        static const bool ring = std::getenv("DS41_MX_SCALE_RING") && std::getenv("DS41_MX_SCALE_RING")[0] == '1';
        const bool staged = !natural && !ahead && I == 768 && ring;
        static const bool tall = [] {
          const char* p = std::getenv("DS41_MX_TALL");
          return p && p[0] == '1' && p[1] == 0;
        }();
        const bool full_rows = natural && short_grid && tall;
        if (full_rows) {
          static const bool logged = [] {
            std::fprintf(stderr, "[ds41-mx] natural whole-row warp for short prefill\n");
            return true;
          }();
          (void)logged;
        }
        static const bool selectors = [] {
          const char* p = std::getenv("DS41_MX_SCALE_SELECT");
          return p && p[0] == '1' && p[1] == 0;
        }();
        const bool select = selectors && natural && (full_rows || !short_grid);
        if (select) {
          static const bool logged = [] {
            std::fprintf(stderr, "[ds41-mx] MMA scale selection for paired natural prefill\n");
            return true;
          }();
          (void)logged;
        }
        static const bool four_warps = [] {
          const char* p = std::getenv("DS41_MX_FOUR_WARPS");
          return p && p[0] == '1' && p[1] == 0;
        }();
        const bool four = select && four_warps;
        if (four) {
          static const bool logged = [] {
            std::fprintf(stderr, "[ds41-mx] four-warp paired natural prefill\n");
            return true;
          }();
          (void)logged;
        }
        const bool quad = four && tune && paired_store_ready();
        static const bool trim_short = [] {
          const char* v = std::getenv("DS41_MX_QUAD_TRIM");
          return v && v[0] == '1' && !v[1];
        }();
        const bool trim_quad = quad && trim_short && R > 4096;
        if (trim_quad) {
          static const bool logged = [] {
            std::fprintf(stderr, "[ds41-mx] packed quad stores trim m16\n");
            return true;
          }();
          (void)logged;
        }
        if (quad) {
          static const bool logged = [] {
            std::fprintf(stderr, "[ds41-mx] BF16 gate table and packed quad stores\n");
            return true;
          }();
          (void)logged;
        }
        auto choose = [&](auto stripe) {
          constexpr bool S = decltype(stripe)::value;
          if (trim_quad) return up_gemm_v2_64<true, true, 4, false, true, true, 4, true, true, S>;
          if (quad) return up_gemm_v2_64<true, true, 4, false, true, false, 4, true, true, S>;
          if (four) return up_gemm_v2_64<true, true, 4, false, true, false, 4, true, false, S>;
          if (select) return full_rows ? up_gemm_v2_64<true, true, 4, false, true, true, 3, true, false, S>
                                      : up_gemm_v2_64<true, true, 2, false, true, true, 2, true, false, S>;
          if (full_rows) return up_gemm_v2_64<true, true, 4, false, true, true, 3, false, false, S>;
          return short_grid ? up_gemm_v2_64<true, true, 2, false, true, true, 1, false, false, S>
                            : up_gemm_v2_64<true, true, 2, false, true, true, 2, false, false, S>;
        };
        auto up = striped ? choose(std::true_type{}) :
                  natural ? choose(std::false_type{}) :
                  ahead ? up_gemm_v2_64<true, true, 4, false, true, true> :
                  staged ? up_gemm_v2_64<true, true, 4, true> :
                  I == 1152 ? up_gemm_v2_64<true, true, 4> : up_gemm_v2_64<true, true, 2>;
        constexpr int four_bytes = 2 * 64 * 128 + 64 * kPairXsStride * 4;
        const int up_bytes = four ? four_bytes : staged ? kPairRingBytes : kPairUpBytes;
        const int up_panel = four && tune ? (short_grid ? 48 : 26) : panel;
        auto err = pdl_launch(up, dim3(I / 64, Gm), dim3(four ? 128 : 256), up_bytes, st,
                              X, XS, W1, S1, W3, S3, I, rw, G, items, prow, hq, hs, topk, up_panel);
        if (err != cudaSuccess) return (int)err;
        auto* pairs = static_cast<__nv_bfloat16*>(outv);
        const int elements = R * topk * H;
        // The output traffic changes with the selected ARN representation.
        // The permutation covers the final short panel once as well.
        const int pd = !tune ? 4
                     : packet ? (I == 768 ? (short_grid ? 64 : 18) : (short_grid ? 32 : 64))
                              : (short_grid && I == 1152 ? 64 : 10);
        const bool trim = tune && !(packet && short_grid && I == 768);
        static const bool select_down = [] {
          const char* p = std::getenv("DS41_MX_DOWN_SELECT");
          if (!p || p[0] != '1' || p[1] != 0) return false;
          std::fprintf(stderr, "[ds41-mx] W2 paired scale registers\n");
          return true;
        }();
        auto pick = [&](auto steps, auto packed) {
          constexpr int n = decltype(steps)::value;
          constexpr bool enc = decltype(packed)::value;
          if (select_down) return trim ? down_gemm_paired<n, enc, true, true> : down_gemm_paired<n, enc, false, true>;
          return trim ? down_gemm_paired<n, enc, true> : down_gemm_paired<n, enc>;
        };
        auto dispatch = [&](auto steps) {
          return packet ? pick(steps, std::true_type{}) : pick(steps, std::false_type{});
        };
        // Only the short packed shape benefits from aligning the W2
        // panels to the expert. Keep the ordinary tile order for long scans.
        static const bool align_down = [] {
          const char* p = std::getenv("DS41_MX_DOWN_ALIGN");
          return p && p[0] == '1' && p[1] == 0;
        }();
        // At 768 channels the crossover is earlier, around 8K.
        const bool align = align_down && tune && select_down && packet && short_grid
                           && (I == 1152 || R <= 8192);
        if (align) {
          static const bool logged = [] {
            std::fprintf(stderr, "[ds41-mx] W2 expert-aligned short panels\n");
            return true;
          }();
          (void)logged;
        }
        static const bool panel_write = [] {
          const char* p = std::getenv("DS41_MX_DOWN_STORE");
          return p && p[0] == '1' && !p[1];
        }();
        auto down = align ? (I == 768 ? down_gemm_paired<6, true, false, true, true>
                                      : down_gemm_paired<9, true, true, true, true>)
                          : I == 768 ? dispatch(std::integral_constant<int, 6>{})
                                     : dispatch(std::integral_constant<int, 9>{});
        // The shuffle epilogue is competitive for short prompts. Only
        // reuse the shared A slab in the large, trimmed dispatch.
        if constexpr (Compact) {
          // Packed and unpacked outputs have different consumers. The
          // scale representation is internal to this projection only.
          constexpr int n = Compact;
          if (!packet) {
            down = down_gemm_paired<n,false,true,true,false,false,false,true>;
          } else if (folded_packet(R)) {
            if constexpr (n == 6)
              down = align ? down_gemm_paired<6,true,false,true,true,true,true,true>
                           : short_grid ? down_gemm_paired<6,true,false,true,false,true,true,true>
                                        : down_gemm_paired<6,true,true,true,false,true,true,true>;
            else
              down = align ? down_gemm_paired<9,true,true,true,true,true,true,true>
                           : down_gemm_paired<9,true,true,true,false,true,true,true>;
          } else if (align) {
            down = down_gemm_paired<n,true,(n != 6),true,true,false,false,true>;
          } else if (panel_write && !short_grid && tune && select_down) {
            down = down_gemm_paired<n,true,true,true,false,true,false,true>;
          } else {
            down = trim ? down_gemm_paired<n,true,true,true,false,false,false,true>
                        : down_gemm_paired<n,true,false,true,false,false,false,true>;
          }
        } else if (packet && folded_packet(R)) {
          static const bool logged = [] {
            std::fprintf(stderr, "[ds41-mx] folded W2 packet stores\n");
            return true;
          }();
          (void)logged;
          // The consumer reads the explicit format bit for the whole
          // matrix, including calls serving only a row subrange.
          if (I == 768) {
            down = align ? down_gemm_paired<6,true,false,true,true,true,true>
                         : short_grid ? down_gemm_paired<6,true,false,true,false,true,true>
                                      : down_gemm_paired<6,true,true,true,false,true,true>;
          } else {
            down = align ? down_gemm_paired<9,true,true,true,true,true,true>
                         : down_gemm_paired<9,true,true,true,false,true,true>;
          }
        } else if (panel_write && !short_grid && packet && tune && select_down) {
          static const bool logged = [] {
            std::fprintf(stderr, "[ds41-mx] W2 coalesced 8-value stores\n");
            return true;
          }();
          (void)logged;
          down = I == 768 ? down_gemm_paired<6, true, true, true, false, true>
                          : down_gemm_paired<9, true, true, true, false, true>;
        }
        auto launch = [&](const int* count, const Item* work, int grid) {
          return (int)pdl_launch(down, dim3(H / 128, grid), dim3(256), paired_down_bytes(I / 128, select_down), st,
                                 hq, hs, W2, S2, count, work, pairs, pd, elements);
        };
        if (!front) return launch(G, items, Gm);
        const auto list = front->lists();
        // If the tail did not fill, all remaining items come from
        // the selected segments. Their count is bounded above by
        // 384 + 64*early_chunks. valid() reserves at least that much.
        const int rc = stage == FrontStage::Bind
            ? launch(G, items, Gm)
            : launch(list.counts, list.head(), Gm - list.budget);
        if (rc || stage == FrontStage::Hot) return rc;

        // Every pair referenced by these rows is ready. No subsequent
        // writer owns one of the same 8-value packets or exception words.
        const int64_t block = int64_t(front->local_rows) * H;
        const int64_t valid = int64_t(front->rows) * H;
        front->handle = front->submit(pairs, front->flags, pairmap, front->add, topk, H,
                                      front->result, block, valid, 1);
        if (front->handle < 0) return int(cudaErrorInvalidValue);
        static const bool log = [] {
          std::fprintf(stderr, "[ds41-mx] first reduce-scatter before W2 tail\n");
          return true;
        }();
        (void)log;
        return launch(list.counts + 1, list.tail(Gm), list.budget ? list.budget : Gm);
      }
    }
#define MOE_GEMM(RT, UBN, DBN, UNS, DNS) do { \
      const int usm = UNS * (int)sizeof(UgStageT<RT, UBN>), dsm = DNS * (int)sizeof(DgStageT<RT, DBN>); \
      const int v2sm = 3 * RT * 128; \
      static const bool attr = cudaFuncSetAttribute(up_gemm<RT, UBN, UNS, C2>, cudaFuncAttributeMaxDynamicSharedMemorySize, usm) == cudaSuccess && \
                               cudaFuncSetAttribute(down_gemm<RT, DBN, DNS, C2>, cudaFuncAttributeMaxDynamicSharedMemorySize, dsm) == cudaSuccess && \
                               cudaFuncSetAttribute(down_gemm<RT, DBN, DNS, C2, __nv_bfloat16>, cudaFuncAttributeMaxDynamicSharedMemorySize, dsm) == cudaSuccess && \
                               cudaFuncSetAttribute(down_gemm_v2<RT, DBN, 3, C2, float, Compact>, cudaFuncAttributeMaxDynamicSharedMemorySize, v2sm) == cudaSuccess && \
                               cudaFuncSetAttribute(down_gemm_v2<RT, DBN, 3, C2, __nv_bfloat16, Compact>, cudaFuncAttributeMaxDynamicSharedMemorySize, v2sm) == cudaSuccess; \
      if (!attr) return 3; \
      if (natural) { \
        auto nk = striped ? up_gemm<RT, UBN, UNS, true, true, true> : up_gemm<RT, UBN, UNS, true, true>; \
        if (striped) { \
          static const bool ok = cudaFuncSetAttribute(nk, cudaFuncAttributeMaxDynamicSharedMemorySize, usm) == cudaSuccess; \
          if (!ok) return 3; \
        } else { \
          static const bool ok = cudaFuncSetAttribute(nk, cudaFuncAttributeMaxDynamicSharedMemorySize, usm) == cudaSuccess; \
          if (!ok) return 3; \
        } \
        pdl_launch(nk, dim3(dim3(I / UBN, Gm)), dim3(256), usm, st, X, XS, W1, S1, W3, S3, I, rw, G, items, prow, hq, hs, topk, moe_swz); \
      } else if constexpr (RT == 64 && UBN == 128) { \
        if (use_up_v2 && (I % 64 == 0)) pdl_launch((up_gemm_v2_64<C2>), dim3(dim3(I / 64, Gm)), dim3(256), v2sm, st, X, XS, W1, S1, W3, S3, I, rw, G, items, prow, hq, hs, topk, moe_swz); \
        else pdl_launch((up_gemm<RT, UBN, UNS, C2>), dim3(dim3(I / UBN, Gm)), dim3(256), usm, st, X, XS, W1, S1, W3, S3, I, rw, G, items, prow, hq, hs, topk, moe_swz); \
      } else { \
        pdl_launch((up_gemm<RT, UBN, UNS, C2>), dim3(dim3(I / UBN, Gm)), dim3(256), usm, st, X, XS, W1, S1, W3, S3, I, rw, G, items, prow, hq, hs, topk, moe_swz); \
      } \
      if (np > 1 || dg || RT != 64) { \
        for (int pc = 0; pc < np; ++pc) { \
          if (use_dn_v2) { \
            if (pb16) pdl_launch((down_gemm_v2<RT, DBN, 3, C2, __nv_bfloat16, Compact>), dim3(dim3(hn / DBN, Gm)), dim3(256), v2sm, st, hq, hs, W2, S2, I, G, items, (__nv_bfloat16*)outv, pc * hn, hn, moe_swz, b16_stcs); \
            else pdl_launch((down_gemm_v2<RT, DBN, 3, C2, float, Compact>), dim3(dim3(hn / DBN, Gm)), dim3(256), v2sm, st, hq, hs, W2, S2, I, G, items, out, pc * hn, hn, moe_swz, down_stcs); \
          } else { \
            if (pb16) pdl_launch((down_gemm<RT, DBN, DNS, C2, __nv_bfloat16>), dim3(dim3(hn / DBN, Gm)), dim3(256), dsm, st, hq, hs, W2, S2, I, G, items, (__nv_bfloat16*)outv, pc * hn, hn, moe_swz, 0); \
            else pdl_launch((down_gemm<RT, DBN, DNS, C2>), dim3(dim3(hn / DBN, Gm)), dim3(256), dsm, st, hq, hs, W2, S2, I, G, items, out, pc * hn, hn, moe_swz, down_stcs); \
          } \
          if (np > 1 && pb16) pdl_launch(combine_kernel<__nv_bfloat16>, dim3((unsigned)(((long long)R * (hn / 4) + 255) / 256)), dim3(256), 0, st, (const __nv_bfloat16*)outv, (const int*)pairmap, add, y, R, topk, pc * hn, hn); \
          else if (np > 1) pdl_launch(combine_kernel<float>, dim3((unsigned)(((long long)R * (hn / 4) + 255) / 256)), dim3(256), 0, st, (const float*)out, (const int*)pairmap, add, y, R, topk, pc * hn, hn); } } \
      else pdl_launch((down_mx<4, C2, false, Compact>), dim3(dim3(H / 128, Gm)), dim3(128), 0, st, hq, hs, W2, S2, I, G, items, out); } while (0)
    if (GR == 128) { if (down_ns == 3) MOE_GEMM(128, 64, 128, 3, 3); else MOE_GEMM(128, 64, 128, 3, 2); }
    else if (down_ns == 3) MOE_GEMM(64, 128, 128, 3, 3);
    else MOE_GEMM(64, 128, 128, 3, 2);
#undef MOE_GEMM
  } else if (GR == 32) {
    pdl_launch((natural ? (striped ? up_mx<2, 1, true, false, true, true> : up_mx<2, 1, true, false, true>) : up_mx<2, 1, C2>), dim3(dim3(I / 128, Gm)), dim3(128), 0, st, X, XS, W1, S1, W3, S3, I, rw, G, items, prow, hq, hs, topk);
    pdl_launch((down_mx<2, C2, false, Compact>), dim3(dim3(H / 128, Gm)), dim3(128), 0, st, hq, hs, W2, S2, I, G, items, out);
  } else {
    pdl_launch((natural ? (striped ? up_mx<4, 1, true, false, true, true> : up_mx<4, 1, true, false, true>) : up_mx<4, 1, C2>), dim3(dim3(I / 128, Gm)), dim3(128), 0, st, X, XS, W1, S1, W3, S3, I, rw, G, items, prow, hq, hs, topk);
    pdl_launch((down_mx<4, C2, false, Compact>), dim3(dim3(H / 128, Gm)), dim3(128), 0, st, hq, hs, W2, S2, I, G, items, out);
  }
  return 0;
}

// Vectorized 128x4 SF swizzle for cuBLASLt MXFP8 (CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0):
// K_blk = K / 32 must be a multiple of 4 (K % 128 == 0). Each thread moves 4 contiguous UE8M0 bytes (uint32_t).
__global__ void swizzle_sf_u32_kernel(const uint32_t* __restrict__ src, uint32_t* __restrict__ dst,
                                      int R, int Kb_quads, int R_pad, int row_div) {
  // Iterate linearly over out_u32 so all global stores are 100% coalesced 128-byte cache-line writes!
  // For row_div == 32 (weight 32x32 block scales), each warp reads only 4 distinct src words (100% L1 broadcast).
  const long long total = (long long)R_pad * Kb_quads;
  for (long long out_u32 = (long long)blockIdx.x * blockDim.x + threadIdx.x; out_u32 < total; out_u32 += (long long)gridDim.x * blockDim.x) {
    const int tile = (int)(out_u32 >> 7);
    const int inner = (int)(out_u32 & 127);
    const int rb = tile / Kb_quads;
    const int cb = tile - rb * Kb_quads;
    const int r = (rb << 7) | ((inner & 3) << 5) | (inner >> 2);
    uint32_t val = 0x7f7f7f7fu;
    if (r < R) {
      const int sr = (row_div == 32) ? (r >> 5) : r;
      val = __ldg(src + (long long)sr * Kb_quads + cb);
    }
    dst[out_u32] = val;
  }
}

__global__ void swizzle_sf_strided_u32_kernel(const uint32_t* __restrict__ src, uint32_t* __restrict__ dst,
                                              int R, int Kb_quads, int R_pad, int row_stride_q, int groups) {
  const long long per_g = (long long)R_pad * Kb_quads;
  const long long total = per_g * groups;
  for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += (long long)gridDim.x * blockDim.x) {
    const int g = (int)(idx / per_g);
    const long long out_u32 = idx - (long long)g * per_g;
    const int tile = (int)(out_u32 >> 7);
    const int inner = (int)(out_u32 & 127);
    const int rb = tile / Kb_quads;
    const int cb = tile - rb * Kb_quads;
    const int r = (rb << 7) | ((inner & 3) << 5) | (inner >> 2);
    uint32_t val = 0x7f7f7f7fu;
    if (r < R) val = __ldg(src + (long long)r * row_stride_q + (long long)g * Kb_quads + cb);
    dst[idx] = val;
  }
}
__global__ void swizzle_sf_w_grouped_u32_kernel(const uint32_t* __restrict__ src, uint32_t* __restrict__ dst,
                                                int N, int Kb_quads, int N_pad, int groups) {
  const long long per_g = (long long)N_pad * Kb_quads;
  const long long total = per_g * groups;
  const int n_blk = N >> 5;
  for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += (long long)gridDim.x * blockDim.x) {
    const int g = (int)(idx / per_g);
    const long long out_u32 = idx - (long long)g * per_g;
    const int tile = (int)(out_u32 >> 7);
    const int inner = (int)(out_u32 & 127);
    const int rb = tile / Kb_quads;
    const int cb = tile - rb * Kb_quads;
    const int r = (rb << 7) | ((inner & 3) << 5) | (inner >> 2);
    uint32_t val = 0x7f7f7f7fu;
    if (r < N) val = __ldg(src + ((long long)g * n_blk + (r >> 5)) * Kb_quads + cb);
    dst[idx] = val;
  }
}
__global__ void unswizzle_sf_dout_u32_kernel(const uint32_t* __restrict__ src, uint32_t* __restrict__ dst,
                                             int M, int Nb_quads, int M_pad, int dst_row_q, int groups) {
  const long long per_g = (long long)M_pad * Nb_quads;
  const long long total = (long long)M * groups * Nb_quads;
  for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += (long long)gridDim.x * blockDim.x) {
    const int r = (int)(idx / (groups * Nb_quads));
    const int rem = (int)(idx - (long long)r * groups * Nb_quads);
    const int g = rem / Nb_quads;
    const int cb = rem - g * Nb_quads;
    const int rb = r >> 7;
    const int inner = ((r & 31) << 2) | ((r & 127) >> 5);
    const long long in_u32 = (long long)g * per_g + ((long long)rb * Nb_quads + cb) * 128LL + inner;
    dst[(long long)r * dst_row_q + (long long)g * Nb_quads + cb] = __ldg(src + in_u32);
  }
}
// Each warp produces 128 scale words in cuBLASLt order. The four
// components of a vector belong to rows lane+{0,32,64,96}. For weights
// this same vector is broadcast to all lanes. No floating-point work.
namespace {
using sfword = unsigned;
constexpr sfword kMissingSf = 0x7f7f7f7fu;
template<int V> struct SfCols {
  sfword v[V];
  __device__ __forceinline__ void fetch(const sfword* p,bool live) {
    if (!live) {
#pragma unroll
      for(int i=0;i<V;++i)v[i]=kMissingSf;
    } else if constexpr(V==4) {
      const uint4 w=__ldg(reinterpret_cast<const uint4*>(p));
      v[0]=w.x;v[1]=w.y;v[2]=w.z;v[3]=w.w;
    } else if constexpr(V==2) {
      const uint2 w=__ldg(reinterpret_cast<const uint2*>(p));
      v[0]=w.x;v[1]=w.y;
    } else {
      static_assert(V==1);
      v[0]=__ldg(p);
    }
  }
};

template<int Vec, bool Relay, bool FastB>
__global__ void sf_pair_kernel(const sfword* __restrict__ a, const sfword* __restrict__ b,
                               uint4* __restrict__ da, uint4* __restrict__ db,
                               int m,int n,int q,int mt,int nt,int real,int cut,
                               unsigned char* __restrict__ zero) {
  const int lane=threadIdx.x&31;
  const int w=(blockIdx.x*blockDim.x+threadIdx.x)>>5;
  const int g=blockIdx.y,G=gridDim.y;
  if(w>=cut) {
    const int j=w-cut;
    if(j>=nt*q){
      if constexpr(Relay){
        // At most two padded rows, only on the final TP3 rank.
        const int x=(j-nt*q)*32+lane;
        if(x<(m-real)*512) reinterpret_cast<uint4*>(zero)[x]=make_uint4(0,0,0,0);
      }
      return;
    }
    const int rb=j/q, c=j-rb*q;
    const int rows=n>>5, r=rb*4;
    if constexpr(FastB) {
      const sfword* p=b+(g*rows+r)*q+c;
      const uint4 v=make_uint4(__ldg(p),__ldg(p+q),__ldg(p+2*q),__ldg(p+3*q));
      db[(g*nt*q+j)*32+lane]=v;
    } else {
      sfword v[4];
#pragma unroll
      for(int k=0;k<4;++k)v[k]=r+k<rows?__ldg(b+(g*rows+r+k)*q+c):kMissingSf;
      db[(g*nt*q+j)*32+lane]=make_uint4(v[0],v[1],v[2],v[3]);
    }
  } else if constexpr(Relay){
    // W_o^A is [group][m128][8][128] and W_o^B expects
    // [m128][group][8][128]. A 512-byte strip is already swizzled.
    const int rb=w/64, c=w&7, group=(w>>3)&7;
    const int src=(group*((real+127)>>7)+rb)*8+c;
    uint4 val;
    if((rb+1)*128<=real) {
      val=__ldg(reinterpret_cast<const uint4*>(a)+src*32+lane);
    } else {
      sfword t[4];
#pragma unroll
      for(int j=0;j<4;++j){
        const int row=rb*128+lane+32*j;
        t[j]=row<real?__ldg(a+src*128+4*lane+j):row<m?0:kMissingSf;
      }
      val=make_uint4(t[0],t[1],t[2],t[3]);
    }
    da[w*32+lane]=val;
  } else {
    const int j=w*Vec;
    const int rb=j/q, c=j-rb*q;
    SfCols<Vec> row[4];
#pragma unroll
    for(int k=0;k<4;++k) {
      const int r=rb*128+lane+k*32;
      row[k].fetch(a+(((r<m?r:0)*G+g)*q+c),r<m);
    }
#pragma unroll
    for(int k=0;k<Vec;++k)
       da[(g*mt*q+j+k)*32+lane]=make_uint4(row[0].v[k],row[1].v[k],row[2].v[k],row[3].v[k]);
  }
}

template<int V,bool Relay,bool FastB>
int sf_pair_run(const void* a,const void* b,void* da,void* db,int m,int n,int q,int groups,
                int real,void* tmp,cudaStream_t st,int block) {
  const int mt=(m+127)>>7,nt=(n+127)>>7;
  const int cut=mt*(q/V);
  const int warps=cut+nt*q+(Relay?(m-real)*16:0);
  dim3 grid((warps+block/32-1)/(block/32),groups);
  auto tail=Relay?static_cast<unsigned char*>(tmp)+size_t(real)*8192:nullptr;
  sf_pair_kernel<V,Relay,FastB><<<grid,block,0,st>>>(
     (const sfword*)a,(const sfword*)b,(uint4*)da,(uint4*)db,m,n,q,mt,nt,real,cut,tail);
  return (int)cudaGetLastError();
}

int sf_launch(const void* a,const void* b,void* da,void* db,int m,int n,int q,int groups,
              int real,void* tmp,cudaStream_t st,int block,int width,bool fast) {
  if(!a||!b||!da||!db||m<1||m>131072||n<32||n>65536||(n&31)||q<1||q>512||groups<1||groups>16
     || ((uintptr_t(da)|uintptr_t(db))&15u) || ((uintptr_t(a)|uintptr_t(b))&3u))return -1;
  if(real){
    if(real<1||real>m||m-real>2||q!=64||groups!=1||n!=5120||!tmp||
       ((uintptr_t(tmp)|uintptr_t(a))&15u))return -1;
    return sf_pair_run<1,true,true>(a,b,da,db,m,n,q,1,real,tmp,st,block);
  }
  if((q&1)||((uintptr_t)a&7u))width=1;
  else if((q&3)||((uintptr_t)a&15u))width=width>2?2:width;
#define SF_PACK(V,B) sf_pair_run<V,false,B>(a,b,da,db,m,n,q,groups,0,nullptr,st,block)
  if(!(n&127)&&fast)return width==4?SF_PACK(4,true):width==2?SF_PACK(2,true):SF_PACK(1,true);
  return width==4?SF_PACK(4,false):width==2?SF_PACK(2,false):SF_PACK(1,false);
#undef SF_PACK
}
}

namespace {
__global__ void sf_mismatches(const uint4* sa,const uint4* sb,const uint4* expected,
                              int na,int nb,unsigned* flags) {
  unsigned bad=0;
  for(int j=blockIdx.x*blockDim.x+threadIdx.x;j<na+nb;j+=gridDim.x*blockDim.x) {
    uint4 a=j<na?sa[j]:sb[j-na],b=expected[j];
    if(a.x!=b.x||a.y!=b.y||a.z!=b.z||a.w!=b.w)bad|=j<na?1u:2u;
  }
  if(bad)atomicOr(flags,bad);
}
}

// Only used in check mode, before Lt acquires its workspace.
extern "C" int ds41_sf_check(const void* sa,const void* sb,void* expected,
                             size_t na,size_t nb,cudaStream_t st) {
  if(((na|nb)&15u)||na+nb>(1ull<<31))return -1;
  auto* flag=(unsigned*)((char*)expected+na+nb);
  unsigned host=0;
  if(cudaMemsetAsync(flag,0,4,st)!=cudaSuccess)return -1;
  sf_mismatches<<<256,256,0,st>>>((const uint4*)sa,(const uint4*)sb,
      (const uint4*)expected,(int)(na/16),(int)(nb/16),flag);
  if(cudaGetLastError()!=cudaSuccess||
     cudaMemcpyAsync(&host,flag,4,cudaMemcpyDeviceToHost,st)!=cudaSuccess||
     cudaStreamSynchronize(st)!=cudaSuccess)return -1;
  return (int)host;
}

extern "C" int ds41_sf_pair(const void* a,const void* b,void* da,void* db,
                             int m,int n,int q,int g,int real,void* tmp,cudaStream_t st) {
  const int width=(m<=2731 && q<=32)?2:1;
  return sf_launch(a,b,da,db,m,n,q,g,real,tmp,st,256,width,true);
}
extern "C" int rs_lt_mxfp8(const void* aq, const void* as_, const void* w, const void* ws, void* y,
                           int M, int N, int K, int bf16out, cudaStream_t st);
extern "C" int rs_lt_mxfp8_grouped_q8(const void* aq, const void* as_, const void* w, const void* ws,
                                      void* yq, void* ysc, int M, int N, int K, int groups, int ld_out, cudaStream_t st);

extern "C" int rs_lt_first_query(int m);
extern "C" int ds41_first_query_gemm(const void* x,const void* s,const void* w,const void* ws,
                                      void* y,int m,cudaStream_t st) {
  if (!x || !s || !w || !ws || !y || (m!=1024 && m!=1366 && m!=1364)) return -1;
  if (g_gemm_version != 0 || (std::getenv("DS41_PF_LT_MX") && std::getenv("DS41_PF_LT_MX")[0]=='0') ||
      (std::getenv("DS41_PF_LT_MIN_M") && m<std::atoi(std::getenv("DS41_PF_LT_MIN_M")))) return 1;
  if (rs_lt_mxfp8(x,s,w,ws,y,m,32768,1280,1,st)!=0) return 1;
  return rs_lt_first_query(m) ? 0 : 1;
}

extern "C" {
// y [M, N] FP32 = A . W^T: A E4M3 [M, K] + UE8M0 [M, K/32], W E4M3 [N, K] + E8M0 [ceil(N/32), K/32]; K % 64 == 0, N % 8 == 0
int ds41_swizzle_sf_strided_u32(const void* src, void* dst, int R, int K_blk, int row_stride_blk, int groups, cudaStream_t st) {
  if (R < 1 || (K_blk & 3) || (row_stride_blk & 3) || groups < 1) return 1;
  const int R_pad = (R + 127) & ~127;
  const int kb_q = K_blk >> 2;
  const long long total = (long long)groups * R_pad * kb_q;
  const int blocks = (int)std::min(2048LL, (total + 255) / 256);
  swizzle_sf_strided_u32_kernel<<<blocks, 256, 0, st>>>((const uint32_t*)src, (uint32_t*)dst, R, kb_q, R_pad, row_stride_blk >> 2, groups);
  return (int)cudaGetLastError();
}
int ds41_swizzle_sf_w_grouped_u32(const void* src, void* dst, int N, int K_blk, int groups, cudaStream_t st) {
  if (N < 1 || (N & 31) || (K_blk & 3) || groups < 1) return 1;
  const int N_pad = (N + 127) & ~127;
  const int kb_q = K_blk >> 2;
  const long long total = (long long)groups * N_pad * kb_q;
  const int blocks = (int)std::min(2048LL, (total + 255) / 256);
  swizzle_sf_w_grouped_u32_kernel<<<blocks, 256, 0, st>>>((const uint32_t*)src, (uint32_t*)dst, N, kb_q, N_pad, groups);
  return (int)cudaGetLastError();
}
int ds41_unswizzle_sf_dout_u32(const void* src, void* dst, int M, int N_blk, int dst_row_blk, int groups, cudaStream_t st) {
  if (M < 1 || (N_blk & 3) || (dst_row_blk & 3) || groups < 1) return 1;
  const int M_pad = (M + 127) & ~127;
  const int nb_q = N_blk >> 2;
  const long long total = (long long)M * groups * nb_q;
  const int blocks = (int)std::min(2048LL, (total + 255) / 256);
  unswizzle_sf_dout_u32_kernel<<<blocks, 256, 0, st>>>((const uint32_t*)src, (uint32_t*)dst, M, nb_q, M_pad, dst_row_blk >> 2, groups);
  return (int)cudaGetLastError();
}
int ds41_swizzle_sf_u32(const void* src, void* dst, int R, int K_blk, int row_div, cudaStream_t st) {
  if (R < 1 || (K_blk & 3) || (row_div != 1 && row_div != 32)) return 1;
  const int Kb_quads = K_blk >> 2;
  const int R_pad = (R + 127) & ~127;
  const long long total = (long long)R_pad * Kb_quads;
  const unsigned grid = (unsigned)min((total + 255) / 256, 2048LL);
  swizzle_sf_u32_kernel<<<grid, 256, 0, st>>>((const uint32_t*)src, (uint32_t*)dst, R, Kb_quads, R_pad, row_div);
  return (int)cudaGetLastError();
}
int ds41_fp8_gemm_mx_native(const void* aq, const void* as_, const void* w, const void* ws, void* y, int M, int N, int K, int bf16out, cudaStream_t st);
int ds41_fp8_gemm_mx_ex(const void* aq, const void* as_, const void* w, const void* ws, void* y, int M, int N, int K, int bf16out, cudaStream_t st) {
  if (M < 1 || K % GK || N % 8) return 1;
  static const bool lt_on = !(std::getenv("DS41_PF_LT_MX") && std::getenv("DS41_PF_LT_MX")[0] == '0');
  static const int lt_min_m = std::getenv("DS41_PF_LT_MIN_M") ? std::atoi(std::getenv("DS41_PF_LT_MIN_M")) : 256;
  if (lt_on && g_gemm_version == 0 && M >= lt_min_m && (K & 127) == 0 && (N & 31) == 0) {
    const int rc = rs_lt_mxfp8(aq, as_, w, ws, y, M, N, K, bf16out, st);
    if (rc == 0) return 0;
  }
  return ds41_fp8_gemm_mx_native(aq, as_, w, ws, y, M, N, K, bf16out, st);
}
int ds41_fp8_gemm_mx_native(const void* aq, const void* as_, const void* w, const void* ws, void* y, int M, int N, int K, int bf16out, cudaStream_t st) {
  if (M < 1 || K % GK || N % 8) return 1;
  // DS41_GEMM_SHAPES=1: count the calls per (M, N, K), printed every 100 calls (to tune on the real shapes)
  static const bool shapes = std::getenv("DS41_GEMM_SHAPES") && std::getenv("DS41_GEMM_SHAPES")[0] == '1';
  if (shapes) {
    static std::map<std::tuple<int, int, int>, int> cnt; static int calls = 0;
    ++cnt[std::make_tuple(M, N, K)];
    if (++calls % 100 == 0) { for (auto& kv : cnt) fprintf(stderr, "[ds41-gemm-shape] M %d N %d K %d: %d\n", std::get<0>(kv.first), std::get<1>(kv.first), std::get<2>(kv.first), kv.second); fprintf(stderr, "[ds41-gemm-shape] --\n"); }
  }
  static const int env_v = std::getenv("DS41_GEMM_V") ? std::atoi(std::getenv("DS41_GEMM_V")) : 4;
  const int v = g_gemm_version ? g_gemm_version : env_v;
// (measured on the TP3 prefill shapes at 2048 / 4096 rows: 2 stages with two blocks per SM beat 3-4 stages and a 64 x 64
// warp tile; DS41_GEMM_V=1 the original kernel)
  // default (3): fp8_gemm_mx3 with swizzled 64-byte rows and 3 stages (two blocks per SM); a 64-row block tile up to 256
  // rows (the decoder replay's 128: twice the blocks). Measured on the shapes of a 4k CED prefill (ds41-gemm-bench, calls
  // weighted): fp8_gemm_mx2 100.2 ms, this 86.7 ms; padded 96-byte rows with 2 stages 94.1, 3-4 stages with padding or
  // 4 stages (one block per SM) and 64 x 64 warp tiles slower. Bitwise equal to v2 on every shape. DS41_GEMM_V=2: v2.
  if (v == 4 && K % 128 == 0) return M <= 256 ? launch_g4<2, 2, 2, 4, 3>(aq, as_, w, ws, y, M, N, K, bf16out, st)
                                              : K >= 2560 ? launch_g4<2, 2, 4, 8, 3>(aq, as_, w, ws, y, M, N, K, bf16out, st)
                                              : (K == 1280 && N >= 4096) ? launch_g4<2, 4, 4, 4, 2>(aq, as_, w, ws, y, M, N, K, bf16out, st)
                                                          : launch_g3<2, 4, 4, 3, 0>(aq, as_, w, ws, y, M, N, K, bf16out, st);
  if (v == 5 && K % 128 == 0) return M <= 256 ? launch_g4<2, 2, 2, 4, 3>(aq, as_, w, ws, y, M, N, K, bf16out, st)
                                              : launch_g4<2, 4, 4, 4, 2>(aq, as_, w, ws, y, M, N, K, bf16out, st);
  if (v == 6 && K % 128 == 0) return M <= 256 ? launch_g4<2, 2, 2, 4, 3>(aq, as_, w, ws, y, M, N, K, bf16out, st)
                                              : launch_g4<2, 2, 4, 8, 3>(aq, as_, w, ws, y, M, N, K, bf16out, st);
  if (v >= 3) return M <= 256 ? launch_g3<1, 4, 4, 3, 0>(aq, as_, w, ws, y, M, N, K, bf16out, st)
                              : launch_g3<2, 4, 4, 3, 0>(aq, as_, w, ws, y, M, N, K, bf16out, st);
  if (v != 1) {
    const dim3 gr((M + GM - 1) / GM, (N + GN - 1) / GN);
    if (bf16out) fp8_gemm_mx2<true, 2, 4, 4><<<gr, 256, 0, st>>>((const uint8_t*)aq, (const uint8_t*)as_, (const uint8_t*)w, (const uint8_t*)ws, y, M, N, K);
    else fp8_gemm_mx2<false, 2, 4, 4><<<gr, 256, 0, st>>>((const uint8_t*)aq, (const uint8_t*)as_, (const uint8_t*)w, (const uint8_t*)ws, y, M, N, K);
    return (int)cudaGetLastError();
  }
  if (bf16out) { fp8_gemm_mx<true><<<dim3((M + GM - 1) / GM, (N + GN - 1) / GN), 256, 0, st>>>((const uint8_t*)aq, (const uint8_t*)as_, (const uint8_t*)w, (const uint8_t*)ws, y, M, N, K); return (int)cudaGetLastError(); }
  fp8_gemm_mx<false><<<dim3((M + GM - 1) / GM, (N + GN - 1) / GN), 256, 0, st>>>((const uint8_t*)aq, (const uint8_t*)as_, (const uint8_t*)w,
                                                                       (const uint8_t*)ws, y, M, N, K);
  return (int)cudaGetLastError();
}
int ds41_gemm_version(int v) { g_gemm_version = v; return 0; }
// `groups` independent fp8_gemm_mx3 GEMMs in one launch: A [M, groups K] (E4M3 + UE8M0 [M, groups K / 32]), W [groups N,
// K] (+ scales [groups N / 32, K / 32]), y [M, groups N] with group g's columns [g N, +N) = A[:, g K, +K] . W[g]^T --
// each group's MMA sequence that of its own ds41_fp8_gemm_mx_ex call (N % 32 == 0)
int ds41_fp8_gemm_mx_grouped(const void* aq, const void* as_, const void* w, const void* ws, void* y, int M, int N, int K, int groups, int bf16out, cudaStream_t st) {
  if (M < 1 || K % GK || N % 32 || groups < 1) return 1;
  static const int env_v = std::getenv("DS41_GEMM_V") ? std::atoi(std::getenv("DS41_GEMM_V")) : 4;
  const int v = g_gemm_version ? g_gemm_version : env_v;
  if (v >= 4 && K % 128 == 0 && (M <= 256 || K >= 3072))
    return M <= 256 ? launch_g4<2, 2, 2, 4, 3>(aq, as_, w, ws, y, M, N, K, bf16out, st, groups)
                    : launch_g4<2, 2, 4, 8, 3>(aq, as_, w, ws, y, M, N, K, bf16out, st, groups);
  return M <= 256 ? launch_g3<1, 4, 4, 3, 0>(aq, as_, w, ws, y, M, N, K, bf16out, st, groups)
                  : launch_g3<2, 4, 4, 3, 0>(aq, as_, w, ws, y, M, N, K, bf16out, st, groups);
}
// the grouped GEMM with MXFP8 output (yq [M, ld_out] E4M3 + ysc [M, ld_out / 32] UE8M0; columns past groups N untouched):
// bitwise act_quant_fp8 of ds41_fp8_gemm_mx_grouped's BF16 output (wo_a of the prefill, DS41_PF_WOA_MX). Nonzero: not run.
int ds41_fp8_gemm_mx_grouped_q8_native(const void* aq, const void* as_, const void* w, const void* ws, void* yq, void* ysc, int M, int N, int K, int groups, int ld_out, cudaStream_t st) {
  if (M <= 64 || K % 128 || N % 32 || groups < 1 || ld_out < groups * N || ld_out % 32) return 1;
  // 64x128 with two stages uses 48 KiB/CTA instead of 96 KiB.
  // Restrict this to long, full-head TOA projections. Keep the original
  // plans for short prompts, padded output strides and local head groups.
  if (M >= 1024 && N == 1024 && K == 4096 && groups == 8 && ld_out == groups * N)
    return launch_g4_out<2, 2, 2, 2, 8, 2, true>(aq, as_, w, ws, yq, ysc, M, N, K, st, groups, ld_out);
  return M <= 256 ? launch_g4_out<2, 2, 2, 2, 4, 3>(aq, as_, w, ws, yq, ysc, M, N, K, st, groups, ld_out)
                  : launch_g4_out<2, 2, 2, 4, 8, 3>(aq, as_, w, ws, yq, ysc, M, N, K, st, groups, ld_out);
}
int rs_lt_toa_pair(const void*,const void*,const void*,const void*,const void*,const void*,
                   void*,void*,int,int,cudaStream_t);
int ds41_toa_scale_relay(const void* x,const void* xs,const void* wa,const void* sa,const void* wb,
                  const void* sb,void* yq,void* out,int rows,int m,cudaStream_t st) {
  static const bool lt_on = !(std::getenv("DS41_PF_LT_MX") && std::getenv("DS41_PF_LT_MX")[0] == '0');
  static const bool gq8_lt = !(std::getenv("DS41_PF_LT_WOA") && std::getenv("DS41_PF_LT_WOA")[0] == '0');
  static const int lt_min_m = std::getenv("DS41_PF_LT_MIN_M") ? std::atoi(std::getenv("DS41_PF_LT_MIN_M")) : 256;
  if (!lt_on || !gq8_lt || g_gemm_version!=0 || rows<lt_min_m || m<lt_min_m) return 1;
  return rs_lt_toa_pair(x,xs,wa,sa,wb,sb,yq,out,rows,m,st);
}
int ds41_fp8_gemm_mx_grouped_q8(const void* aq, const void* as_, const void* w, const void* ws, void* yq, void* ysc, int M, int N, int K, int groups, int ld_out, cudaStream_t st) {
  if (M <= 64 || K % 128 || N % 32 || groups < 1 || ld_out < groups * N || ld_out % 32) return 1;
  static const bool lt_on = !(std::getenv("DS41_PF_LT_MX") && std::getenv("DS41_PF_LT_MX")[0] == '0');
  static const bool gq8_lt = !(std::getenv("DS41_PF_LT_WOA") && std::getenv("DS41_PF_LT_WOA")[0] == '0');
  static const int lt_min_m = std::getenv("DS41_PF_LT_MIN_M") ? std::atoi(std::getenv("DS41_PF_LT_MIN_M")) : 256;
  if (lt_on && gq8_lt && g_gemm_version == 0 && M >= lt_min_m && (N & 127) == 0 && (ld_out & 127) == 0) {
    if (rs_lt_mxfp8_grouped_q8(aq, as_, w, ws, yq, ysc, M, N, K, groups, ld_out, st) == 0) return 0;
  }
  return ds41_fp8_gemm_mx_grouped_q8_native(aq, as_, w, ws, yq, ysc, M, N, K, groups, ld_out, st);
}
int ds41_fp8_gemm_mx(const void* aq, const void* as_, const void* w, const void* ws, float* y, int M, int N, int K, cudaStream_t st) {
  return ds41_fp8_gemm_mx_ex(aq, as_, w, ws, y, M, N, K, 0, st);
}
// the shared memory limit of the in-kernel quantization (once, before any graph capture: not allowed inside one)
int ds41_fp8_gemv_mx_init() {
  int device;
  if (cudaGetDevice(&device) != cudaSuccess) return 4;
  const uint64_t bit = unsigned(device) < 64 ? uint64_t(1) << device : 0;
  if (mx_initialized.load(std::memory_order_acquire) & bit) return 0;
  static std::mutex guard;
  const std::lock_guard<std::mutex> lock(guard);
  if (mx_initialized.load(std::memory_order_relaxed) & bit) return 0;
  for (auto f : {fp8_gemv_mx<4, 1>, fp8_gemv_mx<4, 2>, fp8_gemv_mx<4, 4>, fp8_gemv_mx<4, 8>})
    if (cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, 92 * 1024)) return 4;
  for (auto f : {mxfp4_gemv_mx<2, 1, 1>, mxfp4_gemv_mx<2, 2, 1>, mxfp4_gemv_mx<2, 4, 1>, mxfp4_gemv_mx<2, 8, 1>})
    if (cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, 92 * 1024)) return 4;
  if (bit && paired_store_enabled()) {
    init_paired_silu<<<256, 256>>>();
    if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(nullptr) != cudaSuccess) return 4;
  }
  mx_initialized.fetch_or(bit, std::memory_order_release);
  return 0;
}
int ds41_quant_mxfp4_dense_bf16(const void* w_bf16, void* w_pack, void* s_pack, int n, int k, cudaStream_t st) {
  if (n < 8 || (n & 7) || k < 128 || (k & 127)) return 1;
  const int blocks = (n >> 3) * (k >> 7);
  quant_mxfp4_dense_kernel<false><<<(unsigned)blocks, 128, 0, st>>>(w_bf16, nullptr, (uint8_t*)w_pack, (uint8_t*)s_pack, n, k);
  return (int)cudaGetLastError();
}
int ds41_quant_mxfp4_dense_fp8(const void* w_fp8, const void* s_fp8, void* w_pack, void* s_pack, int n, int k, cudaStream_t st) {
  if (n < 8 || (n & 7) || k < 128 || (k & 127)) return 1;
  const int blocks = (n >> 3) * (k >> 7);
  quant_mxfp4_dense_kernel<true><<<(unsigned)blocks, 128, 0, st>>>(w_fp8, (const uint8_t*)s_fp8, (uint8_t*)w_pack, (uint8_t*)s_pack, n, k);
  return (int)cudaGetLastError();
}
int ds41_mxfp4_gemv_mx_job(const void* x, const void* aq, const void* as_, const void* w, const void* ws, void* y, int m, int n, int k, int ob16, const HcJob* jp, cudaStream_t st) {
  if (m < 1 || m > 32 || (k & 127) || (n & 7)) return 1;
  HcJob job = *jp;
  job.ctas = hcj::ctas(job.kind, job.T);
  if (!hcj::valid(job)) return 1;
  if (m > 16 && !aq) return 1;
  static const int force = std::getenv("DS41_GEMV_SPLIT") ? std::atoi(std::getenv("DS41_GEMV_SPLIT")) : 0;
  int S = 8;
  const int ns = k >> 7;
  if (force > 0) S = force;
  else while (S > 1 && ns / S < 2) S /= 2;
  const int sm = aq ? 0 : m * k + m * k / 32;
  if (sm > 48 * 1024 && ds41_fp8_gemv_mx_init()) return 4;
#define M4_GEMV(SS, T) pdl_launch((mxfp4_gemv_mx<2, SS, T>), dim3((n / 8 + 8 / SS - 1) / (8 / SS) + job.ctas), dim3(256), (size_t)sm, st, (const __nv_bfloat16*)x, (const uint8_t*)aq, (const uint8_t*)as_, (const uint8_t*)w, (const uint8_t*)ws, y, m, n, k, ob16, job)
  if (m <= 16) { switch (S) { case 1: M4_GEMV(1, 1); break; case 2: M4_GEMV(2, 1); break; case 4: M4_GEMV(4, 1); break; default: M4_GEMV(8, 1); } }
  else { switch (S) { case 1: M4_GEMV(1, 2); break; case 2: M4_GEMV(2, 2); break; case 4: M4_GEMV(4, 2); break; default: M4_GEMV(8, 2); } }
#undef M4_GEMV
  return (int)cudaGetLastError();
}
int ds41_mxfp4_gemv_mx_q(const void* x, const void* aq, const void* as_, const void* w, const void* ws, void* y, int m, int n, int k, int ob16, cudaStream_t st) {
  HcJob none{}; return ds41_mxfp4_gemv_mx_job(x, aq, as_, w, ws, y, m, n, k, ob16, &none, st);
}
int ds41_fp8_gemv_mx_job(const void* x, const void* aq, const void* as_, const void* w, const void* ws, void* y, int m, int n, int k, int ob16, const HcJob* jp, cudaStream_t st);
int ds41_fp8_gemv_mx_q(const void* x, const void* aq, const void* as_, const void* w, const void* ws, void* y, int m, int n, int k, int ob16, cudaStream_t st) {
  HcJob none{}; return ds41_fp8_gemv_mx_job(x, aq, as_, w, ws, y, m, n, k, ob16, &none, st);
}
// ds41_fp8_gemv_mx_q with an mHC mix job (ds41_hc_job.cuh; job->kind 0: none) in the grid's first CTAs
int ds41_fp8_gemv_mx_job(const void* x, const void* aq, const void* as_, const void* w, const void* ws, void* y, int m, int n, int k, int ob16, const HcJob* jp, cudaStream_t st) {
  if (m < 1 || m > 32 || k % 64 || n % 8) return 1;
  HcJob job = *jp;
  job.ctas = hcj::ctas(job.kind, job.T);
  if (!hcj::valid(job)) return 1;
  if (m > 16 && !aq) return 1;   // (17..32 rows: always the quantized input from global memory)
  // split K 8 ways while every warp keeps >= 2 spans (cold weights, m = 1: wq_b 69.6 -> 67.2 us, wo_b 70.5 -> 67.7,
  // wq_a [1280 x 5120] 38.6 -> 32.3; DS41_GEMV_SPLIT forces S)
  static const int force = std::getenv("DS41_GEMV_SPLIT") ? std::atoi(std::getenv("DS41_GEMV_SPLIT")) : 0;
  int S = 8;
  if (force > 0) S = force;
  else while (S > 1 && k / 64 / S < 2) S /= 2;
  const int sm = aq ? 0 : m * k + m * k / 32;
  if (sm > 48 * 1024 && ds41_fp8_gemv_mx_init()) return 4;
#define GEMV_MX(UU, SS, T) pdl_launch((fp8_gemv_mx<UU, SS, T>), dim3((n / 8 + 8 / SS - 1) / (8 / SS) + job.ctas), dim3(256), (size_t)sm, st, (const __nv_bfloat16*)x, (const uint8_t*)aq, (const uint8_t*)as_, (const uint8_t*)w, (const uint8_t*)ws, y, m, n, k, ob16, job)
  // Only change the number of independent 64-B loads per iteration. Keep the split,
  // warp mapping, ascending K traversal and reduction tree intact (including HcJob).
  static const bool shape_u = std::getenv("DS41_FP8_SHAPE_U") && std::getenv("DS41_FP8_SHAPE_U")[0] == '1';
  if (shape_u && aq && m <= 16 && S == 8 && k == 4096 && n == 5120) { GEMV_MX(8, 8, 1); }
  else if (shape_u && aq && m <= 16 && S == 8 && k == 5120 && (n == 608 || n == 896)) { GEMV_MX(2, 8, 1); }
  else if (shape_u && aq && m <= 16 && S == 8 && k == 6144 && (n == 8544 || n == 12800)) { GEMV_MX(6, 8, 1); }
  else if (m <= 16) { switch (S) { case 1: GEMV_MX(4, 1, 1); break; case 2: GEMV_MX(4, 2, 1); break; case 4: GEMV_MX(4, 4, 1); break; default: GEMV_MX(4, 8, 1); } }
  else { switch (S) { case 1: GEMV_MX(2, 1, 2); break; case 2: GEMV_MX(2, 2, 2); break; case 4: GEMV_MX(2, 4, 2); break; default: GEMV_MX(2, 8, 2); } }
#undef GEMV_MX
  return (int)cudaGetLastError();
}
// largest m k quantized in shared memory (else the caller quantizes first and passes aq / as_)
size_t ds41_fp8_gemv_mx_smem_max() { return 92 * 1024; }
// y [m, n] FP32 = x . W^T, FP8 W [n, k] with BF16 x (row stride xs elements; rpg > 0: block-diagonal groups of rpg
// weight rows, group g reading input elements [g k, +k)); m <= 32, k % 64 == 0, n % 8 == 0
int ds41_fp8_gemv_mx_grouped_q8(const void* aq, const void* as_, const void* w, const void* ws,
                                void* yq, void* ys, int m, int n, int k, int xs, int rpg, cudaStream_t st) {
  if (m < 1 || m > 32 || (k & 127) || (n & 31) || rpg <= 0 || (rpg & 31) || (xs & 31)) return 1;
  if (m <= 16)
    pdl_launch((fp8_gemv_mx_grouped_q8<4, 1>), dim3(n >> 5), dim3(256), 0, st,
               (const uint8_t*)aq, (const uint8_t*)as_, (const uint8_t*)w, (const uint8_t*)ws,
               (uint8_t*)yq, (uint8_t*)ys, m, n, k, xs, rpg);
  else
    pdl_launch((fp8_gemv_mx_grouped_q8<4, 2>), dim3(n >> 5), dim3(256), 0, st,
               (const uint8_t*)aq, (const uint8_t*)as_, (const uint8_t*)w, (const uint8_t*)ws,
               (uint8_t*)yq, (uint8_t*)ys, m, n, k, xs, rpg);
  return (int)cudaGetLastError();
}
int ds41_fp8_gemv_mx_grouped_f32(const void* aq, const void* as_, const void* w, const void* ws,
                                 float* y, int m, int n, int k, int xs, int rpg, cudaStream_t st) {
  if (m < 1 || m > 32 || (k & 63) || (n & 7) || rpg <= 0 || (rpg & 7) || (xs & 31)) return 1;
  int S = 8;
  while (S > 1 && k / 64 / S < 2) S /= 2;
#define GEMV_MXG(UU, SS, TT) pdl_launch((fp8_gemv_mx_grouped_f32<UU, SS, TT>), dim3((n / 8 + 8 / SS - 1) / (8 / SS)), dim3(256), 0, st, (const uint8_t*)aq, (const uint8_t*)as_, (const uint8_t*)w, (const uint8_t*)ws, y, m, n, k, xs, rpg)
  if (m <= 16) { switch (S) { case 1: GEMV_MXG(4, 1, 1); break; case 2: GEMV_MXG(4, 2, 1); break; case 4: GEMV_MXG(4, 4, 1); break; default: GEMV_MXG(4, 8, 1); } }
  else {
    // MT=2 (17..32 rows, c4/c8 verify): U=2 cuts regs 168 -> 106 (2 CTAs/SM vs 1), 100% L0 bit-exact.
    switch (S) { case 1: GEMV_MXG(2, 1, 2); break; case 2: GEMV_MXG(2, 2, 2); break; case 4: GEMV_MXG(2, 4, 2); break; default: GEMV_MXG(2, 8, 2); }
  }
#undef GEMV_MXG
  return (int)cudaGetLastError();
}
int ds41_fp8_gemv_bx(const void* x, const void* w, const void* ws, float* y, int m, int n, int k, int xs, int rpg, cudaStream_t st) {
  if (m < 1 || m > 32 || k % 64 || n % 8 || (rpg && rpg % 8)) return 1;
  int S = 8;
  while (S > 1 && k / 64 / S < 2) S /= 2;
#define GEMV_BX(SS, TT) pdl_launch((fp8_gemv_bx<SS, TT>), dim3((n / 8 + 8 / SS - 1) / (8 / SS)), dim3(256), 0, st, (const __nv_bfloat16*)x, (const uint8_t*)w, (const uint8_t*)ws, y, m, n, k, xs, rpg)
  if (m <= 16) { switch (S) { case 1: GEMV_BX(1, 1); break; case 2: GEMV_BX(2, 1); break; case 4: GEMV_BX(4, 1); break; default: GEMV_BX(8, 1); } }
  else { switch (S) { case 1: GEMV_BX(1, 2); break; case 2: GEMV_BX(2, 2); break; case 4: GEMV_BX(4, 2); break; default: GEMV_BX(8, 2); } }
#undef GEMV_BX
  return (int)cudaGetLastError();
}
int ds41_bf16_gemv_mx(const void* x, const void* w, float* y, int m, int n, int k, cudaStream_t st) {
  if (m < 1 || m > 16 || k % 32 || n % 8) return 1;
  const int warps = 8;
  pdl_launch((bf16_gemv_mx<4>), dim3((n / 8 + warps - 1) / warps), dim3(32 * warps), 0, st, (const __nv_bfloat16*)x, (const __nv_bfloat16*)w, y, m, n, k);
  return (int)cudaGetLastError();
}
int ds41_coherent_host_zero() {
  int dev, p, c, h;
  if (cudaGetDevice(&dev) != cudaSuccess || dev != 0) return 0;
  return cudaDeviceGetAttribute(&p, cudaDevAttrPageableMemoryAccess, dev) == cudaSuccess && p &&
         cudaDeviceGetAttribute(&c, cudaDevAttrConcurrentManagedAccess, dev) == cudaSuccess && c &&
         cudaDeviceGetAttribute(&h, cudaDevAttrPageableMemoryAccessUsesHostPageTables, dev) == cudaSuccess && h;
}
int ds41_requant_shards(EngramShards d, const uint32_t* rows, void* q, void* s, long long n, cudaStream_t st) {
  if (n <= 0 || n > (1LL << 28)) return 1;
  pdl_launch(requant_shards_kernel, dim3((unsigned)n), dim3(256), 0, st, d, rows, (uint8_t*)q, (uint8_t*)s);
  return (int)cudaGetLastError();
}
int ds41_requant_fp8(const void* wq, const void* ws, void* q, void* s, long long numel, cudaStream_t st) {
  if (numel % 32) return 1;
  const long long blocks = numel / 32;
  pdl_launch(requant_fp8_kernel, dim3((unsigned)((blocks + 7) / 8)), dim3(256), 0, st, (const uint8_t*)wq, (const uint8_t*)ws, (uint8_t*)q, (uint8_t*)s, blocks);
  return (int)cudaGetLastError();
}
int ds41_act_quant_fp8(const void* x, void* q, void* s, long long numel, cudaStream_t st) {
  if (numel % 32) return 1;
  const long long blocks = numel / 32;
  pdl_launch(act_quant_fp8_kernel, dim3((unsigned)((blocks + 7) / 8)), dim3(256), 0, st, (const __nv_bfloat16*)x, (uint8_t*)q, (uint8_t*)s, blocks);
  return (int)cudaGetLastError();
}
// prefill items (grouped GEMMs): the down output of every pair, FP32 [P, H], is at most 512 MiB -- more pairs (two
// chunks in one call, Model::moe_groups) run down + combine in column passes over one buffer of H / passes columns
// (each output's MMA sequence and each sum the same; w2's rows split between the passes, read once): the eager peak
// (and the memory left to the page cache) of a 4096-row call
inline int col_passes(int R, int topk, int E) {
  const size_t P = (size_t)R * topk;
  if (!(gr_of(R, topk, E) == 64 || gr_of(R, topk, E) == 128)) return 1;
  // DS41_MOE_OUT_MB (512): the cap (MiB) of that buffer; 1024 keeps a two-chunk (8192-row) call in one pass, so its
  // combine can run inside the reduce-scatter (Model moe_rs)
  static const size_t cap = (size_t)(std::getenv("DS41_MOE_OUT_MB") ? std::atoi(std::getenv("DS41_MOE_OUT_MB")) : 512) << 20;
  int n = 1;
  while (pair_bytes(R, topk, E) * P * H / n > cap && n < 4) n *= 2;
  return n;
}
// Only requested by the ARN consumer. The base workspace and all earlier
// offsets stay unchanged. A zero return selects ordinary BF16 storage.
int ds41_moe_mx_packet_header(int R) {
  if (R < 4096 || R > 32768) return 0;
  return (R * 6 << 2) | (folded_packet(R) ? ds41_pair12::kFolded : 0);
}
size_t ds41_moe_mx_packet_extra(int R, int I, int topk, int E, int resident) {
  static const bool enabled = std::getenv("DS41_MOE_PACK12") && std::getenv("DS41_MOE_PACK12")[0] == '1';
  if (!enabled || (resident && !g_s2) || R < 4096 || R > 32768 || topk != 6 || E != EMAX) return 0;
  if (!paired_v2(R, I, topk, gr_of(R, topk, E), pair_b16(R, topk, E), col_passes(R, topk, E))) return 0;
  return ds41_pair12::extra((size_t)R * topk * H);
}
void ds41_moe_mx_set_s2(int on) { g_s2 = on; }
int ds41_moe_mx_get_s2() { return g_s2; }
size_t ds41_moe_mx_ws_bytes(int R, int I, int topk, int E) {
  const size_t P = (size_t)R * topk;
  const size_t out_b = pair_bytes(R, topk, E) * P * H / col_passes(R, topk, E);
  return al(16) + al(sizeof(Item) * gmax_of(R, topk, E)) + 2 * al(4 * P) + al(P * I) + al(P * I / 32) + al(out_b);
}
int ds41_d2h(void* dst, const void* src, size_t n, cudaStream_t st) {
  return (int)cudaMemcpyAsync(dst, src, n, cudaMemcpyDeviceToHost, st);
}
int ds41_test_expert_pages(const int* slots, void* out, int n, size_t bytes, cudaStream_t st) {
  if (n <= 0 || n > 384 || (bytes & 15)) return 1;
  test_expert_pages<<<dim3(128, (unsigned)n), 256, 0, st>>>(slots, (uint4*)out, bytes / 16);
  return (int)cudaGetLastError();
}

int ds41_scatter_expert_slots(const void* descs, int n, void* w1, void* s1, void* w3, void* s3, void* w2, void* s2,
                              size_t bw, size_t bs, cudaStream_t st) {
  if (n <= 0) return 0;
  if ((bw & 15) || (bs & 15)) return 1;
  const size_t bw16 = bw >> 4, bs16 = bs >> 4;
  const unsigned gx = n == 1 ? 128u : (n <= 4 ? 64u : 32u);
  scatter_expert_slots_kernel<<<dim3(gx, (unsigned)n), 256, 0, st>>>(
      (const ExpertCopyDesc*)descs, n, (uint4*)w1, (uint4*)s1, (uint4*)w3, (uint4*)s3, (uint4*)w2, (uint4*)s2, bw16, bs16);
  return (int)cudaGetLastError();
}
int ds41_mx_pack_natural(const void* src, void* dst, int words, int striped, cudaStream_t st) {
  if (striped && (striped != 1 || words % (16 * 40 * 128))) return 1;
  if (words < 1 || words % 32 != 0 || !src || !dst || src == dst) return 1;
  auto pack = striped ? pack_natural_up<true> : pack_natural_up<false>;
  pack<<<(words - 1) / 256 + 1, 256, 0, st>>>(
      static_cast<const uint32_t*>(src), static_cast<uint32_t*>(dst), words);
  return (int)cudaGetLastError();
}
int ds41_mx_s1_pack6(const unsigned* src, unsigned* dst, int rows, int cap, unsigned* stats, cudaStream_t st) {
  if (!src || !dst || !stats || rows < 1 || rows > 384*H || rows % H || cap < 0 || cap > rows) return 1;
  const int blocks = (rows + 255) / 256;
  s1_encode6<<<blocks,256,0,st>>>(src, dst, rows, cap, stats);
  auto rc = cudaGetLastError();
  if (rc != cudaSuccess) return int(rc);
  s1_check6<<<blocks,256,0,st>>>(src, s1_view6(dst, rows), rows, cap, stats);
  return int(cudaGetLastError());
}

int ds41_mx_s1_test9(const void* src, void* dst, int rows, cudaStream_t st) {
  if (!src || !dst || rows < 1 || rows > 384*H || rows % H) return 1;
  s1_test9<<<(rows+255)/256,256,0,st>>>(scale_v(src, true, rows/8, 9), scale_v(dst, true, rows/8, 9), rows);
  return int(cudaGetLastError());
}

int ds41_scatter_expert_slots_s2(const void* descs, int n,
                                 void* w1, void* d1, void* c1,
                                 void* w3, void* d3, void* c3,
                                 void* w2, void* d2, void* c2,
                                 size_t bw, size_t d1_b, size_t c1_b, size_t d2_b, size_t c2_b, int layout, cudaStream_t st) {
  if (n <= 0) return 0;
  if ((bw & 15) || (d1_b & 15) || (c1_b & 15) || (d2_b & 15) || (c2_b & 15)) return 1;
  // Each normal 1214 S2 projection has exactly 720 pages. Cover each
  // page with one CTA to avoid another pass and long per-thread tails.
  static const bool direct = std::getenv("DS41_EXPERT_SCATTER_GRID") &&
                             std::getenv("DS41_EXPERT_SCATTER_GRID")[0] == '1';
  const unsigned gx = direct && bw == 720 * 4096 ? 720u : (n == 1 ? 128u : (n <= 4 ? 64u : 32u));
  const bool compact = (layout & kDownS1) != 0;
  layout &= ~kDownS1;
  if (compact && (!layout || d1_b != 2304 || c1_b != 46080 || d2_b != 10240 || c2_b != 46080)) return 1;
  if (layout && (bw != 720 * 4096 || (layout != 16 && layout != (16 | 64)))) return 1;
  auto kernel = (layout & 64) ? scatter_expert_slots_s2_kernel<true, true>
              : layout ? scatter_expert_slots_s2_kernel<true> : scatter_expert_slots_s2_kernel<false>;
  if (compact) kernel = (layout & 64) ? scatter_expert_slots_s2_kernel<true, true, true>
                                      : scatter_expert_slots_s2_kernel<true, false, true>;
  kernel<<<dim3(gx, (unsigned)n), 256, 0, st>>>(
      (const ExpertCopyDesc*)descs, n,
      (uint4*)w1, (uint4*)d1, (uint4*)c1,
      (uint4*)w3, (uint4*)d3, (uint4*)c3,
      (uint4*)w2, (uint4*)d2, (uint4*)c2,
      bw >> 4, d1_b >> 4, c1_b >> 4, d2_b >> 4, c2_b >> 4);
  return (int)cudaGetLastError();
}
// Lossless 2-bit S2 scale variant of ds41_moe_mx_slot: desc/code live in the per-slot GPU pool [S, ...],
// while the tiny global raw fallback tables (r1/r3/r2, ~1-2 MiB for all 15360 experts) stay permanently resident.
int ds41_moe_mx_fill_capable(int r) {
  static const bool shape = [] {
    auto one = [](const char* name) {
      const char* v = std::getenv(name);
      return v && v[0] == '1' && !v[1];
    };
    const char* pipe = std::getenv("DS41_DOWN_PIPE");
    return one("DS41_MX_X8") && one("DS41_MX_X8_SELECT") && !(pipe && pipe[0] == '1');
  }();
  return shape && r >= 1 && r <= 32 && gr_of(r, 6, 384) == 16 && col_passes(r, 6, 384) == 1;
}

int ds41_moe_mx_slot_s2_front(const void* xq, const void* xs, int R, const int64_t* idx, const float* rw,
                        const void* w1, const void* d1, const void* c1, const void* r1,
                        const void* w3, const void* d3, const void* c3, const void* r3,
                        const void* w2, const void* d2, const void* c2, const void* r2,
                        const int32_t* slot_of_e, int I, const float* add, float* y, void* ws,
                        int topk, int E, int skip_combine, cudaStream_t st, FrontRequest* front) {
  if (R < 1 || I % 128 != 0 || E > EMAX || topk < 1) return 1;
  const int P = R * topk, GR = gr_of(R, topk, E), Gm = gmax_of(R, topk, E);
  const int np = col_passes(R, topk, E), hn = H / np;
  const bool install = (skip_combine & 128) != 0;
  const bool upper = (skip_combine & 256) != 0;
  const bool lower = (skip_combine & 512) != 0;
  if ((upper || lower) && (!install || (upper && lower))) return 1;
  skip_combine &= ~(256 | 512);
  const bool waves = (skip_combine & 32) != 0;
  skip_combine &= ~(128 | 32);
  const bool natural = (skip_combine & 16) != 0;
  const bool striped = (skip_combine & 64) != 0;
  const bool compact = (skip_combine & kDownS1) != 0;
  skip_combine &= ~(16 | 64 | kDownS1);
  if (compact && (!natural || I != 1152)) return 1;
  if (natural && (E < 1 || E > 384 || topk != 6 || (I != 768 && I != 1152))) return 1;
  const bool packet = (skip_combine & 4) != 0;
  const bool planned = (skip_combine & 8) != 0;
  skip_combine &= ~12;
  if (planned && (!slot_of_e || !skip_combine)) return 1;
  if (skip_combine < 0 || skip_combine > 3 || (packet && !skip_combine)) return 1;
  if (skip_combine && np > 1) return 1;
  if (front && (!front->valid(R, E, topk, GR, Gm, packet) || install || waves || (skip_combine != 1 && !planned))) return 1;
  const auto lists = front ? front->lists() : DownLists{};
  char* p = (char*)ws;
  int* G = (int*)p; p += al(16);
  Item* items = (Item*)p; p += al(sizeof(Item) * Gm);
  int* pairmap = (int*)p; p += al(4 * (size_t)P);
  int* prow = (int*)p; p += al(4 * (size_t)P);
  uint8_t* hq = (uint8_t*)p; p += al((size_t)P * I);
  uint8_t* hs = (uint8_t*)p; p += al((size_t)P * I / 32);
  float* out = (float*)p;
  if (install && (!waves || !natural || I != 1152 || skip_combine != 2 ||
                  !ds41_moe_mx_fill_capable(R))) return 1;
  if (waves) {
    if (!slot_of_e || E != 384 || topk != 6 || (R > 32 && R != 128) || planned || packet ||
        (I != 1152 && I != 768) || (skip_combine != 1 && skip_combine != 2)) return 1;
    if (!lower) {
      auto* bounds = (int2*)((char*)ws + ds41_moe_mx_ws_bytes(R,I,topk,E));
      auto wave = install ? window_groups<false,512,true> :
                  skip_combine == 2 ? window_groups<false,512> :
                  (R == 128 ? window_groups<true,1024> : window_groups<true,512>);
      const int nt = skip_combine == 1 && R == 128 ? 1024 : 512;
      auto rc = pdl_launch(wave, dim3(1), dim3(nt), 0, st, idx, slot_of_e, P, GR, G, items, pairmap, prow, bounds);
      if (rc != cudaSuccess) return int(rc);
    }
  } else {
    group_routes(idx, P, GR, E, Gm, I, topk, G, items, pairmap, prow, slot_of_e, hq, skip_combine, planned, st, lists);
  }
  const uint8_t *X = (const uint8_t*)xq, *XS = (const uint8_t*)xs;
  const ScaleV S1{ (const uint8_t*)r1, (const uint8_t*)c1, (const uint4*)d1 };
  const ScaleV S3{ (const uint8_t*)r3, (const uint8_t*)c3, (const uint4*)d3 };
  const ScaleV S2{ (const uint8_t*)r2, (const uint8_t*)c2, (const uint4*)d2 };
  if (install) {
    // A prefix start and resume are consecutive consumers of an
    // unchanged workspace on one stream. Only the latter accesses W2.
    if (!lower) {
      auto up = striped ? natural_up8<true,true,true> : natural_up8<true,false,true>;
      auto rc = pdl_launch(up, dim3(I / 32, Gm), dim3(256), 0, st, X, XS, (const uint8_t*)w1,
                           S1, (const uint8_t*)w3, S3, I, rw, G, items, prow, hq, hs);
      if (rc != cudaSuccess) return int(rc);
      if (upper) return int(cudaGetLastError());
    }
    const auto rc = pdl_launch((compact ? down_mx<1,true,true,9> : down_mx<1,true,true>), dim3(H / 128, Gm), dim3(128), 0, st,
                    hq, hs, (const uint8_t*)w2, S2, I, G, items, out);
    return rc == cudaSuccess ? int(cudaGetLastError()) : int(rc);
  }
  const int lrc = (compact ? moe_launch<true,9> : moe_launch<true>)(X, XS, R, rw, (const uint8_t*)w1, S1, (const uint8_t*)w3, S3, (const uint8_t*)w2, S2, I,
                                   add, y, topk, GR, Gm, np, hn, G, items, pairmap, prow, hq, hs, out, pair_b16(R, topk, E), packet, natural, striped, st,
                                   front, planned ? (skip_combine == 1 ? FrontStage::Hot : FrontStage::Bind) : FrontStage::Single);
  if (lrc) return lrc;
  if (skip_combine || np > 1) return (int)cudaGetLastError();
  const long long n4 = (long long)R * (H / 4);
  if (pair_b16(R, topk, E)) pdl_launch(combine_kernel<__nv_bfloat16>, dim3((unsigned)((n4 + 255) / 256)), dim3(256), 0, st, (const __nv_bfloat16*)(const void*)out, (const int*)pairmap, add, y, R, topk, 0, H);
  else pdl_launch(combine_kernel<float>, dim3((unsigned)((n4 + 255) / 256)), dim3(256), 0, st, (const float*)out, (const int*)pairmap, add, y, R, topk, 0, H);
  return (int)cudaGetLastError();
}
int ds41_moe_mx_slot_s2(const void* xq, const void* xs, int R, const int64_t* idx, const float* rw,
                        const void* w1, const void* d1, const void* c1, const void* r1,
                        const void* w3, const void* d3, const void* c3, const void* r3,
                        const void* w2, const void* d2, const void* c2, const void* r2,
                        const int32_t* slot_of_e, int I, const float* add, float* y, void* ws,
                        int topk, int E, int skip_combine, cudaStream_t st) {
  return ds41_moe_mx_slot_s2_front(xq, xs, R, idx, rw, w1, d1, c1, r1, w3, d3, c3, r3, w2, d2, c2, r2,
                        slot_of_e, I, add, y, ws, topk, E, skip_combine, st, nullptr);
}
// xq [R, H] E4M3 bytes + xs [R, H/32] UE8M0 (act_quant of x), idx / rw [R, topk], weights in the mx tile layout,
// slot_of_e: optional int32[E] indirection table into a global expert cache pool (nullptr = direct 0..E-1, uses g_s2;
// non-null = raw E8M0 scales in the cache pool), add [R, H] FP32 or null; y [R, H] FP32.
// skip_combine: everything but the final combine (ds41_moe_mx_combine runs it later, e.g. after the shared expert ran
// on a parallel stream)
int ds41_moe_mx_slot_front(const void* xq, const void* xs, int R, const int64_t* idx, const float* rw, const void* w1, const void* s1, const void* w3,
                     const void* s3, const void* w2, const void* s2, const int32_t* slot_of_e, int I, const float* add, float* y, void* ws,
                     int topk, int E, int skip_combine, cudaStream_t st, FrontRequest* front) {
  if (R < 1 || I % 128 != 0 || E > EMAX || topk < 1) return 1;
  const int P = R * topk, GR = gr_of(R, topk, E), Gm = gmax_of(R, topk, E);
  const int np = col_passes(R, topk, E), hn = H / np;   // (column passes combine as they go)
  const bool natural = (skip_combine & 16) != 0;
  const bool striped = (skip_combine & 64) != 0;
  const bool compact = (skip_combine & kDownS1) != 0;
  skip_combine &= ~(16 | 64 | kDownS1);
  if (compact && (!natural || I != 768)) return 1;
  if (natural && (E < 1 || E > 384 || topk != 6 || (I != 768 && I != 1152) || !g_s2 || slot_of_e)) return 1;
  const bool packet = (skip_combine & 4) != 0;
  skip_combine &= ~4;
  if (skip_combine < 0 || skip_combine > 3 || (packet && !skip_combine)) return 1;
  if (skip_combine && np > 1) return 1;
  if (front && (!front->valid(R, E, topk, GR, Gm, packet) || skip_combine != 1 || slot_of_e)) return 1;
  const auto lists = front ? front->lists() : DownLists{};
  char* p = (char*)ws;
  int* G = (int*)p; p += al(16);
  Item* items = (Item*)p; p += al(sizeof(Item) * Gm);
  int* pairmap = (int*)p; p += al(4 * (size_t)P);
  int* prow = (int*)p; p += al(4 * (size_t)P);
  uint8_t* hq = (uint8_t*)p; p += al((size_t)P * I);
  uint8_t* hs = (uint8_t*)p; p += al((size_t)P * I / 32);
  float* out = (float*)p;
  group_routes(idx, P, GR, E, Gm, I, topk, G, items, pairmap, prow, slot_of_e, hq, skip_combine, false, st, lists);
  const uint8_t *X = (const uint8_t*)xq, *XS = (const uint8_t*)xs;
  const bool use_s2 = g_s2 && (slot_of_e == nullptr);
  const ScaleV S1 = scale_v(s1, use_s2, (long long)E * I / 8, H / 128), S3 = scale_v(s3, use_s2, (long long)E * I / 8, H / 128);
  const ScaleV S2 = compact ? s1_view6(s2, E * H) : scale_v(s2, use_s2, (long long)E * H / 8, I / 128);
  const int lrc = (compact ? moe_launch<true,6> : use_s2 ? moe_launch<true> : moe_launch<false>)(X, XS, R, rw, (const uint8_t*)w1, S1, (const uint8_t*)w3, S3, (const uint8_t*)w2, S2, I,
                                                             add, y, topk, GR, Gm, np, hn, G, items, pairmap, prow, hq, hs, out, pair_b16(R, topk, E), packet, natural, striped, st,
                                   front, FrontStage::Single);
  if (lrc) return lrc;
  if (skip_combine || np > 1) return (int)cudaGetLastError();
  const long long n4 = (long long)R * (H / 4);
  if (pair_b16(R, topk, E)) pdl_launch(combine_kernel<__nv_bfloat16>, dim3((unsigned)((n4 + 255) / 256)), dim3(256), 0, st, (const __nv_bfloat16*)(const void*)out, (const int*)pairmap, add, y, R, topk, 0, H);
  else pdl_launch(combine_kernel<float>, dim3((unsigned)((n4 + 255) / 256)), dim3(256), 0, st, (const float*)out, (const int*)pairmap, add, y, R, topk, 0, H);
  return (int)cudaGetLastError();
}
int ds41_moe_mx_slot(const void* xq, const void* xs, int R, const int64_t* idx, const float* rw, const void* w1, const void* s1, const void* w3,
                     const void* s3, const void* w2, const void* s2, const int32_t* slot_of_e, int I, const float* add, float* y, void* ws,
                     int topk, int E, int skip_combine, cudaStream_t st) {
  return ds41_moe_mx_slot_front(xq, xs, R, idx, rw, w1, s1, w3, s3, w2, s2,
                        slot_of_e, I, add, y, ws, topk, E, skip_combine, st, nullptr);
}
int ds41_moe_mx_ex(const void* xq, const void* xs, int R, const int64_t* idx, const float* rw, const void* w1, const void* s1, const void* w3,
                   const void* s3, const void* w2, const void* s2, int I, const float* add, float* y, void* ws, int topk, int E, int skip_combine,
                   cudaStream_t st) {
  return ds41_moe_mx_slot(xq, xs, R, idx, rw, w1, s1, w3, s3, w2, s2, nullptr, I, add, y, ws, topk, E, skip_combine, st);
}
int ds41_moe_mx(const void* xq, const void* xs, int R, const int64_t* idx, const float* rw, const void* w1, const void* s1, const void* w3,
                const void* s3, const void* w2, const void* s2, int I, const float* add, float* y, void* ws, int topk, int E, cudaStream_t st) {
  return ds41_moe_mx_ex(xq, xs, R, idx, rw, w1, s1, w3, s3, w2, s2, I, add, y, ws, topk, E, 0, st);
}
// the combine of a ds41_moe_mx_ex(skip_combine) call with the same R, I, topk, E and workspace
// rows [r0, r0 + nr) of ds41_moe_mx_combine (add / y: the whole [R, H]; each row's sum is its own, so the rows in
// parts are bitwise the whole call: a part's reduce-scatter can start while the next part combines)
int ds41_moe_mx_combine_rows(void* ws, int R, int I, int topk, int E, const float* add, float* y, int r0, int nr, cudaStream_t st) {
  if (r0 < 0 || nr < 1 || r0 + nr > R) return 1;
  const int P = R * topk, Gm = gmax_of(R, topk, E);
  char* p = (char*)ws;
  p += al(16);
  p += al(sizeof(Item) * Gm);
  int* pairmap = (int*)p; p += al(4 * (size_t)P);
  p += al(4 * (size_t)P);
  p += al((size_t)P * I);
  p += al((size_t)P * I / 32);
  float* out = (float*)p;
  const long long n4 = (long long)nr * (H / 4);
  if (pair_b16(R, topk, E)) pdl_launch(combine_kernel<__nv_bfloat16>, dim3((unsigned)((n4 + 255) / 256)), dim3(256), 0, st, (const __nv_bfloat16*)(const void*)out, (const int*)pairmap + (long long)r0 * topk,
             add ? add + (long long)r0 * H : nullptr, y + (long long)r0 * H, nr, topk, 0, H);
  else pdl_launch(combine_kernel<float>, dim3((unsigned)((n4 + 255) / 256)), dim3(256), 0, st, (const float*)out, (const int*)pairmap + (long long)r0 * topk,
             add ? add + (long long)r0 * H : nullptr, y + (long long)r0 * H, nr, topk, 0, H);
  return (int)cudaGetLastError();
}
// whether a call's down outputs are BF16 (DS41_MOE_PAIR_BF16), else FP32
void ds41_moe_gr16_max(int v) { g_gr16_max = v; }
int ds41_moe_mx_pair_b16(int R, int topk, int E) { return pair_b16(R, topk, E) ? 1 : 0; }
// the down outputs out [P, H] FP32 (ds41_moe_mx_pair_b16: BF16) and pairmap [P] in a call's workspace (a combine done
// elsewhere: the reduce-scatter)
int ds41_moe_mx_ws_ptrs(void* ws, int R, int I, int topk, int E, float** out, int** pairmap) {
  const int P = R * topk, Gm = gmax_of(R, topk, E);
  char* p = (char*)ws;
  p += al(16);
  p += al(sizeof(Item) * Gm);
  *pairmap = (int*)p; p += al(4 * (size_t)P);
  p += al(4 * (size_t)P);
  p += al((size_t)P * I);
  p += al((size_t)P * I / 32);
  *out = (float*)p;
  return 0;
}
// column passes of a call (> 1: down and combine interleave inside ds41_moe_mx_ex; no skip_combine)
int ds41_moe_mx_col_passes(int R, int topk, int E) { return col_passes(R, topk, E); }
int ds41_moe_mx_combine(void* ws, int R, int I, int topk, int E, const float* add, float* y, cudaStream_t st) {
  const int P = R * topk, Gm = gmax_of(R, topk, E);
  char* p = (char*)ws;
  p += al(16);
  p += al(sizeof(Item) * Gm);
  int* pairmap = (int*)p; p += al(4 * (size_t)P);
  p += al(4 * (size_t)P);
  p += al((size_t)P * I);
  p += al((size_t)P * I / 32);
  float* out = (float*)p;
  const long long n4 = (long long)R * (H / 4);
  if (pair_b16(R, topk, E)) pdl_launch(combine_kernel<__nv_bfloat16>, dim3((unsigned)((n4 + 255) / 256)), dim3(256), 0, st, (const __nv_bfloat16*)(const void*)out, (const int*)pairmap, add, y, R, topk, 0, H);
  else pdl_launch(combine_kernel<float>, dim3((unsigned)((n4 + 255) / 256)), dim3(256), 0, st, (const float*)out, (const int*)pairmap, add, y, R, topk, 0, H);
  return (int)cudaGetLastError();
}
int ds41_moe_mx_combine_b16(void* ws, int R, int I, int topk, int E, const float* add, void* y_b16, cudaStream_t st) {
  const int P = R * topk, Gm = gmax_of(R, topk, E);
  char* p = (char*)ws;
  p += al(16);
  p += al(sizeof(Item) * Gm);
  int* pairmap = (int*)p; p += al(4 * (size_t)P);
  p += al(4 * (size_t)P);
  p += al((size_t)P * I);
  p += al((size_t)P * I / 32);
  float* out = (float*)p;
  const long long n4 = (long long)R * (H / 4);
  if (pair_b16(R, topk, E)) pdl_launch(combine_kernel_b16<__nv_bfloat16>, dim3((unsigned)((n4 + 255) / 256)), dim3(256), 0, st, (const __nv_bfloat16*)(const void*)out, (const int*)pairmap, add, (__nv_bfloat16*)y_b16, R, topk, 0, H);
  else pdl_launch(combine_kernel_b16<float>, dim3((unsigned)((n4 + 255) / 256)), dim3(256), 0, st, (const float*)out, (const int*)pairmap, add, (__nv_bfloat16*)y_b16, R, topk, 0, H);
  return (int)cudaGetLastError();
}
}

#include "ds41_c7.cuh"

namespace {
template<int MT, int NT>
__device__ __forceinline__ void c7_replay_store(void* y, const float (&acc)[MT][NT][4],
                                               int n0, int m0, int m, int n, bool b16) {
  const int lane = threadIdx.x & 31, g = lane >> 2, q = lane & 3;
#pragma unroll
  for (int t = 0; t < MT; ++t) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int r = m0 + t * 16 + 8 * h + g;
#pragma unroll
      for (int i = 0; i < NT; ++i) {
        const int c = n0 + i * 8 + 2 * q;
        if (r < m && c < n) {
          const float a = acc[t][i][h*2], b = acc[t][i][h*2+1];
          const int at = r * n + c;
          if (b16) *(__nv_bfloat162*)((__nv_bfloat16*)y + at) = __floats2bfloat162_rn(a,b);
          else *(float2*)((float*)y + at) = make_float2(a,b);
        }
      }
    }
  }
}

// Replay has only 65..128 rows, so a 128x16 warp tile over the entire
// window reads each weight once. Keep the original 32-term MX sequence
// and never split K. The short format can interleave 128- and 192-column
// tiles. The two scale bytes in a 64-column segment select its two MMAs.
template<int W, bool N4 = false>
__global__ __launch_bounds__(W*32) void c7_replay_short(
    const uint8_t* __restrict__ aq, const uint8_t* __restrict__ as,
    const uint8_t* __restrict__ data, const unsigned* __restrict__ spill, const uint8_t* __restrict__ ws,
    void* __restrict__ y, int m, int n, int k, bool b16) {
  pdl_entry();
  constexpr int MT=8, NT=2;
  constexpr int BM=MT*16, BN=W*8*NT;
  const int lane=threadIdx.x&31, warp=threadIdx.x>>5, q=lane&3, g=lane>>2;
  const int m0=blockIdx.x*BM, n0=blockIdx.y*BN+warp*NT*8;
  const int nk=k==768?4:8, ns=k/64;
  auto start=[=](int s){return s*ns/(k==768?4:8);};
  auto extra=[=](int s){return start(s+1)-start(s)==3;};
  auto decode=[&](int s,unsigned (&w)[NT][8],uint4 (&tail)[NT]) {
    if (s>=nk) return;
#pragma unroll
    for(int t=0;t<NT;t++) {
      const int id=(n0/8+t)*nk+s;
      if(n0+8*t<n) tail[t]=c7_read<true,N4>(data+((n0/8+t)*ns+start(s))*448,lane,spill,id,w[t],extra(s));
    }
  };
  float acc[MT][NT][4]={};
  unsigned wb[NT][8]={}; uint4 tail[NT]={};
  decode(0,wb,tail);
  for(int s=0;s<nk;s++) {
#pragma unroll
    for(int seg=0;seg<3;seg++) {
      if(seg==2&&!extra(s))break;
      int ix=start(s)+seg;
      uint32_t sb=n0<n?(unsigned)__ldg((const uint16_t*)ws+(n0>>5)*ns+ix):0;
      uint32_t sa[MT];
#pragma unroll
      for(int t=0;t<MT;t++){
        int r=m0+t*16+g+8*(q&1);
        sa[t]=__ldg((const uint16_t*)as+(r<m?r:0)*ns+ix);
      }
#pragma unroll
      for(int p=0;p<2;p++) {
        const int b=seg*2+p;
#pragma unroll
        for(int t=0;t<MT;t++) {
          uint32_t a[4];
#pragma unroll
          for(int hh=0;hh<2;hh++) {
            int r=t*16+g+8*hh;
            int x=m0+r<m?m0+r:0;
            const uint8_t* src=aq+x*k+start(s)*64+b*32+q*8;
            a_split(*(const uint2*)src,a[hh],a[hh+2]);
          }
#pragma unroll
          for(int i=0;i<NT;i++) {
            const uint32_t u=b<4?wb[i][2*(b&3)]:(p?tail[i].z:tail[i].x);
            const uint32_t v=b<4?wb[i][2*(b&3)+1]:(p?tail[i].w:tail[i].y);
            mma_e4_bid(acc[t][i],a[0],a[1],a[2],a[3],u,v,
                       sa[t],(uint16_t)p,sb,(uint16_t)p);
          }
        }
      }
    }
    decode(s+1,wb,tail);
  }
  c7_replay_store(y, acc, n0, m0, m, n, b16);
}

// The short layout interleaves 128 and 192 columns. Both are multiples
// of 64, so stream the activations in 64-column stages independently of
// the variable-length weight tiles. All eight warps share each A stage.
// No K split. Use the same joint permutation as c7_replay_wide.
template<bool N4>
__global__ __launch_bounds__(256) void c7_replay_staged(
    const uint8_t* __restrict__ aq, const uint8_t* __restrict__ as,
    const uint8_t* __restrict__ data, const unsigned* __restrict__ spill,
    const uint8_t* __restrict__ ws, void* __restrict__ y, int m, int n, int k, bool b16) {
  pdl_entry();
  constexpr int MT = 8, BM = MT * 16;
  const int lane = threadIdx.x & 31, q = lane & 3, g = lane >> 2;
  const int n0 = blockIdx.y * 64 + (threadIdx.x >> 5) * 8;
  const int nk = k == 768 ? 4 : 8, ns = k / 64;
  // Explicit forms of floor(s * ns / nk) and width == 3 for the
  // three supported K values. The extension header stays per tile.
  auto start = [=](int s) { return 2*s + (k == 768 ? s : k == 1152 ? (s >> 2) : (s >> 1)); };
  auto extra = [=](int s) {
    const int mask = k == 1152 ? 3 : 1;
    return k == 768 || (s & mask) == mask;
  };
  extern __shared__ __align__(16) uint8_t staged_a[];
  auto at = [](int r, int c) { return r * 64 + (c ^ ((r & 3) << 4)); };
  auto stage = [&](int ix) {
    if (ix < ns) {
      auto* sm = staged_a + (ix & 1) * BM * 64;
#pragma unroll
      for (int i = threadIdx.x; i < BM * 4; i += 256) {
        const int r = i >> 2, c = (i & 3) << 4;
        cp16(sm + at(r,c), aq + (r < m ? r : 0) * k + ix * 64 + c, r < m);
      }
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  };
  stage(0);
  float acc[MT][1][4] = {};
  unsigned w[8] = {};
  uint4 tail = {};
  auto decode = [&](int s) {
    if (s >= nk || n0 >= n) return;
    const int id = (n0 / 8) * nk + s;
    const auto* src = data + ((n0 / 8) * ns + start(s)) * 448;
    if (extra(s)) tail = c7_read<true,N4>(src, lane, spill, id, w, true);
    else c7_read<false,N4>(src, lane, spill, id, w, false);
  };
  decode(0);
  for (int s = 0; s < nk; ++s) {
#pragma unroll
    for (int seg = 0; seg < 3; ++seg) {
      if (seg == 2 && !extra(s)) break;
      const int ix = start(s) + seg;
      const unsigned sb = n0 < n ? __ldg((const uint16_t*)ws + (n0 >> 5) * ns + ix) : 0;
      unsigned sa[MT];
#pragma unroll
      for (int t = 0; t < MT; ++t) {
        const int r = t * 16 + g + 8 * (q & 1);
        sa[t] = __ldg((const uint16_t*)as + (r < m ? r : 0) * ns + ix);
      }
      // All warps finished using ix-1 before it is reused for ix+1.
      asm volatile("cp.async.wait_group 0;\n" ::: "memory");
      __syncthreads();
      stage(ix + 1);
      const auto* sm = staged_a + (ix & 1) * BM * 64;
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        const int b = seg * 2 + p;
        const unsigned e = b < 4 ? w[2*(b & 3)] : (p ? tail.z : tail.x);
        const unsigned o = b < 4 ? w[2*(b & 3)+1] : (p ? tail.w : tail.y);
        const int from = (q >> 1) | ((q & 1) << 1);
        const unsigned lo = __byte_perm(e, o, (q & 2) ? 0x7362 : 0x5140);
        const unsigned hi = __byte_perm(e, o, (q & 2) ? 0x5140 : 0x7362);
        const unsigned l = __shfl_sync(0xffffffffu, lo, from, 4);
        const unsigned u = __shfl_sync(0xffffffffu, hi, from ^ 2, 4);
        const unsigned we = (q & 1) ? u : l, wo = (q & 1) ? l : u;
#pragma unroll
        for (int t = 0; t < MT; ++t) {
          unsigned a[4];
          const int r = t * 16 + (lane & 15);
          ldsm_x4(a[0], a[1], a[2], a[3], sm + at(r, 32*p + (lane & 16)));
          mma_e4_bid(acc[t][0], a[0], a[1], a[2], a[3], we, wo, sa[t], p, sb, p);
        }
      }
    }
    decode(s + 1);
  }
  asm volatile("cp.async.wait_group 0;\n" ::: "memory");
  c7_replay_store(y, acc, n0, 0, m, n, b16);
}

// One warp owns eight output columns. Each input stage is shared by W
// warps. Use the same swizzle and ldmatrix fragments as fp8_gemm_mx4.
template<int MT, int W, int NS, bool N4 = false, bool Interleave = false, bool Stream = false>
__global__ __launch_bounds__(32 * W) void c7_replay_wide(
    const uint8_t* __restrict__ aq, const uint8_t* __restrict__ as,
    const uint8_t* __restrict__ data, const unsigned* __restrict__ spill,
    const uint8_t* __restrict__ ws, void* __restrict__ y, int m, int n, int k, bool b16) {
  pdl_entry();
  constexpr int BM = MT * 16;
  static_assert(NS >= 2 && NS * BM * 128 <= 48 * 1024);
  const int lane = threadIdx.x & 31, g = lane >> 2, q = lane & 3;
  const int m0 = blockIdx.x * BM, n0 = (blockIdx.y * W + (threadIdx.x >> 5)) * 8;
  const int nk = k / 128;
  extern __shared__ __align__(16) uint8_t c7_sa[];
  auto at = [](int r, int c) { return r * 128 + (c ^ ((r & 7) << 4)); };
  auto stage = [&](int s) {
    if (s < nk) {
      auto* p = c7_sa + (s % NS) * BM * 128;
#pragma unroll
      for (int i = threadIdx.x; i < BM * 8; i += 32 * W) {
        const int r = i >> 3, c = (i & 7) << 4;
        const bool valid = m0 + r < m;
        cp16(p + at(r,c), aq + (valid ? m0 + r : 0) * k + s * 128 + c, valid);
      }
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  };
#pragma unroll
  for (int i = 0; i < NS - 1; ++i) stage(i);
  float acc[MT][1][4] = {};
  unsigned sa[MT], sb = 0, w[8] = {};
  // Prime the loop, then prepare the next weight and scale words
  // independently of the shared-memory wait for the next A tile.
  // Sequential logical tiles map to stride 8 until the end of
  // the current K slice. Avoid a runtime division in this loop.
  int physical = 0;
  auto read_b = [&](int s) {
    if (s >= nk) return;
    if (n0 < n) {
      const int id = (n0 / 8) * nk + s;
      const int at = Interleave ? (n0 / 8) * nk + physical : id;
      if constexpr (Stream) c7_stream_load(data + at * 768, lane, spill, at, w);
      else c7_read<false,N4>(data + at * 896, lane, spill, id, w);
      if constexpr (Interleave) {
        physical += 8;
        if (physical >= nk) physical -= nk - 1;
      }
      sb = __ldg((const unsigned*)ws + (n0 >> 5) * nk + s);
      // A 4-lane group has even and odd words for each of four runs
      // of 8 bytes. Rebuild the consecutive words and exchange them
      // within this group only. Both factors keep their 32-byte scale.
      const int from = (q >> 1) | ((q & 1) << 1);
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        const unsigned e = w[2*t], o = w[2*t+1];
        const unsigned a = __byte_perm(e, o, (q & 2) ? 0x7362 : 0x5140);
        const unsigned b = __byte_perm(e, o, (q & 2) ? 0x5140 : 0x7362);
        const unsigned p = __shfl_sync(0xffffffff, a, from, 4);
        const unsigned u = __shfl_sync(0xffffffff, b, from ^ 2, 4);
        w[2*t] = (q & 1) ? u : p;
        w[2*t+1] = (q & 1) ? p : u;
      }
    }
#pragma unroll
    for (int t = 0; t < MT; ++t) {
      const int r = m0 + 16 * t + g + 8 * (q & 1);
      sa[t] = __ldg((const unsigned*)as + (r < m ? r : 0) * nk + s);
    }
  };
  read_b(0);
  for (int s = 0; s < nk; ++s) {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(NS-2) : "memory");
    __syncthreads();
    stage(s + NS - 1);
    const auto* sm = c7_sa + (s % NS) * BM * 128;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
#pragma unroll
      for (int t = 0; t < MT; ++t) {
        unsigned a[4];
        const int r = t * 16 + (lane & 15);
        ldsm_x4(a[0], a[1], a[2], a[3], sm + at(r, 32*b + (lane & 16)));
        mma_e4_bid(acc[t][0], a[0], a[1], a[2], a[3], w[2*b], w[2*b+1], sa[t], b, sb, b);
      }
    }
    read_b(s + 1);
  }
  asm volatile("cp.async.wait_group 0;\n" ::: "memory");
  c7_replay_store(y, acc, n0, m0, m, n, b16);
}

} // namespace

// Call only from the normal full-K MX dispatch, never from the
// slice-reduced GEMV, the BF16 grouped contraction, or a forced LT plan.
extern "C" int ds41_c7_replay_eligible(int m, int n, int k, int layout) {
  const bool valid = layout == 3 || layout == 4 || (layout == 5 && k >= 2048) ||
                     (layout == 6 && k == 5120);
  if (!valid || m < 65 || m > 128 || n < 1536 || !c7_ok(n,k)) return 0;
  // The narrow shared projection can underfill the grid for a fourth row tile.
  if (k == 5120 && n == 1536 && m > 96) return 0;
  if (k < 2048 && k != 768 && k != 1152 && k != 1280) return 0;
  static const int gemm = std::getenv("DS41_GEMM_V") ? std::atoi(std::getenv("DS41_GEMM_V")) : 4;
  static const bool lt = !(std::getenv("DS41_PF_LT_MX") && std::getenv("DS41_PF_LT_MX")[0] == '0');
  static const int lt_min = std::getenv("DS41_PF_LT_MIN_M") ? std::atoi(std::getenv("DS41_PF_LT_MIN_M")) : 256;
  return gemm == 4 && !g_gemm_version && !(lt && m >= lt_min);
}
extern "C" int ds41_c7_replay(const uint8_t* aq, const uint8_t* as, const uint8_t* data, const unsigned* spill,
                                const uint8_t* ws, void* y, int m, int n, int k, int layout, int b16, cudaStream_t st) {
  if (!ds41_c7_replay_eligible(m,n,k,layout)) return 1;
  auto launch = [&](auto fmt) {
    constexpr bool N4 = decltype(fmt)::value >= 4;
    constexpr bool Interleave = decltype(fmt)::value >= 5;
    constexpr bool Stream = decltype(fmt)::value == 6;
    if (k < 2048) {
      static const bool staged = [] {
        const char* p = std::getenv("DS41_C7_REPLAY_STAGE");
        return p && p[0] == '1' && p[1] == 0;
      }();
      // With the less expensive quad decoder, keep the original small
      // query projection at low row counts on the two wider shards.
      if (staged && (N4 || k == 768 || (k == 1152 ? m > 80 : n == 8192 || m > 104))) {
        static const bool logged = [] {
          std::fprintf(stderr, "[ds41-c7] staged short replay layout=%d\n", N4 ? 4 : 3);
          return true;
        }();
        (void)logged;
        c7_replay_staged<N4><<<dim3(1, (n + 63) / 64), 256, 16384, st>>>(aq, as, data, spill, ws, y, m, n, k, b16);
      } else {
        c7_replay_short<4,N4><<<dim3(1, (n + 63) / 64), 128, 0, st>>>(aq, as, data, spill, ws, y, m, n, k, b16);
      }
    } else if (n >= 4096 && m > 96) {
      c7_replay_wide<8,8,3,N4,Interleave,Stream><<<dim3(1, (n + 63) / 64), 256, 49152, st>>>(aq, as, data, spill, ws, y, m, n, k, b16);
    } else if (n >= 4096) {
      c7_replay_wide<3,4,2,N4,Interleave,Stream><<<dim3(2, (n + 31) / 32), 128, 12288, st>>>(aq, as, data, spill, ws, y, m, n, k, b16);
    } else if (n >= 2048 && m > 96) {
      c7_replay_wide<4,6,2,N4,Interleave,Stream><<<dim3((m + 63) / 64, (n + 47) / 48), 192, 16384, st>>>(aq, as, data, spill, ws, y, m, n, k, b16);
    } else {
      c7_replay_wide<2,4,2,N4,Interleave,Stream><<<dim3((m + 31) / 32, (n + 31) / 32), 128, 8192, st>>>(aq, as, data, spill, ws, y, m, n, k, b16);
    }
  };
  if (layout == 6) launch(std::integral_constant<int, 6>{});
  else if (layout == 5) launch(std::integral_constant<int, 5>{});
  else if (layout == 4) launch(std::integral_constant<int, 4>{});
  else launch(std::integral_constant<int, 3>{});
  return (int)cudaGetLastError();
}

namespace {
// The grouped low-rank projection uses BF16 x BF16 with the existing
// fp8_mm_v2 K order, even when its input happens to be representable in
// E4M3. Reordering it as an MX GEMM would change the accumulation.
__device__ __forceinline__ unsigned c7_to_bf16(uint16_t pair, float scale) {
  const auto h = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)pair, __NV_E4M3);
  const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h));
  auto r = __floats2bfloat162_rn(f.x * scale, f.y * scale);
  return *reinterpret_cast<const unsigned*>(&r);
}

// A block owns 64 rows and W * 8 columns in a single 1024-column group.
// Each warp owns eight output columns. The two A stages are also large
// enough to hold the rounded output once all the input reads complete.
template<int W, bool N4 = false, bool Interleave = false>
__global__ __launch_bounds__(32 * W) void c7_replay_grouped(
    const __nv_bfloat16* __restrict__ x, const uint8_t* __restrict__ data,
    const unsigned* __restrict__ spill, const uint8_t* __restrict__ ws,
    uint8_t* __restrict__ y, uint8_t* __restrict__ ys, int m, int n) {
  pdl_entry();
  static_assert(W == 4 || W == 8);
  constexpr int K = 4096, NK = K / 128, BM = 64, MT = BM / 16;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, q = lane & 3, g = lane >> 2;
  const int r0 = blockIdx.x * BM, c0 = blockIdx.y * (8 * W), n0 = c0 + warp * 8;
  const int xs = (n / 1024) * K;
  x += (c0 / 1024) * K;
  extern __shared__ __align__(16) __nv_bfloat16 c7_ga[];
  auto off = [](int r, int c8) { return r * 64 + (c8 ^ (r & 7)) * 8; };
  auto stage = [&](int s) {
    if (s < 2 * NK) {
      auto* p = c7_ga + (s & 1) * BM * 64;
#pragma unroll
      for (int j = tid; j < BM * 8; j += 32 * W) {
        const int r = j >> 3, c = j & 7;
        const bool live = r0 + r < m;
        cp16(p + off(r,c), x + (live ? r0 + r : 0) * xs + s * 64 + c * 8, live);
      }
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  };
  stage(0);
  float acc[MT][4] = {};
#pragma unroll 1
  for (int s = 0; s < NK; ++s) {
    unsigned w[8];
    const int id = (n0 >> 3) * NK + s;
    constexpr int steps = NK / 8;
    const int at = Interleave ? (n0 >> 3) * NK + (s % steps) * 8 + s / steps : id;
    c7_read<false,N4>(data + 896 * at, lane, spill, id, w);
    const unsigned sb = __ldg((const unsigned*)ws + (n0 >> 5) * NK + s);
    // Redistribute runs of eight: lane q initially owns bytes 8*q..+7
    // from each 32-byte block. It needs 16*q..+15 per 64-byte step.
    const int from = (q >> 1) | ((q & 1) << 1);
#pragma unroll
    for (int u = 0; u < 2; ++u) {
#pragma unroll
      for (int b = 0; b < 2; ++b) {
        const unsigned l = w[4*u+b], h = w[4*u+b+2];
        const unsigned a = __shfl_sync(0xffffffff, (q & 1) ? h : l, from, 4);
        const unsigned z = __shfl_sync(0xffffffff, (q & 1) ? l : h, from ^ 1, 4);
        w[4*u+b] = (q & 2) ? z : a;
        w[4*u+b+2] = (q & 2) ? a : z;
      }
    }
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      asm volatile("cp.async.wait_group 0;\n" ::: "memory");
      __syncthreads();
      stage(2*s + u + 1);
      const auto* sa = c7_ga + u * BM * 64;
      const unsigned e = (sb >> (8 * (2*u + (q >> 1)))) & 255u;
      const float scale = __uint_as_float(e << 23);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int t = u * 4 + (i & 2);
        const unsigned d = __byte_perm(w[t], w[t+1], (i & 1) ? 0x7362 : 0x5140);
        const unsigned b0 = c7_to_bf16(d, scale), b1 = c7_to_bf16(d >> 16, scale);
        const int c8 = 2*q + (i >> 1), sub = (i & 1) * 4;
#pragma unroll
        for (int j = 0; j < MT; ++j) {
          const int r = j * 16 + g;
          const auto a = *(const uint2*)(sa + off(r,c8) + sub);
          const auto b = *(const uint2*)(sa + off(r+8,c8) + sub);
          mma_bf16(acc[j], a.x, b.x, a.y, b.y, b0, b1);
        }
      }
    }
  }
  // Last stage() issues no copies. All A reads must precede this reuse.
  __syncthreads();
  auto* row = (__nv_bfloat162*)c7_ga;
#pragma unroll
  for (int j = 0; j < MT; ++j) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int r = j * 16 + 8 * h + g;
      row[(warp >> 2) * BM * 16 + r * 16 + (warp & 3) * 4 + q] =
          __floats2bfloat162_rn(acc[j][2*h], acc[j][2*h+1]);
    }
  }
  __syncthreads();
  // Each half warp reduces one 32-element group after BF16 rounding.
#pragma unroll
  for (int i = tid; i < BM * (W / 4) * 16; i += W * 32) {
    const int t = i >> 4, r = r0 + t % BM;
    const auto z = row[i];
    const float a = __bfloat162float(__low2bfloat16(z)), b = __bfloat162float(__high2bfloat16(z));
    float amax = fmaxf(fabsf(a), fabsf(b));
#pragma unroll
    for (int step = 1; step < 16; step *= 2)
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, step));
    if (r < m) {
      const unsigned e = aq_scale(amax);
      const int c = c0 + (t / BM) * 32 + 2 * (i & 15);
      *(uint16_t*)(y + r*n + c) = (unsigned)aq_byte(a,e) | ((unsigned)aq_byte(b,e) << 8);
      if (!(i & 15)) ys[r*(n >> 5) + (c >> 5)] = e;
    }
  }
}
} // namespace

extern "C" int ds41_c7_replay_grouped(const void* x, const uint8_t* data, const unsigned* spill,
                                      const uint8_t* ws, uint8_t* y, uint8_t* ys, int m, int n, int k,
                                      int layout, cudaStream_t st) {
  if ((layout != 3 && layout != 4 && (layout != 5 || k < 2048)) || k != 4096 || (n != 2048 && n != 3072 && n != 4096) || m < 65 || m > 128) return 1;
  const auto* in = (const __nv_bfloat16*)x;
  auto launch = [&](auto fmt) {
    constexpr bool N4 = decltype(fmt)::value >= 4;
    constexpr bool Interleave = decltype(fmt)::value == 5;
    if (n == 2048)
      c7_replay_grouped<4,N4,Interleave><<<dim3(2, n/32), 128, 16384, st>>>(in, data, spill, ws, y, ys, m, n);
    else
      c7_replay_grouped<8,N4,Interleave><<<dim3(2, n/64), 256, 16384, st>>>(in, data, spill, ws, y, ys, m, n);
  };
  if (layout == 5) launch(std::integral_constant<int, 5>{});
  else if (layout == 4) launch(std::integral_constant<int, 4>{});
  else launch(std::integral_constant<int, 3>{});
  return (int)cudaGetLastError();
}
