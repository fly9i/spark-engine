// SPDX-License-Identifier: MIT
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
#include <map>
#include <tuple>
#include "ds41_pdl.cuh"
#include "ds41_hc_job.cuh"
#include <cuda_runtime.h>
#include <cstdlib>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cub/block/block_scan.cuh>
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
                                           uint32_t sfa, uint16_t bid_a, uint32_t sfb, uint16_t bid_b) {
  asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
               "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
                 "r"(sfa), "h"(bid_a), "h"((uint16_t)0), "r"(sfb), "h"(bid_b), "h"((uint16_t)0));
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

struct Item { int e, off, n, pad; };

// Append the cold half of a split expert lookup on the same stream.
// G, items, prow, hq and hs can be reused. Hot pairs occupy the beginning
// of out. Place each cold expert's rows at [P - off - c, P - off), where
// off is its exclusive prefix of cold counts. These disjoint ranges cover
// the tail exactly. Keep hot pairmap entries for the original combine.
template<bool Append>
__global__ __launch_bounds__(1024) void group_kernel(const int64_t* __restrict__ idx, int P, int GR, int E, int* __restrict__ G,
                                                    Item* __restrict__ items, int* __restrict__ pairmap, int* __restrict__ prow,
                                                    const int32_t* __restrict__ slot_of_e) {
  pdl_entry();
  __shared__ int cnt[EMAX], fill[EMAX], eoff[EMAX];
  for (int e = threadIdx.x; e < E; e += blockDim.x) { cnt[e] = 0; fill[e] = 0; }
  __syncthreads();
  for (int p = threadIdx.x; p < P; p += blockDim.x) {
    const int e = (int)idx[p];
    if (!slot_of_e || slot_of_e[e] >= 0) atomicAdd(&cnt[e], 1);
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
      for (int j = 0; j < ni; ++j) items[gi + j] = Item{se, off + j * GR, min(GR, c - j * GR), 0};
    }
    if (e == 0) *G = total;
  }
  __syncthreads();
  for (int p = threadIdx.x; p < P; p += blockDim.x) {
    const int e = (int)idx[p];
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
template <int NT, bool Append>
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
    if (!slot_of_e || slot_of_e[e] >= 0) atomicAdd(&cnt[e], 1);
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
      for (int j = 0; j < ni; ++j) items[gi + j] = Item{se, off + j * GR, min(GR, c - j * GR), 0};
    }
  }
  __syncthreads();
  if (tid < P) {
    const int e = (int)idx[tid];
    if (slot_of_e && slot_of_e[e] < 0) {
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
template<bool Append>
inline void launch_group_kernel(const int64_t* idx, int P, int GR, int E, int* G, Item* items, int* pairmap, int* prow, const int32_t* slot_of_e, cudaStream_t st) {
  static const bool sm = !(std::getenv("DS41_GROUP_SMALL") && std::getenv("DS41_GROUP_SMALL")[0] == '0');
  if (sm && P <= 128 && E <= 256) pdl_launch((group_small_kernel<256, Append>), dim3(1), dim3(256), 0, st, idx, P, GR, E, G, items, pairmap, prow, slot_of_e);
  else if (sm && P <= 192 && E <= 512) pdl_launch((group_small_kernel<512, Append>), dim3(1), dim3(512), 0, st, idx, P, GR, E, G, items, pairmap, prow, slot_of_e);
  else pdl_launch(group_kernel<Append>, dim3(1), dim3(1024), 0, st, idx, P, GR, E, G, items, pairmap, prow, slot_of_e);
}

// Batched scatter copy of staged experts (GB10 PageBuf contiguous [w1|s1|w3|s3|w2|s2]) into global GPU cache pool slots.
// Each block copies one chunk of `uint4` (16 B) across all `n` staged experts in one launch.
struct ExpertCopyDesc {
  const uint4* src;
  int32_t slot;
  int32_t pad;
};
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
  const size_t total = 3 * (bw16 + bs16);
  const size_t off_s1 = bw16;
  const size_t off_w3 = off_s1 + bs16;
  const size_t off_s3 = off_w3 + bw16;
  const size_t off_w2 = off_s3 + bs16;
  const size_t off_s2 = off_w2 + bw16;
  uint4* d_w1 = w1 + slot * bw16;
  uint4* d_s1 = s1 + slot * bs16;
  uint4* d_w3 = w3 + slot * bw16;
  uint4* d_s3 = s3 + slot * bs16;
  uint4* d_w2 = w2 + slot * bw16;
  uint4* d_s2 = s2 + slot * bs16;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x) {
    const uint4 v = src[i];
    if (i < off_s1) d_w1[i] = v;
    else if (i < off_w3) d_s1[i - off_s1] = v;
    else if (i < off_s3) d_w3[i - off_w3] = v;
    else if (i < off_w2) d_s3[i - off_s3] = v;
    else if (i < off_s2) d_w2[i - off_w2] = v;
    else d_s2[i - off_s2] = v;
  }
}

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
  const size_t o_d1 = bw16;
  const size_t o_c1 = o_d1 + d1_16;
  const size_t o_w3 = o_c1 + c1_16;
  const size_t o_d3 = o_w3 + bw16;
  const size_t o_c3 = o_d3 + d1_16;
  const size_t o_w2 = o_c3 + c1_16;
  const size_t o_d2 = o_w2 + bw16;
  const size_t o_c2 = o_d2 + d2_16;
  const size_t total = o_c2 + c2_16;
  uint4* pw1 = w1 + slot * bw16;
  uint4* pd1 = d1 + slot * d1_16;
  uint4* pc1 = c1 + slot * c1_16;
  uint4* pw3 = w3 + slot * bw16;
  uint4* pd3 = d3 + slot * d1_16;
  uint4* pc3 = c3 + slot * c1_16;
  uint4* pw2 = w2 + slot * bw16;
  uint4* pd2 = d2 + slot * d2_16;
  uint4* pc2 = c2 + slot * c2_16;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x) {
    const uint4 v = src[i];
    if (i < o_d1) pw1[i] = v;
    else if (i < o_c1) pd1[i - o_d1] = v;
    else if (i < o_w3) pc1[i - o_c1] = v;
    else if (i < o_d3) pw3[i - o_w3] = v;
    else if (i < o_c3) pd3[i - o_d3] = v;
    else if (i < o_w2) pc3[i - o_c3] = v;
    else if (i < o_d2) pw2[i - o_w2] = v;
    else if (i < o_c2) pd2[i - o_d2] = v;
    else pc2[i - o_c2] = v;
  }
}

// gate/up + SwiGLU + act_quant -> h E4M3 [P, I] + scales [P, I/32]. 4 warps, MT m16 tiles; KS = 1: grid (I / 128, Gmax),
// warp = 32 columns over all of K; KS = 4 (decode): grid (I / 32, Gmax), warps split K, warp 0 sums in warp order.
template <int MT, int KS, bool C2>
__global__ __launch_bounds__(KS > 4 ? 32 * KS : 128) void up_mx(const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs, const uint8_t* __restrict__ w1,
    const ScaleV s1, const uint8_t* __restrict__ w3, const ScaleV s3, int I,
    const float* __restrict__ rw, const int* __restrict__ G, const Item* __restrict__ items, const int* __restrict__ prow,
    uint8_t* __restrict__ hq, uint8_t* __restrict__ hs, int topk) {
  pdl_entry();
  if ((int)blockIdx.y >= *G) return;
  const Item it = items[blockIdx.y];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, q = lane & 3;
  const int j0 = KS == 1 ? blockIdx.x * 128 + warp * 32 : blockIdx.x * 32;
  constexpr int ALL = H / 128, STEPS = ALL / KS;
  const int s0 = KS == 1 ? 0 : warp * STEPS;
  const long long tile0 = ((long long)it.e * I + j0) / 8;
  constexpr long long TSTRIDE = (long long)ALL * 512;
  const uint8_t* const w1_b = w1 + (tile0 * ALL + s0) * 512 + (g * 4 + q) * 16;
  const uint8_t* const w3_b = w3 + (tile0 * ALL + s0) * 512 + (g * 4 + q) * 16;
  SSrc sr[8];
  for (int t = 0; t < 8; ++t) {
    sr[t] = s_src<C2>(t < 4 ? s1 : s3, tile0 + (t & 3), ALL, s0, g);
  }
  auto ld_up_w = [&](int t, int step) -> uint4 {
    const uint8_t* base = (t < 4 ? w1_b : w3_b) + (long long)(t & 3) * TSTRIDE + step * 512;
    return __ldcs(reinterpret_cast<const uint4*>(base));
  };
  // A rows (source token of the pair; rows past the item read row 0 and are not stored), and the scale row this lane
  // provides for each m tile
  const uint8_t* xa[MT][2]; const uint8_t* xsa[MT];
  for (int m = 0; m < MT; ++m) {
    for (int hh = 0; hh < 2; ++hh) {
      const int r = m * 16 + hh * 8 + g;
      xa[m][hh] = xq + (long long)(r < it.n ? prow[it.off + r] / topk : 0) * H + s0 * 128 + 8 * q;
    }
    const int rs = m * 16 + (lane >> 2) + 8 * (lane & 1);
    xsa[m] = xs + (long long)(rs < it.n ? prow[it.off + rs] / topk : 0) * (H / 32) + s0 * 4;
  }
  float acc[MT][8][4];
  for (int m = 0; m < MT; ++m) for (int t = 0; t < 8; ++t) for (int c = 0; c < 4; ++c) acc[m][t][c] = 0.f;
  uint4 bw[8]; uint32_t bs[8];
  for (int t = 0; t < 8; ++t) { bw[t] = ld_up_w(t, 0); bs[t] = s_word(sr[t], 0); }
  constexpr bool PF = (MT <= 2) && (KS < 8);   // KS==8 (256 threads): keep <= 128 regs/thread for 2 CTAs/SM occupancy
  for (int s = 0; s < STEPS; ++s) {
    uint4 nw[PF ? 8 : 1]; uint32_t ns[PF ? 8 : 1];
    if (PF && s + 1 < STEPS)
      for (int t = 0; t < 8; ++t) { nw[t] = ld_up_w(t, s + 1); ns[t] = s_word(sr[t], s + 1); }
    if (!PF && s > 0)
      for (int t = 0; t < 8; ++t) { bw[t] = ld_up_w(t, s); bs[t] = s_word(sr[t], s); }
    uint32_t sfa4[MT];
    for (int m = 0; m < MT; ++m) sfa4[m] = *reinterpret_cast<const uint32_t*>(xsa[m] + s * 4);
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      uint32_t a[MT][4];
      for (int m = 0; m < MT; ++m) {
        const uint2 r0 = *reinterpret_cast<const uint2*>(xa[m][0] + s * 128 + b * 32);
        const uint2 r1 = *reinterpret_cast<const uint2*>(xa[m][1] + s * 128 + b * 32);
        a_split(r0, a[m][0], a[m][2]);
        a_split(r1, a[m][1], a[m][3]);
      }
#pragma unroll
      for (int t = 0; t < 8; ++t) {
        const uint32_t w = b == 0 ? bw[t].x : b == 1 ? bw[t].y : b == 2 ? bw[t].z : bw[t].w;
        uint32_t b0, b1;
        b_split(w, b0, b1);
        for (int m = 0; m < MT; ++m) mma_mx_bid(acc[m][t], a[m][0], a[m][1], a[m][2], a[m][3], b0, b1, sfa4[m], (uint16_t)b, bs[t], (uint16_t)b);
      }
    }
    if (PF && s + 1 < STEPS) for (int t = 0; t < 8; ++t) { bw[t] = nw[t]; bs[t] = ns[t]; }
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
__global__ __launch_bounds__(256) void up_mx_2x4(const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs, const uint8_t* __restrict__ w1,
    const ScaleV s1, const uint8_t* __restrict__ w3, const ScaleV s3, int I,
    const float* __restrict__ rw, const int* __restrict__ G, const Item* __restrict__ items, const int* __restrict__ prow,
    uint8_t* __restrict__ hq, uint8_t* __restrict__ hs, int topk) {
  pdl_entry();
  if ((int)blockIdx.y >= *G) return;
  const Item it = items[blockIdx.y];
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
template <int MT, bool C2>
__global__ __launch_bounds__(128) void down_mx(const uint8_t* __restrict__ hq, const uint8_t* __restrict__ hs, const uint8_t* __restrict__ w2,
    const ScaleV s2, int I, const int* __restrict__ G, const Item* __restrict__ items, float* __restrict__ out) {
  pdl_entry();
  const int bi = blockIdx.y, bc = blockIdx.x;
  if (bi >= *G) return;
  const Item it = items[bi];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, q = lane & 3;
  const int n0 = bc * 128 + warp * 32;
  const int steps = I / 128;
  const uint8_t* wr[4]; SSrc sr[4];
  for (int t = 0; t < 4; ++t) {
    const long long tile = ((long long)it.e * H + n0 + 8 * t) / 8;
    wr[t] = w2 + tile * steps * 512 + (g * 4 + q) * 16;
    sr[t] = s_src<C2>(s2, tile, steps, 0, g);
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
  for (int t = 0; t < 4; ++t) { bw[t] = __ldcs(reinterpret_cast<const uint4*>(wr[t])); bs[t] = s_word(sr[t], 0); }
  for (int s = 0; s < steps; ++s) {
    uint4 nw[PF ? 4 : 1]; uint32_t ns[PF ? 4 : 1];
    if (PF && s + 1 < steps)
      for (int t = 0; t < 4; ++t) { nw[t] = __ldcs(reinterpret_cast<const uint4*>(wr[t] + (s + 1) * 512)); ns[t] = s_word(sr[t], s + 1); }
    if (!PF && s > 0)
      for (int t = 0; t < 4; ++t) { bw[t] = __ldcs(reinterpret_cast<const uint4*>(wr[t] + s * 512)); bs[t] = s_word(sr[t], s); }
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
__global__ __launch_bounds__(256, 2) void up_mx_pipe(const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs, const uint8_t* __restrict__ w1,
    const ScaleV s1, const uint8_t* __restrict__ w3, const ScaleV s3, int I,
    const float* __restrict__ rw, const int* __restrict__ G, const Item* __restrict__ items, const int* __restrict__ prow,
    uint8_t* __restrict__ hq, uint8_t* __restrict__ hs, int topk) {
  pdl_entry();
  if ((int)blockIdx.y >= *G) return;
  const Item it = items[blockIdx.y];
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
__global__ __launch_bounds__(128, 5) void down_mx_pipe(const uint8_t* __restrict__ hq, const uint8_t* __restrict__ hs, const uint8_t* __restrict__ w2,
    const ScaleV s2, int I, const int* __restrict__ G, const Item* __restrict__ items, float* __restrict__ out) {
  pdl_entry();
  const int bi = blockIdx.y, bc = blockIdx.x;
  if (bi >= *G) return;
  const Item it = items[bi];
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
__global__ void requant_fp8_kernel(const uint8_t* __restrict__ wq, const uint8_t* __restrict__ ws, uint8_t* __restrict__ q,
                                   uint8_t* __restrict__ s, long long blocks) {
  pdl_entry();
  const long long b = (long long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (b >= blocks) return;
  __nv_fp8_e4m3 f;
  f.__x = wq[b * 32 + lane];
  const float v = __bfloat162float(__float2bfloat16((float)f * __uint_as_float((uint32_t)ws[b] << 23)));
  float a = fabsf(v);
  for (int o = 16; o; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
  const uint32_t e = aq_scale(a);
  q[b * 32 + lane] = aq_byte(v, e);
  if (lane == 0) s[b] = (uint8_t)e;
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

// fp8_gemm_mx4: BK=128 swizzled SMEM + ldmatrix.x4 + hardware UE8M0 scale byte selector (K % 128 == 0).
// OUT: 0 FP32, 1 BF16, 2 MXFP8 (E4M3 in yv, UE8M0 per 32 columns in ysc, row stride ldy): the BF16 result's act_quant,
// bitwise act_quant_fp8 of OUT = 1 (a warp's 8 NT columns hold whole 32-blocks: NT % 4 == 0)
template <int OUT, int WMW, int WNW, int MT, int NT, int NS>
__global__ __launch_bounds__(32 * WMW * WNW) void fp8_gemm_mx4(const uint8_t* __restrict__ aq, const uint8_t* __restrict__ as_,
    const uint8_t* __restrict__ w, const uint8_t* __restrict__ ws, void* __restrict__ yv, uint8_t* __restrict__ ysc, int M, int N, int K, int lda, int ldy, int panel) {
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
      cp16(&sb[at128(r, c)], w + (long long)(gn < N ? gn : 0) * K + k0 + c, gn < N);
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
          if (r < M && c0 < N) {
            uint8_t* yr = reinterpret_cast<uint8_t*>(yv) + (long long)r * ldy + c0 + 2 * q;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt)
              *reinterpret_cast<uint16_t*>(yr + 8 * nt) = (uint16_t)(aq_byte(v[2 * nt], e) | ((uint16_t)aq_byte(v[2 * nt + 1], e) << 8));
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

template <int OUT, int WMW, int WNW, int MT, int NT, int NS>
bool g4_attr() {
  static const bool ok = cudaFuncSetAttribute(fp8_gemm_mx4<OUT, WMW, WNW, MT, NT, NS>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                              NS * (16 * MT * WMW + 8 * NT * WNW) * 128) == cudaSuccess;
  return ok;
}
template <int OUT, int WMW, int WNW, int MT, int NT, int NS>
int launch_g4_out(const void* aq, const void* as_, const void* w, const void* ws, void* y, void* ysc, int M, int N, int K, cudaStream_t st, int groups, int ldy) {
  constexpr int BM = 16 * MT * WMW, BN = 8 * NT * WNW, SM = NS * (BM + BN) * 128;
  if (!g4_attr<OUT, WMW, WNW, MT, NT, NS>()) return 3;
  static const int g3_panel = std::getenv("DS41_G3_SWIZZLE") ? std::atoi(std::getenv("DS41_G3_SWIZZLE")) : 4;
  const dim3 gr((M + BM - 1) / BM, (N + BN - 1) / BN, groups);
  fp8_gemm_mx4<OUT, WMW, WNW, MT, NT, NS><<<gr, 32 * WMW * WNW, SM, st>>>((const uint8_t*)aq, (const uint8_t*)as_, (const uint8_t*)w, (const uint8_t*)ws, y, (uint8_t*)ysc, M, N, K, groups * K, ldy, g3_panel);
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

template <int RT, int BN, int NS, bool C2>
__global__ __launch_bounds__(256, 1) void up_gemm(const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs, const uint8_t* __restrict__ w1,
    const ScaleV s1, const uint8_t* __restrict__ w3, const ScaleV s3, int I,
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
  const Item it = items[by];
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
    b_src[j] = (t < NT ? w1 : w3) + tile * ALL * 512 + l * 16;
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
    for (int j = 0; j < BJ; ++j) { const int i = tid + 256 * j; cpa16(&b.b[i >> 5][i & 31], b_src[j] + s * 512, true); }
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
        const int r0 = wm * 32 + m * 16 + g;
        a_split(*reinterpret_cast<const uint2*>(&b.a[r0][kb * 32 + 8 * q]), a[m][0], a[m][2]);
        a_split(*reinterpret_cast<const uint2*>(&b.a[r0 + 8][kb * 32 + 8 * q]), a[m][1], a[m][3]);
      }
#pragma unroll
      for (int t = 0; t < 2 * TPW; ++t) {
        const uint32_t w = kb == 0 ? bw[t].x : kb == 1 ? bw[t].y : kb == 2 ? bw[t].z : bw[t].w;
        uint32_t b0, b1;
        b_split(w, b0, b1);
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


// Zero-spill 2-CTA/SM up_gemm_v2_64 (RT=64, BN=64, 3 stages = 24 KiB XOR-swizzled sA, TPW=2 -> ~86 regs, 0 spills, L0 bit-exact!)
template <bool C2>
__global__ __launch_bounds__(256, 2) void up_gemm_v2_64(const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs,
    const uint8_t* __restrict__ w1, const ScaleV s1, const uint8_t* __restrict__ w3, const ScaleV s3,
    int I, const float* __restrict__ rw, const int* __restrict__ G, const Item* __restrict__ items,
    const int* __restrict__ prow, uint8_t* __restrict__ hq, uint8_t* __restrict__ hs, int topk, int panel) {
  constexpr int RT = 64, BN = 64, NS = 3, TPW = 2, AJ = 2, ALL = H / 128;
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
  extern __shared__ __align__(16) uint8_t sA[];   // [3][64][128] = 24,576 B
  const Item it = items[by];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, q = lane & 3;
  const int wm = warp >> 2, wn = warp & 3;
  const int jb = bx * BN;

  const int c8_a = tid & 7, r0_a = tid >> 3;
  const uint32_t swz0 = (uint32_t)(r0_a * 128 + ((c8_a ^ (r0_a & 7)) << 4));
  const uint8_t* a_src[AJ];
  bool a_ok[AJ];
#pragma unroll
  for (int j = 0; j < AJ; ++j) {
    const int r = r0_a + 32 * j;
    a_ok[j] = r < it.n;
    a_src[j] = xq + (long long)(a_ok[j] ? prow[it.off + r] / topk : 0) * H + c8_a * 16;
  }
  const uint8_t* xs_row[2];
#pragma unroll
  for (int m = 0; m < 2; ++m) {
    const int rs = wm * 32 + m * 16 + (lane >> 2) + 8 * (lane & 1);
    xs_row[m] = (rs < it.n) ? (xs + (long long)(prow[it.off + rs] / topk) * (H / 32)) : nullptr;
  }
  const long long tile0 = ((long long)it.e * I + jb + wn * TPW * 8) / 8;
  const uint8_t* const w1_base = w1 + tile0 * ALL * 512 + lane * 16;
  const uint8_t* const w3_base = w3 + tile0 * ALL * 512 + lane * 16;

  int ri1[C2 ? TPW : 1], ri3[C2 ? TPW : 1];
  uint32_t bm1[C2 ? TPW : 1], bm3[C2 ? TPW : 1];
  if constexpr (C2) {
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
    for (int j = 0; j < AJ; ++j) cpa16(dst + swz0 + j * (32 * 128), a_src[j] + s * 128, a_ok[j]);
  };
  float acc[2][2 * TPW][4];
#pragma unroll
  for (int m = 0; m < 2; ++m)
#pragma unroll
    for (int t = 0; t < 2 * TPW; ++t)
      acc[m][t][0] = acc[m][t][1] = acc[m][t][2] = acc[m][t][3] = 0.f;

#pragma unroll
  for (int s = 0; s < NS - 1; ++s) { load_a(s, sA + (size_t)s * RT * 128); cpa_commit(); }
  for (int s = 0; s < ALL; ++s) {
    cpa_wait<NS - 2>();
    __syncthreads();
    if (s + NS - 1 < ALL) load_a(s + NS - 1, sA + (size_t)((s + NS - 1) % NS) * RT * 128);
    cpa_commit();
    uint32_t sfa4[2];
    sfa4[0] = xs_row[0] ? __ldg(reinterpret_cast<const uint32_t*>(xs_row[0] + s * 4)) : 0u;
    sfa4[1] = xs_row[1] ? __ldg(reinterpret_cast<const uint32_t*>(xs_row[1] + s * 4)) : 0u;
    uint4 bw[2 * TPW];
    uint32_t bsc[2 * TPW];
#pragma unroll
    for (int t = 0; t < TPW; ++t) {
      bw[t]       = __ldg(reinterpret_cast<const uint4*>(w1_base + (long long)t * ALL * 512 + s * 512));
      bw[TPW + t] = __ldg(reinterpret_cast<const uint4*>(w3_base + (long long)t * ALL * 512 + s * 512));
      if constexpr (!C2) {
        bsc[t]       = __ldg(reinterpret_cast<const uint32_t*>(s1.raw + (tile0 + t) * ALL * 32 + g * 4 + s * 32));
        bsc[TPW + t] = __ldg(reinterpret_cast<const uint32_t*>(s3.raw + (tile0 + t) * ALL * 32 + g * 4 + s * 32));
      } else {
        bsc[t]       = (ri1[t] >= 0) ? __ldg(reinterpret_cast<const uint32_t*>(s1.raw + (long long)ri1[t] * ALL * 32 + g * 4 + s * 32))
                                     : (bm1[t] + s2_spread(__ldg(s1.code + (tile0 + t) * ALL * 8 + g + s * 8)));
        bsc[TPW + t] = (ri3[t] >= 0) ? __ldg(reinterpret_cast<const uint32_t*>(s3.raw + (long long)ri3[t] * ALL * 32 + g * 4 + s * 32))
                                     : (bm3[t] + s2_spread(__ldg(s3.code + (tile0 + t) * ALL * 8 + g + s * 8)));
      }
    }
    const uint8_t* const a_cur = sA + (size_t)(s % NS) * RT * 128;
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      const int c8 = kb * 2 + (q >> 1);
      const int off = ((c8 ^ g) << 4) + ((q & 1) << 3);
      uint32_t a[2][4];
#pragma unroll
      for (int m = 0; m < 2; ++m) {
        const int r0 = wm * 32 + m * 16 + g;
        a_split(*reinterpret_cast<const uint2*>(a_cur + r0 * 128 + off), a[m][0], a[m][2]);
        a_split(*reinterpret_cast<const uint2*>(a_cur + (r0 + 8) * 128 + off), a[m][1], a[m][3]);
      }
#pragma unroll
      for (int t = 0; t < 2 * TPW; ++t) {
        const uint32_t w = kb == 0 ? bw[t].x : kb == 1 ? bw[t].y : kb == 2 ? bw[t].z : bw[t].w;
        uint32_t b0, b1;
        b_split(w, b0, b1);
        mma_mx_bid(acc[0][t], a[0][0], a[0][1], a[0][2], a[0][3], b0, b1, sfa4[0], (uint16_t)kb, bsc[t], (uint16_t)kb);
        mma_mx_bid(acc[1][t], a[1][0], a[1][1], a[1][2], a[1][3], b0, b1, sfa4[1], (uint16_t)kb, bsc[t], (uint16_t)kb);
      }
    }
  }
  cpa_wait<0>();
  __syncthreads();
  // Epilogue: wn=0,1 share cols 0..31; wn=2,3 share cols 32..63. Exchange 16-col amax via sA (64*4 floats = 1 KiB).
  float* s_amax = reinterpret_cast<float*>(sA);
  float vy[2][2][4];
  const int j0 = jb + wn * 16;
  for (int m = 0; m < 2; ++m) {
    for (int hh = 0; hh < 2; ++hh) {
      const int r = wm * 32 + m * 16 + hh * 8 + g;
      const float wgt = r < it.n ? rw[prow[it.off + r]] : 0.f;
      float amax = 0.f;
      for (int t = 0; t < 2; ++t) {
        for (int c = 0; c < 2; ++c) {
          const float gt = fminf(bf16r(acc[m][t][hh * 2 + c]), 10.f);
          const float up = fminf(fmaxf(bf16r(acc[m][TPW + t][hh * 2 + c]), -10.f), 10.f);
          const float y = bf16r(gt / (1.f + expf(-gt)) * up * wgt);
          vy[m][hh][t * 2 + c] = y;
          amax = fmaxf(amax, fabsf(y));
        }
      }
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
      if (q == 0) s_amax[r * 4 + wn] = amax;
    }
  }
  __syncthreads();
  for (int m = 0; m < 2; ++m) {
    for (int hh = 0; hh < 2; ++hh) {
      const int r = wm * 32 + m * 16 + hh * 8 + g;
      if (r < it.n) {
        const float am = fmaxf(s_amax[r * 4 + (wn & ~1)], s_amax[r * 4 + (wn | 1)]);
        const uint32_t e = aq_scale(am);
        uint8_t* hr = hq + (long long)(it.off + r) * I + j0 + 2 * q;
        for (int t = 0; t < 2; ++t)
          *reinterpret_cast<uint16_t*>(hr + 8 * t) = (uint16_t)aq_byte(vy[m][hh][2 * t], e) | ((uint16_t)aq_byte(vy[m][hh][2 * t + 1], e) << 8);
        if ((wn & 1) == 0 && q == 0) hs[(long long)(it.off + r) * (I / 32) + j0 / 32] = (uint8_t)e;
      }
    }
  }
}

// ---- Prefill down as a grouped GEMM (the up_gemm scheme): block = one item's 64 rows x 128 output columns (16 w2 tiles
// of 8), 8 warps (2 row halves x 4 groups of 32 columns), I in steps of 128 through shared memory, UG_NS stages in flight.
// down_mx<4> reads the item's A rows from global memory in every warp and the weights into registers without prefetch;
// here each block loads both once per step. Same MMA sequence per output as down_mx (bitwise equal).
template <int RT, int BN = 128> struct DgStageT { uint8_t a[RT][UG_AP]; uint32_t as[RT]; uint4 b[BN / 8][32]; uint32_t bs[BN / 8][8]; uint8_t bc[BN / 8][8]; };
template <int RT, int BN, int NS, bool C2, class OT = float>
__global__ __launch_bounds__(256, (((RT == 64 && BN == 128) || (RT == 128 && BN == 64)) && NS == 2) ? 2 : 1) void down_gemm(const uint8_t* __restrict__ hq, const uint8_t* __restrict__ hs, const uint8_t* __restrict__ w2,
    const ScaleV s2, int I, const int* __restrict__ G, const Item* __restrict__ items, OT* __restrict__ out, int c0, int ldo, int panel, int stcs) {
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
  const Item it = items[by];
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
template <int RT, int BN, int NS, bool C2, class OT = float>
__global__ __launch_bounds__(256, 2) void down_gemm_v2(const uint8_t* __restrict__ hq, const uint8_t* __restrict__ hs,
    const uint8_t* __restrict__ w2, const ScaleV s2, int I, const int* __restrict__ G, const Item* __restrict__ items,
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
  const Item it = items[by];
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
  const uint8_t* const s2_raw0 = s2.raw + tile0 * steps * 32 + g * 4;

  int c2_ri[C2 ? TPW : 1];
  uint32_t c2_bmul[C2 ? TPW : 1];
  if constexpr (C2) {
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

// Wide-batch (17..128 rows) L0-bitwise-exact MXFP8 GEMV: each warp covers NT (1, 2, or 4) N-tiles (8, 16, or 32 cols)
// x MT M-tiles (16*MT rows starting at blockIdx.x * 16 * MT) over the exact same S-slice K partition [s_lo, s_hi)
// and reduction order as fp8_gemv_mx<4,S,1>.
// - m = 17..32: MT=2, NT=4, MIN_CTA=2, L2_W=false (__ldcs) reuses A 4x across 32 output cols
// - m = 33..64: MT=4, NT=4, MIN_CTA=1, L2_W=false (__ldcs) reads weights once for all 64 rows, eliminating the m>32 cliff
// - m = 65..128: MT=4, NT=4, MIN_CTA=1, L2_W=true (__ldg), grid=(2, n_tiles) launches both 64-row CTAs per N-tile concurrently
template <bool B16, int S, int MT, int NT, int MIN_CTA, bool L2_W = false>
__global__ __launch_bounds__(256, MIN_CTA) void fp8_gemv_mx_wide(const uint8_t* __restrict__ aq, const uint8_t* __restrict__ as_,
    const uint8_t* __restrict__ w, const uint8_t* __restrict__ ws, void* __restrict__ yv, int m, int n, int k) {
  pdl_trigger();
  const int m_off = blockIdx.x * (16 * MT);
  const int lane = threadIdx.x & 31, g = lane >> 2, q = lane & 3;
  const int wid = threadIdx.x >> 5, slice = wid % S;
  const int n0 = (blockIdx.y * (8 / S) + wid / S) * (8 * NT);
  const int kb = k >> 5, ns = kb >> 1;
  const int s_lo = slice * ns / S, s_hi = (slice + 1) * ns / S;
  float acc[MT][NT][4];
#pragma unroll
  for (int t = 0; t < MT; ++t)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) acc[t][nt][0] = acc[t][nt][1] = acc[t][nt][2] = acc[t][nt][3] = 0.f;
  const uint8_t* wr[NT]; const uint8_t* wsr[NT];
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    const int nb = n0 + 8 * nt;
    wr[nt] = w + (long long)min(nb + g, n - 1) * k + 16 * q;
    wsr[nt] = ws + (long long)(min(nb, n - 8) >> 5) * kb;
  }
  auto ldw = [&](uint4* wv, uint32_t (*sb)[2], int sp) {
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      if constexpr (L2_W) wv[nt] = __ldg(reinterpret_cast<const uint4*>(wr[nt] + sp * 64));
      else wv[nt] = __ldcs(reinterpret_cast<const uint4*>(wr[nt] + sp * 64));
      sb[nt][0] = __ldg(wsr[nt] + 2 * sp);
      sb[nt][1] = __ldg(wsr[nt] + 2 * sp + 1);
    }
  };
  uint4 wv[NT]; uint32_t sb[NT][2];
  if (n0 < n && s_lo < s_hi) ldw(wv, sb, s_lo);
  pdl_wait();
  if (n0 < n) {
    const uint8_t* const aq_q = aq + 8 * q;
    const int rs0 = m_off + (lane >> 2) + 8 * (lane & 1);
    const int src_hi = q >> 1, half = q & 1;
    for (int sp = s_lo; sp < s_hi; ++sp) {
      uint4 nw[NT]; uint32_t nsb[NT][2];
      if (sp + 1 < s_hi) ldw(nw, nsb, sp + 1);
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        const int b = 2 * sp + c;
        uint32_t a0[MT], a1[MT], a2[MT], a3[MT], sa[MT];
#pragma unroll
        for (int t = 0; t < MT; ++t) {
          const int r0 = m_off + g + 16 * t, r1 = r0 + 8, rs = rs0 + 16 * t;
          const uint2 x0 = r0 < m ? __ldg(reinterpret_cast<const uint2*>(aq_q + (long long)r0 * k + b * 32)) : make_uint2(0, 0);
          const uint2 x1 = r1 < m ? __ldg(reinterpret_cast<const uint2*>(aq_q + (long long)r1 * k + b * 32)) : make_uint2(0, 0);
          sa[t] = __ldg(as_ + (long long)(rs < m ? rs : 0) * kb + b);
          a_split(x0, a0[t], a2[t]);
          a_split(x1, a1[t], a3[t]);
        }
        const int src = (lane & ~3) + 2 * c + src_hi;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          const uint32_t vx = __shfl_sync(0xffffffffu, wv[nt].x, src), vy = __shfl_sync(0xffffffffu, wv[nt].y, src);
          const uint32_t vz = __shfl_sync(0xffffffffu, wv[nt].z, src), vw = __shfl_sync(0xffffffffu, wv[nt].w, src);
          const uint32_t lo = half ? vz : vx, hi = half ? vw : vy;
          uint32_t bb0, bb1;
          a_split(make_uint2(lo, hi), bb0, bb1);
          const uint32_t sfb = sb[nt][c];
#pragma unroll
          for (int t = 0; t < MT; ++t) {
            mma_e4(acc[t][nt], a0[t], a1[t], a2[t], a3[t], bb0, bb1, sa[t], sfb);
          }
        }
      }
      if (sp + 1 < s_hi) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) { wv[nt] = nw[nt]; sb[nt][0] = nsb[nt][0]; sb[nt][1] = nsb[nt][1]; }
      }
    }
  }
  if (S > 1) {
    __shared__ float4 red[MT][8][32];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      if (nt > 0) __syncthreads();
#pragma unroll
      for (int t = 0; t < MT; ++t) red[t][wid][lane] = make_float4(acc[t][nt][0], acc[t][nt][1], acc[t][nt][2], acc[t][nt][3]);
      __syncthreads();
      if (!slice) {
#pragma unroll
        for (int t = 0; t < MT; ++t) {
          float4 s0 = red[t][wid][lane];
#pragma unroll
          for (int j = 1; j < S; ++j) {
            const float4 o = red[t][wid + j][lane];
            s0.x += o.x; s0.y += o.y; s0.z += o.z; s0.w += o.w;
          }
          acc[t][nt][0] = s0.x; acc[t][nt][1] = s0.y; acc[t][nt][2] = s0.z; acc[t][nt][3] = s0.w;
        }
      }
    }
    if (slice) return;
  }
  if (n0 >= n) return;
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    const int c = n0 + 8 * nt + 2 * q;
    if (c < n) {
#pragma unroll
      for (int t = 0; t < MT; ++t) {
        const int r0 = m_off + g + 16 * t, r1 = r0 + 8;
        if constexpr (B16) {
          __nv_bfloat16* yb = reinterpret_cast<__nv_bfloat16*>(yv);
          if (r0 < m) *reinterpret_cast<__nv_bfloat162*>(yb + (long long)r0 * n + c) = __floats2bfloat162_rn(acc[t][nt][0], acc[t][nt][1]);
          if (r1 < m) *reinterpret_cast<__nv_bfloat162*>(yb + (long long)r1 * n + c) = __floats2bfloat162_rn(acc[t][nt][2], acc[t][nt][3]);
        } else {
          float* y = reinterpret_cast<float*>(yv);
          if (r0 < m) *reinterpret_cast<float2*>(y + (long long)r0 * n + c) = make_float2(acc[t][nt][0], acc[t][nt][1]);
          if (r1 < m) *reinterpret_cast<float2*>(y + (long long)r1 * n + c) = make_float2(acc[t][nt][2], acc[t][nt][3]);
        }
      }
    }
  }
}

// Wide-batch (33..128 rows) grouped MXFP8 GEMV for wo_a (L0 bitwise identical to fp8_gemv_mx_grouped_f32<4,S,1>).
template <int S, int MT, int NT, int MIN_CTA, bool L2_W = false>
__global__ __launch_bounds__(256, MIN_CTA) void fp8_gemv_mx_grouped_wide(
    const uint8_t* __restrict__ aq, const uint8_t* __restrict__ as_,
    const uint8_t* __restrict__ w, const uint8_t* __restrict__ ws,
    float* __restrict__ y, int m, int n, int k, int xs, int rpg) {
  pdl_trigger();
  const int m_off = blockIdx.x * (16 * MT);
  const int lane = threadIdx.x & 31, g = lane >> 2, q = lane & 3;
  const int wid = threadIdx.x >> 5, slice = wid % S;
  const int n0 = (blockIdx.y * (8 / S) + wid / S) * (8 * NT);
  const int grp = n0 / rpg;
  const int kb = k >> 5, ns = kb >> 1;
  const int s_lo = slice * ns / S, s_hi = (slice + 1) * ns / S;
  float acc[MT][NT][4];
#pragma unroll
  for (int t = 0; t < MT; ++t)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) acc[t][nt][0] = acc[t][nt][1] = acc[t][nt][2] = acc[t][nt][3] = 0.f;
  const uint8_t* wr[NT]; const uint8_t* wsr[NT];
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    const int nb = n0 + 8 * nt;
    wr[nt] = w + (long long)min(nb + g, n - 1) * k + 16 * q;
    wsr[nt] = ws + (long long)(min(nb, n - 8) >> 5) * kb;
  }
  auto ldw = [&](uint4* wv, uint32_t (*sb)[2], int sp) {
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      if constexpr (L2_W) wv[nt] = __ldg(reinterpret_cast<const uint4*>(wr[nt] + sp * 64));
      else wv[nt] = __ldcs(reinterpret_cast<const uint4*>(wr[nt] + sp * 64));
      sb[nt][0] = __ldg(wsr[nt] + 2 * sp);
      sb[nt][1] = __ldg(wsr[nt] + 2 * sp + 1);
    }
  };
  uint4 wv[NT]; uint32_t sb[NT][2];
  if (n0 < n && s_lo < s_hi) ldw(wv, sb, s_lo);
  pdl_wait();
  if (n0 < n) {
    const int xs_b = xs >> 5;
    const uint8_t* const aq_g = aq + (long long)grp * k + 8 * q;
    const uint8_t* const as_g = as_ + (long long)grp * kb;
    const int rs0 = m_off + (lane >> 2) + 8 * (lane & 1);
    const int src_hi = q >> 1, half = q & 1;
    for (int sp = s_lo; sp < s_hi; ++sp) {
      uint4 nw[NT]; uint32_t nsb[NT][2];
      if (sp + 1 < s_hi) ldw(nw, nsb, sp + 1);
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        const int b = 2 * sp + c;
        uint32_t a0[MT], a1[MT], a2[MT], a3[MT], sa[MT];
#pragma unroll
        for (int t = 0; t < MT; ++t) {
          const int r0 = m_off + g + 16 * t, r1 = r0 + 8, rs = rs0 + 16 * t;
          const uint2 x0 = r0 < m ? __ldg(reinterpret_cast<const uint2*>(aq_g + (long long)r0 * xs + b * 32)) : make_uint2(0, 0);
          const uint2 x1 = r1 < m ? __ldg(reinterpret_cast<const uint2*>(aq_g + (long long)r1 * xs + b * 32)) : make_uint2(0, 0);
          sa[t] = __ldg(as_g + (long long)(rs < m ? rs : 0) * xs_b + b);
          a_split(x0, a0[t], a2[t]);
          a_split(x1, a1[t], a3[t]);
        }
        const int src = (lane & ~3) + 2 * c + src_hi;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          const uint32_t vx = __shfl_sync(0xffffffffu, wv[nt].x, src), vy = __shfl_sync(0xffffffffu, wv[nt].y, src);
          const uint32_t vz = __shfl_sync(0xffffffffu, wv[nt].z, src), vw = __shfl_sync(0xffffffffu, wv[nt].w, src);
          const uint32_t lo = half ? vz : vx, hi = half ? vw : vy;
          uint32_t bb0, bb1;
          a_split(make_uint2(lo, hi), bb0, bb1);
          const uint32_t sfb = sb[nt][c];
#pragma unroll
          for (int t = 0; t < MT; ++t) {
            mma_e4(acc[t][nt], a0[t], a1[t], a2[t], a3[t], bb0, bb1, sa[t], sfb);
          }
        }
      }
      if (sp + 1 < s_hi) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) { wv[nt] = nw[nt]; sb[nt][0] = nsb[nt][0]; sb[nt][1] = nsb[nt][1]; }
      }
    }
  }
  if (S > 1) {
    __shared__ float4 red[MT][8][32];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      if (nt > 0) __syncthreads();
#pragma unroll
      for (int t = 0; t < MT; ++t) red[t][wid][lane] = make_float4(acc[t][nt][0], acc[t][nt][1], acc[t][nt][2], acc[t][nt][3]);
      __syncthreads();
      if (!slice) {
#pragma unroll
        for (int t = 0; t < MT; ++t) {
          float4 s0 = red[t][wid][lane];
#pragma unroll
          for (int j = 1; j < S; ++j) {
            const float4 o = red[t][wid + j][lane];
            s0.x += o.x; s0.y += o.y; s0.z += o.z; s0.w += o.w;
          }
          acc[t][nt][0] = s0.x; acc[t][nt][1] = s0.y; acc[t][nt][2] = s0.z; acc[t][nt][3] = s0.w;
        }
      }
    }
    if (slice) return;
  }
  if (n0 >= n) return;
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    const int c = n0 + 8 * nt + 2 * q;
    if (c < n) {
#pragma unroll
      for (int t = 0; t < MT; ++t) {
        const int r0 = m_off + g + 16 * t, r1 = r0 + 8;
        if (r0 < m) *reinterpret_cast<float2*>(y + (long long)r0 * n + c) = make_float2(acc[t][nt][0], acc[t][nt][1]);
        if (r1 < m) *reinterpret_cast<float2*>(y + (long long)r1 * n + c) = make_float2(acc[t][nt][2], acc[t][nt][3]);
      }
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
// the expert kernels of one ds41_moe_mx_ex call (C2: the scales in the 2-bit coding)
template <bool C2>
int moe_launch(const uint8_t* X, const uint8_t* XS, int R, const float* rw, const uint8_t* W1, ScaleV S1, const uint8_t* W3, ScaleV S3,
               const uint8_t* W2, ScaleV S2, int I, const float* add, float* y, int topk, int GR, int Gm, int np, int hn, const int* G,
               const Item* items, const int* pairmap, const int* prow, uint8_t* hq, uint8_t* hs, void* outv, int pb16, cudaStream_t st) {
  float* out = (float*)outv;
  // R = 1: 8 warps per block split K (decode 31.8 -> 31.3 ms; DS41_UP_KS=4 the earlier 4)
  static const int up_ks = std::getenv("DS41_UP_KS") ? std::atoi(std::getenv("DS41_UP_KS")) : 8;
  static const bool up_2x4 = std::getenv("DS41_UP_2X4") && std::getenv("DS41_UP_2X4")[0] == '1';
  static const bool up_pipe = std::getenv("DS41_UP_PIPE") && std::getenv("DS41_UP_PIPE")[0] == '1';
  static const bool dn_pipe = std::getenv("DS41_DOWN_PIPE") && std::getenv("DS41_DOWN_PIPE")[0] == '1';
  if (GR == 16) {
    if (up_2x4) pdl_launch((up_mx_2x4<C2>), dim3(dim3(I / 32, Gm)), dim3(256), 0, st, X, XS, W1, S1, W3, S3, I, rw, G, items, prow, hq, hs, topk);
    else if (up_ks == 8 && up_pipe) pdl_launch((up_mx_pipe<C2>), dim3(dim3(I / 32, Gm)), dim3(256), 0, st, X, XS, W1, S1, W3, S3, I, rw, G, items, prow, hq, hs, topk);
    else if (up_ks == 8) pdl_launch((up_mx<1, 8, C2>), dim3(dim3(I / 32, Gm)), dim3(256), 0, st, X, XS, W1, S1, W3, S3, I, rw, G, items, prow, hq, hs, topk);
    else pdl_launch((up_mx<1, 4, C2>), dim3(dim3(I / 32, Gm)), dim3(128), 0, st, X, XS, W1, S1, W3, S3, I, rw, G, items, prow, hq, hs, topk);
    if (dn_pipe) pdl_launch((down_mx_pipe<C2>), dim3(dim3(H / 128, Gm)), dim3(128), 0, st, hq, hs, W2, S2, I, G, items, out);
    else pdl_launch((down_mx<1, C2>), dim3(dim3(H / 128, Gm)), dim3(128), 0, st, hq, hs, W2, S2, I, G, items, out);
  } else if (GR == 64 || GR == 128) {
    // DS41_DOWN_GEMM=0: down_mx<4> (the same MMA sequence per output, bitwise equal; 64-row items only)
    const bool dg = down_gemm_on();
    static const int moe_swz = std::getenv("DS41_MOE_SWIZZLE") ? std::atoi(std::getenv("DS41_MOE_SWIZZLE")) : 2;
    static const int down_ns = std::getenv("DS41_DOWN_NS") ? std::atoi(std::getenv("DS41_DOWN_NS")) : 2;
    static const int down_stcs = !(std::getenv("DS41_DOWN_STCS") && std::getenv("DS41_DOWN_STCS")[0] == '0');
    static const int b16_stcs = (std::getenv("DS41_DOWN_B16_STCS") && std::getenv("DS41_DOWN_B16_STCS")[0] == '1') ? 1 : 0;
    const bool use_dn_v2 = down_v2_on();
    static const bool use_up_v2 = !(std::getenv("DS41_UP_V2") && std::getenv("DS41_UP_V2")[0] == '0');
#define MOE_GEMM(RT, UBN, DBN, UNS, DNS) do { \
      const int usm = UNS * (int)sizeof(UgStageT<RT, UBN>), dsm = DNS * (int)sizeof(DgStageT<RT, DBN>); \
      const int v2sm = 3 * RT * 128; \
      static const bool attr = cudaFuncSetAttribute(up_gemm<RT, UBN, UNS, C2>, cudaFuncAttributeMaxDynamicSharedMemorySize, usm) == cudaSuccess && \
                               cudaFuncSetAttribute(down_gemm<RT, DBN, DNS, C2>, cudaFuncAttributeMaxDynamicSharedMemorySize, dsm) == cudaSuccess && \
                               cudaFuncSetAttribute(down_gemm<RT, DBN, DNS, C2, __nv_bfloat16>, cudaFuncAttributeMaxDynamicSharedMemorySize, dsm) == cudaSuccess && \
                               cudaFuncSetAttribute(down_gemm_v2<RT, DBN, 3, C2, float>, cudaFuncAttributeMaxDynamicSharedMemorySize, v2sm) == cudaSuccess && \
                               cudaFuncSetAttribute(down_gemm_v2<RT, DBN, 3, C2, __nv_bfloat16>, cudaFuncAttributeMaxDynamicSharedMemorySize, v2sm) == cudaSuccess; \
      if (!attr) return 3; \
      if constexpr (RT == 64 && UBN == 128) { \
        if (use_up_v2 && (I % 64 == 0)) pdl_launch((up_gemm_v2_64<C2>), dim3(dim3(I / 64, Gm)), dim3(256), v2sm, st, X, XS, W1, S1, W3, S3, I, rw, G, items, prow, hq, hs, topk, moe_swz); \
        else pdl_launch((up_gemm<RT, UBN, UNS, C2>), dim3(dim3(I / UBN, Gm)), dim3(256), usm, st, X, XS, W1, S1, W3, S3, I, rw, G, items, prow, hq, hs, topk, moe_swz); \
      } else { \
        pdl_launch((up_gemm<RT, UBN, UNS, C2>), dim3(dim3(I / UBN, Gm)), dim3(256), usm, st, X, XS, W1, S1, W3, S3, I, rw, G, items, prow, hq, hs, topk, moe_swz); \
      } \
      if (np > 1 || dg || RT != 64) { \
        for (int pc = 0; pc < np; ++pc) { \
          if (use_dn_v2) { \
            if (pb16) pdl_launch((down_gemm_v2<RT, DBN, 3, C2, __nv_bfloat16>), dim3(dim3(hn / DBN, Gm)), dim3(256), v2sm, st, hq, hs, W2, S2, I, G, items, (__nv_bfloat16*)outv, pc * hn, hn, moe_swz, b16_stcs); \
            else pdl_launch((down_gemm_v2<RT, DBN, 3, C2, float>), dim3(dim3(hn / DBN, Gm)), dim3(256), v2sm, st, hq, hs, W2, S2, I, G, items, out, pc * hn, hn, moe_swz, down_stcs); \
          } else { \
            if (pb16) pdl_launch((down_gemm<RT, DBN, DNS, C2, __nv_bfloat16>), dim3(dim3(hn / DBN, Gm)), dim3(256), dsm, st, hq, hs, W2, S2, I, G, items, (__nv_bfloat16*)outv, pc * hn, hn, moe_swz, 0); \
            else pdl_launch((down_gemm<RT, DBN, DNS, C2>), dim3(dim3(hn / DBN, Gm)), dim3(256), dsm, st, hq, hs, W2, S2, I, G, items, out, pc * hn, hn, moe_swz, down_stcs); \
          } \
          if (np > 1 && pb16) pdl_launch(combine_kernel<__nv_bfloat16>, dim3((unsigned)(((long long)R * (hn / 4) + 255) / 256)), dim3(256), 0, st, (const __nv_bfloat16*)outv, (const int*)pairmap, add, y, R, topk, pc * hn, hn); \
          else if (np > 1) pdl_launch(combine_kernel<float>, dim3((unsigned)(((long long)R * (hn / 4) + 255) / 256)), dim3(256), 0, st, (const float*)out, (const int*)pairmap, add, y, R, topk, pc * hn, hn); } } \
      else pdl_launch((down_mx<4, C2>), dim3(dim3(H / 128, Gm)), dim3(128), 0, st, hq, hs, W2, S2, I, G, items, out); } while (0)
    if (GR == 128) { if (down_ns == 3) MOE_GEMM(128, 64, 128, 3, 3); else MOE_GEMM(128, 64, 128, 3, 2); }
    else if (down_ns == 3) MOE_GEMM(64, 128, 128, 3, 3);
    else MOE_GEMM(64, 128, 128, 3, 2);
#undef MOE_GEMM
  } else if (GR == 32) {
    pdl_launch((up_mx<2, 1, C2>), dim3(dim3(I / 128, Gm)), dim3(128), 0, st, X, XS, W1, S1, W3, S3, I, rw, G, items, prow, hq, hs, topk);
    pdl_launch((down_mx<2, C2>), dim3(dim3(H / 128, Gm)), dim3(128), 0, st, hq, hs, W2, S2, I, G, items, out);
  } else {
    pdl_launch((up_mx<4, 1, C2>), dim3(dim3(I / 128, Gm)), dim3(128), 0, st, X, XS, W1, S1, W3, S3, I, rw, G, items, prow, hq, hs, topk);
    pdl_launch((down_mx<4, C2>), dim3(dim3(H / 128, Gm)), dim3(128), 0, st, hq, hs, W2, S2, I, G, items, out);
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
extern "C" int rs_lt_mxfp8(const void* aq, const void* as_, const void* w, const void* ws, void* y,
                           int M, int N, int K, int bf16out, cudaStream_t st);
extern "C" int rs_lt_mxfp8_grouped_q8(const void* aq, const void* as_, const void* w, const void* ws,
                                      void* yq, void* ysc, int M, int N, int K, int groups, int ld_out, cudaStream_t st);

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
  return M <= 256 ? launch_g4_out<2, 2, 2, 2, 4, 3>(aq, as_, w, ws, yq, ysc, M, N, K, st, groups, ld_out)
                  : launch_g4_out<2, 2, 2, 4, 8, 3>(aq, as_, w, ws, yq, ysc, M, N, K, st, groups, ld_out);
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
  static int done = 0;
  if (done) return 0;
  for (auto f : {fp8_gemv_mx<4, 1>, fp8_gemv_mx<4, 2>, fp8_gemv_mx<4, 4>, fp8_gemv_mx<4, 8>})
    if (cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, 92 * 1024)) return 4;
  for (auto f : {mxfp4_gemv_mx<2, 1, 1>, mxfp4_gemv_mx<2, 2, 1>, mxfp4_gemv_mx<2, 4, 1>, mxfp4_gemv_mx<2, 8, 1>})
    if (cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, 92 * 1024)) return 4;
  done = 1;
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
  if (job.kind && (job.T < 1 || job.T > 32 || (4 * job.D) % (hcj::SLICES * 2 * hcj::PTH))) return 1;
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
  if (m < 1 || m > 128 || k % 64 || n % 8) return 1;
  HcJob job = *jp;
  job.ctas = hcj::ctas(job.kind, job.T);
  if (job.kind && (m > 32 || job.T < 1 || job.T > 32 || (4 * job.D) % (hcj::SLICES * 2 * hcj::PTH))) return 1;
  if (m > 16 && !aq) return 1;   // (17..128 rows: always the quantized input from global memory)
  // split K 8 ways while every warp keeps >= 2 spans (cold weights, m = 1: wq_b 69.6 -> 67.2 us, wo_b 70.5 -> 67.7,
  // wq_a [1280 x 5120] 38.6 -> 32.3; DS41_GEMV_SPLIT forces S)
  static const int force = std::getenv("DS41_GEMV_SPLIT") ? std::atoi(std::getenv("DS41_GEMV_SPLIT")) : 0;
  static const bool wide_on = !(std::getenv("DS41_GEMV64") && std::getenv("DS41_GEMV64")[0] == '0');
  int S = 8;
  if (force > 0) S = force;
  else while (S > 1 && k / 64 / S < 2) S /= 2;
  const int sm = aq ? 0 : m * k + m * k / 32;
  if (sm > 48 * 1024 && ds41_fp8_gemv_mx_init()) return 4;
#define GEMV_MX(SS, T) pdl_launch((fp8_gemv_mx<4, SS, T>), dim3((n / 8 + 8 / SS - 1) / (8 / SS) + job.ctas), dim3(256), (size_t)sm, st, (const __nv_bfloat16*)x, (const uint8_t*)aq, (const uint8_t*)as_, (const uint8_t*)w, (const uint8_t*)ws, y, m, n, k, ob16, job)
#define GEMV_WIDE(SS, T, NT, MC, L2W) do { \
  const dim3 gr((m + 16 * T - 1) / (16 * T), (n / (8 * NT) + 8 / SS - 1) / (8 / SS)); \
  if (ob16) pdl_launch((fp8_gemv_mx_wide<true, SS, T, NT, MC, L2W>), gr, dim3(256), 0, st, (const uint8_t*)aq, (const uint8_t*)as_, (const uint8_t*)w, (const uint8_t*)ws, y, m, n, k); \
  else pdl_launch((fp8_gemv_mx_wide<false, SS, T, NT, MC, L2W>), gr, dim3(256), 0, st, (const uint8_t*)aq, (const uint8_t*)as_, (const uint8_t*)w, (const uint8_t*)ws, y, m, n, k); \
} while (0)
  if (m <= 16) { switch (S) { case 1: GEMV_MX(1, 1); break; case 2: GEMV_MX(2, 1); break; case 4: GEMV_MX(4, 1); break; default: GEMV_MX(8, 1); } }
  else if (m <= 32) {
    if (wide_on && !job.kind && (n % 32) == 0) {
      switch (S) { case 1: GEMV_WIDE(1, 2, 4, 2, false); break; case 2: GEMV_WIDE(2, 2, 4, 2, false); break; case 4: GEMV_WIDE(4, 2, 4, 2, false); break; default: GEMV_WIDE(8, 2, 4, 2, false); }
    } else {
      switch (S) { case 1: GEMV_MX(1, 2); break; case 2: GEMV_MX(2, 2); break; case 4: GEMV_MX(4, 2); break; default: GEMV_MX(8, 2); }
    }
  } else if ((n % 32) == 0) {
    if (m <= 64) { switch (S) { case 1: GEMV_WIDE(1, 4, 4, 1, false); break; case 2: GEMV_WIDE(2, 4, 4, 1, false); break; case 4: GEMV_WIDE(4, 4, 4, 1, false); break; default: GEMV_WIDE(8, 4, 4, 1, false); } }
    else { switch (S) { case 1: GEMV_WIDE(1, 4, 4, 1, true); break; case 2: GEMV_WIDE(2, 4, 4, 1, true); break; case 4: GEMV_WIDE(4, 4, 4, 1, true); break; default: GEMV_WIDE(8, 4, 4, 1, true); } }
  } else if ((n % 16) == 0) {
    if (m <= 64) { switch (S) { case 1: GEMV_WIDE(1, 4, 2, 2, false); break; case 2: GEMV_WIDE(2, 4, 2, 2, false); break; case 4: GEMV_WIDE(4, 4, 2, 2, false); break; default: GEMV_WIDE(8, 4, 2, 2, false); } }
    else { switch (S) { case 1: GEMV_WIDE(1, 4, 2, 2, true); break; case 2: GEMV_WIDE(2, 4, 2, 2, true); break; case 4: GEMV_WIDE(4, 4, 2, 2, true); break; default: GEMV_WIDE(8, 4, 2, 2, true); } }
  } else {
    switch (S) { case 1: GEMV_WIDE(1, 2, 1, 2, true); break; case 2: GEMV_WIDE(2, 2, 1, 2, true); break; case 4: GEMV_WIDE(4, 2, 1, 2, true); break; default: GEMV_WIDE(8, 2, 1, 2, true); }
  }
#undef GEMV_WIDE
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
  if (m < 1 || m > 128 || (k & 63) || (n & 7) || rpg <= 0 || (rpg & 7) || (xs & 31)) return 1;
  int S = 8;
  while (S > 1 && k / 64 / S < 2) S /= 2;
#define GEMV_MXG(UU, SS, TT) pdl_launch((fp8_gemv_mx_grouped_f32<UU, SS, TT>), dim3((n / 8 + 8 / SS - 1) / (8 / SS)), dim3(256), 0, st, (const uint8_t*)aq, (const uint8_t*)as_, (const uint8_t*)w, (const uint8_t*)ws, y, m, n, k, xs, rpg)
#define GEMV_MXGW(SS, TT, NT, MC, L2W) pdl_launch((fp8_gemv_mx_grouped_wide<SS, TT, NT, MC, L2W>), dim3((m + 16 * TT - 1) / (16 * TT), (n / (8 * NT) + 8 / SS - 1) / (8 / SS)), dim3(256), 0, st, (const uint8_t*)aq, (const uint8_t*)as_, (const uint8_t*)w, (const uint8_t*)ws, y, m, n, k, xs, rpg)
  if (m <= 16) { switch (S) { case 1: GEMV_MXG(4, 1, 1); break; case 2: GEMV_MXG(4, 2, 1); break; case 4: GEMV_MXG(4, 4, 1); break; default: GEMV_MXG(4, 8, 1); } }
  else if (m <= 32) {
    // MT=2 (17..32 rows, c4/c8 verify): U=2 cuts regs 168 -> 106 (2 CTAs/SM vs 1), 100% L0 bit-exact.
    switch (S) { case 1: GEMV_MXG(2, 1, 2); break; case 2: GEMV_MXG(2, 2, 2); break; case 4: GEMV_MXG(2, 4, 2); break; default: GEMV_MXG(2, 8, 2); }
  } else if ((rpg % 32) == 0 && (n % 32) == 0) {
    if (m <= 64) { switch (S) { case 1: GEMV_MXGW(1, 4, 4, 1, false); break; case 2: GEMV_MXGW(2, 4, 4, 1, false); break; case 4: GEMV_MXGW(4, 4, 4, 1, false); break; default: GEMV_MXGW(8, 4, 4, 1, false); } }
    else { switch (S) { case 1: GEMV_MXGW(1, 4, 4, 1, true); break; case 2: GEMV_MXGW(2, 4, 4, 1, true); break; case 4: GEMV_MXGW(4, 4, 4, 1, true); break; default: GEMV_MXGW(8, 4, 4, 1, true); } }
  } else if ((rpg % 16) == 0 && (n % 16) == 0) {
    if (m <= 64) { switch (S) { case 1: GEMV_MXGW(1, 4, 2, 2, false); break; case 2: GEMV_MXGW(2, 4, 2, 2, false); break; case 4: GEMV_MXGW(4, 4, 2, 2, false); break; default: GEMV_MXGW(8, 4, 2, 2, false); } }
    else { switch (S) { case 1: GEMV_MXGW(1, 4, 2, 2, true); break; case 2: GEMV_MXGW(2, 4, 2, 2, true); break; case 4: GEMV_MXGW(4, 4, 2, 2, true); break; default: GEMV_MXGW(8, 4, 2, 2, true); } }
  } else {
    switch (S) { case 1: GEMV_MXGW(1, 2, 1, 2, true); break; case 2: GEMV_MXGW(2, 2, 1, 2, true); break; case 4: GEMV_MXGW(4, 2, 1, 2, true); break; default: GEMV_MXGW(8, 2, 1, 2, true); }
  }
#undef GEMV_MXGW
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
int ds41_scatter_expert_slots_s2(const void* descs, int n,
                                 void* w1, void* d1, void* c1,
                                 void* w3, void* d3, void* c3,
                                 void* w2, void* d2, void* c2,
                                 size_t bw, size_t d1_b, size_t c1_b, size_t d2_b, size_t c2_b, cudaStream_t st) {
  if (n <= 0) return 0;
  if ((bw & 15) || (d1_b & 15) || (c1_b & 15) || (d2_b & 15) || (c2_b & 15)) return 1;
  const unsigned gx = n == 1 ? 128u : (n <= 4 ? 64u : 32u);
  scatter_expert_slots_s2_kernel<<<dim3(gx, (unsigned)n), 256, 0, st>>>(
      (const ExpertCopyDesc*)descs, n,
      (uint4*)w1, (uint4*)d1, (uint4*)c1,
      (uint4*)w3, (uint4*)d3, (uint4*)c3,
      (uint4*)w2, (uint4*)d2, (uint4*)c2,
      bw >> 4, d1_b >> 4, c1_b >> 4, d2_b >> 4, c2_b >> 4);
  return (int)cudaGetLastError();
}
// Lossless 2-bit S2 scale variant of ds41_moe_mx_slot: desc/code live in the per-slot GPU pool [S, ...],
// while the tiny global raw fallback tables (r1/r3/r2, ~1-2 MiB for all 15360 experts) stay permanently resident.
int ds41_moe_mx_slot_s2(const void* xq, const void* xs, int R, const int64_t* idx, const float* rw,
                        const void* w1, const void* d1, const void* c1, const void* r1,
                        const void* w3, const void* d3, const void* c3, const void* r3,
                        const void* w2, const void* d2, const void* c2, const void* r2,
                        const int32_t* slot_of_e, int I, const float* add, float* y, void* ws,
                        int topk, int E, int skip_combine, cudaStream_t st) {
  if (R < 1 || I % 128 != 0 || E > EMAX || topk < 1) return 1;
  const int P = R * topk, GR = gr_of(R, topk, E), Gm = gmax_of(R, topk, E);
  const int np = col_passes(R, topk, E), hn = H / np;
  if (skip_combine && np > 1) return 1;
  char* p = (char*)ws;
  int* G = (int*)p; p += al(16);
  Item* items = (Item*)p; p += al(sizeof(Item) * Gm);
  int* pairmap = (int*)p; p += al(4 * (size_t)P);
  int* prow = (int*)p; p += al(4 * (size_t)P);
  uint8_t* hq = (uint8_t*)p; p += al((size_t)P * I);
  uint8_t* hs = (uint8_t*)p; p += al((size_t)P * I / 32);
  float* out = (float*)p;
  // mode 2 leaves combine to the caller and appends to an earlier mode 1 workspace.
  if (skip_combine == 2) launch_group_kernel<true>(idx, P, GR, E, G, items, pairmap, prow, slot_of_e, st);
  else launch_group_kernel<false>(idx, P, GR, E, G, items, pairmap, prow, slot_of_e, st);
  const uint8_t *X = (const uint8_t*)xq, *XS = (const uint8_t*)xs;
  const ScaleV S1{ (const uint8_t*)r1, (const uint8_t*)c1, (const uint4*)d1 };
  const ScaleV S3{ (const uint8_t*)r3, (const uint8_t*)c3, (const uint4*)d3 };
  const ScaleV S2{ (const uint8_t*)r2, (const uint8_t*)c2, (const uint4*)d2 };
  const int lrc = moe_launch<true>(X, XS, R, rw, (const uint8_t*)w1, S1, (const uint8_t*)w3, S3, (const uint8_t*)w2, S2, I,
                                   add, y, topk, GR, Gm, np, hn, G, items, pairmap, prow, hq, hs, out, pair_b16(R, topk, E), st);
  if (lrc) return lrc;
  if (skip_combine || np > 1) return (int)cudaGetLastError();
  const long long n4 = (long long)R * (H / 4);
  if (pair_b16(R, topk, E)) pdl_launch(combine_kernel<__nv_bfloat16>, dim3((unsigned)((n4 + 255) / 256)), dim3(256), 0, st, (const __nv_bfloat16*)(const void*)out, (const int*)pairmap, add, y, R, topk, 0, H);
  else pdl_launch(combine_kernel<float>, dim3((unsigned)((n4 + 255) / 256)), dim3(256), 0, st, (const float*)out, (const int*)pairmap, add, y, R, topk, 0, H);
  return (int)cudaGetLastError();
}
// xq [R, H] E4M3 bytes + xs [R, H/32] UE8M0 (act_quant of x), idx / rw [R, topk], weights in the mx tile layout,
// slot_of_e: optional int32[E] indirection table into a global expert cache pool (nullptr = direct 0..E-1, uses g_s2;
// non-null = raw E8M0 scales in the cache pool), add [R, H] FP32 or null; y [R, H] FP32.
// skip_combine: everything but the final combine (ds41_moe_mx_combine runs it later, e.g. after the shared expert ran
// on a parallel stream)
int ds41_moe_mx_slot(const void* xq, const void* xs, int R, const int64_t* idx, const float* rw, const void* w1, const void* s1, const void* w3,
                     const void* s3, const void* w2, const void* s2, const int32_t* slot_of_e, int I, const float* add, float* y, void* ws,
                     int topk, int E, int skip_combine, cudaStream_t st) {
  if (R < 1 || I % 128 != 0 || E > EMAX || topk < 1) return 1;
  const int P = R * topk, GR = gr_of(R, topk, E), Gm = gmax_of(R, topk, E);
  const int np = col_passes(R, topk, E), hn = H / np;   // (column passes combine as they go)
  if (skip_combine && np > 1) return 1;
  char* p = (char*)ws;
  int* G = (int*)p; p += al(16);
  Item* items = (Item*)p; p += al(sizeof(Item) * Gm);
  int* pairmap = (int*)p; p += al(4 * (size_t)P);
  int* prow = (int*)p; p += al(4 * (size_t)P);
  uint8_t* hq = (uint8_t*)p; p += al((size_t)P * I);
  uint8_t* hs = (uint8_t*)p; p += al((size_t)P * I / 32);
  float* out = (float*)p;
  // mode 2 leaves combine to the caller and appends to an earlier mode 1 workspace.
  if (skip_combine == 2) launch_group_kernel<true>(idx, P, GR, E, G, items, pairmap, prow, slot_of_e, st);
  else launch_group_kernel<false>(idx, P, GR, E, G, items, pairmap, prow, slot_of_e, st);
  const uint8_t *X = (const uint8_t*)xq, *XS = (const uint8_t*)xs;
  const bool use_s2 = g_s2 && (slot_of_e == nullptr);
  const ScaleV S1 = scale_v(s1, use_s2, (long long)E * I / 8, H / 128), S3 = scale_v(s3, use_s2, (long long)E * I / 8, H / 128);
  const ScaleV S2 = scale_v(s2, use_s2, (long long)E * H / 8, I / 128);
  const int lrc = (use_s2 ? moe_launch<true> : moe_launch<false>)(X, XS, R, rw, (const uint8_t*)w1, S1, (const uint8_t*)w3, S3, (const uint8_t*)w2, S2, I,
                                                             add, y, topk, GR, Gm, np, hn, G, items, pairmap, prow, hq, hs, out, pair_b16(R, topk, E), st);
  if (lrc) return lrc;
  if (skip_combine || np > 1) return (int)cudaGetLastError();
  const long long n4 = (long long)R * (H / 4);
  if (pair_b16(R, topk, E)) pdl_launch(combine_kernel<__nv_bfloat16>, dim3((unsigned)((n4 + 255) / 256)), dim3(256), 0, st, (const __nv_bfloat16*)(const void*)out, (const int*)pairmap, add, y, R, topk, 0, H);
  else pdl_launch(combine_kernel<float>, dim3((unsigned)((n4 + 255) / 256)), dim3(256), 0, st, (const float*)out, (const int*)pairmap, add, y, R, topk, 0, H);
  return (int)cudaGetLastError();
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
