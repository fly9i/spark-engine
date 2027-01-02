// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// DeepSeek-V4.1-Flash sparse attention (docs/07 D4), semantics of ops.rs sparse_attn / kernel.py sparse_attn:
//   q [T, H, 512] BF16, kv pool [N, 512] BF16 (key = value), idx [T, K] Int64 (-1 = none), sink [H] FP32:
//   s = (q . kv[idx]) * scale (FP32), mx = max over valid (clamped to -1e30), p = exp(s - mx),
//   o = sum bf16(p) kv / (sum p + exp(sink - mx))  -> BF16.
// One CTA (8 warps) per query token, all its H <= 32 local heads at once (the KV rows are shared by the heads).
// Two passes over the gathered rows in tiles of 64 (shared memory): pass 1 the row maxima, pass 2 recomputes the same
// scores (same MMA sequence, bitwise equal), rounds p to BF16 exactly as the reference and accumulates PV and the
// denominator. No online rescaling, so p is rounded against the final maximum like the reference.
// Few tokens (decode, verify): the tiles are split over S CTAs per token (MODE 1: partial maxima; MODE 2: the global
// maximum from the partials, partial PV and denominators; finalize: sums the S partials in order and divides).
#include "ds41_pdl.cuh"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <cub/block/block_scan.cuh>
#include <cub/block/block_reduce.cuh>
#include "topk_select.cuh"

namespace {
constexpr int D = 512, DP = D + 8, TILE = 64, TP = TILE + 8, WARPS = 8;

__device__ __forceinline__ void mma(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
  const unsigned a = (unsigned)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void ldsm_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
  const unsigned a = (unsigned)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ uint32_t ld32(const __nv_bfloat16* p) { return *reinterpret_cast<const uint32_t*>(p); }
// Exact inverse RoPE (rd = 64) + act_quant32 (UE8M0 scale, E4M3 rounding, dequantized BF16) matching ds41_ops.cu rope_act_quant_kernel bit-for-bit.
__device__ __forceinline__ __nv_bfloat16 raq_quant_one(float v, float sc) {
  const float q = fminf(fmaxf(v / sc, -448.f), 448.f);
  const __nv_fp8_e4m3 f8(q);
  return __float2bfloat16(float(f8) * sc);
}
__device__ __forceinline__ unsigned raq_scale_eb(float amax) {
  const float a = fmaxf(amax, 1e-4f);
  const unsigned bits = __float_as_uint(a * (1.0f / 448.0f));
  return (unsigned)((int)((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0));
}
__device__ __forceinline__ uint8_t raq_byte_one(float v, float sc) {
  const float q = fminf(fmaxf(v / sc, -448.f), 448.f);
  return __nv_fp8_e4m3(q).__x;
}
__global__ void rope_cs_kernel(const int64_t* __restrict__ pos, const float* __restrict__ freqs, float2* __restrict__ out, int T) {
  const int t = blockIdx.x, j = threadIdx.x;
  if (t >= T || j >= 32) return;
  const float ang = __fmul_rn((float)pos[t], freqs[j]);
  out[(long long)t * 32 + j] = make_float2(cosf(ang), -sinf(ang));
}
// 16-byte asynchronous global -> shared copy (zero-filled when !valid): a thread's copies are all in flight at once
// (a plain load -> store loop waits for each load in turn: 16 serial round trips per 64-row tile)
__device__ __forceinline__ void cp16(void* dst, const void* src, bool valid) {
  const unsigned d = (unsigned)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(d), "l"(src), "r"(valid ? 16 : 0));
}
__device__ __forceinline__ void cp_wait_all() { asm volatile("cp.async.wait_all;\n" ::: "memory"); }
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
__device__ __forceinline__ void cp_wait1() { asm volatile("cp.async.wait_group 1;\n" ::: "memory"); }

constexpr int CKV_PACKED_BYTES = 288; // 512/2 nibbles + 512/16 E4M3 scales (16-byte aligned)
constexpr int IKV_PACKED_BYTES = 80;  // 128/2 nibbles + 128/32 UE8M0 scales + 12 pad (16-byte aligned for cp.async)
__device__ __forceinline__ float fp4_e2m1(unsigned nib) {
  static constexpr float LUT[16] = {
    0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
    -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f
  };
  return LUT[nib & 15u];
}
__device__ __forceinline__ uint4 unpack_ckv8(const uint8_t* row_bytes, int c) {
  const uint32_t nibs = *reinterpret_cast<const uint32_t*>(row_bytes + (c >> 1));
  __nv_fp8_e4m3 f8;
  f8.__x = row_bytes[256 + (c >> 4)];
  const float s = float(f8);
  const __nv_bfloat162 v0 = __floats2bfloat162_rn(fp4_e2m1(nibs) * s, fp4_e2m1(nibs >> 4) * s);
  const __nv_bfloat162 v1 = __floats2bfloat162_rn(fp4_e2m1(nibs >> 8) * s, fp4_e2m1(nibs >> 12) * s);
  const __nv_bfloat162 v2 = __floats2bfloat162_rn(fp4_e2m1(nibs >> 16) * s, fp4_e2m1(nibs >> 20) * s);
  const __nv_bfloat162 v3 = __floats2bfloat162_rn(fp4_e2m1(nibs >> 24) * s, fp4_e2m1(nibs >> 28) * s);
  uint4 out;
  out.x = *reinterpret_cast<const uint32_t*>(&v0);
  out.y = *reinterpret_cast<const uint32_t*>(&v1);
  out.z = *reinterpret_cast<const uint32_t*>(&v2);
  out.w = *reinterpret_cast<const uint32_t*>(&v3);
  return out;
}
__device__ __forceinline__ uint4 unpack_ckv8_hw(const uint8_t* row_bytes, int c) {
  const uint32_t nibs = *reinterpret_cast<const uint32_t*>(row_bytes + (c >> 1));
  const __half_raw hr = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)row_bytes[256 + (c >> 4)], __NV_E4M3);
  const __half2 sh2 = __half2half2(__half(hr));
  uint32_t h0, h1, h2, h3;
  asm("{ .reg .b8 b0, b1, b2, b3;\n"
      "  mov.b32 {b0, b1, b2, b3}, %4;\n"
      "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
      "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
      "  cvt.rn.f16x2.e2m1x2 %2, b2;\n"
      "  cvt.rn.f16x2.e2m1x2 %3, b3; }"
      : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3)
      : "r"(nibs));
  auto cvt = [&](uint32_t h) -> uint32_t {
    const __half2 prod = __hmul2(*reinterpret_cast<const __half2*>(&h), sh2);
    const float2 f = __half22float2(prod);
    const __nv_bfloat162 b2 = __float22bfloat162_rn(f);
    return *reinterpret_cast<const uint32_t*>(&b2);
  };
  uint4 out;
  out.x = cvt(h0);
  out.y = cvt(h1);
  out.z = cvt(h2);
  out.w = cvt(h3);
  return out;
}
static int g_pf_attn_stg_ov = -1;
static int g_pf_attn_hwdq_ov = -1;
static inline bool pf_attn_stg_on() {
  if (g_pf_attn_stg_ov >= 0) return g_pf_attn_stg_ov != 0;
  static const bool env = std::getenv("DS41_PF_ATTN_STG") && std::getenv("DS41_PF_ATTN_STG")[0] == '1';
  return env;
}
static inline bool pf_attn_hwdq_on() {
  if (g_pf_attn_hwdq_ov >= 0) return g_pf_attn_hwdq_ov != 0;
  static const bool env = std::getenv("DS41_PF_ATTN_HWDQ") && std::getenv("DS41_PF_ATTN_HWDQ")[0] == '1';
  return env;
}
__device__ __forceinline__ uint4 unpack_ikv8(const uint8_t* row_bytes, int c) {
  const uint32_t nibs = *reinterpret_cast<const uint32_t*>(row_bytes + (c >> 1));
  const float s = __uint_as_float((unsigned)row_bytes[64 + (c >> 5)] << 23);
  const __nv_bfloat162 v0 = __floats2bfloat162_rn(fp4_e2m1(nibs) * s, fp4_e2m1(nibs >> 4) * s);
  const __nv_bfloat162 v1 = __floats2bfloat162_rn(fp4_e2m1(nibs >> 8) * s, fp4_e2m1(nibs >> 12) * s);
  const __nv_bfloat162 v2 = __floats2bfloat162_rn(fp4_e2m1(nibs >> 16) * s, fp4_e2m1(nibs >> 20) * s);
  const __nv_bfloat162 v3 = __floats2bfloat162_rn(fp4_e2m1(nibs >> 24) * s, fp4_e2m1(nibs >> 28) * s);
  uint4 out;
  out.x = *reinterpret_cast<const uint32_t*>(&v0);
  out.y = *reinterpret_cast<const uint32_t*>(&v1);
  out.z = *reinterpret_cast<const uint32_t*>(&v2);
  out.w = *reinterpret_cast<const uint32_t*>(&v3);
  return out;
}
__device__ __forceinline__ uint32_t unpack_ikv2_sc(uint8_t byte, float s) {
  const __nv_bfloat162 v = __floats2bfloat162_rn(fp4_e2m1(byte) * s, fp4_e2m1(byte >> 4) * s);
  return *reinterpret_cast<const uint32_t*>(&v);
}

// The attention pool as up to three row ranges read in place: [0, na) a, [na, na + nb) b, the rest c. W > 0: the
// first W indices of every query are its sliding window (keys pos - W + 1 .. pos; a = the ring of the W latest committed
// keys by slot pos % W, b = the chunk's keys from position `start`), computed here; idx then holds only the remaining
// K - W indices per query.
// lo: window keys before position lo are not attended (SWA bounded replay truncates the window to the replayed
// segment; 0 = no truncation).
struct Pools { const __nv_bfloat16 *a, *b, *c; int na, nb; int W; long long start; const int64_t* pos; long long lo;
               int pipe = 0; int c_packed = 0; };

// CACHE (MODE 0, at most MAXT tiles): pass 1 keeps the warp's scores of every tile in registers, pass 2 uses them
// instead of recomputing q . k (the same values: computed once), so pass 2 only loads the tiles for P V.
// pipe (MODE 0 CACHE; prefill): every tile's rows resolved once up front (both passes), the tile
// buffer streamed in halves so the next tile loads while this one computes: pass 1 by column halves (the scores' k
// range [0, 256) then [256, 512)), pass 2 by row halves (P V's kk = 0, 16 then 32, 48). The same MMAs in the same
// order (the same bits); no room for a second tile buffer (one CTA per SM, 99 KB).
constexpr int MAXT = 10;
// MODE 3 (few tokens): the S CTAs of a token in one launch, synchronized twice through a per-token counter and
// generation (sense-reversing barrier; the launcher only uses it when every CTA can be resident at once): maxima, then
// partial PV and denominators, then each CTA finalizes heads s, s + S, ... exactly like attn_fin_kernel.
constexpr int MAXTOK = 16, MAXSPLIT = 16;
// Several sequences in one launch (MODE 3 only; decode / verify of a batch): every token its own pools, row of
// indices, key count and split count (the ones its sequence would get alone, so the result is the same bits);
// workspace slots per token MAXSPLIT apart.
struct Multi { Pools pl[MAXTOK]; const int64_t* idx[MAXTOK]; int K[MAXTOK]; int S[MAXTOK]; uint8_t anc[MAXTOK][16]; uint8_t is_tree[MAXTOK]; };
// MTP window attention (DS41_MTP_SINGLE_GRAPH): per-sequence window ring pointer and valid key count (<= W),
// written to device memory before replaying a single captured MTP body graph.
constexpr int MTP_MAX_B = 16, MAXBAR = 32;
struct MtpMidDesc { const __nv_bfloat16* win[MTP_MAX_B]; int nwin[MTP_MAX_B]; };
__device__ unsigned int g_bar_cnt[MAXBAR];
__device__ unsigned int g_bar_gen[MAXBAR];
__device__ __forceinline__ void token_barrier(int t, int S) {
  __threadfence();     // this CTA's partial results visible to the others
  __syncthreads();
  if (threadIdx.x == 0) {
    volatile unsigned int* gen = &g_bar_gen[t];
    const unsigned int g = *gen;
    __threadfence();
    if (atomicAdd(&g_bar_cnt[t], 1u) == (unsigned)S - 1) { g_bar_cnt[t] = 0; __threadfence(); atomicAdd(&g_bar_gen[t], 1u); }
    else while (*gen == g) __nanosleep(64);
    __threadfence();
  }
  __syncthreads();
}
// DEVM (with MULTI; DS41_MID_GRAPH): the rows' pools and index pointers come from a device copy of Multi passed in `idx`
// (rewritten before every replay of a captured graph), with each row's K and split count (the grid has MAXSPLIT splits)
template <int MT, int MODE, bool CACHE = false, bool MULTI = false, bool DEVM = false, bool MTP = false, bool RAQ = false>
__global__ __launch_bounds__(WARPS * 32, 1) void sparse_attn_kernel(const __nv_bfloat16* __restrict__ q, Pools pl0, const int64_t* __restrict__ idx, const float* __restrict__ sink, __nv_bfloat16* __restrict__ out, int H, int K0, float scale,
    float* __restrict__ pmx, float* __restrict__ pden, float* __restrict__ po, const __grid_constant__ Multi mt, int H_stride = 0, const float* __restrict__ freqs = nullptr,
    uint8_t* __restrict__ oq = nullptr, uint8_t* __restrict__ os = nullptr) {
  if (H_stride <= 0) H_stride = H;
  pdl_entry();
  extern __shared__ __align__(16) unsigned char smem[];
  __nv_bfloat16* kvs = reinterpret_cast<__nv_bfloat16*>(smem);          // [TILE][DP]
  __nv_bfloat16* qs = kvs + TILE * DP;                                    // [H][DP]
  __nv_bfloat16* ps = qs + H * DP;                                        // [32][TP]
  float* red = reinterpret_cast<float*>(ps + 32 * TP);                   // [WARPS][32]
  float* mxs = red + WARPS * 32;                                          // [32]
  __shared__ int rows_all[MAXT * TILE];   // pipe: the source rows of every tile; else rows[] of the current one
  int* const rows = rows_all;
  const int t = MODE == 3 ? blockIdx.y : blockIdx.x, sp_id = MODE == 3 ? blockIdx.x : blockIdx.y;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, qd = lane & 3;
  const Multi* const md = DEVM ? reinterpret_cast<const Multi*>(idx) : nullptr;
  const MtpMidDesc* const mtp_d = MTP ? reinterpret_cast<const MtpMidDesc*>(idx) : nullptr;
  const int mtp_b = MTP ? (t / K0) : 0;
  const int mtp_nwin = MTP ? mtp_d->nwin[mtp_b] : 0;
  Pools pl = MULTI ? (DEVM ? md->pl[t] : mt.pl[t]) : pl0;
  if constexpr (MTP) { pl.a = mtp_d->win[mtp_b]; pl.b = pl0.b + (long long)mtp_b * K0 * D; }
  const int mtp_r = MTP ? (t % K0) : 0;
  const int mtp_k_self = (MTP && pl.lo > 0 && mtp_r < (int)pl.lo) ? (mtp_r + 1)
                       : (MTP && pl.lo < 0 && mtp_r < (int)(-pl.lo)) ? (int)(-pl.lo) : K0;
  const int K = MTP ? (mtp_nwin + mtp_k_self) : (MULTI ? (DEVM ? md->K[t] : mt.K[t]) : K0);
  const int S = MULTI ? (DEVM ? md->S[t] : mt.S[t]) : MODE == 3 ? gridDim.x : gridDim.y;
  if (MULTI && sp_id >= S) return;                                       // (the grid has the batch's largest split)
  const int SS = MULTI ? MAXSPLIT : S;                                   // workspace slots per token
  const int K2 = K - pl.W;                                               // explicit indices per query
  const int64_t* ix = (MULTI || MTP) ? (DEVM ? md->idx[t] : mt.idx[t]) : idx + (long long)t * K2;
  const bool tree = MULTI && (DEVM ? md->is_tree[t] : mt.is_tree[t]);
  const uint8_t* const tanc = tree ? (DEVM ? md->anc[t] : mt.anc[t]) : nullptr;
  const long long pt = pl.W ? pl.pos[t] : 0;
  for (int i = threadIdx.x; i < H * D / 8; i += blockDim.x) {
    const int h = i / (D / 8), c = (i % (D / 8)) * 8;
    cp16(qs + h * DP + c, q + ((long long)t * H_stride + h) * D + c, true);
  }
  const int ntiles_all = (K + TILE - 1) / TILE, per = (ntiles_all + S - 1) / S;
  const int tl0 = MODE ? sp_id * per : 0, ntiles = MODE ? min(ntiles_all, tl0 + per) : ntiles_all;
  auto load_tile = [&](int tl) {
    if (threadIdx.x < TILE) {
      const int k = tl * TILE + threadIdx.x;
      int src = -1;
      if constexpr (MTP) {
        src = k < mtp_nwin ? k : (k < K ? pl.na + (k - mtp_nwin) : -1);
      } else if (k < pl.W) {   // window key k of the query: position pt - (W - 1) + k (ring slot, or the chunk row past the ring)
        const long long kp = pt - (pl.W - 1) + k;
        src = kp < 0 || kp < pl.lo ? -1 : kp >= pl.start ? (tree ? (int)tanc[(int)(kp - pl.start)] : (int)(kp - pl.start)) + pl.W : (int)(kp % pl.W);
      } else if (k < K) src = (int)ix[k - pl.W];
      rows[threadIdx.x] = src;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < TILE * D / 8; i += blockDim.x) {
      const int r = i / (D / 8), c = (i % (D / 8)) * 8;
      const int src = rows[r];
      if (src >= pl.na + pl.nb && pl.c_packed) {
        const uint8_t* prow = reinterpret_cast<const uint8_t*>(pl.c) + (long long)(src - pl.na - pl.nb) * CKV_PACKED_BYTES;
        *reinterpret_cast<uint4*>(kvs + r * DP + c) = unpack_ckv8(prow, c);
      } else {
        const __nv_bfloat16* row = src < 0 ? pl.a : src < pl.na ? pl.a + (long long)src * D : src < pl.na + pl.nb ? pl.b + (long long)(src - pl.na) * D
                                                                                                           : pl.c + (long long)(src - pl.na - pl.nb) * D;
        cp16(kvs + r * DP + c, row + c, src >= 0);
      }
    }
    cp_wait_all();     // (also the query rows on the first call)
    __syncthreads();
  };
  // scores of this warp's 8 tile rows (n8 tile `warp`) for all heads: s[m][0..3] (rows g / g+8 of m tile, cols 2qd, 2qd+1)
  auto scores = [&](float (&s)[MT][4]) {
    for (int m = 0; m < MT; ++m) for (int c = 0; c < 4; ++c) s[m][c] = 0.f;
    const __nv_bfloat16* kr = kvs + (warp * 8 + g) * DP + 2 * qd;
#pragma unroll 4
    for (int k0 = 0; k0 < D; k0 += 16) {
      const uint32_t b0 = ld32(kr + k0), b1 = ld32(kr + k0 + 8);
#pragma unroll
      for (int m = 0; m < MT; ++m) {
        const int h0 = m * 16 + g, h1 = h0 + 8;
        const uint32_t a0 = h0 < H ? ld32(qs + h0 * DP + k0 + 2 * qd) : 0u, a2 = h0 < H ? ld32(qs + h0 * DP + k0 + 8 + 2 * qd) : 0u;
        const uint32_t a1 = h1 < H ? ld32(qs + h1 * DP + k0 + 2 * qd) : 0u, a3 = h1 < H ? ld32(qs + h1 * DP + k0 + 8 + 2 * qd) : 0u;
        mma(s[m], a0, a1, a2, a3, b0, b1);
      }
    }
    for (int m = 0; m < MT; ++m) for (int c = 0; c < 4; ++c) s[m][c] *= scale;
  };
  const bool pipe = MODE == 0 && CACHE && pl.pipe;
  const int ntp = ntiles - tl0;   // pipe: tiles (<= MAXT)
  if (pipe) {
    for (int k = threadIdx.x; k < ntp * TILE; k += blockDim.x) {
      int src = -1;
      if constexpr (MTP) {
        src = k < mtp_nwin ? k : (k < K ? pl.na + (k - mtp_nwin) : -1);
      } else if (k < pl.W) {
        const long long kp = pt - (pl.W - 1) + k;
        src = kp < 0 || kp < pl.lo ? -1 : kp >= pl.start ? (tree ? (int)tanc[(int)(kp - pl.start)] : (int)(kp - pl.start)) + pl.W : (int)(kp % pl.W);
      } else if (k < K) src = (int)ix[k - pl.W];
      rows_all[k] = src;
    }
    __syncthreads();
  }
  // pipe: tile i's columns [256 h, 256 h + 256) of all rows (cols = true) or rows [32 h, 32 h + 32) (cols = false), one
  // group. 8 threads per row (128 contiguous bytes per instruction and row); a thread resolves its row's address once
  // (cols: rows tid / 8 and 32 + tid / 8, 4 chunks each; rows: row 32 h + tid / 8, 8 chunks).
  auto issue = [&](int i, int h, bool cols) {
    if (i < ntp) {
#pragma unroll
      for (int q = 0; q < (cols ? 2 : 1); ++q) {
        const int r = cols ? q * (TILE / 2) + (threadIdx.x >> 3) : h * (TILE / 2) + (threadIdx.x >> 3);
        const int src = rows_all[i * TILE + r];
        const int c0 = (cols ? h * (D / 2) : 0) + (threadIdx.x & 7) * 8;
        if (src >= pl.na + pl.nb && pl.c_packed) {
          const uint8_t* prow = reinterpret_cast<const uint8_t*>(pl.c) + (long long)(src - pl.na - pl.nb) * CKV_PACKED_BYTES;
#pragma unroll
          for (int e = 0; e < (cols ? 4 : 8); ++e)
            *reinterpret_cast<uint4*>(kvs + r * DP + c0 + e * 64) = unpack_ckv8(prow, c0 + e * 64);
        } else {
          const __nv_bfloat16* row = src < 0 ? pl.a : src < pl.na ? pl.a + (long long)src * D : src < pl.na + pl.nb ? pl.b + (long long)(src - pl.na) * D
                                                                                                             : pl.c + (long long)(src - pl.na - pl.nb) * D;
#pragma unroll
          for (int e = 0; e < (cols ? 4 : 8); ++e) cp16(kvs + r * DP + c0 + e * 64, row + c0 + e * 64, src >= 0);
        }
      }
    }
    cp_commit();   // (empty past the last tile: the waits stay "all but the newest group")
  };
  // ldmatrix x4 per 16 x 16 A block (lane's row m 16 + (lane & 15) of q, clamped to the last head: rows >= H only feed
  // the outputs of heads >= H, never stored), and per two k steps of the warp's 8 key rows for B: the same fragments as
  // scores' ld32s.
  auto scores_part = [&](float (&s)[MT][4], int k0b) {
    const __nv_bfloat16* kr = kvs + (warp * 8 + (lane & 7)) * DP + (lane >> 3) * 8;
    const __nv_bfloat16* qr[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) qr[m] = qs + min(m * 16 + (lane & 15), H - 1) * DP + (lane >> 4) * 8;
#pragma unroll 2
    for (int k0 = k0b; k0 < k0b + D / 2; k0 += 32) {
      uint32_t b0, b1, b2, b3;
      ldsm_x4(b0, b1, b2, b3, kr + k0);   // (k0, k0 + 8, k0 + 16, k0 + 24) of rows warp 8 + 0..7
#pragma unroll
      for (int m = 0; m < MT; ++m) {
        uint32_t a0, a1, a2, a3;
        ldsm_x4(a0, a1, a2, a3, qr[m] + k0);
        mma(s[m], a0, a1, a2, a3, b0, b1);
      }
#pragma unroll
      for (int m = 0; m < MT; ++m) {
        uint32_t a0, a1, a2, a3;
        ldsm_x4(a0, a1, a2, a3, qr[m] + k0 + 16);
        mma(s[m], a0, a1, a2, a3, b2, b3);
      }
    }
  };
  // ---- pass 1: maxima
  float mx[MT][2];
  for (int m = 0; m < MT; ++m) mx[m][0] = mx[m][1] = -INFINITY;
  float sc[CACHE ? MAXT : 1][MT][4];
  if (pipe) {
    issue(0, 0, true); issue(0, 1, true);   // (the query rows join the first group)
#pragma unroll
    for (int i = 0; i < MAXT; ++i) {
      if (i >= ntp) break;
      for (int m = 0; m < MT; ++m) for (int c = 0; c < 4; ++c) sc[i][m][c] = 0.f;
      cp_wait1(); __syncthreads();
      scores_part(sc[i], 0);
      __syncthreads();
      issue(i + 1, 0, true);
      cp_wait1(); __syncthreads();
      scores_part(sc[i], D / 2);
      for (int m = 0; m < MT; ++m) for (int c = 0; c < 4; ++c) sc[i][m][c] *= scale;
      const bool v0 = rows_all[i * TILE + warp * 8 + 2 * qd] >= 0, v1 = rows_all[i * TILE + warp * 8 + 2 * qd + 1] >= 0;
      for (int m = 0; m < MT; ++m) {
        if (v0) { mx[m][0] = fmaxf(mx[m][0], sc[i][m][0]); mx[m][1] = fmaxf(mx[m][1], sc[i][m][2]); }
        if (v1) { mx[m][0] = fmaxf(mx[m][0], sc[i][m][1]); mx[m][1] = fmaxf(mx[m][1], sc[i][m][3]); }
      }
      __syncthreads();
      if (i + 1 < ntp) issue(i + 1, 1, true);
    }
    cp_wait_all(); __syncthreads();
    if (ntp > 1) { issue(0, 0, false); issue(0, 1, false); }   // pass 2's first tile (one tile: still in the buffer)
  } else if (CACHE) {
#pragma unroll
    for (int i = 0; i < MAXT; ++i) {
      const int tl = tl0 + i;
      if (tl >= ntiles) break;
      load_tile(tl);
      scores(sc[i]);
      const bool v0 = rows[warp * 8 + 2 * qd] >= 0, v1 = rows[warp * 8 + 2 * qd + 1] >= 0;
      for (int m = 0; m < MT; ++m) {
        if (v0) { mx[m][0] = fmaxf(mx[m][0], sc[i][m][0]); mx[m][1] = fmaxf(mx[m][1], sc[i][m][2]); }
        if (v1) { mx[m][0] = fmaxf(mx[m][0], sc[i][m][1]); mx[m][1] = fmaxf(mx[m][1], sc[i][m][3]); }
      }
      __syncthreads();
    }
  }
  if (!CACHE && MODE != 2) for (int tl = tl0; tl < ntiles; ++tl) {
    load_tile(tl);
    float s[MT][4];
    for (int m = 0; m < MT; ++m) for (int c = 0; c < 4; ++c) s[m][c] = 0.f;
    scores_part(s, 0);
    scores_part(s, D / 2);
    for (int m = 0; m < MT; ++m) for (int c = 0; c < 4; ++c) s[m][c] *= scale;
    const bool v0 = rows[warp * 8 + 2 * qd] >= 0, v1 = rows[warp * 8 + 2 * qd + 1] >= 0;
    for (int m = 0; m < MT; ++m) {
      if (v0) { mx[m][0] = fmaxf(mx[m][0], s[m][0]); mx[m][1] = fmaxf(mx[m][1], s[m][2]); }
      if (v1) { mx[m][0] = fmaxf(mx[m][0], s[m][1]); mx[m][1] = fmaxf(mx[m][1], s[m][3]); }
    }
    __syncthreads();
  }
  for (int m = 0; m < MT; ++m)
    for (int hh = 0; hh < 2; ++hh) {
      float v = mx[m][hh];
      v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
      v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
      if (qd == 0) red[warp * 32 + m * 16 + hh * 8 + g] = v;
    }
  __syncthreads();
  if (threadIdx.x < 32) {
    float v = -INFINITY;
    if (MODE == 2) for (int sp = 0; sp < S; ++sp) v = fmaxf(v, pmx[((long long)t * SS + sp) * 32 + threadIdx.x]);
    else for (int w = 0; w < WARPS; ++w) v = fmaxf(v, red[w * 32 + threadIdx.x]);
    if (MODE == 1 || MODE == 3) pmx[((long long)t * SS + sp_id) * 32 + threadIdx.x] = v;
    mxs[threadIdx.x] = fmaxf(v, -1e30f);
  }
  if (MODE == 1) return;
  if (MODE == 3) {
    token_barrier(t, S);
    if (threadIdx.x < 32) {
      float v = -INFINITY;
      for (int sp = 0; sp < S; ++sp) v = fmaxf(v, __ldcg(&pmx[((long long)t * SS + sp) * 32 + threadIdx.x]));
      mxs[threadIdx.x] = fmaxf(v, -1e30f);
    }
  }
  __syncthreads();
  float mrow[MT][2];
  for (int m = 0; m < MT; ++m) { mrow[m][0] = mxs[m * 16 + g]; mrow[m][1] = mxs[m * 16 + 8 + g]; }
  // ---- pass 2: p, denominator, PV. Warp w accumulates output dims [64 w, 64 w + 64) (8 n8 tiles) of all heads.
  float o[MT][8][4];
  for (int m = 0; m < MT; ++m) for (int n = 0; n < 8; ++n) for (int c = 0; c < 4; ++c) o[m][n][c] = 0.f;
  float den[MT][2];
  for (int m = 0; m < MT; ++m) den[m][0] = den[m][1] = 0.f;
  // P V of rows [kb, kb + 32) of the tile in the buffer (p in ps)
  auto pv_part = [&](int kb) {
#pragma unroll
    for (int kk = kb; kk < kb + TILE / 2; kk += 16) {
      uint32_t a[MT][4];
      for (int m = 0; m < MT; ++m) ldsm_x4(a[m][0], a[m][1], a[m][2], a[m][3], ps + (m * 16 + (lane & 15)) * TP + kk + (lane >> 4) * 8);
#pragma unroll
      for (int n = 0; n < 8; n += 2) {
        const int n0 = warp * 64 + n * 8;
        uint32_t b0, b1, b2, b3;
        ldsm_x4_t(b0, b1, b2, b3, kvs + (kk + (lane & 15)) * DP + n0 + (lane >> 4) * 8);
        for (int m = 0; m < MT; ++m) { mma(o[m][n], a[m][0], a[m][1], a[m][2], a[m][3], b0, b1); mma(o[m][n + 1], a[m][0], a[m][1], a[m][2], a[m][3], b2, b3); }
      }
    }
  };
  if (pipe) {
#pragma unroll
    for (int i = 0; i < MAXT; ++i) {
      if (i >= ntp) break;
      const bool v0 = rows_all[i * TILE + warp * 8 + 2 * qd] >= 0, v1 = rows_all[i * TILE + warp * 8 + 2 * qd + 1] >= 0;
      for (int m = 0; m < MT; ++m)
        for (int hh = 0; hh < 2; ++hh) {
          const float p0 = v0 ? expf(sc[i][m][hh * 2] - mrow[m][hh]) : 0.f, p1 = v1 ? expf(sc[i][m][hh * 2 + 1] - mrow[m][hh]) : 0.f;
          den[m][hh] += p0 + p1;
          *reinterpret_cast<__nv_bfloat162*>(ps + (m * 16 + hh * 8 + g) * TP + warp * 8 + 2 * qd) = __floats2bfloat162_rn(p0, p1);
        }
      if (ntp > 1) cp_wait1();
      __syncthreads();
      pv_part(0);
      __syncthreads();
      if (ntp > 1) { issue(i + 1, 0, false); cp_wait1(); }
      __syncthreads();
      pv_part(TILE / 2);
      __syncthreads();
      if (ntp > 1 && i + 1 < ntp) issue(i + 1, 1, false);
    }
  } else
#pragma unroll
  for (int i = 0; i < (CACHE ? MAXT : ntiles - tl0); ++i) {
    const int tl = tl0 + i;
    if (CACHE && tl >= ntiles) break;
    if (!(CACHE && ntiles - tl0 == 1)) load_tile(tl);   // one cached tile: still in shared memory from pass 1
    float s[MT][4];
    if (CACHE) { for (int m = 0; m < MT; ++m) for (int c = 0; c < 4; ++c) s[m][c] = sc[CACHE ? i : 0][m][c]; }
    else {
      for (int m = 0; m < MT; ++m) for (int c = 0; c < 4; ++c) s[m][c] = 0.f;
      scores_part(s, 0);
      scores_part(s, D / 2);
      for (int m = 0; m < MT; ++m) for (int c = 0; c < 4; ++c) s[m][c] *= scale;
    }
    const bool v0 = rows[warp * 8 + 2 * qd] >= 0, v1 = rows[warp * 8 + 2 * qd + 1] >= 0;
    for (int m = 0; m < MT; ++m)
      for (int hh = 0; hh < 2; ++hh) {
        const float p0 = v0 ? expf(s[m][hh * 2] - mrow[m][hh]) : 0.f, p1 = v1 ? expf(s[m][hh * 2 + 1] - mrow[m][hh]) : 0.f;
        den[m][hh] += p0 + p1;
        *reinterpret_cast<__nv_bfloat162*>(ps + (m * 16 + hh * 8 + g) * TP + warp * 8 + 2 * qd) = __floats2bfloat162_rn(p0, p1);
      }
    __syncthreads();
    pv_part(0);
    pv_part(TILE / 2);
    __syncthreads();
  }
  // denominators: lanes of a quad, then warps (in order)
  for (int m = 0; m < MT; ++m)
    for (int hh = 0; hh < 2; ++hh) {
      float v = den[m][hh];
      v += __shfl_xor_sync(0xffffffffu, v, 1);
      v += __shfl_xor_sync(0xffffffffu, v, 2);
      if (qd == 0) red[warp * 32 + m * 16 + hh * 8 + g] = v;
    }
  __syncthreads();
  if (threadIdx.x < 32) {
    float v = 0.f;
    for (int w = 0; w < WARPS; ++w) v += red[w * 32 + threadIdx.x];
    const int h = threadIdx.x;
    if (MODE == 2 || MODE == 3) pden[((long long)t * SS + sp_id) * 32 + h] = v;
    else mxs[h] = h < H ? v + expf(sink[h] - mxs[h]) : 1.f;
  }
  __syncthreads();
  if (MODE == 2 || MODE == 3) {   // partial PV [t][split][h][512]
    for (int m = 0; m < MT; ++m)
      for (int hh = 0; hh < 2; ++hh) {
        const int h = m * 16 + hh * 8 + g;
        if (h >= H) continue;
        float* orow = po + (((long long)t * SS + sp_id) * H + h) * D + warp * 64 + 2 * qd;
        for (int n = 0; n < 8; ++n) *reinterpret_cast<float2*>(orow + n * 8) = make_float2(o[m][n][hh * 2], o[m][n][hh * 2 + 1]);
      }
    if (MODE == 2) return;
    // MODE 3: every split's parts written; this CTA finalizes heads sp_id, sp_id + S, ... (attn_fin_kernel's sums)
    token_barrier(t, S);
    // all threads over (head, column pair); every split's value loaded before the sums (S <= MAXSPLIT, in order)
    const int nh = (H - sp_id + S - 1) / S;
    if (threadIdx.x < nh) {
      const int h = sp_id + threadIdx.x * S;
      float pd[MAXSPLIT];
#pragma unroll
      for (int sp = 0; sp < MAXSPLIT; ++sp) pd[sp] = sp < S ? __ldcg(&pden[((long long)t * SS + sp) * 32 + h]) : 0.f;
      float den = 0.f;
#pragma unroll
      for (int sp = 0; sp < MAXSPLIT; ++sp) if (sp < S) den += pd[sp];
      red[threadIdx.x] = den + expf(sink[h] - mxs[h]);
    }
    __syncthreads();
    float cs3 = 1.f, sn3 = 0.f;
    if constexpr (RAQ && MODE == 3) {
      if (threadIdx.x >= 224) {
        const float ang = __fmul_rn((float)pl.pos[t], freqs[threadIdx.x - 224]);
        cs3 = cosf(ang); sn3 = -sinf(ang);
      }
    }
#pragma unroll 2
    for (int i = threadIdx.x; i < nh * (D / 2); i += blockDim.x) {
      const int j = i / (D / 2), d = (i % (D / 2)) * 2, h = sp_id + j * S;
      float2 v[MAXSPLIT];
#pragma unroll
      for (int sp = 0; sp < MAXSPLIT; ++sp) if (sp < S) v[sp] = __ldcg(reinterpret_cast<const float2*>(po + (((long long)t * SS + sp) * H + h) * D + d));
      float2 a = make_float2(0.f, 0.f);
#pragma unroll
      for (int sp = 0; sp < MAXSPLIT; ++sp) if (sp < S) { a.x += v[sp].x; a.y += v[sp].y; }
      const float den = red[j];
      const __nv_bfloat162 b2 = __floats2bfloat162_rn(a.x / den, a.y / den);
      if constexpr (!RAQ) {
        *reinterpret_cast<__nv_bfloat162*>(out + ((long long)t * H_stride + h) * D + d) = b2;
      } else {
        float v0 = __bfloat162float(__low2bfloat16(b2)), v1 = __bfloat162float(__high2bfloat16(b2));
        if (d >= 448) {
          const float r0 = __fsub_rn(__fmul_rn(v0, cs3), __fmul_rn(v1, sn3));
          const float r1 = __fadd_rn(__fmul_rn(v0, sn3), __fmul_rn(v1, cs3));
          v0 = __bfloat162float(__float2bfloat16(r0));
          v1 = __bfloat162float(__float2bfloat16(r1));
        }
        float am = fmaxf(fabsf(v0), fabsf(v1));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 8));
        const unsigned eb = raq_scale_eb(am);
        const float sc = __uint_as_float(eb << 23);
        if (oq) {
          *reinterpret_cast<uchar2*>(oq + ((long long)t * H_stride + h) * D + d) =
              make_uchar2(raq_byte_one(v0, sc), raq_byte_one(v1, sc));
          if ((d & 31) == 0) os[((long long)t * H_stride + h) * (D >> 5) + (d >> 5)] = (uint8_t)eb;
        } else {
          *reinterpret_cast<__nv_bfloat162*>(out + ((long long)t * H_stride + h) * D + d) =
              __halves2bfloat162(raq_quant_one(v0, sc), raq_quant_one(v1, sc));
        }
      }
    }
    return;
  }
  if constexpr (!RAQ) {
    for (int m = 0; m < MT; ++m)
      for (int hh = 0; hh < 2; ++hh) {
        const int h = m * 16 + hh * 8 + g;
        if (h >= H) continue;
        const float dn = mxs[h];
        __nv_bfloat16* orow = out + ((long long)t * H_stride + h) * D + warp * 64 + 2 * qd;
        for (int n = 0; n < 8; ++n)
          *reinterpret_cast<__nv_bfloat162*>(orow + n * 8) = __floats2bfloat162_rn(o[m][n][hh * 2] / dn, o[m][n][hh * 2 + 1] / dn);
      }
  } else {
    // Zero-spill SMEM epilogue: stage BF16 attention output into the dead kvs [H][DP] buffer,
    // then run coalesced half-warp inverse RoPE (from precomputed cs_tab: zero cosf/sinf -> STACK:0!) + act_quant32 -> out.
    for (int m = 0; m < MT; ++m)
      for (int hh = 0; hh < 2; ++hh) {
        const int h = m * 16 + hh * 8 + g;
        if (h >= H) continue;
        const float dn = mxs[h];
        __nv_bfloat16* srow = kvs + h * DP + warp * 64 + 2 * qd;
        for (int n = 0; n < 8; ++n)
          *reinterpret_cast<__nv_bfloat162*>(srow + n * 8) = __floats2bfloat162_rn(o[m][n][hh * 2] / dn, o[m][n][hh * 2 + 1] / dn);
      }
    __syncthreads();
    const int d = threadIdx.x * 2;
    const float2 csn = d >= 448 ? reinterpret_cast<const float2*>(freqs)[(long long)t * 32 + (threadIdx.x - 224)] : make_float2(1.f, 0.f);
    const float cs = csn.x, sn = csn.y;
    for (int h = 0; h < H; ++h) {
      const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(kvs + h * DP + d);
      float v0 = __bfloat162float(__low2bfloat16(b2)), v1 = __bfloat162float(__high2bfloat16(b2));
      if (d >= 448) {
        const float r0 = __fsub_rn(__fmul_rn(v0, cs), __fmul_rn(v1, sn));
        const float r1 = __fadd_rn(__fmul_rn(v0, sn), __fmul_rn(v1, cs));
        v0 = __bfloat162float(__float2bfloat16(r0));
        v1 = __bfloat162float(__float2bfloat16(r1));
      }
      float am = fmaxf(fabsf(v0), fabsf(v1));
      am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
      am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
      am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
      am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 8));
      const unsigned eb = raq_scale_eb(am);
      const float sc = __uint_as_float(eb << 23);
      if (oq) {
        *reinterpret_cast<uchar2*>(oq + ((long long)t * H_stride + h) * D + d) =
            make_uchar2(raq_byte_one(v0, sc), raq_byte_one(v1, sc));
        if ((d & 31) == 0) os[((long long)t * H_stride + h) * (D >> 5) + (d >> 5)] = (uint8_t)eb;
      } else {
        *reinterpret_cast<__nv_bfloat162*>(out + ((long long)t * H_stride + h) * D + d) =
            __halves2bfloat162(raq_quant_one(v0, sc), raq_quant_one(v1, sc));
      }
    }
  }
}

// out[t][h] = sum_s po[t][s][h] / (sum_s pden[t][s][h] + exp(sink[h] - mx)), mx = max_s pmx (clamped)
// (MULTI: the token's own split count, slots MAXSPLIT apart; DEVM: the split counts of the device Multi `md`)
template <bool MULTI = false, bool DEVM = false>
__global__ void attn_fin_kernel(const float* __restrict__ pmx, const float* __restrict__ pden, const float* __restrict__ po,
                                const float* __restrict__ sink, __nv_bfloat16* __restrict__ out, int H, int S0, const __grid_constant__ Multi mt,
                                const Multi* __restrict__ md, int H_stride = 0, const int64_t* __restrict__ pos = nullptr, const float* __restrict__ freqs = nullptr,
                                uint8_t* __restrict__ oq = nullptr, uint8_t* __restrict__ os = nullptr) {
  if (H_stride <= 0) H_stride = H;
  pdl_entry();
  const int t = blockIdx.x, h = blockIdx.y;
  const int S = MULTI ? (DEVM ? md->S[t] : mt.S[t]) : S0, SS = MULTI ? MAXSPLIT : S0;
  float mx = -INFINITY, den = 0.f;
  for (int sp = 0; sp < S; ++sp) { mx = fmaxf(mx, pmx[((long long)t * SS + sp) * 32 + h]); den += pden[((long long)t * SS + sp) * 32 + h]; }
  mx = fmaxf(mx, -1e30f);
  den += expf(sink[h] - mx);
  const int64_t* pos_ptr = MULTI ? (DEVM ? md->pl[t].pos : mt.pl[t].pos) : pos;
  for (int d = threadIdx.x * 2; d < D; d += blockDim.x * 2) {
    float2 a = make_float2(0.f, 0.f);
    for (int sp = 0; sp < S; ++sp) { const float2 v = *reinterpret_cast<const float2*>(po + (((long long)t * SS + sp) * H + h) * D + d); a.x += v.x; a.y += v.y; }
    const __nv_bfloat162 b2 = __floats2bfloat162_rn(a.x / den, a.y / den);
    if (!freqs) {
      *reinterpret_cast<__nv_bfloat162*>(out + ((long long)t * H_stride + h) * D + d) = b2;
    } else {
      float v0 = __bfloat162float(__low2bfloat16(b2)), v1 = __bfloat162float(__high2bfloat16(b2));
      if (d >= 448) {
        const float ang = __fmul_rn((float)pos_ptr[t], freqs[(d - 448) >> 1]);
        const float cs = cosf(ang), sn = -sinf(ang);
        const float r0 = __fsub_rn(__fmul_rn(v0, cs), __fmul_rn(v1, sn));
        const float r1 = __fadd_rn(__fmul_rn(v0, sn), __fmul_rn(v1, cs));
        v0 = __bfloat162float(__float2bfloat16(r0));
        v1 = __bfloat162float(__float2bfloat16(r1));
      }
      float am = fmaxf(fabsf(v0), fabsf(v1));
      am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
      am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
      am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
      am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 8));
      const unsigned eb = raq_scale_eb(am);
      const float sc = __uint_as_float(eb << 23);
      if (oq) {
        *reinterpret_cast<uchar2*>(oq + ((long long)t * H_stride + h) * D + d) =
            make_uchar2(raq_byte_one(v0, sc), raq_byte_one(v1, sc));
        if ((d & 31) == 0) os[((long long)t * H_stride + h) * (D >> 5) + (d >> 5)] = (uint8_t)eb;
      } else {
        *reinterpret_cast<__nv_bfloat162*>(out + ((long long)t * H_stride + h) * D + d) =
            __halves2bfloat162(raq_quant_one(v0, sc), raq_quant_one(v1, sc));
      }
    }
  }
}

// Indexer scores (model.py Indexer, the BF16 einsum): out[t][c] = bf16(sum_h bf16(relu(bf16(q[t][h] . k[c])) * w[t][h]))
// (FP32 head sum), -inf for c >= (pos[t] + 1) / ratio (not yet compressed for that query). 32 heads x 128 dims.
// grid (ceil(Tc / 64), T), 4 warps of 16 compressed rows; q of the token in shared memory.
// KT > 1 (index_score_kt): a CTA takes KT groups of 64 keys (group j at blockIdx.x * 64 KT + 64 j), q staged once for all
// of them and the key loads of the groups independent: the same per-key MMA sequence and epilogue (bitwise KT = 1)
template <int KT, bool KPACK = false>
__global__ __launch_bounds__(128) void index_score_kt(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ w, const int64_t* __restrict__ pos, int ratio, __nv_bfloat16* __restrict__ out, int Tc,
    const bool* __restrict__ cand) {
  constexpr int NH = 32, ID = 128, QP = ID + 8;
  __shared__ __align__(16) __nv_bfloat16 qs[NH * QP];
  const int t = blockIdx.y, lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, qd = lane & 3;
  for (int i = threadIdx.x; i < NH * ID / 8; i += blockDim.x) {
    const int h = i / (ID / 8), c = (i % (ID / 8)) * 8;
    *reinterpret_cast<uint4*>(qs + h * QP + c) = *reinterpret_cast<const uint4*>(q + ((long long)t * NH + h) * ID + c);
  }
  __syncthreads();
  const bool* cr = cand ? cand + (long long)t * Tc : nullptr;
  float wt[4][2];
#pragma unroll
  for (int n = 0; n < 4; ++n)
#pragma unroll
    for (int e = 0; e < 2; ++e) wt[n][e] = __bfloat162float(w[(long long)t * NH + n * 8 + 2 * qd + e]);
  const long long lens = (pos[t] + 1) / ratio;
#pragma unroll
  for (int j = 0; j < KT; ++j) {
    const int c0 = blockIdx.x * 64 * KT + j * 64 + warp * 16;
    if (c0 >= Tc) break;
    // candidate blocks (later index layers): a tile of 16 keys none of which is a candidate is -inf without scoring
    if (cr && !__any_sync(0xffffffffu, lane < 16 && c0 + lane < Tc && cr[c0 + lane])) {
      if (qd == 0) for (int hh = 0; hh < 2; ++hh) { const int c = c0 + g + hh * 8; if (c < Tc) out[(long long)t * Tc + c] = __float2bfloat16(-INFINITY); }
      continue;
    }
    const int r0 = min(c0 + g, Tc - 1), r1 = min(c0 + g + 8, Tc - 1);
    uint32_t a[ID / 16][4];
    if constexpr (KPACK) {
      const uint8_t* kp0 = reinterpret_cast<const uint8_t*>(k) + (long long)r0 * IKV_PACKED_BYTES;
      const uint8_t* kp1 = reinterpret_cast<const uint8_t*>(k) + (long long)r1 * IKV_PACKED_BYTES;
      const uint32_t s0w = *reinterpret_cast<const uint32_t*>(kp0 + 64);
      const uint32_t s1w = *reinterpret_cast<const uint32_t*>(kp1 + 64);
#pragma unroll
      for (int kk = 0; kk < ID; kk += 16) {
        const float sc0 = __uint_as_float(((s0w >> ((kk >> 5) * 8)) & 0xFFu) << 23);
        const float sc1 = __uint_as_float(((s1w >> ((kk >> 5) * 8)) & 0xFFu) << 23);
        const int b0 = (kk >> 1) + qd;
        a[kk / 16][0] = unpack_ikv2_sc(kp0[b0], sc0);
        a[kk / 16][1] = unpack_ikv2_sc(kp1[b0], sc1);
        a[kk / 16][2] = unpack_ikv2_sc(kp0[b0 + 4], sc0);
        a[kk / 16][3] = unpack_ikv2_sc(kp1[b0 + 4], sc1);
      }
    } else {
      const __nv_bfloat16* k0 = k + (long long)r0 * ID + 2 * qd;
      const __nv_bfloat16* k1 = k + (long long)r1 * ID + 2 * qd;
#pragma unroll
      for (int kk = 0; kk < ID; kk += 16) { a[kk / 16][0] = ld32(k0 + kk); a[kk / 16][1] = ld32(k1 + kk); a[kk / 16][2] = ld32(k0 + kk + 8); a[kk / 16][3] = ld32(k1 + kk + 8); }
    }
    float acc[4][4];
    for (int n = 0; n < 4; ++n) for (int c = 0; c < 4; ++c) acc[n][c] = 0.f;
#pragma unroll
    for (int kk = 0; kk < ID; kk += 16) {
#pragma unroll
      for (int n = 0; n < 4; ++n) {
        const __nv_bfloat16* qr = qs + (n * 8 + g) * QP + kk + 2 * qd;
        mma(acc[n], a[kk / 16][0], a[kk / 16][1], a[kk / 16][2], a[kk / 16][3], ld32(qr), ld32(qr + 8));
      }
    }
    float sum[2] = {0.f, 0.f};
    for (int n = 0; n < 4; ++n)
      for (int c = 0; c < 4; ++c) {
        const float v = fmaxf(__bfloat162float(__float2bfloat16(acc[n][c])), 0.f);
        sum[c >> 1] += __bfloat162float(__float2bfloat16(v * wt[n][c & 1]));
      }
    for (int hh = 0; hh < 2; ++hh) {
      sum[hh] += __shfl_xor_sync(0xffffffffu, sum[hh], 1);
      sum[hh] += __shfl_xor_sync(0xffffffffu, sum[hh], 2);
    }
    if (qd == 0) {
      for (int hh = 0; hh < 2; ++hh) {
        const int c = c0 + g + hh * 8;
        if (c < Tc) out[(long long)t * Tc + c] = (c >= lens || (cr && !cr[c])) ? __float2bfloat16(-INFINITY) : __float2bfloat16(sum[hh]);
      }
    }
  }
}
template <bool KPACK = false>
__global__ __launch_bounds__(128) void index_score_kernel(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ w, const int64_t* __restrict__ pos, int ratio, __nv_bfloat16* __restrict__ out, int Tc) {
  constexpr int NH = 32, ID = 128, QP = ID + 8;
  __shared__ __align__(16) __nv_bfloat16 qs[NH * QP];
  const int t = blockIdx.y, lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, qd = lane & 3;
  for (int i = threadIdx.x; i < NH * ID / 8; i += blockDim.x) {
    const int h = i / (ID / 8), c = (i % (ID / 8)) * 8;
    *reinterpret_cast<uint4*>(qs + h * QP + c) = *reinterpret_cast<const uint4*>(q + ((long long)t * NH + h) * ID + c);
  }
  __syncthreads();
  const int c0 = blockIdx.x * 64 + warp * 16;
  const int r0 = min(c0 + g, Tc - 1), r1 = min(c0 + g + 8, Tc - 1);
  const __nv_bfloat16* k0 = k + (long long)r0 * ID + 2 * qd;
  const __nv_bfloat16* k1 = k + (long long)r1 * ID + 2 * qd;
  const uint8_t* kp0 = reinterpret_cast<const uint8_t*>(k) + (long long)r0 * IKV_PACKED_BYTES;
  const uint8_t* kp1 = reinterpret_cast<const uint8_t*>(k) + (long long)r1 * IKV_PACKED_BYTES;
  const uint32_t s0w = KPACK ? *reinterpret_cast<const uint32_t*>(kp0 + 64) : 0u;
  const uint32_t s1w = KPACK ? *reinterpret_cast<const uint32_t*>(kp1 + 64) : 0u;
  float acc[4][4];
  for (int n = 0; n < 4; ++n) for (int c = 0; c < 4; ++c) acc[n][c] = 0.f;
#pragma unroll
  for (int kk = 0; kk < ID; kk += 16) {
    uint32_t a0, a1, a2, a3;
    if constexpr (KPACK) {
      const float sc0 = __uint_as_float(((s0w >> ((kk >> 5) * 8)) & 0xFFu) << 23);
      const float sc1 = __uint_as_float(((s1w >> ((kk >> 5) * 8)) & 0xFFu) << 23);
      const int b0 = (kk >> 1) + qd;
      a0 = unpack_ikv2_sc(kp0[b0], sc0);
      a1 = unpack_ikv2_sc(kp1[b0], sc1);
      a2 = unpack_ikv2_sc(kp0[b0 + 4], sc0);
      a3 = unpack_ikv2_sc(kp1[b0 + 4], sc1);
    } else {
      a0 = ld32(k0 + kk); a1 = ld32(k1 + kk); a2 = ld32(k0 + kk + 8); a3 = ld32(k1 + kk + 8);
    }
#pragma unroll
    for (int n = 0; n < 4; ++n) {
      const __nv_bfloat16* qr = qs + (n * 8 + g) * QP + kk + 2 * qd;
      mma(acc[n], a0, a1, a2, a3, ld32(qr), ld32(qr + 8));
    }
  }
  float sum[2] = {0.f, 0.f};
  for (int n = 0; n < 4; ++n)
    for (int c = 0; c < 4; ++c) {
      const int h = n * 8 + 2 * qd + (c & 1);
      const float v = fmaxf(__bfloat162float(__float2bfloat16(acc[n][c])), 0.f);
      sum[c >> 1] += __bfloat162float(__float2bfloat16(v * __bfloat162float(w[(long long)t * NH + h])));
    }
  for (int hh = 0; hh < 2; ++hh) {
    sum[hh] += __shfl_xor_sync(0xffffffffu, sum[hh], 1);
    sum[hh] += __shfl_xor_sync(0xffffffffu, sum[hh], 2);
  }
  if (qd == 0) {
    const long long lens = (pos[t] + 1) / ratio;
    for (int hh = 0; hh < 2; ++hh) {
      const int c = c0 + g + hh * 8;
      if (c < Tc) out[(long long)t * Tc + c] = c >= lens ? __float2bfloat16(-INFINITY) : __float2bfloat16(sum[hh]);
    }
  }
}

// Indexer scores for many query rows (prefill chunks): the same values as index_score_kernel (each element: the same
// MMA sequence over the 128 dims, the same BF16 roundings, the same 32-head summation order), but the compressed keys
// are shared: a CTA of 8 warps takes 8 query rows (warp = row, its 32 heads' q held as MMA B fragments in registers)
// and streams KS keys through shared memory in tiles of 64 (cp.async double buffer); co-resident CTAs (grid x = row
// groups) work on the same key range, so the keys come from DRAM about once instead of once per query row (prefill at
// 640k context: ~335 GB of key reads per index layer and chunk with one CTA column per row).
constexpr int IS_TILE = 64, IS_KS = 2048, IS_KP = 128 + 8;
template <bool KPACK = false>
__global__ __launch_bounds__(256) void index_score_tiled_kernel(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ w, const int64_t* __restrict__ pos, int ratio, __nv_bfloat16* __restrict__ out, int T, int Tc) {
  constexpr int NH = 32, ID = 128;
  __shared__ __align__(16) __nv_bfloat16 ks[2][IS_TILE * IS_KP];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, qd = lane & 3;
  const int t = blockIdx.x * 8 + warp;
  const bool live = t < T;
  const int tq = live ? t : T - 1;
  // B fragments of this row's q: [kk step][n tile][2]
  uint32_t bq[ID / 16][4][2];
#pragma unroll
  for (int kk = 0; kk < ID / 16; ++kk)
#pragma unroll
    for (int n = 0; n < 4; ++n) {
      const __nv_bfloat16* qr = q + ((long long)tq * NH + n * 8 + g) * ID + kk * 16 + 2 * qd;
      bq[kk][n][0] = ld32(qr); bq[kk][n][1] = ld32(qr + 8);
    }
  float wv[4][2];
#pragma unroll
  for (int n = 0; n < 4; ++n) for (int c = 0; c < 2; ++c) wv[n][c] = __bfloat162float(w[(long long)tq * NH + n * 8 + 2 * qd + c]);
  const long long lens = (pos[tq] + 1) / ratio;
  const int kb = blockIdx.y * IS_KS, ke = min(Tc, kb + IS_KS);
  const int ntiles = (ke - kb + IS_TILE - 1) / IS_TILE;
  auto load = [&](int tl, int buf) {
    if constexpr (KPACK) {
      // 64 keys x 80 B = 320 16-byte cp.async pieces (3.2x less DRAM than BF16, 100% async into ks[1]!)
      uint8_t* kp_dst = reinterpret_cast<uint8_t*>(ks[1]) + buf * (IS_TILE * IKV_PACKED_BYTES);
      constexpr int N16 = IKV_PACKED_BYTES / 16; // 5
      for (int i = threadIdx.x; i < IS_TILE * N16; i += blockDim.x) {
        const int r = i / N16, c16 = (i % N16) * 16;
        const int kr = min(kb + tl * IS_TILE + r, Tc - 1);
        cp16(kp_dst + r * IKV_PACKED_BYTES + c16, reinterpret_cast<const uint8_t*>(k) + (long long)kr * IKV_PACKED_BYTES + c16, true);
      }
    } else {
      // 64 keys x 256 bytes: 1024 16-byte pieces, 4 per thread; rows past Tc read row Tc - 1 (as the per-row kernel)
      for (int i = threadIdx.x; i < IS_TILE * ID / 8; i += blockDim.x) {
        const int r = i / (ID / 8), c = (i % (ID / 8)) * 8;
        const int kr = min(kb + tl * IS_TILE + r, Tc - 1);
        cp16(ks[buf] + r * IS_KP + c, k + (long long)kr * ID + c, true);
      }
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  };
  if (ntiles > 0) load(0, 0);
  for (int tl = 0; tl < ntiles; ++tl) {
    const int buf = tl & 1;
    if (tl + 1 < ntiles) { load(tl + 1, buf ^ 1); asm volatile("cp.async.wait_group 1;\n" ::: "memory"); }
    else asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    __syncthreads();
    if constexpr (KPACK) {
      const uint8_t* kp_src = reinterpret_cast<const uint8_t*>(ks[1]) + buf * (IS_TILE * IKV_PACKED_BYTES);
      for (int i = threadIdx.x; i < IS_TILE * ID / 8; i += blockDim.x) {
        const int r = i / (ID / 8), c = (i % (ID / 8)) * 8;
        *reinterpret_cast<uint4*>(ks[0] + r * IS_KP + c) = unpack_ikv8(kp_src + r * IKV_PACKED_BYTES, c);
      }
      __syncthreads();
    }
    const __nv_bfloat16* k_tile = ks[KPACK ? 0 : buf];
#pragma unroll 1
    for (int m = 0; m < IS_TILE / 16; ++m) {
      const __nv_bfloat16* k0 = k_tile + (m * 16 + g) * IS_KP + 2 * qd;
      const __nv_bfloat16* k1 = k0 + 8 * IS_KP;
      float acc[4][4];
      for (int n = 0; n < 4; ++n) for (int c = 0; c < 4; ++c) acc[n][c] = 0.f;
#pragma unroll
      for (int kk = 0; kk < ID / 16; ++kk) {
        const uint32_t a0 = ld32(k0 + kk * 16), a1 = ld32(k1 + kk * 16), a2 = ld32(k0 + kk * 16 + 8), a3 = ld32(k1 + kk * 16 + 8);
#pragma unroll
        for (int n = 0; n < 4; ++n) mma(acc[n], a0, a1, a2, a3, bq[kk][n][0], bq[kk][n][1]);
      }
      float sum[2] = {0.f, 0.f};
      for (int n = 0; n < 4; ++n)
        for (int c = 0; c < 4; ++c) {
          const float v = fmaxf(__bfloat162float(__float2bfloat16(acc[n][c])), 0.f);
          sum[c >> 1] += __bfloat162float(__float2bfloat16(v * wv[n][c & 1]));
        }
      for (int hh = 0; hh < 2; ++hh) {
        sum[hh] += __shfl_xor_sync(0xffffffffu, sum[hh], 1);
        sum[hh] += __shfl_xor_sync(0xffffffffu, sum[hh], 2);
      }
      if (live && qd == 0)
        for (int hh = 0; hh < 2; ++hh) {
          const int c = kb + tl * IS_TILE + m * 16 + g + hh * 8;
          if (c < ke) out[(long long)t * Tc + c] = c >= lens ? __float2bfloat16(-INFINITY) : __float2bfloat16(sum[hh]);
        }
    }
    __syncthreads();
  }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
__device__ __forceinline__ void mma_mxf4_k64(
    float* d,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint16_t bid_a,
    uint32_t sfb, uint16_t bid_b) {
  asm volatile(
    "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
      "r"(b0), "r"(b1),
      "r"(sfa), "h"(bid_a), "h"((uint16_t)0),
      "r"(sfb), "h"(bid_b), "h"((uint16_t)0));
}
#endif

// Native SM121 MXFP4 x MXFP4 tiled indexer (L1 mathematically exact: zero quantization loss, exact E2M1 x E2M1 x UE8M0
// products; only FP32 reduction order across K=128 differs from BF16 m16n8k16):
// Both Q [T, 32, 80] and K [Tc, 80] are physically packed E2M1 + UE8M0/32 (64B nibbles + 4B scales + 12B pad).
// Eliminates unpack_ikv8 and BF16 SMEM staging (10.2 KiB vs 34.8 KiB, 0 bank conflicts, 4x fewer MMAs, 0 spills).
// ROWS_PER_CTA = 1, 2, 4, 8 keeps all 8 warps active even for T = 1..4 decode rows.
template <int ROWS_PER_CTA, int M_TILE>
__global__ __launch_bounds__(256, 2) void index_score_tiled_mxf4_kernel(
    const uint8_t* __restrict__ q_pack, const uint8_t* __restrict__ k_pack,
    const __nv_bfloat16* __restrict__ w, const int64_t* __restrict__ pos,
    int ratio, __nv_bfloat16* __restrict__ out, int T, int Tc, int ks) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  constexpr int NH = 32;
  constexpr int WARPS_PER_ROW = 8 / ROWS_PER_CTA;
  constexpr int M_PER_WARP = (M_TILE / 16) / WARPS_PER_ROW;
  __shared__ __align__(16) uint8_t kp[2][M_TILE * IKV_PACKED_BYTES];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int g = lane >> 2, qd = lane & 3;
  const int w_row = warp / WARPS_PER_ROW, w_sub = warp % WARPS_PER_ROW;
  const int t = blockIdx.x * ROWS_PER_CTA + w_row;
  const bool live = t < T;
  const int tq = live ? t : T - 1;
  uint32_t bq[2][4][2];
  uint32_t sbq[4];
#pragma unroll
  for (int n = 0; n < 4; ++n) {
    const uint8_t* qr = q_pack + ((long long)tq * NH + n * 8 + g) * IKV_PACKED_BYTES;
    bq[0][n][0] = *reinterpret_cast<const uint32_t*>(qr + qd * 4);
    bq[0][n][1] = *reinterpret_cast<const uint32_t*>(qr + 16 + qd * 4);
    bq[1][n][0] = *reinterpret_cast<const uint32_t*>(qr + 32 + qd * 4);
    bq[1][n][1] = *reinterpret_cast<const uint32_t*>(qr + 48 + qd * 4);
    sbq[n]      = *reinterpret_cast<const uint32_t*>(qr + 64);
  }
  float wv[4][2];
#pragma unroll
  for (int n = 0; n < 4; ++n)
    for (int c = 0; c < 2; ++c)
      wv[n][c] = __bfloat162float(w[(long long)tq * NH + n * 8 + 2 * qd + c]);
  const long long lens = (pos[tq] + 1) / ratio;
  const int kb = blockIdx.y * ks, ke = min(Tc, kb + ks);
  // CTA-level causal skip: if every row in this CTA has lens <= kb, fill [kb, ke) with -inf and skip all k_pack loads & MMAs (100% L0 bit-exact).
  const int t0_cta = blockIdx.x * ROWS_PER_CTA;
  long long max_lens = 0;
#pragma unroll
  for (int rr = 0; rr < ROWS_PER_CTA; ++rr) {
    const int tr = t0_cta + rr;
    if (tr < T) {
      const long long lr = (pos[tr] + 1) / ratio;
      if (lr > max_lens) max_lens = lr;
    }
  }
  const __nv_bfloat16 neg_inf = __float2bfloat16(-INFINITY);
  if (kb >= max_lens) {
    const int n_cols = ke - kb;
    const int n_rows = min(ROWS_PER_CTA, T - t0_cta);
    const int total = n_rows * n_cols;
    for (int i = threadIdx.x; i < total; i += blockDim.x) {
      const int rr = i / n_cols, cc = i % n_cols;
      out[(long long)(t0_cta + rr) * Tc + kb + cc] = neg_inf;
    }
    return;
  }
  const int eff_ke = (int)min((long long)ke, max_lens);
  const int ntiles = (eff_ke - kb + M_TILE - 1) / M_TILE;
  auto load = [&](int tl, int buf) {
    uint8_t* dst = kp[buf];
    constexpr int N16 = IKV_PACKED_BYTES / 16;
    for (int i = threadIdx.x; i < M_TILE * N16; i += blockDim.x) {
      const int r = i / N16, c16 = (i % N16) * 16;
      const int kr = min(kb + tl * M_TILE + r, Tc - 1);
      cp16(dst + r * IKV_PACKED_BYTES + c16, k_pack + (long long)kr * IKV_PACKED_BYTES + c16, true);
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  };
  if (ntiles > 0) load(0, 0);
  for (int tl = 0; tl < ntiles; ++tl) {
    const int buf = tl & 1;
    if (tl + 1 < ntiles) { load(tl + 1, buf ^ 1); asm volatile("cp.async.wait_group 1;\n" ::: "memory"); }
    else asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    __syncthreads();
    if (live) {
      const uint8_t* kt = kp[buf];
      const int sfa_off = (g + 8 * (qd & 1)) * IKV_PACKED_BYTES + 64;
#pragma unroll
      for (int mi = 0; mi < M_PER_WARP; ++mi) {
        const int m = w_sub * M_PER_WARP + mi;
        const uint8_t* k0 = kt + (m * 16 + g) * IKV_PACKED_BYTES;
        const uint8_t* k1 = k0 + 8 * IKV_PACKED_BYTES;
        const uint32_t sfa = *reinterpret_cast<const uint32_t*>(kt + m * 16 * IKV_PACKED_BYTES + sfa_off);
        const uint32_t sfa0 = sfa & 0xFFFFu, sfa1 = sfa >> 16;
        float acc[4][4] = {{0.f}};
        {
          const uint32_t a0 = *reinterpret_cast<const uint32_t*>(k0 + qd * 4);
          const uint32_t a1 = *reinterpret_cast<const uint32_t*>(k1 + qd * 4);
          const uint32_t a2 = *reinterpret_cast<const uint32_t*>(k0 + 16 + qd * 4);
          const uint32_t a3 = *reinterpret_cast<const uint32_t*>(k1 + 16 + qd * 4);
#pragma unroll
          for (int n = 0; n < 4; ++n)
            mma_mxf4_k64(acc[n], a0, a1, a2, a3, bq[0][n][0], bq[0][n][1], sfa0, 0, sbq[n] & 0xFFFFu, 0);
        }
        {
          const uint32_t a0 = *reinterpret_cast<const uint32_t*>(k0 + 32 + qd * 4);
          const uint32_t a1 = *reinterpret_cast<const uint32_t*>(k1 + 32 + qd * 4);
          const uint32_t a2 = *reinterpret_cast<const uint32_t*>(k0 + 48 + qd * 4);
          const uint32_t a3 = *reinterpret_cast<const uint32_t*>(k1 + 48 + qd * 4);
#pragma unroll
          for (int n = 0; n < 4; ++n)
            mma_mxf4_k64(acc[n], a0, a1, a2, a3, bq[1][n][0], bq[1][n][1], sfa1, 0, sbq[n] >> 16, 0);
        }
        float sum[2] = {0.f, 0.f};
#pragma unroll
        for (int n = 0; n < 4; ++n)
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            const float v = fmaxf(__bfloat162float(__float2bfloat16(acc[n][c])), 0.f);
            sum[c >> 1] += __bfloat162float(__float2bfloat16(v * wv[n][c & 1]));
          }
        for (int hh = 0; hh < 2; ++hh) {
          sum[hh] += __shfl_xor_sync(0xffffffffu, sum[hh], 1);
          sum[hh] += __shfl_xor_sync(0xffffffffu, sum[hh], 2);
        }
        if (qd == 0) {
          for (int hh = 0; hh < 2; ++hh) {
            const int c = kb + tl * M_TILE + m * 16 + g + hh * 8;
            if (c < ke) out[(long long)t * Tc + c] = c >= lens ? neg_inf : __float2bfloat16(sum[hh]);
          }
        }
      }
    }
    __syncthreads();
  }
  const int tail_start = kb + ntiles * M_TILE;
  if (tail_start < ke) {
    const int n_cols = ke - tail_start;
    const int n_rows = min(ROWS_PER_CTA, T - t0_cta);
    const int total = n_rows * n_cols;
    for (int i = threadIdx.x; i < total; i += blockDim.x) {
      const int rr = i / n_cols, cc = i % n_cols;
      out[(long long)(t0_cta + rr) * Tc + tail_start + cc] = neg_inf;
    }
  }
#endif
}

// Compact candidate block scoring with native SM121 MXFP4 x MXFP4:
// cand_blocks [T, M] Int32 (sorted ascending block IDs, -1 = invalid) -> out_compact [T, M * blk_sz] BF16.
// Scores ONLY the <= 16,384 candidate keys per row (works for both Decode T=1..24 and Prefill T=1365).
constexpr int CB_TILE = 128, CB_KS = 512;
__global__ __launch_bounds__(256, 2) void index_score_cand_compact_mxf4_kernel(
    const uint8_t* __restrict__ q_pack, const uint8_t* __restrict__ k_pack,
    const __nv_bfloat16* __restrict__ w, const int64_t* __restrict__ pos, int ratio,
    const int32_t* __restrict__ cand_blocks, int M, int blk_sz,
    __nv_bfloat16* __restrict__ out_compact, int Tc, int cb_ks) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  constexpr int NH = 32;
  __shared__ __align__(16) uint8_t kp[2][CB_TILE * IKV_PACKED_BYTES];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int g = lane >> 2, qd = lane & 3;
  // Dispatch T along blockIdx.x so all T rows hit the same candidate slice concurrently in L2.
  const int t = blockIdx.x;
  const int Nc = M * blk_sz;
  const int kb = blockIdx.y * cb_ks, ke = min(Nc, kb + cb_ks);
  const int ntiles = (ke - kb + CB_TILE - 1) / CB_TILE;
  const bool pow2_blk = (blk_sz & (blk_sz - 1)) == 0;
  const int blk_shift = pow2_blk ? (__ffs(blk_sz) - 1) : 0;
  const int blk_mask = blk_sz - 1;
  uint32_t bq[2][4][2];
  uint32_t sbq[4];
#pragma unroll
  for (int n = 0; n < 4; ++n) {
    const uint8_t* qr = q_pack + ((long long)t * NH + n * 8 + g) * IKV_PACKED_BYTES;
    bq[0][n][0] = *reinterpret_cast<const uint32_t*>(qr + qd * 4);
    bq[0][n][1] = *reinterpret_cast<const uint32_t*>(qr + 16 + qd * 4);
    bq[1][n][0] = *reinterpret_cast<const uint32_t*>(qr + 32 + qd * 4);
    bq[1][n][1] = *reinterpret_cast<const uint32_t*>(qr + 48 + qd * 4);
    sbq[n]      = *reinterpret_cast<const uint32_t*>(qr + 64);
  }
  float wv[4][2];
#pragma unroll
  for (int n = 0; n < 4; ++n)
    for (int c = 0; c < 2; ++c)
      wv[n][c] = __bfloat162float(w[(long long)t * NH + n * 8 + 2 * qd + c]);
  const long long lens = (pos[t] + 1) / ratio;
  const int32_t* cb_row = cand_blocks + (long long)t * M;
  auto get_gid = [&](int cj) -> int32_t {
    if (cj >= ke) return -1;
    const int bi = pow2_blk ? (cj >> blk_shift) : (cj / blk_sz);
    const int bo = pow2_blk ? (cj & blk_mask) : (cj % blk_sz);
    const int32_t bid = __ldg(cb_row + bi);
    if (bid < 0) return -1;
    const long long k_idx = (long long)bid * blk_sz + bo;
    return (k_idx < (long long)Tc && k_idx < lens) ? (int32_t)k_idx : -1;
  };
  auto load = [&](int tl, int buf) {
    uint8_t* dst = kp[buf];
    constexpr int N16 = IKV_PACKED_BYTES / 16;
    const int base_cj = kb + tl * CB_TILE;
    for (int i = threadIdx.x; i < CB_TILE * N16; i += blockDim.x) {
      const int r = i / N16, c16 = (i % N16) * 16;
      const int32_t kr = get_gid(base_cj + r);
      cp16(dst + r * IKV_PACKED_BYTES + c16, k_pack + (long long)(kr >= 0 ? kr : 0) * IKV_PACKED_BYTES + c16, kr >= 0);
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  };
  if (ntiles > 0) load(0, 0);
  for (int tl = 0; tl < ntiles; ++tl) {
    const int buf = tl & 1;
    if (tl + 1 < ntiles) { load(tl + 1, buf ^ 1); asm volatile("cp.async.wait_group 1;\n" ::: "memory"); }
    else asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    __syncthreads();
    const uint8_t* kt = kp[buf];
    const int m = warp;
    const uint8_t* k0 = kt + (m * 16 + g) * IKV_PACKED_BYTES;
    const uint8_t* k1 = k0 + 8 * IKV_PACKED_BYTES;
    const uint32_t sfa = *reinterpret_cast<const uint32_t*>(kt + (m * 16 + g + 8 * (qd & 1)) * IKV_PACKED_BYTES + 64);
    float acc[4][4] = {{0.f}};
    {
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(k0 + qd * 4);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(k1 + qd * 4);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(k0 + 16 + qd * 4);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(k1 + 16 + qd * 4);
#pragma unroll
      for (int n = 0; n < 4; ++n)
        mma_mxf4_k64(acc[n], a0, a1, a2, a3, bq[0][n][0], bq[0][n][1], sfa & 0xFFFFu, 0, sbq[n] & 0xFFFFu, 0);
    }
    {
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(k0 + 32 + qd * 4);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(k1 + 32 + qd * 4);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(k0 + 48 + qd * 4);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(k1 + 48 + qd * 4);
#pragma unroll
      for (int n = 0; n < 4; ++n)
        mma_mxf4_k64(acc[n], a0, a1, a2, a3, bq[1][n][0], bq[1][n][1], sfa >> 16, 0, sbq[n] >> 16, 0);
    }
    float sum[2] = {0.f, 0.f};
#pragma unroll
    for (int n = 0; n < 4; ++n)
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const float v = fmaxf(__bfloat162float(__float2bfloat16(acc[n][c])), 0.f);
        sum[c >> 1] += __bfloat162float(__float2bfloat16(v * wv[n][c & 1]));
      }
    for (int hh = 0; hh < 2; ++hh) {
      sum[hh] += __shfl_xor_sync(0xffffffffu, sum[hh], 1);
      sum[hh] += __shfl_xor_sync(0xffffffffu, sum[hh], 2);
    }
    if (qd == 0) {
      for (int hh = 0; hh < 2; ++hh) {
        const int r = m * 16 + g + hh * 8;
        const int cj = kb + tl * CB_TILE + r;
        if (cj < ke) out_compact[(long long)t * Nc + cj] = get_gid(cj) < 0 ? __float2bfloat16(-INFINITY) : __float2bfloat16(sum[hh]);
      }
    }
    __syncthreads();
  }
#endif
}

// Fused BF16 block-max: out[t, b] = max_{j in [b*blk, min((b+1)*blk, Tc))} score[t, j] (zero FP32 cast/pad alloc).
__global__ void block_max_bf16_kernel(const __nv_bfloat16* __restrict__ score, int T, int Tc, int blk, int nb, __nv_bfloat16* __restrict__ out) {
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  const long long total = (long long)T * nb;
  if (idx >= total) return;
  const int t = (int)(idx / nb), b = (int)(idx % nb);
  const int c0 = b * blk, c1 = min(Tc, c0 + blk);
  const __nv_bfloat16* row = score + (long long)t * Tc;
  float mx = -INFINITY;
  if ((blk & 7) == 0 && (Tc & 7) == 0 && (((uintptr_t)score & 15u) == 0)) {
    for (int c = c0; c < c1; c += 8) {
      const uint4 u = *reinterpret_cast<const uint4*>(row + c);
      const unsigned w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w[e]));
        if (f.x > mx) mx = f.x;
        if (f.y > mx) mx = f.y;
      }
    }
  } else {
    for (int c = c0; c < c1; ++c) {
      const float v = __bfloat162float(row[c]);
      if (v > mx) mx = v;
    }
  }
  out[idx] = __float2bfloat16(mx);
}

// Mark each row's newest valid block `last = (lens[t] - 1) / blk` as +inf in-place before GPU topk.
__global__ void mark_last_block_bf16_kernel(__nv_bfloat16* __restrict__ bs, const int64_t* __restrict__ lens, int T, int nb, int blk) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= T) return;
  const long long l = lens[t];
  if (l > 0) {
    const long long last = (l - 1) / blk;
    if (last >= 0 && last < nb) bs[(long long)t * nb + last] = __float2bfloat16(INFINITY);
  }
}

// Map compact top-k indices [T, k] back to global pool indices (+ offset, -1 if invalid or >= lens).
__global__ void cand_map_idx_kernel(const int64_t* __restrict__ sel, const int32_t* __restrict__ cand_blocks,
                                    const int64_t* __restrict__ pos, int ratio, int T, int M, int blk_sz,
                                    int Tc, int k, long long offset, int64_t* __restrict__ out) {
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (long long)T * k) return;
  const int t = (int)(i / k);
  const long long ci = sel[i];
  const long long lens = (pos[t] + 1) / ratio;
  long long res = -1;
  if (ci >= 0) {
    const int b = (int)(ci / blk_sz);
    if (b < M) {
      const int32_t bid = cand_blocks[(long long)t * M + b];
      if (bid >= 0) {
        const long long gid = (long long)bid * blk_sz + (ci % blk_sz);
        if (gid < Tc && gid < lens) res = gid + offset;
      }
    }
  }
  out[i] = res;
}

// The indexer's selection (model.py: topk of the scores, then the indices in ascending order, as pool indices):
// out[t] = the k largest scores of row t (ties to the lower index) in ascending index order, + offset, -1 where the
// index >= (pos[t] + 1) / ratio. One CTA per row: two 8-bit radix passes over order-preserving 16-bit keys
// (topk_threshold) find the k-th largest key and how many of its equals to take, then block scans in index order place the selected indices
// (replaces topk + sort + add + compare + masked_fill: 5+ launches, the sort alone ~22 us).
constexpr int TK_THREADS = 1024;
__device__ __forceinline__ unsigned tk_key(__nv_bfloat16 v) {
  const unsigned b = __bfloat16_as_ushort(v);
  return (b & 0x8000u) ? (~b & 0xFFFFu) : (b | 0x8000u);
}
#include "ds41_topk_resident.cuh"
__global__ __launch_bounds__(TK_THREADS) void topk_idx_kernel(const __nv_bfloat16* __restrict__ score, const int64_t* __restrict__ pos, int ratio,
                                                             int Tc, int k, long long offset, int64_t* __restrict__ out) {
  pdl_entry();
  typedef cub::BlockScan<int, TK_THREADS> Scan;
  __shared__ typename Scan::TempStorage tmp;
  __shared__ TopkSelectSmem ts;
  __shared__ int s_carry[2];
  const int t = blockIdx.x;
  const __nv_bfloat16* row = score + (long long)t * Tc;
  const long long lens = (pos[t] + 1) / ratio;
  // the k-th largest key and how many of its equals to take after all larger ones (shared with GLM's DSA top-k)
  unsigned thr; int need_i;
  topk_threshold<2, TK_THREADS>(ts, [&](int i) { return tk_key(row[i]); }, Tc, k, 0, 0u, thr, need_i);
  const unsigned need = (unsigned)need_i;
  if (threadIdx.x == 0) { s_carry[0] = 0; s_carry[1] = 0; }
  __syncthreads();
  for (int c0 = 0; c0 < Tc; c0 += blockDim.x) {
    const int i = c0 + threadIdx.x;
    const unsigned key = i < Tc ? tk_key(row[i]) : 0u;
    const int eq = i < Tc && key == thr, gt = i < Tc && key > thr;
    if (__syncthreads_count(eq | gt) == 0) continue;   // (long rows: most chunks hold no selected key)
    int eqr, eqt;
    Scan(tmp).ExclusiveSum(eq, eqr, eqt);
    __syncthreads();
    const int sel = gt || (eq && (unsigned)(s_carry[0] + eqr) < need);
    int sr, st;
    Scan(tmp).ExclusiveSum(sel, sr, st);
    if (sel) out[(long long)t * k + s_carry[1] + sr] = i >= lens ? -1 : (long long)i + offset;
    __syncthreads();
    if (threadIdx.x == 0) { s_carry[0] += eqt; s_carry[1] += st; }
    __syncthreads();
  }
}


// ---- Single-pass Online FlashAttention (DS41_ATTN_ONLINE=1, engineering-lossless L1; MODE 0 prefill, TP2 & TP3):
// Double-buffered kvs[2][32][DP] (ZERO extra SMEM, 100% cp.async overlap with QK + Softmax + PV).
// MT==2 (256 threads, 8 warps): 2 head-tiles (wm=warp>>2) x 4 key-tiles (wn=warp&3, 8 keys each = 32 keys), ZERO split-K SMEM!
// MT==1 (128 threads, 4 warps): 1 head-tile (wm=0) x 4 key-tiles (wn=warp, 8 keys each = 32 keys), ZERO split-K SMEM!
// Every warp computes 4-way running max & alpha in registers -> only 3 __syncthreads() per 32-key tile, zero warp-0 bottleneck.
constexpr int OTILE = 32, OTP = OTILE + 8;
template <int MT, bool RAQ, bool DOUBLE_BUF = true, bool PACKED_STG = false, bool HWDQ = false>
__global__ __launch_bounds__(MT * 128, 1) void sparse_attn_online_kernel(
    const __nv_bfloat16* __restrict__ q, Pools pl, const int64_t* __restrict__ idx,
    const float* __restrict__ sink, __nv_bfloat16* __restrict__ out,
    int H, int K, float scale, int H_stride, const float* __restrict__ freqs,
    uint8_t* __restrict__ oq = nullptr, uint8_t* __restrict__ os = nullptr) {
  constexpr int OW = MT * 4;           // 8 warps for MT=2, 4 warps for MT=1
  constexpr int NTH = OW * 32;         // 256 for MT=2, 128 for MT=1
  constexpr int ON = 64 / OW;          // n8 output tiles per warp in PV: 8 for MT=2 (64 dims), 16 for MT=1 (128 dims)
  constexpr int KV_ROWS = DOUBLE_BUF ? TILE : OTILE;
  if (H_stride <= 0) H_stride = H;
  pdl_entry();
  extern __shared__ __align__(16) unsigned char smem[];
  __nv_bfloat16* kvs0 = reinterpret_cast<__nv_bfloat16*>(smem);            // [2 or 1][OTILE][DP]
  __nv_bfloat16* qs = kvs0 + KV_ROWS * DP;                                 // [H][DP]
  __nv_bfloat16* ps = qs + H * DP;                                         // [32][OTP]
  float* red = reinterpret_cast<float*>(ps + 32 * (DOUBLE_BUF ? TP : OTP)); // [WARPS][32]
  float* mxs = red + WARPS * 32;                                           // [32]
  uint8_t* pstg0 = PACKED_STG ? reinterpret_cast<uint8_t*>(mxs + 32) : nullptr; // [2][OTILE][288] (16B aligned)
  __shared__ int rows2[2][OTILE];
  __shared__ float den_s[32];

  const int t = blockIdx.x;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, qd = lane & 3;
  const int wn = warp & 3, wm = warp >> 2;
  const int K2 = K - pl.W;
  const int64_t* ix = idx + (long long)t * K2;
  const long long pt = pl.W ? pl.pos[t] : 0;

  for (int i = threadIdx.x; i < H * D / 8; i += NTH) {
    const int h = i / (D / 8), c = (i % (D / 8)) * 8;
    cp16(qs + h * DP + c, q + ((long long)t * H_stride + h) * D + c, true);
  }
  if (threadIdx.x < 32) { mxs[threadIdx.x] = -INFINITY; den_s[threadIdx.x] = 0.f; }

  const int ntiles = (K + OTILE - 1) / OTILE;
  const int wtiles = PACKED_STG ? (pl.W / OTILE) : 0;
  auto resolve_rows = [&](int tl, int buf) {
    if (threadIdx.x < OTILE) {
      const int k = tl * OTILE + threadIdx.x;
      int src = -1;
      if (k < pl.W) {
        const long long kp = pt - (pl.W - 1) + k;
        src = kp < 0 || kp < pl.lo ? -1 : kp >= pl.start ? (int)(kp - pl.start) + pl.W : (int)(kp % pl.W);
      } else if (k < K) {
        src = (int)ix[k - pl.W];
      }
      rows2[buf][threadIdx.x] = src;
    }
  };
  auto issue_tile = [&](int buf) {
    __nv_bfloat16* kb = kvs0 + buf * OTILE * DP;
    const int lane_r = threadIdx.x & 7;
    if constexpr (NTH == 256) {
      const int r = threadIdx.x >> 3;         // 0..31 (8 threads per row)
      const int c0 = lane_r * 8;
      const int src = rows2[buf][r];
      if (src >= pl.na + pl.nb && pl.c_packed) {
        // 100% async cp16 of 288 B packed ckv into row tail [752..1040) (18 x 16B = 2-3 cp16/thread vs 8 for BF16!)
        const uint8_t* prow = reinterpret_cast<const uint8_t*>(pl.c) + (long long)(src - pl.na - pl.nb) * CKV_PACKED_BYTES;
        uint8_t* tail = reinterpret_cast<uint8_t*>(kb + r * DP) + 752;
        cp16(tail + lane_r * 16, prow + lane_r * 16, true);
        cp16(tail + (lane_r + 8) * 16, prow + (lane_r + 8) * 16, true);
        if (lane_r < 2) cp16(tail + (lane_r + 16) * 16, prow + (lane_r + 16) * 16, true);
      } else {
        const __nv_bfloat16* row = src < 0 ? pl.a : src < pl.na ? pl.a + (long long)src * D
                                 : src < pl.na + pl.nb ? pl.b + (long long)(src - pl.na) * D
                                 : pl.c + (long long)(src - pl.na - pl.nb) * D;
#pragma unroll
        for (int e = 0; e < 8; ++e) cp16(kb + r * DP + c0 + e * 64, row + c0 + e * 64, src >= 0);
      }
    } else {
      // 128 threads: 8 threads per row, 2 rows per pass
#pragma unroll
      for (int rp = 0; rp < 2; ++rp) {
        const int r = rp * 16 + (threadIdx.x >> 3);
        const int c0 = lane_r * 8;
        const int src = rows2[buf][r];
        if (src >= pl.na + pl.nb && pl.c_packed) {
          const uint8_t* prow = reinterpret_cast<const uint8_t*>(pl.c) + (long long)(src - pl.na - pl.nb) * CKV_PACKED_BYTES;
          uint8_t* tail = reinterpret_cast<uint8_t*>(kb + r * DP) + 752;
          cp16(tail + lane_r * 16, prow + lane_r * 16, true);
          cp16(tail + (lane_r + 8) * 16, prow + (lane_r + 8) * 16, true);
          if (lane_r < 2) cp16(tail + (lane_r + 16) * 16, prow + (lane_r + 16) * 16, true);
        } else {
          const __nv_bfloat16* row = src < 0 ? pl.a : src < pl.na ? pl.a + (long long)src * D
                                   : src < pl.na + pl.nb ? pl.b + (long long)(src - pl.na) * D
                                   : pl.c + (long long)(src - pl.na - pl.nb) * D;
#pragma unroll
          for (int e = 0; e < 8; ++e) cp16(kb + r * DP + c0 + e * 64, row + c0 + e * 64, src >= 0);
        }
      }
    }
    cp_commit();
  };
  auto issue_packed_stg = [&](int pbuf, int rbuf) {
    if constexpr (PACKED_STG) {
      uint8_t* stg = pstg0 + pbuf * OTILE * CKV_PACKED_BYTES;
      const int lane_r = threadIdx.x & 7;
      const int r = threadIdx.x >> 3;
      const int src = rows2[rbuf][r];
      if (src >= pl.na + pl.nb) {
        const uint8_t* prow = reinterpret_cast<const uint8_t*>(pl.c) + (long long)(src - pl.na - pl.nb) * CKV_PACKED_BYTES;
        uint8_t* dst = stg + r * CKV_PACKED_BYTES;
        cp16(dst + lane_r * 16, prow + lane_r * 16, true);
        cp16(dst + (lane_r + 8) * 16, prow + (lane_r + 8) * 16, true);
        if (lane_r < 2) cp16(dst + (lane_r + 16) * 16, prow + (lane_r + 16) * 16, true);
      }
      cp_commit();
    }
  };
  auto unpack_packed_stg = [&](int pbuf, int rbuf) {
    if constexpr (PACKED_STG) {
      const uint8_t* stg = pstg0 + pbuf * OTILE * CKV_PACKED_BYTES;
      const int c0 = (threadIdx.x & 7) * 8;
      const int r = threadIdx.x >> 3;
      const int src = rows2[rbuf][r];
      if (src >= pl.na + pl.nb) {
        const uint8_t* prow = stg + r * CKV_PACKED_BYTES;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const uint4 v = HWDQ ? unpack_ckv8_hw(prow, c0 + e * 64) : unpack_ckv8(prow, c0 + e * 64);
          *reinterpret_cast<uint4*>(kvs0 + r * DP + c0 + e * 64) = v;
        }
      } else if (src < 0) {
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
        for (int e = 0; e < 8; ++e) *reinterpret_cast<uint4*>(kvs0 + r * DP + c0 + e * 64) = z;
      } else {
        const __nv_bfloat16* row = src < pl.na ? pl.a + (long long)src * D : pl.b + (long long)(src - pl.na) * D;
#pragma unroll
        for (int e = 0; e < 8; ++e)
          *reinterpret_cast<uint4*>(kvs0 + r * DP + c0 + e * 64) = *reinterpret_cast<const uint4*>(row + c0 + e * 64);
      }
    }
  };
  auto unpack_tile = [&](int buf) {
    __nv_bfloat16* kb = kvs0 + buf * OTILE * DP;
    const int c0 = (threadIdx.x & 7) * 8;
    constexpr int RPASS = (NTH == 256) ? 1 : 2;
#pragma unroll
    for (int rp = 0; rp < RPASS; ++rp) {
      const int r = rp * 16 + (threadIdx.x >> 3);
      const bool need = rows2[buf][r] >= pl.na + pl.nb;
      uint4 vals[8];
      if (need) {
        const uint8_t* tail = reinterpret_cast<const uint8_t*>(kb + r * DP) + 752;
#pragma unroll
        for (int e = 0; e < 8; ++e) vals[e] = HWDQ ? unpack_ckv8_hw(tail, c0 + e * 64) : unpack_ckv8(tail, c0 + e * 64);
      }
      __syncwarp();
      if (need) {
#pragma unroll
        for (int e = 0; e < 8; ++e) *reinterpret_cast<uint4*>(kb + r * DP + c0 + e * 64) = vals[e];
      }
    }
  };

  if (ntiles > 0) {
    resolve_rows(0, 0);
    __syncthreads();
    issue_tile(0);
  }

  const __nv_bfloat16* qrw = qs + min(wm * 16 + (lane & 15), H - 1) * DP + (lane >> 4) * 8;

  float o[MT][ON][4];
#pragma unroll
  for (int m = 0; m < MT; ++m)
#pragma unroll
    for (int n = 0; n < ON; ++n)
#pragma unroll
      for (int c = 0; c < 4; ++c) o[m][n][c] = 0.f;

  float m_reg[MT][2];
#pragma unroll
  for (int m = 0; m < MT; ++m) { m_reg[m][0] = -INFINITY; m_reg[m][1] = -INFINITY; }

  for (int tl = 0; tl < ntiles; ++tl) {
    const int cur = DOUBLE_BUF ? (tl & 1) : 0;
    const int nxt = cur ^ 1;
    const int rcur = DOUBLE_BUF ? cur : (PACKED_STG && tl >= wtiles ? (((tl - wtiles) & 1) ^ 1) : 0);
    if constexpr (DOUBLE_BUF) {
      cp_wait_all();
      if (tl + 1 < ntiles) resolve_rows(tl + 1, nxt);
      __syncthreads();
      if (tl + 1 < ntiles) issue_tile(nxt);
      if (pl.c_packed) { unpack_tile(cur); __syncthreads(); }
    } else if constexpr (PACKED_STG) {
      if (tl < wtiles) {
        if (tl > 0) {
          resolve_rows(tl, 0);
          __syncthreads();
          issue_tile(0);
        }
        cp_wait_all();
        if (tl + 1 == wtiles && wtiles < ntiles) resolve_rows(wtiles, 1);
        __syncthreads();
        if (tl + 1 == wtiles && wtiles < ntiles) issue_packed_stg(0, 1);
      } else {
        const int pcur = (tl - wtiles) & 1;
        const int pnxt = pcur ^ 1;
        const int rnxt = rcur ^ 1;
        cp_wait_all();
        if (tl + 1 < ntiles) {
          resolve_rows(tl + 1, rnxt);
          __syncthreads();
          issue_packed_stg(pnxt, rnxt);
        } else {
          __syncwarp();
        }
        unpack_packed_stg(pcur, rcur);
        __syncthreads();
      }
    } else {
      if (tl > 0) {
        resolve_rows(tl, 0);
        __syncthreads();
        issue_tile(0);
      }
      cp_wait_all();
      __syncthreads();
      if (pl.c_packed) { unpack_tile(cur); __syncthreads(); }
    }

    __nv_bfloat16* kb = kvs0 + cur * OTILE * DP;

    // 1. QK^T: warp (wm, wn) computes 16 heads (wm*16..+15) x 8 keys (wn*8..+7) across full D=512 in registers
    float s[4] = {0.f, 0.f, 0.f, 0.f};
    const __nv_bfloat16* kr = kb + (wn * 8 + (lane & 7)) * DP + (lane >> 3) * 8;
#pragma unroll 4
    for (int k0 = 0; k0 < D; k0 += 32) {
      uint32_t b0, b1, b2, b3, a0, a1, a2, a3;
      ldsm_x4(b0, b1, b2, b3, kr + k0);
      ldsm_x4(a0, a1, a2, a3, qrw + k0);
      mma(s, a0, a1, a2, a3, b0, b1);
      ldsm_x4(a0, a1, a2, a3, qrw + k0 + 16);
      mma(s, a0, a1, a2, a3, b2, b3);
    }

    const bool v0 = rows2[rcur][wn * 8 + 2 * qd] >= 0;
    const bool v1 = rows2[rcur][wn * 8 + 2 * qd + 1] >= 0;
    s[0] = v0 ? s[0] * scale : -INFINITY;
    s[1] = v1 ? s[1] * scale : -INFINITY;
    s[2] = v0 ? s[2] * scale : -INFINITY;
    s[3] = v1 ? s[3] * scale : -INFINITY;
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      float mx = fmaxf(s[hh * 2], s[hh * 2 + 1]);
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
      if (qd == 0) red[wn * 32 + wm * 16 + hh * 8 + g] = mx;
    }
    __syncthreads();

    // 2. Every warp reads 4-way max from red in registers -> ZERO extra barrier!
    //    Rescale o[m][n], update m_reg, compute exp(s - m_new) -> ps, and accumulate den!
#pragma unroll
    for (int m = 0; m < MT; ++m) {
      const int h0 = m * 16 + g, h1 = h0 + 8;
      const float mt0 = fmaxf(fmaxf(red[h0], red[32 + h0]), fmaxf(red[64 + h0], red[96 + h0]));
      const float mt1 = fmaxf(fmaxf(red[h1], red[32 + h1]), fmaxf(red[64 + h1], red[96 + h1]));
      const float mo0 = m_reg[m][0], mo1 = m_reg[m][1];
      const float mn0 = fmaxf(mo0, mt0), mn1 = fmaxf(mo1, mt1);
      m_reg[m][0] = mn0; m_reg[m][1] = mn1;
      if (tl > 0) {
        if (mn0 > mo0 || mo0 <= -1e30f) {
          const float a0 = (mo0 > -1e30f && mn0 > -1e30f) ? expf(mo0 - mn0) : 0.f;
#pragma unroll
          for (int n = 0; n < ON; ++n) { o[m][n][0] *= a0; o[m][n][1] *= a0; }
        }
        if (mn1 > mo1 || mo1 <= -1e30f) {
          const float a1 = (mo1 > -1e30f && mn1 > -1e30f) ? expf(mo1 - mn1) : 0.f;
#pragma unroll
          for (int n = 0; n < ON; ++n) { o[m][n][2] *= a1; o[m][n][3] *= a1; }
        }
      }
    }
    // Update den_s *= alpha and mxs (threads 0..31)
    if (threadIdx.x < 32) {
      const int h = threadIdx.x;
      const float mt = fmaxf(fmaxf(red[h], red[32 + h]), fmaxf(red[64 + h], red[96 + h]));
      const float mo = mxs[h], mn = fmaxf(mo, mt);
      const float a = (mo > -1e30f && mn > -1e30f) ? expf(mo - mn) : 0.f;
      mxs[h] = mn;
      den_s[h] *= a;
    }
    // Write P = bf16(exp(s - m_new)) to ps and quad-sum den -> red[4..7] (disjoint from red[0..3]!)
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const int h = wm * 16 + hh * 8 + g;
      const float mn = (MT == 2 && wm == 1) ? m_reg[1][hh] : m_reg[0][hh];
      const float p0 = (v0 && mn > -1e30f) ? expf(s[hh * 2] - mn) : 0.f;
      const float p1 = (v1 && mn > -1e30f) ? expf(s[hh * 2 + 1] - mn) : 0.f;
      *reinterpret_cast<__nv_bfloat162*>(ps + h * OTP + wn * 8 + 2 * qd) = __floats2bfloat162_rn(p0, p1);
      float ds = p0 + p1;
      ds += __shfl_xor_sync(0xffffffffu, ds, 1);
      ds += __shfl_xor_sync(0xffffffffu, ds, 2);
      if (qd == 0) red[(4 + wn) * 32 + h] = ds;
    }
    __syncthreads();

    if (threadIdx.x < 32) {
      const int h = threadIdx.x;
      den_s[h] += red[128 + h] + red[160 + h] + red[192 + h] + red[224 + h];
    }

    // 3. PV: all OW warps accumulate 32 keys (kk = 0, 16) x (ON * 8) output dims/warp
#pragma unroll
    for (int kk = 0; kk < OTILE; kk += 16) {
      uint32_t a[MT][4];
#pragma unroll
      for (int m = 0; m < MT; ++m) ldsm_x4(a[m][0], a[m][1], a[m][2], a[m][3], ps + (m * 16 + (lane & 15)) * OTP + kk + (lane >> 4) * 8);
#pragma unroll
      for (int n = 0; n < ON; n += 2) {
        const int n0 = warp * (ON * 8) + n * 8;
        uint32_t b0, b1, b2, b3;
        ldsm_x4_t(b0, b1, b2, b3, kb + (kk + (lane & 15)) * DP + n0 + (lane >> 4) * 8);
#pragma unroll
        for (int m = 0; m < MT; ++m) {
          mma(o[m][n], a[m][0], a[m][1], a[m][2], a[m][3], b0, b1);
          mma(o[m][n + 1], a[m][0], a[m][1], a[m][2], a[m][3], b2, b3);
        }
      }
    }
    if constexpr (!DOUBLE_BUF) { if (tl + 1 < ntiles) __syncthreads(); }
  }

  __syncthreads();
  if (threadIdx.x < 32) {
    const int h = threadIdx.x;
    const float m = fmaxf(mxs[h], -1e30f);
    mxs[h] = h < H ? (den_s[h] + expf(sink[h] - m)) : 1.f;
  }
  __syncthreads();

  if constexpr (!RAQ) {
    for (int m = 0; m < MT; ++m)
      for (int hh = 0; hh < 2; ++hh) {
        const int h = m * 16 + hh * 8 + g;
        if (h >= H) continue;
        const float dn = mxs[h];
        __nv_bfloat16* orow = out + ((long long)t * H_stride + h) * D + warp * (ON * 8) + 2 * qd;
        for (int n = 0; n < ON; ++n)
          *reinterpret_cast<__nv_bfloat162*>(orow + n * 8) = __floats2bfloat162_rn(o[m][n][hh * 2] / dn, o[m][n][hh * 2 + 1] / dn);
      }
  } else {
    for (int m = 0; m < MT; ++m)
      for (int hh = 0; hh < 2; ++hh) {
        const int h = m * 16 + hh * 8 + g;
        if (h >= H) continue;
        const float dn = mxs[h];
        __nv_bfloat16* srow = kvs0 + h * DP + warp * (ON * 8) + 2 * qd;
        for (int n = 0; n < ON; ++n)
          *reinterpret_cast<__nv_bfloat162*>(srow + n * 8) = __floats2bfloat162_rn(o[m][n][hh * 2] / dn, o[m][n][hh * 2 + 1] / dn);
      }
    __syncthreads();
    for (int p2 = threadIdx.x; p2 < D / 2; p2 += NTH) {
      const int d = p2 * 2;
      const float2 csn = d >= 448 ? reinterpret_cast<const float2*>(freqs)[(long long)t * 32 + (p2 - 224)] : make_float2(1.f, 0.f);
      const float cs = csn.x, sn = csn.y;
      for (int h = 0; h < H; ++h) {
        const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(kvs0 + h * DP + d);
        float v0 = __bfloat162float(__low2bfloat16(b2)), v1 = __bfloat162float(__high2bfloat16(b2));
        if (d >= 448) {
          const float r0 = __fsub_rn(__fmul_rn(v0, cs), __fmul_rn(v1, sn));
          const float r1 = __fadd_rn(__fmul_rn(v0, sn), __fmul_rn(v1, cs));
          v0 = __bfloat162float(__float2bfloat16(r0));
          v1 = __bfloat162float(__float2bfloat16(r1));
        }
        float am = fmaxf(fabsf(v0), fabsf(v1));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 8));
        const unsigned eb = raq_scale_eb(am);
        const float sc = __uint_as_float(eb << 23);
        if (oq) {
          *reinterpret_cast<uchar2*>(oq + ((long long)t * H_stride + h) * D + d) =
              make_uchar2(raq_byte_one(v0, sc), raq_byte_one(v1, sc));
          if ((d & 31) == 0) os[((long long)t * H_stride + h) * (D >> 5) + (d >> 5)] = (uint8_t)eb;
        } else {
          *reinterpret_cast<__nv_bfloat162*>(out + ((long long)t * H_stride + h) * D + d) =
              __halves2bfloat162(raq_quant_one(v0, sc), raq_quant_one(v1, sc));
        }
      }
    }
  }
}


// ---- Wave 2: 2-CTA/SM Packed-FP4 + FP16-MMA Online Sparse Attention (DS41_PF_ATTN_V2=1, L1) ----
// Keeps Q in FP16 registers (qa[8][4], 0 persistent SMEM) and double-buffers raw 288 B packed FP4 KV in SMEM
// (kV2Smem = 48,512 B <= 49,152 B -> 2 CTAs/SM = 16 warps/SM on GB10!).
// Unpacks e2m1x2 -> f16x2 + hmul2 directly in registers into mma.sync.m16n8k16.f32.f16.f16.f32 (zero BF16 SMEM roundtrip).
// Grid: dim3((H + 15) / 16, T) so all head-blocks of token t co-execute and share KV rows in L2.
constexpr int kV2Blk = 64;
constexpr int kV2WinBlk = 16;
constexpr int kV2PS = 72;   // P row stride (64 keys + 8 pad for bank-free ldmatrix)
constexpr int kV2OffCod = 0;                                    // 32,768 B: 2 x 16,384 B
constexpr int kV2OffScl = kV2OffCod + 2 * 16384;                //  4,096 B: 2 x 2,048 B
constexpr int kV2OffVal = kV2OffScl + 2 * 2048;                 //    128 B: 2 x 64 B
constexpr int kV2OffP   = kV2OffVal + 2 * 64;                   //  2,304 B: 16 x 72 x 2 B
constexpr int kV2OffSx  = kV2OffP   + 16 * kV2PS * 2;           //  8,192 B: float4[2 kg][8 slot][32 lane]
constexpr int kV2OffRed = kV2OffSx  + 2 * 8 * 32 * 16;          //  1,024 B: red_m[8][16] + red_l[8][16]
constexpr int kV2Smem   = kV2OffRed + 2 * 8 * 16 * 4;           // 48,512 B <= 49,152 B (2 CTAs/SM!)
static_assert(kV2Smem == 48512 && 2 * kV2Smem <= 101376, "2 CTAs/SM on GB10");

__device__ __forceinline__ int v2_swz4(int k, int c) { return c ^ (((k << 2) ^ (k & 6)) & 7); }
__device__ __forceinline__ int v2_scl_off4(int k, int b_off) { return k * 32 + (b_off ^ (((k >> 2) & 1) << 4)); }
__device__ __forceinline__ void v2_bar_kg(int kg) {
  // The two sets of four warps take different branches. bar.sync is
  // shorthand for barrier.sync.aligned, which requires a CTA-uniform
  // condition. Use the group form for each 128-thread exchange.
  if (kg == 0) asm volatile("barrier.sync 1, 128;" ::: "memory");
  else asm volatile("barrier.sync 2, 128;" ::: "memory");
}
__device__ __forceinline__ void v2_mma_f16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void v2_e2m1_x4(uint32_t v, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm("{.reg .b8 b0, b1, b2, b3;\n"
      " mov.b32 {b0, b1, b2, b3}, %4;\n"
      " cvt.rn.f16x2.e2m1x2 %0, b0;\n"
      " cvt.rn.f16x2.e2m1x2 %1, b1;\n"
      " cvt.rn.f16x2.e2m1x2 %2, b2;\n"
      " cvt.rn.f16x2.e2m1x2 %3, b3;}\n"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(v));
}
__device__ __forceinline__ uint32_t v2_e4m3x2_h2(uint32_t v) {
  uint32_t r;
  asm("{.reg .b16 lo; cvt.u16.u32 lo, %1; cvt.rn.f16x2.e4m3x2 %0, lo;}" : "=r"(r) : "r"(v));
  return r;
}
__device__ __forceinline__ uint32_t v2_hmul2(uint32_t a, uint32_t b) {
  __half2 h = __hmul2(*reinterpret_cast<const __half2*>(&a), *reinterpret_cast<const __half2*>(&b));
  return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ uint32_t v2_splat_lo(uint32_t s01) {
  __half2 h = __low2half2(*reinterpret_cast<const __half2*>(&s01));
  return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ uint32_t v2_splat_hi(uint32_t s01) {
  __half2 h = __high2half2(*reinterpret_cast<const __half2*>(&s01));
  return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ uint32_t v2_lop3_sel_nibble(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("lop3.b32 %0, %1, %2, 0x0F0F0F0F, 0xE4;\n" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
__device__ __forceinline__ uint32_t v2_bf2_to_h2(uint32_t bf2) {
  const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bf2));
  const __half2 h = __float22half2_rn(f);
  return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ uint32_t v2_pack_h2(float a, float b) {
  const __half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}

// For an eight-key group, lane g*4+t contributes two adjacent
// columns for both rows g and g+8. Each word holds one PV scale for
// rows j, j+1, j+8, j+9. The xor changes only the lane within a warp.
__device__ __forceinline__ int v2_scale_word(int group, int dg, int g, int t) {
  return group * 128 + dg * 32 + ((4 * g + t) ^ ((dg & 1) * 16));
}

template<bool Quads>
__device__ __forceinline__ void v2_qk_fp4_16(uint32_t* fused, const uint8_t* cod, const uint8_t* scl, int key0, int dg,
                                             const uint32_t (&qa)[8][4], float (&acc)[2][4]) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  acc[0][0] = acc[0][1] = acc[0][2] = acc[0][3] = 0.f;
  acc[1][0] = acc[1][1] = acc[1][2] = acc[1][3] = 0.f;
  const int k0 = key0 + g, k1 = key0 + 8 + g;
  const uint4 c0 = *reinterpret_cast<const uint4*>(cod + k0 * 256 + v2_swz4(k0, 4 * dg + t) * 16);
  const uint4 c1 = *reinterpret_cast<const uint4*>(cod + k1 * 256 + v2_swz4(k1, 4 * dg + t) * 16);
  const uint32_t e20 = *reinterpret_cast<const uint16_t*>(scl + v2_scl_off4(k0, 8 * dg + 2 * t));
  const uint32_t e21 = *reinterpret_cast<const uint16_t*>(scl + v2_scl_off4(k1, 8 * dg + 2 * t));
  const uint32_t hs0 = v2_e4m3x2_h2(e20);
  const uint32_t hs1 = v2_e4m3x2_h2(e21);
  if constexpr (Quads) {
    const uint32_t me = __byte_perm(e20, e21, 0x5410);
    const uint32_t peer = __shfl_xor_sync(0xffffffffu, me, 4);
    fused[v2_scale_word(key0 >> 4, dg, g, t)] = __byte_perm(me, peer, (g & 1) ? 0x3715 : 0x6240);
  }
  const uint32_t hs0_lo = v2_splat_lo(hs0), hs0_hi = v2_splat_hi(hs0);
  const uint32_t hs1_lo = v2_splat_lo(hs1), hs1_hi = v2_splat_hi(hs1);
  const uint32_t w0[4] = {c0.x, c0.y, c0.z, c0.w};
  const uint32_t w1[4] = {c1.x, c1.y, c1.z, c1.w};
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const uint32_t s0 = (q < 2) ? hs0_lo : hs0_hi;
    const uint32_t s1 = (q < 2) ? hs1_lo : hs1_hi;
    uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
    v2_e2m1_x4(w0[q], a0, a1, a2, a3);
    v2_e2m1_x4(w1[q], b0, b1, b2, b3);
    v2_mma_f16(acc[0], qa[2 * q + 0], v2_hmul2(a0, s0), v2_hmul2(a1, s0));
    v2_mma_f16(acc[1], qa[2 * q + 0], v2_hmul2(b0, s1), v2_hmul2(b1, s1));
    v2_mma_f16(acc[0], qa[2 * q + 1], v2_hmul2(a2, s0), v2_hmul2(a3, s0));
    v2_mma_f16(acc[1], qa[2 * q + 1], v2_hmul2(b2, s1), v2_hmul2(b3, s1));
  }
}

template<bool Quads>
__device__ __forceinline__ void v2_pv_fp4(const uint32_t* fused, const uint8_t* cod, const uint8_t* scl, const uint16_t* ps, int w,
                                          float (&o)[8][4]) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const uint16_t* ps_base = ps + (lane & 15) * kV2PS + (lane >> 4) * 8;
  const int c = 2 * w + (g >> 2), off = (g & 3) * 4, sc_c = 4 * w + (g >> 1);
  auto load_fp4 = [&](int s, uint32_t (&v)[4], uint32_t (&sb)[4]) {
    const int k0 = 16 * s + 2 * t;
    const int ks[4] = {k0, k0 + 1, k0 + 8, k0 + 9};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      v[i] = *reinterpret_cast<const uint32_t*>(cod + ks[i] * 256 + v2_swz4(ks[i], c) * 16 + off);
      if constexpr (Quads) {
        if (i == 0)
          sb[0] = fused[v2_scale_word(s, sc_c >> 3, 2 * t + (sc_c & 1), (sc_c >> 1) & 3)];
      } else {
        sb[i] = scl[v2_scl_off4(ks[i], sc_c)];
      }
    }
  };
  uint32_t af[4];
  uint32_t v[4], sb[4];
  ldsm_x4(af[0], af[1], af[2], af[3], ps_base);
  load_fp4(0, v, sb);
#pragma unroll
  for (int s = 0; s < kV2Blk / 16; ++s) {
    const uint32_t s01 = v2_e4m3x2_h2(Quads ? sb[0] : (sb[0] | (sb[1] << 8)));
    const uint32_t s23 = v2_e4m3x2_h2(Quads ? (sb[0] >> 16) : (sb[2] | (sb[3] << 8)));
    const uint32_t e01 = v2_lop3_sel_nibble(v[0], v[1] << 4);
    const uint32_t o01 = v2_lop3_sel_nibble(v[0] >> 4, v[1]);
    const uint32_t e23 = v2_lop3_sel_nibble(v[2], v[3] << 4);
    const uint32_t o23 = v2_lop3_sel_nibble(v[2] >> 4, v[3]);
    if (s + 1 < kV2Blk / 16) load_fp4(s + 1, v, sb);

    uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
    v2_e2m1_x4(e01, a0, a1, a2, a3);
    v2_e2m1_x4(e23, b0, b1, b2, b3);
    v2_mma_f16(o[0], af, v2_hmul2(a0, s01), v2_hmul2(b0, s23));
    v2_mma_f16(o[4], af, v2_hmul2(a2, s01), v2_hmul2(b2, s23));
    v2_mma_f16(o[2], af, v2_hmul2(a1, s01), v2_hmul2(b1, s23));
    v2_mma_f16(o[6], af, v2_hmul2(a3, s01), v2_hmul2(b3, s23));
    v2_e2m1_x4(o01, a0, a1, a2, a3);
    v2_e2m1_x4(o23, b0, b1, b2, b3);
    v2_mma_f16(o[1], af, v2_hmul2(a0, s01), v2_hmul2(b0, s23));
    v2_mma_f16(o[5], af, v2_hmul2(a2, s01), v2_hmul2(b2, s23));
    v2_mma_f16(o[3], af, v2_hmul2(a1, s01), v2_hmul2(b1, s23));
    uint32_t af_nxt[4];
    if (s + 1 < kV2Blk / 16) ldsm_x4(af_nxt[0], af_nxt[1], af_nxt[2], af_nxt[3], ps_base + 16 * (s + 1));
    v2_mma_f16(o[7], af, v2_hmul2(a3, s01), v2_hmul2(b3, s23));
    if (s + 1 < kV2Blk / 16) { af[0] = af_nxt[0]; af[1] = af_nxt[1]; af[2] = af_nxt[2]; af[3] = af_nxt[3]; }
  }
}

// A 16-byte window vector, addressed by key and column. With layout enabled,
// eight lanes access distinct sets of four banks for both QK and PV.
// The column permutation is local to each aligned run of eight vectors.
template <bool Layout>
__device__ __forceinline__ int v2_vec(int row, int col) {
  return (Layout ? col ^ (row & 7) ^ ((col >> 2) & 2) : col) * 16;
}

// The direct output has two BF16 rounding points, before and after RoPE.
// Keep pairs in registers. A power-of-two scale changes only the exponent
// for every product that can round to nonzero E4M3. BF16 underflow is well
// below half a subnormal E4M3 step and preserves the sign of zero.
__device__ __forceinline__ unsigned v2_scaled_pair(__nv_bfloat162 x, __nv_bfloat162 inv) {
  // fmaxf(NaN, -448) must still yield -448. SATFINITE clips the upper end.
  const __nv_bfloat162 v = __hmax2(__hmul2_rn(x, inv), __float2bfloat162_rn(-448.f));
  return __nv_cvt_bfloat16raw2_to_fp8x2(static_cast<__nv_bfloat162_raw>(v), __NV_SATFINITE, __NV_E4M3);
}

template<int K>
__device__ __forceinline__ void v2_store_pairs(
    const float (&o)[8][4], int hh, float den, int w, int t, int tok, int head,
    const float* freqs, uint8_t* oq, uint8_t* os) {
  static_assert(K == 128 || K == 640);
  __nv_bfloat162 v[8];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const float a = __fdiv_rn(o[2 * i][2 * hh + k], den);
      const float b = __fdiv_rn(o[2 * i + 1][2 * hh + k], den);
      v[4 * k + i] = __floats2bfloat162_rn(a, b);
    }
  }
  if (w == 7) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float2 csn = reinterpret_cast<const float2*>(freqs)[(long long)tok * 32 + t * 8 + i];
      const float2 xy = __bfloat1622float2(v[i]);
      const float r0 = __fsub_rn(__fmul_rn(xy.x, csn.x), __fmul_rn(xy.y, csn.y));
      const float r1 = __fadd_rn(__fmul_rn(xy.x, csn.y), __fmul_rn(xy.y, csn.x));
      v[i] = __floats2bfloat162_rn(r0, r1);
    }
  }
  __nv_bfloat162 am = __float2bfloat162_rn(0.f);
#pragma unroll
  for (int i = 0; i < 8; ++i) am = __hmax2(am, __habs2(v[i]));
  const __nv_bfloat16 p = __hmax(__low2bfloat16(am), __high2bfloat16(am));
  unsigned eb;
  if constexpr (K == 128) {
    // 448 = 2^8 * (1+96/128). Carry at fractions above 96. The
    // original 1e-4 floor gives a minimum exponent byte of 105.
    unsigned u = __bfloat16_as_ushort(p);
    u = max(u, __shfl_xor_sync(0xffffffffu, u, 1));
    eb = u == 0x7f80u ? 255u : max(113u, (u + 31u) >> 7) - 8u;
  } else {
    const float a = __bfloat162float(p);
    eb = raq_scale_eb(fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 1)));
  }
  const __nv_bfloat162 inv = __float2bfloat162_rn(eb == 255 ? 0.f : __uint_as_float((254u - eb) << 23));
  uint32_t words[4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
    words[i] = v2_scaled_pair(v[2 * i], inv) | (v2_scaled_pair(v[2 * i + 1], inv) << 16);
  const long long row = (long long)tok * 64 + head;
  const int d = 64 * w + 16 * t;
  *reinterpret_cast<uint4*>(oq + row * D + d) = make_uint4(words[0], words[1], words[2], words[3]);
  if ((t & 1) == 0) os[row * (D / 32) + d / 32] = (uint8_t)eb;
}

// The FP16 PV accumulator already assigns 16 adjacent features to each
// lane for each of two heads. Quantize pairs of those lanes directly,
// retaining the BF16 rounding before RoPE and again before act_quant.
template<int PairK>
__device__ __forceinline__ void v2_write_q8(
    const float (&o)[8][4], int tok, int h_base, const float* sink, const float* freqs,
    float m0, float m1, float l0, float l1, uint8_t* oq, uint8_t* os) {
  const int w = threadIdx.x >> 5, g = (threadIdx.x & 31) >> 2, t = threadIdx.x & 3;
  const int d = 64 * w + 16 * t;
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const int head = h_base + g + 8 * hh;
    const float den = (hh ? l1 : l0) + expf(sink[head] - fmaxf(hh ? m1 : m0, -1e30f));
    if constexpr (PairK != 0) {
      v2_store_pairs<PairK>(o, hh, den, w, t, tok, head, freqs, oq, os);
      continue;
    }
    float v[16], am = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      v[i] = __bfloat162float(__float2bfloat16(o[i][2 * hh] / den));
      v[i + 8] = __bfloat162float(__float2bfloat16(o[i][2 * hh + 1] / den));
    }
    if (w == 7) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float2 csn = reinterpret_cast<const float2*>(freqs)[(long long)tok * 32 + t * 8 + i];
        const float x = v[2 * i], y = v[2 * i + 1];
        const float r0 = __fsub_rn(__fmul_rn(x, csn.x), __fmul_rn(y, csn.y));
        const float r1 = __fadd_rn(__fmul_rn(x, csn.y), __fmul_rn(y, csn.x));
        v[2 * i] = __bfloat162float(__float2bfloat16(r0));
        v[2 * i + 1] = __bfloat162float(__float2bfloat16(r1));
      }
    }
#pragma unroll
    for (int i = 0; i < 16; ++i) am = fmaxf(am, fabsf(v[i]));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
    const unsigned eb = raq_scale_eb(am);
    // The 1e-4 floor and finite BF16 input bound eb to [105,247].
    // Normal powers of two have exact reciprocals. Infinity maps to 0.
    const float inv = eb == 255 ? 0.f : __uint_as_float((254u - eb) << 23);
    uint32_t words[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      uint32_t word = 0;
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const float a = fminf(fmaxf(__fmul_rn(v[4 * i + 2 * j], inv), -448.f), 448.f);
        const float b = fminf(fmaxf(__fmul_rn(v[4 * i + 2 * j + 1], inv), -448.f), 448.f);
        word |= uint32_t(__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3)) << (16 * j);
      }
      words[i] = word;
    }
    const long long row = (long long)tok * 64 + head;
    *reinterpret_cast<uint4*>(oq + row * D + d) = make_uint4(words[0], words[1], words[2], words[3]);
    if ((t & 1) == 0) os[row * (D / 32) + d / 32] = (uint8_t)eb;
  }
}

// Consecutive encoder queries share T+127 distinct window positions.
// Convert each valid KV vector once on the attention stream, including
// the left edge from the old ring, and reuse the exact FP16 bits for
// both QK and PV. Invalid rows must never touch a stale ring slot.
// Only the first warp of each position computes the rotary table.
__global__ void v2_prepare_window(Pools pl, uint4* dst, const float* freqs, float2* cs, int T) {
  const int tid = threadIdx.x + blockIdx.x * blockDim.x, k = tid >> 6, col = tid & 63;
  if (k >= T + 127) return;
  const long long p = pl.pos[0] + k - 127;
  uint4 v = make_uint4(0, 0, 0, 0);
  if (p >= 0 && p >= pl.lo && p < pl.start + pl.nb) {
    const auto* row = p < pl.start ? pl.a + ((int)p & 127) * D : pl.b + (p - pl.start) * D;
    const uint4 u = reinterpret_cast<const uint4*>(row)[col];
    v = make_uint4(v2_bf2_to_h2(u.x), v2_bf2_to_h2(u.y), v2_bf2_to_h2(u.z), v2_bf2_to_h2(u.w));
  }
  dst[tid] = v;
  if (k < T && col < 32) {
    const float ang = __fmul_rn((float)pl.pos[k], freqs[col]);
    cs[(long long)k * 32 + col] = make_float2(cosf(ang), -sinf(ang));
  }
}
// Use the inverse RAQ table for the forward query rotation too. Keep
// both FP32 roundings and the BF16 rounding before conversion to half.
__device__ __forceinline__ __nv_bfloat162 v2_rot_bf(__nv_bfloat162 input, float2 cs) {
  const float2 z = __bfloat1622float2(input);
  return __floats2bfloat162_rn(
      __fsub_rn(__fmul_rn(z.x, cs.x), __fmul_rn(z.y, -cs.y)),
      __fadd_rn(__fmul_rn(z.x, -cs.y), __fmul_rn(z.y, cs.x)));
}

template <int P> struct V2Phase { static constexpr int value = P; };
template <bool RAQ, int FixedK = 0, bool Span = false, bool PackedIndex = false, bool Distributed = false,
          bool RawQ = false, bool MappedQ = false, bool Tile = false, bool NarrowTail = false>
__global__ __launch_bounds__(256, 2) void sparse_attn_v2_kernel(
    const __nv_bfloat16* __restrict__ q, Pools pl, const int64_t* __restrict__ idx,
    const float* __restrict__ sink, __nv_bfloat16* __restrict__ out,
    int H, int K, float scale, int H_stride, const float* __restrict__ freqs,
    uint8_t* __restrict__ oq = nullptr, uint8_t* __restrict__ os = nullptr) {
  extern __shared__ __align__(16) uint8_t sm[];
  constexpr bool direct = FixedK != 0;
  static_assert(!Span || direct);
  static_assert(!Distributed || Span);
  static_assert(!PackedIndex || (Span && FixedK == 640 && kV2WinBlk == 16 && kV2Blk == 64));
  static_assert(!RawQ || (Span && (!Distributed || Tile) && (FixedK == 128 || PackedIndex)));
  static_assert(!MappedQ || (RawQ && FixedK == 128));
  static_assert(!Tile || (RawQ && !MappedQ));
  static_assert(!NarrowTail || (Tile && PackedIndex));
  constexpr bool quads = Tile && PackedIndex;
  constexpr bool early = Span && (FixedK == 128 || RawQ);
  constexpr bool pair_red = Span;
  constexpr bool early_pv = Span && FixedK == 128;
  static_assert(!direct || (RAQ && (FixedK == 128 || FixedK == 640)));
  if constexpr (direct) {
    H = H_stride = 64;
    K = FixedK;
    pl.W = 128;
  }
  const int hblk = blockIdx.x, tok = blockIdx.y;
  const int h_base = hblk * 16;
  const int h_cnt = direct ? 16 : min(16, H - h_base);
  if (h_cnt <= 0) return;
  if (H_stride <= 0) H_stride = H;
  pdl_entry();
  // A 128-key window has no compressed index. Use its vacant argument
  // only to address Q. Position, KV, angles and output still use tok.
  const int qrow = MappedQ ? int(idx[tok]) : tok;

  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, kg = w >> 2, dg = w & 3, g = lane >> 2, t = lane & 3;
  uint8_t* sm_cod = sm + kV2OffCod;
  uint8_t* sm_scl = sm + kV2OffScl;
  uint8_t* sm_val = sm + kV2OffVal;
  // The CTA barrier after publishing the maxima also retires all
  // readers of sx4 before it is reused for the half probabilities.
  // The old probability region then holds exactly 512 scale words.
  static_assert(kV2OffSx - kV2OffP >= 512 * sizeof(uint32_t));
  static_assert(kV2OffRed - kV2OffSx >= 16 * kV2PS * sizeof(uint16_t));
  uint32_t* fused = reinterpret_cast<uint32_t*>(sm + kV2OffP);
  uint16_t* ps = reinterpret_cast<uint16_t*>(sm + (quads ? kV2OffSx : kV2OffP));
  float4* sx4 = reinterpret_cast<float4*>(sm + kV2OffSx);
  float* red_m = reinterpret_cast<float*>(sm + kV2OffRed);
  float* red_l = red_m + 8 * 16;

  const int K_fp4 = K - pl.W;
  const int n_win = pl.W / kV2WinBlk;
  const int n_fp4 = (K_fp4 + kV2Blk - 1) / kV2Blk;
  int nb = n_win + n_fp4;
  const int64_t* ix = K_fp4 ? idx + (long long)tok * K_fp4 : nullptr;
  const long long pt = pl.W ? pl.pos[tok] : 0;

  const int outside = Span ? (int)min(128ll, max(0ll, max(0ll, (long long)pl.lo) + 127 - pt)) : 0;
  // For 128 window keys and 512 compressed slots, warp w consumes
  // keys [8*w,8*w+8) in every 64-key tile. Each lane retains two
  // indices, one for each half of the eight tiles. The ballots replace
  // the validity bytes and let us skip a fully masked suffix.
  int row_a = -1, row_b = -1;
  unsigned live_a = 0, live_b = 0;
  if constexpr (PackedIndex) {
    const int pick = (lane >> 3) * 64 + w * 8 + (lane & 7);
    // Index memory may have been written by the previous PDL grid.
    auto get = [&](int i) {
      int64_t r;
      asm volatile("ld.global.b64 %0,[%1];" : "=l"(r) : "l"(ix + i) : "memory");
      return int(r) - pl.na - pl.nb;
    };
    row_a = get(pick);
    row_b = get(pick + 256);
    live_a = __ballot_sync(0xffffffffu, row_a >= 0);
    live_b = __ballot_sync(0xffffffffu, row_b >= 0);
    if (lane == 0) {
      int last = live_b ? 8 - (__clz(live_b) >> 3) : 4 - (__clz(live_a) >> 3);
      reinterpret_cast<int*>(sm_val)[w] = last;
    }
  }
  auto red = [](int warp, int head) {
    return warp * 16 + (pair_red ? 2 * (head & 7) + (head >> 3) : head);
  };

  auto issue_tile = [&](int b, int st) {
    uint8_t* cod = sm_cod + st * 16384;
    uint8_t* scl = sm_scl + st * 2048;
    uint8_t* val = sm_val + st * 64;
    if (b < n_win) {
      const int k = tid >> 4, ct = tid & 15;   // 16 keys x 16 threads/key
      if constexpr (Span && (FixedK == 128 || quads)) {
        // One warp stages two rows, in two 32-vector passes.
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int r = w + (j >> 1) * 8, c = lane + 32 * (j & 1);
          const auto* row = pl.a + ((long long)tok + b * kV2WinBlk + r) * D;
          cp16(cod + r * 1024 + v2_vec<true>(r, c), row + c * 8, true);
        }
      } else if constexpr (Span) {
        const auto* row = pl.a + ((long long)tok + b * kV2WinBlk + k) * D;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int c = ct + 16 * j;
          cp16(cod + k * 1024 + v2_vec<true>(k, c), row + c * 8, true);
        }
      } else {
        const long long kp = pt - (pl.W - 1) + b * kV2WinBlk + k;
        const int src = (kp < 0 || kp < pl.lo) ? -1
                      : (kp >= pl.start ? (int)(kp - pl.start) + pl.W : (int)(kp % pl.W));
        const bool ok = (src >= 0);
        const __nv_bfloat16* row = !ok ? pl.a
                                 : (src < pl.na ? pl.a + (long long)src * D : pl.b + (long long)(src - pl.na) * D);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int c = direct ? ct + 16 * j : ct * 4 + j;
          cp16(cod + k * 1024 + v2_vec<direct>(k, c), row + c * 8, ok);
        }
        if (ct == 0) val[k] = ok ? 1 : 0;
      }
    } else {
      const int base_k = (b - n_win) * kV2Blk;
      if constexpr (quads) {
        // One issue by 16 lanes in place of four issues by 4 lanes.
        // The source of the shuffle may be in the other half-warp.
        const int tile = b - n_win, r = (lane >> 1) & 7, c = lane & 1;
        const int owner = (tile & 3) * 8 + r;
        const int src = __shfl_sync(0xffffffffu, tile < 4 ? row_a : row_b, owner);
        const auto* row = reinterpret_cast<const uint8_t*>(pl.c) + (long long)max(src, 0) * CKV_PACKED_BYTES;
        if (lane < 16) cp16(scl + v2_scl_off4(w * 8 + r, c * 16), row + 256 + c * 16, src >= 0);
      }
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        const int idx16 = PackedIndex ? (w * 8 + 2 * it) * 16 + lane : tid + 256 * it;
        const int k = idx16 >> 4, c = idx16 & 15;
        const int gk = base_k + k;
        bool ok;
        const uint8_t* prow;
        if constexpr (PackedIndex) {
          const int tile = b - n_win;
          const int owner = (tile & 3) * 8 + 2 * it + (lane >> 4);
          const int src = __shfl_sync(0xffffffffu, tile < 4 ? row_a : row_b, owner);
          ok = src >= 0;
          prow = reinterpret_cast<const uint8_t*>(pl.c) + (long long)max(src, 0) * CKV_PACKED_BYTES;
        } else if constexpr (Span && FixedK == 640) {
          // One half warp per row, a single index load. Values
          // are either -1 or valid indices in the bounded context.
          const int src = __shfl_sync(0xffffffffu, (lane & 15) == 0 ? (int)ix[gk] : 0, 0, 16) - pl.na - pl.nb;
          ok = src >= 0;
          prow = reinterpret_cast<const uint8_t*>(pl.c) + (long long)max(src, 0) * CKV_PACKED_BYTES;
        } else {
          const int src = (gk < K_fp4) ? (int)ix[gk] : -1;
          ok = src >= pl.na + pl.nb;
          prow = ok ? (reinterpret_cast<const uint8_t*>(pl.c) + (long long)(src - pl.na - pl.nb) * CKV_PACKED_BYTES)
                    : reinterpret_cast<const uint8_t*>(pl.c);
        }
        cp16(cod + k * 256 + v2_swz4(k, c) * 16, prow + c * 16, ok);
        if constexpr (!quads) {
          if (c < 2) cp16(scl + v2_scl_off4(k, c * 16), prow + 256 + c * 16, ok);
        }
        if (!PackedIndex && c == 0) val[k] = ok ? 1 : 0;
      }
    }
    cp_commit();
  };

  // 1. Load Q [h_cnt][512] BF16 -> sm_cod[0] (16 KiB) -> FP16 registers qa[8][4]
  if constexpr (RawQ) {
    // Seven warps move 448 unrotated columns. Keep the tail disjoint
    // from every in-flight cp.async, including after the swizzle.
    const auto* src = q + ((long long)qrow * 64 + h_base) * D;
    if (w < 7) {
      const int c = w * 8 + (lane & 7);
#pragma unroll
      for (int h = lane >> 3; h < 16; h += 4)
        cp16(sm_cod + h * 1024 + v2_vec<true>(h, c), src + h * D + c * 8, true);
    }
  } else {
    for (int i = tid; i < 16 * 64; i += 256) {
      const int hh = i >> 6, c8 = i & 63;
      const int h_src = h_base + min(hh, h_cnt - 1);
      cp16(sm_cod + hh * 1024 + v2_vec<direct>(hh, c8), q + ((long long)tok * H_stride + h_src) * D + c8 * 8, hh < h_cnt);
    }
  }
  cp_commit();
  if constexpr (early) {
    // Buffer one is disjoint from the in-flight Q in buffer zero.
    issue_tile(0, 1);
    if constexpr (RawQ) {
      // Overlap the two rotations per lane with the first window tile.
      // Reuse the exact inverse-angle table computed for the output.
      const float2 cs = reinterpret_cast<const float2*>(freqs)[(long long)tok * 32 + lane];
      const auto* src = q + ((long long)qrow * 64 + h_base) * D;
#pragma unroll
      for (int h = w; h < 16; h += 8) {
        const auto* p = reinterpret_cast<const __nv_bfloat162*>(src + h * D + 448);
        auto* dst = sm_cod + h * 1024 + v2_vec<true>(h, 56 + (lane >> 2));
        reinterpret_cast<__nv_bfloat162*>(dst)[lane & 3] = v2_rot_bf(p[lane], cs);
      }
    }
    asm volatile("cp.async.wait_group 1;" ::: "memory");
  } else {
    cp_wait_all();
  }
  __syncthreads();

  if constexpr (PackedIndex) {
    // The Q barrier above also publishes the eight tile counts. Retain
    // one zero-weight update after the last valid tile, including the
    // all-invalid case, to preserve the final zero-add semantics.
    int last = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) last = max(last, reinterpret_cast<int*>(sm_val)[i]);
    nb = 8 + min(8, last + (NarrowTail ? 0 : 1));
  }
  uint32_t qa[8][4];
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const int h = g + 8 * hh;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int c = 16 * dg + 4 * t + i;
      const uint4 v = *reinterpret_cast<const uint4*>(sm_cod + h * 1024 + v2_vec<direct>(h, c));
      qa[2 * i][hh]         = v2_bf2_to_h2(v.x);
      qa[2 * i][2 + hh]     = v2_bf2_to_h2(v.y);
      qa[2 * i + 1][hh]     = v2_bf2_to_h2(v.z);
      qa[2 * i + 1][2 + hh] = v2_bf2_to_h2(v.w);
    }
  }
  if constexpr (!early) {
    __syncthreads();
    if (nb > 0) issue_tile(0, 0);
  }

  float o[8][4];
#pragma unroll
  for (int n = 0; n < 8; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
  float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;

  int cur_st = early ? 1 : 0;
  float max16 = -INFINITY, sum16 = 0.f;
  // Peel the 8 window tiles from the 8 packed tiles, preserving
  // the reduction and the prefetch across the phase boundary.
  auto consume = [&](auto phase) {
    constexpr int part = decltype(phase)::value;
    constexpr int batch_unroll = early_pv ? 8 : (direct ? 2 : 1);
#pragma unroll batch_unroll
    for (int b = (part == 2 ? 8 : 0); b < (part == 1 ? 8 : nb); ++b) {
      cp_wait_all();
      __syncthreads();
      if (b + 1 < nb) issue_tile(b + 1, cur_st ^ 1);

      const uint8_t* cod = sm_cod + cur_st * 16384;
      const uint8_t* scl = sm_scl + cur_st * 2048;
      const uint8_t* val = sm_val + cur_st * 64;
      const bool is_win = Distributed ? (FixedK == 128 || part == 1) : (part == 1 || (part == 0 && b < n_win));
      const bool is_owner = is_win ? (dg == 0) : true;
      const int my_kbase = is_win ? (8 * kg) : (32 * kg + 8 * dg);
      float s_my[4];

      auto reduce3 = [&](float (&dst)[4], const float (&self)[4], int s0, int s1, int s2) {
        const float4 o0 = sx4[(kg * 8 + s0) * 32 + lane];
        const float4 o1 = sx4[(kg * 8 + s1) * 32 + lane];
        const float4 o2 = sx4[(kg * 8 + s2) * 32 + lane];
        dst[0] = (self[0] + o0.x) + (o1.x + o2.x);
        dst[1] = (self[1] + o0.y) + (o1.y + o2.y);
        dst[2] = (self[2] + o0.z) + (o1.z + o2.z);
        dst[3] = (self[3] + o0.w) + (o1.w + o2.w);
      };

      uint4 kv[4];
      auto read_window_pv = [&]() {
        const int k0 = 2 * t;
        const int ks[4] = {k0, k0 + 1, k0 + 8, k0 + 9};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const uint4 u = *reinterpret_cast<const uint4*>(cod + ks[i] * 1024 + v2_vec<direct>(ks[i], 8 * w + g));
          kv[i].x = (Span ? u.x : v2_bf2_to_h2(u.x));
          kv[i].y = (Span ? u.y : v2_bf2_to_h2(u.y));
          kv[i].z = (Span ? u.z : v2_bf2_to_h2(u.z));
          kv[i].w = (Span ? u.w : v2_bf2_to_h2(u.w));
        }
      };
      auto apply_window_pv = [&](uint32_t (&af)[4]) {
        auto pv_pair = [&](uint32_t p0, uint32_t p1, uint32_t q0, uint32_t q1, int n0) {
          v2_mma_f16(o[n0 + 0], af, __byte_perm(p0, p1, 0x5410), __byte_perm(q0, q1, 0x5410));
          v2_mma_f16(o[n0 + 1], af, __byte_perm(p0, p1, 0x7632), __byte_perm(q0, q1, 0x7632));
        };
        pv_pair(kv[0].x, kv[1].x, kv[2].x, kv[3].x, 0);
        pv_pair(kv[0].y, kv[1].y, kv[2].y, kv[3].y, 2);
        pv_pair(kv[0].z, kv[1].z, kv[2].z, kv[3].z, 4);
        pv_pair(kv[0].w, kv[1].w, kv[2].w, kv[3].w, 6);
      };
      auto rescale = [&](float mn0, float mn1) {
        if (b > 0) {
          if (mn0 > m0 || m0 <= -1e30f) {
            const float a0 = (m0 > -1e30f && mn0 > -1e30f) ? expf(m0 - mn0) : 0.f;
            l0 *= a0;
#pragma unroll
            for (int n = 0; n < 8; ++n) { o[n][0] *= a0; o[n][1] *= a0; }
          }
          if (mn1 > m1 || m1 <= -1e30f) {
            const float a1 = (m1 > -1e30f && mn1 > -1e30f) ? expf(m1 - mn1) : 0.f;
            l1 *= a1;
#pragma unroll
            for (int n = 0; n < 8; ++n) { o[n][2] *= a1; o[n][3] *= a1; }
          }
        }
        m0 = mn0; m1 = mn1;
      };

      if (is_win) {
        // 16 window keys: kg=0 handles keys 0..7, kg=1 handles keys 8..15
        float s[4] = {0.f, 0.f, 0.f, 0.f};
        const int k = 8 * kg + g;
        const uint8_t* krow = cod + k * 1024;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int c = 16 * dg + 4 * t + i;
          const uint4 v = *reinterpret_cast<const uint4*>(krow + v2_vec<direct>(k, c));
          v2_mma_f16(s, qa[2 * i + 0], (Span ? v.x : v2_bf2_to_h2(v.x)), (Span ? v.y : v2_bf2_to_h2(v.y)));
          v2_mma_f16(s, qa[2 * i + 1], (Span ? v.z : v2_bf2_to_h2(v.z)), (Span ? v.w : v2_bf2_to_h2(v.w)));
        }
        if constexpr (Distributed) {
          // All eight warps produced QK. Use two 16-lane groups per
          // warp for the reduction, one lane per key. Carry the previous
          // maximum in each lane. Only PV needs the scores transposed
          // back to the original layout. Shift the second half by
          // four float4s to spread both octets over all 32 banks.
          constexpr int shift = (Tile || FixedK == 128) ? 4 : 0;
          constexpr bool pairs = !Tile && FixedK == 128;
          constexpr bool read_early = !Tile && FixedK == 640;
          // In the packed phase ps overlaps sx4. During the window
          // the reduction still reads sx4 as we write probabilities.
          // Keep them in the original P area. The next tile starts
          // with a CTA barrier, before it may reuse P for FP4 scales.
          auto* win_p = reinterpret_cast<uint16_t*>(sm + kV2OffP);
          sx4[w * 32 + kg * shift + lane] = make_float4(s[0], s[1], s[2], s[3]);
          __syncthreads();
          const int high = lane >> 4, key = lane & 15, h = w + high * 8;
          const int qlane = w * 4 + ((key >> 1) & 3);
          const int ix = ((key >> 3) * (128 + shift) + qlane) * 4 + high * 2 + (key & 1);
          const float* p = reinterpret_cast<const float*>(sx4);
          // Preserve (D0+D1)+(D2+D3), then the adjacent pairs,
          // then groups of four, eight and finally both octets.
          const float z = (p[ix] + p[ix + 128]) + (p[ix + 256] + p[ix + 384]);
          const bool valid = b * 16 + key >= outside;
          const float value = valid ? z * scale : -INFINITY;
          float mx = value;
#pragma unroll
          for (int j = 1; j <= 8; j *= 2) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, j));
          const float before = max16;
          max16 = fmaxf(max16, mx);
          const float pv = Tile && FixedK == 640
              ? __uint_as_float(__float_as_uint(expf(value - max16)) & (unsigned)-(max16 > -1e30f))
              : (valid && max16 > -1e30f ? expf(value - max16) : 0.f);
          float add = pv;
          if constexpr (pairs) {
            const float next = __shfl_xor_sync(0xffffffffu, pv, 1);
            if (!(key & 1)) *reinterpret_cast<uint32_t*>(win_p + h * kV2PS + key) = v2_pack_h2(pv, next);
            add += next;
          } else {
            reinterpret_cast<__half*>(win_p)[h * kV2PS + key] = __float2half_rn(pv);
          }
#pragma unroll
          for (int j = pairs ? 2 : 1; j <= 8; j *= 2) add += __shfl_xor_sync(0xffffffffu, add, j);
          constexpr bool shared_factor = Tile;
          auto* stats = reinterpret_cast<float2*>(red_m);
          auto* packed = reinterpret_cast<float4*>(red_m);
          if constexpr (shared_factor) {
            // Every output fragment of this head has the same old
            // maximum. Compute the multiplier and the original branch
            // decision here. The first tile does not rescale.
            const bool change = b > 0 && (max16 > before || before <= -1e30f);
            const float factor = change
                ? ((before > -1e30f && max16 > -1e30f) ? expf(before - max16) : 0.f) : 1.f;
            if constexpr (FixedK == 128) {
              // All eight window tiles are evaluated. Carry the denominator
              // in key order and send only alpha until the last tile. An
              // unchanged maximum skips the multiply (sentinel -1).
              if (change) sum16 *= factor;
              sum16 += add;
              if (key == 0) {
                red_m[h] = change ? factor : -1.f;
                if (b == 7) reinterpret_cast<float2*>(red_l)[h] = make_float2(max16, sum16);
              }
            } else if (key == 0) {
              packed[h] = make_float4(max16, add, factor, change ? 1.f : 0.f);
            }
          } else if (key == 0) {
            stats[h] = make_float2(max16, add);
          }
          if constexpr (read_early) read_window_pv();
          __syncthreads();
          uint32_t af[4];
          ldsm_x4(af[0], af[1], af[2], af[3], win_p + (lane & 15) * kV2PS + (lane >> 4) * 8);
          if constexpr (shared_factor && FixedK == 128) {
            const float a = red_m[g], c = red_m[g + 8];
            if (b && a >= 0.f) {
#pragma unroll
              for (int n = 0; n < 8; ++n) { o[n][0] *= a; o[n][1] *= a; }
            }
            if (b && c >= 0.f) {
#pragma unroll
              for (int n = 0; n < 8; ++n) { o[n][2] *= c; o[n][3] *= c; }
            }
            if (b == 7) {
              const auto* done = reinterpret_cast<const float2*>(red_l);
              m0 = done[g].x; l0 = done[g].y;
              m1 = done[g + 8].x; l1 = done[g + 8].y;
            }
          } else if constexpr (shared_factor) {
            const float4 a = packed[g], c = packed[g + 8];
            if (a.w != 0.f) {
              l0 *= a.z;
#pragma unroll
              for (int n = 0; n < 8; ++n) { o[n][0] *= a.z; o[n][1] *= a.z; }
            }
            if (c.w != 0.f) {
              l1 *= c.z;
#pragma unroll
              for (int n = 0; n < 8; ++n) { o[n][2] *= c.z; o[n][3] *= c.z; }
            }
            m0 = a.x; m1 = c.x;
            l0 += a.y; l1 += c.y;
          } else {
            const float2 a = stats[g], c = stats[g + 8];
            rescale(a.x, c.x);
            l0 += a.y; l1 += c.y;
          }
          if constexpr (!read_early) read_window_pv();
          apply_window_pv(af);
          cur_st ^= 1;
          continue;
        }
        if (dg > 0) sx4[(kg * 8 + dg - 1) * 32 + lane] = make_float4(s[0], s[1], s[2], s[3]);
        v2_bar_kg(kg);
        if (dg == 0) reduce3(s_my, s, 0, 1, 2);
      } else {
        // 64 packed FP4 keys: two 16-key halves per kg
        {
          float s[2][4];
          v2_qk_fp4_16<quads>(fused, cod, scl, 32 * kg, dg, qa, s);
          if (dg == 0) sx4[(kg * 8 + 3) * 32 + lane] = make_float4(s[1][0], s[1][1], s[1][2], s[1][3]);
          else if (dg == 1) sx4[(kg * 8 + 0) * 32 + lane] = make_float4(s[0][0], s[0][1], s[0][2], s[0][3]);
          else if (dg == 2) {
            sx4[(kg * 8 + 1) * 32 + lane] = make_float4(s[0][0], s[0][1], s[0][2], s[0][3]);
            sx4[(kg * 8 + 4) * 32 + lane] = make_float4(s[1][0], s[1][1], s[1][2], s[1][3]);
          } else {
            sx4[(kg * 8 + 2) * 32 + lane] = make_float4(s[0][0], s[0][1], s[0][2], s[0][3]);
            sx4[(kg * 8 + 5) * 32 + lane] = make_float4(s[1][0], s[1][1], s[1][2], s[1][3]);
          }
          v2_bar_kg(kg);
          if (dg == 0) reduce3(s_my, s[0], 0, 1, 2);
          else if (dg == 1) reduce3(s_my, s[1], 3, 4, 5);
        }
        {
          float s[2][4];
          v2_qk_fp4_16<quads>(fused, cod, scl, 32 * kg + 16, dg, qa, s);
          if (dg == 0) {
            sx4[(kg * 8 + 0) * 32 + lane] = make_float4(s[0][0], s[0][1], s[0][2], s[0][3]);
            sx4[(kg * 8 + 1) * 32 + lane] = make_float4(s[1][0], s[1][1], s[1][2], s[1][3]);
          } else if (dg == 1) {
            sx4[(kg * 8 + 3) * 32 + lane] = make_float4(s[0][0], s[0][1], s[0][2], s[0][3]);
            sx4[(kg * 8 + 4) * 32 + lane] = make_float4(s[1][0], s[1][1], s[1][2], s[1][3]);
          } else if (dg == 2) {
            sx4[(kg * 8 + 6) * 32 + lane] = make_float4(s[1][0], s[1][1], s[1][2], s[1][3]);
          } else {
            sx4[(kg * 8 + 7) * 32 + lane] = make_float4(s[0][0], s[0][1], s[0][2], s[0][3]);
          }
          v2_bar_kg(kg);
          if (dg == 2) reduce3(s_my, s[0], 0, 3, 7);
          else if (dg == 3) reduce3(s_my, s[1], 1, 4, 6);
        }
      }

      if (early_pv && is_win) read_window_pv();

      // Place successive packed-key warps next to each other. Each
      // consumer reads four aligned float4s for its two heads.
      // Only the compressed prefix at absolute position zero has a
      // short tail. Keep the existing reduction on full later chunks.
      constexpr bool adjacent = Distributed && NarrowTail && part == 2;
      auto put_pair = [&](float* src, float x, float y) {
        const int slot = ((w >> 1) * 8 + g) * 2 + (w & 1);
        if (t == 0) reinterpret_cast<float2*>(src)[slot] = make_float2(x, y);
      };
      auto paired = [&](auto phase, const float* src) {
        constexpr bool upper = decltype(phase)::value != 0;
        auto op = [](float a, float b) { return upper ? fmaxf(a, b) : a + b; };
        auto merge = [&](float2 a, float2 b) { return make_float2(op(a.x, b.x), op(a.y, b.y)); };
        auto read = [&](int pair) {
          const float4 v = reinterpret_cast<const float4*>(src)[pair * 8 + g];
          return make_float2(op(v.x, v.z), op(v.y, v.w));
        };
        // Maxima form a binary tree. Four adjacent pair sums must
        // retain the original left-associative additions.
        if constexpr (upper) return merge(merge(read(0), read(1)), merge(read(2), read(3)));
        return merge(merge(merge(read(0), read(1)), read(2)), read(3));
      };
      // Online softmax across 8 warps (2 active warps for is_win, all 8 for FP4)
      bool v0 = false, v1 = false;
      if (is_owner) {
        if (Span && is_win) {
          const int k = b * kV2WinBlk + my_kbase + 2 * t;
          v0 = k >= outside;
          v1 = k + 1 >= outside;
        } else if constexpr (PackedIndex) {
          const int tile = b - n_win;
          const unsigned bits = (tile < 4 ? live_a : live_b) >> ((tile & 3) * 8 + 2 * t);
          v0 = bits & 1;
          v1 = bits & 2;
        } else {
          v0 = val[my_kbase + 2 * t + 0] != 0;
          v1 = val[my_kbase + 2 * t + 1] != 0;
        }
        s_my[0] = v0 ? s_my[0] * scale : -INFINITY;
        s_my[1] = v1 ? s_my[1] * scale : -INFINITY;
        s_my[2] = v0 ? s_my[2] * scale : -INFINITY;
        s_my[3] = v1 ? s_my[3] * scale : -INFINITY;
        float mw0 = fmaxf(s_my[0], s_my[1]);
        mw0 = fmaxf(mw0, __shfl_xor_sync(0xffffffffu, mw0, 1));
        mw0 = fmaxf(mw0, __shfl_xor_sync(0xffffffffu, mw0, 2));
        float mw1 = fmaxf(s_my[2], s_my[3]);
        mw1 = fmaxf(mw1, __shfl_xor_sync(0xffffffffu, mw1, 1));
        mw1 = fmaxf(mw1, __shfl_xor_sync(0xffffffffu, mw1, 2));
        if constexpr (adjacent) put_pair(red_m, mw0, mw1);
        else if (t == 0) { red_m[red(w, g)] = mw0; red_m[red(w, g + 8)] = mw1; }
      } else if constexpr (!direct) {
        if (t == 0) { red_m[red(w, g)] = -INFINITY; red_m[red(w, g + 8)] = -INFINITY; }
      }
      __syncthreads();

      float mt0, mt1;
      if constexpr (adjacent) {
        const float2 v = paired(V2Phase<1>{}, red_m);
        mt0 = v.x; mt1 = v.y;
      } else if (is_win) {
        mt0 = fmaxf(red_m[red(0, g)], red_m[red(4, g)]);
        mt1 = fmaxf(red_m[red(0, g + 8)], red_m[red(4, g + 8)]);
      } else {
        mt0 = fmaxf(fmaxf(fmaxf(red_m[red(0, g)], red_m[red(1, g)]), fmaxf(red_m[red(2, g)], red_m[red(3, g)])),
                    fmaxf(fmaxf(red_m[red(4, g)], red_m[red(5, g)]), fmaxf(red_m[red(6, g)], red_m[red(7, g)])));
        mt1 = fmaxf(fmaxf(fmaxf(red_m[red(0, g + 8)], red_m[red(1, g + 8)]), fmaxf(red_m[red(2, g + 8)], red_m[red(3, g + 8)])),
                    fmaxf(fmaxf(red_m[red(4, g + 8)], red_m[red(5, g + 8)]), fmaxf(red_m[red(6, g + 8)], red_m[red(7, g + 8)])));
      }
      const float mn0 = fmaxf(m0, mt0), mn1 = fmaxf(m1, mt1);
      rescale(mn0, mn1);

      if (is_owner) {
        auto weight = [](bool valid, float value, float top) {
          if constexpr (Tile) {
            // Invalid logits are already -inf. For a usable maximum
            // expf(-inf - top) is +0. Also cover a fully masked prefix.
            return __uint_as_float(__float_as_uint(expf(value - top)) & (unsigned)-(top > -1e30f));
          }
          return valid && top > -1e30f ? expf(value - top) : 0.f;
        };
        const float p00 = weight(v0, s_my[0], m0), p01 = weight(v1, s_my[1], m0);
        const float p10 = weight(v0, s_my[2], m1), p11 = weight(v1, s_my[3], m1);
        *reinterpret_cast<uint32_t*>(ps + g * kV2PS + my_kbase + 2 * t)       = v2_pack_h2(p00, p01);
        *reinterpret_cast<uint32_t*>(ps + (g + 8) * kV2PS + my_kbase + 2 * t) = v2_pack_h2(p10, p11);
        float d0 = p00 + p01, d1 = p10 + p11;
        d0 += __shfl_xor_sync(0xffffffffu, d0, 1); d0 += __shfl_xor_sync(0xffffffffu, d0, 2);
        d1 += __shfl_xor_sync(0xffffffffu, d1, 1); d1 += __shfl_xor_sync(0xffffffffu, d1, 2);
        if constexpr (adjacent) put_pair(red_l, d0, d1);
        else if (t == 0) { red_l[red(w, g)] = d0; red_l[red(w, g + 8)] = d1; }
      } else if constexpr (!direct) {
        if (t == 0) { red_l[red(w, g)] = 0.f; red_l[red(w, g + 8)] = 0.f; }
      }
      __syncthreads();

      if (is_win) {
        l0 += red_l[red(0, g)] + red_l[red(4, g)];
        l1 += red_l[red(0, g + 8)] + red_l[red(4, g + 8)];
        // PV for 16 window keys: 1 step (s = 0), each warp owns 64 output dims (64*w .. +63)
        uint32_t af[4];
        ldsm_x4(af[0], af[1], af[2], af[3], ps + (lane & 15) * kV2PS + (lane >> 4) * 8);
        if constexpr (!early_pv) read_window_pv();
        apply_window_pv(af);
      } else {
        if constexpr (adjacent) {
          const float2 v = paired(V2Phase<0>{}, red_l);
          l0 += v.x; l1 += v.y;
        } else {
          l0 += (red_l[red(0, g)] + red_l[red(1, g)]) + (red_l[red(2, g)] + red_l[red(3, g)])
              + (red_l[red(4, g)] + red_l[red(5, g)]) + (red_l[red(6, g)] + red_l[red(7, g)]);
          l1 += (red_l[red(0, g + 8)] + red_l[red(1, g + 8)]) + (red_l[red(2, g + 8)] + red_l[red(3, g + 8)])
              + (red_l[red(4, g + 8)] + red_l[red(5, g + 8)]) + (red_l[red(6, g + 8)] + red_l[red(7, g + 8)]);
        }
        v2_pv_fp4<quads>(fused, cod, scl, ps, w, o);
      }

      cur_st ^= 1;
    }
  };
  if constexpr (Span && FixedK == 640) {
    consume(V2Phase<1>{});
    consume(V2Phase<2>{});
    if constexpr (NarrowTail) {
      if (nb < 16) {
        // The first all-zero tile has no effect on the maximum.
        // Keep its zero-weight update, including signed-zero handling,
        // without reading 64 null keys or decoding their nibbles.
        m0 = fmaxf(m0, -INFINITY);
        m1 = fmaxf(m1, -INFINITY);
        if (m0 <= -1e30f) {
          l0 *= 0.f;
#pragma unroll
          for (int i = 0; i < 8; ++i) { o[i][0] *= 0.f; o[i][1] *= 0.f; }
        }
        if (m1 <= -1e30f) {
          l1 *= 0.f;
#pragma unroll
          for (int i = 0; i < 8; ++i) { o[i][2] *= 0.f; o[i][3] *= 0.f; }
        }
        l0 += 0.f;
        l1 += 0.f;
        uint32_t zeros[4] = {};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
#pragma unroll
          for (int j = 0; j < 4; ++j) v2_mma_f16(o[i], zeros, 0, 0);
        }
      }
    }
  } else {
    consume(V2Phase<0>{});
  }

  // Finalize: divide by (l + exp2(sink * log2(e) - max)) -> scatter into sm_cod [16][DP] BF16 -> write out or RAQ!
  if constexpr (direct) {
    v2_write_q8<RawQ ? FixedK : 0>(o, tok, h_base, sink, freqs, m0, m1, l0, l1, oq, os);
    return;
  }
  __syncthreads();
  __nv_bfloat16* s_out = reinterpret_cast<__nv_bfloat16*>(sm_cod);   // [16][DP] = 16,640 B <= 32,768 B
  const float dn0 = (g < h_cnt)     ? (l0 + expf(sink[h_base + g]     - fmaxf(m0, -1e30f))) : 1.f;
  const float dn1 = (g + 8 < h_cnt) ? (l1 + expf(sink[h_base + g + 8] - fmaxf(m1, -1e30f))) : 1.f;
  const int d_base = 64 * w + 16 * t;
#pragma unroll
  for (int n = 0; n < 8; ++n) {
    if (g < h_cnt) {
      s_out[g * DP + d_base + n]     = __float2bfloat16(o[n][0] / dn0);
      s_out[g * DP + d_base + 8 + n] = __float2bfloat16(o[n][1] / dn0);
    }
    if (g + 8 < h_cnt) {
      s_out[(g + 8) * DP + d_base + n]     = __float2bfloat16(o[n][2] / dn1);
      s_out[(g + 8) * DP + d_base + 8 + n] = __float2bfloat16(o[n][3] / dn1);
    }
  }
  __syncthreads();

  if constexpr (!RAQ) {
    for (int i = tid; i < h_cnt * (D / 8); i += 256) {
      const int hh = i / (D / 8), c = (i % (D / 8)) * 8;
      *reinterpret_cast<uint4*>(out + ((long long)tok * H_stride + h_base + hh) * D + c) =
          *reinterpret_cast<const uint4*>(s_out + hh * DP + c);
    }
  } else {
    const int p2 = tid;   // 0..255 covers all D/2 = 256 pairs!
    const int d = p2 * 2;
    const float2 csn = d >= 448 ? reinterpret_cast<const float2*>(freqs)[(long long)tok * 32 + (p2 - 224)] : make_float2(1.f, 0.f);
    const float cs = csn.x, sn = csn.y;
    for (int hh = 0; hh < h_cnt; ++hh) {
      const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(s_out + hh * DP + d);
      float v0 = __bfloat162float(__low2bfloat16(b2)), v1 = __bfloat162float(__high2bfloat16(b2));
      if (d >= 448) {
        const float r0 = __fsub_rn(__fmul_rn(v0, cs), __fmul_rn(v1, sn));
        const float r1 = __fadd_rn(__fmul_rn(v0, sn), __fmul_rn(v1, cs));
        v0 = __bfloat162float(__float2bfloat16(r0));
        v1 = __bfloat162float(__float2bfloat16(r1));
      }
      float am = fmaxf(fabsf(v0), fabsf(v1));
      am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
      am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
      am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
      am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 8));
      const unsigned eb = raq_scale_eb(am);
      const float sc = __uint_as_float(eb << 23);
      if (oq) {
        *reinterpret_cast<uchar2*>(oq + ((long long)tok * H_stride + h_base + hh) * D + d) =
            make_uchar2(raq_byte_one(v0, sc), raq_byte_one(v1, sc));
        if ((d & 31) == 0) os[((long long)tok * H_stride + h_base + hh) * (D >> 5) + (d >> 5)] = (uint8_t)eb;
      } else {
        *reinterpret_cast<__nv_bfloat162*>(out + ((long long)tok * H_stride + h_base + hh) * D + d) =
            __halves2bfloat162(raq_quant_one(v0, sc), raq_quant_one(v1, sc));
      }
    }
  }
}

inline size_t smem_bytes(int H) { return (size_t)(TILE * DP + H * DP + 32 * TP) * 2 + (WARPS * 32 + 32) * 4; }
} // namespace

// shared memory needed for H heads (the caller falls back to the libtorch path when the device cannot give it)
// ds41-kernel-test uses a thread-local override so the same process can
// compare both output paths and assert which one was actually dispatched.
static thread_local int test_direct_q8 = -1;
static thread_local int direct_calls = 0;
extern "C" int ds41_test_direct_q8(int mode) {
  const int count = direct_calls;
  test_direct_q8 = mode;
  direct_calls = 0;
  return count;
}

extern "C" size_t ds41_sparse_attn_smem(int H) { return smem_bytes(H > 24 ? 16 : H); }
// workspace for the split path (T <= 16): T * 16 * (64 + H * 512) floats; ws = null disables the split
extern "C" size_t ds41_sparse_attn_ws_bytes(int T, int H) { return T <= 16 ? (size_t)T * 16 * (64 + (size_t)H * D) * 4 : 0; }
// Single-sequence path only. MODE 1/2 and the final reduction do not
// index the fixed-size Multi or use per-token grid barriers. The caller
// opts into the same reduction as a short call by requesting this scratch.
// Two 16-head passes (H>24) run serially in the same stream and reuse it.
static inline int single_splits(int K) {
  const int tiles = 1 + (K - 1) / TILE;
  return tiles < MAXSPLIT ? tiles : MAXSPLIT;
}
extern "C" size_t ds41_attn_single_ws(int T, int H, int K) {
  if (T <= 0 || T > 64 || H <= 0 || H > 32 || K <= TILE) return 0;
  const size_t heads = H > 24 ? 16 : H;
  return (size_t)T * single_splits(K) * (64 + heads * D) * sizeof(float);
}
// pools a / b / c with na / nb rows (b, c may be null), W window keys per query from `pos` / `start` (0: none), idx
// [T, K - W] the other indices.
// ds41-attn-bench: a kernel variant forced (0: the default)
static int g_attn_version = 0;
extern "C" int ds41_attn_version(int v) { g_attn_version = v; return 0; }
static int sparse_attn_impl(const void* q, const void* a, int na, const void* b, int nb, const void* c, int c_packed, int W, long long start,
                            long long lo, const int64_t* pos, const int64_t* idx, const float* sink, void* out, int T, int H, int K,
                            float scale, void* ws, const float* freqs, cudaStream_t st, void* oq = nullptr, void* os = nullptr, size_t span_bytes = 0, int raw_q = 0) {
  if (!b) nb = 0;
  if (!c && !b) na = 0x7fffffff;
  if (freqs && !pos) return 1;
  Pools pl{(const __nv_bfloat16*)a, (const __nv_bfloat16*)b, (const __nv_bfloat16*)c, na, nb, W, start, pos, lo, 0, c_packed};
  // the pipelined MODE 0 tile loads (DS41_ATTN_PIPE=0 the one-tile-at-a-time loop; the same bits)
  static const bool pipe_on = !(std::getenv("DS41_ATTN_PIPE") && std::getenv("DS41_ATTN_PIPE")[0] == '0');
  pl.pipe = pipe_on;
  if (T < 1 || H < 1 || H > 64 || K < 1) return 1;
  const size_t sm = smem_bytes(H > 24 ? 16 : H);
  const int tiles = (K + TILE - 1) / TILE;
  const int S = (T <= 64 && H <= 32 && ws) ? single_splits(K) : 1;
  float* pmx = (float*)ws;
  float* pden = ws ? pmx + (size_t)T * S * 32 : nullptr;
  float* po = ws ? pden + (size_t)T * S * 32 : nullptr;
  const __nv_bfloat16* Q = (const __nv_bfloat16*)q; __nv_bfloat16* O = (__nv_bfloat16*)out;
  uint8_t* OQ = (uint8_t*)oq; uint8_t* OS = (uint8_t*)os;
  // MODE 3 needs all T * S CTAs resident at once (one per SM: the shared memory); DS41_ATTN_FUSED=0 the 3-kernel path
  static int sms = 0; if (!sms) cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
  static const bool fused_on = !(std::getenv("DS41_ATTN_FUSED") && std::getenv("DS41_ATTN_FUSED")[0] == '0');
  static const bool online_on = !(std::getenv("DS41_ATTN_ONLINE") && std::getenv("DS41_ATTN_ONLINE")[0] == '0');
  const bool use_online = (g_attn_version == 2) || (g_attn_version == 0 && online_on);
  const bool fused = fused_on && T <= MAXTOK && T * S <= sms;
  static const Multi none{};
  static const bool direct = std::getenv("DS41_ATTN_DIRECT_Q8") && std::getenv("DS41_ATTN_DIRECT_Q8")[0] == '1';
  const bool use_direct = test_direct_q8 < 0 ? direct : test_direct_q8 != 0;
  const size_t win_bytes = ((size_t)T + 127) * D * sizeof(uint16_t);
  const bool span = ws && use_direct && use_online && freqs && OQ && OS && a && b && na == 128 && nb >= T
                 && H == 64 && T > 16 && W == 128 && (K == 128 || (K == 640 && pl.c_packed))
                 && span_bytes >= win_bytes + (size_t)T * 32 * sizeof(float2);
  static const bool reuse = std::getenv("DS41_ATTN_PACK_IDX") &&
                            std::getenv("DS41_ATTN_PACK_IDX")[0] == '1';
  static const bool distributed = std::getenv("DS41_ATTN_WINDOW_REDUCE") &&
                                  std::getenv("DS41_ATTN_WINDOW_REDUCE")[0] == '1';
  // Decline before touching outputs or workspace. Only a full encoder
  // window is allowed to consume a query that still needs forward RoPE.
  if (raw_q<0 || raw_q>2 || (raw_q==2 && (K!=128 || !idx))) return -1;
  if (raw_q && (!span || distributed || (K == 640 && !reuse))) return -1;
  const float* mode0_freqs = freqs;
  if (span) {
    auto* cs = reinterpret_cast<float2*>(static_cast<uint8_t*>(ws) + win_bytes);
    v2_prepare_window<<<(T + 127 + 3) / 4, 256, 0, st>>>(pl, static_cast<uint4*>(ws), freqs, cs, T);
    if (auto err = cudaGetLastError(); err != cudaSuccess) return (int)err;
    // Retain both pool sizes. Compressed indices follow the full ring
    // and full current chunk even when the query slice starts later.
    pl.a = static_cast<const __nv_bfloat16*>(ws);
    mode0_freqs = reinterpret_cast<const float*>(cs);
  } else if (S == 1 && freqs) {
    static float2* cs_buf = nullptr;
    static int cs_cap = 0;
    if (T > cs_cap) {
      if (cs_buf) cudaFree(cs_buf);
      cs_cap = T < 8192 ? 8192 : T;
      if (cudaMalloc(&cs_buf, (size_t)cs_cap * 32 * sizeof(float2)) != cudaSuccess) { cs_buf = nullptr; cs_cap = 0; return 2; }
    }
    rope_cs_kernel<<<T, 32, 0, st>>>(pos, freqs, cs_buf, T);
    mode0_freqs = reinterpret_cast<const float*>(cs_buf);
  }
#define DS41_ATTN_LAUNCH(MT, Qq, sk, Oo, Oqq, Oss, Hh, Hs) do { \
    static size_t set[3] = {0, 0, 0}; \
    if (sm > set[0]) { \
      if (cudaFuncSetAttribute(sparse_attn_kernel<MT, 0, false, false, false, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm) || \
          cudaFuncSetAttribute(sparse_attn_kernel<MT, 0, true, false, false, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm) || \
          cudaFuncSetAttribute(sparse_attn_kernel<MT, 0, false, false, false, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm) || \
          cudaFuncSetAttribute(sparse_attn_kernel<MT, 0, true, false, false, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm) || \
          cudaFuncSetAttribute(sparse_attn_kernel<MT, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm) || \
          cudaFuncSetAttribute(sparse_attn_kernel<MT, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm) || \
          cudaFuncSetAttribute(sparse_attn_kernel<MT, 3, true, false, false, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm) || \
          cudaFuncSetAttribute(sparse_attn_kernel<MT, 3, true, false, false, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm) || \
          cudaFuncSetAttribute(sparse_attn_online_kernel<MT, false, true, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm) || \
          cudaFuncSetAttribute(sparse_attn_online_kernel<MT, true, true, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm) || \
          cudaFuncSetAttribute(sparse_attn_online_kernel<MT, false, true, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm) || \
          cudaFuncSetAttribute(sparse_attn_online_kernel<MT, true, true, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm)) { cudaGetLastError(); return 2; } \
      set[0] = sm; } \
    if (S > 1 && fused && (tiles + S - 1) / S <= MAXT) { \
      if (freqs) pdl_launch((sparse_attn_kernel<MT, 3, true, false, false, false, true>), dim3(dim3(S, T)), dim3(WARPS * 32), sm, st, Qq, pl, idx, sk, Oo, Hh, K, scale, pmx, pden, po, none, Hs, freqs, Oqq, Oss); \
      else pdl_launch((sparse_attn_kernel<MT, 3, true, false, false, false, false>), dim3(dim3(S, T)), dim3(WARPS * 32), sm, st, Qq, pl, idx, sk, Oo, Hh, K, scale, pmx, pden, po, none, Hs, (const float*)nullptr, (uint8_t*)nullptr, (uint8_t*)nullptr); \
    } else if (S == 1 && use_online) { \
      const bool hw = pl.c_packed && pf_attn_hwdq_on(); \
      if (freqs && hw) pdl_launch((sparse_attn_online_kernel<MT, true, true, false, true>), dim3(T), dim3(MT * 128), sm, st, Qq, pl, idx, sk, Oo, Hh, K, scale, Hs, mode0_freqs, Oqq, Oss); \
      else if (freqs) pdl_launch((sparse_attn_online_kernel<MT, true, true, false, false>), dim3(T), dim3(MT * 128), sm, st, Qq, pl, idx, sk, Oo, Hh, K, scale, Hs, mode0_freqs, Oqq, Oss); \
      else if (hw) pdl_launch((sparse_attn_online_kernel<MT, false, true, false, true>), dim3(T), dim3(MT * 128), sm, st, Qq, pl, idx, sk, Oo, Hh, K, scale, Hs, (const float*)nullptr, (uint8_t*)nullptr, (uint8_t*)nullptr); \
      else pdl_launch((sparse_attn_online_kernel<MT, false, true, false, false>), dim3(T), dim3(MT * 128), sm, st, Qq, pl, idx, sk, Oo, Hh, K, scale, Hs, (const float*)nullptr, (uint8_t*)nullptr, (uint8_t*)nullptr); \
    } else if (S == 1 && tiles <= MAXT) { \
      if (freqs) pdl_launch((sparse_attn_kernel<MT, 0, true, false, false, false, true>), dim3(T), dim3(WARPS * 32), sm, st, Qq, pl, idx, sk, Oo, Hh, K, scale, nullptr, nullptr, nullptr, none, Hs, mode0_freqs, Oqq, Oss); \
      else pdl_launch((sparse_attn_kernel<MT, 0, true, false, false, false, false>), dim3(T), dim3(WARPS * 32), sm, st, Qq, pl, idx, sk, Oo, Hh, K, scale, nullptr, nullptr, nullptr, none, Hs, (const float*)nullptr, (uint8_t*)nullptr, (uint8_t*)nullptr); \
    } else if (S == 1) { \
      if (freqs) pdl_launch((sparse_attn_kernel<MT, 0, false, false, false, false, true>), dim3(T), dim3(WARPS * 32), sm, st, Qq, pl, idx, sk, Oo, Hh, K, scale, nullptr, nullptr, nullptr, none, Hs, mode0_freqs, Oqq, Oss); \
      else pdl_launch((sparse_attn_kernel<MT, 0, false, false, false, false, false>), dim3(T), dim3(WARPS * 32), sm, st, Qq, pl, idx, sk, Oo, Hh, K, scale, nullptr, nullptr, nullptr, none, Hs, (const float*)nullptr, (uint8_t*)nullptr, (uint8_t*)nullptr); \
    } else { pdl_launch((sparse_attn_kernel<MT, 1>), dim3(dim3(T, S)), dim3(WARPS * 32), sm, st, Qq, pl, idx, sk, Oo, Hh, K, scale, pmx, pden, po, none, Hs, (const float*)nullptr, (uint8_t*)nullptr, (uint8_t*)nullptr); \
             pdl_launch((sparse_attn_kernel<MT, 2>), dim3(dim3(T, S)), dim3(WARPS * 32), sm, st, Qq, pl, idx, sk, Oo, Hh, K, scale, pmx, pden, po, none, Hs, (const float*)nullptr, (uint8_t*)nullptr, (uint8_t*)nullptr); \
             pdl_launch(attn_fin_kernel<false>, dim3(dim3(T, Hh)), dim3(128), 0, st, pmx, pden, po, sk, Oo, Hh, S, none, (const Multi*)nullptr, Hs, pos, freqs, Oqq, Oss); } } while (0)
  static const bool pf_attn_v2 = !(std::getenv("DS41_PF_ATTN_V2") && std::getenv("DS41_PF_ATTN_V2")[0] == '0');
  if (S == 1 && use_online && (pf_attn_v2 || H > 32) && (pl.c_packed || K == pl.W) && pl.W > 0 && (pl.W % kV2WinBlk == 0) && (T > 64 || (H > 32 && T > 16))) {
    static bool v2_set = false;
    if (!v2_set) {
      if (cudaFuncSetAttribute(sparse_attn_v2_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, kV2Smem) ||
          cudaFuncSetAttribute(sparse_attn_v2_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, kV2Smem)) {
        cudaGetLastError(); return 2;
      }
      v2_set = true;
    }
    const dim3 gr((unsigned)((H + 15) / 16), (unsigned)T);
    // H=64 encoder only. Packed history and the 128-row ring retain their
    // original formats. The two variants fit the default 48 KiB limit.
    if (use_direct && mode0_freqs && OQ && OS && H == 64 && W == 128 && (K == 640 || K == 128)) {
      if (test_direct_q8 > 0) direct_calls += span ? 2 : 1;
      if (span) {
        if (raw_q) {
          if (raw_q==2)
            return (int)pdl_launch((sparse_attn_v2_kernel<true, 128, true, false, false, true, true>), gr, dim3(256), kV2Smem, st,
                                   Q, pl, idx, sink, O, H, K, scale, H, mode0_freqs, OQ, OS);
          static const int tile = [] {
            const char* s = std::getenv("DS41_ATTN_TILES");
            if (s && !std::strcmp(s, "1")) return 1;
            if (s && !std::strcmp(s, "2")) return 2;
            if (s && !std::strcmp(s, "3")) return 3;
            return 0;
          }();
          if (tile == 3) {
            static const bool seen = [] {
              std::fprintf(stderr, "[ds41-attn] headwise window softmax with raw Q\n");
              return true;
            }();
            (void)seen;
            if (K == 128)
              return (int)pdl_launch((sparse_attn_v2_kernel<true, 128, true, false, true, true, false, true>),
                                     gr, dim3(256), kV2Smem, st, Q, pl, idx, sink, O, H, K, scale, H, mode0_freqs, OQ, OS);
            if (pl.start == 0)
              return (int)pdl_launch((sparse_attn_v2_kernel<true, 640, true, true, true, true, false, true, true>),
                                     gr, dim3(256), kV2Smem, st, Q, pl, idx, sink, O, H, K, scale, H, mode0_freqs, OQ, OS);
            return (int)pdl_launch((sparse_attn_v2_kernel<true, 640, true, true, true, true, false, true>),
                                   gr, dim3(256), kV2Smem, st, Q, pl, idx, sink, O, H, K, scale, H, mode0_freqs, OQ, OS);
          }
          if (tile && K == 640) {
            static const bool seen = [] {
              std::fprintf(stderr, "[ds41-attn] packed scale quads K=640\n");
              return true;
            }();
            (void)seen;
            if (pl.start == 0)
              return (int)pdl_launch((sparse_attn_v2_kernel<true, 640, true, true, false, true, false, true, true>),
                                     gr, dim3(256), kV2Smem, st, Q, pl, idx, sink, O, H, K, scale, H, mode0_freqs, OQ, OS);
            return (int)pdl_launch((sparse_attn_v2_kernel<true, 640, true, true, false, true, false, true>),
                                   gr, dim3(256), kV2Smem, st, Q, pl, idx, sink, O, H, K, scale, H, mode0_freqs, OQ, OS);
          }
          if (tile == 2 && K == 128) {
            static const bool seen = [] {
              std::fprintf(stderr, "[ds41-attn] masked weights K=128\n");
              return true;
            }();
            (void)seen;
            return (int)pdl_launch((sparse_attn_v2_kernel<true, 128, true, false, false, true, false, true>),
                                   gr, dim3(256), kV2Smem, st, Q, pl, idx, sink, O, H, K, scale, H, mode0_freqs, OQ, OS);
          }
          if (K == 640)
            return (int)pdl_launch((sparse_attn_v2_kernel<true, 640, true, true, false, true>), gr, dim3(256), kV2Smem, st,
                                   Q, pl, idx, sink, O, H, K, scale, H, mode0_freqs, OQ, OS);
          return (int)pdl_launch((sparse_attn_v2_kernel<true, 128, true, false, false, true>), gr, dim3(256), kV2Smem, st,
                                 Q, pl, idx, sink, O, H, K, scale, H, mode0_freqs, OQ, OS);
        }
        auto run_window = [&](auto flag) {
          constexpr bool D = decltype(flag)::value;
          if (K == 640 && reuse)
            return (int)pdl_launch((sparse_attn_v2_kernel<true, 640, true, true, D>), gr, dim3(256), kV2Smem, st,
                                   Q, pl, idx, sink, O, H, K, scale, H, mode0_freqs, OQ, OS);
          if (K == 640)
            return (int)pdl_launch((sparse_attn_v2_kernel<true, 640, true, false, D>), gr, dim3(256), kV2Smem, st,
                                   Q, pl, idx, sink, O, H, K, scale, H, mode0_freqs, OQ, OS);
          return (int)pdl_launch((sparse_attn_v2_kernel<true, 128, true, false, D>), gr, dim3(256), kV2Smem, st,
                                 Q, pl, idx, sink, O, H, K, scale, H, mode0_freqs, OQ, OS);
        };
        return distributed ? run_window(V2Phase<1>{}) : run_window(V2Phase<0>{});
      }
      if (K == 640)
        return (int)pdl_launch((sparse_attn_v2_kernel<true, 640>), gr, dim3(256), kV2Smem, st,
                               Q, pl, idx, sink, O, H, K, scale, H, mode0_freqs, OQ, OS);
      return (int)pdl_launch((sparse_attn_v2_kernel<true, 128>), gr, dim3(256), kV2Smem, st,
                             Q, pl, idx, sink, O, H, K, scale, H, mode0_freqs, OQ, OS);
    }
    if (freqs) pdl_launch((sparse_attn_v2_kernel<true>), gr, dim3(256), kV2Smem, st, Q, pl, idx, sink, O, H, K, scale, H, mode0_freqs, OQ, OS);
    else pdl_launch((sparse_attn_v2_kernel<false>), gr, dim3(256), kV2Smem, st, Q, pl, idx, sink, O, H, K, scale, H, (const float*)nullptr, (uint8_t*)nullptr, (uint8_t*)nullptr);
    return (int)cudaGetLastError();
  }
  if (H > 32) return 2;
  static const bool online_h32 = !(std::getenv("DS41_ATTN_H32") && std::getenv("DS41_ATTN_H32")[0] == '0');
  if (H > 24 && S == 1 && use_online && online_h32) {
    const bool use_stg = pf_attn_stg_on() && pl.c_packed && pl.W > 0 && (pl.W % OTILE) == 0;
    const bool hw = pl.c_packed && pf_attn_hwdq_on();
    const size_t sm_sb = (size_t)((OTILE + H) * DP + 32 * OTP) * 2 + (WARPS * 32 + 32) * 4
                       + (use_stg ? (size_t)(2 * OTILE * CKV_PACKED_BYTES) : 0);
    static size_t set_sb = 0;
    if (sm_sb > set_sb) {
      if (cudaFuncSetAttribute(sparse_attn_online_kernel<2, false, false, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm_sb) ||
          cudaFuncSetAttribute(sparse_attn_online_kernel<2, true, false, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm_sb) ||
          cudaFuncSetAttribute(sparse_attn_online_kernel<2, false, false, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm_sb) ||
          cudaFuncSetAttribute(sparse_attn_online_kernel<2, true, false, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm_sb) ||
          cudaFuncSetAttribute(sparse_attn_online_kernel<2, false, false, true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm_sb) ||
          cudaFuncSetAttribute(sparse_attn_online_kernel<2, true, false, true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm_sb) ||
          cudaFuncSetAttribute(sparse_attn_online_kernel<2, false, false, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm_sb) ||
          cudaFuncSetAttribute(sparse_attn_online_kernel<2, true, false, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm_sb)) {
        cudaGetLastError(); return 2;
      }
      set_sb = sm_sb;
    }
    if (use_stg) {
      if (freqs && hw) pdl_launch((sparse_attn_online_kernel<2, true, false, true, true>), dim3(T), dim3(256), sm_sb, st, Q, pl, idx, sink, O, H, K, scale, H, mode0_freqs, OQ, OS);
      else if (freqs) pdl_launch((sparse_attn_online_kernel<2, true, false, true, false>), dim3(T), dim3(256), sm_sb, st, Q, pl, idx, sink, O, H, K, scale, H, mode0_freqs, OQ, OS);
      else if (hw) pdl_launch((sparse_attn_online_kernel<2, false, false, true, true>), dim3(T), dim3(256), sm_sb, st, Q, pl, idx, sink, O, H, K, scale, H, (const float*)nullptr, (uint8_t*)nullptr, (uint8_t*)nullptr);
      else pdl_launch((sparse_attn_online_kernel<2, false, false, true, false>), dim3(T), dim3(256), sm_sb, st, Q, pl, idx, sink, O, H, K, scale, H, (const float*)nullptr, (uint8_t*)nullptr, (uint8_t*)nullptr);
    } else {
      if (freqs && hw) pdl_launch((sparse_attn_online_kernel<2, true, false, false, true>), dim3(T), dim3(256), sm_sb, st, Q, pl, idx, sink, O, H, K, scale, H, mode0_freqs, OQ, OS);
      else if (freqs) pdl_launch((sparse_attn_online_kernel<2, true, false, false, false>), dim3(T), dim3(256), sm_sb, st, Q, pl, idx, sink, O, H, K, scale, H, mode0_freqs, OQ, OS);
      else if (hw) pdl_launch((sparse_attn_online_kernel<2, false, false, false, true>), dim3(T), dim3(256), sm_sb, st, Q, pl, idx, sink, O, H, K, scale, H, (const float*)nullptr, (uint8_t*)nullptr, (uint8_t*)nullptr);
      else pdl_launch((sparse_attn_online_kernel<2, false, false, false, false>), dim3(T), dim3(256), sm_sb, st, Q, pl, idx, sink, O, H, K, scale, H, (const float*)nullptr, (uint8_t*)nullptr, (uint8_t*)nullptr);
    }
  } else if (H > 24) {
    for (int h0 = 0; h0 < H; h0 += 16) {
      const int hs = (H - h0 < 16) ? (H - h0) : 16;
      DS41_ATTN_LAUNCH(1, Q + (long long)h0 * D, sink + h0, O ? O + (long long)h0 * D : nullptr, OQ ? OQ + (long long)h0 * D : nullptr, OS ? OS + (long long)h0 * (D >> 5) : nullptr, hs, H);
    }
  } else if (H <= 16) DS41_ATTN_LAUNCH(1, Q, sink, O, OQ, OS, H, H);
  else DS41_ATTN_LAUNCH(2, Q, sink, O, OQ, OS, H, H);
#undef DS41_ATTN_LAUNCH
  return (int)cudaGetLastError();
}
extern "C" int ds41_sparse_attn(const void* q, const void* a, int na, const void* b, int nb, const void* c, int c_packed, int W, long long start,
                                long long lo, const int64_t* pos, const int64_t* idx, const float* sink, void* out, int T, int H, int K,
                                float scale, void* ws, cudaStream_t st) {
  return sparse_attn_impl(q, a, na, b, nb, c, c_packed, W, start, lo, pos, idx, sink, out, T, H, K, scale, ws, nullptr, st);
}
extern "C" int ds41_sparse_attn_raq(const void* q, const void* a, int na, const void* b, int nb, const void* c, int c_packed, int W, long long start,
                                    long long lo, const int64_t* pos, const int64_t* idx, const float* sink, const float* freqs, void* out,
                                    int T, int H, int K, float scale, void* ws, cudaStream_t st) {
  return sparse_attn_impl(q, a, na, b, nb, c, c_packed, W, start, lo, pos, idx, sink, out, T, H, K, scale, ws, freqs, st);
}
extern "C" int ds41_sparse_attn_raq_q8(const void* q, const void* a, int na, const void* b, int nb, const void* c, int c_packed, int W, long long start,
                                       long long lo, const int64_t* pos, const int64_t* idx, const float* sink, const float* freqs, void* oq, void* os,
                                       int T, int H, int K, float scale, void* ws, cudaStream_t st) {
  return sparse_attn_impl(q, a, na, b, nb, c, c_packed, W, start, lo, pos, idx, sink, nullptr, T, H, K, scale, ws, freqs, st, oq, os);
}
// Explicit extent keeps the original C interface and ordinary invocations independent.
extern "C" int ds41_sparse_attn_raq_q8_ws_q(const void* q, const void* a, int na, const void* b, int nb, const void* c, int c_packed, int W, long long start,
                                       long long lo, const int64_t* pos, const int64_t* idx, const float* sink, const float* freqs, void* oq, void* os,
                                       int T, int H, int K, float scale, void* ws, size_t span_bytes, int raw_q, cudaStream_t st) {
  return sparse_attn_impl(q, a, na, b, nb, c, c_packed, W, start, lo, pos, idx, sink, nullptr, T, H, K, scale, ws, freqs, st, oq, os, span_bytes, raw_q);
}

// Several sequences' rows in one launch (decode / verify batches): q / out [T, H, 512] of all rows (sequence s owns rows
// [off_s, off_s + n), in order), pos [T] of all rows, W window keys; per sequence its ring a (na rows), chunk keys b
// (n rows), compressed pool c (or null), start, lo and indices idx [n, K - W]. Every token gets the split count its
// sequence would get alone (the same bits); <= 16 rows, each sequence's keys over >= 2 tiles, else 2 (the caller runs
// the sequences one by one). DS41_ATTN_MULTI=2 always takes the three-launch path (tests).
struct Ds41AttnSeq { const void* a; const void* b; const void* c; const int64_t* idx; long long start, lo; int na, n, K, c_packed; const uint8_t* anc; };
// md_dev: launch the DEVM kernels reading pools / indices from that device Multi (graph capture); host_out: only write
// this call's Multi into host_out (the bytes to upload to md_dev before a replay) and launch nothing
static int sparse_attn_multi_impl(const void* q, const Ds41AttnSeq* seqs, int nseq, int W, const int64_t* pos, const float* sink, void* out,
                                  int H, float scale, void* ws, cudaStream_t st, const void* md_dev, void* host_out, int* fused_out = nullptr, const float* freqs = nullptr,
                                  void* oq = nullptr, void* os = nullptr) {
  static int sms = 0; if (!sms) cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
  static const bool fused_on = !(std::getenv("DS41_ATTN_FUSED") && std::getenv("DS41_ATTN_FUSED")[0] == '0');
  if (!fused_on || (!ws && !host_out) || H < 1 || H > 32 || nseq < 1) return 2;
  Multi mt{};
  int T = 0, ctas = 0, smax = 1;
  for (int i = 0; i < nseq; ++i) {
    const Ds41AttnSeq& d = seqs[i];
    const int tiles = (d.K + TILE - 1) / TILE, S = tiles < 16 ? tiles : 16;
    if (d.n < 1 || d.K < 1 || T + d.n > MAXTOK || S < 2) return 2;
    Pools pl{(const __nv_bfloat16*)d.a, (const __nv_bfloat16*)d.b, (const __nv_bfloat16*)d.c, d.na, d.b ? d.n : 0, W, d.start, pos, d.lo, 0, d.c_packed};
    if (!d.c && !d.b) pl.na = 0x7fffffff;
    for (int r = 0; r < d.n; ++r, ++T) {
      mt.pl[T] = pl; mt.idx[T] = d.idx + (long long)r * (d.K - W); mt.K[T] = d.K; mt.S[T] = S;
      mt.is_tree[T] = d.anc != nullptr ? 1 : 0;
      if (d.anc) std::memcpy(mt.anc[T], d.anc + (size_t)r * 16, 16);
    }
    ctas += d.n * S;
    smax = S > smax ? S : smax;
  }
  // all CTAs resident at once: the fused split path (as each sequence alone when its own CTAs fit, and its tiles per
  // split stay within the score cache); else partial maxima / partial PV / finalize (the same sums in the same order)
  static const bool force3 = std::getenv("DS41_ATTN_MULTI") && std::getenv("DS41_ATTN_MULTI")[0] == '2';
  bool fused = ctas <= sms && !force3;
  for (int i = 0; i < T; ++i) { const int tiles = (mt.K[i] + TILE - 1) / TILE; fused = fused && (tiles + mt.S[i] - 1) / mt.S[i] <= MAXT; }
  // host_out: 0, or 1 when some row's tiles per split exceed MAXT (a graph captured with the fused launch no longer applies)
  if (host_out) { memcpy(host_out, &mt, sizeof(Multi)); for (int i = 0; i < T; ++i) if ((((mt.K[i] + TILE - 1) / TILE) + mt.S[i] - 1) / mt.S[i] > MAXT) return 1; return 0; }
  const size_t sm = smem_bytes(H > 24 ? 16 : H);
  float* pmx = (float*)ws; float* pden = pmx + (size_t)T * MAXSPLIT * 32; float* po = pden + (size_t)T * MAXSPLIT * 32;
  const __nv_bfloat16* Q = (const __nv_bfloat16*)q; __nv_bfloat16* O = (__nv_bfloat16*)out;
  uint8_t* OQ = (uint8_t*)oq; uint8_t* OS = (uint8_t*)os;
  const Pools none{};
#define DS41_ATTN_MULTI(MT, Qq, sk, Oo, Oqq, Oss, Hh, Hs) do { \
    static size_t set = 0; \
    if (sm > set) { \
      if (cudaFuncSetAttribute(sparse_attn_kernel<MT, 3, true, true, false, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm) || \
          cudaFuncSetAttribute(sparse_attn_kernel<MT, 3, true, true, false, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm) || \
          cudaFuncSetAttribute(sparse_attn_kernel<MT, 1, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm) || \
          cudaFuncSetAttribute(sparse_attn_kernel<MT, 2, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm)) { cudaGetLastError(); return 2; } \
      set = sm; } \
    if (md_dev) { \
      static size_t setd = 0; \
      if (sm > setd) { \
        if (cudaFuncSetAttribute(sparse_attn_kernel<MT, 3, true, true, true, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm) || \
            cudaFuncSetAttribute(sparse_attn_kernel<MT, 3, true, true, true, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm) || \
            cudaFuncSetAttribute(sparse_attn_kernel<MT, 1, false, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm) || \
            cudaFuncSetAttribute(sparse_attn_kernel<MT, 2, false, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm)) { cudaGetLastError(); return 2; } \
        setd = sm; } \
      const int64_t* MD = (const int64_t*)md_dev; \
      const bool fd = T * MAXSPLIT <= sms && fused && !force3; \
      if (fused_out) *fused_out = fd; \
      if (fd) { \
        if (freqs) pdl_launch((sparse_attn_kernel<MT, 3, true, true, true, false, true>), dim3(dim3(MAXSPLIT, T)), dim3(WARPS * 32), sm, st, Qq, none, MD, sk, Oo, Hh, 0, scale, pmx, pden, po, mt, Hs, freqs, Oqq, Oss); \
        else pdl_launch((sparse_attn_kernel<MT, 3, true, true, true, false, false>), dim3(dim3(MAXSPLIT, T)), dim3(WARPS * 32), sm, st, Qq, none, MD, sk, Oo, Hh, 0, scale, pmx, pden, po, mt, Hs, (const float*)nullptr, (uint8_t*)nullptr, (uint8_t*)nullptr); \
      } else { pdl_launch((sparse_attn_kernel<MT, 1, false, true, true>), dim3(dim3(T, MAXSPLIT)), dim3(WARPS * 32), sm, st, Qq, none, MD, sk, Oo, Hh, 0, scale, pmx, pden, po, mt, Hs, (const float*)nullptr, (uint8_t*)nullptr, (uint8_t*)nullptr); \
               pdl_launch((sparse_attn_kernel<MT, 2, false, true, true>), dim3(dim3(T, MAXSPLIT)), dim3(WARPS * 32), sm, st, Qq, none, MD, sk, Oo, Hh, 0, scale, pmx, pden, po, mt, Hs, (const float*)nullptr, (uint8_t*)nullptr, (uint8_t*)nullptr); \
               pdl_launch((attn_fin_kernel<true, true>), dim3(dim3(T, Hh)), dim3(128), 0, st, pmx, pden, po, sk, Oo, Hh, 0, mt, (const Multi*)md_dev, Hs, pos, freqs, Oqq, Oss); } \
      break; } \
    if (fused) { \
      if (freqs) pdl_launch((sparse_attn_kernel<MT, 3, true, true, false, false, true>), dim3(dim3(smax, T)), dim3(WARPS * 32), sm, st, Qq, none, (const int64_t*)nullptr, sk, Oo, Hh, 0, scale, pmx, pden, po, mt, Hs, freqs, Oqq, Oss); \
      else pdl_launch((sparse_attn_kernel<MT, 3, true, true, false, false, false>), dim3(dim3(smax, T)), dim3(WARPS * 32), sm, st, Qq, none, (const int64_t*)nullptr, sk, Oo, Hh, 0, scale, pmx, pden, po, mt, Hs, (const float*)nullptr, (uint8_t*)nullptr, (uint8_t*)nullptr); \
    } else { pdl_launch((sparse_attn_kernel<MT, 1, false, true>), dim3(dim3(T, smax)), dim3(WARPS * 32), sm, st, Qq, none, (const int64_t*)nullptr, sk, Oo, Hh, 0, scale, pmx, pden, po, mt, Hs, (const float*)nullptr, (uint8_t*)nullptr, (uint8_t*)nullptr); \
             pdl_launch((sparse_attn_kernel<MT, 2, false, true>), dim3(dim3(T, smax)), dim3(WARPS * 32), sm, st, Qq, none, (const int64_t*)nullptr, sk, Oo, Hh, 0, scale, pmx, pden, po, mt, Hs, (const float*)nullptr, (uint8_t*)nullptr, (uint8_t*)nullptr); \
             pdl_launch(attn_fin_kernel<true>, dim3(dim3(T, Hh)), dim3(128), 0, st, pmx, pden, po, sk, Oo, Hh, 0, mt, (const Multi*)nullptr, Hs, pos, freqs, Oqq, Oss); } } while (0)
  if (H > 24) {
    for (int h0 = 0; h0 < H; h0 += 16) {
      const int hs = (H - h0 < 16) ? (H - h0) : 16;
      DS41_ATTN_MULTI(1, Q + (long long)h0 * D, sink + h0, O ? O + (long long)h0 * D : nullptr, OQ ? OQ + (long long)h0 * D : nullptr, OS ? OS + (long long)h0 * (D >> 5) : nullptr, hs, H);
    }
  } else if (H <= 16) DS41_ATTN_MULTI(1, Q, sink, O, OQ, OS, H, H);
  else DS41_ATTN_MULTI(2, Q, sink, O, OQ, OS, H, H);
#undef DS41_ATTN_MULTI
  return (int)cudaGetLastError();
}

extern "C" int ds41_sparse_attn_multi(const void* q, const Ds41AttnSeq* seqs, int nseq, int W, const int64_t* pos, const float* sink, void* out,
                                      int H, float scale, void* ws, cudaStream_t st) {
  return sparse_attn_multi_impl(q, seqs, nseq, W, pos, sink, out, H, scale, ws, st, nullptr, nullptr);
}
// DS41_MID_GRAPH: the same launch reading the rows' pools / indices from md_dev (a device Multi of ds41_attn_multi_bytes();
// fill it with ds41_attn_multi_build for this step's sequences before every replay)
// (*fused_out: whether the fused single launch was captured)
extern "C" int ds41_sparse_attn_multi_dev(const void* q, const Ds41AttnSeq* seqs, int nseq, int W, const int64_t* pos, const float* sink, void* out,
                                          int H, float scale, void* ws, const void* md_dev, int* fused_out, cudaStream_t st) {
  return sparse_attn_multi_impl(q, seqs, nseq, W, pos, sink, out, H, scale, ws, st, md_dev, nullptr, fused_out);
}
extern "C" int ds41_sparse_attn_multi_raq(const void* q, const Ds41AttnSeq* seqs, int nseq, int W, const int64_t* pos, const float* sink, const float* freqs, void* out,
                                          int H, float scale, void* ws, cudaStream_t st) {
  return sparse_attn_multi_impl(q, seqs, nseq, W, pos, sink, out, H, scale, ws, st, nullptr, nullptr, nullptr, freqs);
}
extern "C" int ds41_sparse_attn_multi_dev_raq(const void* q, const Ds41AttnSeq* seqs, int nseq, int W, const int64_t* pos, const float* sink, const float* freqs, void* out,
                                              int H, float scale, void* ws, const void* md_dev, int* fused_out, cudaStream_t st) {
  return sparse_attn_multi_impl(q, seqs, nseq, W, pos, sink, out, H, scale, ws, st, md_dev, nullptr, fused_out, freqs);
}
extern "C" int ds41_sparse_attn_multi_raq_q8(const void* q, const Ds41AttnSeq* seqs, int nseq, int W, const int64_t* pos, const float* sink, const float* freqs, void* oq, void* os,
                                             int H, float scale, void* ws, cudaStream_t st) {
  return sparse_attn_multi_impl(q, seqs, nseq, W, pos, sink, nullptr, H, scale, ws, st, nullptr, nullptr, nullptr, freqs, oq, os);
}
extern "C" int ds41_sparse_attn_multi_dev_raq_q8(const void* q, const Ds41AttnSeq* seqs, int nseq, int W, const int64_t* pos, const float* sink, const float* freqs, void* oq, void* os,
                                                 int H, float scale, void* ws, const void* md_dev, int* fused_out, cudaStream_t st) {
  return sparse_attn_multi_impl(q, seqs, nseq, W, pos, sink, nullptr, H, scale, ws, st, md_dev, nullptr, fused_out, freqs, oq, os);
}
extern "C" int ds41_attn_multi_build(const Ds41AttnSeq* seqs, int nseq, int W, const int64_t* pos, int H, void* host_out) {
  return sparse_attn_multi_impl(nullptr, seqs, nseq, W, pos, nullptr, nullptr, H, 1.f, nullptr, nullptr, nullptr, host_out);
}
extern "C" size_t ds41_attn_multi_bytes() { return sizeof(Multi); }
// MTP window attention in one launch reading per-sequence (win_ptr, nwin) from device MtpMidDesc (DS41_MTP_SINGLE_GRAPH).
// q / out [bsz * blk, H, 512] BF16, kv [bsz * blk, 512] BF16 (sequence b owns rows [b * blk, +blk)).
extern "C" size_t ds41_mtp_mid_desc_bytes() { return sizeof(MtpMidDesc); }
extern "C" int ds41_mtp_mid_desc_fill(const void* const* wins, const int* nwins, int bsz, void* host_out) {
  if (bsz < 1 || bsz > MTP_MAX_B) return 1;
  MtpMidDesc d{};
  for (int i = 0; i < bsz; ++i) { d.win[i] = (const __nv_bfloat16*)wins[i]; d.nwin[i] = nwins[i]; }
  std::memcpy(host_out, &d, sizeof(d));
  return 0;
}
extern "C" size_t ds41_mtp_window_attn_ws_bytes(int bsz, int blk, int H, int W) {
  const int T = bsz * blk, tiles = (W + blk + TILE - 1) / TILE, S = tiles < 16 ? tiles : 16;
  return (T > 0 && T <= MAXBAR && S > 1) ? (size_t)T * S * (64 + (size_t)H * D) * 4 : 0;
}
static int mtp_window_attn_causal_impl(const void* q, const void* kv, const void* desc_dev, const float* sink, void* out,
                                       int bsz, int blk, int H, int W, float scale, void* ws, int prefix,
                                       const int64_t* pos, const float* freqs, void* oq, void* os, cudaStream_t st) {
  if (bsz < 1 || bsz > MTP_MAX_B || blk < 1 || H < 1 || H > 32 || (W + blk + TILE - 1) / TILE > MAXT) return 2;
  const int T = bsz * blk;
  const int tiles_max = (W + blk + TILE - 1) / TILE;
  const size_t sm = smem_bytes(H > 24 ? 16 : H);
  static int sms = 0; if (!sms) cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
  static const bool fused_on = !(std::getenv("DS41_ATTN_FUSED") && std::getenv("DS41_ATTN_FUSED")[0] == '0');
  static const bool pipe_on = !(std::getenv("DS41_ATTN_PIPE") && std::getenv("DS41_ATTN_PIPE")[0] == '0');
  const int max_s = (fused_on && ws && T <= MAXBAR && tiles_max > 1) ? (sms / T) : 1;
  const int S = max_s > 1 ? (tiles_max < max_s ? tiles_max : max_s) : 1;
  if (freqs && (S <= 1 || !pos || !oq || !os)) return 2;
  Pools pl{nullptr, (const __nv_bfloat16*)kv, nullptr, W, blk, 0, 0, pos, (long long)prefix, pipe_on};
  static const Multi none{};
  const __nv_bfloat16* Q = (const __nv_bfloat16*)q; __nv_bfloat16* O = (__nv_bfloat16*)out;
  uint8_t* OQ = (uint8_t*)oq; uint8_t* OS = (uint8_t*)os;
  const int64_t* D_DEV = (const int64_t*)desc_dev;
  float* pmx = (float*)ws; float* pden = pmx ? pmx + (size_t)T * S * 32 : nullptr; float* po = pden ? pden + (size_t)T * S * 32 : nullptr;
#define DS41_MTP_ATTN_LAUNCH(MT, Qq, sk, Oo, Oqq, Oss, Hh, Hs) do { \
    static size_t set = 0; \
    if (sm > set) { \
      if (cudaFuncSetAttribute(sparse_attn_kernel<MT, 0, true, false, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm) || \
          cudaFuncSetAttribute(sparse_attn_kernel<MT, 3, true, false, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm) || \
          cudaFuncSetAttribute(sparse_attn_kernel<MT, 3, true, false, false, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm)) { cudaGetLastError(); return 2; } \
      set = sm; } \
    if (freqs) pdl_launch((sparse_attn_kernel<MT, 3, true, false, false, true, true>), dim3(S, T), dim3(WARPS * 32), sm, st, Qq, pl, D_DEV, sk, (__nv_bfloat16*)nullptr, Hh, blk, scale, pmx, pden, po, none, Hs, freqs, Oqq, Oss); \
    else if (S > 1) pdl_launch((sparse_attn_kernel<MT, 3, true, false, false, true>), dim3(S, T), dim3(WARPS * 32), sm, st, Qq, pl, D_DEV, sk, Oo, Hh, blk, scale, pmx, pden, po, none, Hs, (const float*)nullptr, (uint8_t*)nullptr, (uint8_t*)nullptr); \
    else pdl_launch((sparse_attn_kernel<MT, 0, true, false, false, true>), dim3(T), dim3(WARPS * 32), sm, st, Qq, pl, D_DEV, sk, Oo, Hh, blk, scale, nullptr, nullptr, nullptr, none, Hs, (const float*)nullptr, (uint8_t*)nullptr, (uint8_t*)nullptr); } while (0)
  if (H > 24) {
    for (int h0 = 0; h0 < H; h0 += 16) {
      const int hs = (H - h0 < 16) ? (H - h0) : 16;
      DS41_MTP_ATTN_LAUNCH(1, Q + (long long)h0 * D, sink + h0, O ? O + (long long)h0 * D : nullptr, OQ ? OQ + (long long)h0 * D : nullptr, OS ? OS + (long long)h0 * (D >> 5) : nullptr, hs, H);
    }
  } else if (H <= 16) DS41_MTP_ATTN_LAUNCH(1, Q, sink, O, OQ, OS, H, H);
  else DS41_MTP_ATTN_LAUNCH(2, Q, sink, O, OQ, OS, H, H);
#undef DS41_MTP_ATTN_LAUNCH
  return (int)cudaGetLastError();
}
extern "C" int ds41_mtp_window_attn_causal(const void* q, const void* kv, const void* desc_dev, const float* sink, void* out,
                                           int bsz, int blk, int H, int W, float scale, void* ws, int prefix, cudaStream_t st) {
  return mtp_window_attn_causal_impl(q, kv, desc_dev, sink, out, bsz, blk, H, W, scale, ws, prefix, nullptr, nullptr, nullptr, nullptr, st);
}
extern "C" int ds41_mtp_window_attn(const void* q, const void* kv, const void* desc_dev, const float* sink, void* out,
                                    int bsz, int blk, int H, int W, float scale, void* ws, cudaStream_t st) {
  return mtp_window_attn_causal_impl(q, kv, desc_dev, sink, out, bsz, blk, H, W, scale, ws, 0, nullptr, nullptr, nullptr, nullptr, st);
}
extern "C" int ds41_mtp_window_attn_raq_q8(const void* q, const void* kv, const void* desc_dev, const int64_t* pos, const float* sink,
                                           const float* freqs, void* oq, void* os, int bsz, int blk, int H, int W, float scale, void* ws, cudaStream_t st) {
  return mtp_window_attn_causal_impl(q, kv, desc_dev, sink, nullptr, bsz, blk, H, W, scale, ws, 0, pos, freqs, oq, os, st);
}
extern "C" int ds41_mtp_window_attn_causal_raq_q8(const void* q, const void* kv, const void* desc_dev, const int64_t* pos, const float* sink,
                                                  const float* freqs, void* oq, void* os, int bsz, int blk, int H, int W, float scale, void* ws, int prefix, cudaStream_t st) {
  return mtp_window_attn_causal_impl(q, kv, desc_dev, sink, nullptr, bsz, blk, H, W, scale, ws, prefix, pos, freqs, oq, os, st);
}
extern "C" int ds41_h2d(void* dst, const void* src, size_t n, cudaStream_t st) { return (int)cudaMemcpyAsync(dst, src, n, cudaMemcpyHostToDevice, st); }
// staging-buffer fences (DS41_MID_GRAPH): an event recorded after a call's uploads; the host waits on it before
// rewriting that buffer (the uploads read pinned memory when they run, not when issued)
extern "C" void* ds41_event_new() { cudaEvent_t e = nullptr; return cudaEventCreateWithFlags(&e, cudaEventDisableTiming) ? nullptr : (void*)e; }
extern "C" int ds41_event_record(void* e, cudaStream_t st) { return (int)cudaEventRecord((cudaEvent_t)e, st); }
extern "C" int ds41_event_sync(void* e) { return (int)cudaEventSynchronize((cudaEvent_t)e); }
extern "C" int ds41_event_free(void* e) { return (int)cudaEventDestroy((cudaEvent_t)e); }

// topk_idx for a few long rows (decode / verify at long contexts: one CTA per row scanned a 1M-wide row three times on
// one SM, ~0.3 ms per index layer at 512k): each row split into slices of TKW_SL keys, one CTA per (slice, row). The
// same selection and output as topk_idx_kernel (the k largest keys, ties to the lower index, ascending index order,
// -1 at index >= lens): the two 8-bit radix passes add slice histograms into a global one, a one-CTA-per-row step finds
// the digit / count still needed (the same scan as topk_threshold), then every slice counts its keys above / equal to
// the threshold and writes its selected indices at the offset the earlier slices' counts give. Not in topk_select.cuh:
// its users take one CTA per row; this is the DS41 output format (pool indices + offset, -1 past lens).
constexpr int TKW_SL = 16384, TKW_NT = 256;
struct TkwRow { unsigned prefix; int need; };
__global__ __launch_bounds__(TKW_NT) void tkw_hist_kernel(const __nv_bfloat16* __restrict__ score, int Tc, unsigned* __restrict__ hist,
                                                          const TkwRow* __restrict__ st, int pass) {
  __shared__ unsigned h[256];
  const int t = blockIdx.y, c0 = blockIdx.x * TKW_SL, c1 = min(Tc, c0 + TKW_SL);
  const __nv_bfloat16* row = score + (long long)t * Tc;
  h[threadIdx.x] = 0;
  __syncthreads();
  const unsigned want = pass ? st[t].prefix : 0u;
  for (int i = c0 + threadIdx.x; i < c1; i += TKW_NT) {
    const unsigned key = tk_key(row[i]);
    if (pass == 0) atomicAdd(&h[key >> 8], 1u);
    else if ((key >> 8) == want) atomicAdd(&h[key & 255u], 1u);
  }
  __syncthreads();
  if (h[threadIdx.x]) atomicAdd(&hist[t * 256 + threadIdx.x], h[threadIdx.x]);
}
// digit of this pass: the count from the top reaches need; hist[t] zeroed for the next pass
__global__ __launch_bounds__(32) void tkw_digit_kernel(unsigned* __restrict__ hist, TkwRow* __restrict__ st, int k, int pass) {
  const int t = blockIdx.x, lane = threadIdx.x;
  unsigned* hh = hist + t * 256;
  unsigned c[8]; unsigned s = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j) { c[j] = hh[255 - 8 * lane - j]; s += c[j]; }
  unsigned inc = s;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) { const unsigned v = __shfl_up_sync(0xffffffffu, inc, off); if (lane >= off) inc += v; }
  const unsigned exc = inc - s, nd = pass ? (unsigned)st[t].need : (unsigned)k;
  const unsigned hit = __ballot_sync(0xffffffffu, inc >= nd);
  const int first = __ffs(hit) - 1;
  __syncwarp();
  if (lane == first) {
    unsigned run = exc; int j = 0;
    for (; j < 8; ++j) { if (run + c[j] >= nd) break; run += c[j]; }
    const unsigned digit = 255u - 8u * lane - j;
    st[t].prefix = pass ? (st[t].prefix << 8) | digit : digit;
    st[t].need = (int)(nd - run);
  }
  __syncwarp();
#pragma unroll
  for (int j = 0; j < 8; ++j) hh[8 * lane + j] = 0;
}
// per slice: keys above / equal to the threshold
__global__ __launch_bounds__(TKW_NT) void tkw_count_kernel(const __nv_bfloat16* __restrict__ score, int Tc, const TkwRow* __restrict__ st,
                                                           int2* __restrict__ cnt) {
  const int t = blockIdx.y, c0 = blockIdx.x * TKW_SL, c1 = min(Tc, c0 + TKW_SL);
  const __nv_bfloat16* row = score + (long long)t * Tc;
  const unsigned thr = st[t].prefix;
  int gt = 0, eq = 0;
  for (int i = c0 + threadIdx.x; i < c1; i += TKW_NT) { const unsigned key = tk_key(row[i]); gt += key > thr; eq += key == thr; }
  typedef cub::BlockReduce<int, TKW_NT> Red;
  __shared__ typename Red::TempStorage tg, te;
  gt = Red(tg).Sum(gt); eq = Red(te).Sum(eq);
  if (threadIdx.x == 0) cnt[t * gridDim.x + blockIdx.x] = make_int2(gt, eq);
}
// per slice: the selected indices in index order, after those of the earlier slices
__global__ __launch_bounds__(TKW_NT) void tkw_write_kernel(const __nv_bfloat16* __restrict__ score, const int64_t* __restrict__ pos, int ratio,
                                                           int Tc, int k, long long offset, const TkwRow* __restrict__ st,
                                                           const int2* __restrict__ cnt, int64_t* __restrict__ out) {
  typedef cub::BlockScan<int, TKW_NT> Scan;
  __shared__ typename Scan::TempStorage tmp;
  __shared__ int s_carry[2];
  const int t = blockIdx.y, p = blockIdx.x, c0 = p * TKW_SL, c1 = min(Tc, c0 + TKW_SL);
  const unsigned thr = st[t].prefix, need = (unsigned)st[t].need;
  if (threadIdx.x == 0) {
    int gtb = 0, eqb = 0;
    for (int j = 0; j < p; ++j) { const int2 v = cnt[t * gridDim.x + j]; gtb += v.x; eqb += v.y; }
    s_carry[0] = eqb; s_carry[1] = gtb + min(eqb, (int)need);
  }
  __syncthreads();
  const int2 mine = cnt[t * gridDim.x + p];
  if (mine.x == 0 && (mine.y == 0 || (unsigned)s_carry[0] >= need)) return;
  const __nv_bfloat16* row = score + (long long)t * Tc;
  const long long lens = (pos[t] + 1) / ratio;
  for (int b0 = c0; b0 < c1; b0 += TKW_NT) {
    const int i = b0 + threadIdx.x;
    const unsigned key = i < c1 ? tk_key(row[i]) : 0u;
    const int eq = i < c1 && key == thr, gt = i < c1 && key > thr;
    if (__syncthreads_count(eq | gt) == 0) continue;
    int eqr, eqt;
    Scan(tmp).ExclusiveSum(eq, eqr, eqt);
    __syncthreads();
    const int sel = gt || (eq && (unsigned)(s_carry[0] + eqr) < need);
    int sr, stt;
    Scan(tmp).ExclusiveSum(sel, sr, stt);
    if (sel) out[(long long)t * k + s_carry[1] + sr] = i >= lens ? -1 : (long long)i + offset;
    __syncthreads();
    if (threadIdx.x == 0) { s_carry[0] += eqt; s_carry[1] += stt; }
    __syncthreads();
  }
}
#include "ds41_topk_wide.cuh"

// Key-split indexer (decode at long contexts; model.rs index_key_split): the pack / unpack / final steps around the
// all-gather of each rank's top k, one launch each instead of ~20 small libtorch ops per index layer.
// pack: pairs[t][j] = (score bits of local index loc[t][j] (-inf bits for -1), loc + k0 or -1)
__global__ void ks_pack_kernel(const __nv_bfloat16* __restrict__ s, int n, const int64_t* __restrict__ loc, int k, int k0, int2* __restrict__ out, int T) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= T * k) return;
  const int t = i / k;
  const long long l = loc[i];
  const unsigned short bits = l >= 0 ? __bfloat16_as_ushort(s[(long long)t * n + l]) : (unsigned short)0xFF80u;
  out[i] = make_int2((int)bits, l >= 0 ? (int)(l + k0) : -1);
}
// unpack: all [W][T][k] pairs -> vals [T][W k] BF16 and idx [T][W k] in rank order
__global__ void ks_unpack_kernel(const int2* __restrict__ all, int W, int T, int k, __nv_bfloat16* __restrict__ vals, int* __restrict__ idx) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= W * T * k) return;
  const int r = i / (T * k), t = (i / k) % T, j = i % k;
  const int2 p = all[i];
  const long long o = (long long)t * W * k + (long long)r * k + j;
  vals[o] = __ushort_as_bfloat16((unsigned short)p.x);
  idx[o] = p.y;
}
// final: ids[t][j] = idx[t][sel[t][j]] + offset (-1 stays -1)
__global__ void ks_final_kernel(const int64_t* __restrict__ sel, const int* __restrict__ idx, int wk, int k, long long offset, int64_t* __restrict__ out, int T) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= T * k) return;
  const int t = i / k;
  const int g = idx[(long long)t * wk + sel[i]];
  out[i] = g < 0 ? -1 : (long long)g + offset;
}
// Each packet contains k full token pairs followed by m (BF16 score, uint16
// shard-local block) pairs. Sorted shard order exactly preserves the tie rule.
// The selected block ids are in ascending order. A compact gather thus preserves
// the original lower-index tie break even for a partially reachable final block.
__global__ void ks_compact(const __nv_bfloat16* s, const int64_t* blocks,
                           __nv_bfloat16* out, int t, int n, int m, int blk) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= t*m*blk) return;
  int j = (int)blocks[i / blk] * blk + i % blk;
  out[i] = j < n ? s[(long long)(i / (m*blk))*n + j] : __float2bfloat16(-INFINITY);
}
extern "C" int ds41_ks_compact(const void* s, const int64_t* blocks, void* out,
                               int t, int n, int m, int blk, cudaStream_t st) {
  ks_compact<<<(t*m*blk+255)/256,256,0,st>>>((const __nv_bfloat16*)s,blocks,(__nv_bfloat16*)out,t,n,m,blk);
  return (int)cudaGetLastError();
}
__global__ void ks_joint_pack(const __nv_bfloat16* scores, const int64_t* tok, const __nv_bfloat16* bs,
                              const int64_t* blocks, unsigned* out, int t, int n, int nb, int k, int m, int base) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= t * (k + m)) return;
  const int r = i / (k + m), j = i % (k + m);
  unsigned* dst = out + r * (2*k + m);
  if (j < k) {
    const int l = (int)tok[r * k + j];
    dst[2*j] = l < 0 ? 0xff80u : __bfloat16_as_ushort(scores[(long long)r*n + l]);
    dst[2*j+1] = l < 0 ? 0xffffffffu : (unsigned)(base + l);
  } else {
    const unsigned b = (unsigned)blocks[r*m + j-k];
    dst[j+k] = (b << 16) | __bfloat16_as_ushort(bs[r*nb + b]);
  }
}
__global__ void ks_joint_unpack(const unsigned* all, const int64_t* lens, __nv_bfloat16* tv, int* ti,
                                __nv_bfloat16* bv, int* bi, int t, int w, int k, int m, int b1, int b2, int blk) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= w*t*(k+m)) return;
  const int r = i / (k+m), j = i % (k+m), rank = r/t, row = r%t;
  const unsigned* src = all + r*(2*k+m);
  if (j < k) {
    const int o = (row*w+rank)*k+j;
    tv[o] = __ushort_as_bfloat16((unsigned short)src[2*j]);
    ti[o] = (int)src[2*j+1];
  } else {
    const int o = (row*w+rank)*m+j-k;
    const unsigned p = src[j+k];
    const int b = (rank == 0 ? 0 : rank == 1 ? b1 : b2) + (int)(p >> 16);
    bv[o] = __ushort_as_bfloat16((unsigned short)p);
    bi[o] = b*blk < lens[row] ? b : -1;
  }
}
extern "C" int ds41_ks_joint_pack(const void* s, const int64_t* loc, const void* bs, const int64_t* blocks, void* out,
                                      int t, int n, int nb, int k, int m, int base, cudaStream_t st) {
  ks_joint_pack<<<(t*(k+m)+255)/256,256,0,st>>>((const __nv_bfloat16*)s,loc,(const __nv_bfloat16*)bs,blocks,
                                              (unsigned*)out,t,n,nb,k,m,base);
  return (int)cudaGetLastError();
}
extern "C" int ds41_ks_joint_unpack(const void* all, const int64_t* lens, void* tv, int* ti, void* bv, int* bi,
                                    int t, int w, int k, int m, int b1, int b2, int blk, cudaStream_t st) {
  ks_joint_unpack<<<(w*t*(k+m)+255)/256,256,0,st>>>((const unsigned*)all,lens,(__nv_bfloat16*)tv,ti,(__nv_bfloat16*)bv,bi,
                                                    t,w,k,m,b1,b2,blk);
  return (int)cudaGetLastError();
}
extern "C" int ds41_ks_pack(const void* s, int n, const int64_t* loc, int k, int k0, void* out, int T, cudaStream_t st) {
  ks_pack_kernel<<<(T * k + 255) / 256, 256, 0, st>>>((const __nv_bfloat16*)s, n, loc, k, k0, (int2*)out, T);
  return (int)cudaGetLastError();
}
extern "C" int ds41_ks_unpack(const void* all, int W, int T, int k, void* vals, int* idx, cudaStream_t st) {
  ks_unpack_kernel<<<(W * T * k + 255) / 256, 256, 0, st>>>((const int2*)all, W, T, k, (__nv_bfloat16*)vals, idx);
  return (int)cudaGetLastError();
}
extern "C" int ds41_ks_final(const int64_t* sel, const int* idx, int wk, int k, long long offset, int64_t* out, int T, cudaStream_t st) {
  ks_final_kernel<<<(T * k + 255) / 256, 256, 0, st>>>(sel, idx, wk, k, offset, out, T);
  return (int)cudaGetLastError();
}
// cand (Bool [T, Tc] or null): the scores of the non-candidate keys are -inf (the per-row kernel skips whole tiles of
// them: index_score_kt); the tiled kernel takes no cand (returns 2 then: the caller masks)
static int g_index_kt_force = 0;   // (ds41-kernel-test)
extern "C" void ds41_index_score_kt_force(int kt) { g_index_kt_force = kt; }
static int g_index_tiled_min_force = 0;   // (ds41-kernel-test)
extern "C" void ds41_index_tiled_min_force(int v) { g_index_tiled_min_force = v; }
extern "C" int ds41_mxf4_indexer_supported() {
  static int cached = -1;
  if (cached >= 0) return cached;
  int dev = 0, maj = 0;
  cudaFuncAttributes attr{};
  if (cudaGetDevice(&dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaFuncGetAttributes(&attr, index_score_tiled_mxf4_kernel<8, 64>) != cudaSuccess) {
    cached = 0;
  } else {
    cached = (maj >= 12 && attr.binaryVersion >= 120) ? 1 : 0;
  }
  return cached;
}
extern "C" int ds41_index_score_mxf4(const void* q_pack, const void* k_pack, const void* w, const int64_t* pos, int ratio, void* out, int T, int Tc, cudaStream_t st) {
  if (T < 1 || Tc < 1) return 0;
  if (!ds41_mxf4_indexer_supported()) return 2;
  const auto qp = (const uint8_t*)q_pack; const auto kp = (const uint8_t*)k_pack;
  const auto wq = (const __nv_bfloat16*)w; const auto oq = (__nv_bfloat16*)out;
  const int gx = T <= 4 ? 1 : (T + 7) / 8;
  int ks = 2048;
  while (ks > 256 && (long long)gx * ((Tc + ks - 1) / ks) < 192) ks >>= 1;
  const int gy = (Tc + ks - 1) / ks;
  if (T == 1) {
    index_score_tiled_mxf4_kernel<1, 128><<<dim3(1, gy), 256, 0, st>>>(qp, kp, wq, pos, ratio, oq, T, Tc, ks);
  } else if (T == 2) {
    index_score_tiled_mxf4_kernel<2, 64><<<dim3(1, gy), 256, 0, st>>>(qp, kp, wq, pos, ratio, oq, T, Tc, ks);
  } else if (T <= 4) {
    index_score_tiled_mxf4_kernel<4, 64><<<dim3(1, gy), 256, 0, st>>>(qp, kp, wq, pos, ratio, oq, T, Tc, ks);
  } else {
    index_score_tiled_mxf4_kernel<8, 64><<<dim3(gx, gy), 256, 0, st>>>(qp, kp, wq, pos, ratio, oq, T, Tc, ks);
  }
  return (int)cudaGetLastError();
}
extern "C" int ds41_index_score_cand_blocks_mxf4(const void* q_pack, const void* k_pack, const void* w, const int64_t* pos, int ratio,
                                                 const int32_t* cand_blocks, int M, int blk_sz, void* out_compact, int T, int Tc, cudaStream_t st) {
  if (T < 1 || M < 1 || blk_sz < 1) return 0;
  if (!ds41_mxf4_indexer_supported()) return 2;
  const int Nc = M * blk_sz;
  const int cb_ks = T <= 2 ? 256 : CB_KS;
  index_score_cand_compact_mxf4_kernel<<<dim3(T, (Nc + cb_ks - 1) / cb_ks), 256, 0, st>>>(
      (const uint8_t*)q_pack, (const uint8_t*)k_pack, (const __nv_bfloat16*)w, pos, ratio, cand_blocks, M, blk_sz, (__nv_bfloat16*)out_compact, Tc, cb_ks);
  return (int)cudaGetLastError();
}
extern "C" int ds41_block_max_bf16(const void* score, int T, int Tc, int blk, void* out, cudaStream_t st) {
  if (T < 1 || Tc < 1 || blk < 1) return 0;
  const int nb = (Tc + blk - 1) / blk;
  const long long total = (long long)T * nb;
  block_max_bf16_kernel<<<(unsigned)((total + 255) / 256), 256, 0, st>>>((const __nv_bfloat16*)score, T, Tc, blk, nb, (__nv_bfloat16*)out);
  return (int)cudaGetLastError();
}
extern "C" int ds41_mark_last_block_bf16(void* bs, const int64_t* lens, int T, int nb, int blk, cudaStream_t st) {
  if (T < 1 || nb < 1 || blk < 1) return 0;
  mark_last_block_bf16_kernel<<<(unsigned)((T + 255) / 256), 256, 0, st>>>((__nv_bfloat16*)bs, lens, T, nb, blk);
  return (int)cudaGetLastError();
}
extern "C" int ds41_cand_map_idx(const int64_t* sel, const int32_t* cand_blocks, const int64_t* pos, int ratio,
                                 int T, int M, int blk_sz, int Tc, int k, long long offset, int64_t* out, cudaStream_t st) {
  if (T < 1 || k < 1) return 0;
  const long long total = (long long)T * k;
  cand_map_idx_kernel<<<(unsigned)((total + 255) / 256), 256, 0, st>>>(sel, cand_blocks, pos, ratio, T, M, blk_sz, Tc, k, offset, out);
  return (int)cudaGetLastError();
}
extern "C" int ds41_index_score_cand(const void* q, const void* k, int k_packed, const void* w, const int64_t* pos, int ratio, const bool* cand, void* out, int T, int Tc, cudaStream_t st);
extern "C" int ds41_index_score(const void* q, const void* k, int k_packed, const void* w, const int64_t* pos, int ratio, void* out, int T, int Tc, cudaStream_t st) {
  return ds41_index_score_cand(q, k, k_packed, w, pos, ratio, nullptr, out, T, Tc, st);
}
extern "C" int ds41_index_score_cand(const void* q, const void* k, int k_packed, const void* w, const int64_t* pos, int ratio, const bool* cand, void* out, int T, int Tc, cudaStream_t st) {
  if (T < 1 || Tc < 1) return 0;
  // many rows (prefill, verify): shared key tiles (DS41_INDEX_TILED=0 the per-row kernel); the same values either way.
  // DS41_INDEX_TILED_LONG (default on): also few rows against many keys (decode / verify at long contexts, where the
  // per-row kernel reads every key once per row and its 131k+ key ranges miss L2: 512k keys, 1 / 7 rows 0.98 / 6.9 ms
  // per-row, 0.77 / 0.79 ms tiled; below ~64k keys the tiled kernel's ~0.1 ms floor loses)
  static const bool tiled = !(std::getenv("DS41_INDEX_TILED") && std::getenv("DS41_INDEX_TILED")[0] == '0');
  static const bool tiled_long = !(std::getenv("DS41_INDEX_TILED_LONG") && std::getenv("DS41_INDEX_TILED_LONG")[0] == '0');
  const int tl_force = g_index_tiled_min_force;   // (ds41-kernel-test: 99 never, 1 always for few rows)
  const bool long_rows = tl_force ? T >= tl_force : (tiled_long && !cand && (Tc >= 131072 || (Tc >= 65536 && T >= 5)));
  const auto qq = (const __nv_bfloat16*)q; const auto kq = (const __nv_bfloat16*)k; const auto wq = (const __nv_bfloat16*)w; const auto oq = (__nv_bfloat16*)out;
  if (tiled && (T >= 8 || long_rows)) {
    if (cand) return 2;
    if (k_packed) {
      index_score_tiled_kernel<true><<<dim3((T + 7) / 8, (Tc + IS_KS - 1) / IS_KS), 256, 0, st>>>(qq, kq, wq, pos, ratio, oq, T, Tc);
    } else {
      index_score_tiled_kernel<false><<<dim3((T + 7) / 8, (Tc + IS_KS - 1) / IS_KS), 256, 0, st>>>(qq, kq, wq, pos, ratio, oq, T, Tc);
    }
    return (int)cudaGetLastError();
  }
  // DS41_INDEX_KT (1; 2 / 4 / 8: index_score_kt, bitwise, measured within noise: the kernel is at ~150 GB/s at 131k keys)
  static const int kt_env = std::getenv("DS41_INDEX_KT") ? std::atoi(std::getenv("DS41_INDEX_KT")) : 1;
  const int kt0 = g_index_kt_force ? g_index_kt_force : kt_env;
  const int kt = cand && kt0 < 2 ? 4 : kt0;
  if (k_packed) {
    switch (kt) {
      case 2: index_score_kt<2, true><<<dim3((Tc + 127) / 128, T), 128, 0, st>>>(qq, kq, wq, pos, ratio, oq, Tc, cand); break;
      case 4: index_score_kt<4, true><<<dim3((Tc + 255) / 256, T), 128, 0, st>>>(qq, kq, wq, pos, ratio, oq, Tc, cand); break;
      case 8: index_score_kt<8, true><<<dim3((Tc + 511) / 512, T), 128, 0, st>>>(qq, kq, wq, pos, ratio, oq, Tc, cand); break;
      default: index_score_kernel<true><<<dim3((Tc + 63) / 64, T), 128, 0, st>>>(qq, kq, wq, pos, ratio, oq, Tc);
    }
  } else {
    switch (kt) {
      case 2: index_score_kt<2, false><<<dim3((Tc + 127) / 128, T), 128, 0, st>>>(qq, kq, wq, pos, ratio, oq, Tc, cand); break;
      case 4: index_score_kt<4, false><<<dim3((Tc + 255) / 256, T), 128, 0, st>>>(qq, kq, wq, pos, ratio, oq, Tc, cand); break;
      case 8: index_score_kt<8, false><<<dim3((Tc + 511) / 512, T), 128, 0, st>>>(qq, kq, wq, pos, ratio, oq, Tc, cand); break;
      default: index_score_kernel<false><<<dim3((Tc + 63) / 64, T), 128, 0, st>>>(qq, kq, wq, pos, ratio, oq, Tc);
    }
  }
  return (int)cudaGetLastError();
}

__global__ void test_unpack_ckv_hw_kernel(const uint8_t* __restrict__ rows, uint16_t* __restrict__ out_sw, uint16_t* __restrict__ out_hw, int nrows) {
  const int r = blockIdx.x;
  const int c0 = threadIdx.x * 8;
  if (r >= nrows || c0 >= 512) return;
  const uint8_t* row = rows + (long long)r * CKV_PACKED_BYTES;
  const uint4 a = unpack_ckv8(row, c0);
  const uint4 b = unpack_ckv8_hw(row, c0);
  *reinterpret_cast<uint4*>(out_sw + (long long)r * 512 + c0) = a;
  *reinterpret_cast<uint4*>(out_hw + (long long)r * 512 + c0) = b;
}
extern "C" void ds41_pf_attn_opts(int stg, int hwdq) { g_pf_attn_stg_ov = stg; g_pf_attn_hwdq_ov = hwdq; }
extern "C" int ds41_pf_attn_stg_enabled() { return pf_attn_stg_on() ? 1 : 0; }
extern "C" int ds41_pf_attn_hwdq_enabled() { return pf_attn_hwdq_on() ? 1 : 0; }
extern "C" int ds41_test_unpack_ckv_hw(const void* rows, void* out_sw, void* out_hw, int nrows, cudaStream_t st) {
  test_unpack_ckv_hw_kernel<<<(unsigned)nrows, 64, 0, st>>>((const uint8_t*)rows, (uint16_t*)out_sw, (uint16_t*)out_hw, nrows);
  return (int)cudaGetLastError();
}
