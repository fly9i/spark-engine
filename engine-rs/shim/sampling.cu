// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Sampling transforms of logits rows (model-agnostic; first user: Qwen `qwen-serve`, src/qwen/sampler.rs), in the order of
// vLLM v0 / transformers: penalties -> temperature -> top-k -> top-p -> min-p -> Gumbel-max sample.
//
//   penalties (spark_samp_penalty_cuda, in place, only rows that have one): per token t with count c (the request's own
//     output tokens so far plus the row's earlier drafts) and the prompt flag:
//       repetition r (prompt or output):  l = l > 0 ? l / r : l * r        (vLLM apply_penalties)
//       frequency f, presence p:          l -= f * c;  l -= p * [c > 0]   (OpenAI / vLLM: output tokens only)
//     Counts live in one int32 word per vocabulary id and request (bits 0..30 output count, bit 31 in the prompt),
//     resident on the device and only ever advanced by accepted tokens (spark_samp_count_cuda); a verify row j adds the
//     row's earlier drafts d1..dj on the fly (`drafts`, `nd`), so a rejected draft never touches the vector.
//   pick (spark_samp_pick_cuda, one CTA per row): keep-set = {t : key(l_t) >= cut}, where every filter is a "the largest
//     logits" prefix (ties kept, as vLLM's threshold masks keep them):
//       top-k: cut = k-th largest key (topk_select.cuh radix search);
//       top-p: the smallest logit v whose strictly larger tokens hold < p of the (top-k renormalized) mass at temperature T
//              (vLLM: ascending cumsum <= 1 - p masked); top-k candidates <= SAMP_CAP: exact sort + double prefix sums;
//              otherwise (top_k = 0 or ties beyond the cap; the slower path): fixed-point (2^40) weighted radix select over
//              the whole row, integer sums so the result is deterministic;
//       min-p: p_t >= min_p * p_max  <=>  exp((l_t - l_max) / T) >= min_p.
//     Then the sample is the argmax over the keep-set of l_t + T * G(key, t), the same Gumbel noise (gumbel.cuh, keyed by
//     (seed, position, token id)) and the same tie rule as the full-distribution path (ATen argmax: NaN, larger, lower id):
//     a row whose filters keep everything gives exactly the old full-vocabulary sample. T <= 0: argmax of the (penalized)
//     logits. FP32 noise estimates first, the exact FP64 noise only for columns within eps of the maximum (latent.cu
//     gumbel_argmax_part).
// Everything a row needs is in its SampRow (device memory: graph-capturable, fixed shapes); outputs one token per row.
#include <cuda_runtime.h>
#include <math_constants.h>
#include <stdint.h>
#include "gumbel.cuh"
#include "topk_select.cuh"

struct SampRow {
  float temp, top_p, min_p, pres, freq, rep;
  int top_k, nd;
  unsigned long long key;
  long long row;            // logits row
  int* cnt;                 // [V] count words of the row's request, or null (no penalties)
  const long long* drafts;  // nd tokens counted on top of cnt
};
static_assert(sizeof(SampRow) == 64, "SampRow layout (src/qwen/sampler.rs)");

#define SAMP_NT 1024
#define SAMP_CAP 2048
#define SAMP_MAXD 64

__device__ __forceinline__ unsigned samp_key(float f) {
  if (f != f) return 0u;
  const unsigned u = __float_as_uint(f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__device__ __forceinline__ bool samp_has_pen(const SampRow& p) { return p.cnt && (p.pres != 0.f || p.freq != 0.f || p.rep != 1.f); }

__global__ void samp_penalty(float* __restrict__ lg, long long stride, int V, const SampRow* __restrict__ P) {
  const SampRow p = P[blockIdx.y];
  if (!samp_has_pen(p)) return;
  __shared__ long long d[SAMP_MAXD];
  const int nd = min(p.nd, SAMP_MAXD);
  for (int i = threadIdx.x; i < nd; i += blockDim.x) d[i] = p.drafts[i];
  __syncthreads();
  float* row = lg + p.row * stride;
  for (int t = blockIdx.x * blockDim.x + threadIdx.x; t < V; t += gridDim.x * blockDim.x) {
    const unsigned w = (unsigned)p.cnt[t];
    int c = (int)(w & 0x7fffffffu);
    for (int i = 0; i < nd; ++i) c += d[i] == (long long)t;
    if (c == 0 && !(w >> 31)) continue;
    float l = row[t];
    if (p.rep != 1.f) l = l > 0.f ? l / p.rep : l * p.rep;
    l -= p.freq * (float)c;
    if (c > 0) l -= p.pres;
    row[t] = l;
  }
}

struct SampSmem {
  TopkSelectSmem ts;
  unsigned ckey[SAMP_CAP];
  int cidx[SAMP_CAP];
  unsigned long long hist[256];
  double wsum[32];
  float rv[32];
  int ri[32];
  int n;
  unsigned cut, cutm;
  unsigned long long above;
  unsigned prefix, mask;
  float mx;
  double total;
};

// block max of a float (NaN ignored), all threads get it
__device__ float samp_block_max(float v, SampSmem& sm) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  if (lane == 0) sm.rv[warp] = v;
  __syncthreads();
  if (warp == 0) {
    v = lane < SAMP_NT / 32 ? sm.rv[lane] : -CUDART_INF_F;
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    if (lane == 0) sm.mx = v;
  }
  __syncthreads();
  const float r = sm.mx;
  __syncthreads();
  return r;
}

// inclusive block scan of one double per thread in thread order (fixed tree: deterministic); returns the inclusive value,
// `total` the block sum
__device__ double samp_block_scan(double v, SampSmem& sm, double& total) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  double inc = v;
  for (int o = 1; o < 32; o <<= 1) { const double y = __shfl_up_sync(0xffffffffu, inc, o); if (lane >= o) inc += y; }
  if (lane == 31) sm.wsum[warp] = inc;
  __syncthreads();
  if (warp == 0) {
    double s = lane < SAMP_NT / 32 ? sm.wsum[lane] : 0.0;
    double si = s;
    for (int o = 1; o < 32; o <<= 1) { const double y = __shfl_up_sync(0xffffffffu, si, o); if (lane >= o) si += y; }
    if (lane < SAMP_NT / 32) sm.wsum[lane] = si - s;   // exclusive warp offsets
    if (lane == 31) sm.total = si;
  }
  __syncthreads();
  total = sm.total;
  const double r = inc + sm.wsum[warp];
  __syncthreads();
  return r;
}

// fixed-point weight w * 2^40 truncated (w in [0, 1]): the float product is exact (a power-of-two scale), so this equals the
// former (unsigned long long)((double)w * 2^40) bit for bit without FP64 work (M7: FP64 runs at 1/64 rate on GB10; with one CTA
// per row the slow path's per-token conversions dominated it)
__device__ __forceinline__ unsigned long long samp_fix40(float w) { return __float2ull_rz(w * 1099511627776.0f); }

__global__ void __launch_bounds__(SAMP_NT) samp_pick(const float* __restrict__ lg, long long stride, int V, const SampRow* __restrict__ P,
                                                      long long* __restrict__ out) {
  __shared__ SampSmem sm;
  const SampRow p = P[blockIdx.x];
  const float* row = lg + p.row * stride;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const float T = p.temp > 0.f ? p.temp : 0.f;
  const bool topk = T > 0.f && p.top_k > 0 && p.top_k < V;
  const bool topp = T > 0.f && p.top_p < 1.f;
  const bool minp = T > 0.f && p.min_p > 0.f;
  unsigned cut = 0u;
  if (topk || topp || minp) {
    float m = -CUDART_INF_F;
    for (int i = tid; i < V; i += SAMP_NT) { const float l = row[i]; if (l == l) m = fmaxf(m, l); }
    m = samp_block_max(m, sm);
    if (topk) {
      unsigned th; int need;
      topk_threshold<4, SAMP_NT>(sm.ts, [&](int i) { return samp_key(row[i]); }, V, p.top_k, 0, 0u, th, need);
      cut = th;
    }
    if (topp || minp) {
      if (tid == 0) sm.n = 0;
      __syncthreads();
      if (cut > 0u) {   // candidates of the top-k cut into shared memory (a full row never fits: the slow path)
        for (int i = tid; i < V; i += SAMP_NT) {
          const unsigned k = samp_key(row[i]);
          if (k >= cut) { const int j = atomicAdd(&sm.n, 1); if (j < SAMP_CAP) { sm.ckey[j] = k; sm.cidx[j] = i; } }
        }
      } else if (tid == 0) sm.n = SAMP_CAP + 1;
      __syncthreads();
      const int n = sm.n;
      if (n <= SAMP_CAP) {
        // ---- exact path: sort the candidates (key descending, id ascending), prefix sums of the weights in double
        int np = 1;
        while (np < n) np <<= 1;
        for (int i = n + tid; i < np; i += SAMP_NT) { sm.ckey[i] = 0u; sm.cidx[i] = 0x7fffffff; }
        __syncthreads();
        for (int k = 2; k <= np; k <<= 1)
          for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < np; i += SAMP_NT) {
              const int q = i ^ j;
              if (q > i) {
                const unsigned ka = sm.ckey[i], kb = sm.ckey[q];
                const int ia = sm.cidx[i], ib = sm.cidx[q];
                const bool a_first = ka > kb || (ka == kb && ia < ib);   // a precedes b in the final order
                const bool desc = (i & k) == 0;
                if (desc != a_first) { sm.ckey[i] = kb; sm.ckey[q] = ka; sm.cidx[i] = ib; sm.cidx[q] = ia; }
              }
            }
            __syncthreads();
          }
        // weights w = exp((l - m) / T) (float), two consecutive candidates per thread
        float w0 = 0.f, w1 = 0.f;
        const int i0 = 2 * tid, i1 = 2 * tid + 1;
        if (i0 < n) w0 = expf((row[sm.cidx[i0]] - m) / T);
        if (i1 < n) w1 = expf((row[sm.cidx[i1]] - m) / T);
        double z;
        const double pair = (double)w0 + (double)w1;
        const double inc = samp_block_scan(pair, sm, z);
        // exclusive prefix at i0 / i1
        const double e0 = inc - pair, e1 = e0 + (double)w0;
        if (tid == 0) { sm.cut = 0xffffffffu; sm.cutm = 0xffffffffu; }
        __syncthreads();
        if (topp) {
          // first index f with exclusive prefix >= p * Z; the keep-set ends at f - 1 (with its ties)
          const double pz = (double)p.top_p * z;
          if (i0 < n && e0 >= pz) atomicMin(&sm.cut, (unsigned)i0);
          if (i1 < n && e1 >= pz) atomicMin(&sm.cut, (unsigned)i1);
        }
        if (minp) {   // last candidate with w >= min_p (a prefix: w is monotone in the key)
          if (i0 < n && !(w0 >= p.min_p)) atomicMin(&sm.cutm, (unsigned)i0);
          if (i1 < n && !(w1 >= p.min_p)) atomicMin(&sm.cutm, (unsigned)i1);
        }
        __syncthreads();
        if (tid == 0) {
          unsigned c = cut;
          if (sm.cut != 0xffffffffu) c = max(c, sm.ckey[max(sm.cut, 1u) - 1]);
          if (sm.cutm != 0xffffffffu && sm.cutm > 0) c = max(c, sm.ckey[sm.cutm - 1]);
          sm.cut = c;
        }
        __syncthreads();
        cut = sm.cut;
      } else {
        // ---- slow path (no top-k, or more candidates than fit): fixed-point weights q = w * 2^40, integer sums
        unsigned long long zl = 0;
        unsigned mink = 0xffffffffu;
        for (int i = tid; i < V; i += SAMP_NT) {
          const float l = row[i];
          const unsigned k = samp_key(l);
          if (k < cut) continue;
          const float w = expf((l - m) / T);
          zl += samp_fix40(w);
          if (minp && w >= p.min_p) mink = min(mink, k);
        }
        for (int o = 16; o; o >>= 1) { zl += __shfl_xor_sync(0xffffffffu, zl, o); mink = min(mink, __shfl_xor_sync(0xffffffffu, mink, o)); }
        if (tid == 0) { sm.above = 0; sm.cutm = 0xffffffffu; sm.prefix = 0; sm.mask = 0; }
        __syncthreads();
        if (lane == 0) { atomicAdd(&sm.above, zl); atomicMin(&sm.cutm, mink); }
        __syncthreads();
        const unsigned long long z = sm.above;
        unsigned cp = cut;
        if (topp) {
          unsigned long long need = (unsigned long long)ceil((double)p.top_p * (double)z);
          if (need < 1) need = 1;
          __syncthreads();
          if (tid == 0) sm.above = 0;
          for (int d = 3; d >= 0; --d) {
            if (tid < 256) sm.hist[tid] = 0;
            __syncthreads();
            const unsigned prefix = sm.prefix, mask = sm.mask;
            const int sh = 8 * d;
            // M7: the leading digits are shared by most tokens (a few exponent ranges), so one shared 64-bit atomic per token
            // serialized this pass; the lanes of a warp with the same digit add once. Integer sums: the histogram, hence the
            // cut, is bitwise the same.
            for (int i0 = 0; i0 < V; i0 += SAMP_NT) {
              const int i = i0 + tid;
              unsigned long long q = 0;
              unsigned b = 0;
              if (i < V) {
                const float l = row[i];
                const unsigned k = samp_key(l);
                if (k >= cut && (k & mask) == prefix) {
                  q = samp_fix40(expf((l - m) / T));
                  b = (k >> sh) & 255u;
                }
              }
              if (!__any_sync(0xffffffffu, q != 0)) continue;
              // lanes with the same digit add their weights in registers; the lowest of them adds the sum
              const unsigned peers = __match_any_sync(0xffffffffu, q ? b : 0xffffffffu);
              unsigned long long t = 0;
#pragma unroll
              for (int src = 0; src < 32; ++src) {
                const unsigned long long v = __shfl_sync(0xffffffffu, q, src);
                if ((peers >> src) & 1u) t += v;
              }
              if (q && lane == __ffs(peers) - 1) atomicAdd(&sm.hist[b], t);
            }
            __syncthreads();
            if (warp == 0) {
              // lane l owns digits 255-8l .. 248-8l (descending), as topk_select.cuh
              unsigned long long c[8], s = 0;
#pragma unroll
              for (int j = 0; j < 8; ++j) { c[j] = sm.hist[255 - 8 * lane - j]; s += c[j]; }
              unsigned long long inc = s;
#pragma unroll
              for (int off = 1; off < 32; off <<= 1) { const unsigned long long v = __shfl_up_sync(0xffffffffu, inc, off); if (lane >= off) inc += v; }
              const unsigned long long base = sm.above, exc = inc - s;
              const unsigned hit = __ballot_sync(0xffffffffu, base + inc >= need);
              const int first = hit ? __ffs(hit) - 1 : 31;
              if (lane == first) {
                unsigned long long run = base + exc;
                int j = 0;
                for (; j < 7; ++j) { if (run + c[j] >= need) break; run += c[j]; }
                const unsigned digit = 255u - 8u * lane - j;
                sm.prefix = prefix | (digit << sh); sm.mask = mask | (255u << sh); sm.above = run;
              }
            }
            __syncthreads();
          }
          cp = max(cp, sm.prefix);
        }
        if (minp && sm.cutm != 0xffffffffu) cp = max(cp, sm.cutm);
        cut = cp;
        __syncthreads();
      }
    }
  }
  // ---- sample: argmax over the keep-set of l + T G (estimate first, exact near the maximum)
  float lo = -CUDART_INF_F;
  for (int i = tid; i < V; i += SAMP_NT) {
    const float l = row[i];
    if (samp_key(l) < cut) continue;
    const float s = l + gumbel_estimate(p.key, i, T);
    const float eps = (T > 0.f && isfinite(s)) ? T * 1e-4f + 1e-5f * fabsf(s) : 0.f;
    if (s == s) lo = fmaxf(lo, s - eps);
  }
  lo = samp_block_max(lo, sm);
  float bv = -CUDART_INF_F;
  int bi = 0x7fffffff;
  for (int i = tid; i < V; i += SAMP_NT) {
    const float l = row[i];
    if (samp_key(l) < cut) continue;
    const float s = l + gumbel_estimate(p.key, i, T);
    const float eps = (T > 0.f && isfinite(s)) ? T * 1e-4f + 1e-5f * fabsf(s) : 0.f;
    if (s != s || s + eps >= lo) {
      const float x = l + gumbel_exact(p.key, i, T);
      if (bi == 0x7fffffff || gumbel_better(x, i, bv, bi)) { bv = x; bi = i; }
    }
  }
  for (int o = 16; o; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
    const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
    if (oi != 0x7fffffff && (bi == 0x7fffffff || gumbel_better(ov, oi, bv, bi))) { bv = ov; bi = oi; }
  }
  if (lane == 0) { sm.rv[warp] = bv; sm.ri[warp] = bi; }
  __syncthreads();
  if (tid == 0) {
    for (int w = 1; w < SAMP_NT / 32; ++w)
      if (sm.ri[w] != 0x7fffffff && (bi == 0x7fffffff || gumbel_better(sm.rv[w], sm.ri[w], bv, bi))) { bv = sm.rv[w]; bi = sm.ri[w]; }
    out[blockIdx.x] = bi == 0x7fffffff ? 0 : bi;
  }
}

// counts += tokens (accepted output tokens; prompt = 1: set the prompt bit instead); ids outside [0, V) are skipped
__global__ void samp_count(int* __restrict__ cnt, int V, const long long* __restrict__ ids, int n, int prompt) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    const long long t = ids[i];
    if (t < 0 || t >= V) continue;
    if (prompt) atomicOr((unsigned*)cnt + t, 0x80000000u);
    else atomicAdd(cnt + t, 1);
  }
}
struct SampToks { long long t[SAMP_MAXD]; };
__global__ void samp_count_small(int* __restrict__ cnt, int V, SampToks k, int n) {
  const int i = threadIdx.x;
  if (i < n && k.t[i] >= 0 && k.t[i] < V) atomicAdd(cnt + k.t[i], 1);
}

extern "C" int spark_samp_penalty_cuda(float* lg, long long stride, int rows, int V, const SampRow* p, cudaStream_t s) {
  if (rows <= 0) return 0;
  const int bx = min(64, (V + 255) / 256);
  samp_penalty<<<dim3(bx, rows), 256, 0, s>>>(lg, stride, V, p);
  return int(cudaGetLastError());
}
extern "C" int spark_samp_pick_cuda(const float* lg, long long stride, int rows, int V, const SampRow* p, long long* out, cudaStream_t s) {
  if (rows <= 0) return 0;
  samp_pick<<<rows, SAMP_NT, 0, s>>>(lg, stride, V, p, out);
  return int(cudaGetLastError());
}
extern "C" int spark_samp_count_cuda(int* cnt, int V, const long long* ids, int n, int prompt, cudaStream_t s) {
  if (n <= 0) return 0;
  samp_count<<<min(256, (n + 255) / 256), 256, 0, s>>>(cnt, V, ids, n, prompt);
  return int(cudaGetLastError());
}
// up to SAMP_MAXD tokens passed by value (no host-to-device copy)
extern "C" int spark_samp_count_small_cuda(int* cnt, int V, const long long* ids, int n, cudaStream_t s) {
  if (n <= 0) return 0;
  if (n > SAMP_MAXD) return int(cudaErrorInvalidValue);
  SampToks k;
  for (int i = 0; i < n; ++i) k.t[i] = ids[i];
  samp_count_small<<<1, SAMP_MAXD, 0, s>>>(cnt, V, k, n);
  return int(cudaGetLastError());
}

// ---- Draft side (Qwen coupled drafting, QWEN_DRAFT_XFORM): the coupled draft pick of latent.cu coupled_pick with the
// request's penalties and top-k applied to the draft head's logits too, so the draft guesses the transformed target's sample
// (acceptance only: the verify decides the output). Per row g: columns c of the draft head (token keep[c], or c), counts
// cnt[token] plus the chain's earlier drafts (chain[(i * rows + g) * 2], i < *jcnt: the draft-step graph's (token,
// confidence) pairs), then the argmax over the top-k of l' + T G(key, token) (FP32 noise estimate, as coupled_pick), or of
// l' (T <= 0). Rows without a penalty or top-k (cnt null, top_k 0): exactly coupled_pick.
struct DraftX { int* cnt; float pres, freq, rep; int top_k; float top_p, min_p; int pad; };
static_assert(sizeof(DraftX) == 40, "DraftX layout (src/qwen/sampler.rs)");
__device__ __forceinline__ float draftx_l(const float* row, int c, const long long* keep, const DraftX& x, const long long* ch, int nch) {
  float l = row[c];
  if (!x.cnt) return l;
  const long long t = keep ? keep[c] : c;
  const unsigned w = (unsigned)x.cnt[t];
  int n = (int)(w & 0x7fffffffu);
  for (int i = 0; i < nch; ++i) n += ch[i] == t;
  if (n == 0 && !(w >> 31)) return l;
  if (x.rep != 1.f) l = l > 0.f ? l / x.rep : l * x.rep;
  l -= x.freq * (float)n;
  if (n > 0) l -= x.pres;
  return l;
}
__global__ void __launch_bounds__(SAMP_NT) coupled_pick_x(const float* __restrict__ lg, long long stride, int width, const long long* __restrict__ keep,
    const float* __restrict__ temps, const unsigned long long* __restrict__ keys, const long long* __restrict__ jcnt, int rows,
    const long long* __restrict__ plain, long long* __restrict__ tok, const DraftX* __restrict__ xs, const double* __restrict__ chain) {
  __shared__ TopkSelectSmem ts;
  __shared__ long long ch[SAMP_MAXD];
  __shared__ float sv[SAMP_NT / 32];
  __shared__ int si[SAMP_NT / 32];
  __shared__ unsigned pk[64];
  __shared__ float pl[64];
  __shared__ int pn;
  __shared__ unsigned pcut, pmin;
  const int g = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const float t = temps[g];
  DraftX x = xs[g];
  if (x.cnt && x.pres == 0.f && x.freq == 0.f && x.rep == 1.f) x.cnt = nullptr;
  const bool topk = t > 0.f && x.top_k > 0 && x.top_k < width;
  if (!x.cnt && !(t > 0.f)) { if (tid == 0) tok[g] = plain[g]; return; }
  const int j = jcnt ? (int)*jcnt : 0;
  const int nch = (x.cnt && chain) ? min(j, SAMP_MAXD) : 0;
  for (int i = tid; i < nch; i += SAMP_NT) ch[i] = (long long)chain[((long long)i * rows + g) * 2];
  __syncthreads();
  const float* row = lg + g * stride;
  unsigned cut = 0u;
  if (topk) {
    unsigned th; int need;
    topk_threshold<4, SAMP_NT>(ts, [&](int c) { return samp_key(draftx_l(row, c, keep, x, ch, nch)); }, width, x.top_k, 0, 0u, th, need);
    cut = th;
  }
  // M4c: min-p (any width) and top-p (over at most 64 top-k candidates) on the draft logits at the draft temperature
  if (t > 0.f && (x.min_p > 0.f || (x.top_p < 1.f && topk))) {
    float m = -CUDART_INF_F;
    for (int c = tid; c < width; c += SAMP_NT) { const float l = draftx_l(row, c, keep, x, ch, nch); if (l == l) m = fmaxf(m, l); }
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane == 0) sv[warp] = m;
    if (tid == 0) { pn = 0; pcut = 0u; pmin = 0xffffffffu; }
    __syncthreads();
    m = sv[0];
    for (int w = 1; w < SAMP_NT / 32; ++w) m = fmaxf(m, sv[w]);
    unsigned mk = 0xffffffffu;
    for (int c = tid; c < width; c += SAMP_NT) {
      const float l = draftx_l(row, c, keep, x, ch, nch);
      const unsigned k = samp_key(l);
      if (k < cut) continue;
      if (x.min_p > 0.f && expf((l - m) / t) >= x.min_p) mk = min(mk, k);
      if (x.top_p < 1.f && topk) { const int q = atomicAdd(&pn, 1); if (q < 64) { pk[q] = k; pl[q] = l; } }
    }
    for (int o = 16; o; o >>= 1) mk = min(mk, __shfl_xor_sync(0xffffffffu, mk, o));
    __syncthreads();
    if (lane == 0 && x.min_p > 0.f) atomicMin(&pmin, mk);
    __syncthreads();
    if (tid == 0 && pmin != 0xffffffffu) pcut = pmin;
    if (tid == 0 && x.top_p < 1.f && topk && pn <= 64) {
      const int n = pn;
      for (int a = 1; a < n; ++a) { const unsigned kk = pk[a]; const float ll = pl[a]; int b = a - 1;
        while (b >= 0 && pk[b] < kk) { pk[b + 1] = pk[b]; pl[b + 1] = pl[b]; --b; } pk[b + 1] = kk; pl[b + 1] = ll; }
      double z = 0.0;
      for (int a = 0; a < n; ++a) z += (double)expf((pl[a] - m) / t);
      double run = 0.0;
      unsigned c = pk[0];
      for (int a = 0; a < n; ++a) { if (run >= (double)x.top_p * z) break; c = pk[a]; run += (double)expf((pl[a] - m) / t); }
      pcut = max(pcut, c);
    }
    __syncthreads();
    cut = max(cut, pcut);
  }
  const unsigned long long key = keys[j * rows + g];
  float bv = -CUDART_INF_F;
  int bi = 0x7fffffff;
  for (int c = tid; c < width; c += SAMP_NT) {
    const float l = draftx_l(row, c, keep, x, ch, nch);
    if (samp_key(l) < cut) continue;
    const float v = t > 0.f ? l + gumbel_estimate(key, keep ? keep[c] : c, t) : l;
    if (bi == 0x7fffffff || gumbel_better(v, c, bv, bi)) { bv = v; bi = c; }
  }
  for (int o = 16; o; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
    const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
    if (oi != 0x7fffffff && (bi == 0x7fffffff || gumbel_better(ov, oi, bv, bi))) { bv = ov; bi = oi; }
  }
  if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
  __syncthreads();
  if (tid == 0) {
    for (int w = 1; w < SAMP_NT / 32; ++w)
      if (si[w] != 0x7fffffff && (bi == 0x7fffffff || gumbel_better(sv[w], si[w], bv, bi))) { bv = sv[w]; bi = si[w]; }
    if (bi == 0x7fffffff) tok[g] = plain[g];
    else tok[g] = keep ? keep[bi] : bi;
  }
}
extern "C" int spark_coupled_pick_x_cuda(const float* lg, long long stride, int width, const long long* keep, const float* temps,
                                         const unsigned long long* keys, const long long* jcnt, int rows, const long long* plain, long long* tok,
                                         const DraftX* xs, const double* chain, cudaStream_t s) {
  if (rows <= 0) return 0;
  coupled_pick_x<<<rows, SAMP_NT, 0, s>>>(lg, stride, width, keep, temps, keys, jcnt, rows, plain, tok, xs, chain);
  return int(cudaGetLastError());
}

// ---- M4c: penalty-aware certificate of the coarse output head (shim/bf16_gemv.cu spark_head_coarse_pen). Row m of the head
// call gets SampRow rows[m]: top_k = the row's top-k consumer (1 = greedy), its penalties (non-negative presence / frequency,
// repetition >= 1: they only lower logits) with counts and the drafts before the row. The candidates' exact logits val[m, i]
// (token cand[m, i], -inf for no candidate) are penalized like spark_samp_penalty_cuda; the certificate holds when the k-th
// largest penalized candidate value >= thr[m], the upper bound of every non-candidate's raw (so also penalized) logit: the
// penalized top-k then lies inside the candidates. Else ++*guard (the guarded exact head recomputes every row).
__device__ __forceinline__ float samp_unkey(unsigned k) { return __uint_as_float((k & 0x80000000u) ? (k & 0x7fffffffu) : ~k); }
__global__ __launch_bounds__(256) void samp_head_cert(const float* __restrict__ val, const int* __restrict__ cand, int C, const int* __restrict__ cnt,
                                                       const float* __restrict__ thr, const SampRow* __restrict__ P, int top, int* guard, int* cert) {
  const int m = blockIdx.x;
  __shared__ TopkSelectSmem sm;
  __shared__ long long d[SAMP_MAXD];
  const SampRow p = P[m];
  const int k = p.top_k > 0 ? min(p.top_k, top) : top;
  const bool pen = samp_has_pen(p);
  const int nd = pen ? min(p.nd, SAMP_MAXD) : 0;
  for (int i = threadIdx.x; i < nd; i += blockDim.x) d[i] = p.drafts[i];
  __syncthreads();
  const int n = cnt[m];
  bool ok = n >= k;
  if (ok) {
    auto value = [&](int i) {
      float l = val[(long long)m * C + i];
      if (!pen) return l;
      const int t = cand[(long long)m * C + i];
      if (t < 0) return l;
      const unsigned w = (unsigned)p.cnt[t];
      int c = (int)(w & 0x7fffffffu);
      for (int j = 0; j < nd; ++j) c += d[j] == (long long)t;
      if (c == 0 && !(w >> 31)) return l;
      if (p.rep != 1.f) l = l > 0.f ? l / p.rep : l * p.rep;
      l -= p.freq * (float)c;
      if (c > 0) l -= p.pres;
      return l;
    };
    unsigned T;
    int need;
    topk_threshold<4, 256>(sm, [&](int i) { return samp_key(value(i)); }, n, k, 0, 0u, T, need);
    ok = samp_unkey(T) >= thr[m];
  }
  if (threadIdx.x == 0) { cert[m] = ok; if (!ok) atomicAdd(guard, 1); }
}
extern "C" int spark_samp_head_cert_cuda(const float* val, const int* cand, int C, const int* cnt, const float* thr, const void* rows, int top,
                                         int* guard, int* cert, int M, cudaStream_t s) {
  samp_head_cert<<<M, 256, 0, s>>>(val, cand, C, cnt, thr, (const SampRow*)rows, top, guard, cert);
  return int(cudaGetLastError());
}

// ---- Migrated from legacy latent.cu & dataflow.cu (shared Gumbel sampling & segment scatter copy) ----
struct GumbelRows {float temp[64];unsigned long long key[64];};
__global__ void gumbel_noise(float* __restrict__ out,long long stride,int cols,long long col_offset,GumbelRows p){
  int r=blockIdx.y;float t=p.temp[r];unsigned long long key=p.key[r];
  for(int c=blockIdx.x*blockDim.x+threadIdx.x;c<cols;c+=gridDim.x*blockDim.x){
    float v=0.f;
    if(t>0.f){unsigned long long h=glm53_mix64(key^glm53_mix64((unsigned long long)(c+col_offset)+0x9e3779b97f4a7c15ULL));
      // G=-log(E), E=-log(1-r) ~ Exp(1), r in (0,1) with 53-bit resolution in double. A float u near 1
      // rounds to 1.0 and turns __logf chains into +inf noise (always-sampled columns), so no float here.
      double r=((double)(h>>11)+0.5)*(1.0/9007199254740992.0);double e=-log1p(-r);v=(float)(-(double)t*log(e));}
    out[r*stride+c]=v;}
}
// Coupled drafting (GLM53_DRAFT_COUPLED=1): the same T*G(key_t, id) the verifier row for output position t adds to
// the target logits, evaluated at the drafter's 16 candidate ids per position (same hash, same double math).
__global__ void gumbel_candidates(const long long* __restrict__ ids,const float* __restrict__ temps,const long long* __restrict__ keys,float* __restrict__ out,int positions){
  const int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=positions*16)return;
  const int t=i/16;const float temp=temps[t];float v=0.f;
  if(temp>0.f){unsigned long long h=glm53_mix64((unsigned long long)keys[t]^glm53_mix64((unsigned long long)ids[i]+0x9e3779b97f4a7c15ULL));
    double r=((double)(h>>11)+0.5)*(1.0/9007199254740992.0);double e=-log1p(-r);v=(float)(-(double)temp*log(e));}
  out[i]=v;
}
extern "C" int glm53_gumbel_candidates_cuda(const long long* ids,const float* temps,const long long* keys,float* out,int positions,cudaStream_t s){
  if(positions<1||positions>64)return int(cudaErrorInvalidValue);
  gumbel_candidates<<<(positions*16+127)/128,128,0,s>>>(ids,temps,keys,out,positions);return int(cudaGetLastError());
}
extern "C" int glm53_gumbel_noise_cuda(float* out,long long stride,int rows,int cols,long long col_offset,const float* temps,const unsigned long long* keys,cudaStream_t s){
  if(rows<=0)return 0;if(rows>64)return 1;GumbelRows p;
  for(int i=0;i<rows;i++){p.temp[i]=temps[i];p.key[i]=keys[i];}
  dim3 grid((cols+255)/256<64?(cols+255)/256:64,rows);gumbel_noise<<<grid,256,0,s>>>(out,stride,cols,col_offset,p);return int(cudaGetLastError());
}

// ---- GLM53_GUMBEL_FUSED=1: verifier top-1 packet straight from the local head values, the Gumbel noise evaluated on
// the fly (no [rows, width] noise buffer, no FP64 pass over the whole slice). The result is bitwise the old
// perturb (values + noise) -> max_dim -> packet: every block first scores its columns with an FP32 estimate of the noise
// whose error is far below eps, then evaluates the exact FP64 noise (same expression as gumbel_noise) only for columns
// whose estimate is within eps of the block maximum, and keeps ATen's max rule (NaN wins, larger wins, lowest index on
// ties). Per-row temperature/key live in a small device buffer written by gumbel_params (graph replays read it).
__global__ void gumbel_params(float* __restrict__ temps,unsigned long long* __restrict__ keys,int rows,GumbelRows p){
  const int i=threadIdx.x;if(i<64){temps[i]=i<rows?p.temp[i]:0.f;keys[i]=i<rows?p.key[i]:0ULL;}
}
extern "C" int glm53_gumbel_params_cuda(float* temps,unsigned long long* keys,int rows,const float* t,const unsigned long long* k,cudaStream_t s){
  if(rows<0||rows>64)return int(cudaErrorInvalidValue);GumbelRows p;
  for(int i=0;i<64;i++){p.temp[i]=i<rows?t[i]:0.f;p.key[i]=i<rows?k[i]:0ULL;}
  gumbel_params<<<1,64,0,s>>>(temps,keys,rows,p);return int(cudaGetLastError());
}
__global__ void __launch_bounds__(256) gumbel_argmax_part(const float* __restrict__ values,int width,long long col_offset,
    const float* __restrict__ temps,const unsigned long long* __restrict__ keys,float* __restrict__ part_v,int* __restrict__ part_i){
  const int r=blockIdx.y,nb=gridDim.x,chunk=(width+nb-1)/nb,c0=blockIdx.x*chunk,c1=min(width,c0+chunk);
  const float t=temps[r];const unsigned long long key=keys[r];const float* row=values+(long long)r*width;
  __shared__ float sm[8];__shared__ float sv[8];__shared__ int si[8];
  const int lane=threadIdx.x&31,warp=threadIdx.x>>5;
  // 1: lower bound of the block maximum from the estimates
  float lo=-INFINITY;
  for(int c=c0+threadIdx.x;c<c1;c+=256){const float s=row[c]+gumbel_estimate(key,c+col_offset,t);
    const float eps=(t>0.f&&isfinite(s))?t*1e-4f+1e-5f*fabsf(s):0.f;if(s==s)lo=fmaxf(lo,s-eps);}
  for(int o=16;o;o>>=1)lo=fmaxf(lo,__shfl_xor_sync(0xffffffffu,lo,o));
  if(lane==0)sm[warp]=lo;__syncthreads();
  lo=sm[0];for(int w=1;w<8;++w)lo=fmaxf(lo,sm[w]);
  // 2: exact values for the columns that can reach it (and every NaN)
  float bv=-INFINITY;int bi=0x7fffffff;
  for(int c=c0+threadIdx.x;c<c1;c+=256){const float l=row[c];const float s=l+gumbel_estimate(key,c+col_offset,t);
    const float eps=(t>0.f&&isfinite(s))?t*1e-4f+1e-5f*fabsf(s):0.f;
    if(s!=s||s+eps>=lo){const float x=l+gumbel_exact(key,c+col_offset,t);if(bi==0x7fffffff||gumbel_better(x,c,bv,bi)){bv=x;bi=c;}}}
  for(int o=16;o;o>>=1){const float ov=__shfl_xor_sync(0xffffffffu,bv,o);const int oi=__shfl_xor_sync(0xffffffffu,bi,o);
    if(oi!=0x7fffffff&&(bi==0x7fffffff||gumbel_better(ov,oi,bv,bi))){bv=ov;bi=oi;}}
  if(lane==0){sv[warp]=bv;si[warp]=bi;}__syncthreads();
  if(threadIdx.x==0){for(int w=1;w<8;++w)if(si[w]!=0x7fffffff&&(bi==0x7fffffff||gumbel_better(sv[w],si[w],bv,bi))){bv=sv[w];bi=si[w];}
    part_v[r*nb+blockIdx.x]=bv;part_i[r*nb+blockIdx.x]=bi;}
}
// packet [world, rows, 2]: zeros except this rank's lane = (best value, float(global id)).
__global__ void gumbel_argmax_packet(const float* __restrict__ part_v,const int* __restrict__ part_i,int nb,int rows,int world,int rank,
    long long start,float* __restrict__ packet){
  const int i=threadIdx.x;
  for(int j=i;j<world*rows*2;j+=blockDim.x)packet[j]=0.f;
  __syncthreads();
  if(i<rows){float bv=-INFINITY;int bi=0x7fffffff;
    for(int b=0;b<nb;++b){const int ci=part_i[i*nb+b];if(ci!=0x7fffffff&&(bi==0x7fffffff||gumbel_better(part_v[i*nb+b],ci,bv,bi))){bv=part_v[i*nb+b];bi=ci;}}
    packet[((long long)rank*rows+i)*2]=bv;packet[((long long)rank*rows+i)*2+1]=(float)(bi+start);}
}
extern "C" int glm53_gumbel_argmax_packet_cuda(const float* values,int rows,int width,long long start,const float* temps,const unsigned long long* keys,
    float* part_v,int* part_i,float* packet,int world,int rank,cudaStream_t s){
  if(rows<1||rows>64||width<1||world<1||rank<0||rank>=world)return int(cudaErrorInvalidValue);
  const int nb=32;
  gumbel_argmax_part<<<dim3(nb,rows),256,0,s>>>(values,width,start,temps,keys,part_v,part_i);
  gumbel_argmax_packet<<<1,256,0,s>>>(part_v,part_i,nb,rows,world,rank,start,packet);
  return int(cudaGetLastError());
}


// Coupled draft pick for graph-replayed draft steps (Qwen QWEN_DRAFT_COUPLED=1): per row g the argmax over the draft
// columns c of lg[g, c] + T_g * G(key, id_c), id_c = keep[c] (or c), key = keys[j * rows + g] with j = *cnt (or 0):
// the noise the verify adds for the token this draft guesses. Temperature and keys are read from device memory (written
// by the host before the replay). The FP32 noise estimate is enough: a draft only changes which tokens are verified,
// never the sampled output, so near-ties need not be resolved like the verify does. T_g <= 0: `plain` (the argmax).
__global__ void coupled_pick(const float* __restrict__ lg,long long stride,int width,const long long* __restrict__ keep,
                             const float* __restrict__ temps,const unsigned long long* __restrict__ keys,const long long* __restrict__ cnt,
                             int rows,const long long* __restrict__ plain,long long* __restrict__ tok){
  const int g=blockIdx.x;const float t=temps[g];
  if(!(t>0.f)){if(threadIdx.x==0)tok[g]=plain[g];return;}   // greedy rows: the plain argmax already computed
  const unsigned long long key=keys[(cnt?*cnt:0)*rows+g];
  float bv=-CUDART_INF_F;int bi=0x7fffffff;
  for(int c=threadIdx.x;c<width;c+=blockDim.x){
    const float v=lg[g*stride+c]+gumbel_estimate(key,keep?keep[c]:c,t);
    if(gumbel_better(v,c,bv,bi)){bv=v;bi=c;}
  }
  __shared__ float sv[1024];__shared__ int si[1024];
  sv[threadIdx.x]=bv;si[threadIdx.x]=bi;__syncthreads();
  for(int s=blockDim.x/2;s>0;s>>=1){
    if(threadIdx.x<s&&gumbel_better(sv[threadIdx.x+s],si[threadIdx.x+s],sv[threadIdx.x],si[threadIdx.x])){sv[threadIdx.x]=sv[threadIdx.x+s];si[threadIdx.x]=si[threadIdx.x+s];}
    __syncthreads();
  }
  if(threadIdx.x==0)tok[g]=keep?keep[si[0]]:si[0];
}
extern "C" int spark_coupled_pick_cuda(const float* lg,long long stride,int width,const long long* keep,const float* temps,
                                       const unsigned long long* keys,const long long* cnt,int rows,const long long* plain,long long* tok,cudaStream_t s){
  if(rows<=0)return 0;
  coupled_pick<<<rows,1024,0,s>>>(lg,stride,width,keep,temps,keys,cnt,rows,plain,tok);return int(cudaGetLastError());
}

// Scatter copy of n byte segments (seg[4*i..]: source offset, destination offset, bytes, first 16-byte destination
// chunk of the segment in a running count; seg[4*n+3] = total chunks) from src to dst, one launch for all. The checkpoint
// loaders copy a layer's tensors out of host read-ahead buffers (GB10: the GPU reads host memory in place) to their
// 256-aligned places in one device allocation. Destination offsets are 16-aligned; sources are at any byte offset
// (safetensors tensors are 2-byte aligned at best), so each thread loads the two aligned 16-byte words around its
// source and funnel-shifts them. The source buffer must be readable 16 bytes past each segment's end.
__global__ void spark_copy_segments_kernel(char* __restrict__ dst, const char* __restrict__ src, const long long* __restrict__ seg, int n) {
  const long long total = seg[4 * n + 3];
  for (long long c = blockIdx.x * (long long)blockDim.x + threadIdx.x; c < total; c += (long long)gridDim.x * blockDim.x) {
    int lo = 0, hi = n - 1;
    while (lo < hi) { const int mid = (lo + hi + 1) >> 1; if (seg[4 * mid + 3] <= c) lo = mid; else hi = mid - 1; }
    const long long k = c - seg[4 * lo + 3], len = seg[4 * lo + 2], off = k * 16;
    const char* s = src + seg[4 * lo] + off;
    char* d = dst + seg[4 * lo + 1] + off;
    if (off + 16 <= len) {
      const uintptr_t a = (uintptr_t)s & ~(uintptr_t)15;
      const unsigned sh = (unsigned)((uintptr_t)s - a);
      const uint4 w0 = *reinterpret_cast<const uint4*>(a);
      uint4 o;
      if (sh == 0) o = w0;
      else {
        const uint4 w1 = *reinterpret_cast<const uint4*>(a + 16);
        const unsigned w[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
        const unsigned q = sh >> 2, b = (sh & 3) * 8;
        unsigned r[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) r[j] = __funnelshift_r(w[q + j], w[q + j + 1], b);
        o = make_uint4(r[0], r[1], r[2], r[3]);
      }
      *reinterpret_cast<uint4*>(d) = o;
    } else {
      for (long long j = off; j < len; ++j) d[j - off] = s[j - off];
    }
  }
}
extern "C" int spark_copy_segments(void* dst, const void* src, const long long* seg, int n, long long chunks, cudaStream_t st) {
  if (n <= 0 || chunks <= 0) return 0;
  const long long b = (chunks + 255) / 256;
  spark_copy_segments_kernel<<<(int)(b < 8192 ? b : 8192), 256, 0, st>>>((char*)dst, (const char*)src, seg, n);
  return (int)cudaGetLastError();
}
