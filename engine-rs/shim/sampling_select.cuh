// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Included by sampling.cu after SampSmem and the weight conversion.
// Sorting, reductions and threshold searches use a full block.
#pragma once

static_assert(SAMP_NT == 1024 && SAMP_CAP == 2 * SAMP_NT, "selection block layout");

// One comparator per thread covers the full 2048-key sorting network.
// Keep token order for the ordinary candidate path. The weighted path
// needs only keys: equal logits produce the same final threshold.
template<bool WithIds>
__device__ __forceinline__ void samp_sort(SampSmem& sm, int n) {
  const int tid = threadIdx.x;
  int np = 1;
  while (np < n) np *= 2;
  for (int i = n + tid; i < np; i += SAMP_NT) {
    sm.ckey[i] = 0;
    if constexpr (WithIds) sm.cidx[i] = 0x7fffffff;
  }
  __syncthreads();
  for (int h = 2; h <= np; h *= 2)
    for (int j = h >> 1; j; j >>= 1) {
      const int i = 2 * tid - (tid & (j - 1));
      if (i < np) {
        const unsigned a = sm.ckey[i], b = sm.ckey[i+j];
        if constexpr (WithIds) {
          const int ai = sm.cidx[i], bi = sm.cidx[i+j];
          if (((i & h) == 0) != (a > b || (a == b && ai < bi))) {
            sm.ckey[i] = b; sm.ckey[i+j] = a;
            sm.cidx[i] = bi; sm.cidx[i+j] = ai;
          }
        } else {
          sm.ckey[i] = (i & h) ? min(a,b) : max(a,b);
          sm.ckey[i+j] = (i & h) ? max(a,b) : min(a,b);
        }
      }
      __syncthreads();
    }
}

// Each shared bin is two 32-bit words. atomicAdd returns a unique prior
// low word, hence each wrap contributes one carry. Read only after all
// updates have completed. Integer addition is exact modulo 2^64.
__device__ __forceinline__ void samp_accum(unsigned* hist, unsigned b, unsigned long long q) {
  const unsigned lo = (unsigned)q;
  const unsigned prev = atomicAdd(&hist[2 * b], lo);
  const unsigned hi = (unsigned)(q >> 32) + (prev > ~lo);
  if (hi) atomicAdd(&hist[2 * b + 1], hi);
}

__device__ __forceinline__ unsigned long long samp_mass(const unsigned* hist, int b) {
  return hist[2 * b] | ((unsigned long long)hist[2 * b + 1] << 32);
}

// CTA scan with an exact unsigned result. Uses hist as 32 warp partials.
__device__ __forceinline__ unsigned long long samp_u_prefix(unsigned long long x, SampSmem& sm, unsigned long long& total) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  unsigned long long inc = x;
#pragma unroll
  for (int i = 1; i < 32; i *= 2) {
    const unsigned long long v = __shfl_up_sync(0xffffffffu, inc, i);
    if (lane >= i) inc += v;
  }
  if (lane == 31) { sm.hist[2*warp] = (unsigned)inc; sm.hist[2*warp+1] = (unsigned)(inc >> 32); }
  __syncthreads();
  if (warp == 0) {
    unsigned long long v = samp_mass(sm.hist, lane);
#pragma unroll
    for (int i = 1; i < 32; i *= 2) {
      const unsigned long long y = __shfl_up_sync(0xffffffffu, v, i);
      if (lane >= i) v += y;
    }
    sm.hist[2*lane] = (unsigned)v;
    sm.hist[2*lane+1] = (unsigned)(v >> 32);
  }
  __syncthreads();
  total = samp_mass(sm.hist, 31);
  const unsigned long long prior = warp ? samp_mass(sm.hist, warp-1) : 0;
  __syncthreads();
  return prior + inc - x;
}

__device__ __forceinline__ int samp_weight_bin(float u) {
  // u=(logit-max)/temperature <= 0. Smaller distance means higher logit.
  return __float2int_rz(fminf(-u * 32.f, 1023.f));
}

// Exact weighted selection. Group by distance from the maximum, locate
// the band containing the requested cumulative mass, and refine only
// within that band. Its members still use the original 32-bit logits.
__device__ __forceinline__ bool samp_weight_cut(SampSmem& sm, const float* row, int V, float m, float T,
                                                  float top_p, float min_p, unsigned& cut) {
  if (!isfinite(m) || !isfinite(T) || V >= (1 << 23)) return false;
  const int tid = threadIdx.x;
  sm.ckey[tid] = sm.ckey[tid + SAMP_NT] = 0;
  if (tid == 0) { sm.cutm = 0xffffffffu; sm.n = 0; sm.mask = 0xffffffffu; sm.cut = 0; }
  __syncthreads();
  unsigned mink = 0xffffffffu;
  bool nan_seen = false;
  for (int i = tid; i < V; i += SAMP_NT) {
    const float l = row[i];
    const unsigned k = samp_key(l);
    if (k < cut) continue;
    nan_seen |= !k;
    const float u = (l - m) / T, w = expf(u);
    const unsigned long long q = samp_fix40(w);
    if (q) samp_accum(sm.ckey, samp_weight_bin(u), q);
    if (min_p > 0.f && w >= min_p) mink = min(mink, k);
  }
  if (min_p > 0.f) {
    const unsigned v = __reduce_min_sync(0xffffffffu, mink);
    if (!(tid & 31)) atomicMin(&sm.cutm, v);
  }
  if (__syncthreads_or(nan_seen)) return false;
  const unsigned long long mass = samp_mass(sm.ckey, tid);
  unsigned long long total;
  const unsigned long long prior = samp_u_prefix(mass, sm, total);
  unsigned long long need = (unsigned long long)ceil((double)top_p * (double)total);
  if (need < 1) need = 1;
  if (need > total) return false;
  if (prior < need && prior + mass >= need) {
    sm.prefix = tid;
    sm.above = need - prior;
  }
  __syncthreads();
  const int at = sm.prefix;
  unsigned lo = 0xffffffffu, hi = 0;
  for (int i = tid; i < V; i += SAMP_NT) {
    const float l = row[i];
    if (samp_weight_bin((l - m) / T) != at) continue;
    const unsigned k = samp_key(l);
    if (k < cut) continue;
    lo = min(lo, k); hi = max(hi, k);
    const unsigned j = atomicAdd(&sm.n, 1);
    if (j < SAMP_CAP) sm.ckey[j] = k;
  }
  lo = __reduce_min_sync(0xffffffffu, lo);
  hi = __reduce_max_sync(0xffffffffu, hi);
  if (!(tid & 31)) { atomicMin(&sm.mask, lo); atomicMax(&sm.cut, hi); }
  __syncthreads();
  const int n = sm.n;
  if (n == 0) return false;
  if (sm.mask != sm.cut) {
    if (n > SAMP_CAP) return false;
    samp_sort<false>(sm, n);
    auto mass_at = [&](int i) -> unsigned long long {
      if (i >= n) return 0;
      const unsigned k = sm.ckey[i];
      const float l = __uint_as_float(k & 0x80000000u ? (k & 0x7fffffffu) : ~k);
      return samp_fix40(expf((l - m) / T));
    };
    const unsigned long long a = mass_at(2*tid), b = mass_at(2*tid+1);
    const unsigned long long base = samp_u_prefix(a+b, sm, total);
    const unsigned long long want = sm.above;
    if (base < want && base + a + b >= want) sm.cut = sm.ckey[2*tid + (base + a < want)];
    __syncthreads();
  }
  cut = max(cut, sm.cut);
  if (sm.cutm != 0xffffffffu) cut = max(cut, sm.cutm);
  __syncthreads();
  return true;
}

// Fallback for an overfull band or nonfinite values. The first radix
// histogram is accumulated during normalization.
__device__ __forceinline__ void samp_weight_radix(SampSmem& sm, const float* row, int V, float m, float T,
                                                    const SampRow& p, unsigned& cut) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const bool minp = p.min_p > 0.f;
  unsigned long long zl = 0;
  unsigned mink = 0xffffffffu;
  if (tid < 512) sm.hist[tid] = 0;
  __syncthreads();
  for (int i = tid; i < V; i += SAMP_NT) {
    const float l = row[i];
    const unsigned k = samp_key(l);
    if (k < cut) continue;
    const float w = expf((l - m) / T);
    const unsigned long long q = samp_fix40(w);
    zl += q;
    if (q) samp_accum(sm.hist, k >> 24, q);
    if (minp && w >= p.min_p) mink = min(mink, k);
  }
  for (int o = 16; o; o >>= 1) { zl += __shfl_xor_sync(0xffffffffu, zl, o); mink = min(mink, __shfl_xor_sync(0xffffffffu, mink, o)); }
  if (tid == 0) { sm.above = 0; sm.cutm = 0xffffffffu; sm.prefix = 0; sm.mask = 0; }
  __syncthreads();
  if (lane == 0) { atomicAdd(&sm.above, zl); atomicMin(&sm.cutm, mink); }
  __syncthreads();
  const unsigned long long z = sm.above;
  unsigned long long need = (unsigned long long)ceil((double)p.top_p * (double)z);
  if (need < 1) need = 1;
  __syncthreads();
  if (tid == 0) sm.above = 0;
  for (int d = 3; d >= 0; --d) {
    if (d != 3 && tid < 512) sm.hist[tid] = 0;
    __syncthreads();
    const unsigned prefix = sm.prefix, mask = sm.mask;
    const int sh = 8 * d;
    if (d != 3) {
      for (int i = tid; i < V; i += SAMP_NT) {
        const float l = row[i];
        const unsigned k = samp_key(l);
        if (k >= cut && (k & mask) == prefix) {
          const unsigned long long q = samp_fix40(expf((l - m) / T));
          if (q) samp_accum(sm.hist, (k >> sh) & 255u, q);
        }
      }
    }
    __syncthreads();
    if (warp == 0) {
      // lane l owns digits 255-8l .. 248-8l (descending), as topk_select.cuh
      unsigned long long c[8], s = 0;
#pragma unroll
      for (int j = 0; j < 8; ++j) { c[j] = samp_mass(sm.hist, 255 - 8 * lane - j); s += c[j]; }
      unsigned long long inc = s;
#pragma unroll
      for (int off = 1; off < 32; off <<= 1) { const unsigned long long v = __shfl_up_sync(0xffffffffu, inc, off); if (lane >= off) inc += v; }
      const unsigned long long base = sm.above, exc = inc - s;
      const unsigned hit = __ballot_sync(0xffffffffu, base + inc >= need);
      const int first = hit ? __ffs(hit) - 1 : 31;
      // Order the warp-wide read before replacing the shared radix state.
      __syncwarp();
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
  cut = max(cut, sm.prefix);
  if (minp && sm.cutm != 0xffffffffu) cut = max(cut, sm.cutm);
  __syncthreads();
}

// Use a monotone coarse index to find a *superset*, not an approximate
// top-k. Keep 6 leading mantissa bits for magnitudes in [2^-8, 2^8),
// saturating the tails independently on the two sides of zero.
__device__ __forceinline__ int samp_band(unsigned key) {
  const bool pos = key >= 0x80000000u;
  const int i = int(key >> 17) - (pos ? (256 + 119) : 121) * 64;
  return min(1023, max(0, i)) + (pos ? 1024 : 0);
}

__device__ __forceinline__ unsigned samp_band_cut(SampSmem& sm, const float* row, int V, int k, float& m) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  sm.ckey[tid] = sm.ckey[tid + SAMP_NT] = 0;
  if (tid == 0) sm.cut = 0;
  __syncthreads();
  for (int i = tid; i < V; i += SAMP_NT) {
    const float l = row[i];
    m = fmaxf(m, l);
    atomicAdd(&sm.ckey[samp_band(samp_key(l))], 1u);
  }
  __syncthreads();
  const int bin = SAMP_CAP - 1 - 2 * tid;
  const int a = sm.ckey[bin], b = sm.ckey[bin - 1];
  int inc = a + b;
#pragma unroll
  for (int i = 1; i < 32; i *= 2) {
    const int v = __shfl_up_sync(0xffffffffu, inc, i);
    if (lane >= i) inc += v;
  }
  if (lane == 31) sm.ri[warp] = inc;
  __syncthreads();
  if (warp == 0) {
    int sum = sm.ri[lane];
#pragma unroll
    for (int i = 1; i < 32; i *= 2) {
      const int v = __shfl_up_sync(0xffffffffu, sum, i);
      if (lane >= i) sum += v;
    }
    sm.ri[lane] = sum;
  }
  __syncthreads();
  if (warp) inc += sm.ri[warp - 1];
  if (inc >= k && inc - a - b < k) {
    const bool first = inc - b >= k;
    const int j = bin - !first;
    // Select the low endpoint of the kth band. Reject overflow and
    // band zero (it contains the distinguished invalid key for NaNs).
    if (j > 0 && inc - (first ? b : 0) <= SAMP_CAP) {
      sm.cut = j == 1024 ? 0x80000000u :
               unsigned(j < 1024 ? j + 121 * 64 : j - 1024 + (256 + 119) * 64) << 17;
    }
  }
  __syncthreads();
  return sm.cut;
}
