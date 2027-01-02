// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Included inside the anonymous namespace, after tk_key.
#pragma once

// One summary per warp. For a row with <65536 scores the lower
// half (equal) never carries into the upper half (strictly greater).
template<int NT>
__device__ __forceinline__ unsigned tk_before(unsigned inclusive, unsigned (&base)[NT / 32]) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  if (lane == 31) base[warp] = inclusive;
  __syncthreads();
  if (warp == 0) {
    unsigned p = lane < NT / 32 ? base[lane] : 0;
#pragma unroll
    for (int i = 1; i < NT / 32; i *= 2) {
      const unsigned v = __shfl_up_sync(0xffffffffu, p, i);
      if (lane >= i) p += v;
    }
    if (lane < NT / 32) base[lane] = p;
  }
  __syncthreads();
  return warp ? base[warp - 1] : 0;
}

// Each warp owns a contiguous run. Keep the keys for both digit
// histograms and placement, fetching each BF16 score only once.
// The normal single-CTA and multi-CTA paths still handle wider rows.
template<int NT, int R, bool Sparse>
__global__ __launch_bounds__(NT) void topk_resident(const __nv_bfloat16* __restrict__ score,
    const int64_t* __restrict__ pos, int ratio, int Tc, int k, long long offset, int64_t* __restrict__ out) {
  pdl_entry();
  static_assert(NT * R < 65536 && NT >= 256 && NT % 32 == 0 && R <= 32);
  const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const auto* row = score + (long long)t * Tc;
  const long long lens = (pos[t] + 1) / ratio;
  __shared__ TopkSelectSmem sm;
  __shared__ unsigned base[NT / 32];
  const int first = warp * (32 * R) + lane;
  // Hold 12 keys in registers and 20 in shared memory for 32K.
  // Consecutive lanes read consecutive words. No dynamic scratch.
  constexpr int Local = R == 32 ? 12 : R;
  __shared__ unsigned tail[R > Local ? NT * ((R - Local) / 2) : 1];
  unsigned keys[Local];
  unsigned low = 0;
#pragma unroll
  for (int j = 0; j < R; ++j) {
    const int i = first + j * 32;
    const unsigned key = i < Tc ? tk_key(row[i]) : 0;
    if (j < Local) keys[j] = key;
    else if (j & 1) tail[((j - Local) / 2) * NT + tid] = low | (key << 16);
    else low = key;
  }
  const auto get = [&](int j) {
    if (j < Local) return keys[j];
    return (tail[((j - Local) / 2) * NT + tid] >> (16 * (j & 1))) & 65535u;
  };
  if (tid == 0) { sm.prefix = sm.mask = 0; sm.need = k; }
#pragma unroll
  for (int d = 1; d >= 0; --d) {
    if (tid < 256) sm.hist[tid] = 0;
    __syncthreads();
    const unsigned prefix = sm.prefix, mask = sm.mask;
#pragma unroll
    for (int j = 0; j < R; ++j) {
      const unsigned key = get(j), digit = (key >> (8 * d)) & 255u;
      if (first + 32 * j < Tc && (key & mask) == prefix) atomicAdd(sm.hist + digit, 1u);
    }
    __syncthreads();
    topk_digit(sm, prefix, mask, 8 * d);
    __syncthreads();
  }
  const unsigned thr = sm.prefix, need = (unsigned)sm.need;
  // Earlier selected = earlier larger + min(earlier equal, tie budget).
  // Only a valid index may equal threshold zero. Invalid keys are zero.
  if constexpr (Sparse) {
    // Assign a window of 32 positions to a lane. Scan the two
    // populations together, then visit only set bits in index order.
    unsigned gt = 0, eq = 0;
#pragma unroll
    for (int j = 0; j < R; ++j) {
      const unsigned key = get(j);
      const unsigned a = __ballot_sync(0xffffffffu, key > thr);
      const unsigned b = __ballot_sync(0xffffffffu, key == thr && first + 32 * j < Tc);
      if (j == lane) { gt = a; eq = b; }
    }
    const unsigned mine = (__popc(gt) << 16) + __popc(eq);
    unsigned p = mine;
#pragma unroll
    for (int i = 1; i < 32; i *= 2) {
      const unsigned v = __shfl_up_sync(0xffffffffu, p, i);
      if (lane >= i) p += v;
    }
    const unsigned prefix = p - mine + tk_before<NT>(p, base);
    unsigned e = prefix & 65535u;
    unsigned rank = (prefix >> 16) + min(e, need);
    unsigned choices = gt | (e < need ? eq : 0);
    while (choices) {
      const unsigned bit = choices & -choices;
      const int i = (warp * R + lane) * 32 + __ffs(bit) - 1;
      out[(long long)t * k + rank++] = i >= lens ? -1 : (long long)i + offset;
      choices &= choices - 1;
      if ((bit & eq) && ++e == need) choices &= gt;
    }
  } else {
    // Dense selections benefit from one writer per lane.
    unsigned mine = 0;
#pragma unroll
    for (int j = 0; j < R; ++j) {
      const unsigned key = get(j);
      mine += key > thr ? 0x10000u : (key == thr && first + j * 32 < Tc);
    }
    const unsigned sum = __reduce_add_sync(0xffffffffu, mine);
    unsigned prefix = tk_before<NT>(sum, base);
    if (!sum || (prefix >> 16) + min(prefix & 65535u, need) >= (unsigned)k) return;
    const unsigned lower = (1u << lane) - 1u;
#pragma unroll
    for (int j = 0; j < R; ++j) {
      const int i = first + 32 * j;
      const unsigned key = get(j);
      const unsigned gt = __ballot_sync(0xffffffffu, key > thr);
      const unsigned eq = __ballot_sync(0xffffffffu, key == thr && i < Tc);
      const unsigned e = (prefix & 65535u) + __popc(eq & lower);
      if (key > thr || (key == thr && i < Tc && e < need)) {
        const unsigned rank = (prefix >> 16) + __popc(gt & lower) + min(e, need);
        out[(long long)t * k + rank] = i >= lens ? -1 : (long long)i + offset;
      }
      prefix += (__popc(gt) << 16) + __popc(eq);
    }
  }
}

template<int NT, int R, bool Sparse>
static int resident_launch(const __nv_bfloat16* score, const int64_t* pos, int ratio, int T, int Tc, int k,
                           long long offset, int64_t* out, cudaStream_t stream) {
  return int(pdl_launch((topk_resident<NT, R, Sparse>), dim3(T), dim3(NT), 0, stream,
                        score, pos, ratio, Tc, k, offset, out));
}

static int resident_select(const __nv_bfloat16* score, const int64_t* pos, int ratio, int T, int Tc, int k,
                           long long offset, int64_t* out, cudaStream_t stream) {
  if (Tc <= 2048) return resident_launch<256, 8, false>(score, pos, ratio, T, Tc, k, offset, out, stream);
  if (Tc <= 4096) {
    if (T <= 16) return resident_launch<1024, 4, false>(score, pos, ratio, T, Tc, k, offset, out, stream);
    return resident_launch<256, 16, false>(score, pos, ratio, T, Tc, k, offset, out, stream);
  }
  if (Tc <= 8192) return resident_launch<512, 16, true>(score, pos, ratio, T, Tc, k, offset, out, stream);
  if (Tc <= 16384) return resident_launch<1024, 16, true>(score, pos, ratio, T, Tc, k, offset, out, stream);
  return resident_launch<1024, 32, true>(score, pos, ratio, T, Tc, k, offset, out, stream);
}
