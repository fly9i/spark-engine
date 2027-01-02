// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Shared Gumbel-max sampling helpers (keyed by (seed, pos, global vocab id)).
#pragma once
#include <math.h>

__device__ __forceinline__ unsigned long long glm53_mix64(unsigned long long x){
  x^=x>>30;x*=0xbf58476d1ce4e5b9ULL;x^=x>>27;x*=0x94d049bb133111ebULL;x^=x>>31;return x;
}
__device__ __forceinline__ float gumbel_exact(unsigned long long key,long long id,float t){
  if(!(t>0.f))return 0.f;
  unsigned long long h=glm53_mix64(key^glm53_mix64((unsigned long long)id+0x9e3779b97f4a7c15ULL));
  double r=((double)(h>>11)+0.5)*(1.0/9007199254740992.0);double e=-log1p(-r);return (float)(-(double)t*log(e));
}
// The FP64 target above rounds m + 1/2 *before* scaling. For m >= 2^52,
// the ULP is one and a midpoint rounds to the even neighbor. Thus the
// complement is (2^53 - m) rounded down to an even integer. In particular
// m = 2^53 - 1 has r == 1 and noise -inf. The unrounded midpoint can
// miss an exact winner by ~0.008 * temperature just one cell earlier.
// Draft-only rankings keep their historical FP32 approximation.
template<bool Screen>
__device__ __forceinline__ float gumbel_estimate_bits(unsigned long long m, float t) {
  float e;
  if (m < (1ULL << 52)) {
    const float r = ((float)m + 0.5f) * 0x1p-53f;
    e = -log1pf(-r);
  } else {
    const unsigned long long d = (1ULL << 53) - m;
    const float u = (Screen ? (float)(d & ~1ULL) : ((float)d - 0.5f)) * 0x1p-53f;
    e = -logf(u);
  }
  return -t * logf(e);
}
template<bool Screen = true>
__device__ __forceinline__ float gumbel_estimate(unsigned long long key,long long id,float t){
  if(!(t>0.f))return 0.f;
  unsigned long long h=glm53_mix64(key^glm53_mix64((unsigned long long)id+0x9e3779b97f4a7c15ULL));
  return gumbel_estimate_bits<Screen>(h>>11, t);
}
// For finite screening scores only. Protect final subnormal rounding at
// very small temperatures. A nonfinite score must always reach rescoring.
__device__ __forceinline__ float gumbel_radius(float t, float score) {
  return fmaxf(0x1p-120f, t * 1e-4f + 1e-5f * fabsf(score));
}
__device__ __forceinline__ bool gumbel_better(float v,int i,float bv,int bi){
  const bool vn=v!=v,bn=bv!=bv;
  if(vn||bn)return vn&&(!bn||i<bi);
  return v>bv||(v==bv&&i<bi);
}
