// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Included after the exact C12 kernels. Only the screened candidates
// read a fifth plane, one sign bit per weight. Never use these bits
// for a seed, returned score, tie break, or the overflow fallback.
//
// Write E=W-S for the measured four-bit error, z=x-Da for the input
// residual, s=sign(E), b=mean(abs(E)) and E1=E-bs. For any int8 q
// and positive step h,
//    z.E <= ||z|| ||E1|| + b * (h * q.s + sum(abs(z-hq))).
// Thus we can improve the first upper bound by subtracting a lower
// bound on ||z||*(||E||-||E1||) and adding the second term above.
// Leave the original slack for FP32 math, projections and sampling
// in place. Always fall back on nonfinite or invalid input rows.
#pragma once

namespace ds41_head4 {
using ds41_head6::sum256;
using BF = __nv_bfloat16;
constexpr int K = ds41_head6::K;
static_assert(K == 5120);

__global__ void residual(const BF* src, const float* sc, unsigned* signs, float2* coeff, unsigned* bad) {
  const int row = blockIdx.x, t = threadIdx.x, j = t / 32, lane = t % 32;
  __shared__ double tmp[8];
  double l1 = 0., e2 = 0.;
  unsigned mask = 0;
  if (t < K/32) {
    const BF* w = src + row*K;
    for (int s = 0; s < 8; ++s) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int k = 1024*j + 128*s + 32*i + lane;
        const float a = __bfloat162float(w[k]);
        const double e = double(a) - double(code(a, sc[row])) * sc[row];
        l1 += fabs(e);
        e2 += e * e;
        mask |= unsigned(e >= 0.) << (8*i+s);
      }
    }
    signs[row*(K/32)+t] = mask;
  }
  l1 = sum256(l1, tmp);
  e2 = sum256(e2, tmp);
  if (!t) {
    // Use the actual rounded b below. FP64 squares and sums have
    // < 5120 steps, and |2*b*l1| <= ~2*e2. Inflate by 1e-10 of e2
    // before taking sqrt, even when E1 is nearly zero.
    const float b = float(l1/K);
    const double upper = fmax(0., e2*1.0000000001 - (2.*l1 - K*double(b))*b);
    const float gap = __double2float_rd(fmax(0., sqrt(e2)*.99999 - sqrt(upper))*.9999);
    if (!isfinite(gap+b)) atomicOr(bad, 1u);
    coeff[row] = make_float2(b, gap);
  }
}

// Quantize the input residual once per query. Clipping and all rounding
// are measured directly. The integer sum and dot are bounded by 127*K,
// so they and their signed difference fit exactly even in FP32.
__global__ void quant(const BF* x, const float4* dir, const float2* xn, int* q, float4* params) {
  const int r = blockIdx.x;
  const float2 a = xn[32+r], b = xn[64+r];
  __shared__ double tmp[8];
  quantize_residual<K>(r, xn[r].x, tmp, q, params, [&](int k) {
    const float4 d = dir[k];
    double z = __bfloat162float(x[r*K+k]);
    z -= double(a.x) * d.x;
    z -= double(a.y) * d.y;
    z -= double(b.x) * d.z;
    z -= double(b.y) * d.w;
    return z;
  });
}

struct View {
  const unsigned* sign;
  const float2* coeff;
  const int* q;
  const float4* params;

  __device__ __forceinline__ float refine(int r, int row, float upper) const {
    const int lane = threadIdx.x & 31;
    int acc = 0;
#pragma unroll
    for (int j = 0; j < K/1024; ++j) {
      const unsigned mask = sign[row*(K/32)+32*j+lane];
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        const int word = q[r*(K/4)+j*256+s*32+lane];
        acc = __dp4a(word, int((mask>>s)&0x01010101u), acc);
      }
    }
    const float4 z = params[r];
    const float2 b = coeff[row];
    const int count = __reduce_add_sync(0xffffffffu, acc);
    const float dp = __fmul_ru(z.x, 2.f*count - z.w);
    const float delta = __fmul_ru(b.x, __fadd_ru(dp, z.y));
    const float bound = __fadd_ru(__fadd_ru(upper, delta), -__fmul_rd(z.z, b.y));
    return bound < upper ? bound : upper;
  }
};

// Each vocabulary id appears at most once. A non-comparable upper
// bound is retained. Invalid rows already have the fallback bit set.
__global__ void collect(const float* ub, const float* lb, int v, uint16_t* cand, int* cnt) {
  const int r = blockIdx.y, row = blockIdx.x * 256 + threadIdx.x, lane = threadIdx.x % 32;
  const bool keep = row < v && !(ub[r*v+row] < lb[r]);
  const unsigned mask = __ballot_sync(0xffffffffu, keep);
  if (!mask) return;
  int base = 0;
  if (!lane) base = atomicAdd(cnt+r, __popc(mask));
  base = __shfl_sync(0xffffffffu, base, 0);
  if (keep) cand[r*v+base+__popc(mask&((1u<<lane)-1))] = uint16_t(row);
}
} // namespace ds41_head4

// Optional extra K=16 MMA for the Q4 screen. Let S be the actual decoded
// matrix, E=W-S, D the load-time directions, a any measured half vector,
// y=sc*half(D^T E/sc), h=half(x). Then
//   x.W - (h.S + a.y) = (x-h).S + (x-Da).E + a.(D^T E-y).
// Save ||E||, max(||W||,||[S,y]||)+1024*||D^T E-y|| in plane 0.
// Plane 1 is reserved for sign refinement, planes 2..5 store 16 half
// coefficients per item. ||[x,a]||/1024 pays the projection error.
// The second pass bounds the measured FP32 residual. Keep the allowance
// for its difference from x-Da even when the sign bound is tighter.
// Every returned score and every lower bound still uses C12.
namespace ds41_head16 {
using ds41_head6::sum256;
constexpr int P = 16, K = ds41_head4::K;
static_assert(P == 16 && K == 5120);

__global__ void augment(const __nv_bfloat16* raw, const float* dir, const float* scale,
                        float2* bnd, int v, unsigned* bad) {
  const int r=blockIdx.x, t=threadIdx.x;
  __shared__ double tmp[8];
  const auto* row=raw+static_cast<long long>(r)*K;
  const double sc=scale[r];
  if (!(sc>0.) || !isfinite(sc)) {
    if (!t) atomicOr(bad,1u);
    return;
  }
  double projection[P]={}, e2=0, s2=0, w2=0;
#pragma unroll 1
  for (int k=t;k<K;k+=256){
    const float w=__bfloat162float(row[k]);
    const double s=ds41_head4::code(w,scale[r])*sc;
    const double e=double(w)-s;
    e2+=e*e; s2+=s*s; w2+=double(w)*w;
#pragma unroll
    for(int i=0;i<P;++i)projection[i]+=e*dir[i*K+k];
  }
  e2=sum256(e2,tmp); s2=sum256(s2,tmp); w2=sum256(w2,tmp);
  double error=0;
#pragma unroll
  for(int i=0;i<P;++i) {
    double u=sum256(projection[i],tmp);
    if(!t){
      const __half c=__float2half_rn(float(u/sc));
      const double y=double(__half2float(c))*sc;
      s2+=y*y;
      error+=(u-y)*(u-y);
      reinterpret_cast<__half*>(bnd+2*v)[P*r+i]=c;
    }
  }
  if(!t){
    const double extra=sqrt(error)+sqrt(e2)*1.e-7;
    const double norm=sqrt(fmax(w2,s2)) + 1024.*extra;
    if (!(sc>0.) || !isfinite(norm+e2)) atomicOr(bad,1u);
    bnd[r]=make_float2(float(sqrt(e2)*1.0001),float(norm*1.001));
  }
}

__global__ void prep(const __nv_bfloat16* x, const float* dir, int m, int world,
                     __half* xh,float2* xn,int*cnt,unsigned long long*keys,int*overflow,float*packet, int* q){
  const int r=blockIdx.x,t=threadIdx.x;
  auto* params=reinterpret_cast<float4*>(q+K*m/4);
  auto* ah=reinterpret_cast<__half*>(xn+32);
  __shared__ double tmp[8];
  float a[P]={};
  double x2=0,h2=0,z2=0,l1=0,a2=0;
#pragma unroll 1
  for(int k=t;k<K;k+=256){
    float v=__bfloat162float(x[r*K+k]);
    __half hv=__float2half_rn(v);
    xh[r*K+k]=hv;
    double e=double(v)-__half2float(hv);
    h2+=e*e;x2+=double(v)*v;
#pragma unroll
    for(int i=0;i<P;++i)a[i]=__fmaf_rn(v,dir[i*K+k],a[i]);
  }
  x2=sum256(x2,tmp); h2=sum256(h2,tmp);
  // Each of the P projections is advisory. Only the stored half is
  // used to form and bound the actual residual. Reduce all together.
  __shared__ float part[8][P];
  __shared__ float coeff[P];
#pragma unroll
  for(int i=0;i<P;++i) {
    float w=a[i];
#pragma unroll
    for(int d=16;d;d/=2)w+=__shfl_xor_sync(0xffffffffu,w,d);
    if((t&31)==i)part[t/32][i]=w;
  }
  __syncthreads();
  if(t<P) {
    float v=0.f;
#pragma unroll
    for(int i=0;i<8;i++)v+=part[i][t];
    const auto c=__float2half_rn(v);
    ah[r*P+t]=c;
    coeff[t]=__half2float(c);
  }
  __syncthreads();
#pragma unroll
  for(int i=0;i<P;++i) {
    a[i]=coeff[i];
    l1+=fabs(double(a[i]));a2+=double(a[i])*a[i];
  }
  const float h=fmaxf(float(sqrt(fmax(0.,x2-a2))*.00053),0x1p-46f);
  double err=0;
  int qs=0;
#pragma unroll 1
  for(int j=0;j<K/1024;++j){
    unsigned word=0;
#pragma unroll
    for(int i=0;i<4;++i){
      const int k=1024*j+128*(t>>5)+32*i+t%32;
      float z=__bfloat162float(x[r*K+k]);
#pragma unroll
      for(int d=0;d<P;++d) z=__fmaf_rn(-a[d],dir[d*K+k],z);
      int u=__float2int_rn(fminf(127.f,fmaxf(-127.f,z/h)));
      word|=(unsigned(u)&255u)<<(i*8);
      qs+=u;z2+=double(z)*z;
      err+=fabs(double(z)-double(h)*u);
    }
    q[r*(K/4)+j*256+t]=int(word);
  }
  z2=sum256(z2,tmp);
  err=sum256(err,tmp);
  const double total=sum256(qs,tmp);
  if(!t){
    const bool fail=!isfinite(x2+h2+z2+l1+a2+err) || (x2>0&&x2<0x1p-40);
    // The explicit FP32 FMAs produce z0. Their accumulated difference
    // from x-Da costs <= 2^-16*(norm(x)+sum(abs(a))) for P<=32.
    // The additional projection error is charged to the second term
    // via 1024*extra times 2^-10*norm([x,a]).
    const float zn=float((sqrt(z2)+(sqrt(x2)+l1)*0x1p-16)*1.0011);
    xn[r]=make_float2(zn,float((sqrt(h2)+sqrt(x2+a2)*0x1p-10)*1.0011));
    params[r]=make_float4(h,__double2float_ru(err*1.0002 + double(zn)*1.e-6),
        __double2float_rd(fmax(0.,sqrt(z2)*.9999-double(zn)*1.e-6)),float(total));
    cnt[r]=0;
    keys[r]=fail?~0ULL:0ULL;
    if(!r)*overflow=0;
  }
  if(!r)for(int i=t;i<world*m*2;i+=256)packet[i]=0.f;
}

} // namespace ds41_head16
