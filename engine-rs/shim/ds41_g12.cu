// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// K=5120 DS41 C12 alternative for small, immutable BF16 projections.
// 20 groups of 8 BF16s per lane. Retain the BF16 matrix for the prefill
// and exceptional groups. Every regular element occupies 12 bits.
#include <cuda_runtime.h>
#include "ds41_pdl.cuh"
#include <cstdint>
#include <type_traits>
#include <cuda_bf16.h>

namespace ds41_g12 {
constexpr unsigned SIGN=0x80008000u, CORE=0x87ff87ffu, PAD=0x78007800u;
constexpr unsigned BIAS=0x36803680u;  // exponent 109
struct Code { unsigned h0,h1,h2; };
struct View { const uint16_t* src; const unsigned* data; const unsigned* mask; };

// The low 11 bits of magnitude-minus-bias and the sign stay in place.
// Each of the first three pairs supplies four free bits for the fourth.
__device__ __forceinline__ Code encode(uint4 u, bool& escaped) {
  unsigned x[4]={u.x,u.y,u.z,u.w};
  unsigned bad=0;
#pragma unroll
  for (int j=0;j<4;++j) {
    unsigned a=(x[j]&0x7fffu)-0x3680u, b=((x[j]>>16)&0x7fffu)-0x3680u;
    bad |= (a|b)>>11;
    x[j]=(x[j]&SIGN)|((a|(b<<16))&CORE);
  }
  escaped=bad!=0;
  unsigned d=(x[3]&0x07ff07ffu)|((x[3]&SIGN)>>4);
  return {x[0]|((d<<11)&PAD),x[1]|((d<<7)&PAD),x[2]|((d<<3)&PAD)};
}

__device__ __forceinline__ uint4 unpack(Code p) {
  unsigned d=((p.h0&PAD)>>11)|((p.h1&PAD)>>7)|((p.h2&PAD)>>3);
  unsigned tail=(d&0x07ff07ffu)|((d<<4)&SIGN);
  return make_uint4((p.h0&CORE)+BIAS,(p.h1&CORE)+BIAS,(p.h2&CORE)+BIAS,tail+BIAS);
}

// Four steps of one lane span 48 bytes, read in three aligned stripes.
__global__ void pack(const uint16_t* src, unsigned* data, unsigned* mask) {
  const int row=blockIdx.x, lane=threadIdx.x;
  unsigned flags=0;
#pragma unroll 1
  for (int g=0;g<5;++g) {
    Code p[4];
#pragma unroll
    for (int j=0;j<4;++j) {
      const int i=g*4+j;
      const uint4 raw=reinterpret_cast<const uint4*>(src)[row*640+i*32+lane];
      bool bad;
      p[j]=encode(raw,bad);
      flags|=(unsigned)bad<<i;
    }
    auto* z=reinterpret_cast<uint4*>(data+row*1920+g*384)+lane;
    z[0]=make_uint4(p[0].h0,p[0].h1,p[0].h2,p[1].h0);
    z[32]=make_uint4(p[1].h1,p[1].h2,p[2].h0,p[2].h1);
    z[64]=make_uint4(p[2].h2,p[3].h0,p[3].h1,p[3].h2);
  }
  mask[row*32+lane]=flags;
}
template<bool Stream>
__device__ __forceinline__ void load(const unsigned* z, int lane, Code (&p)[4]) {
  auto at=reinterpret_cast<const uint4*>(z)+lane;
  const uint4 a=Stream?__ldcs(at):__ldg(at);
  const uint4 b=Stream?__ldcs(at+32):__ldg(at+32);
  const uint4 c=Stream?__ldcs(at+64):__ldg(at+64);
  p[0]={a.x,a.y,a.z};
  p[1]={a.w,b.x,b.y};
  p[2]={b.z,b.w,c.x};
  p[3]={c.y,c.z,c.w};
}

__global__ void verify(View w, unsigned* bad) {
  const int row=blockIdx.x,lane=threadIdx.x;
  const unsigned f=w.mask[row*32+lane];
  for (int i=0;i<20;i+=4) {
    Code p[4];
    load<false>(w.data+row*1920+i*96,lane,p);
#pragma unroll
    for (int j=0;j<4;++j) {
      const uint4 v=unpack(p[j]);
      const uint4 r=reinterpret_cast<const uint4*>(w.src)[row*640+(i+j)*32+lane];
      const bool diff=v.x!=r.x||v.y!=r.y||v.z!=r.z||v.w!=r.w;
      if (diff!=bool((f>>(i+j))&1u)) atomicAdd(bad,1u);
    }
  }
}

// The activation is produced by a potentially concurrent PDL predecessor.
// __ldg can move before griddepcontrol.wait (even with a memory clobber
// on the wait). Bind the load to the ordered side of that boundary.
__device__ __forceinline__ uint4 activation(const uint4* ptr) {
  uint4 v;
  asm volatile("ld.global.v4.b32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr) : "memory");
  return v;
}

// As in c12_gemv_f32, only immutable weights may be touched before
// pdl_wait(). Each accumulator consumes the same 160 FMAs in order.
template<int M, int Warps=4, int Pref=2, bool Stream=true>
__global__ __launch_bounds__(Warps*32) void fast(
    const __nv_bfloat16* __restrict__ x, View w, float* __restrict__ y, int m, int n) {
  static_assert(Pref==1 || Pref==2 || Pref==4);
  pdl_trigger();
  const int row=blockIdx.x*Warps+(threadIdx.x>>5), lane=threadIdx.x&31;
  const int id=row*640+lane, base=blockIdx.y*M;
  const unsigned flags=w.mask[row*32+lane];
  const uint4* xr[M];
#pragma unroll
  for (int j=0;j<M;++j) xr[j]=reinterpret_cast<const uint4*>(x)+min(base+j,m-1)*640+lane;
  float acc[M]={};
#pragma unroll 1
  for (int it=0;it<20;it+=4) {
    Code code[4];
    load<Stream>(w.data+row*1920+it*96,lane,code);
    if (!it) pdl_wait();
    uint4 tile[M][Pref];
#pragma unroll
    for (int j=0;j<Pref;++j) {
#pragma unroll
      for (int r=0;r<M;++r) tile[r][j]=activation(xr[r]+(it+j)*32);
    }
#pragma unroll
    for (int j=0;j<4;++j) {
      const int i=it+j;
      uint4 cur[M];
#pragma unroll
      for (int r=0;r<M;++r) {
        cur[r]=tile[r][j%Pref];
        if (j+Pref<4) tile[r][j%Pref]=activation(xr[r]+(i+Pref)*32);
      }
      uint4 v=unpack(code[j]);
      if (__builtin_expect(((flags>>i)&1u)!=0,0))
        v=__ldg(reinterpret_cast<const uint4*>(w.src)+id+i*32);
      const auto* wp=reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
      for (int h=0;h<4;++h) {
        const float2 fv=__bfloat1622float2(wp[h]);
#pragma unroll
        for (int r=0;r<M;++r) {
          const auto* xp=reinterpret_cast<const __nv_bfloat162*>(&cur[r]);
          const float2 a=__bfloat1622float2(xp[h]);
          acc[r]=__fmaf_rn(a.x,fv.x,acc[r]);
          acc[r]=__fmaf_rn(a.y,fv.y,acc[r]);
        }
      }
    }
  }
#pragma unroll
  for (int r=0;r<M;++r) {
    float z=acc[r];
#pragma unroll
    for (int d=16;d;d>>=1) z+=__shfl_down_sync(0xffffffffu,z,d);
    if (!lane && r+base<m) y[(r+base)*n+row]=z;
  }
}
}  // namespace ds41_g12

extern "C" int ds41_g12_pack(const uint16_t* src, unsigned* data, unsigned* mask,
                              unsigned* bad, int n, cudaStream_t st) {
  if (n<=0 || n>1024 || n%8) return int(cudaErrorInvalidValue);
  ds41_g12::pack<<<n,32,0,st>>>(src,data,mask);
  ds41_g12::verify<<<n,32,0,st>>>({src,data,mask},bad);
  return int(cudaGetLastError());
}
extern "C" int ds41_g12_gemv(const __nv_bfloat16* x, const uint16_t* src,
    const unsigned* data, const unsigned* mask, float* y, int m, int n, cudaStream_t st) {
  if (m<=0 || m>64 || n<=0 || n>1024 || n%8) return int(cudaErrorInvalidValue);
  const ds41_g12::View w{src,data,mask};
  // One warp per block gives enough independent work even on narrow
  // indexers. Large tiles amortize unpacking once M or N fills the SMs.
  auto launch = [&](auto rows, auto warps) -> int {
    constexpr int M = decltype(rows)::value, W = decltype(warps)::value;
    return int(pdl_launch(ds41_g12::fast<M,W>,dim3(n/W,(m+M-1)/M),dim3(W*32),0,st,x,w,y,m,n));
  };
  constexpr std::integral_constant<int,1> one;
  constexpr std::integral_constant<int,2> two;
  constexpr std::integral_constant<int,4> four;
  constexpr std::integral_constant<int,8> eight;
  if (m==1) return launch(one,one);
  if (n<=128) return m<=8 ? launch(two,one) : launch(four,one);
  if (m==2) return launch(two,one);
  if (m<=4) return launch(four,one);
  if (n>=1024 && m>=7) return launch(eight,two);
  if (m<=6 && n<1024) return launch(two,one);
  if (m<=12) return launch(four,one);
  return launch(eight,two);
}
