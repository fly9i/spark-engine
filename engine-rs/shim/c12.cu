// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Proposal 2 (GLM53_C12=1): entry points of the lossless 12-bit weight format (c12.cuh).
#include "c12.cuh"
#include "gumbel.cuh"
#include "q8.cuh"
#include <cuda_fp8.h>
#include "ds41_head6.cuh"
#include "ds41_head5.cuh"
#include "ds41_head4.cuh"

extern "C" int glm53_c12_stats_cuda(const void* w,int n,int k,void* eb,int* cnt,cudaStream_t s){
  if(n<1||k<1)return int(cudaErrorInvalidValue);
  c12_stats<<<n,256,0,s>>>((const uint16_t*)w,k,(uint8_t*)eb,cnt);return int(cudaGetLastError());
}
extern "C" int glm53_c12_pack_cuda(const void* w,int n,int k,const void* eb,const int* ptr,void* m8,void* e4,int* col,void* val,cudaStream_t s){
  if(n%16||k%128)return int(cudaErrorInvalidValue);
  const long long th=(long long)n*(k/32)*4;
  c12_pack<<<(unsigned)((th+255)/256),256,0,s>>>((const uint16_t*)w,n,k,(const uint8_t*)eb,(uint8_t*)m8,(uint8_t*)e4);
  c12_escapes<<<(n+7)/8,256,0,s>>>((const uint16_t*)w,n,k,(const uint8_t*)eb,ptr,col,(uint16_t*)val);
  return int(cudaGetLastError());
}
// Load-time proof (always on): decode every weight with the GEMM's own c12_dec8 and compare with the Half RN of the
// BF16 source value (the operand the Half path feeds its MMA). One thread per 8 consecutive k of one row; mismatches
// are counted into *bad.
__global__ void c12_verify(const uint16_t* __restrict__ W,const C12View w,unsigned long long* bad){
  const long long t=(long long)blockIdx.x*blockDim.x+threadIdx.x;const int per_row=w.k/8;
  if(t>=(long long)w.n*per_row)return;
  const int row=(int)(t/per_row),kbase=(int)(t%per_row)*8,chunk=kbase>>5,lt=(kbase>>3)&3;
  const uint2 mm=*reinterpret_cast<const uint2*>(w.m8+(((size_t)row*(w.k>>6)+(chunk>>1))*4+lt)*16+(chunk&1)*8);
  const uint32_t e=*reinterpret_cast<const uint32_t*>(w.e4+(((size_t)row*(w.k>>7)+(chunk>>2))*4+lt)*16+(chunk&3)*4);
  const uint4 d=c12_dec8(mm.x,mm.y,e,w.eb[row],w,row,kbase);
  const uint32_t got[4]={d.x,d.y,d.z,d.w};unsigned n=0;
  for(int i=0;i<8;i++){
    const float v=__uint_as_float((uint32_t)W[(size_t)row*w.k+kbase+i]<<16);
    const unsigned short want=__half_as_ushort(__float2half_rn(v));
    const unsigned short have=(unsigned short)(got[i>>1]>>(16*(i&1)));
    n+=want!=have;
  }
  if(n)atomicAdd(bad,(unsigned long long)n);
}
extern "C" int glm53_c12_verify_cuda(const void* w,const void* m8,const void* e4,const void* eb,const int* ptr,const int* col,const void* val,
                                     int n,int k,unsigned long long* bad,cudaStream_t s){
  const C12View v{(const uint8_t*)m8,(const uint8_t*)e4,(const uint8_t*)eb,ptr,col,(const uint16_t*)val,n,k};
  const long long th=(long long)n*(k/8);
  c12_verify<<<(unsigned)((th+255)/256),256,0,s>>>((const uint16_t*)w,v,bad);
  return int(cudaGetLastError());
}
// GLM53_Q8=1 (q8.cuh): near-lossless int8 dense decode format.
extern "C" int glm53_q8_encode_cuda(const void* w,int n,int k,int mse,float* s,void* q,double* err,cudaStream_t st){
  if(n%16||k%128)return int(cudaErrorInvalidValue);
  const long long groups=(long long)n*(k/128);
  q8_scales<<<(unsigned)((groups*32+255)/256),256,0,st>>>((const uint16_t*)w,n,k,mse,s);
  const long long th=(long long)n*(k/32)*4;
  q8_pack<<<(unsigned)((th+255)/256),256,0,st>>>((const uint16_t*)w,n,k,s,(uint8_t*)q,err);
  return int(cudaGetLastError());
}
extern "C" int glm53_q8_gemm_cuda(const float* x,const void* q,const float* s,int n,int k,void* y,int m,int out,int ks,cudaStream_t st){
  const Q8View w{(const uint8_t*)q,s,n,k};
  return skinny_q8_launch(x,w,y,m,out,ks,st);
}
// ---- FP32-arithmetic warp-per-row GEMV on the C12 coding (first user: DS41's BF16 weights, ds41.cu bf16_gemv).
// The decoded weight is the exact BF16 value widened to FP32 (no Half rounding). Each output row is one warp; lane l
// takes k = i*256 + l*8 .. +7 for i = 0, 1, ... in order, FMAs x * w into one FP32 accumulator per input row and the
// warp sums with shfl_down 16..1: the same operands, FMA sequence and reduction as ds41.cu bf16_gemv, hence bitwise
// equal to it (and, like it, each row's value does not depend on m). The GLM m8 / e4 layout puts those 8 weights of a
// lane in 8 contiguous m8 bytes and one e4 word (warp reads 256 + 128 contiguous bytes per i). Needs k % 256 == 0.
__device__ __forceinline__ void c12_dec8_f32(uint2 mm,uint32_t e,uint32_t eb,const C12View& w,int row,int kbase,float f[8]){
#pragma unroll
  for(int i=0;i<8;i++){
    const uint32_t m=((i<4?mm.x:mm.y)>>(8*(i&3)))&0xffu, idx=(e>>(4*i))&0xfu;
    f[i]=__uint_as_float(((m&0x80u)<<24)|((eb-idx)<<23)|((m&0x7fu)<<16));
  }
  if(__builtin_expect((e&(e>>1)&(e>>2)&(e>>3)&0x11111111u)!=0,0)){
#pragma unroll
    for(int i=0;i<8;i++) if(((e>>(4*i))&0xfu)==15u) f[i]=c12_escape(w,row,kbase+i);
  }
}
template<int M,int U>
__global__ void __launch_bounds__(256) c12_gemv_f32(const __nv_bfloat16* __restrict__ x,const C12View w,float* __restrict__ y,int m){
  pdl_trigger();
  const int lane=threadIdx.x&31,row=blockIdx.x*(blockDim.x>>5)+(threadIdx.x>>5);
  if(row>=w.n)return;
  const int K=w.k,t=lane&3,iters=K>>8;
  const uint8_t* mr=w.m8+(size_t)row*K;const uint8_t* er=w.e4+(size_t)row*(K>>1);
  const uint32_t eb=w.eb[row];
  float acc[M];
#pragma unroll
  for(int r=0;r<M;++r)acc[r]=0.f;
  // the weights (and the escape tables) do not depend on earlier kernels: the first U steps load before the PDL wait
  bool waited=false;
  for(int i0=0;i0<iters;i0+=U){
    // U steps' weights in flight; consumed in step order (the FMA sequence does not depend on U)
    uint2 mm[U];uint32_t ee[U];
#pragma unroll
    for(int v=0;v<U;v++){
      const int c=(i0+v)*256+lane*8;
      if(i0+v<iters){mm[v]=__ldg(reinterpret_cast<const uint2*>(mr+((c>>6)*4+t)*16+((c>>5)&1)*8));
                     ee[v]=__ldg(reinterpret_cast<const uint32_t*>(er+((c>>7)*4+t)*16+((c>>5)&3)*4));}
    }
    if(!waited){pdl_wait();waited=true;}
#pragma unroll
    for(int v=0;v<U;v++){
      if(i0+v>=iters)break;
      const int c=(i0+v)*256+lane*8;
      float wv[8];c12_dec8_f32(mm[v],ee[v],eb,w,row,c,wv);
#pragma unroll
      for(int r=0;r<M;++r){
        if(r<m){
          const uint4 xp=*reinterpret_cast<const uint4*>(x+(long long)r*K+c);
          const __nv_bfloat162* xb=reinterpret_cast<const __nv_bfloat162*>(&xp);
#pragma unroll
          for(int j=0;j<4;++j){const float2 f=__bfloat1622float2(xb[j]);acc[r]=__fmaf_rn(f.x,wv[2*j],acc[r]);acc[r]=__fmaf_rn(f.y,wv[2*j+1],acc[r]);}
        }
      }
    }
  }
#pragma unroll
  for(int r=0;r<M;++r){
    float v=acc[r];
    for(int o=16;o;o>>=1)v+=__shfl_down_sync(0xffffffffu,v,o);
    if(lane==0&&r<m)y[(long long)r*w.n+row]=v;
  }
}
// Fast K-split=4 C12 GEMV for narrow small-N routers (n <= 1024, k == 5120, m <= 8):
// 2 rows per 256-thread CTA (4 warps/row, 5 steps/warp), 4x grid (192 CTAs for n=384), __ldcs streaming weights,
// deterministic warp-order FP32 sum in shared memory (zero atomicAdd, mathematically lossless).
template<int M>
__global__ void __launch_bounds__(256) c12_gemv_f32_ks4(const __nv_bfloat16* __restrict__ x,const C12View w,float* __restrict__ y,int m){
  pdl_trigger();
  const int lane=threadIdx.x&31, wid=threadIdx.x>>5, rh=wid>>2, ks=wid&3;
  const int row=blockIdx.x*2+rh;
  if(row>=w.n)return;
  const int K=w.k, t=lane&3;
  const int s_lo=ks*5;
  const uint8_t* mr=w.m8+(size_t)row*K; const uint8_t* er=w.e4+(size_t)row*(K>>1);
  const uint32_t eb=w.eb[row];
  uint2 mm[5]; uint32_t ee[5];
#pragma unroll
  for(int v=0;v<5;++v){
    const int c=(s_lo+v)*256+lane*8;
    mm[v]=__ldcs(reinterpret_cast<const uint2*>(mr+((c>>6)*4+t)*16+((c>>5)&1)*8));
    ee[v]=__ldcs(reinterpret_cast<const uint32_t*>(er+((c>>7)*4+t)*16+((c>>5)&3)*4));
  }
  pdl_wait();
  float acc[M];
#pragma unroll
  for(int r=0;r<M;++r) acc[r]=0.f;
#pragma unroll
  for(int v=0;v<5;++v){
    const int c=(s_lo+v)*256+lane*8;
    float wv[8]; c12_dec8_f32(mm[v],ee[v],eb,w,row,c,wv);
#pragma unroll
    for(int r=0;r<M;++r){
      if(r<m){
        const uint4 xp=*reinterpret_cast<const uint4*>(x+(long long)r*K+c);
        const __nv_bfloat162* xb=reinterpret_cast<const __nv_bfloat162*>(&xp);
#pragma unroll
        for(int j=0;j<4;++j){const float2 f=__bfloat1622float2(xb[j]);acc[r]=__fmaf_rn(f.x,wv[2*j],acc[r]);acc[r]=__fmaf_rn(f.y,wv[2*j+1],acc[r]);}
      }
    }
  }
  __shared__ float red[2][4][M];
#pragma unroll
  for(int r=0;r<M;++r){
    float v=acc[r];
    for(int o=16;o;o>>=1) v+=__shfl_down_sync(0xffffffffu,v,o);
    if(lane==0) red[rh][ks][r]=v;
  }
  __syncthreads();
  if(ks==0 && lane==0){
#pragma unroll
    for(int r=0;r<M;++r){
      if(r<m) y[(long long)r*w.n+row]=red[rh][0][r]+red[rh][1][r]+red[rh][2][r]+red[rh][3][r];
    }
  }
}
extern "C" int glm53_c12_gemv_f32_cuda(const void* x,const void* m8,const void* e4,const void* eb,const int* ptr,const int* col,const void* val,
                                       float* y,int m,int n,int k,int pdl,cudaStream_t st){
  if(m<1||m>32||k%256!=0||n%16!=0)return int(cudaErrorInvalidValue);
  const C12View w{(const uint8_t*)m8,(const uint8_t*)e4,(const uint8_t*)eb,ptr,col,(const uint16_t*)val,n,k};
  const __nv_bfloat16* xx=(const __nv_bfloat16*)x;const dim3 g((n+7)/8),b(256);const bool p=pdl!=0;
  // 17..32 rows (DS41_GEMV32 verify rounds; DS41 is the only caller of this entry with m > 16): one read of the weight,
  // each row's FMA sequence and reduction its own (bitwise the <= 16-row calls). The M <= 16 instantiations are unchanged.
  if(m>16){
    if(n<=(std::getenv("DS41_C12_DEEP_ROWS")?std::atoi(std::getenv("DS41_C12_DEEP_ROWS")):4096)&&k==5120)pdl_launch_if(p,c12_gemv_f32<32,10>,g,b,0,st,xx,w,y,m);
    else pdl_launch_if(p,c12_gemv_f32<32,4>,g,b,0,st,xx,w,y,m);
    return int(cudaGetLastError());
  }
  // 9..16 rows (multi-sequence verify): one read of the weight for all of them; each row's FMA sequence and reduction
  // are M's and m's own (bitwise the 8-row calls)
  if(m>8){
    if(n<=(std::getenv("DS41_C12_DEEP_ROWS")?std::atoi(std::getenv("DS41_C12_DEEP_ROWS")):4096)&&k==5120)pdl_launch_if(p,c12_gemv_f32<16,10>,g,b,0,st,xx,w,y,m);
    else pdl_launch_if(p,c12_gemv_f32<16,4>,g,b,0,st,xx,w,y,m);
    return int(cudaGetLastError());
  }
  // few rows (routers [384 or 128, 5120]): one warp per row leaves too few loads in flight (3.9 MB in 33 us), so
  // every lane loads all 20 of its steps up front (U = 20; the FMA sequence is the same)
  static const int deep_rows=std::getenv("DS41_C12_DEEP_ROWS")?std::atoi(std::getenv("DS41_C12_DEEP_ROWS")):4096;
  static const bool c12_ks=std::getenv("DS41_C12_KS")&&std::getenv("DS41_C12_KS")[0]=='1';
  if(c12_ks&&n<=1024&&k==5120){
    const dim3 gk((n+1)/2);
    switch(m){case 1:pdl_launch_if(p,c12_gemv_f32_ks4<1>,gk,b,0,st,xx,w,y,m);break;case 2:pdl_launch_if(p,c12_gemv_f32_ks4<2>,gk,b,0,st,xx,w,y,m);break;
      case 3:case 4:pdl_launch_if(p,c12_gemv_f32_ks4<4>,gk,b,0,st,xx,w,y,m);break;default:pdl_launch_if(p,c12_gemv_f32_ks4<8>,gk,b,0,st,xx,w,y,m);}
    return int(cudaGetLastError());
  }
  if(n<=deep_rows&&k==5120){
    switch(m){case 1:pdl_launch_if(p,c12_gemv_f32<1,20>,g,b,0,st,xx,w,y,m);break;case 2:pdl_launch_if(p,c12_gemv_f32<2,20>,g,b,0,st,xx,w,y,m);break;
      case 3:case 4:pdl_launch_if(p,c12_gemv_f32<4,20>,g,b,0,st,xx,w,y,m);break;default:pdl_launch_if(p,c12_gemv_f32<8,20>,g,b,0,st,xx,w,y,m);}
    return int(cudaGetLastError());
  }
  switch(m){case 1:pdl_launch_if(p,c12_gemv_f32<1,4>,g,b,0,st,xx,w,y,m);break;case 2:pdl_launch_if(p,c12_gemv_f32<2,4>,g,b,0,st,xx,w,y,m);break;
    case 3:case 4:pdl_launch_if(p,c12_gemv_f32<4,4>,g,b,0,st,xx,w,y,m);break;default:pdl_launch_if(p,c12_gemv_f32<8,4>,g,b,0,st,xx,w,y,m);}
  return int(cudaGetLastError());
}
// Load-time proof for the FP32 users: every decoded weight equals its BF16 source bits exactly (mismatches -> *bad).
__global__ void c12_verify_exact(const uint16_t* __restrict__ W,const C12View w,unsigned long long* bad){
  const long long t=(long long)blockIdx.x*blockDim.x+threadIdx.x;const int per_row=w.k/8;
  if(t>=(long long)w.n*per_row)return;
  const int row=(int)(t/per_row),kbase=(int)(t%per_row)*8,chunk=kbase>>5,lt=(kbase>>3)&3;
  const uint2 mm=*reinterpret_cast<const uint2*>(w.m8+(((size_t)row*(w.k>>6)+(chunk>>1))*4+lt)*16+(chunk&1)*8);
  const uint32_t e=*reinterpret_cast<const uint32_t*>(w.e4+(((size_t)row*(w.k>>7)+(chunk>>2))*4+lt)*16+(chunk&3)*4);
  float f[8];c12_dec8_f32(mm,e,w.eb[row],w,row,kbase,f);unsigned n=0;
  for(int i=0;i<8;i++) n+=__float_as_uint(f[i])!=((uint32_t)W[(size_t)row*w.k+kbase+i]<<16);
  if(n)atomicAdd(bad,(unsigned long long)n);
}
extern "C" int glm53_c12_verify_exact_cuda(const void* src,const void* m8,const void* e4,const void* eb,const int* ptr,const int* col,const void* val,
                                           int n,int k,unsigned long long* bad,cudaStream_t st){
  const C12View v{(const uint8_t*)m8,(const uint8_t*)e4,(const uint8_t*)eb,ptr,col,(const uint16_t*)val,n,k};
  const long long th=(long long)n*(k/8);
  c12_verify_exact<<<(unsigned)((th+255)/256),256,0,st>>>((const uint16_t*)src,v,bad);
  return int(cudaGetLastError());
}

// ---- Fused Markov head C12 GEMV (K = 256) + head logits add + Gumbel top-1 argmax (DS41_MARKOV_FUSED, L0).
// Exact same c12_dec8_f32 weights, FMA order and warp reduction as c12_gemv_f32, same FP32 logits + bias addition, and
// same Gumbel estimate/exact pruning and tie-break as gumbel_argmax_part + gumbel_argmax_packet: bitwise identical
// without materializing bias [m, n] or lg [m, n] in global memory.
template<int M>
__global__ void __launch_bounds__(256) c12_markov_argmax_part(
    const __nv_bfloat16* __restrict__ x,const C12View w,const float* __restrict__ logits,int blk,int step_j,
    long long col_offset,const float* __restrict__ temps,const unsigned long long* __restrict__ keys,
    int m,float* __restrict__ part_v,int* __restrict__ part_i){
  pdl_trigger();
  constexpr int WARPS=8;
  const int tid=threadIdx.x,lane=tid&31,warp=tid>>5,t=lane&3,c=lane*8;
  const int stride=gridDim.x*WARPS;
  const int row0=blockIdx.x*WARPS+warp;
  const size_t m_off=((c>>6)*4+t)*16+((c>>5)&1)*8;
  const size_t e_off=((c>>7)*4+t)*16+((c>>5)&3)*4;
  // Prefetch the first row's C12 weights before PDL wait (weights do not depend on earlier kernels).
  uint2 mm_cur{};uint32_t ee_cur=0;uint32_t eb_cur=0;
  if(row0<w.n){
    mm_cur=__ldg(reinterpret_cast<const uint2*>(w.m8+(size_t)row0*256+m_off));
    ee_cur=__ldg(reinterpret_cast<const uint32_t*>(w.e4+(size_t)row0*128+e_off));
    eb_cur=__ldg(w.eb+row0);
  }
  pdl_wait();
  __shared__ __nv_bfloat16 sx[M][256];
  for(int i=tid;i<m*32;i+=256){
    const int r=i>>5,col=(i&31)*8;
    *reinterpret_cast<uint4*>(&sx[r][col])=*reinterpret_cast<const uint4*>(x+(long long)r*256+col);
  }
  __syncthreads();
  float tm[M];unsigned long long ky[M];
  float bv[M];int bi[M];
#pragma unroll
  for(int r=0;r<M;++r){
    tm[r]=r<m?temps[r]:0.f;
    ky[r]=r<m?keys[r]:0ULL;
    bv[r]=-INFINITY;bi[r]=0x7fffffff;
  }
  float xf[M<=4?M:1][8];
  if constexpr(M<=4){
#pragma unroll
    for(int r=0;r<M;++r){
      if(r<m){
        const uint4 xp=*reinterpret_cast<const uint4*>(&sx[r][c]);
        const __nv_bfloat162* xb=reinterpret_cast<const __nv_bfloat162*>(&xp);
#pragma unroll
        for(int j=0;j<4;++j){const float2 f=__bfloat1622float2(xb[j]);xf[r][2*j]=f.x;xf[r][2*j+1]=f.y;}
      }
    }
  }
  for(int row=row0;row<w.n;row+=stride){
    const int next_row=row+stride;
    uint2 mm_nxt{};uint32_t ee_nxt=0;uint32_t eb_nxt=0;
    if(next_row<w.n){
      mm_nxt=__ldg(reinterpret_cast<const uint2*>(w.m8+(size_t)next_row*256+m_off));
      ee_nxt=__ldg(reinterpret_cast<const uint32_t*>(w.e4+(size_t)next_row*128+e_off));
      eb_nxt=__ldg(w.eb+next_row);
    }
    float wv[8];c12_dec8_f32(mm_cur,ee_cur,eb_cur,w,row,c,wv);
#pragma unroll
    for(int r=0;r<M;++r){
      if(r<m){
        float acc=0.f;
        if constexpr(M<=4){
#pragma unroll
          for(int j=0;j<4;++j){acc=__fmaf_rn(xf[r][2*j],wv[2*j],acc);acc=__fmaf_rn(xf[r][2*j+1],wv[2*j+1],acc);}
        }else{
          const uint4 xp=*reinterpret_cast<const uint4*>(&sx[r][c]);
          const __nv_bfloat162* xb=reinterpret_cast<const __nv_bfloat162*>(&xp);
#pragma unroll
          for(int j=0;j<4;++j){const float2 f=__bfloat1622float2(xb[j]);acc=__fmaf_rn(f.x,wv[2*j],acc);acc=__fmaf_rn(f.y,wv[2*j+1],acc);}
        }
        for(int o=16;o;o>>=1)acc+=__shfl_down_sync(0xffffffffu,acc,o);
        if(lane==0){
          const float l=logits[((long long)r*blk+step_j)*w.n+row]+acc;
          const float tr=tm[r];
          if(!(tr>0.f)){
            if(bi[r]==0x7fffffff||gumbel_better(l,row,bv[r],bi[r])){bv[r]=l;bi[r]=row;}
          }else{
            const long long gid=(long long)row+col_offset;
            const float s=l+gumbel_estimate(ky[r],gid,tr);
            const float eps=gumbel_radius(tr,s);
            if(bi[r]==0x7fffffff||!isfinite(s)||(bv[r]==bv[r]&&s+eps>=bv[r])){
              const float v=l+gumbel_exact(ky[r],gid,tr);
              if(bi[r]==0x7fffffff||gumbel_better(v,row,bv[r],bi[r])){bv[r]=v;bi[r]=row;}
            }
          }
        }
      }
    }
    mm_cur=mm_nxt;ee_cur=ee_nxt;eb_cur=eb_nxt;
  }
  __shared__ float sv[M][WARPS];__shared__ int si[M][WARPS];
  if(lane==0){
#pragma unroll
    for(int r=0;r<M;++r){sv[r][warp]=bv[r];si[r][warp]=bi[r];}
  }
  __syncthreads();
  if(tid<m){
    const int r=tid;
    float rv=-INFINITY;int ri=0x7fffffff;
#pragma unroll
    for(int w0=0;w0<WARPS;++w0){
      const int ci=si[r][w0];
      if(ci!=0x7fffffff&&(ri==0x7fffffff||gumbel_better(sv[r][w0],ci,rv,ri))){rv=sv[r][w0];ri=ci;}
    }
    part_v[r*gridDim.x+blockIdx.x]=rv;part_i[r*gridDim.x+blockIdx.x]=ri;
  }
}
__global__ void c12_markov_argmax_fin(const float* __restrict__ part_v,const int* __restrict__ part_i,int nb,int rows,
                                      int world,int rank,long long start,float* __restrict__ packet){
  const int tid=threadIdx.x,warp=tid>>5,lane=tid&31;
  for(int j=tid;j<world*rows*2;j+=blockDim.x)packet[j]=0.f;
  __syncthreads();
  if(warp<rows){
    float bv=-INFINITY;int bi=0x7fffffff;
    for(int b=lane;b<nb;b+=32){
      const int ci=part_i[warp*nb+b];
      if(ci!=0x7fffffff&&(bi==0x7fffffff||gumbel_better(part_v[warp*nb+b],ci,bv,bi))){bv=part_v[warp*nb+b];bi=ci;}
    }
    for(int o=16;o;o>>=1){
      const float ov=__shfl_xor_sync(0xffffffffu,bv,o);const int oi=__shfl_xor_sync(0xffffffffu,bi,o);
      if(oi!=0x7fffffff&&(bi==0x7fffffff||gumbel_better(ov,oi,bv,bi))){bv=ov;bi=oi;}
    }
    if(lane==0){packet[((long long)rank*rows+warp)*2]=bv;packet[((long long)rank*rows+warp)*2+1]=(float)(bi+start);}
  }
}
extern "C" int glm53_c12_markov_argmax_cuda(
    const void* x,const void* m8,const void* e4,const void* eb,const int* ptr,const int* col,const void* val,
    const float* logits,int blk,int step_j,int m,int n,int k,long long start,
    const float* temps,const unsigned long long* keys,float* part_v,int* part_i,float* packet,
    int world,int rank,int nb,int pdl,cudaStream_t st){
  if(m<1||m>8||k!=256||n<1||n%16!=0||blk<1||step_j<0||step_j>=blk||world<1||rank<0||rank>=world||nb<1)return int(cudaErrorInvalidValue);
  const C12View w{(const uint8_t*)m8,(const uint8_t*)e4,(const uint8_t*)eb,ptr,col,(const uint16_t*)val,n,k};
  const __nv_bfloat16* xx=(const __nv_bfloat16*)x;
  const dim3 g((unsigned)nb),b(256);const bool p=pdl!=0;
  switch(m){
    case 1:pdl_launch_if(p,c12_markov_argmax_part<1>,g,b,0,st,xx,w,logits,blk,step_j,start,temps,keys,m,part_v,part_i);break;
    case 2:pdl_launch_if(p,c12_markov_argmax_part<2>,g,b,0,st,xx,w,logits,blk,step_j,start,temps,keys,m,part_v,part_i);break;
    case 3:case 4:pdl_launch_if(p,c12_markov_argmax_part<4>,g,b,0,st,xx,w,logits,blk,step_j,start,temps,keys,m,part_v,part_i);break;
    default:pdl_launch_if(p,c12_markov_argmax_part<8>,g,b,0,st,xx,w,logits,blk,step_j,start,temps,keys,m,part_v,part_i);break;
  }
  c12_markov_argmax_fin<<<1,256,0,st>>>(part_v,part_i,nb,m,world,rank,start,packet);
  return int(cudaGetLastError());
}

// ---- Top-2 Markov argmax + branch continuation in one pass (DS41_SPEC_TREE, L0).
// Supports b_mod <= m (e.g. m = 2*b: rows 0..b-1 primary chain, rows b..2b-1 alt0 continuation sharing the same
// logits/temps/keys of sequence r % b_mod). Returns packet2 [world, m, 4] = (v1, id1, v2, id2); top-1 is bitwise
// identical to c12_markov_argmax_part.
__device__ __forceinline__ void top2_push(float v,int i,float& v1,int& i1,float& v2,int& i2){
  if(i==0x7fffffff)return;
  if(i1==0x7fffffff||gumbel_better(v,i,v1,i1)){v2=v1;i2=i1;v1=v;i1=i;}
  else if(i2==0x7fffffff||gumbel_better(v,i,v2,i2)){v2=v;i2=i;}
}
template<int M>
__global__ void __launch_bounds__(256) c12_markov_top2_part(
    const __nv_bfloat16* __restrict__ x,const C12View w,const float* __restrict__ logits,int blk,int step_j,
    int b_mod,long long col_offset,const float* __restrict__ temps,const unsigned long long* __restrict__ keys,
    int m,float* __restrict__ pv1,int* __restrict__ pi1,float* __restrict__ pv2,int* __restrict__ pi2){
  pdl_trigger();
  constexpr int WARPS=8;
  const int tid=threadIdx.x,lane=tid&31,warp=tid>>5,t=lane&3,c=lane*8;
  const int stride=gridDim.x*WARPS;
  const int row0=blockIdx.x*WARPS+warp;
  const size_t m_off=((c>>6)*4+t)*16+((c>>5)&1)*8;
  const size_t e_off=((c>>7)*4+t)*16+((c>>5)&3)*4;
  uint2 mm_cur{};uint32_t ee_cur=0;uint32_t eb_cur=0;
  if(row0<w.n){
    mm_cur=__ldg(reinterpret_cast<const uint2*>(w.m8+(size_t)row0*256+m_off));
    ee_cur=__ldg(reinterpret_cast<const uint32_t*>(w.e4+(size_t)row0*128+e_off));
    eb_cur=__ldg(w.eb+row0);
  }
  pdl_wait();
  __shared__ __nv_bfloat16 sx[M][256];
  for(int i=tid;i<m*32;i+=256){
    const int r=i>>5,col=(i&31)*8;
    *reinterpret_cast<uint4*>(&sx[r][col])=*reinterpret_cast<const uint4*>(x+(long long)r*256+col);
  }
  __syncthreads();
  float tm[M];unsigned long long ky[M];
  float bv1[M],bv2[M];int bi1[M],bi2[M];int rseq[M];
#pragma unroll
  for(int r=0;r<M;++r){
    const int rb=r<m?(r%b_mod):0;
    rseq[r]=rb;
    tm[r]=r<m?temps[rb]:0.f;
    ky[r]=r<m?keys[rb]:0ULL;
    bv1[r]=-INFINITY;bi1[r]=0x7fffffff;bv2[r]=-INFINITY;bi2[r]=0x7fffffff;
  }
  float xf[M<=4?M:1][8];
  if constexpr(M<=4){
#pragma unroll
    for(int r=0;r<M;++r){
      if(r<m){
        const uint4 xp=*reinterpret_cast<const uint4*>(&sx[r][c]);
        const __nv_bfloat162* xb=reinterpret_cast<const __nv_bfloat162*>(&xp);
#pragma unroll
        for(int j=0;j<4;++j){const float2 f=__bfloat1622float2(xb[j]);xf[r][2*j]=f.x;xf[r][2*j+1]=f.y;}
      }
    }
  }
  for(int row=row0;row<w.n;row+=stride){
    const int next_row=row+stride;
    uint2 mm_nxt{};uint32_t ee_nxt=0;uint32_t eb_nxt=0;
    if(next_row<w.n){
      mm_nxt=__ldg(reinterpret_cast<const uint2*>(w.m8+(size_t)next_row*256+m_off));
      ee_nxt=__ldg(reinterpret_cast<const uint32_t*>(w.e4+(size_t)next_row*128+e_off));
      eb_nxt=__ldg(w.eb+next_row);
    }
    float wv[8];c12_dec8_f32(mm_cur,ee_cur,eb_cur,w,row,c,wv);
#pragma unroll
    for(int r=0;r<M;++r){
      if(r<m){
        float acc=0.f;
        if constexpr(M<=4){
#pragma unroll
          for(int j=0;j<4;++j){acc=__fmaf_rn(xf[r][2*j],wv[2*j],acc);acc=__fmaf_rn(xf[r][2*j+1],wv[2*j+1],acc);}
        }else{
          const uint4 xp=*reinterpret_cast<const uint4*>(&sx[r][c]);
          const __nv_bfloat162* xb=reinterpret_cast<const __nv_bfloat162*>(&xp);
#pragma unroll
          for(int j=0;j<4;++j){const float2 f=__bfloat1622float2(xb[j]);acc=__fmaf_rn(f.x,wv[2*j],acc);acc=__fmaf_rn(f.y,wv[2*j+1],acc);}
        }
        for(int o=16;o;o>>=1)acc+=__shfl_down_sync(0xffffffffu,acc,o);
        if(lane==0){
          const float l=logits[((long long)rseq[r]*blk+step_j)*w.n+row]+acc;
          const float tr=tm[r];
          if(!(tr>0.f)){
            top2_push(l,row,bv1[r],bi1[r],bv2[r],bi2[r]);
          }else{
            const long long gid=(long long)row+col_offset;
            const float s=l+gumbel_estimate(ky[r],gid,tr);
            const float eps=gumbel_radius(tr,s);
            // Prune only against bv2[r] so both top-1 and top-2 are exact.
            if(bi2[r]==0x7fffffff||!isfinite(s)||(bv2[r]==bv2[r]&&s+eps>=bv2[r])){
              const float v=l+gumbel_exact(ky[r],gid,tr);
              top2_push(v,row,bv1[r],bi1[r],bv2[r],bi2[r]);
            }
          }
        }
      }
    }
    mm_cur=mm_nxt;ee_cur=ee_nxt;eb_cur=eb_nxt;
  }
  __shared__ float sv1[M][WARPS],sv2[M][WARPS];__shared__ int si1[M][WARPS],si2[M][WARPS];
  if(lane==0){
#pragma unroll
    for(int r=0;r<M;++r){sv1[r][warp]=bv1[r];si1[r][warp]=bi1[r];sv2[r][warp]=bv2[r];si2[r][warp]=bi2[r];}
  }
  __syncthreads();
  if(tid<m){
    const int r=tid;
    float r1=-INFINITY,r2=-INFINITY;int j1=0x7fffffff,j2=0x7fffffff;
#pragma unroll
    for(int w0=0;w0<WARPS;++w0){
      top2_push(sv1[r][w0],si1[r][w0],r1,j1,r2,j2);
      top2_push(sv2[r][w0],si2[r][w0],r1,j1,r2,j2);
    }
    const int idx=r*gridDim.x+blockIdx.x;
    pv1[idx]=r1;pi1[idx]=j1;pv2[idx]=r2;pi2[idx]=j2;
  }
}
__global__ void c12_markov_top2_fin(const float* __restrict__ pv1,const int* __restrict__ pi1,
                                    const float* __restrict__ pv2,const int* __restrict__ pi2,
                                    int nb,int rows,int world,int rank,long long start,float* __restrict__ packet2){
  const int tid=threadIdx.x,warp=tid>>5,lane=tid&31;
  for(int j=tid;j<world*rows*4;j+=blockDim.x)packet2[j]=0.f;
  __syncthreads();
  if(warp<rows){
    float v1=-INFINITY,v2=-INFINITY;int i1=0x7fffffff,i2=0x7fffffff;
    for(int b=lane;b<nb;b+=32){
      const int idx=warp*nb+b;
      top2_push(pv1[idx],pi1[idx],v1,i1,v2,i2);
      top2_push(pv2[idx],pi2[idx],v1,i1,v2,i2);
    }
    for(int o=16;o;o>>=1){
      const float ov1=__shfl_xor_sync(0xffffffffu,v1,o),ov2=__shfl_xor_sync(0xffffffffu,v2,o);
      const int oi1=__shfl_xor_sync(0xffffffffu,i1,o),oi2=__shfl_xor_sync(0xffffffffu,i2,o);
      top2_push(ov1,oi1,v1,i1,v2,i2);
      top2_push(ov2,oi2,v1,i1,v2,i2);
    }
    if(lane==0){
      float* dst=packet2+((long long)rank*rows+warp)*4;
      dst[0]=v1;dst[1]=i1!=0x7fffffff?(float)(i1+start):-1.f;
      dst[2]=v2;dst[3]=i2!=0x7fffffff?(float)(i2+start):-1.f;
    }
  }
}
__global__ void choose_top2_kernel(const float* __restrict__ packet2,int world,int rows,
                                   long long* __restrict__ tok1,long long* __restrict__ tok2,float* __restrict__ margin){
  const int r=threadIdx.x;
  if(r>=rows)return;
  float v1=-INFINITY,v2=-INFINITY;int i1=0x7fffffff,i2=0x7fffffff;
  for(int k=0;k<world;++k){
    const float* p=packet2+((long long)k*rows+r)*4;
    const int id1=(int)p[1],id2=(int)p[3];
    if(id1>=0)top2_push(p[0],id1,v1,i1,v2,i2);
    if(id2>=0)top2_push(p[2],id2,v1,i1,v2,i2);
  }
  tok1[r]=i1!=0x7fffffff?(long long)i1:0LL;
  tok2[r]=i2!=0x7fffffff?(long long)i2:-1LL;
  margin[r]=(i1!=0x7fffffff&&i2!=0x7fffffff&&isfinite(v1)&&isfinite(v2))?(v1-v2):1e30f;
}
extern "C" int glm53_c12_markov_top2_cuda(
    const void* x,const void* m8,const void* e4,const void* eb,const int* ptr,const int* col,const void* val,
    const float* logits,int blk,int step_j,int b_mod,int m,int n,int k,long long start,
    const float* temps,const unsigned long long* keys,float* pv1,int* pi1,float* pv2,int* pi2,float* packet2,
    int world,int rank,int nb,int pdl,cudaStream_t st){
  if(m<1||m>8||b_mod<1||b_mod>m||k!=256||n<1||n%16!=0||blk<1||step_j<0||step_j>=blk||world<1||rank<0||rank>=world||nb<1)return int(cudaErrorInvalidValue);
  const C12View w{(const uint8_t*)m8,(const uint8_t*)e4,(const uint8_t*)eb,ptr,col,(const uint16_t*)val,n,k};
  const __nv_bfloat16* xx=(const __nv_bfloat16*)x;
  const dim3 g((unsigned)nb),b(256);const bool p=pdl!=0;
  switch(m){
    case 1:pdl_launch_if(p,c12_markov_top2_part<1>,g,b,0,st,xx,w,logits,blk,step_j,b_mod,start,temps,keys,m,pv1,pi1,pv2,pi2);break;
    case 2:pdl_launch_if(p,c12_markov_top2_part<2>,g,b,0,st,xx,w,logits,blk,step_j,b_mod,start,temps,keys,m,pv1,pi1,pv2,pi2);break;
    case 3:case 4:pdl_launch_if(p,c12_markov_top2_part<4>,g,b,0,st,xx,w,logits,blk,step_j,b_mod,start,temps,keys,m,pv1,pi1,pv2,pi2);break;
    default:pdl_launch_if(p,c12_markov_top2_part<8>,g,b,0,st,xx,w,logits,blk,step_j,b_mod,start,temps,keys,m,pv1,pi1,pv2,pi2);break;
  }
  c12_markov_top2_fin<<<1,256,0,st>>>(pv1,pi1,pv2,pi2,nb,m,world,rank,start,packet2);
  return int(cudaGetLastError());
}
extern "C" int glm53_choose_top2_cuda(const float* packet2,int world,int rows,long long* tok1,long long* tok2,float* margin,cudaStream_t st){
  if(rows<1||rows>64||world<1)return int(cudaErrorInvalidValue);
  choose_top2_kernel<<<1,64,0,st>>>(packet2,world,rows,tok1,tok2,margin);
  return int(cudaGetLastError());
}

// ---------- L2 MXFP4 Markov head (K = 256): 5.9 MB vs 16.6 MB C12 / 22.1 MB BF16 ----------
__device__ __forceinline__ uint32_t mfp4_e2m1_enc(float v){
  const uint32_t s=(v<0.f)?8u:0u;
  const float a=fabsf(v);
  uint32_t c;
  if(a<=0.25f)c=0u;
  else if(a<0.75f)c=1u;
  else if(a<=1.25f)c=2u;
  else if(a<1.75f)c=3u;
  else if(a<=2.5f)c=4u;
  else if(a<3.5f)c=5u;
  else if(a<=5.0f)c=6u;
  else c=7u;
  return s|c;
}
__device__ __forceinline__ float mfp4_e2m1_dec(uint32_t n){
  const uint32_t m=n&7u;
  const float a=(m<=4u)?((float)m*0.5f):((m==7u)?6.f:(float)(m-2u));
  return __uint_as_float(__float_as_uint(a)|((n&8u)<<28));
}
__global__ void __launch_bounds__(256) markov_fp4_quant_kernel(
    const __nv_bfloat16* __restrict__ w,uint8_t* __restrict__ wq,uint8_t* __restrict__ ws,int n){
  constexpr int WARPS=8;
  const int tid=threadIdx.x,lane=tid&31,warp=tid>>5;
  const int row=blockIdx.x*WARPS+warp;
  if(row>=n)return;
  const uint4 ld=*reinterpret_cast<const uint4*>(w+(size_t)row*256+lane*8);
  const __nv_bfloat162* xb=reinterpret_cast<const __nv_bfloat162*>(&ld);
  float v[8];float mx=0.f;
#pragma unroll
  for(int j=0;j<4;++j){
    const float2 f=__bfloat1622float2(xb[j]);
    v[2*j]=f.x;v[2*j+1]=f.y;
    mx=fmaxf(mx,fmaxf(fabsf(f.x),fabsf(f.y)));
  }
  mx=fmaxf(mx,__shfl_xor_sync(0xffffffffu,mx,1));
  mx=fmaxf(mx,__shfl_xor_sync(0xffffffffu,mx,2));
  uint8_t se=0;float inv=0.f;
  if(mx>0.f){
    const float ratio=mx*(1.f/6.f);
    const uint32_t u=__float_as_uint(ratio);
    int e=(int)((u>>23)&0xffu);
    if(u&0x7fffffu)e+=1;
    if(e<1)e=1;
    if(e>254)e=254;
    se=(uint8_t)e;
    inv=__uint_as_float((uint32_t)(254-e)<<23);
  }
  uint32_t pk=0u;
#pragma unroll
  for(int j=0;j<8;++j){
    pk|=mfp4_e2m1_enc(v[j]*inv)<<(j*4);
  }
  *reinterpret_cast<uint32_t*>(wq+(size_t)row*128+lane*4)=pk;
  if((lane&3)==0)ws[(size_t)row*8+(lane>>2)]=se;
}
template<int M>
__global__ void __launch_bounds__(256) markov_fp4_argmax_part(
    const __nv_bfloat16* __restrict__ x,const uint8_t* __restrict__ wq,const uint8_t* __restrict__ ws,
    int n,const float* __restrict__ logits,int blk,int step_j,long long col_offset,
    const float* __restrict__ temps,const unsigned long long* __restrict__ keys,
    int m,float* __restrict__ part_v,int* __restrict__ part_i){
  pdl_trigger();
  constexpr int WARPS=8;
  const int tid=threadIdx.x,lane=tid&31,warp=tid>>5,c=lane*8,sg=lane>>2;
  const int stride=gridDim.x*WARPS;
  const int row0=blockIdx.x*WARPS+warp;
  uint32_t q_cur=0u;uint8_t s_cur=0u;
  if(row0<n){
    q_cur=__ldg(reinterpret_cast<const uint32_t*>(wq+(size_t)row0*128+lane*4));
    s_cur=__ldg(ws+(size_t)row0*8+sg);
  }
  pdl_wait();
  __shared__ __nv_bfloat16 sx[M][256];
  for(int i=tid;i<m*32;i+=256){
    const int r=i>>5,col=(i&31)*8;
    *reinterpret_cast<uint4*>(&sx[r][col])=*reinterpret_cast<const uint4*>(x+(long long)r*256+col);
  }
  __syncthreads();
  float tm[M];unsigned long long ky[M];
  float bv[M];int bi[M];
#pragma unroll
  for(int r=0;r<M;++r){
    tm[r]=r<m?temps[r]:0.f;
    ky[r]=r<m?keys[r]:0ULL;
    bv[r]=-INFINITY;bi[r]=0x7fffffff;
  }
  float xf[M<=4?M:1][8];
  if constexpr(M<=4){
#pragma unroll
    for(int r=0;r<M;++r){
      if(r<m){
        const uint4 xp=*reinterpret_cast<const uint4*>(&sx[r][c]);
        const __nv_bfloat162* xb=reinterpret_cast<const __nv_bfloat162*>(&xp);
#pragma unroll
        for(int j=0;j<4;++j){const float2 f=__bfloat1622float2(xb[j]);xf[r][2*j]=f.x;xf[r][2*j+1]=f.y;}
      }
    }
  }
  for(int row=row0;row<n;row+=stride){
    const int next_row=row+stride;
    uint32_t q_nxt=0u;uint8_t s_nxt=0u;
    if(next_row<n){
      q_nxt=__ldg(reinterpret_cast<const uint32_t*>(wq+(size_t)next_row*128+lane*4));
      s_nxt=__ldg(ws+(size_t)next_row*8+sg);
    }
    const float sc=s_cur?__uint_as_float((uint32_t)s_cur<<23):0.f;
    float wv[8];
#pragma unroll
    for(int j=0;j<8;++j)wv[j]=mfp4_e2m1_dec((q_cur>>(j*4))&0xfu);
#pragma unroll
    for(int r=0;r<M;++r){
      if(r<m){
        float acc=0.f;
        if constexpr(M<=4){
#pragma unroll
          for(int j=0;j<4;++j){acc=__fmaf_rn(xf[r][2*j],wv[2*j],acc);acc=__fmaf_rn(xf[r][2*j+1],wv[2*j+1],acc);}
        }else{
          const uint4 xp=*reinterpret_cast<const uint4*>(&sx[r][c]);
          const __nv_bfloat162* xb=reinterpret_cast<const __nv_bfloat162*>(&xp);
#pragma unroll
          for(int j=0;j<4;++j){const float2 f=__bfloat1622float2(xb[j]);acc=__fmaf_rn(f.x,wv[2*j],acc);acc=__fmaf_rn(f.y,wv[2*j+1],acc);}
        }
        acc*=sc;
        for(int o=16;o;o>>=1)acc+=__shfl_down_sync(0xffffffffu,acc,o);
        if(lane==0){
          const float l=logits[((long long)r*blk+step_j)*n+row]+acc;
          const float tr=tm[r];
          if(!(tr>0.f)){
            if(bi[r]==0x7fffffff||gumbel_better(l,row,bv[r],bi[r])){bv[r]=l;bi[r]=row;}
          }else{
            const long long gid=(long long)row+col_offset;
            const float s=l+gumbel_estimate(ky[r],gid,tr);
            const float eps=gumbel_radius(tr,s);
            if(bi[r]==0x7fffffff||!isfinite(s)||(bv[r]==bv[r]&&s+eps>=bv[r])){
              const float v=l+gumbel_exact(ky[r],gid,tr);
              if(bi[r]==0x7fffffff||gumbel_better(v,row,bv[r],bi[r])){bv[r]=v;bi[r]=row;}
            }
          }
        }
      }
    }
    q_cur=q_nxt;s_cur=s_nxt;
  }
  __shared__ float sv[M][WARPS];__shared__ int si[M][WARPS];
  if(lane==0){
#pragma unroll
    for(int r=0;r<M;++r){sv[r][warp]=bv[r];si[r][warp]=bi[r];}
  }
  __syncthreads();
  if(tid<m){
    const int r=tid;
    float rv=-INFINITY;int ri=0x7fffffff;
#pragma unroll
    for(int w0=0;w0<WARPS;++w0){
      const int ci=si[r][w0];
      if(ci!=0x7fffffff&&(ri==0x7fffffff||gumbel_better(sv[r][w0],ci,rv,ri))){rv=sv[r][w0];ri=ci;}
    }
    part_v[r*gridDim.x+blockIdx.x]=rv;part_i[r*gridDim.x+blockIdx.x]=ri;
  }
}
template<int M>
__global__ void __launch_bounds__(256) markov_fp4_top2_part(
    const __nv_bfloat16* __restrict__ x,const uint8_t* __restrict__ wq,const uint8_t* __restrict__ ws,
    int n,const float* __restrict__ logits,int blk,int step_j,int b_mod,long long col_offset,
    const float* __restrict__ temps,const unsigned long long* __restrict__ keys,
    int m,float* __restrict__ pv1,int* __restrict__ pi1,float* __restrict__ pv2,int* __restrict__ pi2){
  pdl_trigger();
  constexpr int WARPS=8;
  const int tid=threadIdx.x,lane=tid&31,warp=tid>>5,c=lane*8,sg=lane>>2;
  const int stride=gridDim.x*WARPS;
  const int row0=blockIdx.x*WARPS+warp;
  uint32_t q_cur=0u;uint8_t s_cur=0u;
  if(row0<n){
    q_cur=__ldg(reinterpret_cast<const uint32_t*>(wq+(size_t)row0*128+lane*4));
    s_cur=__ldg(ws+(size_t)row0*8+sg);
  }
  pdl_wait();
  __shared__ __nv_bfloat16 sx[M][256];
  for(int i=tid;i<m*32;i+=256){
    const int r=i>>5,col=(i&31)*8;
    *reinterpret_cast<uint4*>(&sx[r][col])=*reinterpret_cast<const uint4*>(x+(long long)r*256+col);
  }
  __syncthreads();
  float tm[M];unsigned long long ky[M];
  float bv1[M],bv2[M];int bi1[M],bi2[M];int rseq[M];
#pragma unroll
  for(int r=0;r<M;++r){
    const int rb=r<m?(r%b_mod):0;
    rseq[r]=rb;
    tm[r]=r<m?temps[rb]:0.f;
    ky[r]=r<m?keys[rb]:0ULL;
    bv1[r]=-INFINITY;bi1[r]=0x7fffffff;bv2[r]=-INFINITY;bi2[r]=0x7fffffff;
  }
  float xf[M<=4?M:1][8];
  if constexpr(M<=4){
#pragma unroll
    for(int r=0;r<M;++r){
      if(r<m){
        const uint4 xp=*reinterpret_cast<const uint4*>(&sx[r][c]);
        const __nv_bfloat162* xb=reinterpret_cast<const __nv_bfloat162*>(&xp);
#pragma unroll
        for(int j=0;j<4;++j){const float2 f=__bfloat1622float2(xb[j]);xf[r][2*j]=f.x;xf[r][2*j+1]=f.y;}
      }
    }
  }
  for(int row=row0;row<n;row+=stride){
    const int next_row=row+stride;
    uint32_t q_nxt=0u;uint8_t s_nxt=0u;
    if(next_row<n){
      q_nxt=__ldg(reinterpret_cast<const uint32_t*>(wq+(size_t)next_row*128+lane*4));
      s_nxt=__ldg(ws+(size_t)next_row*8+sg);
    }
    const float sc=s_cur?__uint_as_float((uint32_t)s_cur<<23):0.f;
    float wv[8];
#pragma unroll
    for(int j=0;j<8;++j)wv[j]=mfp4_e2m1_dec((q_cur>>(j*4))&0xfu);
#pragma unroll
    for(int r=0;r<M;++r){
      if(r<m){
        float acc=0.f;
        if constexpr(M<=4){
#pragma unroll
          for(int j=0;j<4;++j){acc=__fmaf_rn(xf[r][2*j],wv[2*j],acc);acc=__fmaf_rn(xf[r][2*j+1],wv[2*j+1],acc);}
        }else{
          const uint4 xp=*reinterpret_cast<const uint4*>(&sx[r][c]);
          const __nv_bfloat162* xb=reinterpret_cast<const __nv_bfloat162*>(&xp);
#pragma unroll
          for(int j=0;j<4;++j){const float2 f=__bfloat1622float2(xb[j]);acc=__fmaf_rn(f.x,wv[2*j],acc);acc=__fmaf_rn(f.y,wv[2*j+1],acc);}
        }
        acc*=sc;
        for(int o=16;o;o>>=1)acc+=__shfl_down_sync(0xffffffffu,acc,o);
        if(lane==0){
          const float l=logits[((long long)rseq[r]*blk+step_j)*n+row]+acc;
          const float tr=tm[r];
          if(!(tr>0.f)){
            top2_push(l,row,bv1[r],bi1[r],bv2[r],bi2[r]);
          }else{
            const long long gid=(long long)row+col_offset;
            const float s=l+gumbel_estimate(ky[r],gid,tr);
            const float eps=gumbel_radius(tr,s);
            if(bi2[r]==0x7fffffff||!isfinite(s)||(bv2[r]==bv2[r]&&s+eps>=bv2[r])){
              const float v=l+gumbel_exact(ky[r],gid,tr);
              top2_push(v,row,bv1[r],bi1[r],bv2[r],bi2[r]);
            }
          }
        }
      }
    }
    q_cur=q_nxt;s_cur=s_nxt;
  }
  __shared__ float sv1[M][WARPS],sv2[M][WARPS];__shared__ int si1[M][WARPS],si2[M][WARPS];
  if(lane==0){
#pragma unroll
    for(int r=0;r<M;++r){sv1[r][warp]=bv1[r];si1[r][warp]=bi1[r];sv2[r][warp]=bv2[r];si2[r][warp]=bi2[r];}
  }
  __syncthreads();
  if(tid<m){
    const int r=tid;
    float r1=-INFINITY,r2=-INFINITY;int j1=0x7fffffff,j2=0x7fffffff;
#pragma unroll
    for(int w0=0;w0<WARPS;++w0){
      top2_push(sv1[r][w0],si1[r][w0],r1,j1,r2,j2);
      top2_push(sv2[r][w0],si2[r][w0],r1,j1,r2,j2);
    }
    const int idx=r*gridDim.x+blockIdx.x;
    pv1[idx]=r1;pi1[idx]=j1;pv2[idx]=r2;pi2[idx]=j2;
  }
}
extern "C" int glm53_markov_fp4_quant_cuda(const void* w,void* wq,void* ws,int n,cudaStream_t st){
  if(n<1||n%16!=0)return int(cudaErrorInvalidValue);
  markov_fp4_quant_kernel<<<(n+7)/8,256,0,st>>>((const __nv_bfloat16*)w,(uint8_t*)wq,(uint8_t*)ws,n);
  return int(cudaGetLastError());
}
extern "C" int glm53_markov_fp4_argmax_cuda(
    const void* x,const void* wq,const void* ws,const float* logits,int blk,int step_j,
    int m,int n,long long start,const float* temps,const unsigned long long* keys,
    float* part_v,int* part_i,float* packet,int world,int rank,int nb,int pdl,cudaStream_t st){
  if(m<1||m>8||n<1||n%16!=0||blk<1||step_j<0||step_j>=blk||world<1||rank<0||rank>=world||nb<1)return int(cudaErrorInvalidValue);
  const __nv_bfloat16* xx=(const __nv_bfloat16*)x;
  const uint8_t* q=(const uint8_t*)wq;const uint8_t* s=(const uint8_t*)ws;
  const dim3 g((unsigned)nb),b(256);const bool p=pdl!=0;
  switch(m){
    case 1:pdl_launch_if(p,markov_fp4_argmax_part<1>,g,b,0,st,xx,q,s,n,logits,blk,step_j,start,temps,keys,m,part_v,part_i);break;
    case 2:pdl_launch_if(p,markov_fp4_argmax_part<2>,g,b,0,st,xx,q,s,n,logits,blk,step_j,start,temps,keys,m,part_v,part_i);break;
    case 3:case 4:pdl_launch_if(p,markov_fp4_argmax_part<4>,g,b,0,st,xx,q,s,n,logits,blk,step_j,start,temps,keys,m,part_v,part_i);break;
    default:pdl_launch_if(p,markov_fp4_argmax_part<8>,g,b,0,st,xx,q,s,n,logits,blk,step_j,start,temps,keys,m,part_v,part_i);break;
  }
  c12_markov_argmax_fin<<<1,256,0,st>>>(part_v,part_i,nb,m,world,rank,start,packet);
  return int(cudaGetLastError());
}
extern "C" int glm53_markov_fp4_top2_cuda(
    const void* x,const void* wq,const void* ws,const float* logits,int blk,int step_j,int b_mod,
    int m,int n,long long start,const float* temps,const unsigned long long* keys,
    float* pv1,int* pi1,float* pv2,int* pi2,float* packet2,int world,int rank,int nb,int pdl,cudaStream_t st){
  if(m<1||m>8||b_mod<1||b_mod>m||n<1||n%16!=0||blk<1||step_j<0||step_j>=blk||world<1||rank<0||rank>=world||nb<1)return int(cudaErrorInvalidValue);
  const __nv_bfloat16* xx=(const __nv_bfloat16*)x;
  const uint8_t* q=(const uint8_t*)wq;const uint8_t* s=(const uint8_t*)ws;
  const dim3 g((unsigned)nb),b(256);const bool p=pdl!=0;
  switch(m){
    case 1:pdl_launch_if(p,markov_fp4_top2_part<1>,g,b,0,st,xx,q,s,n,logits,blk,step_j,b_mod,start,temps,keys,m,pv1,pi1,pv2,pi2);break;
    case 2:pdl_launch_if(p,markov_fp4_top2_part<2>,g,b,0,st,xx,q,s,n,logits,blk,step_j,b_mod,start,temps,keys,m,pv1,pi1,pv2,pi2);break;
    case 3:case 4:pdl_launch_if(p,markov_fp4_top2_part<4>,g,b,0,st,xx,q,s,n,logits,blk,step_j,b_mod,start,temps,keys,m,pv1,pi1,pv2,pi2);break;
    default:pdl_launch_if(p,markov_fp4_top2_part<8>,g,b,0,st,xx,q,s,n,logits,blk,step_j,b_mod,start,temps,keys,m,pv1,pi1,pv2,pi2);break;
  }
  c12_markov_top2_fin<<<1,256,0,st>>>(pv1,pi1,pv2,pi2,nb,m,world,rank,start,packet2);
  return int(cudaGetLastError());
}

__global__ void __launch_bounds__(256) markov_fp4_gemv_kernel(
    const __nv_bfloat16* __restrict__ x, const uint8_t* __restrict__ wq, const uint8_t* __restrict__ ws,
    float* __restrict__ out, int m, int n) {
  constexpr int WARPS = 8;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, c = lane * 8, sg = lane >> 2;
  const int row = blockIdx.x * WARPS + warp;
  const int r = blockIdx.y;
  __shared__ __nv_bfloat16 sx[256];
  if (tid < 32) {
    *reinterpret_cast<uint4*>(&sx[tid * 8]) = *reinterpret_cast<const uint4*>(x + (long long)r * 256 + tid * 8);
  }
  __syncthreads();
  if (row >= n) return;
  const uint32_t q = __ldg(reinterpret_cast<const uint32_t*>(wq + (size_t)row * 128 + lane * 4));
  const uint8_t s = __ldg(ws + (size_t)row * 8 + sg);
  const float sc = s ? __uint_as_float((uint32_t)s << 23) : 0.f;
  const uint4 xp = *reinterpret_cast<const uint4*>(&sx[c]);
  const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xp);
  float acc = 0.f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 f = __bfloat1622float2(xb[j]);
    acc = __fmaf_rn(f.x, mfp4_e2m1_dec((q >> ((2 * j) * 4)) & 0xfu), acc);
    acc = __fmaf_rn(f.y, mfp4_e2m1_dec((q >> ((2 * j + 1) * 4)) & 0xfu), acc);
  }
  acc *= sc;
#pragma unroll
  for (int o = 16; o; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
  if (lane == 0) out[(long long)r * n + row] = acc;
}
extern "C" int glm53_markov_fp4_gemv_cuda(
    const void* x, const void* wq, const void* ws, float* out, int m, int n, cudaStream_t st) {
  if (m < 1 || n < 1 || n % 16 != 0) return int(cudaErrorInvalidValue);
  markov_fp4_gemv_kernel<<<dim3((unsigned)((n + 7) / 8), (unsigned)m), 256, 0, st>>>(
      (const __nv_bfloat16*)x, (const uint8_t*)wq, (const uint8_t*)ws, out, m, n);
  return int(cudaGetLastError());
}

// ---- DS41 L0 Certified Coarse-to-Fine Verify lm_head (Per-64 INT6 coarse + exact C12 rescore argmax) ----
// Guarantees 100% bitwise identical (best_val, best_id) to full c12_gemv_f32 + rs_gumbel_noise + max_dim
// for both T == 0 and T > 0 (Gumbel-max key coupling).
namespace {
// The part-1 and part-2 wrappers accept 1..32 rows. One bit per row
// in the existing overflow word isolates the full C12 fallback. The
// rescore finals must run before fallback can reuse the partials array.
constexpr int C6_CMAX = 4096;
constexpr int C6_RESCORE_NB = 32;
constexpr int C6_FALLBACK_NB = 64;

__device__ __forceinline__ uint32_t c6_float_to_ord(float f) {
  if (f != f) return 0xffffffffu;
  const uint32_t u = __float_as_uint(f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Exact same FMA sequence and warp reduction as c12_gemv_f32 for a single (x_row, weight_row).
__device__ __forceinline__ float c12_row_exact_warp(const __nv_bfloat16* __restrict__ xr, const C12View w, int row) {
  const int lane = threadIdx.x & 31, K = w.k, t = lane & 3, iters = K >> 8;
  const uint8_t* mr = w.m8 + (size_t)row * K;
  const uint8_t* er = w.e4 + (size_t)row * (K >> 1);
  const uint32_t eb = w.eb[row];
  float acc = 0.f;
  for (int i = 0; i < iters; ++i) {
    const int c = i * 256 + lane * 8;
    const uint2 mm = __ldg(reinterpret_cast<const uint2*>(mr + ((c >> 6) * 4 + t) * 16 + ((c >> 5) & 1) * 8));
    const uint32_t ee = __ldg(reinterpret_cast<const uint32_t*>(er + ((c >> 7) * 4 + t) * 16 + ((c >> 5) & 3) * 4));
    float wv[8];
    c12_dec8_f32(mm, ee, eb, w, row, c, wv);
    const uint4 xp = *reinterpret_cast<const uint4*>(xr + c);
    const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xp);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f = __bfloat1622float2(xb[j]);
      acc = __fmaf_rn(f.x, wv[2 * j], acc);
      acc = __fmaf_rn(f.y, wv[2 * j + 1], acc);
    }
  }
  for (int o = 16; o; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
  return acc;
}

__device__ __forceinline__ void c6_mma_f16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t c6_e4m3x2_f16(uint32_t two) {
  const __half2_raw r = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)two, __NV_E4M3);
  return *reinterpret_cast<const uint32_t*>(&r);
}

__device__ __forceinline__ uint32_t c6_bf16x2_f16(uint32_t b2) {
  const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b2));
  const half2 h = __floats2half2_rn(f.x, f.y);
  return *reinterpret_cast<const uint32_t*>(&h);
}

// Per-row FP8 E4M3 copy of BF16 W [V, K] + exact FP64 Cauchy-Schwarz two-term error bound b [V, 2].
// Per-row symmetric INT6 ([-31, +31] biased by +32 -> [1, 63]) copy of BF16 W [V, K] + exact FP64 Cauchy-Schwarz bound.
// Packed as lo4 [V, K/2] (2 low nibbles/byte) + hi2 [V, K/4] (4 high 2-bit pairs/byte) = 6 bits/weight (165.6 MB vs 221 MB FP8).
__global__ void __launch_bounds__(256) int6_head_encode_kernel(
    const __nv_bfloat16* __restrict__ W, int V, int K,
    uint8_t* __restrict__ lo4_out, uint8_t* __restrict__ hi2_out, float* __restrict__ sc_out, float2* __restrict__ bnd_out) {
  const int row = blockIdx.x;
  if (row >= V) return;
  const __nv_bfloat16* wr = W + (size_t)row * K;
  __shared__ float smax[8];
  __shared__ double sd[3][8];
  float m = 0.f;
  for (int k = threadIdx.x; k < K; k += blockDim.x) m = fmaxf(m, fabsf(__bfloat162float(wr[k])));
  for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
  if ((threadIdx.x & 31) == 0) smax[threadIdx.x >> 5] = m;
  __syncthreads();
  m = 0.f;
  for (int i = 0; i < 8; ++i) m = fmaxf(m, smax[i]);
  const float s = m > 0.f ? (m / 31.f) : 1.f;
  const float inv_s = 1.f / s;
  double e2 = 0.0, w2 = 0.0, q2 = 0.0;
  // Each thread handles groups of 4 consecutive elements so packing lo4 (2 bytes) & hi2 (1 byte) has zero races.
  for (int g4 = threadIdx.x; g4 < (K >> 2); g4 += blockDim.x) {
    const int k0 = g4 << 2;
    uint32_t u[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float v = __bfloat162float(wr[k0 + j]);
      int qi = __float2int_rn(v * inv_s);
      if (qi < -31) qi = -31; else if (qi > 31) qi = 31;
      u[j] = (uint32_t)(qi + 32);
      const double d = (double)qi * (double)s;
      const double diff = (double)v - d;
      e2 += diff * diff;
      w2 += (double)v * (double)v;
      q2 += d * d;
    }
    lo4_out[(size_t)row * (K >> 1) + (g4 << 1)]     = (uint8_t)((u[0] & 0xFu) | ((u[1] & 0xFu) << 4));
    lo4_out[(size_t)row * (K >> 1) + (g4 << 1) + 1] = (uint8_t)((u[2] & 0xFu) | ((u[3] & 0xFu) << 4));
    hi2_out[(size_t)row * (K >> 2) + g4]            = (uint8_t)((u[0] >> 4) | ((u[1] >> 4) << 2) | ((u[2] >> 4) << 4) | ((u[3] >> 4) << 6));
  }
  for (int o = 16; o; o >>= 1) {
    e2 += __shfl_xor_sync(0xffffffffu, e2, o);
    w2 += __shfl_xor_sync(0xffffffffu, w2, o);
    q2 += __shfl_xor_sync(0xffffffffu, q2, o);
  }
  if ((threadIdx.x & 31) == 0) {
    sd[0][threadIdx.x >> 5] = e2;
    sd[1][threadIdx.x >> 5] = w2;
    sd[2][threadIdx.x >> 5] = q2;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    e2 = w2 = q2 = 0.0;
    for (int i = 0; i < 8; ++i) { e2 += sd[0][i]; w2 += sd[1][i]; q2 += sd[2][i]; }
    const double bb = sqrt(e2) + ldexp(1.0, -11) * sqrt(fmax(w2, q2));
    sc_out[row] = s;
    bnd_out[row] = make_float2(
        (float)(bb * (1.0 + 1e-5)) * (1.0f + 1e-5f),
        (float)(sqrt(q2) * (1.0 + 1e-3)) * (1.0f + 1e-5f));
  }
}

__device__ __forceinline__ uint32_t c6_int6x2_f16(uint32_t lo_byte, uint32_t hi_nib) {
  const uint32_t u0 = (lo_byte & 0xFu) | ((hi_nib & 0x3u) << 4);
  const uint32_t u1 = ((lo_byte >> 4) & 0xFu) | (((hi_nib >> 2) & 0x3u) << 4);
  const uint32_t bits = 0x64006400u | u0 | (u1 << 16);
  const __half2 h = __hsub2(*reinterpret_cast<const __half2*>(&bits), __floats2half2_rn(1056.f, 1056.f));
  return *reinterpret_cast<const uint32_t*>(&h);
}

__global__ void __launch_bounds__(256) fp8_head_encode_kernel(
    const __nv_bfloat16* __restrict__ W, int V, int K,
    uint8_t* __restrict__ q_out, float* __restrict__ sc_out, float2* __restrict__ bnd_out) {
  const int row = blockIdx.x;
  if (row >= V) return;
  const __nv_bfloat16* wr = W + (size_t)row * K;
  __shared__ float smax[8];
  __shared__ double sd[3][8];
  float m = 0.f;
  for (int k = threadIdx.x; k < K; k += blockDim.x) m = fmaxf(m, fabsf(__bfloat162float(wr[k])));
  for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
  if ((threadIdx.x & 31) == 0) smax[threadIdx.x >> 5] = m;
  __syncthreads();
  m = 0.f;
  for (int i = 0; i < 8; ++i) m = fmaxf(m, smax[i]);
  const float s = m > 0.f ? (m / 448.f) : 1.f;
  double e2 = 0.0, w2 = 0.0, q2 = 0.0;
  for (int k = threadIdx.x; k < K; k += blockDim.x) {
    const float v = __bfloat162float(wr[k]);
    const __nv_fp8_storage_t c = __nv_cvt_float_to_fp8(v / s, __NV_SATFINITE, __NV_E4M3);
    q_out[(size_t)row * K + k] = (uint8_t)c;
    const __half_raw hr = __nv_cvt_fp8_to_halfraw(c, __NV_E4M3);
    const double d = (double)__half2float(*reinterpret_cast<const __half*>(&hr)) * (double)s;
    const double diff = (double)v - d;
    e2 += diff * diff;
    w2 += (double)v * (double)v;
    q2 += d * d;
  }
  for (int o = 16; o; o >>= 1) {
    e2 += __shfl_xor_sync(0xffffffffu, e2, o);
    w2 += __shfl_xor_sync(0xffffffffu, w2, o);
    q2 += __shfl_xor_sync(0xffffffffu, q2, o);
  }
  if ((threadIdx.x & 31) == 0) {
    sd[0][threadIdx.x >> 5] = e2;
    sd[1][threadIdx.x >> 5] = w2;
    sd[2][threadIdx.x >> 5] = q2;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    e2 = w2 = q2 = 0.0;
    for (int i = 0; i < 8; ++i) { e2 += sd[0][i]; w2 += sd[1][i]; q2 += sd[2][i]; }
    const double bb = sqrt(e2) + ldexp(1.0, -11) * sqrt(fmax(w2, q2));
    sc_out[row] = s;
    bnd_out[row] = make_float2(
        (float)(bb * (1.0 + 1e-5)) * (1.0f + 1e-5f),
        (float)(sqrt(q2) * (1.0 + 1e-3)) * (1.0f + 1e-5f));
  }
}

__global__ void __launch_bounds__(256) fp8_head_prep_kernel(
    const __nv_bfloat16* __restrict__ x, int m, int K, int world,
    __half* __restrict__ x_f16,
    float2* __restrict__ xn, int* __restrict__ cnt, unsigned long long* __restrict__ top1_key,
    int* __restrict__ overflow, float* __restrict__ packet) {
  const int r = blockIdx.x;
  if (r >= m) return;
  const __nv_bfloat16* xr = x + (long long)r * K;
  __half* xh_out = x_f16 + (long long)r * K;
  double a = 0.0, e = 0.0;
  int bad = 0;
  for (int k = threadIdx.x; k < K; k += blockDim.x) {
    const float v = __bfloat162float(xr[k]);
    if (!isfinite(v)) bad = 1;
    const __half hv = __float2half_rn(v);
    xh_out[k] = hv;
    const float h = __half2float(hv);
    if (!isfinite(h)) bad = 1;
    const double d = (double)v - (double)h;
    a += (double)v * (double)v;
    e += d * d;
  }
  __shared__ double sd[2][8];
  __shared__ int sbad[8];
  for (int o = 16; o; o >>= 1) {
    a += __shfl_xor_sync(0xffffffffu, a, o);
    e += __shfl_xor_sync(0xffffffffu, e, o);
    bad |= __shfl_xor_sync(0xffffffffu, bad, o);
  }
  if ((threadIdx.x & 31) == 0) {
    sd[0][threadIdx.x >> 5] = a;
    sd[1][threadIdx.x >> 5] = e;
    sbad[threadIdx.x >> 5] = bad;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    double ta = 0.0, te = 0.0;
    int any_bad = 0;
    for (int i = 0; i < 8; ++i) { ta += sd[0][i]; te += sd[1][i]; any_bad |= sbad[i]; }
    xn[r] = make_float2(
        (float)(sqrt(ta) * (1.0 + 1e-3)) * (1.0f + 1e-5f),
        (float)(sqrt(te) * (1.0 + 1e-5)) * (1.0f + 1e-5f));
    cnt[r] = 0;
    // A bad conversion must survive other rows initializing concurrently.
    // The maximum key is absorbing under atomicMax. Consume it in the
    // following lower-bound kernel, after all prep CTAs have finished.
    top1_key[r] = any_bad ? ~0ULL : 0ULL;
    if (r == 0) *overflow = 0;
  }
  if (r == 0) {
    const int npack = world * m * 2;
    for (int i = threadIdx.x; i < npack; i += blockDim.x) packet[i] = 0.f;
  }
}

template <int MT8, bool Packed = false, int Bits = 6, bool Tail16 = false>
__global__ __launch_bounds__(128) void fp8_head_coarse_mma(
    const __half* __restrict__ x, int m, int V, int K,
    const uint8_t* __restrict__ q, const float* __restrict__ sc, const float2* __restrict__ bnd,
    const float2* __restrict__ xn, long long col_offset,
    const float* __restrict__ temps, const unsigned long long* __restrict__ keys,
    float* __restrict__ ub_out, unsigned long long* __restrict__ top1_key) {
  __shared__ unsigned long long sk[MT8 * 8][4];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int n0 = (blockIdx.x * 4 + warp) * 32;
  // The last CTA still reduces all four warp slots. Masked warps must
  // publish zero below, even if their first vocabulary row is past V.
  float c[2][MT8][4];
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int nt = 0; nt < MT8; ++nt) c[mt][nt][0] = c[mt][nt][1] = c[mt][nt][2] = c[mt][nt][3] = 0.f;
  int wrow[4];
  bool wv[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int row = n0 + (i >> 1) * 16 + (i & 1) * 8 + g;
    wv[i] = row < V;
    wrow[i] = wv[i] ? row : 0;
  }
  const __half* xr[MT8];
  bool xv_ok[MT8];
#pragma unroll
  for (int nt = 0; nt < MT8; ++nt) {
    const int r = nt * 8 + g;
    xv_ok[nt] = r < m;
    xr[nt] = x + (long long)(xv_ok[nt] ? r : 0) * K + 16 * t;
  }
  constexpr int PF = 2;
  static_assert(Bits >= 4 && Bits <= 6 && (Packed || Bits == 6));
  using Fragment = std::conditional_t<Bits == 4, ds41_head4::Fragment,
      std::conditional_t<Bits == 5, ds41_head5::Fragment, ds41_head6::Fragment>>;
  using Tile = std::conditional_t<Packed, Fragment[2], uint4[4]>;
  Tile wn[PF];
  auto ldw = [&](int kc, Tile& v) {
    if constexpr (Packed) {
      // K=5120 and V is a multiple of 128. There are no partial tiles.
      if (kc >= K) return;
      const int addr = ((n0 / 32) * (K / 64) + kc / 64) * 2;
#pragma unroll
      for (int h = 0; h < 2; h++)
        v[h].load(reinterpret_cast<const unsigned*>(q) + (addr+h)*32*Bits, lane);
    } else {
#pragma unroll
      for (int i = 0; i < 4; i++)
        v[i] = wv[i] && kc < K ? __ldcs(reinterpret_cast<const uint4*>(q + (size_t)wrow[i] * K + kc + 16 * t)) : make_uint4(0u, 0u, 0u, 0u);
    }
  };
#pragma unroll
  for (int d = 0; d < PF; ++d) ldw(64 * d, wn[d]);
  for (int kb = 0; kb < K; kb += 64 * PF) {
#pragma unroll
    for (int d = 0; d < PF; ++d) {
      const int kc = kb + 64 * d;
      if (kc >= K) break;
      Tile wq;
#pragma unroll
      for (int i = 0; i < (Packed ? 2 : 4); ++i) wq[i] = wn[d][i];
      ldw(kc + 64 * PF, wn[d]);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        uint4 wa[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          if constexpr (Packed) {
            wa[i] = wq[h].row(i);
          } else {
            const uint32_t lo = h ? wq[i].z : wq[i].x, hi = h ? wq[i].w : wq[i].y;
            wa[i] = make_uint4(c6_e4m3x2_f16(lo & 0xffffu), c6_e4m3x2_f16(lo >> 16), c6_e4m3x2_f16(hi & 0xffffu), c6_e4m3x2_f16(hi >> 16));
          }
        }
#pragma unroll
        for (int nt = 0; nt < MT8; ++nt) {
          if (nt * 8 >= m) break;
          const uint4 xh = xv_ok[nt] ? __ldg(reinterpret_cast<const uint4*>(xr[nt] + kc + 8 * h)) : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
          for (int mt = 0; mt < 2; ++mt) {
            const uint32_t a0[4] = {wa[2 * mt].x, wa[2 * mt + 1].x, wa[2 * mt].y, wa[2 * mt + 1].y};
            const uint32_t a1[4] = {wa[2 * mt].z, wa[2 * mt + 1].z, wa[2 * mt].w, wa[2 * mt + 1].w};
            c6_mma_f16(c[mt][nt], a0, xh.x, xh.y);
            c6_mma_f16(c[mt][nt], a1, xh.z, xh.w);
          }
        }
      }
    }
  }
  if constexpr (Tail16) {
    constexpr int P=ds41_head16::P;
    const auto* pc=reinterpret_cast<const uint2*>(bnd+2*V);
    const auto* pa=reinterpret_cast<const uint2*>(xn+32);
#pragma unroll
    for(int k0=0;k0<P;k0+=16){
      uint2 a[4];
#pragma unroll
      for(int i=0;i<4;++i)a[i]=pc[(wrow[i]*P+k0)/4+t];
#pragma unroll
      for(int nt=0;nt<MT8;++nt){
        const int rr=nt*8+g;
        const auto b=pa[((rr<m?rr:0)*P+k0)/4+t];
#pragma unroll
        for(int mt=0;mt<2;++mt){
          const uint32_t frag[4]={a[mt*2].x,a[mt*2+1].x,a[mt*2].y,a[mt*2+1].y};
          c6_mma_f16(c[mt][nt],frag,b.x,b.y);
        }
      }
    }
  }

  unsigned long long bestk[MT8][2];
#pragma unroll
  for (int nt = 0; nt < MT8; ++nt) { bestk[nt][0] = 0ULL; bestk[nt][1] = 0ULL; }
  float s_r[4];
  float2 b_r[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    s_r[i] = wv[i] ? __ldg(sc + wrow[i]) : 0.f;
    b_r[i] = wv[i] ? __ldg(bnd + wrow[i]) : make_float2(0.f, 0.f);
  }
#pragma unroll
  for (int nt = 0; nt < MT8; ++nt) {
    const int r0 = nt * 8 + 2 * t, r1 = r0 + 1;
    const float tr0 = r0 < m ? temps[r0] : 0.f;
    const float tr1 = r1 < m ? temps[r1] : 0.f;
    const unsigned long long ky0 = r0 < m ? keys[r0] : 0ULL;
    const unsigned long long ky1 = r1 < m ? keys[r1] : 0ULL;
    const float2 xn0 = r0 < m ? xn[r0] : make_float2(0.f, 0.f);
    const float2 xn1 = r1 < m ? xn[r1] : make_float2(0.f, 0.f);
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int wi = 2 * mt + (i >= 2 ? 1 : 0);
        const int row = n0 + mt * 16 + g + (i >= 2 ? 8 : 0);
        const int is_r1 = i & 1;
        const int r = is_r1 ? r1 : r0;
        if (row < V && r < m) {
          const float tr = is_r1 ? tr1 : tr0;
          float g_val = 0.f, geps = 0.f;
          if (tr > 0.f) {
            g_val = gumbel_estimate(is_r1 ? ky1 : ky0, (long long)row + col_offset, tr);
            geps = isfinite(g_val) ? (2.f * gumbel_radius(tr, g_val)) : INFINITY;
          }
          float estimate = c[mt][nt][i] * s_r[wi];
          if constexpr (Bits < 6 && !Tail16) estimate += ds41_head5::adjust(bnd, V, row, xn, r);
          const float sc_m = estimate + g_val;
          const float2 xx = is_r1 ? xn1 : xn0;
          ub_out[(long long)r * V + row] = sc_m + xx.x * b_r[wi].x + xx.y * b_r[wi].y + geps;
          const unsigned long long k = ((unsigned long long)c6_float_to_ord(sc_m) << 32) | (unsigned long long)(0xffffffffu - (uint32_t)row);
          if (k > bestk[nt][is_r1]) bestk[nt][is_r1] = k;
        }
      }
    }
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      unsigned long long bk = bestk[nt][p];
      unsigned long long o4 = __shfl_xor_sync(0xffffffffu, bk, 4); if (o4 > bk) bk = o4;
      unsigned long long o8 = __shfl_xor_sync(0xffffffffu, bk, 8); if (o8 > bk) bk = o8;
      unsigned long long o16 = __shfl_xor_sync(0xffffffffu, bk, 16); if (o16 > bk) bk = o16;
      if (g == 0) sk[nt * 8 + 2 * t + p][warp] = bk;
    }
  }
  __syncthreads();
  if (threadIdx.x < (unsigned)m) {
    const int r = (int)threadIdx.x;
    unsigned long long bk = 0ULL;
#pragma unroll
    for (int w0 = 0; w0 < 4; ++w0) {
      if (sk[r][w0] > bk) bk = sk[r][w0];
    }
    atomicMax(&top1_key[r], bk);
  }
}

template <int MT8>
__global__ __launch_bounds__(128) void int6_head_coarse_mma(
    const __nv_bfloat16* __restrict__ x, int m, int V, int K,
    const uint8_t* __restrict__ lo4, const uint8_t* __restrict__ hi2, const float* __restrict__ sc, const float2* __restrict__ bnd,
    const float2* __restrict__ xn, long long col_offset,
    const float* __restrict__ temps, const unsigned long long* __restrict__ keys,
    float* __restrict__ ub_out, unsigned long long* __restrict__ top1_key) {
  __shared__ unsigned long long sk[MT8 * 8][4];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int n0 = (blockIdx.x * 4 + warp) * 32;
  // The last CTA still reduces all four warp slots. Masked warps must
  // publish zero below, even if their first vocabulary row is past V.
  float c[2][MT8][4];
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int nt = 0; nt < MT8; ++nt) c[mt][nt][0] = c[mt][nt][1] = c[mt][nt][2] = c[mt][nt][3] = 0.f;
  int wrow[4];
  bool wv[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int row = n0 + (i >> 1) * 16 + (i & 1) * 8 + g;
    wv[i] = row < V;
    wrow[i] = wv[i] ? row : 0;
  }
  const __nv_bfloat16* xr[MT8];
  bool xv_ok[MT8];
#pragma unroll
  for (int nt = 0; nt < MT8; ++nt) {
    const int r = nt * 8 + g;
    xv_ok[nt] = r < m;
    xr[nt] = x + (long long)(xv_ok[nt] ? r : 0) * K + 16 * t;
  }
  constexpr int PF = MT8 == 1 ? 4 : 2;
  uint2 lwn[PF][4];
  uint32_t hwn[PF][4];
  const int K2 = K >> 1, K4 = K >> 2;
  auto ldw = [&](int kc, uint2 (&dl)[4], uint32_t (&dh)[4]) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      if (wv[i] && kc < K) {
        dl[i] = __ldcs(reinterpret_cast<const uint2*>(lo4 + (size_t)wrow[i] * K2 + (kc >> 1) + 8 * t));
        dh[i] = __ldcs(reinterpret_cast<const uint32_t*>(hi2 + (size_t)wrow[i] * K4 + (kc >> 2) + 4 * t));
      } else {
        dl[i] = make_uint2(0u, 0u);
        dh[i] = 0u;
      }
    }
  };
#pragma unroll
  for (int d = 0; d < PF; ++d) ldw(64 * d, lwn[d], hwn[d]);
  for (int kb = 0; kb < K; kb += 64 * PF) {
#pragma unroll
    for (int d = 0; d < PF; ++d) {
      const int kc = kb + 64 * d;
      if (kc >= K) break;
      uint2 lwq[4]; uint32_t hwq[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) { lwq[i] = lwn[d][i]; hwq[i] = hwn[d][i]; }
      ldw(kc + 64 * PF, lwn[d], hwn[d]);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        uint4 wa[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const uint32_t lword = h ? lwq[i].y : lwq[i].x;
          const uint32_t hhalf = h ? (hwq[i] >> 16) : (hwq[i] & 0xffffu);
          wa[i] = make_uint4(
              c6_int6x2_f16(lword & 0xffu, hhalf & 0xfu),
              c6_int6x2_f16((lword >> 8) & 0xffu, (hhalf >> 4) & 0xfu),
              c6_int6x2_f16((lword >> 16) & 0xffu, (hhalf >> 8) & 0xfu),
              c6_int6x2_f16(lword >> 24, (hhalf >> 12) & 0xfu));
        }
#pragma unroll
        for (int nt = 0; nt < MT8; ++nt) {
          if (nt * 8 >= m) break;
          const uint4 xb = xv_ok[nt] ? __ldg(reinterpret_cast<const uint4*>(xr[nt] + kc + 8 * h)) : make_uint4(0u, 0u, 0u, 0u);
          const uint32_t xh[4] = {c6_bf16x2_f16(xb.x), c6_bf16x2_f16(xb.y), c6_bf16x2_f16(xb.z), c6_bf16x2_f16(xb.w)};
#pragma unroll
          for (int mt = 0; mt < 2; ++mt) {
            const uint32_t a0[4] = {wa[2 * mt].x, wa[2 * mt + 1].x, wa[2 * mt].y, wa[2 * mt + 1].y};
            const uint32_t a1[4] = {wa[2 * mt].z, wa[2 * mt + 1].z, wa[2 * mt].w, wa[2 * mt + 1].w};
            c6_mma_f16(c[mt][nt], a0, xh[0], xh[1]);
            c6_mma_f16(c[mt][nt], a1, xh[2], xh[3]);
          }
        }
      }
    }
  }
  unsigned long long bestk[MT8][2];
#pragma unroll
  for (int nt = 0; nt < MT8; ++nt) { bestk[nt][0] = 0ULL; bestk[nt][1] = 0ULL; }
  float s_r[4];
  float2 b_r[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    s_r[i] = wv[i] ? __ldg(sc + wrow[i]) : 0.f;
    b_r[i] = wv[i] ? __ldg(bnd + wrow[i]) : make_float2(0.f, 0.f);
  }
#pragma unroll
  for (int nt = 0; nt < MT8; ++nt) {
    const int r0 = nt * 8 + 2 * t, r1 = r0 + 1;
    const float tr0 = r0 < m ? temps[r0] : 0.f;
    const float tr1 = r1 < m ? temps[r1] : 0.f;
    const unsigned long long ky0 = r0 < m ? keys[r0] : 0ULL;
    const unsigned long long ky1 = r1 < m ? keys[r1] : 0ULL;
    const float2 xn0 = r0 < m ? xn[r0] : make_float2(0.f, 0.f);
    const float2 xn1 = r1 < m ? xn[r1] : make_float2(0.f, 0.f);
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int wi = 2 * mt + (i >= 2 ? 1 : 0);
        const int row = n0 + mt * 16 + g + (i >= 2 ? 8 : 0);
        const int is_r1 = i & 1;
        const int r = is_r1 ? r1 : r0;
        if (row < V && r < m) {
          const float tr = is_r1 ? tr1 : tr0;
          float g_val = 0.f, geps = 0.f;
          if (tr > 0.f) {
            g_val = gumbel_estimate(is_r1 ? ky1 : ky0, (long long)row + col_offset, tr);
            geps = isfinite(g_val) ? (2.f * gumbel_radius(tr, g_val)) : INFINITY;
          }
          const float sc_m = c[mt][nt][i] * s_r[wi] + g_val;
          const float2 xnr = is_r1 ? xn1 : xn0;
          const float ub = sc_m + b_r[wi].x * xnr.x + b_r[wi].y * xnr.y + geps;
          ub_out[(long long)r * V + row] = ub;
          const unsigned long long k = ((unsigned long long)c6_float_to_ord(sc_m) << 32) | (unsigned long long)(0xffffffffu - (uint32_t)row);
          if (k > bestk[nt][is_r1]) bestk[nt][is_r1] = k;
        }
      }
    }
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      unsigned long long bk = bestk[nt][p];
      unsigned long long o4 = __shfl_xor_sync(0xffffffffu, bk, 4); if (o4 > bk) bk = o4;
      unsigned long long o8 = __shfl_xor_sync(0xffffffffu, bk, 8); if (o8 > bk) bk = o8;
      unsigned long long o16 = __shfl_xor_sync(0xffffffffu, bk, 16); if (o16 > bk) bk = o16;
      if (g == 0) sk[nt * 8 + 2 * t + p][warp] = bk;
    }
  }
  __syncthreads();
  if (threadIdx.x < (unsigned)m) {
    const int r = (int)threadIdx.x;
    unsigned long long bk = 0ULL;
#pragma unroll
    for (int w0 = 0; w0 < 4; ++w0) {
      if (sk[r][w0] > bk) bk = sk[r][w0];
    }
    atomicMax(&top1_key[r], bk);
  }
}

__global__ void __launch_bounds__(32) c12_head_top1_lb_kernel(
    const __nv_bfloat16* __restrict__ x, const C12View w, int m,
    long long col_offset, const float* __restrict__ temps, const unsigned long long* __restrict__ keys,
    const unsigned long long* __restrict__ top1_key, float* __restrict__ lb_out,
    int* __restrict__ top1_row_out, int* __restrict__ overflow,
    int world, int rank, float* __restrict__ lb_all) {
  const int r = blockIdx.x;
  if (r >= m) return;
  const unsigned long long k = top1_key[r];
  int row = (int)(0xffffffffu - (uint32_t)(k & 0xffffffffULL));
  if (row < 0 || row >= w.n) row = 0;
  const float val = c12_row_exact_warp(x + (long long)r * w.k, w, row);
  if ((threadIdx.x & 31) == 0) {
    const float tr = temps[r];
    const float sc = val + ((tr > 0.f) ? gumbel_exact(keys[r], (long long)row + col_offset, tr) : 0.f);
    lb_out[r] = sc;
    top1_row_out[r] = row;
    for (int w0 = 0; w0 < world; ++w0) lb_all[w0 * m + r] = (w0 == rank) ? sc : 0.f;
    if (k == ~0ULL || !isfinite(sc)) atomicOr((unsigned*)overflow, 1u << r);
  }
}

__global__ void __launch_bounds__(32) c12_head_global_lb_kernel(
    const float* __restrict__ lb_all, int world, int m, float* __restrict__ glb_out, int* __restrict__ overflow) {
  const int r = threadIdx.x;
  if (r >= m) return;
  float best = -INFINITY;
  for (int w0 = 0; w0 < world; ++w0) {
    const float v = lb_all[w0 * m + r];
    if (!isfinite(v)) { atomicOr((unsigned*)overflow, 1u << r); best = -INFINITY; break; }
    if (v > best) best = v;
  }
  glb_out[r] = best;
}

__global__ void __launch_bounds__(256) c6_head_filter_kernel(
    const float* __restrict__ ub, const float* __restrict__ lb, int V, int m,
    int* __restrict__ cand, int* __restrict__ cnt, int* __restrict__ overflow) {
  // Do not read a flag that other blocks can set in this same kernel.
  // All lanes participate in the ballot. Storage is always bounds checked.
  const int r = blockIdx.y;
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  const float l = lb[r];
  bool keep = false;
  if (row < V) {
    const float u = ub[(long long)r * V + row];
    keep = !(u < l);  // catches u >= l and NaN
  }
  const unsigned mask = __ballot_sync(0xffffffffu, keep);
  if (mask == 0u) return;
  const int lane = threadIdx.x & 31;
  int base = 0;
  if (lane == 0) base = atomicAdd(&cnt[r], __popc(mask));
  base = __shfl_sync(0xffffffffu, base, 0);
  if (base + __popc(mask) > C6_CMAX) {
    if (lane == 0) atomicOr((unsigned*)overflow, 1u << r);
  }
  if (keep) {
    const int idx = base + __popc(mask & ((1u << lane) - 1u));
    if (idx < C6_CMAX) cand[r * C6_CMAX + idx] = row;
  }
}

template<bool Refine>
__global__ void __launch_bounds__(256) c12_head_rescore_part_kernel(
    const __nv_bfloat16* __restrict__ x, const C12View w, int m,
    long long col_offset, const float* __restrict__ temps, const unsigned long long* __restrict__ keys,
    const void* __restrict__ cand, const int* __restrict__ cnt, const int* __restrict__ overflow,
    float* __restrict__ part_v, int* __restrict__ part_i,
    ds41_head4::View view, const float* ub, const float* lower) {
  const int r = blockIdx.y, bx = blockIdx.x;
  if ((unsigned)*overflow & (1u << r)) return;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int n_cand = cnt[r];
  const float tr = temps[r];
  const unsigned long long ky = keys[r];
  const __nv_bfloat16* xr = x + (long long)r * w.k;
  float bv = -INFINITY;
  int bi = 0x7fffffff;
  for (int idx = bx * 8 + warp; idx < n_cand; idx += gridDim.x * 8) {
    int row;
    if constexpr (Refine) {
      row = static_cast<const uint16_t*>(cand)[r*w.n+idx];
      if (view.refine(r, row, ub[r*w.n+row]) < lower[r]) continue;
    } else {
      row = static_cast<const int*>(cand)[r*C6_CMAX+idx];
    }
    const float dot = c12_row_exact_warp(xr, w, row);
    if (lane == 0) {
      const float v = dot + ((tr > 0.f) ? gumbel_exact(ky, (long long)row + col_offset, tr) : 0.f);
      if (gumbel_better(v, row, bv, bi)) { bv = v; bi = row; }
    }
  }
  __shared__ float sv[8];
  __shared__ int si[8];
  if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
  __syncthreads();
  if (threadIdx.x == 0) {
    float rv = -INFINITY;
    int ri = 0x7fffffff;
    for (int i = 0; i < 8; ++i) {
      if (si[i] != 0x7fffffff && gumbel_better(sv[i], si[i], rv, ri)) { rv = sv[i]; ri = si[i]; }
    }
    part_v[r * gridDim.x + bx] = rv;
    part_i[r * gridDim.x + bx] = ri;
  }
}

__global__ void __launch_bounds__(32) c12_head_rescore_fin_kernel(
    const float* __restrict__ part_v, const int* __restrict__ part_i, int nb,
    const float* __restrict__ lb, const int* __restrict__ top1_row, const int* __restrict__ overflow,
    int m, int rank, long long col_offset, float* __restrict__ packet) {
  const int r = blockIdx.x;
  if ((unsigned)*overflow & (1u << r)) return;
  if (r >= m || threadIdx.x != 0) return;
  float bv = lb[r];
  int bi = top1_row[r];
  for (int b = 0; b < nb; ++b) {
    const int ri = part_i[r * nb + b];
    if (ri != 0x7fffffff) {
      const float rv = part_v[r * nb + b];
      if (gumbel_better(rv, ri, bv, bi)) { bv = rv; bi = ri; }
    }
  }
  const long long o = ((long long)rank * m + r) * 2;
  packet[o] = bv;
  packet[o + 1] = (float)(col_offset + bi);
}

__global__ void __launch_bounds__(256) c12_head_fallback_part_kernel(
    const __nv_bfloat16* __restrict__ x, const C12View w, int m,
    long long col_offset, const float* __restrict__ temps, const unsigned long long* __restrict__ keys,
    const int* __restrict__ overflow, float* __restrict__ part_v, int* __restrict__ part_i) {
  const int r = blockIdx.y, bx = blockIdx.x;
  if (!((unsigned)*overflow & (1u << r))) return;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const float tr = temps[r];
  const unsigned long long ky = keys[r];
  const __nv_bfloat16* xr = x + (long long)r * w.k;
  float bv = -INFINITY;
  int bi = 0x7fffffff;
  for (int row = bx * 8 + warp; row < w.n; row += gridDim.x * 8) {
    const float dot = c12_row_exact_warp(xr, w, row);
    if (lane == 0) {
      const float v = dot + ((tr > 0.f) ? gumbel_exact(ky, (long long)row + col_offset, tr) : 0.f);
      if (gumbel_better(v, row, bv, bi)) { bv = v; bi = row; }
    }
  }
  __shared__ float sv[8];
  __shared__ int si[8];
  if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
  __syncthreads();
  if (threadIdx.x == 0) {
    float rv = -INFINITY;
    int ri = 0x7fffffff;
    for (int i = 0; i < 8; ++i) {
      if (si[i] != 0x7fffffff && gumbel_better(sv[i], si[i], rv, ri)) { rv = sv[i]; ri = si[i]; }
    }
    part_v[r * gridDim.x + bx] = rv;
    part_i[r * gridDim.x + bx] = ri;
  }
}

__global__ void __launch_bounds__(32) c12_head_fallback_fin_kernel(
    const float* __restrict__ part_v, const int* __restrict__ part_i, int nb,
    const int* __restrict__ overflow, int m, int rank, long long col_offset, float* __restrict__ packet) {
  const int r = blockIdx.x;
  if (!((unsigned)*overflow & (1u << r))) return;
  if (r >= m || threadIdx.x != 0) return;
  float bv = -INFINITY;
  int bi = 0x7fffffff;
  for (int b = 0; b < nb; ++b) {
    const int ri = part_i[r * nb + b];
    if (ri != 0x7fffffff) {
      const float rv = part_v[r * nb + b];
      if (gumbel_better(rv, ri, bv, bi)) { bv = rv; bi = ri; }
    }
  }
  const long long o = ((long long)rank * m + r) * 2;
  packet[o] = bv;
  packet[o + 1] = (float)(col_offset + bi);
}
} // namespace

extern "C" int glm53_c6_head_encode_cuda(
    const void* W, int V, int K, void* q_out, void* hi2_out, void* sc_out, float* bnd_out, cudaStream_t st) {
  if (V < 1 || V % 8 != 0 || K < 256 || K % 256 != 0) return int(cudaErrorInvalidValue);
  if (hi2_out) {
    int6_head_encode_kernel<<<V, 256, 0, st>>>(
        (const __nv_bfloat16*)W, V, K, (uint8_t*)q_out, (uint8_t*)hi2_out, (float*)sc_out, (float2*)bnd_out);
  } else {
    fp8_head_encode_kernel<<<V, 256, 0, st>>>(
        (const __nv_bfloat16*)W, V, K, (uint8_t*)q_out, (float*)sc_out, (float2*)bnd_out);
  }
  return int(cudaGetLastError());
}

extern "C" int ds41_head6_encode(
    const void* w, int v, int k, void* packed, void* sc, void* bnd, void* bad, cudaStream_t st) {
  if (v <= 0 || v % 128 || v > 131072 || k != ds41_head6::K) return int(cudaErrorInvalidValue);
  ds41_head6::fit<<<v, 256, 0, st>>>(
      (const __nv_bfloat16*)w, (float*)sc, (float2*)bnd, (unsigned*)bad);
  ds41_head6::pack<<<(v * k / 64 + 255) / 256, 256, 0, st>>>(
      (const __nv_bfloat16*)w, v, (const float*)sc, (unsigned*)packed, (unsigned*)bad);
  return int(cudaGetLastError());
}

extern "C" int ds41_head5_encode(
    const void* w, int v, int k, const float* dir, void* packed, void* sc, void* bnd, void* bad, cudaStream_t st) {
  if (!dir || v <= 0 || v % 128 || v > 131072 || k != ds41_head5::K) return int(cudaErrorInvalidValue);
  ds41_head5::fit<false><<<v, 256, 0, st>>>(
      (const __nv_bfloat16*)w, dir, (float*)sc, (float2*)bnd, v, (unsigned*)bad);
  ds41_head5::pack<false><<<(v * k / 64 + 255) / 256, 256, 0, st>>>(
      (const __nv_bfloat16*)w, v, (const float*)sc, (unsigned*)packed, (unsigned*)bad);
  return int(cudaGetLastError());
}

extern "C" int ds41_head_projected_encode(
    int four, const void* w, int v, int k, const float* dir, void* packed,
    void* sc, void* bnd, void* bad, cudaStream_t st) {
  if (!four) return ds41_head5_encode(w, v, k, dir, packed, sc, bnd, bad, st);
  if ((four != 1 && four != 2) || !dir || v <= 0 || v % 128 || v > 65536 || k != ds41_head4::K)
    return int(cudaErrorInvalidValue);
  auto* data = static_cast<unsigned*>(packed);
  auto* rows = static_cast<const __nv_bfloat16*>(w);
  auto* scale = static_cast<float*>(sc);
  auto* bounds = static_cast<float2*>(bnd);
  auto* errors = static_cast<unsigned*>(bad);
  if (four == 2) {
    ds41_head5::fit<true, true><<<v, 256, 0, st>>>(rows, dir, scale, bounds, v, errors);
    ds41_head16::augment<<<v, 256, 0, st>>>(rows, dir, scale, bounds, v, errors);
  } else {
    ds41_head5::fit<true><<<v, 256, 0, st>>>(rows, dir, scale, bounds, v, errors);
  }
  ds41_head5::pack<true><<<(v*k/64+255)/256, 256, 0, st>>>(rows, v, scale, data, errors);
  // Four bits per screening weight, then a row-major plane of signs.
  ds41_head4::residual<<<v, 256, 0, st>>>(rows, scale, data+v*k/8, bounds+(four == 2 ? 1 : 3)*v, errors);
  return int(cudaGetLastError());
}

// packed=0 uses either FP8 or INT6 (hi2 plane), 1 uses PACK6, and
// 2 and 3 use four projection directions plus three float2 planes for
// bounds and norms. Mode 3 reads the fourth plane in the refinement pass.
// Mode 4 uses 16 projections. It always prepares the sign lookup and
// stores 16 half coordinates after the 32 float2 input norm pairs.
extern "C" int ds41_head_coarse_first_cuda(
    const void* x, void* x_f16, int m, int V, int K,
    const void* q, const void* hi2, const void* sc, const float* bnd,
    const void* m8, const void* e4, const void* eb, const int* ptr, const int* col, const void* val,
    long long col_offset, const float* temps, const unsigned long long* keys,
    int world, int rank,
    float* ub, int* cnt, float* xn, float* lb_local, int* top1_row,
    unsigned long long* top1_key, int* overflow,
    float* lb_all, float* packet, int pdl, int packed, cudaStream_t st, int* residual = nullptr) {
  if ((residual && packed < 3) || (packed == 4 && !residual)) return int(cudaErrorInvalidValue);
  if (packed < 0 || packed > 4 || (packed >= 3 && V > 65536) || (packed && (V % 128 || K != ds41_head6::K || V > 131072)))
    return int(cudaErrorInvalidValue);
  if ((packed == 1 && hi2) || (packed >= 2 && !hi2)) return int(cudaErrorInvalidValue);
  if (m < 1 || m > 32 || V < 1 || V % 8 != 0 || K < 256 || K % 256 != 0 || world < 1 || rank < 0 || rank >= world)
    return int(cudaErrorInvalidValue);
  const __nv_bfloat16* xx = (const __nv_bfloat16*)x;
  __half* xh = (__half*)x_f16;
  const C12View w{(const uint8_t*)m8, (const uint8_t*)e4, (const uint8_t*)eb, ptr, col, (const uint16_t*)val, V, K};
  if (packed == 4) {
    ds41_head16::prep<<<m, 256, 0, st>>>(xx, (const float*)hi2, m, world, xh, (float2*)xn,
                                         cnt, top1_key, overflow, packet, residual);
  } else if (residual) {
    ds41_head5::prep<true><<<m, 256, 0, st>>>(xx, (const float*)hi2, m, world, xh, (float2*)xn, cnt, top1_key, overflow, packet, residual);
  } else if (packed >= 2) {
    ds41_head5::prep<false><<<m, 256, 0, st>>>(xx, (const float*)hi2, m, world, xh, (float2*)xn, cnt, top1_key, overflow, packet, residual);
  } else {
    fp8_head_prep_kernel<<<m, 256, 0, st>>>(xx, m, K, world, xh, (float2*)xn, cnt, top1_key, overflow, packet);
  }
  const dim3 gc((V + 127) / 128), bc(128);
  // Prep has no early trigger. An implicit PDL trigger at exit is
  // still not a visibility fence for xh, xn and top1_key. Use the
  // regular stream edge for all formats (also in CUDA graphs).
  (void)pdl;
  constexpr bool p = false;
  if (packed) {
    auto launch = [&](auto mode) {
      constexpr bool Tail16 = decltype(mode)::value == 16;
      constexpr int Bits = Tail16 ? 4 : decltype(mode)::value;
      if (m <= 8) {
        pdl_launch_if(p, fp8_head_coarse_mma<1, true, Bits, Tail16>, gc, bc, 0, st, (const __half*)xh, m, V, K, (const uint8_t*)q, (const float*)sc, (const float2*)bnd, (const float2*)xn, col_offset, temps, keys, ub, top1_key);
      } else if (m <= 16) {
        pdl_launch_if(p, fp8_head_coarse_mma<2, true, Bits, Tail16>, gc, bc, 0, st, (const __half*)xh, m, V, K, (const uint8_t*)q, (const float*)sc, (const float2*)bnd, (const float2*)xn, col_offset, temps, keys, ub, top1_key);
      } else {
        pdl_launch_if(p, fp8_head_coarse_mma<4, true, Bits, Tail16>, gc, bc, 0, st, (const __half*)xh, m, V, K, (const uint8_t*)q, (const float*)sc, (const float2*)bnd, (const float2*)xn, col_offset, temps, keys, ub, top1_key);
      }
    };
    if (packed == 4) launch(std::integral_constant<int, 16>{});
    else if (packed == 3) launch(std::integral_constant<int, 4>{});
    else if (packed == 2) launch(std::integral_constant<int, 5>{});
    else launch(std::integral_constant<int, 6>{});
  } else if (hi2) {
    if (m <= 8) {
      pdl_launch_if(p, int6_head_coarse_mma<1>, gc, bc, 0, st, xx, m, V, K, (const uint8_t*)q, (const uint8_t*)hi2, (const float*)sc, (const float2*)bnd, (const float2*)xn, col_offset, temps, keys, ub, top1_key);
    } else if (m <= 16) {
      pdl_launch_if(p, int6_head_coarse_mma<2>, gc, bc, 0, st, xx, m, V, K, (const uint8_t*)q, (const uint8_t*)hi2, (const float*)sc, (const float2*)bnd, (const float2*)xn, col_offset, temps, keys, ub, top1_key);
    } else {
      pdl_launch_if(p, int6_head_coarse_mma<4>, gc, bc, 0, st, xx, m, V, K, (const uint8_t*)q, (const uint8_t*)hi2, (const float*)sc, (const float2*)bnd, (const float2*)xn, col_offset, temps, keys, ub, top1_key);
    }
  } else if (m <= 8) {
    pdl_launch_if(p, fp8_head_coarse_mma<1>, gc, bc, 0, st, (const __half*)xh, m, V, K, (const uint8_t*)q, (const float*)sc, (const float2*)bnd, (const float2*)xn, col_offset, temps, keys, ub, top1_key);
  } else if (m <= 16) {
    pdl_launch_if(p, fp8_head_coarse_mma<2>, gc, bc, 0, st, (const __half*)xh, m, V, K, (const uint8_t*)q, (const float*)sc, (const float2*)bnd, (const float2*)xn, col_offset, temps, keys, ub, top1_key);
  } else {
    pdl_launch_if(p, fp8_head_coarse_mma<4>, gc, bc, 0, st, (const __half*)xh, m, V, K, (const uint8_t*)q, (const float*)sc, (const float2*)bnd, (const float2*)xn, col_offset, temps, keys, ub, top1_key);
  }
  c12_head_top1_lb_kernel<<<m, 32, 0, st>>>(xx, w, m, col_offset, temps, keys, top1_key, lb_local, top1_row, overflow, world, rank, lb_all);
  return int(cudaGetLastError());
}

extern "C" int glm53_c12_head_coarse_part1_cuda(
    const void* x, void* x_f16, int m, int V, int K,
    const void* q, const void* hi2, const void* sc, const float* bnd,
    const void* m8, const void* e4, const void* eb, const int* ptr, const int* col, const void* val,
    long long col_offset, const float* temps, const unsigned long long* keys,
    int world, int rank,
    float* ub, int* cnt, float* xn, float* lb_local, int* top1_row,
    unsigned long long* top1_key, int* overflow,
    float* lb_all, float* packet, int pdl, cudaStream_t st) {
  return ds41_head_coarse_first_cuda(
      x, x_f16, m, V, K, q, hi2, sc, bnd, m8, e4, eb, ptr, col, val, col_offset, temps, keys,
      world, rank, ub, cnt, xn, lb_local, top1_row, top1_key, overflow, lb_all, packet, pdl, 0, st);
}

extern "C" int glm53_c12_head_coarse_part2_cuda(
    const void* x, int m, int V, int K,
    const void* m8, const void* e4, const void* eb, const int* ptr, const int* col, const void* val,
    long long col_offset, const float* temps, const unsigned long long* keys,
    int world, int rank,
    const float* ub, const float* lb_all, float* glb, const float* lb_local, const int* top1_row,
    int* cand, int* cnt, int* overflow,
    float* part_v, int* part_i, float* packet, cudaStream_t st) {
  if (m < 1 || m > 32 || V < 1 || V % 8 != 0 || K < 256 || K % 256 != 0 || world < 1 || rank < 0 || rank >= world)
    return int(cudaErrorInvalidValue);
  const __nv_bfloat16* xx = (const __nv_bfloat16*)x;
  const C12View w{(const uint8_t*)m8, (const uint8_t*)e4, (const uint8_t*)eb, ptr, col, (const uint16_t*)val, V, K};
  if (lb_all) c12_head_global_lb_kernel<<<1, 32, 0, st>>>(lb_all, world, m, glb, overflow);
  c6_head_filter_kernel<<<dim3((V + 255) / 256, m), 256, 0, st>>>(
      ub, lb_all ? glb : lb_local, V, m, cand, cnt, overflow);
  c12_head_rescore_part_kernel<false><<<dim3(C6_RESCORE_NB, m), 256, 0, st>>>(xx, w, m, col_offset, temps, keys, cand, cnt, overflow, part_v, part_i, ds41_head4::View{}, nullptr, nullptr);
  c12_head_rescore_fin_kernel<<<m, 32, 0, st>>>(part_v, part_i, C6_RESCORE_NB, lb_local, top1_row, overflow, m, rank, col_offset, packet);
  c12_head_fallback_part_kernel<<<dim3(C6_FALLBACK_NB, m), 256, 0, st>>>(xx, w, m, col_offset, temps, keys, overflow, part_v, part_i);
  c12_head_fallback_fin_kernel<<<m, 32, 0, st>>>(part_v, part_i, C6_FALLBACK_NB, overflow, m, rank, col_offset, packet);
  return int(cudaGetLastError());
}

extern "C" int ds41_head_coarse_finish(
    const void* codes, const float* bnd, const void* dir, const float* xn, void* scratch,
    const void* x, int m, int V, int K,
    const void* m8, const void* e4, const void* eb, const int* ptr, const int* col, const void* val,
    long long col_offset, const float* temps, const unsigned long long* keys,
    int world, int rank,
    const float* ub, const float* lb_all, float* glb, const float* lb_local, const int* top1_row,
    int* cand, int* cnt, int* overflow,
    float* part_v, int* part_i, float* packet, cudaStream_t st, int* residual = nullptr, int tail16 = 0) {
  if (tail16 && (!codes || !residual)) return int(cudaErrorInvalidValue);
  if (!codes) {
    return glm53_c12_head_coarse_part2_cuda(x, m, V, K, m8, e4, eb, ptr, col, val,
        col_offset, temps, keys, world, rank, ub, lb_all, glb, lb_local, top1_row,
        cand, cnt, overflow, part_v, part_i, packet, st);
  }
  if (m < 1 || m > 32 || V < 128 || V % 128 || V > 65536 || K != ds41_head4::K ||
      world < 1 || rank < 0 || rank >= world || !xn || !bnd || !dir || !scratch)
    return int(cudaErrorInvalidValue);
  // With eager prep, use the completed int8 buffer. Otherwise the
  // m*K half inputs are now free for the standalone quantizer.
  auto* q = residual ? residual : static_cast<int*>(scratch);
  auto* z = reinterpret_cast<float4*>(q+m*K/4);
  ds41_head4::View view{static_cast<const unsigned*>(codes)+V*K/8,
      reinterpret_cast<const float2*>(bnd)+(tail16 ? 1 : 3)*V, q, z};
  const __nv_bfloat16* xx = (const __nv_bfloat16*)x;
  const C12View w{(const uint8_t*)m8, (const uint8_t*)e4, (const uint8_t*)eb, ptr, col, (const uint16_t*)val, V, K};
  if (lb_all) c12_head_global_lb_kernel<<<1, 32, 0, st>>>(lb_all, world, m, glb, overflow);
  const float* lower = lb_all ? glb : lb_local;
  if (!residual)
    ds41_head4::quant<<<m, 256, 0, st>>>(xx, static_cast<const float4*>(dir),
        reinterpret_cast<const float2*>(xn), q, z);
  ds41_head4::collect<<<dim3((V+255)/256, m), 256, 0, st>>>(ub, lower, V,
      reinterpret_cast<uint16_t*>(cand), cnt);
  constexpr int blocks = 64;
  static_assert(blocks <= C6_FALLBACK_NB);
  c12_head_rescore_part_kernel<true><<<dim3(blocks, m), 256, 0, st>>>(
      xx, w, m, col_offset, temps, keys, cand, cnt, overflow, part_v, part_i, view, ub, lower);
  c12_head_rescore_fin_kernel<<<m, 32, 0, st>>>(part_v, part_i, blocks, lb_local, top1_row, overflow, m, rank, col_offset, packet);
  c12_head_fallback_part_kernel<<<dim3(C6_FALLBACK_NB, m), 256, 0, st>>>(xx, w, m, col_offset, temps, keys, overflow, part_v, part_i);
  c12_head_fallback_fin_kernel<<<m, 32, 0, st>>>(part_v, part_i, C6_FALLBACK_NB, overflow, m, rank, col_offset, packet);
  return int(cudaGetLastError());
}
