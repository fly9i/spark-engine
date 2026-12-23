// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// DeepSeek-V4.1-Flash decode kernels (docs/07 D4): weights in the checkpoint formats, read once per call.
//
// The official GEMMs (inference/kernel.py fp8_gemm / fp4_gemm) multiply FP8 (or FP4) operands, sum each 32-wide K block
// in FP32 and apply the two power-of-two block scales. A power-of-two factor scales exactly, so dequantizing both
// operands on the fly and accumulating products in FP32 gives the same values except the order in which the K blocks
// are summed (L1). The activation is quantized beforehand (ds41_act_quant, UE8M0 per 32) like act_quant.
//
// ds41_fp8_gemv: W E4M3 [n, k] row-major, scales E8M0 [ceil(n/32), k/32]; y[m, n] = x[m, :] . W[n, :]^T (m <= 8).
// ds41_mxfp4_gemv: W E2M1 pairs [n, k/2] (low nibble first), scales E8M0 [n, k/32]; same contract.
// One warp per output row; every lane reads 16 bytes per step (16 FP8 or 32 FP4 values: always inside one scale block).
#include "ds41_pdl.cuh"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cstdint>
#include <cstdlib>

#ifndef FP8_U
#define FP8_U 4
#endif
namespace {
__device__ __forceinline__ float e8m0(uint8_t b){return __uint_as_float((unsigned)b<<23);}   // 2^(b-127)
__device__ __constant__ float FP4[16]={0.f,.5f,1.f,1.5f,2.f,3.f,4.f,6.f,-0.f,-.5f,-1.f,-1.5f,-2.f,-3.f,-4.f,-6.f};

// xs: elements between input rows; rpg > 0: grouped (block-diagonal) weight, row `row` reads input group row / rpg
// (the group's k elements at offset (row / rpg) * k of the input row): wo_a's groups in one launch
template<int M>
__global__ void fp8_gemv(const __nv_bfloat16* __restrict__ x,const uint8_t* __restrict__ w,const uint8_t* __restrict__ ws,
                         float* __restrict__ y,int m,int n,int k,int xs,int rpg){
  pdl_entry();
  const int lane=threadIdx.x&31,row=blockIdx.x*(blockDim.x>>5)+(threadIdx.x>>5);
  if(row>=n)return;
  const uint8_t* wr=w+(long long)row*k;const uint8_t* sr=ws+(long long)(row>>5)*(k>>5);
  float acc[M];
  #pragma unroll
  for(int r=0;r<M;++r)acc[r]=0.f;
  // FP8_U independent 16-byte loads per lane in flight (columns c, c + 512, ...)
  constexpr int U=FP8_U;
  for(int c0=lane*16;c0<k;c0+=512*U){
    uint4 p[U];float s[U];bool ok[U];
    #pragma unroll
    for(int u=0;u<U;++u){const int c=c0+u*512;ok[u]=c<k;if(ok[u]){p[u]=__ldg(reinterpret_cast<const uint4*>(wr+c));s[u]=e8m0(__ldg(sr+(c>>5)));}}
    #pragma unroll
    for(int u=0;u<U;++u){
      if(!ok[u])continue;
      const int c=c0+u*512;
      const uint8_t* b=reinterpret_cast<const uint8_t*>(&p[u]);
      float wv[16];
      #pragma unroll
      for(int j=0;j<16;j+=2){
        __nv_fp8x2_storage_t two=(__nv_fp8x2_storage_t)(b[j]|(b[j+1]<<8));
        const __half2_raw h=__nv_cvt_fp8x2_to_halfraw2(two,__NV_E4M3);
        const float2 f=__half22float2(*reinterpret_cast<const __half2*>(&h));
        wv[j]=f.x*s[u];wv[j+1]=f.y*s[u];
      }
      #pragma unroll
      for(int r=0;r<M;++r){
        if(r<m){
          const __nv_bfloat16* xr=x+(long long)r*xs+(rpg?(long long)(row/rpg)*k:0)+c;
          #pragma unroll
          for(int j=0;j<16;++j)acc[r]=__fmaf_rn(__bfloat162float(xr[j]),wv[j],acc[r]);
        }
      }
    }
  }
  #pragma unroll
  for(int r=0;r<M;++r){
    float v=acc[r];
    for(int o=16;o;o>>=1)v+=__shfl_down_sync(0xffffffffu,v,o);
    if(lane==0&&r<m)y[(long long)r*n+row]=v;
  }
}

template<int M>
__global__ void mxfp4_gemv(const __nv_bfloat16* __restrict__ x,const uint8_t* __restrict__ w,const uint8_t* __restrict__ ws,
                           float* __restrict__ y,int m,int n,int k){
  const int lane=threadIdx.x&31,row=blockIdx.x*(blockDim.x>>5)+(threadIdx.x>>5);
  if(row>=n)return;
  const uint8_t* wr=w+(long long)row*(k>>1);const uint8_t* sr=ws+(long long)row*(k>>5);
  float acc[M];
  #pragma unroll
  for(int r=0;r<M;++r)acc[r]=0.f;
  for(int c=lane*32;c<k;c+=1024){
    const uint4 p=*reinterpret_cast<const uint4*>(wr+(c>>1));
    const float s=e8m0(sr[c>>5]);
    const uint8_t* b=reinterpret_cast<const uint8_t*>(&p);
    float wv[32];
    #pragma unroll
    for(int j=0;j<16;++j){   // hardware E2M1x2 -> FP16x2 (low nibble first), exact
      const __half2_raw h=__nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)b[j],__NV_E2M1);
      const float2 f=__half22float2(*reinterpret_cast<const __half2*>(&h));
      wv[2*j]=f.x*s;wv[2*j+1]=f.y*s;
    }
    #pragma unroll
    for(int r=0;r<M;++r){
      if(r<m){
        const __nv_bfloat16* xr=x+(long long)r*k+c;
        #pragma unroll
        for(int j=0;j<32;++j)acc[r]=__fmaf_rn(__bfloat162float(xr[j]),wv[j],acc[r]);
      }
    }
  }
  #pragma unroll
  for(int r=0;r<M;++r){
    float v=acc[r];
    for(int o=16;o;o>>=1)v+=__shfl_down_sync(0xffffffffu,v,o);
    if(lane==0&&r<m)y[(long long)r*n+row]=v;
  }
}

// bf16_gemv: W BF16 [n, k], y[m, n] FP32 = x[m, :] . W[n, :] (x BF16, m <= 8): exact products, FP32 sums, i.e. the
// official FP32 head (x.float() @ W.float()) up to summation order, without materializing W in FP32.
template<int M>
__global__ void bf16_gemv(const __nv_bfloat16* __restrict__ x,const __nv_bfloat16* __restrict__ w,float* __restrict__ y,int m,int n,int k){
  pdl_entry();
  const int lane=threadIdx.x&31,row=blockIdx.x*(blockDim.x>>5)+(threadIdx.x>>5);
  if(row>=n)return;
  const __nv_bfloat16* wr=w+(long long)row*k;
  float acc[M];
  #pragma unroll
  for(int r=0;r<M;++r)acc[r]=0.f;
  for(int c=lane*8;c<k;c+=256){
    const uint4 p=*reinterpret_cast<const uint4*>(wr+c);
    const __nv_bfloat162* b=reinterpret_cast<const __nv_bfloat162*>(&p);
    float wv[8];
    #pragma unroll
    for(int j=0;j<4;++j){const float2 f=__bfloat1622float2(b[j]);wv[2*j]=f.x;wv[2*j+1]=f.y;}
    #pragma unroll
    for(int r=0;r<M;++r){
      if(r<m){
        const uint4 xp=*reinterpret_cast<const uint4*>(x+(long long)r*k+c);
        const __nv_bfloat162* xb=reinterpret_cast<const __nv_bfloat162*>(&xp);
        #pragma unroll
        for(int j=0;j<4;++j){const float2 f=__bfloat1622float2(xb[j]);acc[r]=__fmaf_rn(f.x,wv[2*j],acc[r]);acc[r]=__fmaf_rn(f.y,wv[2*j+1],acc[r]);}
      }
    }
  }
  #pragma unroll
  for(int r=0;r<M;++r){
    float v=acc[r];
    for(int o=16;o;o>>=1)v+=__shfl_down_sync(0xffffffffu,v,o);
    if(lane==0&&r<m)y[(long long)r*n+row]=v;
  }
}

// act_quant inplace (kernel.py, UE8M0 scales per 32): x BF16 [rows, k] -> quantized-dequantized BF16 out.
__global__ void act_quant32(const __nv_bfloat16* __restrict__ x,__nv_bfloat16* __restrict__ out,long long blocks){
  pdl_entry();
  const long long b=(long long)blockIdx.x*(blockDim.x>>5)+(threadIdx.x>>5);
  const int lane=threadIdx.x&31;
  if(b>=blocks)return;
  const float v=__bfloat162float(x[b*32+lane]);
  float a=fabsf(v);
  for(int o=16;o;o>>=1)a=fmaxf(a,__shfl_xor_sync(0xffffffffu,a,o));
  a=fmaxf(a,1e-4f);
  const float t=a*(1.0f/448.0f);
  const unsigned bits=__float_as_uint(t);
  const int e=(int)((bits>>23)&0xFF)-127+((bits&0x7FFFFF)!=0);
  const float s=__uint_as_float((unsigned)(e+127)<<23);
  const float q=fminf(fmaxf(v/s,-448.f),448.f);
  const __nv_fp8_e4m3 f8(q);
  out[b*32+lane]=__float2bfloat16(float(f8)*s);
}

// ds41_fp8_mm (prefill, m > 8): same contract as ds41_fp8_gemv with BF16 MMA (m16n8k16, FP32 accumulation). E4M3 and
// the act-quantized activations are exact in BF16 and the scales are powers of two, so every product is exact (L1 vs
// the dequantize + FP32 reference). CTA: 64 rows x 128 columns, 4 warps of 32 columns (4 n8 tiles), 4 m16 tiles. The
// lane's fragment k mapping: physical k = 64 s + 16 q + 4 i + {0..3} (q = lane % 4, substep i) for A and B alike, so a
// lane reads 16 contiguous weight bytes (inside one 32-wide scale block) per 64-k step. Grid x = row tiles (fastest:
// CTAs sharing a weight tile run together), y = column tiles.
__device__ __forceinline__ void mma16816(float* c,uint32_t a0,uint32_t a1,uint32_t a2,uint32_t a3,uint32_t b0,uint32_t b1){
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               :"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
}
// two E4M3 bytes (low byte = lower k) times a power of two -> BF16x2
__device__ __forceinline__ uint32_t e4m3x2_bf16(uint16_t two,float s){
  const __half2_raw h=__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)two,__NV_E4M3);
  const float2 f=__half22float2(*reinterpret_cast<const __half2*>(&h));
  __nv_bfloat162 r=__floats2bfloat162_rn(f.x*s,f.y*s);
  return *reinterpret_cast<uint32_t*>(&r);
}
// B16: BF16 output (the FP32 sum rounded to nearest even, as converting it); xs / ys: input / output row strides
// (elements); grid z: groups of a grouped weight (group z: input elements [z k, +k) of each row, weight rows [z n, +n),
// output columns [z n, +n))
template<bool B16>
__global__ __launch_bounds__(128) void fp8_mm(const __nv_bfloat16* __restrict__ x,const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ ws,void* __restrict__ yv,int m,int n,int k,int xs,int ys){
  const int lane=threadIdx.x&31,warp=threadIdx.x>>5,g=lane>>2,q=lane&3;
  x+=(long long)blockIdx.z*k;w+=(long long)blockIdx.z*n*k;ws+=(long long)blockIdx.z*(n>>5)*(k>>5);
  const long long y0=(long long)blockIdx.z*n;
  const int r0=blockIdx.x*64,n0=blockIdx.y*128+warp*32;
  const uint8_t* wr[4];const uint8_t* sr[4];bool nok[4];
  for(int t=0;t<4;++t){
    const int row=n0+8*t+g;nok[t]=row<n;const int rr=nok[t]?row:0;
    wr[t]=w+(long long)rr*k+q*16;sr[t]=ws+(long long)(rr>>5)*(k>>5);
  }
  const __nv_bfloat16* xr[4][2];
  for(int mt=0;mt<4;++mt)for(int hh=0;hh<2;++hh){const int r=r0+mt*16+hh*8+g;xr[mt][hh]=x+(long long)(r<m?r:0)*xs+q*16;}
  float acc[4][4][4];
  for(int a=0;a<4;++a)for(int b=0;b<4;++b)for(int c=0;c<4;++c)acc[a][b][c]=0.f;
  for(int s=0;s<k/64;++s){
    uint4 bw[4];float sc[4];
    for(int t=0;t<4;++t){bw[t]=__ldg(reinterpret_cast<const uint4*>(wr[t]+s*64));sc[t]=e8m0(__ldg(sr[t]+((s*64+q*16)>>5)));}
#pragma unroll
    for(int i=0;i<4;++i){
      uint2 a[4][2];
      for(int mt=0;mt<4;++mt)for(int hh=0;hh<2;++hh)a[mt][hh]=__ldg(reinterpret_cast<const uint2*>(xr[mt][hh]+s*64+4*i));
#pragma unroll
      for(int t=0;t<4;++t){
        const uint8_t* b=reinterpret_cast<const uint8_t*>(&bw[t]);
        const uint32_t b0=e4m3x2_bf16((uint16_t)(b[4*i]|(b[4*i+1]<<8)),sc[t]),b1=e4m3x2_bf16((uint16_t)(b[4*i+2]|(b[4*i+3]<<8)),sc[t]);
        for(int mt=0;mt<4;++mt)mma16816(acc[mt][t],a[mt][0].x,a[mt][1].x,a[mt][0].y,a[mt][1].y,b0,b1);
      }
    }
  }
  for(int mt=0;mt<4;++mt)for(int hh=0;hh<2;++hh){
    const int r=r0+mt*16+hh*8+g;if(r>=m)continue;
    for(int t=0;t<4;++t){
      const int c=n0+8*t+2*q;if(!nok[t])continue;
      if(B16)*reinterpret_cast<__nv_bfloat162*>((__nv_bfloat16*)yv+y0+(long long)r*ys+c)=__floats2bfloat162_rn(acc[mt][t][hh*2],acc[mt][t][hh*2+1]);
      else *reinterpret_cast<float2*>((float*)yv+y0+(long long)r*ys+c)=make_float2(acc[mt][t][hh*2],acc[mt][t][hh*2+1]);
    }
  }
}

// ---- Batch 1B: Tiled SMEM W8A16 wo_a (fp8_mm_v2) + optional fused MXFP8 (oa_q, oa_s) epilogue ----
// Bitwise identical to fp8_mm (same physical k = 64*s + 16*q + 4*i + {0..3} MMA sequence and e4m3x2_bf16 unpack).
// 256 threads (WMW=2 row halves x WNW=4 col quarters), BN=128, BK=64, NS=2 double-buffered swizzled SMEM:
//   BM=64  -> 48 KB SMEM (2 CTAs/SM), BM=128 -> 64 KB SMEM (1 CTA/SM, 2x higher compute/unpack ratio).
__device__ __forceinline__ void cpa16_mm(void* dst, const void* src, bool valid) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"((unsigned)__cvta_generic_to_shared(dst)), "l"(src), "r"(valid ? 16 : 0));
}
__device__ __forceinline__ int swz64(int r, int c8) { return r * 64 + ((c8 ^ (r & 7)) * 8); }
__device__ __forceinline__ uint32_t aq_scale_mm(float amax) {
  amax = fmaxf(amax, 1e-4f);
  const unsigned bits = __float_as_uint(amax * (1.0f / 448.0f));
  return (unsigned)((int)((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0));
}
__device__ __forceinline__ uint8_t aq_byte_mm(float v, uint32_t e) {
  const float s = __uint_as_float(e << 23);
  const __nv_fp8_e4m3 f8(fminf(fmaxf(v / s, -448.f), 448.f));
  return f8.__x;
}
template<int BM, bool Q8OUT>
__global__ __launch_bounds__(256, BM == 64 ? 2 : 1) void fp8_mm_v2(
    const __nv_bfloat16* __restrict__ x, const uint8_t* __restrict__ w, const uint8_t* __restrict__ ws,
    void* __restrict__ yv, uint8_t* __restrict__ ysc, int m, int n, int k, int xs, int ys, int panel) {
  pdl_entry();
  constexpr int MT = (BM / 2) / 16;   // 2 for BM=64, 4 for BM=128
  extern __shared__ __align__(16) __nv_bfloat16 smem_v2[];
  __nv_bfloat16* const sa0 = smem_v2;                      // [2][BM * 64]
  __nv_bfloat16* const sb0 = smem_v2 + 2 * BM * 64;        // [2][128 * 64]
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, q = lane & 3;
  const int wm = warp >> 2, wn = warp & 3;
  // CTA panel swizzle along N (panel consecutive N-tiles share L2 A-tiles)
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
  const int gz = blockIdx.z;
  x += (long long)gz * k; w += (long long)gz * n * k; ws += (long long)gz * (n >> 5) * (k >> 5);
  const long long y0 = (long long)gz * n;
  const int r0 = bx * BM, n0_cta = by * 128, n0 = n0_cta + wn * 32;
  const int nk = k / 64;

  // Cooperative B prefetch pointers: 256 threads -> 128 rows x 2 halves of 32 FP8 bytes (1 E8M0 scale per thread!)
  const int wr = tid >> 1, wh = tid & 1;
  const int gn_row = n0_cta + wr;
  const int gr = gn_row < n ? gn_row : 0;
  const uint8_t* const wp = w + (long long)gr * k + wh * 32;
  const uint8_t* const sp = ws + (long long)(gr >> 5) * (k >> 5) + wh;

  auto load_a = [&](int stage, int s) {
    __nv_bfloat16* sa = sa0 + stage * (BM * 64);
    const int k0 = s * 64;
    // BM * 64 BF16 = BM * 8 chunks of 16 bytes (BM=64 -> 2/thread, BM=128 -> 4/thread)
#pragma unroll
    for (int j = 0; j < (BM * 8) / 256; ++j) {
      const int idx = tid + j * 256;
      const int r = idx >> 3, c8 = idx & 7;
      const int gm_r = r0 + r;
      cpa16_mm(&sa[swz64(r, c8)], x + (long long)(gm_r < m ? gm_r : 0) * xs + k0 + c8 * 8, gm_r < m);
    }
  };
  auto fetch_b = [&](int s, uint4& w0, uint4& w1, float& sc) {
    const int k0 = s * 64;
    w0 = __ldg(reinterpret_cast<const uint4*>(wp + k0));
    w1 = __ldg(reinterpret_cast<const uint4*>(wp + k0 + 16));
    sc = e8m0(__ldg(sp + s * 2));
  };
  auto unpack_b = [&](int stage, uint4 w0, uint4 w1, float sc) {
    __nv_bfloat16* sb = sb0 + stage * (128 * 64);
    const uint32_t v0 = e4m3x2_bf16((uint16_t)(w0.x & 0xFFFFu), sc), v1 = e4m3x2_bf16((uint16_t)(w0.x >> 16), sc);
    const uint32_t v2 = e4m3x2_bf16((uint16_t)(w0.y & 0xFFFFu), sc), v3 = e4m3x2_bf16((uint16_t)(w0.y >> 16), sc);
    *reinterpret_cast<uint4*>(&sb[swz64(wr, wh * 4 + 0)]) = make_uint4(v0, v1, v2, v3);
    const uint32_t v4 = e4m3x2_bf16((uint16_t)(w0.z & 0xFFFFu), sc), v5 = e4m3x2_bf16((uint16_t)(w0.z >> 16), sc);
    const uint32_t v6 = e4m3x2_bf16((uint16_t)(w0.w & 0xFFFFu), sc), v7 = e4m3x2_bf16((uint16_t)(w0.w >> 16), sc);
    *reinterpret_cast<uint4*>(&sb[swz64(wr, wh * 4 + 1)]) = make_uint4(v4, v5, v6, v7);
    const uint32_t u0 = e4m3x2_bf16((uint16_t)(w1.x & 0xFFFFu), sc), u1 = e4m3x2_bf16((uint16_t)(w1.x >> 16), sc);
    const uint32_t u2 = e4m3x2_bf16((uint16_t)(w1.y & 0xFFFFu), sc), u3 = e4m3x2_bf16((uint16_t)(w1.y >> 16), sc);
    *reinterpret_cast<uint4*>(&sb[swz64(wr, wh * 4 + 2)]) = make_uint4(u0, u1, u2, u3);
    const uint32_t u4 = e4m3x2_bf16((uint16_t)(w1.z & 0xFFFFu), sc), u5 = e4m3x2_bf16((uint16_t)(w1.z >> 16), sc);
    const uint32_t u6 = e4m3x2_bf16((uint16_t)(w1.w & 0xFFFFu), sc), u7 = e4m3x2_bf16((uint16_t)(w1.w >> 16), sc);
    *reinterpret_cast<uint4*>(&sb[swz64(wr, wh * 4 + 3)]) = make_uint4(u4, u5, u6, u7);
  };

  float acc[MT][4][4];
#pragma unroll
  for (int a = 0; a < MT; ++a)
#pragma unroll
    for (int b = 0; b < 4; ++b)
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[a][b][c] = 0.f;

  // Prologue: stage 0 (1 __syncthreads__ per K-step, race-free double buffer)
  uint4 bw0, bw1; float bsc;
  if (nk > 0) {
    load_a(0, 0);
    asm volatile("cp.async.commit_group;\n");
    fetch_b(0, bw0, bw1, bsc);
    unpack_b(0, bw0, bw1, bsc);
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    __syncthreads();
  }
  for (int s = 0; s < nk; ++s) {
    const int cur = s & 1, nxt = cur ^ 1;
    if (s + 1 < nk) {
      load_a(nxt, s + 1);
      asm volatile("cp.async.commit_group;\n");
      fetch_b(s + 1, bw0, bw1, bsc);
    }
    const __nv_bfloat16* sa = sa0 + cur * (BM * 64);
    const __nv_bfloat16* sb = sb0 + cur * (128 * 64);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int c8 = 2 * q + (i >> 1), sub = (i & 1) * 4;
      uint2 a0[MT], a1[MT];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const int r = wm * (BM / 2) + mt * 16 + g;
        a0[mt] = *reinterpret_cast<const uint2*>(&sa[swz64(r, c8) + sub]);
        a1[mt] = *reinterpret_cast<const uint2*>(&sa[swz64(r + 8, c8) + sub]);
      }
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        const int rn = wn * 32 + t * 8 + g;
        const uint2 b01 = *reinterpret_cast<const uint2*>(&sb[swz64(rn, c8) + sub]);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) mma16816(acc[mt][t], a0[mt].x, a1[mt].x, a0[mt].y, a1[mt].y, b01.x, b01.y);
      }
    }
    if (s + 1 < nk) {
      unpack_b(nxt, bw0, bw1, bsc);
      asm volatile("cp.async.wait_group 0;\n" ::: "memory");
      __syncthreads();
    }
  }

  if constexpr (!Q8OUT) {
    __nv_bfloat16* yo = reinterpret_cast<__nv_bfloat16*>(yv);
    for (int mt = 0; mt < MT; ++mt)
      for (int hh = 0; hh < 2; ++hh) {
        const int r = r0 + wm * (BM / 2) + mt * 16 + hh * 8 + g;
        if (r >= m) continue;
        for (int t = 0; t < 4; ++t) {
          const int c = n0 + 8 * t + 2 * q;
          if (n0 + 8 * t >= n) continue;
          *reinterpret_cast<__nv_bfloat162*>(yo + y0 + (long long)r * ys + c) =
              __floats2bfloat162_rn(acc[mt][t][hh * 2], acc[mt][t][hh * 2 + 1]);
        }
      }
  } else {
    uint8_t* yq = reinterpret_cast<uint8_t*>(yv);
    for (int mt = 0; mt < MT; ++mt)
      for (int hh = 0; hh < 2; ++hh) {
        const int r = r0 + wm * (BM / 2) + mt * 16 + hh * 8 + g;
        const bool live = r < m && n0 < n;
        float v[8], amax = 0.f;
#pragma unroll
        for (int t = 0; t < 4; ++t) {
          const __nv_bfloat162 b2 = __floats2bfloat162_rn(acc[mt][t][hh * 2], acc[mt][t][hh * 2 + 1]);
          v[2 * t] = __bfloat162float(__low2bfloat16(b2));
          v[2 * t + 1] = __bfloat162float(__high2bfloat16(b2));
          amax = fmaxf(amax, fmaxf(fabsf(v[2 * t]), fabsf(v[2 * t + 1])));
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        const uint32_t e = aq_scale_mm(amax);
        if (live) {
          uint8_t* qr = yq + y0 + (long long)r * ys + n0 + 2 * q;
#pragma unroll
          for (int t = 0; t < 4; ++t)
            *reinterpret_cast<uint16_t*>(qr + 8 * t) =
                (uint16_t)aq_byte_mm(v[2 * t], e) | ((uint16_t)aq_byte_mm(v[2 * t + 1], e) << 8);
          if (q == 0) ysc[(long long)r * (ys >> 5) + ((y0 + n0) >> 5)] = (uint8_t)e;
        }
      }
  }
}
} // namespace

#define DS41_GEMV(NAME,KERNEL,KALIGN) \
extern "C" int NAME(const void* x,const void* w,const void* ws,float* y,int m,int n,int k,cudaStream_t st){ \
  if(m<1||m>8||k%(KALIGN)!=0)return 1; \
  const int warps=8;dim3 g((n+warps-1)/warps),b(32*warps); \
  const __nv_bfloat16* xx=(const __nv_bfloat16*)x;const uint8_t* ww=(const uint8_t*)w;const uint8_t* ss=(const uint8_t*)ws; \
  switch(m){case 1:KERNEL<1><<<g,b,0,st>>>(xx,ww,ss,y,m,n,k);break;case 2:KERNEL<2><<<g,b,0,st>>>(xx,ww,ss,y,m,n,k);break; \
    case 3:case 4:KERNEL<4><<<g,b,0,st>>>(xx,ww,ss,y,m,n,k);break;default:KERNEL<8><<<g,b,0,st>>>(xx,ww,ss,y,m,n,k);} \
  return (int)cudaGetLastError();}
DS41_GEMV(ds41_mxfp4_gemv,mxfp4_gemv,32)

// y[m, n] = x . W^T for FP8 W [n, k]; xs = input row stride (elements), rpg = rows per group of a grouped weight (0: no
// groups; row reads input elements [(row / rpg) * k, +k) of its input row)
extern "C" int ds41_fp8_gemv_ex(const void* x,const void* w,const void* ws,float* y,int m,int n,int k,int xs,int rpg,cudaStream_t st){
  if(m<1||m>8||k%32!=0||(rpg&&rpg%32))return 1;
  const int warps=8;dim3 g((n+warps-1)/warps),b(32*warps);
  const __nv_bfloat16* xx=(const __nv_bfloat16*)x;const uint8_t* ww=(const uint8_t*)w;const uint8_t* ss=(const uint8_t*)ws;
  switch(m){case 1:pdl_launch(fp8_gemv<1>,g,b,0,st,xx,ww,ss,y,m,n,k,xs,rpg);break;case 2:pdl_launch(fp8_gemv<2>,g,b,0,st,xx,ww,ss,y,m,n,k,xs,rpg);break;
    case 3:case 4:pdl_launch(fp8_gemv<4>,g,b,0,st,xx,ww,ss,y,m,n,k,xs,rpg);break;default:pdl_launch(fp8_gemv<8>,g,b,0,st,xx,ww,ss,y,m,n,k,xs,rpg);}
  return (int)cudaGetLastError();
}
extern "C" int ds41_fp8_gemv(const void* x,const void* w,const void* ws,float* y,int m,int n,int k,cudaStream_t st){
  return ds41_fp8_gemv_ex(x,w,ws,y,m,n,k,k,0,st);
}

extern "C" int ds41_bf16_gemv(const void* x,const void* w,float* y,int m,int n,int k,cudaStream_t st){
  if(m<1||m>8||k%8!=0)return 1;
  const int warps=8;dim3 g((n+warps-1)/warps),b(32*warps);
  const __nv_bfloat16* xx=(const __nv_bfloat16*)x;const __nv_bfloat16* ww=(const __nv_bfloat16*)w;
  switch(m){case 1:pdl_launch(bf16_gemv<1>,g,b,0,st,xx,ww,y,m,n,k);break;case 2:pdl_launch(bf16_gemv<2>,g,b,0,st,xx,ww,y,m,n,k);break;
    case 3:case 4:pdl_launch(bf16_gemv<4>,g,b,0,st,xx,ww,y,m,n,k);break;default:pdl_launch(bf16_gemv<8>,g,b,0,st,xx,ww,y,m,n,k);}
  return (int)cudaGetLastError();
}

extern "C" int ds41_fp8_mm(const void* x,const void* w,const void* ws,float* y,int m,int n,int k,cudaStream_t st){
  if(m<1||k%64!=0||n%8!=0)return 1;
  fp8_mm<false><<<dim3((m+63)/64,(n+127)/128),128,0,st>>>((const __nv_bfloat16*)x,(const uint8_t*)w,(const uint8_t*)ws,y,m,n,k,k,n);
  return (int)cudaGetLastError();
}
// grouped (wo_a): y BF16 [m, groups n] = per group g: x[:, g k .. +k] (row stride xs) . W[g n .. +n]^T, rounded to BF16
// (each output the same MMA sequence as ds41_fp8_mm on that group's contiguous input, then the BF16 conversion)
template<bool Q8OUT>
static int launch_fp8_mm_v2(const void* x,const void* w,const void* ws,void* y,void* ysc,int m,int n,int k,int groups,int xs,int ys,cudaStream_t st){
  static const int bm_env = std::getenv("DS41_WOA_BM") ? std::atoi(std::getenv("DS41_WOA_BM")) : 0;
  static const int panel = std::getenv("DS41_WOA_PANEL") ? std::atoi(std::getenv("DS41_WOA_PANEL")) : 4;
  const bool use128 = bm_env == 128 || (bm_env == 0 && m > 512);
  if (use128) {
    constexpr int SM = 2 * (128 + 128) * 64 * 2;
    static const bool ok = cudaFuncSetAttribute(fp8_mm_v2<128, Q8OUT>, cudaFuncAttributeMaxDynamicSharedMemorySize, SM) == cudaSuccess;
    if (!ok) return 2;
    pdl_launch((fp8_mm_v2<128, Q8OUT>), dim3((m+127)/128,(n+127)/128,groups), dim3(256), SM, st,
               (const __nv_bfloat16*)x,(const uint8_t*)w,(const uint8_t*)ws,y,(uint8_t*)ysc,m,n,k,xs,ys,panel);
  } else {
    constexpr int SM = 2 * (64 + 128) * 64 * 2;
    static const bool ok = cudaFuncSetAttribute(fp8_mm_v2<64, Q8OUT>, cudaFuncAttributeMaxDynamicSharedMemorySize, SM) == cudaSuccess;
    if (!ok) return 2;
    pdl_launch((fp8_mm_v2<64, Q8OUT>), dim3((m+63)/64,(n+127)/128,groups), dim3(256), SM, st,
               (const __nv_bfloat16*)x,(const uint8_t*)w,(const uint8_t*)ws,y,(uint8_t*)ysc,m,n,k,xs,ys,panel);
  }
  return (int)cudaGetLastError();
}
extern "C" int ds41_fp8_mm_grouped_bf16(const void* x,const void* w,const void* ws,void* y,int m,int n,int k,int groups,int xs,cudaStream_t st){
  if(m<1||k%64!=0||n%32!=0||groups<1||xs<groups*k)return 1;
  static const bool v2_on = !(std::getenv("DS41_WOA_V2") && std::getenv("DS41_WOA_V2")[0] == '0');
  if (v2_on && m > 64) {
    int rc = launch_fp8_mm_v2<false>(x, w, ws, y, nullptr, m, n, k, groups, xs, groups*n, st);
    if (rc == 0) return 0;
  }
  fp8_mm<true><<<dim3((m+63)/64,(n+127)/128,groups),128,0,st>>>((const __nv_bfloat16*)x,(const uint8_t*)w,(const uint8_t*)ws,y,m,n,k,xs,groups*n);
  return (int)cudaGetLastError();
}
extern "C" int ds41_fp8_mm_grouped_q8(const void* x,const void* w,const void* ws,void* yq,void* ysc,int m,int n,int k,int groups,int xs,cudaStream_t st){
  if(m<1||k%64!=0||n%32!=0||groups<1||xs<groups*k)return 1;
  return launch_fp8_mm_v2<true>(x, w, ws, yq, ysc, m, n, k, groups, xs, groups*n, st);
}
extern "C" int ds41_fp8_mm_grouped_q8_strided(const void* x,const void* w,const void* ws,void* yq,void* ysc,int m,int n,int k,int groups,int xs,int ys,cudaStream_t st){
  if(m<1||k%64!=0||n%32!=0||groups<1||xs<groups*k||ys<groups*n||ys%32!=0)return 1;
  return launch_fp8_mm_v2<true>(x, w, ws, yq, ysc, m, n, k, groups, xs, ys, st);
}

extern "C" int ds41_act_quant32(const void* x,void* out,long long numel,cudaStream_t st){
  if(numel%32)return 1;const long long blocks=numel/32;
  pdl_launch(act_quant32,dim3((unsigned)((blocks+7)/8)),dim3(256),0,st,(const __nv_bfloat16*)x,(__nv_bfloat16*)out,blocks);
  return (int)cudaGetLastError();
}
extern "C" int ds41_pdl_enabled(){return pdl_on()?1:0;}
