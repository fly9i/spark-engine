// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// nvcc -std=c++17 -O3 --fmad=false -arch=sm_121a tests/gumbel_bounds.cu -o /tmp/gumbel_bounds
// Compile independently. Instrument the production filter, without trying
// to find real seeds mapping to a particular 53-bit midpoint.
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>
#include "../shim/gumbel.cuh"
using U64 = unsigned long long;
static constexpr U64 N = 1ULL << 53;
static constexpr int START = 12288;
static constexpr int R = 32;
#define CHECK(x) do { cudaError_t e_ = static_cast<cudaError_t>(x); \
  if (e_ != cudaSuccess) { fprintf(stderr, "line %d %s\n", __LINE__, cudaGetErrorString(e_)); exit(3); } } while (0)

__device__ float target(U64 m, float t) {
  if (!(t > 0)) return 0;
  double r = ((double)m + 0.5) * (1.0 / 9007199254740992.0);
  return (float)(-(double)t * log(-log1p(-r)));
}
__device__ float legacy(U64 m, float t) {
  if (!(t > 0)) return 0;
  float e;
  if (m < N/2) e = -log1pf(-(((float)m + 0.5f) * 1.1102230246251565e-16f));
  else e = -logf(((float)(N-m) - 0.5f) * 1.1102230246251565e-16f);
  return -t * logf(e);
}
__device__ U64 injected(U64 key, long long id) {
  return id == START ? N - key - 1 : N/2;
}
__device__ float test_exact(U64 key, long long id, float t) {
  return key < 8 ? target(injected(key,id),t) : gumbel_exact(key,id,t);
}
template<bool Screen = true>
__device__ float test_estimate(U64 key, long long id, float t) {
  if (!(t > 0)) return 0;
  if (key >= 8) return gumbel_estimate<Screen>(key,id,t);
  return gumbel_estimate_bits<Screen>(injected(key,id),t);
}
#define gumbel_exact test_exact
#define gumbel_estimate test_estimate
#include "../shim/sampling.cu"
#undef gumbel_estimate
#undef gumbel_exact

// The sampled token and the FP32 winning score must match a full scan.
__global__ void oracle(const float* x, int width, const U64* keys, const float* ts, float* packet) {
  int r = blockIdx.x, i = threadIdx.x;
  __shared__ int ii[256];
  __shared__ float vv[256];
  int id = 0x7fffffff;
  float v = -CUDART_INF_F;
  for (int c=i; c<width; c+=256) {
    float score = x[r*width+c] + test_exact(keys[r],START+c,ts[r]);
    if (id == 0x7fffffff || gumbel_better(score,c,v,id)) { v=score; id=c; }
  }
  ii[i]=id; vv[i]=v; __syncthreads();
  if (i == 0) {
    for (int j=1;j<256;++j) {
      if (ii[j]!=0x7fffffff && gumbel_better(vv[j],ii[j],v,id)) {v=vv[j];id=ii[j];}
    }
    packet[r*2]=v; packet[r*2+1]=(float)(id+START);
  }
}

__global__ void check_bits(unsigned count, unsigned* err) {
  unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i>=count)return;
  unsigned j=i>>3;
  U64 m;
  switch (i&7) {
    case 0: m=N-1-j; break;
    case 1: m=j; break;
    case 2: m=N/2+j; break;
    case 3: m=N/2-j-1; break;
    case 4: m=N-1-(1ULL<<(j%52))-(j/52); break;
    case 5: m=(1ULL<<(j%52))+(j/52); break;
    default: m=glm53_mix64(i)>>11; break;
  }
  // Compare before and after addition, including cancellation.
  const float temperatures[]={0x1p-140f, 0x1p-40f, 0.2f, 0.6f, 1.f, 1.2f, 4.f, 0x1p40f};
  for(float t : temperatures) {
    float ref=target(m,t), prev=legacy(m,t);
    float z=gumbel_estimate_bits<true>(m,t);
    if (__float_as_uint(prev)!=__float_as_uint(gumbel_estimate_bits<false>(m,t)))
      atomicAdd(err+1,1u);
    if (isfinite(prev) && (!isfinite(ref) || fabsf(prev-ref)>t*1e-4f+1e-5f*fabsf(prev))) {
      atomicAdd(err+2,1u);
      if(t==1.f)atomicAdd(err+3,1u);
    }
    if (!isfinite(z)) {
      if (z!=ref) atomicAdd(err,1u);
      continue;
    }
    float logits[] = {0.f,-ref,-prev,(int(i%293)-146)*t};
    for(float l : logits) {
      float s=l+z, v=l+ref, eps=gumbel_radius(t,s);
      if (!(v>=s-eps && v<=s+eps)) atomicAdd(err,1u);
    }
  }
}

template<typename T> T* alloc(size_t n) {
  T* p=nullptr;
  CHECK(cudaMalloc(&p,n*sizeof(T)));
  return p;
}

int main(int argc,char** argv) {
  unsigned count=argc>1?unsigned(atoi(argv[1])):1u<<25;
  if(!count || count>(1u<<26))return 4;
  auto counters=alloc<unsigned>(4);
  CHECK(cudaMemset(counters,0,4*sizeof(unsigned)));
  check_bits<<<(count+255)/256,256>>>(count,counters);
  CHECK(cudaGetLastError());
  unsigned errs[4];
  CHECK(cudaMemcpy(errs,counters,sizeof(errs),cudaMemcpyDeviceToHost));
  printf("mantissas %u temperatures 8 new failures %u draft changes %u legacy outside %u single %u\n",
          count,errs[0],errs[1],errs[2],errs[3]);
  CHECK(cudaFree(counters));
  auto t=alloc<float>(R);
  auto keys=alloc<U64>(R);
  auto score=alloc<float>(R*32);
  auto id=alloc<int>(R*32);
  auto ref=alloc<float>(2*R), out=alloc<float>(2*R);
  U64 hk[R]; float ht[R];
  for(int r=0;r<R;r++){
    hk[r]=r<8 ? r : 991u*(r+1);
    ht[r]=r<8 ? 1.f : r==8 ? -1.f : r==9 ? 0.f : r==10 ? 0x1p-140f : r*0.0625f;
  }
  CHECK(cudaMemcpy(t,ht,sizeof(ht),cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(keys,hk,sizeof(hk),cudaMemcpyHostToDevice));
  unsigned changed=0,pairs=0;
  for(int width:{2,63,255,256,257,8192,129280}){
    std::vector<float>x(R*width);
    for(int r=0;r<R;r++){
      float* p=x.data()+r*width;
      for(int j=0;j<width;j++)p[j]=r<8 ? -80.f : float((17*r+271*j)%135-66)*.25f;
      if(r<8){ p[0]=r==0?3.7f:3.58473f; p[1]=-0.3705f; }
      if(r==8 || r==9){p[0]=32.f;p[1]=32.f;}
      if(r==10)for(int j=0;j<width;j++)p[j]=0.f;
      if(r==11)p[width-1]=INFINITY;
      if(r==12)p[0]=NAN;
      if(r==13)for(int j=0;j<width;j++)p[j]=-INFINITY;
    }
    auto vals=alloc<float>(x.size());
    CHECK(cudaMemcpy(vals,x.data(),x.size()*4,cudaMemcpyHostToDevice));
    oracle<<<R,256>>>(vals,width,keys,t,ref); CHECK(cudaGetLastError());
    for(int blocks:{1,32}){
      if(blocks==32) {
        CHECK(glm53_gumbel_argmax_packet_cuda(vals,R,width,START,t,keys,score,id,out,1,0,0));
      } else {
        gumbel_argmax_part<<<dim3(1,R),256>>>(vals,width,START,t,keys,score,id);
        gumbel_argmax_packet<<<1,256>>>(score,id,1,R,1,0,START,out);
        CHECK(cudaGetLastError());
      }
      uint32_t a[2*R],b[2*R];
      CHECK(cudaMemcpy(a,ref,sizeof a,cudaMemcpyDeviceToHost));
      CHECK(cudaMemcpy(b,out,sizeof b,cudaMemcpyDeviceToHost));
      for(int r=0;r<R;r++){
        ++pairs;
        if (a[r*2]!=b[r*2] || a[r*2+1]!=b[r*2+1]) {
          if(changed<8)printf("mismatch width=%d blocks=%d row=%d value %08x/%08x token %08x/%08x\n",
            width,blocks,r,a[r*2],b[r*2],a[r*2+1],b[r*2+1]);
          ++changed;
        }
      }
    }
    CHECK(cudaFree(vals));
  }
  printf("score and token pairs %u changed %u\n",pairs,changed);
  CHECK(cudaFree(t)); CHECK(cudaFree(keys)); CHECK(cudaFree(score)); CHECK(cudaFree(id));
  CHECK(cudaFree(ref)); CHECK(cudaFree(out));
  return !!(changed||errs[0]||errs[1]||errs[2]==0);
}
