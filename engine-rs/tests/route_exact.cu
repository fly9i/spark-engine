// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Verify the public C entry points in the same libsparkshim.a linked by
// Cargo. Run once with DS41_ROUTE_{BLOCK,PREFILL}=0 and once with both
// set to 1, DS41_ROUTE_REDUX=1. Compile with --fmad=false and no fast math.
// The oracle uses the GPU only for scalar activations. The full-order
// sort, selection, normalization, packet layout and membership are host code.
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

extern "C" {
int ds41_pdl_prefill(int);
int ds41_route(const float*, const float*, int64_t*, float*, int, int, int, float, cudaStream_t);
int ds41_route_vl(const float*, const float*, const float*, const uint8_t*, int64_t*, float*, int, int, int,
                  float, cudaStream_t);
int ds41_route_mirror(const float*, const float*, int64_t*, float*, int, int, int, float, int64_t*,
                      float*, float*, cudaStream_t);
int ds41_route_r32(const float*, const float*, const float*, const uint8_t*, int64_t*, int, int, float, cudaStream_t);
int ds41_r32_unpack(const uint32_t*, int64_t*, uint32_t*, uint32_t*, int, cudaStream_t);
}

#define CHECK(X) do { if (!(X)) { std::fprintf(stderr, "%s:%d check failed: %s\n", __FILE__, __LINE__, #X); std::exit(1); } } while (0)
#define CUDA(X) do { cudaError_t rc_ = (X); if (rc_ != cudaSuccess) { \
  std::fprintf(stderr, "%s:%d CUDA %s: %s\n", __FILE__, __LINE__, #X, cudaGetErrorString(rc_)); std::exit(2); } } while (0)

template<class T> struct Buffer {
  T* p = nullptr;
  std::vector<T> h;
  explicit Buffer(size_t n) : h(n) { CUDA(cudaMalloc(&p, n * sizeof(T))); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  ~Buffer() { CUDA(cudaFree(p)); }
  void put(cudaStream_t s) { CUDA(cudaMemcpyAsync(p,h.data(),h.size()*sizeof(T),cudaMemcpyHostToDevice,s)); }
  void get(cudaStream_t s) { CUDA(cudaMemcpyAsync(h.data(),p,h.size()*sizeof(T),cudaMemcpyDeviceToHost,s)); }
  void clear(cudaStream_t s, int b) { CUDA(cudaMemsetAsync(p,b,h.size()*sizeof(T),s)); }
};

__global__ void scalar_activation(const float* x, float* s, int size) {
  const int i = 256 * blockIdx.x + threadIdx.x;
  if (i < size) {
    float v = x[i];
    s[i] = sqrtf(v > 20.f ? v : log1pf(expf(v)));
  }
}

uint32_t bits(float v) { uint32_t u; std::memcpy(&u, &v, sizeof u); return u; }

int main(int argc, char** argv) {
  bool small = argc == 2 && std::strcmp(argv[1], "small") == 0;
  constexpr int T = 257, E = 384;
  constexpr float scale = 1.5f;
  cudaStream_t st;
  CUDA(cudaStreamCreateWithFlags(&st,cudaStreamNonBlocking));
  Buffer<float> x(T*E), score(T*E), bias(E), visual(E), weight(T*8+1), mirror_w(T*8+1);
  Buffer<int64_t> ids(T*8+1), mirror_i(T*8+1);
  Buffer<uint8_t> mask(T);
  Buffer<uint32_t> packet((T+2)*8+1), seen(12);
  weight.clear(st,0xd7); ids.clear(st,0xd7);
  CHECK(ds41_route(x.p,bias.p,ids.p,weight.p,0,384,6,scale,st)==0);
  CHECK(ds41_route(x.p,bias.p,ids.p,weight.p,1,5,6,scale,st)!=0);
  CHECK(ds41_route_vl(x.p,bias.p,visual.p,mask.p,ids.p,weight.p,1,384,9,scale,st)!=0);
  CHECK(ds41_route_r32(x.p,bias.p,visual.p,nullptr,ids.p,1,1,scale,st)!=0);
  CHECK(ds41_route_r32(x.p,bias.p,nullptr,nullptr,ids.p,2,1,scale,st)!=0);
  CHECK(ds41_route_mirror(x.p,bias.p,ids.p,weight.p,33,384,6,scale,mirror_i.p,mirror_w.p,nullptr,st)!=0);
  weight.get(st); ids.get(st); CUDA(cudaStreamSynchronize(st));
  for (auto v: weight.h) CHECK(bits(v)==0xd7d7d7d7U);
  for (auto v: ids.h) CHECK(uint64_t(v)==0xd7d7d7d7d7d7d7d7ULL);

  int graphs = 0, replays = 0, rows = 0, weights = 0, packets = 0;
  for (int suspend: {0,1}) {
    ds41_pdl_prefill(suspend);
    for (int e: small ? std::vector<int>{7,384} : std::vector<int>{1,6,7,31,32,33,127,383,384}) {
      for (int k: {1,6,8}) {
        if (k>e || (small && k!=6)) continue;
        for (int t: small ? std::vector<int>{3,33} : std::vector<int>{1,2,7,31,32,33,65,257}) {
          for (int mode=0;mode<5;++mode) {
            bool vl=(mode==1 || mode==4), packed=mode>=3, mirror=mode==2;
            if (packed && (e!=384 || k!=6)) continue;
            if (mirror && t>32) continue;
            auto launch = [&] {
              if (packed) {
                CHECK(ds41_route_r32(x.p,bias.p,vl?visual.p:nullptr,vl?mask.p:nullptr,
                      reinterpret_cast<int64_t*>(packet.p),t,t+2,scale,st)==0);
                CHECK(ds41_r32_unpack(packet.p,ids.p,reinterpret_cast<uint32_t*>(weight.p),seen.p,t,st)==0);
              } else if (vl) {
                CHECK(ds41_route_vl(x.p,bias.p,visual.p,mask.p,ids.p,weight.p,t,e,k,scale,st)==0);
              } else if (mirror) {
                CHECK(ds41_route_mirror(x.p,bias.p,ids.p,weight.p,t,e,k,scale,mirror_i.p,mirror_w.p,nullptr,st)==0);
              } else {
                CHECK(ds41_route(x.p,bias.p,ids.p,weight.p,t,e,k,scale,st)==0);
              }
            };
            cudaGraph_t g;
            cudaGraphExec_t exec;
            CUDA(cudaStreamBeginCapture(st,cudaStreamCaptureModeThreadLocal));
            launch();
            CUDA(cudaStreamEndCapture(st,&g));
            CUDA(cudaGraphInstantiate(&exec,g,0));
            ++graphs;
            for (int phase=0;phase<6;++phase) {
              // Reuse every pointer across the six replays. In particular
              // the valid peak distance straddles the 23-bit boundary.
              for (int j=0;j<e;++j) {
                float b=float((19*j+17)%31-15)*0.03125f;
                if (phase==1) b=0.f;
                if (phase==2) b=j%31==0 ? NAN : (j%7==4 ? -INFINITY : b);
                if (phase==3) b=NAN;
                if (phase==4) b=j==e-1?2.f:std::nextafter(1.f,j%2?2.f:0.f);
                if (phase==5) b=j%3 ? -10000.f : 10000.f;
                bias.h[j]=b;
                visual.h[j]=phase==3 ? -INFINITY : float((37*j+47)%19-9)*0.125f;
              }
              for (int i=0;i<t;++i) {
                mask.h[i]=(i+phase)%2;
                for (int j=0;j<e;++j) {
                  float z=(float((i*787+j*101+phase)%607)-303.f)*0.125f;
                  if (phase==1) z=(i%2 ? -100.f : 20.f);
                  if (phase==4) z=-INFINITY;
                  if (phase==2 && j==i%e) z=i%2 ? INFINITY : NAN;
                  x.h[i*e+j]=z;
                }
              }
              x.put(st); bias.put(st); visual.put(st); mask.put(st);
              score.clear(st,0); ids.clear(st,0xd7); weight.clear(st,0xd7);
              if (mirror) { mirror_i.clear(st,0xd7); mirror_w.clear(st,0xd7); }
              if (packed) { packet.clear(st,0xd7); seen.clear(st,0); }
              scalar_activation<<<(t*e+255)/256,256,0,st>>>(x.p,score.p,t*e);
              CUDA(cudaGetLastError());
              CUDA(cudaGraphLaunch(exec,st));
              ++replays;
              score.get(st); ids.get(st); weight.get(st);
              if (packed) { packet.get(st); seen.get(st); }
              if (mirror) { mirror_i.get(st); mirror_w.get(st); }
              CUDA(cudaStreamSynchronize(st));
              std::array<uint32_t,12> required{};
              for (int i=0;i<t;++i) {
                std::array<float,E> rank{};
                std::array<int,E> order{};
                std::iota(order.begin(),order.end(),0);
                for (int j=0;j<e;++j) {
                  float v=score.h[i*e+j]+(vl&&mask.h[i]?visual.h[j]:bias.h[j]);
                  rank[j]=std::isnan(v)?-INFINITY:v;
                }
                std::partial_sort(order.begin(),order.begin()+k,order.begin()+e,[&](int a,int b) {
                  return rank[a]>rank[b] || (rank[a]==rank[b] && a<b);
                });
                float sum=0.f;
                for (int z=0;z<k;++z) sum+=score.h[i*e+order[z]];
                for (int z=0;z<k;++z) {
                  int id=order[z],at=k*i+z;
                  float v=score.h[i*e+id];
                  float want=(k>1?v/(sum+1e-20f):v)*scale;
                  auto same=[](float a,float b){ return bits(a)==bits(b) || (std::isnan(a)&&std::isnan(b)); };
                  if (ids.h[at]!=id || !same(weight.h[at],want)) {
                    std::fprintf(stderr,"PDL suspend=%d E=%d K=%d T=%d mode=%d phase=%d row=%d slot=%d got %lld %08x want %d %08x\n",
                      suspend,e,k,t,mode,phase,i,z,(long long)ids.h[at],bits(weight.h[at]),id,bits(want));
                    return 3;
                  }
                  if (mirror) CHECK(mirror_i.h[at]==id && same(mirror_w.h[at],want));
                  required[id/32]|=1u<<(id%32);
                  ++weights;
                }
                ++rows;
              }
              CHECK(uint64_t(ids.h[t*k])==0xd7d7d7d7d7d7d7d7ULL);
              CHECK(bits(weight.h[t*k])==0xd7d7d7d7U);
              if (packed) {
                CHECK(std::equal(required.begin(),required.end(),seen.h.begin()));
                for (int j=t*8;j<(t+2)*8;++j) CHECK(packet.h[j]==0);
                CHECK(packet.h[(t+2)*8]==0xd7d7d7d7U);
                packets+=t;
              }
            }
            CUDA(cudaGraphExecDestroy(exec));
            CUDA(cudaGraphDestroy(g));
          }
        }
      }
    }
  }
  CUDA(cudaStreamDestroy(st));
  std::printf("PASS graphs=%d replays=%d rows=%d weights=%d packets=%d\n",graphs,replays,rows,weights,packets);
}
