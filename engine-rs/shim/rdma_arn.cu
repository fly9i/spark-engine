#include <type_traits>
// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// N-way lean FP32 allreduce over RoCE RC queue pairs (GLM53_RDMA_ARN_INIT=1; TP3, docs/06-TP3.md §5.2).
//
// One-shot full mesh: every rank writes its whole buffer into each peer's recv area (indexed by the sender's rank),
// then sums the world contributions in fixed rank order rank0, rank1, ... with explicit round-to-nearest adds, so all
// ranks get bitwise the same result and world=2 equals the TP2 path (x0+x1). The TP2 file rdma_ar.cu is untouched.
//
// Per call (all ranks, same stream order):
//   GPU kernel: copy local data -> pinned send slot (host-mapped), last block publishes {bytes, seq} in ready; every
//   block waits for the flags of all peers for this seq, then sums in rank order (or returns: send-only form).
//   One CPU proxy thread per peer watches ready and posts RDMA WRITEs of the payload, then an 8-byte flag, on the same
//   QP (same-QP writes land in order). Messages of at least GLM53_RDMA_ARN_SPLIT_KB (default 32) KiB are split over the
//   peer's two links (the two PCIe functions of one CX7 port), each part followed by its own flag.
// Slot reuse is safe per pair exactly as in rdma_ar.cu: this rank rewrites send slot s only in call s+NSLOT, which runs
// after it received every peer's s+NSLOT-1, which each peer sent only after it had received this rank's s+NSLOT-2.
//
// Links are found by subnet: each rank publishes its RoCE devices with their netdev IPv4/prefix through the process
// group's TCPStore; a peer link is a (local device, peer device) pair on the same subnet (one /30 per link, 06-TP3 §2.2),
// ordered by the lower rank's device name so both sides agree. The GID used is the IPv4-mapped RoCE v2 entry of that
// address (GLM53_RDMA_ARN_GID overrides the index).
#include <pthread.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include "host_pin.cuh"
#include "rdma_gid.h"
#include "spark_env.cuh"
#include <infiniband/verbs.h>
#include <arpa/inet.h>
#include <ifaddrs.h>
#include <net/if.h>
#include <dirent.h>
#include <unistd.h>
#include <linux/futex.h>
#include <sys/syscall.h>
#include <climits>
#include <cerrno>
#include <atomic>
#include <thread>
#include <chrono>
#include <ctime>
#include <string>
#include <vector>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>

namespace {
constexpr int MAXW=4;            // ranks
constexpr int MAXL=2;            // links per peer
constexpr int NSLOT=32;
constexpr size_t SLOT_BYTES=1024*1024;
struct Host {                    // pinned, host-mapped, registered with every device in use
  alignas(64) volatile unsigned long long ready_seq[NSLOT];
  alignas(64) volatile unsigned long long ready_bytes[NSLOT];
  alignas(64) volatile unsigned long long recv_flag[MAXW][MAXL][NSLOT];   // [sender][link][slot], written by the sender's NIC
  alignas(64) unsigned long long flag_src[MAXW][MAXL][NSLOT];             // [peer][link][slot], local source of flag writes
  alignas(4096) unsigned char send[NSLOT][SLOT_BYTES];
  alignas(4096) unsigned char recv[MAXW][NSLOT][SLOT_BYTES];               // [sender][slot]
};
// seq: last call sent by this rank; fseq: last call summed (equal except inside a pipelined large allreduce)
// ready_bytes of a slot: payload bytes, bits 62..63 the mode: 0 the whole buffer to every peer, 1 reduce-scatter (peer
// j gets part j), 2 all-gather (every peer gets this rank's part). Parts: the buffer of n floats in `world` pieces at
// float offsets floor(n k / world) rounded down to a multiple of 4 (16-byte aligned), the last ending at n.
// bit 61: the payload is BF16 (parts are counted in 2-byte elements)
constexpr unsigned long long MODE_SHIFT=62,MODE_RS=1ull<<MODE_SHIFT,MODE_AG=2ull<<MODE_SHIFT,MODE_BF16=1ull<<61,BYTES_MASK=(1ull<<61)-1;
// Reserved descriptor for the DS41 ordered combine only. One destination
// uses the entire slot, two get a half each. The addressed receiver owns a
// separate slot for each sender, so the destination offset is always zero.
// Two 21-bit byte counts plus the 20-bit unencoded element count. Select
// the link count from the latter on both ends, regardless of compression.
namespace comb_wire {
constexpr unsigned long long tag = MODE_RS | MODE_AG;
constexpr unsigned mask_bytes = (1u << 21) - 1;
constexpr int tile = 256;
constexpr int header_words = 2;
constexpr int base_words = tile * 3 / 8 + header_words;
constexpr int worst_words = base_words + tile / 8;
// Each warp carries 256 BF16 values in a plane of 32 uint2 and
// another of 16 uint2 followed by one ballot, an overflow offset,
// and inline exceptions in lane order. Long tails start after all
// fixed-size groups. Both layouts have the same 130-word upper bound.
constexpr int pair_code = 585;
constexpr int pair_inline = 6;
constexpr int pair_words = base_words + pair_inline;
static_assert(pair_words + 32 - pair_inline == worst_words && pair_inline % 2 == 0);
__host__ __device__ constexpr int span(int world) { return int(SLOT_BYTES) / (world-1); }
__host__ __device__ constexpr int limit(int world) { return span(world) / (4*worst_words) * tile; }
static_assert(SLOT_BYTES == 1<<20 && limit(2) / 8 < 65536, "wire counter capacity");
static_assert(limit(3) / 8 < 65536 && limit(2) < 1<<20, "wire descriptor capacity");
__host__ __device__ inline int peer_index(int rank, int peer) { return peer - (peer > rank); }
__host__ __device__ inline unsigned long long descriptor(unsigned a, unsigned b, unsigned m) {
  return tag | a | ((unsigned long long)b<<21) | ((unsigned long long)m<<42);
}
__host__ __device__ inline unsigned length(unsigned long long header, int peer) {
  return unsigned(header >> (21*peer)) & mask_bytes;
}
__host__ __device__ inline unsigned count(unsigned long long header) {
  return unsigned((header & ~tag) >> 42);
}
} // namespace comb_wire
__host__ __device__ inline long long part_lo(long long n,int k,int world){return k>=world?n:((n*k/world)/4)*4;}
struct DevState {unsigned long long seq;unsigned int arrive;unsigned int done;unsigned long long fseq;unsigned int fdone;unsigned int dual_mask;unsigned group_done[4];unsigned group_sizes[4];};

struct DevInfo {char name[32];uint32_t ip;uint32_t mask;};                   // ip/mask in network order
struct LinkInfo {uint32_t qpn,psn,rkey,mtu;uint8_t gid[16];};   // mtu: rdma_port_mtu of the sender's device
struct PeerInfo {uint64_t addr;uint32_t nlink;LinkInfo link[MAXL];};        // what rank r tells rank j about the j<->r QPs

struct Dev {std::string name;ibv_context* ctx=nullptr;ibv_pd* pd=nullptr;ibv_mr* mr=nullptr;int gid_index=-1;uint32_t ip=0;};
struct Link {Dev* dev=nullptr;ibv_cq* cq=nullptr;ibv_qp* qp=nullptr;LinkInfo remote{};uint32_t mtu_mine=0;int mtu=0;};   // mtu: programmed (both offers' smaller)
struct Peer {int rank=-1;int nlink=0;Link link[MAXL];uint64_t addr=0;};

Host* g_host=nullptr;Host* g_host_dev=nullptr;DevState* g_state=nullptr;
int g_rank=-1,g_world=0;unsigned long long g_split=0;
std::vector<Dev*> g_devs;Peer g_peers[MAXW];std::atomic<bool> g_stop{false};

using KvSet=int(*)(const char*,const void*,size_t);
using KvGet=int(*)(const char*,void*,size_t);

template<bool SUM>
__global__ void arn_kernel(float* data,long long n,int rank,int world,Host* h,DevState* st,unsigned long long split){
  const unsigned long long s=st->seq+1;const int slot=(int)(s%NSLOT);
  float* snd=reinterpret_cast<float*>(h->send[slot]);
  const long long stride=(long long)gridDim.x*blockDim.x,first=(long long)blockIdx.x*blockDim.x+threadIdx.x;
  // 16-byte accesses (the send / recv slots are host memory: every access is a slow round trip over the C2C link)
  const long long n4=((size_t)data&15)?0:n/4;
  for(long long i=first;i<n4;i+=stride)reinterpret_cast<float4*>(snd)[i]=reinterpret_cast<const float4*>(data)[i];
  for(long long i=n4*4+first;i<n;i+=stride)snd[i]=data[i];
  __threadfence_system();__syncthreads();
  if(threadIdx.x==0){
    if(atomicAdd(&st->arrive,1u)==gridDim.x-1){st->arrive=0;h->ready_bytes[slot]=(unsigned long long)n*4;__threadfence_system();h->ready_seq[slot]=s;__threadfence_system();}
    const bool big=split&&(unsigned long long)n*4>=split;
    for(int r=0;r<world;++r){
      if(r==rank)continue;
      const bool two=big&&((st->dual_mask>>r)&1u);
      long long spins=0;
      while(h->recv_flag[r][0][slot]!=s||(two&&h->recv_flag[r][1][slot]!=s)){if(++spins>(1ll<<34))__trap();}
    }
  }
  __syncthreads();
  if constexpr(SUM){
    // every rank's part loaded first (independent loads in flight together), then summed in rank order
    for(long long i=first;i<n4;i+=stride){
      float4 x[MAXW];
#pragma unroll
      for(int r=0;r<MAXW;++r)if(r<world)x[r]=r==rank?reinterpret_cast<const float4*>(data)[i]:__ldcv(reinterpret_cast<const float4*>(h->recv[r][slot])+i);
      float4 acc=x[0];
#pragma unroll
      for(int r=1;r<MAXW;++r)if(r<world){acc.x=__fadd_rn(acc.x,x[r].x);acc.y=__fadd_rn(acc.y,x[r].y);acc.z=__fadd_rn(acc.z,x[r].z);acc.w=__fadd_rn(acc.w,x[r].w);}
      reinterpret_cast<float4*>(data)[i]=acc;
    }
    for(long long i=n4*4+first;i<n;i+=stride){
      float acc=0.f;
      for(int r=0;r<world;++r){
        const float x=r==rank?data[i]:__ldcv(reinterpret_cast<const float*>(h->recv[r][slot])+i);
        acc=r==0?x:__fadd_rn(acc,x);
      }
      data[i]=acc;
    }
  }
  __threadfence();__syncthreads();
  if(threadIdx.x==0&&atomicAdd(&st->done,1u)==gridDim.x-1){st->done=0;st->seq=s;st->fseq=s;}
}

// arn_kernel<true> of a BF16 partial (in: BF16 values, n % 8 == 0, 16-byte aligned) with BF16 on the wire: out = BF16
// of the FP32 rank-ordered sum, bitwise arn_kernel on the partial's FP32 copy then rounding (glm53_rdma_arn_b16_cuda)
__global__ void arn_b16_kernel(const __nv_bfloat16* in,__nv_bfloat16* out,long long n,int rank,int world,Host* h,DevState* st,unsigned long long split){
  const unsigned long long s=st->seq+1;const int slot=(int)(s%NSLOT);
  uint4* snd=reinterpret_cast<uint4*>(h->send[slot]);
  const long long stride=(long long)gridDim.x*blockDim.x,first=(long long)blockIdx.x*blockDim.x+threadIdx.x,n8=n/8;
  for(long long i=first;i<n8;i+=stride)snd[i]=reinterpret_cast<const uint4*>(in)[i];
  __threadfence_system();__syncthreads();
  if(threadIdx.x==0){
    if(atomicAdd(&st->arrive,1u)==gridDim.x-1){st->arrive=0;h->ready_bytes[slot]=(unsigned long long)n*2;__threadfence_system();h->ready_seq[slot]=s;__threadfence_system();}
    const bool big=split&&(unsigned long long)n*2>=split;
    for(int r=0;r<world;++r){
      if(r==rank)continue;
      const bool two=big&&((st->dual_mask>>r)&1u);
      long long spins=0;
      while(h->recv_flag[r][0][slot]!=s||(two&&h->recv_flag[r][1][slot]!=s)){if(++spins>(1ll<<34))__trap();}
    }
  }
  __syncthreads();
  for(long long i=first;i<n8;i+=stride){
    uint4 x[MAXW];
#pragma unroll
    for(int r=0;r<MAXW;++r)if(r<world)x[r]=r==rank?reinterpret_cast<const uint4*>(in)[i]:__ldcv(reinterpret_cast<const uint4*>(h->recv[r][slot])+i);
    float acc[8];
#pragma unroll
    for(int r=0;r<MAXW;++r)if(r<world){
      const unsigned* w=reinterpret_cast<const unsigned*>(&x[r]);
#pragma unroll
      for(int e=0;e<4;++e){const float2 f=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w[e]));
        if(r==0){acc[2*e]=f.x;acc[2*e+1]=f.y;}else{acc[2*e]=__fadd_rn(acc[2*e],f.x);acc[2*e+1]=__fadd_rn(acc[2*e+1],f.y);}}
    }
    uint4 o;unsigned* ow=reinterpret_cast<unsigned*>(&o);
#pragma unroll
    for(int e=0;e<4;++e){const __nv_bfloat162 b=__floats2bfloat162_rn(acc[2*e],acc[2*e+1]);ow[e]=*reinterpret_cast<const unsigned*>(&b);}
    reinterpret_cast<uint4*>(out)[i]=o;
  }
  __threadfence();__syncthreads();
  if(threadIdx.x==0&&atomicAdd(&st->done,1u)==gridDim.x-1){st->done=0;st->seq=s;st->fseq=s;}
}

// DS41 small-row attention/FFN exit. One vector per lane, no grid-stride
// scratch. Keep the slot protocol and both BF16 rounding points unchanged.
__global__ __launch_bounds__(256) void ds41_arn_hc_kernel(const __nv_bfloat16* in,
        const uint4* res, const float* post, const float* comb, const float* pre,
        uint4* y, uint4* preout,long long n,int rank,int world,Host* h,DevState* st,unsigned long long split){
  const unsigned long long s=st->seq+1;const int slot=(int)(s%NSLOT);
  uint4* snd=reinterpret_cast<uint4*>(h->send[slot]);
  const long long stride=(long long)gridDim.x*blockDim.x,first=(long long)blockIdx.x*blockDim.x+threadIdx.x,n8=n/8;
  for(long long i=first;i<n8;i+=stride)snd[i]=reinterpret_cast<const uint4*>(in)[i];
  __threadfence_system();__syncthreads();
  if(threadIdx.x==0){
    if(atomicAdd(&st->arrive,1u)==gridDim.x-1){st->arrive=0;h->ready_bytes[slot]=(unsigned long long)n*2;__threadfence_system();h->ready_seq[slot]=s;__threadfence_system();}
  }
  // Publish before touching the four residual streams. Work while the host
  // proxy sends and receives the partials. Do not skip barriers on the tail.
  constexpr int NV=5120/8;
  const int row=(int)(first/NV), col=(int)(first%NV);
  float mix[4][8]={};
  if(first<n8){
#pragma unroll
    for(int j=0;j<4;++j){
      const uint4 raw=res[(row*4+j)*NV+col];
#pragma unroll
      for(int u=0;u<4;++u){
        const float2 z=__bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(&raw)[u]);
#pragma unroll
        for(int k=0;k<4;++k){
          const float c=comb[(row*4+j)*4+k];
          mix[k][u*2]+=c*z.x;
          mix[k][u*2+1]+=c*z.y;
        }
      }
    }
  }
  if(threadIdx.x==0){
    const bool big=split&&(unsigned long long)n*2>=split;
    for(int r=0;r<world;++r){
      if(r==rank)continue;
      const bool two=big&&((st->dual_mask>>r)&1u);
      long long spins=0;
      while(h->recv_flag[r][0][slot]!=s||(two&&h->recv_flag[r][1][slot]!=s)){if(++spins>(1ll<<34))__trap();}
    }
  }
  __syncthreads();
  for(long long i=first;i<n8;i+=stride){
    uint4 x[MAXW];
#pragma unroll
    for(int r=0;r<MAXW;++r)if(r<world)x[r]=r==rank?reinterpret_cast<const uint4*>(in)[i]:__ldcv(reinterpret_cast<const uint4*>(h->recv[r][slot])+i);
    float acc[8];
#pragma unroll
    for(int r=0;r<MAXW;++r)if(r<world){
      const unsigned* w=reinterpret_cast<const unsigned*>(&x[r]);
#pragma unroll
      for(int e=0;e<4;++e){const float2 f=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w[e]));
        if(r==0){acc[2*e]=f.x;acc[2*e+1]=f.y;}else{acc[2*e]=__fadd_rn(acc[2*e],f.x);acc[2*e+1]=__fadd_rn(acc[2*e+1],f.y);}}
    }
    uint4 o;unsigned* ow=reinterpret_cast<unsigned*>(&o);
#pragma unroll
    for(int e=0;e<4;++e){const __nv_bfloat162 b=__floats2bfloat162_rn(acc[2*e],acc[2*e+1]);ow[e]=*reinterpret_cast<const unsigned*>(&b);}
    float2 sum[4]={};
#pragma unroll
    for(int k=0;k<4;++k){
      const float pk=post[row*4+k], pr=pre[row*4+k];
      uint4 val;
#pragma unroll
      for(int u=0;u<4;++u){
        const float2 x=__bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(&o)[u]);
        const __nv_bfloat162 q=__floats2bfloat162_rn(pk*x.x+mix[k][2*u],pk*x.y+mix[k][2*u+1]);
        reinterpret_cast<__nv_bfloat162*>(&val)[u]=q;
        const float2 z=__bfloat1622float2(q);
        sum[u].x+=pr*z.x; sum[u].y+=pr*z.y;
      }
      y[(row*4+k)*NV+col]=val;
    }
    uint4 pv;
#pragma unroll
    for(int u=0;u<4;++u) reinterpret_cast<__nv_bfloat162*>(&pv)[u]=__floats2bfloat162_rn(sum[u].x,sum[u].y);
    preout[i]=pv;
  }
  __threadfence();__syncthreads();
  if(threadIdx.x==0&&atomicAdd(&st->done,1u)==gridDim.x-1){st->done=0;st->seq=s;st->fseq=s;}
}

// Pipelined large allreduce (glm53_rdma_arn_big_cuda): the send half (copy into the next slot, publish it) and the
// finish half (wait for every peer's part of the oldest unfinished call, sum in rank order) as separate kernels, so
// several slot-sized calls are on the network at once. Same per-element order as arn_kernel.
__global__ void arn_send_kernel(const float* data,long long n,Host* h,DevState* st){
  const unsigned long long s=st->seq+1;const int slot=(int)(s%NSLOT);
  float* snd=reinterpret_cast<float*>(h->send[slot]);
  const long long stride=(long long)gridDim.x*blockDim.x,first=(long long)blockIdx.x*blockDim.x+threadIdx.x;
  // float4 copies (data and slots are 16-byte aligned: every chunk starts at a multiple of the slot size), tail by element
  const long long n4=((size_t)data&15)?0:n/4;
  for(long long i=first;i<n4;i+=stride)reinterpret_cast<float4*>(snd)[i]=reinterpret_cast<const float4*>(data)[i];
  for(long long i=n4*4+first;i<n;i+=stride)snd[i]=data[i];
  __threadfence_system();__syncthreads();
  if(threadIdx.x==0){
    if(atomicAdd(&st->arrive,1u)==gridDim.x-1){st->arrive=0;h->ready_bytes[slot]=(unsigned long long)n*4;__threadfence_system();h->ready_seq[slot]=s;__threadfence_system();}
    if(atomicAdd(&st->done,1u)==gridDim.x-1){st->done=0;st->seq=s;}
  }
}
__global__ void arn_finish_kernel(float* data,long long n,int rank,int world,const Host* h,DevState* st,unsigned long long split){
  const unsigned long long s=st->fseq+1;const int slot=(int)(s%NSLOT);
  if(threadIdx.x==0){
    const bool big=split&&(unsigned long long)n*4>=split;
    for(int r=0;r<world;++r){
      if(r==rank)continue;
      const bool two=big&&((st->dual_mask>>r)&1u);
      long long spins=0;
      while(h->recv_flag[r][0][slot]!=s||(two&&h->recv_flag[r][1][slot]!=s)){if(++spins>(1ll<<34))__trap();}
    }
  }
  __syncthreads();
  const long long stride=(long long)gridDim.x*blockDim.x,first=(long long)blockIdx.x*blockDim.x+threadIdx.x;
  const long long n4=((size_t)data&15)?0:n/4;
  for(long long i=first;i<n4;i+=stride){
    float4 acc=make_float4(0.f,0.f,0.f,0.f);
    for(int r=0;r<world;++r){
      const float4 x=r==rank?reinterpret_cast<const float4*>(data)[i]:__ldcv(reinterpret_cast<const float4*>(h->recv[r][slot])+i);
      if(r==0)acc=x;else{acc.x=__fadd_rn(acc.x,x.x);acc.y=__fadd_rn(acc.y,x.y);acc.z=__fadd_rn(acc.z,x.z);acc.w=__fadd_rn(acc.w,x.w);}
    }
    reinterpret_cast<float4*>(data)[i]=acc;
  }
  for(long long i=n4*4+first;i<n;i+=stride){
    float acc=0.f;
    for(int r=0;r<world;++r){
      const float x=r==rank?data[i]:__ldcv(reinterpret_cast<const float*>(h->recv[r][slot])+i);
      acc=r==0?x:__fadd_rn(acc,x);
    }
    data[i]=acc;
  }
  __threadfence();__syncthreads();
  if(threadIdx.x==0&&atomicAdd(&st->fdone,1u)==gridDim.x-1){st->fdone=0;st->fseq=s;}
}

// Reduce-scatter + all-gather large allreduce (glm53_rdma_arn_big_cuda): per slot-sized chunk
//   rs_send: copy the chunk into the next slot, publish it as reduce-scatter (peer j receives part j);
//   rs_finish: wait for every peer's copy of this rank's part, sum it in rank order (the same per-element order as the
//     one-shot path, so the result is bitwise the same), write it to the data and to the next slot, publish that as
//     all-gather (every peer receives this rank's summed part);
//   ag_finish: wait for every peer's summed part and copy it into the data.
// Each rank sends 4/3 of the buffer instead of twice the buffer.
__device__ inline void wait_peers(const Host* h,int rank,int world,int slot,unsigned long long s,unsigned long long split,unsigned int dual_mask,long long n,bool own){
  for(int r=0;r<world;++r){
    if(r==rank)continue;
    const int k=own?rank:r;   // the part the sender r wrote: ours (reduce-scatter) or its own (all-gather)
    const bool two=split&&((dual_mask>>r)&1u)&&(unsigned long long)(part_lo(n,k+1,world)-part_lo(n,k,world))*4>=split;
    long long spins=0;
    while(h->recv_flag[r][0][slot]!=s||(two&&h->recv_flag[r][1][slot]!=s)){if(++spins>(1ll<<34))__trap();}
  }
}
__global__ void arn_rs_send_kernel(const float* data,long long n,Host* h,DevState* st){
  const unsigned long long s=st->seq+1;const int slot=(int)(s%NSLOT);
  float* snd=reinterpret_cast<float*>(h->send[slot]);
  const long long stride=(long long)gridDim.x*blockDim.x,first=(long long)blockIdx.x*blockDim.x+threadIdx.x;
  const long long n4=((size_t)data&15)?0:n/4;
  for(long long i=first;i<n4;i+=stride)reinterpret_cast<float4*>(snd)[i]=reinterpret_cast<const float4*>(data)[i];
  for(long long i=n4*4+first;i<n;i+=stride)snd[i]=data[i];
  __threadfence_system();__syncthreads();
  if(threadIdx.x==0){
    if(atomicAdd(&st->arrive,1u)==gridDim.x-1){st->arrive=0;h->ready_bytes[slot]=((unsigned long long)n*4)|MODE_RS;__threadfence_system();h->ready_seq[slot]=s;__threadfence_system();}
    if(atomicAdd(&st->done,1u)==gridDim.x-1){st->done=0;st->seq=s;}
  }
}
__global__ void arn_rs_finish_kernel(float* data,long long n,int rank,int world,Host* h,DevState* st,unsigned long long split){
  const unsigned long long sf=st->fseq+1,sp=st->seq+1;const int slot=(int)(sf%NSLOT),pslot=(int)(sp%NSLOT);
  if(threadIdx.x==0)wait_peers(h,rank,world,slot,sf,split,st->dual_mask,n,true);
  __syncthreads();
  const long long lo=part_lo(n,rank,world),hi=part_lo(n,rank+1,world);
  float* snd=reinterpret_cast<float*>(h->send[pslot]);
  const long long stride=(long long)gridDim.x*blockDim.x,first=(long long)blockIdx.x*blockDim.x+threadIdx.x;
  const bool aligned=((size_t)data&15)==0;
  const long long vec_hi=aligned?(hi/4)*4:lo;
  for(long long i=lo/4+first;i<vec_hi/4;i+=stride){
    float4 acc=make_float4(0.f,0.f,0.f,0.f);
    for(int r=0;r<world;++r){
      const float4 x=r==rank?reinterpret_cast<const float4*>(data)[i]:__ldcv(reinterpret_cast<const float4*>(h->recv[r][slot])+i);
      if(r==0)acc=x;else{acc.x=__fadd_rn(acc.x,x.x);acc.y=__fadd_rn(acc.y,x.y);acc.z=__fadd_rn(acc.z,x.z);acc.w=__fadd_rn(acc.w,x.w);}
    }
    reinterpret_cast<float4*>(data)[i]=acc;reinterpret_cast<float4*>(snd)[i]=acc;
  }
  for(long long i=vec_hi+first;i<hi;i+=stride){   // tail or unaligned
    float acc=0.f;
    for(int r=0;r<world;++r){const float x=r==rank?data[i]:__ldcv(reinterpret_cast<const float*>(h->recv[r][slot])+i);acc=r==0?x:__fadd_rn(acc,x);}
    data[i]=acc;snd[i]=acc;
  }
  __threadfence_system();__syncthreads();
  if(threadIdx.x==0){
    if(atomicAdd(&st->arrive,1u)==gridDim.x-1){st->arrive=0;h->ready_bytes[pslot]=((unsigned long long)n*4)|MODE_AG;__threadfence_system();h->ready_seq[pslot]=sp;__threadfence_system();}
    if(atomicAdd(&st->fdone,1u)==gridDim.x-1){st->fdone=0;st->fseq=sf;st->seq=sp;}
  }
}
__global__ void arn_ag_finish_kernel(float* data,long long n,int rank,int world,const Host* h,DevState* st,unsigned long long split){
  const unsigned long long s=st->fseq+1;const int slot=(int)(s%NSLOT);
  if(threadIdx.x==0)wait_peers(h,rank,world,slot,s,split,st->dual_mask,n,false);
  __syncthreads();
  const long long stride=(long long)gridDim.x*blockDim.x,first=(long long)blockIdx.x*blockDim.x+threadIdx.x;
  const bool aligned=((size_t)data&15)==0;
  for(int r=0;r<world;++r){
    if(r==rank)continue;
    const long long lo=part_lo(n,r,world),hi=part_lo(n,r+1,world);
    const long long vec_hi=aligned?(hi/4)*4:lo;
    for(long long i=lo/4+first;i<vec_hi/4;i+=stride)reinterpret_cast<float4*>(data)[i]=__ldcv(reinterpret_cast<const float4*>(h->recv[r][slot])+i);
    for(long long i=vec_hi+first;i<hi;i+=stride)data[i]=__ldcv(reinterpret_cast<const float*>(h->recv[r][slot])+i);
  }
  __threadfence();__syncthreads();
  if(threadIdx.x==0&&atomicAdd(&st->fdone,1u)==gridDim.x-1){st->fdone=0;st->fseq=s;}
}

// BF16 transport (glm53_rdma_arn_big_bf16_cuda): the same reduce-scatter + all-gather with every rank's partial rounded
// to BF16 on the wire; the owner sums the BF16 values of all ranks (its own included) in rank order in FP32 and rounds
// the sum to BF16, which every rank then holds (as FP32 in the data). Half the bytes of the FP32 transport.
__global__ void arn_rs_send_bf16_kernel(const float* data,long long n,Host* h,DevState* st){
  const unsigned long long s=st->seq+1;const int slot=(int)(s%NSLOT);
  __nv_bfloat16* snd=reinterpret_cast<__nv_bfloat16*>(h->send[slot]);
  const long long stride=(long long)gridDim.x*blockDim.x,first=(long long)blockIdx.x*blockDim.x+threadIdx.x;
  const long long n2=((size_t)data&7)?0:n/2;
  for(long long i=first;i<n2;i+=stride){const float2 v=reinterpret_cast<const float2*>(data)[i];reinterpret_cast<__nv_bfloat162*>(snd)[i]=__floats2bfloat162_rn(v.x,v.y);}
  for(long long i=n2*2+first;i<n;i+=stride)snd[i]=__float2bfloat16(data[i]);
  __threadfence_system();__syncthreads();
  if(threadIdx.x==0){
    if(atomicAdd(&st->arrive,1u)==gridDim.x-1){st->arrive=0;h->ready_bytes[slot]=((unsigned long long)n*2)|MODE_RS|MODE_BF16;__threadfence_system();h->ready_seq[slot]=s;__threadfence_system();}
    if(atomicAdd(&st->done,1u)==gridDim.x-1){st->done=0;st->seq=s;}
  }
}
__device__ inline void wait_peers_e(const Host* h,int rank,int world,int slot,unsigned long long s,unsigned long long split,unsigned int dual_mask,long long n,bool own,int esz){
  for(int r=0;r<world;++r){
    if(r==rank)continue;
    const int k=own?rank:r;
    const bool two=split&&((dual_mask>>r)&1u)&&(unsigned long long)(part_lo(n,k+1,world)-part_lo(n,k,world))*esz>=split;
    long long spins=0;
    while(h->recv_flag[r][0][slot]!=s||(two&&h->recv_flag[r][1][slot]!=s)){if(++spins>(1ll<<34))__trap();}
  }
}
__global__ void arn_rs_finish_bf16_kernel(float* data,long long n,int rank,int world,Host* h,DevState* st,unsigned long long split){
  const unsigned long long sf=st->fseq+1,sp=st->seq+1;const int slot=(int)(sf%NSLOT),pslot=(int)(sp%NSLOT);
  if(threadIdx.x==0)wait_peers_e(h,rank,world,slot,sf,split,st->dual_mask,n,true,2);
  __syncthreads();
  const long long lo=part_lo(n,rank,world),hi=part_lo(n,rank+1,world);
  const __nv_bfloat16* own=reinterpret_cast<const __nv_bfloat16*>(h->send[slot]);   // this rank's rounded partial
  __nv_bfloat16* snd=reinterpret_cast<__nv_bfloat16*>(h->send[pslot]);
  const long long stride=(long long)gridDim.x*blockDim.x,first=(long long)blockIdx.x*blockDim.x+threadIdx.x;
  for(long long i=lo+first;i<hi;i+=stride){
    float acc=0.f;
    for(int r=0;r<world;++r){
      const __nv_bfloat16 b=r==rank?own[i]:__ushort_as_bfloat16(__ldcv(reinterpret_cast<const unsigned short*>(h->recv[r][slot])+i));
      const float x=__bfloat162float(b);
      acc=r==0?x:__fadd_rn(acc,x);
    }
    const __nv_bfloat16 b=__float2bfloat16(acc);
    data[i]=__bfloat162float(b);snd[i]=b;
  }
  __threadfence_system();__syncthreads();
  if(threadIdx.x==0){
    if(atomicAdd(&st->arrive,1u)==gridDim.x-1){st->arrive=0;h->ready_bytes[pslot]=((unsigned long long)n*2)|MODE_AG|MODE_BF16;__threadfence_system();h->ready_seq[pslot]=sp;__threadfence_system();}
    if(atomicAdd(&st->fdone,1u)==gridDim.x-1){st->fdone=0;st->fseq=sf;st->seq=sp;}
  }
}
__global__ void arn_ag_finish_bf16_kernel(float* data,long long n,int rank,int world,const Host* h,DevState* st,unsigned long long split){
  const unsigned long long s=st->fseq+1;const int slot=(int)(s%NSLOT);
  if(threadIdx.x==0)wait_peers_e(h,rank,world,slot,s,split,st->dual_mask,n,false,2);
  __syncthreads();
  const long long stride=(long long)gridDim.x*blockDim.x,first=(long long)blockIdx.x*blockDim.x+threadIdx.x;
  for(int r=0;r<world;++r){
    if(r==rank)continue;
    const unsigned short* src=reinterpret_cast<const unsigned short*>(h->recv[r][slot]);
    for(long long i=part_lo(n,r,world)+first;i<part_lo(n,r+1,world);i+=stride)data[i]=__bfloat162float(__ushort_as_bfloat16(__ldcv(src+i)));
  }
  __threadfence();__syncthreads();
  if(threadIdx.x==0&&atomicAdd(&st->fdone,1u)==gridDim.x-1){st->fdone=0;st->fseq=s;}
}

// Row-block collectives (TP3 sequence-parallel prefill: glm53_rdma_arn_rows_cuda). The buffer is world row blocks of
// blk bytes each (block r = rank r's rows); a call moves chunk [off, off + m) of every block through one slot laid out as
// world regions of m bytes, region j = block j's chunk, so the proxy's existing modes route it: reduce-scatter sends region
// j to peer j, all-gather sends this rank's region to every peer (m: a multiple of 16 bytes, i.e. of 4 elements, so the
// proxy's parts are exactly the regions).
__device__ inline void copy16(unsigned char* d,const unsigned char* s,long long bytes,long long first,long long stride){
  for(long long i=first;i<bytes/16;i+=stride)reinterpret_cast<uint4*>(d)[i]=reinterpret_cast<const uint4*>(s)[i];
}
__device__ inline void copy16_cv(unsigned char* d,const unsigned char* s,long long bytes,long long first,long long stride){
  for(long long i=first;i<bytes/16;i+=stride)reinterpret_cast<uint4*>(d)[i]=__ldcv(reinterpret_cast<const uint4*>(s)+i);
}
// ag: `data` is this rank's block; else `data` is the whole buffer (world blocks)
__global__ void arn_rows_send_kernel(const unsigned char* data,long long blk,long long off,long long m,int rank,int world,int ag,
                                     unsigned long long flags,Host* h,DevState* st){
  const unsigned long long s=st->seq+1;const int slot=(int)(s%NSLOT);
  unsigned char* snd=h->send[slot];
  const long long stride=(long long)gridDim.x*blockDim.x,first=(long long)blockIdx.x*blockDim.x+threadIdx.x;
  if(ag==1)copy16(snd+(long long)rank*m,data+off,m,first,stride);
  else for(int j=0;j<world;++j)copy16(snd+(long long)j*m,data+(long long)j*blk+off,m,first,stride);
  __threadfence_system();__syncthreads();
  if(threadIdx.x==0){
    if(atomicAdd(&st->arrive,1u)==gridDim.x-1){st->arrive=0;h->ready_bytes[slot]=((unsigned long long)world*m)|flags;__threadfence_system();h->ready_seq[slot]=s;__threadfence_system();}
    if(atomicAdd(&st->done,1u)==gridDim.x-1){st->done=0;st->seq=s;}
  }
}
// BF16 wire (DS41's transport, GLM53_RDMA_ARN_RS_BF16): reduce-scatter regions of m bytes carry m / 2 bytes of BF16 rounded
// FP32 elements (region j = block j's chunk of m FP32 bytes from `data`)
__global__ void arn_rows_send_bf16_kernel(const float* data,long long blk_f,long long off_f,long long m_f,int world,
                                          unsigned long long flags,Host* h,DevState* st){
  const unsigned long long s=st->seq+1;const int slot=(int)(s%NSLOT);
  __nv_bfloat16* snd=reinterpret_cast<__nv_bfloat16*>(h->send[slot]);
  const long long stride=(long long)gridDim.x*blockDim.x,first=(long long)blockIdx.x*blockDim.x+threadIdx.x;
  for(int j=0;j<world;++j){const float* src=data+(long long)j*blk_f+off_f;__nv_bfloat16* d=snd+(long long)j*m_f;
    for(long long i=first;i<m_f/2;i+=stride){const float2 v=reinterpret_cast<const float2*>(src)[i];reinterpret_cast<__nv_bfloat162*>(d)[i]=__floats2bfloat162_rn(v.x,v.y);}}
  __threadfence_system();__syncthreads();
  if(threadIdx.x==0){
    if(atomicAdd(&st->arrive,1u)==gridDim.x-1){st->arrive=0;h->ready_bytes[slot]=((unsigned long long)world*m_f*2)|flags;__threadfence_system();h->ready_seq[slot]=s;__threadfence_system();}
    if(atomicAdd(&st->done,1u)==gridDim.x-1){st->done=0;st->seq=s;}
  }
}
// out chunk (FP32) = sum in rank order of this rank's own FP32 partial and the peers' BF16 partials of block `rank`
__global__ void arn_rows_finish_bf16_kernel(float* out,const float* own,long long blk_f,long long off_f,long long m_f,int rank,int world,
                                            const Host* h,DevState* st,unsigned long long split,int wait=1){
  const unsigned long long s=st->fseq+1;const int slot=(int)(s%NSLOT);
  if(wait&&threadIdx.x==0){
    const bool big=split&&(unsigned long long)m_f*2>=split;
    for(int r=0;r<world;++r){
      if(r==rank)continue;
      const bool two=big&&((st->dual_mask>>r)&1u);
      long long spins=0;
      while(h->recv_flag[r][0][slot]!=s||(two&&h->recv_flag[r][1][slot]!=s)){if(++spins>(1ll<<34))__trap();}
    }
  }
  __syncthreads();
  const long long stride=(long long)gridDim.x*blockDim.x,first=(long long)blockIdx.x*blockDim.x+threadIdx.x;
  const float* mine=own+(long long)rank*blk_f+off_f;
  for(long long i=first;i<m_f/2;i+=stride){
    float2 acc=make_float2(0.f,0.f);
    for(int r=0;r<world;++r){
      float2 x;
      if(r==rank)x=reinterpret_cast<const float2*>(mine)[i];
      else{const __nv_bfloat162 b=__ldcv(reinterpret_cast<const __nv_bfloat162*>(reinterpret_cast<const __nv_bfloat16*>(h->recv[r][slot])+(long long)rank*m_f)+i);x=__bfloat1622float2(b);}
      if(r==0)acc=x;else{acc.x=__fadd_rn(acc.x,x.x);acc.y=__fadd_rn(acc.y,x.y);}
    }
    reinterpret_cast<float2*>(out+off_f)[i]=acc;
  }
  __threadfence();__syncthreads();
  if(threadIdx.x==0&&atomicAdd(&st->fdone,1u)==gridDim.x-1){st->fdone=0;st->fseq=s;}
}
// The allreduce's BF16 sum as a row-block reduce-scatter (DS41 sequence-parallel prefill, glm53_rdma_arn_rows_bf16r_cuda):
// every rank's FP32 partial rounded to BF16 (its own too), summed in rank order in FP32 and rounded to BF16 -- per
// element exactly glm53_rdma_arn_big_bf16_cuda's value. `data` holds n_valid FP32 elements of world blocks of blk_f
// (the rows past them, the last block's padding, read as zeros: no padded copy of the input).
#include "ds41_pair12.cuh"
// T = Comb: the partial is a routed-expert call's combine computed here (y = add + sum_k out[pair (r, k)], each element
// with combine_kernel's adds in its order, ds41_mx.cu): no FP32 y written and read back, and a chunk's combine runs
// while the earlier chunks are on the wire
// (b16: the pairs are BF16, ds41_moe_mx_pair_b16; vec8: 8 elements a thread, comb8_bf16)
// In the packed specialization b16 holds the total number of BF16 elements
// across all parts, not this send's row count. pairmap remains part-relative.
struct Comb { const void* out; const int* pairmap; const void* add; int topk; int hcols; int b16; int vec8; int add_b16; int folded = 0; };
template<bool Packet>
__device__ __forceinline__ float comb1(const Comb& cb,long long g){
  const long long r=g/cb.hcols;const int c=(int)(g%cb.hcols);
  float acc=!cb.add?0.f:cb.add_b16?__bfloat162float(static_cast<const __nv_bfloat16*>(cb.add)[g]):static_cast<const float*>(cb.add)[g],s=0.f;
  if constexpr (Packet) {
    for (int k=0; k<6; ++k) {
      const int pm=cb.pairmap[r*6+k];
      if (pm < 0) continue;
      const int p = pm*5120+c;
      const uint4 v=ds41_pair12::load8(static_cast<const uint8_t*>(cb.out),cb.b16,p/8,cb.folded);
      const unsigned u=p&4?(p&2?v.w:v.z):(p&2?v.y:v.x);
      s+=__bfloat162float(__ushort_as_bfloat16((unsigned short)(u>>(16*(p&1)))));
    }
  } else if(cb.b16)for(int k=0;k<cb.topk;++k){const int pm=cb.pairmap[r*cb.topk+k];if(pm>=0)s+=__bfloat162float(static_cast<const __nv_bfloat16*>(cb.out)[(long long)pm*cb.hcols+c]);}
  else for(int k=0;k<cb.topk;++k){const int pm=cb.pairmap[r*cb.topk+k];if(pm>=0)s+=static_cast<const float*>(cb.out)[(long long)pm*cb.hcols+c];}
  return acc+s;
}
// comb1 of the 8 elements [g, g + 8) (one row: hcols % 8 == 0, g % 8 == 0), each with comb1's adds in its order: one
// pairmap read per pair and 16- / 32-byte loads instead of one scalar load per element and pair
template<bool Packet, bool Fixed = false>
__device__ __forceinline__ uint4 comb8_bf16(const Comb& cb,long long g){
  const int cols = Fixed ? 5120 : cb.hcols;
  const long long r = Fixed ? int(g) / 5120 : g / cols;
  const int c = Fixed ? int(g) % 5120 : int(g % cols);
  float acc[8],s[8];
  if(cb.add){
    if(cb.add_b16){const uint4 u=*reinterpret_cast<const uint4*>(static_cast<const __nv_bfloat16*>(cb.add)+g);const unsigned w[4]={u.x,u.y,u.z,u.w};
      for(int e=0;e<4;++e){const float2 f=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w[e]));acc[2*e]=f.x;acc[2*e+1]=f.y;}}
    else{const float4 a=*reinterpret_cast<const float4*>(static_cast<const float*>(cb.add)+g),b=*reinterpret_cast<const float4*>(static_cast<const float*>(cb.add)+g+4);
      acc[0]=a.x;acc[1]=a.y;acc[2]=a.z;acc[3]=a.w;acc[4]=b.x;acc[5]=b.y;acc[6]=b.z;acc[7]=b.w;}}
  else for(int e=0;e<8;++e)acc[e]=0.f;
  for(int e=0;e<8;++e)s[e]=0.f;
  for(int k=0;k<(Packet||Fixed?6:cb.topk);++k){
    const int pm=cb.pairmap[r*(Packet||Fixed?6:cb.topk)+k];
    if(pm<0)continue;
    const long long o=(long long)pm*cols+c;
    if(Packet||Fixed||cb.b16){const uint4 u=Packet
        ? ds41_pair12::load8(static_cast<const uint8_t*>(cb.out),cb.b16,pm*640+c/8,cb.folded)
        : *reinterpret_cast<const uint4*>(static_cast<const __nv_bfloat16*>(cb.out)+o);const unsigned w[4]={u.x,u.y,u.z,u.w};
      for(int e=0;e<4;++e){const float2 f=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w[e]));s[2*e]+=f.x;s[2*e+1]+=f.y;}}
    else{const float4 a=*reinterpret_cast<const float4*>(static_cast<const float*>(cb.out)+o),b=*reinterpret_cast<const float4*>(static_cast<const float*>(cb.out)+o+4);
      s[0]+=a.x;s[1]+=a.y;s[2]+=a.z;s[3]+=a.w;s[4]+=b.x;s[5]+=b.y;s[6]+=b.z;s[7]+=b.w;}
  }
  uint4 q;unsigned* w=reinterpret_cast<unsigned*>(&q);
  for(int e=0;e<4;++e){const __nv_bfloat162 h=__floats2bfloat162_rn(acc[2*e]+s[2*e],acc[2*e+1]+s[2*e+1]);w[e]=*reinterpret_cast<const unsigned*>(&h);}
  return q;
}
// T = __nv_bfloat16: the partial is already BF16 (its FP32 rounding is the value itself: the same bytes on the wire)
template<class T, bool Packet = false>
__global__ void arn_rows_send_bf16v_kernel(typename std::conditional<std::is_same<T,Comb>::value,Comb,const T*>::type data,long long blk_f,long long off_f,long long m_f,long long n_valid,int world,
                                           unsigned long long flags,Host* h,DevState* st){
  const unsigned long long s=st->seq+1;const int slot=(int)(s%NSLOT);
  __nv_bfloat16* snd=reinterpret_cast<__nv_bfloat16*>(h->send[slot]);
  const long long stride=(long long)gridDim.x*blockDim.x,first=(long long)blockIdx.x*blockDim.x+threadIdx.x;
  for(int j=0;j<world;++j){const long long base=(long long)j*blk_f+off_f;__nv_bfloat16* d=snd+(long long)j*m_f;
    if constexpr(std::is_same<T,Comb>::value)if(data.vec8&&(data.hcols%8)==0&&(m_f%8)==0&&(n_valid%8)==0){
      for(long long i=first;i<m_f/8;i+=stride){const long long g=base+8*i;
        reinterpret_cast<uint4*>(d)[i]=g<n_valid?comb8_bf16<Packet>(data,g):make_uint4(0u,0u,0u,0u);}
      continue;
    }
    for(long long i=first;i<m_f/2;i+=stride){
      if constexpr(std::is_same<T,Comb>::value){const long long g=base+2*i;
        const float v0=g<n_valid?comb1<Packet>(data,g):0.f,v1=g+1<n_valid?comb1<Packet>(data,g+1):0.f;
        reinterpret_cast<__nv_bfloat162*>(d)[i]=__floats2bfloat162_rn(v0,v1);}
      else if constexpr(std::is_same<T,float>::value){const T* src=data+base;const float2 v=base+2*i+1<n_valid?reinterpret_cast<const float2*>(src)[i]:make_float2(base+2*i<n_valid?src[2*i]:0.f,0.f);
        reinterpret_cast<__nv_bfloat162*>(d)[i]=__floats2bfloat162_rn(v.x,v.y);}
      else{const T* src=data+base;const __nv_bfloat16 z=__float2bfloat16_rn(0.f);
        reinterpret_cast<__nv_bfloat162*>(d)[i]=base+2*i+1<n_valid?reinterpret_cast<const __nv_bfloat162*>(src)[i]:__halves2bfloat162(base+2*i<n_valid?src[2*i]:z,z);}}}
  __threadfence_system();__syncthreads();
  if(threadIdx.x==0){
    if(atomicAdd(&st->arrive,1u)==gridDim.x-1){st->arrive=0;h->ready_bytes[slot]=((unsigned long long)world*m_f*2)|flags;__threadfence_system();h->ready_seq[slot]=s;__threadfence_system();}
    if(atomicAdd(&st->done,1u)==gridDim.x-1){st->done=0;st->seq=s;}
  }
}
// out (BF16, this rank's block) chunk = BF16(sum in rank order of the BF16 partials of block `rank`); this rank's own is
// read back from its send slot (the rounded values it sent)
__global__ void arn_rows_finish_bf16r_kernel(__nv_bfloat16* out,long long m_f,long long off_f,int rank,int world,
                                             const Host* h,DevState* st,unsigned long long split,int wait=1){
  const unsigned long long s=st->fseq+1;const int slot=(int)(s%NSLOT);
  if(wait&&threadIdx.x==0){
    const bool big=split&&(unsigned long long)m_f*2>=split;
    for(int r=0;r<world;++r){
      if(r==rank)continue;
      const bool two=big&&((st->dual_mask>>r)&1u);
      long long spins=0;
      while(h->recv_flag[r][0][slot]!=s||(two&&h->recv_flag[r][1][slot]!=s)){if(++spins>(1ll<<34))__trap();}
    }
  }
  __syncthreads();
  const long long stride=(long long)gridDim.x*blockDim.x,first=(long long)blockIdx.x*blockDim.x+threadIdx.x;
  const __nv_bfloat162* mine=reinterpret_cast<const __nv_bfloat162*>(reinterpret_cast<const __nv_bfloat16*>(h->send[slot])+(long long)rank*m_f);
  for(long long i=first;i<m_f/2;i+=stride){
    float2 acc=make_float2(0.f,0.f);
    for(int r=0;r<world;++r){
      const __nv_bfloat162 b=r==rank?mine[i]:__ldcv(reinterpret_cast<const __nv_bfloat162*>(reinterpret_cast<const __nv_bfloat16*>(h->recv[r][slot])+(long long)rank*m_f)+i);
      const float2 x=__bfloat1622float2(b);
      if(r==0)acc=x;else{acc.x=__fadd_rn(acc.x,x.x);acc.y=__fadd_rn(acc.y,x.y);}
    }
    reinterpret_cast<__nv_bfloat162*>(out+off_f)[i]=__floats2bfloat162_rn(acc.x,acc.y);
  }
  __threadfence();__syncthreads();
  if(threadIdx.x==0&&atomicAdd(&st->fdone,1u)==gridDim.x-1){st->fdone=0;st->fseq=s;}
}
// ag: `out` is the whole buffer, `own` this rank's block (copied into its place); else (FP32) `out` is this rank's block,
// `own` the whole partial buffer: out chunk = sum over r in rank order of block `rank` of rank r's partial
// GLM53_RDMA_ARN_WAIT_SPLIT=1: the row finish kernels' wait for the peers' flags as its own one-CTA launch before them
// (then launched with wait = 0): a finish kernel issued early (comm stream, overlapped with compute) otherwise holds up to
// GLM53_RDMA_ARN_BIG_BLOCKS CTAs spinning on the SMs until the data lands. `two_at`: the split test's byte count.
__global__ void arn_rows_wait_kernel(int rank,int world,unsigned long long two_at,const Host* h,const DevState* st,unsigned long long split){
  const unsigned long long s=st->fseq+1;const int slot=(int)(s%NSLOT);
  if(threadIdx.x!=0)return;
  const bool big=split&&two_at>=split;
  for(int r=0;r<world;++r){
    if(r==rank)continue;
    const bool two=big&&((st->dual_mask>>r)&1u);
    long long spins=0;
    while(h->recv_flag[r][0][slot]!=s||(two&&h->recv_flag[r][1][slot]!=s)){if(++spins>(1ll<<34))__trap();}
  }
}
static bool arn_wait_split(){static const bool on=[]{const char* e=spark_env("SPARK_RDMA_ARN_WAIT_SPLIT","GLM53_RDMA_ARN_WAIT_SPLIT");return e&&e[0]=='1';}();return on;}
__global__ void arn_rows_finish_kernel(unsigned char* out,const unsigned char* own,long long blk,long long off,long long m,int rank,int world,
                                       int ag,const Host* h,DevState* st,unsigned long long split,int wait=1){
  const unsigned long long s=st->fseq+1;const int slot=(int)(s%NSLOT);
  if(wait&&threadIdx.x==0){
    const bool big=split&&(unsigned long long)m>=split;
    for(int r=0;r<world;++r){
      if(r==rank)continue;
      const bool two=big&&((st->dual_mask>>r)&1u);
      long long spins=0;
      while(h->recv_flag[r][0][slot]!=s||(two&&h->recv_flag[r][1][slot]!=s)){if(++spins>(1ll<<34))__trap();}
    }
  }
  __syncthreads();
  const long long stride=(long long)gridDim.x*blockDim.x,first=(long long)blockIdx.x*blockDim.x+threadIdx.x;
  if(ag==1){
    for(int r=0;r<world;++r){
      if(r==rank)copy16(out+(long long)r*blk+off,own+off,m,first,stride);
      else copy16_cv(out+(long long)r*blk+off,h->recv[r][slot]+(long long)r*m,m,first,stride);
    }
  } else if(ag==2){
    for(int r=0;r<world;++r){
      if(r==rank)copy16(out+(long long)r*blk+off,own+(long long)rank*blk+off,m,first,stride);
      else copy16_cv(out+(long long)r*blk+off,h->recv[r][slot]+(long long)rank*m,m,first,stride);
    }
  } else {
    const float* mine=reinterpret_cast<const float*>(own+(long long)rank*blk+off);float* o=reinterpret_cast<float*>(out+off);
    for(long long i=first;i<m/16;i+=stride){
      float4 acc=make_float4(0.f,0.f,0.f,0.f);
      for(int r=0;r<world;++r){
        const float4 x=r==rank?reinterpret_cast<const float4*>(mine)[i]:__ldcv(reinterpret_cast<const float4*>(h->recv[r][slot]+(long long)rank*m)+i);
        if(r==0)acc=x;else{acc.x=__fadd_rn(acc.x,x.x);acc.y=__fadd_rn(acc.y,x.y);acc.z=__fadd_rn(acc.z,x.z);acc.w=__fadd_rn(acc.w,x.w);}
      }
      reinterpret_cast<float4*>(o)[i]=acc;
    }
  }
  __threadfence();__syncthreads();
  if(threadIdx.x==0&&atomicAdd(&st->fdone,1u)==gridDim.x-1){st->fdone=0;st->fseq=s;}
}

__global__ void arn_materialize_kernel(float* data,long long n,int rank,int world,const Host* h,const DevState* st,int round){
  const int slot=(int)(st->seq%NSLOT);
  for(long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=(long long)gridDim.x*blockDim.x){
    float acc=0.f;
    for(int r=0;r<world;++r){
      const float x=r==rank?data[i]:__ldcv(reinterpret_cast<const float*>(h->recv[r][slot])+i);
      acc=r==0?x:__fadd_rn(acc,x);
    }
    if(round)acc=__half2float(__float2half_rn(acc));
    data[i]=acc;
  }
}

// RoCE devices with the IPv4 address and netmask of their netdev.
std::vector<DevInfo> local_devices(){
  std::vector<DevInfo> out;int n=0;ibv_device** list=ibv_get_device_list(&n);
  ifaddrs* ifa=nullptr;getifaddrs(&ifa);
  for(int i=0;i<n;++i){
    const char* name=ibv_get_device_name(list[i]);
    std::string dir=std::string("/sys/class/infiniband/")+name+"/device/net";
    DIR* d=opendir(dir.c_str());if(!d)continue;
    std::string netdev;while(dirent* e=readdir(d)){if(e->d_name[0]!='.'){netdev=e->d_name;break;}}closedir(d);
    for(ifaddrs* a=ifa;a;a=a->ifa_next){
      if(!a->ifa_addr||a->ifa_addr->sa_family!=AF_INET||netdev!=a->ifa_name)continue;
      DevInfo di{};snprintf(di.name,sizeof di.name,"%s",name);
      di.ip=((sockaddr_in*)a->ifa_addr)->sin_addr.s_addr;di.mask=((sockaddr_in*)a->ifa_netmask)->sin_addr.s_addr;
      out.push_back(di);break;
    }
  }
  freeifaddrs(ifa);ibv_free_device_list(list);
  std::sort(out.begin(),out.end(),[](const DevInfo& a,const DevInfo& b){return strcmp(a.name,b.name)<0;});
  return out;
}

// The GID index holding the IPv4-mapped RoCE v2 address `ip`.
int find_gid(ibv_context* ctx,const char* name,uint32_t ip){return rdma_ipv4_v2_gid(ctx,name,ip,"SPARK_RDMA_ARN_GID","GLM53_RDMA_ARN_GID");}

Dev* open_dev(const DevInfo& di){
  for(Dev* d:g_devs)if(d->name==di.name)return d;
  int n=0;ibv_device** list=ibv_get_device_list(&n);ibv_device* dev=nullptr;
  for(int i=0;i<n;++i)if(!strcmp(ibv_get_device_name(list[i]),di.name))dev=list[i];
  Dev* d=new Dev;d->name=di.name;d->ip=di.ip;
  if(dev)d->ctx=ibv_open_device(dev);
  ibv_free_device_list(list);
  if(!d->ctx){fprintf(stderr,"[rdma_arn] cannot open %s\n",di.name);return nullptr;}
  d->pd=ibv_alloc_pd(d->ctx);
  d->mr=d->pd?ibv_reg_mr(d->pd,g_host,sizeof(Host),IBV_ACCESS_LOCAL_WRITE|IBV_ACCESS_REMOTE_WRITE):nullptr;
  d->gid_index=find_gid(d->ctx,di.name,di.ip);
  if(!d->mr||d->gid_index<0){fprintf(stderr,"[rdma_arn] %s: pd/mr/gid setup failed (gid %d)\n",di.name,d->gid_index);return nullptr;}
  g_devs.push_back(d);return d;
}

bool qp_to_rts(Link& L,int peer,int l){
  const ibv_mtu mtu=rdma_path_mtu(L.mtu_mine,L.remote.mtu);L.mtu=mtu;
  ibv_qp_attr a{};a.qp_state=IBV_QPS_INIT;a.pkey_index=0;a.port_num=1;a.qp_access_flags=IBV_ACCESS_REMOTE_WRITE|IBV_ACCESS_LOCAL_WRITE;
  if(!rdma_modify_qp(L.qp,&a,IBV_QP_STATE|IBV_QP_PKEY_INDEX|IBV_QP_PORT|IBV_QP_ACCESS_FLAGS,"rdma_arn",l,"INIT",mtu,peer))return false;
  ibv_qp_attr r{};r.qp_state=IBV_QPS_RTR;r.path_mtu=mtu;r.dest_qp_num=L.remote.qpn;r.rq_psn=L.remote.psn;
  r.max_dest_rd_atomic=1;r.min_rnr_timer=12;r.ah_attr.is_global=1;r.ah_attr.port_num=1;
  memcpy(r.ah_attr.grh.dgid.raw,L.remote.gid,16);r.ah_attr.grh.sgid_index=L.dev->gid_index;r.ah_attr.grh.hop_limit=1;
  if(!rdma_modify_qp(L.qp,&r,IBV_QP_STATE|IBV_QP_AV|IBV_QP_PATH_MTU|IBV_QP_DEST_QPN|IBV_QP_RQ_PSN|IBV_QP_MAX_DEST_RD_ATOMIC|IBV_QP_MIN_RNR_TIMER,"rdma_arn",l,"RTR",mtu,peer))return false;
  ibv_qp_attr t{};t.qp_state=IBV_QPS_RTS;t.timeout=14;t.retry_cnt=7;t.rnr_retry=7;t.sq_psn=0;t.max_rd_atomic=1;
  return rdma_modify_qp(L.qp,&t,IBV_QP_STATE|IBV_QP_TIMEOUT|IBV_QP_RETRY_CNT|IBV_QP_RNR_RETRY|IBV_QP_SQ_PSN|IBV_QP_MAX_QP_RD_ATOMIC,"rdma_arn",l,"RTS",mtu,peer);
}

void post_write(Link& L,const void* local,size_t bytes,uint64_t remote,bool signaled){
  ibv_sge sge{};sge.addr=(uintptr_t)local;sge.length=(uint32_t)bytes;sge.lkey=L.dev->mr->lkey;
  ibv_send_wr wr{},*bad=nullptr;wr.opcode=IBV_WR_RDMA_WRITE;wr.sg_list=&sge;wr.num_sge=1;
  wr.send_flags=(signaled?IBV_SEND_SIGNALED:0)|(bytes<=64?IBV_SEND_INLINE:0);
  wr.wr.rdma.remote_addr=remote;wr.wr.rdma.rkey=L.remote.rkey;
  if(ibv_post_send(L.qp,&wr,&bad)){fprintf(stderr,"[rdma_arn] post_send failed\n");std::abort();}
}

// The serving thread alone opens/closes an input wait. Proxies may sleep
// only after the existing backoff and with no outstanding CQ completions.
// 0 = active, 1 = waiting for input, 2 = one or more proxies may be parked.
alignas(64) int input_wait = 0;

void park_proxy(){
  int expected=1;
  if(!__atomic_compare_exchange_n(&input_wait,&expected,2,false,__ATOMIC_ACQ_REL,__ATOMIC_ACQUIRE)
     && expected!=2)return;
  // The kernel checks the word again before parking. Bound the wait even
  // if GPU work from an earlier frame arrives while the CPU awaits input.
  const timespec timeout{0,10000000};
  if(syscall(SYS_futex,&input_wait,FUTEX_WAIT_PRIVATE,2,&timeout,nullptr,0)<0
     && errno!=ETIMEDOUT && errno!=EAGAIN && errno!=EINTR){
    // A sandbox may disallow futex. Retain the ordinary polling backoff.
    const timespec pause{0,100000};
    nanosleep(&pause,nullptr);
  }
}

void proxy_loop(int j){
  Peer& P=g_peers[j];unsigned long long s=1;
  const uint64_t recv_dst=P.addr+offsetof(Host,recv)+(uint64_t)g_rank*NSLOT*SLOT_BYTES;
  // signaled writes (one flag per call and link) not yet reaped: up to MAXOUT calls stay on the wire per link, so a
  // pipelined large allreduce keeps the links busy (the old loop waited for every call's completion before the next)
  constexpr int MAXOUT=8;int out[MAXL]={0,0};
  auto reap=[&](int l,bool block){
    ibv_wc wc[8];int got;
    do{got=ibv_poll_cq(P.link[l].cq,8,wc);}while(block&&got==0);
    if(got<0){fprintf(stderr,"[rdma_arn] poll error peer %d link %d\n",j,l);std::abort();}
    for(int i=0;i<got;++i)if(wc[i].status!=IBV_WC_SUCCESS){fprintf(stderr,"[rdma_arn] completion error peer %d link %d: %d\n",j,l,(int)wc[i].status);std::abort();}
    out[l]-=got;
  };
  // idle back-off (GLM53_RDMA_ARN_IDLE_US, default 5000; 0: always spin): with no call for that long (no request
  // being served) the loop polls every ~100 us instead of spinning a core; while serving, calls come far more often
  // and it never sleeps. Longer sleeps below require a host wake on input.
  static const long long idle_us=[]{const char* e=spark_env("SPARK_RDMA_ARN_IDLE_US","GLM53_RDMA_ARN_IDLE_US");return e?std::atoll(e):5000ll;}();
  auto last=std::chrono::steady_clock::now();unsigned spins=0;bool idle=false;
  while(!g_stop.load(std::memory_order_relaxed)){
    const int slot=(int)(s%NSLOT);
    if(g_host->ready_seq[slot]!=s){
      for(int l=0;l<P.nlink;++l)if(out[l])reap(l,false);
      if(idle){
        // Keep short gaps and in-flight transfers on the original path.
        // A metrics-only wake should not re-arm the 5 ms busy period.
        if(!out[0]&&!out[1]&&__atomic_load_n(&input_wait,__ATOMIC_ACQUIRE)
           && std::chrono::steady_clock::now()-last>std::chrono::milliseconds(50)){
          park_proxy();
        }else{
          timespec ts{0,100000};nanosleep(&ts,nullptr);
        }
        continue;
      }
      if(idle_us>0&&++spins>=4096){
        spins=0;
        idle=std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now()-last).count()>idle_us;
      }
      asm volatile("yield");continue;
    }
    if(idle_us>0){last=std::chrono::steady_clock::now();spins=0;idle=false;}
    std::atomic_thread_fence(std::memory_order_acquire);
    const unsigned long long rb=g_host->ready_bytes[slot];
    const size_t all=(size_t)(rb&BYTES_MASK);const unsigned long long mode=rb&(MODE_RS|MODE_AG);const size_t esz=(rb&MODE_BF16)?2:4;
    // the byte range of the slot this peer gets
    const bool wire = mode==comb_wire::tag;
    size_t r0=0,bytes=all;
    if(wire){
      const int peer=comb_wire::peer_index(g_rank,j);
      r0=(size_t)peer*comb_wire::span(g_world);
      bytes=comb_wire::length(rb,peer);
    }else if(mode){const long long n=(long long)(all/esz);const int k=mode==MODE_RS?j:g_rank;r0=(size_t)part_lo(n,k,g_world)*esz;bytes=(size_t)part_lo(n,k+1,g_world)*esz-r0;}
    const uint64_t dst=recv_dst+(uint64_t)slot*SLOT_BYTES+(wire?0:r0);
    const size_t nominal=wire?2ull*comb_wire::count(rb):bytes;
    const bool two=P.nlink==2&&g_split&&nominal>=g_split;
    const size_t part[2]={two?((bytes/2+63)&~(size_t)63):bytes,0};
    const int nl=two?2:1;
    for(int l=0;l<nl;++l){
      while(out[l]>=MAXOUT)reap(l,true);
      const size_t off=l==0?0:part[0],len=l==0?part[0]:bytes-part[0];
      // A rank without live CED rows publishes only the ordered flag.
      if(len) post_write(P.link[l],g_host->send[slot]+r0+off,len,dst+off,false);
      g_host->flag_src[j][l][slot]=s;
      post_write(P.link[l],&g_host->flag_src[j][l][slot],8,P.addr+offsetof(Host,recv_flag)+(((uint64_t)g_rank*MAXL+l)*NSLOT+slot)*8,true);
      ++out[l];
    }
    for(int l=0;l<nl;++l)if(out[l])reap(l,false);
    ++s;
  }
}

bool kv_put(KvSet set,const std::string& k,const void* v,size_t n){return set(k.c_str(),v,n)==0;}
bool kv_take(KvGet get,const std::string& k,void* v,size_t n){return get(k.c_str(),v,n)==0;}
} // namespace

extern "C" void ds41_arn_input_wait(int waiting){
  if(waiting){
    __atomic_store_n(&input_wait,1,__ATOMIC_RELEASE);
  }else if(__atomic_exchange_n(&input_wait,0,__ATOMIC_ACQ_REL)==2){
    syscall(SYS_futex,&input_wait,FUTEX_WAKE_PRIVATE,INT_MAX,nullptr,nullptr,0);
  }
}

// rank/world from the process group; kv_set/kv_get wrap its TCPStore (blocking get). 0 on success.
extern "C" int glm53_rdma_arn_init(int rank,int world,KvSet kv_set,KvGet kv_get){
  if(g_host)return 0;
  if(world<2||world>MAXW||rank<0||rank>=world)return 20;
  g_rank=rank;g_world=world;
  if(glm53_host_alloc_mapped((void**)&g_host,sizeof(Host))!=cudaSuccess)return 1;
  memset((void*)g_host,0,sizeof(Host));
  if(cudaHostGetDevicePointer((void**)&g_host_dev,g_host,0)!=cudaSuccess)return 2;
  if(cudaMalloc(&g_state,sizeof(DevState))!=cudaSuccess)return 3;cudaMemset(g_state,0,sizeof(DevState));
  {const char* k=spark_env("SPARK_RDMA_ARN_SPLIT_KB","GLM53_RDMA_ARN_SPLIT_KB");g_split=(unsigned long long)(k?std::atoi(k):32)*1024;}
  // 1. publish this rank's devices, read everyone's
  std::vector<DevInfo> mine=local_devices();
  uint32_t nd=(uint32_t)mine.size();
  std::vector<uint8_t> blob(4+nd*sizeof(DevInfo));memcpy(blob.data(),&nd,4);memcpy(blob.data()+4,mine.data(),nd*sizeof(DevInfo));
  if(!kv_put(kv_set,"arn/dev/"+std::to_string(rank),blob.data(),blob.size()))return 4;
  std::vector<std::vector<DevInfo>> all(world);
  for(int r=0;r<world;++r){
    std::vector<uint8_t> b(4+16*sizeof(DevInfo));
    if(!kv_take(kv_get,"arn/dev/"+std::to_string(r),b.data(),b.size()))return 5;
    uint32_t c;memcpy(&c,b.data(),4);if(c>16)return 6;all[r].resize(c);memcpy(all[r].data(),b.data()+4,c*sizeof(DevInfo));
  }
  // 2. per peer: links = same-subnet device pairs, ordered by the lower rank's device name; create the QPs
  for(int j=0;j<world;++j){
    if(j==rank)continue;Peer& P=g_peers[j];P.rank=j;
    const int lo=std::min(rank,j);
    std::vector<std::pair<const DevInfo*,const DevInfo*>> pairs;   // (lower rank's device, higher rank's device)
    for(const DevInfo& a:all[lo])for(const DevInfo& b:all[lo==rank?j:rank])
      if((a.ip&a.mask)==(b.ip&b.mask)&&a.mask==b.mask)pairs.push_back({&a,&b});
    if(pairs.empty()){fprintf(stderr,"[rdma_arn] rank%d: no RoCE subnet shared with rank%d\n",rank,j);return 7;}
    P.nlink=(int)std::min<size_t>(pairs.size(),MAXL);
    const char* single=spark_env("SPARK_RDMA_ARN_SINGLE","GLM53_RDMA_ARN_SINGLE");if(single&&!strcmp(single,"1"))P.nlink=1;
    for(int l=0;l<P.nlink;++l){
      const DevInfo& local=rank==lo?*pairs[l].first:*pairs[l].second;
      Link& L=P.link[l];L.dev=open_dev(local);if(!L.dev)return 8;
      L.cq=ibv_create_cq(L.dev->ctx,64,nullptr,nullptr,0);if(!L.cq)return 9;
      ibv_qp_init_attr qa{};qa.send_cq=L.cq;qa.recv_cq=L.cq;qa.qp_type=IBV_QPT_RC;qa.cap.max_send_wr=64;qa.cap.max_recv_wr=1;
      qa.cap.max_send_sge=1;qa.cap.max_recv_sge=1;qa.cap.max_inline_data=64;
      L.qp=ibv_create_qp(L.dev->pd,&qa);if(!L.qp)return 10;
    }
    PeerInfo pi{};pi.addr=(uint64_t)(uintptr_t)g_host;pi.nlink=(uint32_t)P.nlink;
    for(int l=0;l<P.nlink;++l){
      Link& L=P.link[l];ibv_gid gid;if(ibv_query_gid(L.dev->ctx,1,L.dev->gid_index,&gid))return 11;
      pi.link[l].qpn=L.qp->qp_num;pi.link[l].psn=0;pi.link[l].rkey=L.dev->mr->rkey;memcpy(pi.link[l].gid,gid.raw,16);
      pi.link[l].mtu=L.mtu_mine=rdma_port_mtu(L.dev->ctx,"rdma_arn");
    }
    if(!kv_put(kv_set,"arn/qp/"+std::to_string(rank)+"/"+std::to_string(j),&pi,sizeof pi))return 12;
  }
  // 3. connect
  unsigned int dual_mask=0;
  for(int j=0;j<world;++j){
    if(j==rank)continue;Peer& P=g_peers[j];PeerInfo pi{};
    if(!kv_take(kv_get,"arn/qp/"+std::to_string(j)+"/"+std::to_string(rank),&pi,sizeof pi))return 13;
    if((int)pi.nlink!=P.nlink){fprintf(stderr,"[rdma_arn] link count with rank%d differs (%d vs %u)\n",j,P.nlink,pi.nlink);return 14;}
    P.addr=pi.addr;
    if(P.nlink==2)dual_mask|=(1u<<j);
    for(int l=0;l<P.nlink;++l){P.link[l].remote=pi.link[l];if(!qp_to_rts(P.link[l],j,l))return 15;}
  }
  if(!dual_mask)g_split=0;
  if(cudaMemcpy(&g_state->dual_mask,&dual_mask,sizeof(dual_mask),cudaMemcpyHostToDevice)!=cudaSuccess)return 18;
  // 4. barrier: every QP of every rank is RTS before anyone writes
  {const char ok='1';if(!kv_put(kv_set,"arn/ready/"+std::to_string(rank),&ok,1))return 16;
   for(int r=0;r<world;++r){char c;if(!kv_take(kv_get,"arn/ready/"+std::to_string(r),&c,1))return 17;}}
  // 5. one proxy per peer, pinned to same-L3 Cortex-A725 little cores (SPARK_RDMA_ARN_CPUS, default "14,13,12")
  //    Keeping peers in one L3 cluster avoids cross-cluster snooping on g_host while keeping X925 thermal zones 5-9C cooler.
  std::vector<int> cpus;{const char* c=spark_env("SPARK_RDMA_ARN_CPUS","GLM53_RDMA_ARN_CPUS");std::string s=c?c:"14,13,12";size_t p=0;
    while(p<s.size()){size_t q=s.find(',',p);cpus.push_back(std::atoi(s.substr(p,q-p).c_str()));if(q==std::string::npos)break;p=q+1;}}
  int k=0;
  for(int j=0;j<world;++j){
    if(j==rank)continue;std::thread t(proxy_loop,j);
    char nm[16];snprintf(nm,sizeof nm,"glm53-arn%d",j);pthread_setname_np(t.native_handle(),nm);
    const int cpu=k<(int)cpus.size()?cpus[k]:-1;++k;
    if(cpu>=0){cpu_set_t set;CPU_ZERO(&set);CPU_SET(cpu,&set);
      if(pthread_setaffinity_np(t.native_handle(),sizeof(set),&set))fprintf(stderr,"[rdma_arn] affinity cpu%d failed\n",cpu);}
    t.detach();
  }
  for(int j=0;j<world;++j){
    if(j==rank)continue;const Peer& P=g_peers[j];
    fprintf(stderr,"[rdma_arn] rank%d<->rank%d:",rank,j);
    for(int l=0;l<P.nlink;++l)fprintf(stderr," %s(gid %d, mtu %d)",P.link[l].dev->name.c_str(),P.link[l].dev->gid_index,rdma_mtu_bytes(P.link[l].mtu));
    fprintf(stderr,"\n");
  }
  fprintf(stderr,"[rdma_arn] rank%d/%d ready: slots=%d x %zu KiB split>=%llu B\n",rank,world,NSLOT,SLOT_BYTES/1024,g_split);
  return 0;
}
extern "C" size_t glm53_rdma_arn_max_bytes(){return SLOT_BYTES;}
static int arn_blocks(long long n){int b=(int)((n+1023)/1024);return b>32?32:(b<1?1:b);}
extern "C" int glm53_rdma_arn_cuda(float* data,long long n,cudaStream_t s){
  if(!g_host||n<1||(size_t)n*4>SLOT_BYTES)return 1;
  arn_kernel<true><<<arn_blocks(n),256,0,s>>>(data,n,g_rank,g_world,g_host_dev,g_state,g_split);
  return (int)cudaGetLastError();
}
extern "C" int glm53_rdma_arn_send_cuda(float* data,long long n,cudaStream_t s){
  if(!g_host||n<1||(size_t)n*4>SLOT_BYTES)return 1;
  arn_kernel<false><<<arn_blocks(n),256,0,s>>>(data,n,g_rank,g_world,g_host_dev,g_state,g_split);
  return (int)cudaGetLastError();
}
extern "C" int ds41_arn_hc_cuda(const void* in,const void* res,const float* post,const float* comb,const float* pre,
                                    void* y,void* preout,int rows,cudaStream_t stream){
  // 1..8 rows need at most 20 blocks on the GB10. Never let a waiting
  // block prevent other senders from becoming resident.
  if(!g_host || rows<1 || rows>8 || g_world<2 || g_world>3) return 1;
  const int n=rows*5120, grid=(n/8+255)/256;
  ds41_arn_hc_kernel<<<grid,256,0,stream>>>((const __nv_bfloat16*)in,(const uint4*)res,post,comb,pre,
      (uint4*)y,(uint4*)preout,n,g_rank,g_world,g_host_dev,g_state,g_split);
  return (int)cudaGetLastError();
}
extern "C" int glm53_rdma_arn_b16_cuda(const void* in,void* out,long long n,cudaStream_t s){
  if(!g_host||n<8||n%8||(size_t)n*2>SLOT_BYTES||((size_t)in&15)||((size_t)out&15))return 1;
  arn_b16_kernel<<<arn_blocks(n/2),256,0,s>>>((const __nv_bfloat16*)in,(__nv_bfloat16*)out,n,g_rank,g_world,g_host_dev,g_state,g_split);
  return (int)cudaGetLastError();
}
// Large allreduce: slot-sized chunks, each a reduce-scatter call and an all-gather call. Iteration t publishes RS(t)
// and (inside rs_finish) AG(t - K), finishes RS(t - K) and AG(t - 2K): the finishes of iteration t are exactly the
// publications of iteration t - K in the same order, so the device counters stay monotonic. Slot reuse: a slot is
// rewritten 2 NSLOT / 2 calls later; at most ~4K + skew calls are unfinished (K = GLM53_RDMA_ARN_PIPE, 3; NSLOT 32).
// GLM53_RDMA_ARN_RSAG=0: one-shot calls (every peer gets the whole chunk), K in flight.
extern "C" int glm53_rdma_arn_big_cuda(float* data,long long n,cudaStream_t s){
  if(!g_host||n<1)return 1;
  static const bool rsag=[]{const char* e=spark_env("SPARK_RDMA_ARN_RSAG","GLM53_RDMA_ARN_RSAG");return !(e&&e[0]=='0');}();
  static const int K=[]{const char* e=spark_env("SPARK_RDMA_ARN_PIPE","GLM53_RDMA_ARN_PIPE");int k=e?std::atoi(e):3;return k<1?1:(k>6?6:k);}();
  const long long chunk=(long long)(SLOT_BYTES/4),nch=(n+chunk-1)/chunk;
  auto len=[&](long long i){return std::min(chunk,n-i*chunk);};
  // more blocks than the small path (GLM53_RDMA_ARN_BIG_BLOCKS, 96): a 1 MiB chunk per kernel
  static const int nb=[]{const char* e=spark_env("SPARK_RDMA_ARN_BIG_BLOCKS","GLM53_RDMA_ARN_BIG_BLOCKS");int b=e?std::atoi(e):96;return b<1?1:b;}();
  auto blocks=[&](long long m){long long b=(m/4+255)/256;return (int)std::max(1ll,std::min<long long>(nb,b));};
  if(!rsag){
    for(long long i=0;i<nch;++i){
      arn_send_kernel<<<blocks(len(i)),256,0,s>>>(data+i*chunk,len(i),g_host_dev,g_state);
      if(i>=K)arn_finish_kernel<<<blocks(len(i-K)),256,0,s>>>(data+(i-K)*chunk,len(i-K),g_rank,g_world,g_host_dev,g_state,g_split);
    }
    for(long long i=std::max(0ll,nch-K);i<nch;++i)
      arn_finish_kernel<<<blocks(len(i)),256,0,s>>>(data+i*chunk,len(i),g_rank,g_world,g_host_dev,g_state,g_split);
    return (int)cudaGetLastError();
  }
  for(long long t=0;t<nch+2*K;++t){
    if(t<nch)arn_rs_send_kernel<<<blocks(len(t)),256,0,s>>>(data+t*chunk,len(t),g_host_dev,g_state);
    const long long a=t-K,b=t-2*K;
    if(a>=0&&a<nch)arn_rs_finish_kernel<<<blocks(len(a)),256,0,s>>>(data+a*chunk,len(a),g_rank,g_world,g_host_dev,g_state,g_split);
    if(b>=0&&b<nch)arn_ag_finish_kernel<<<blocks(len(b)),256,0,s>>>(data+b*chunk,len(b),g_rank,g_world,g_host_dev,g_state,g_split);
  }
  return (int)cudaGetLastError();
}
// BF16-transport large allreduce (prefill layer outputs): chunks of 2 SLOT_BYTES / 2 elements, the schedule of the
// FP32 path. data ends up as FP32 holding BF16-rounded sums, identical on every rank.
extern "C" int glm53_rdma_arn_big_bf16_cuda(float* data,long long n,cudaStream_t s){
  if(!g_host||n<1)return 1;
  static const int K=[]{const char* e=spark_env("SPARK_RDMA_ARN_PIPE","GLM53_RDMA_ARN_PIPE");int k=e?std::atoi(e):3;return k<1?1:(k>6?6:k);}();
  const long long chunk=(long long)(SLOT_BYTES/2),nch=(n+chunk-1)/chunk;
  auto len=[&](long long i){return std::min(chunk,n-i*chunk);};
  static const int nb=[]{const char* e=spark_env("SPARK_RDMA_ARN_BIG_BLOCKS","GLM53_RDMA_ARN_BIG_BLOCKS");int b=e?std::atoi(e):96;return b<1?1:b;}();
  auto blocks=[&](long long m){long long b=(m/2+255)/256;return (int)std::max(1ll,std::min<long long>(nb,b));};
  for(long long t=0;t<nch+2*K;++t){
    if(t<nch)arn_rs_send_bf16_kernel<<<blocks(len(t)),256,0,s>>>(data+t*chunk,len(t),g_host_dev,g_state);
    const long long a=t-K,b=t-2*K;
    if(a>=0&&a<nch)arn_rs_finish_bf16_kernel<<<blocks(len(a)),256,0,s>>>(data+a*chunk,len(a),g_rank,g_world,g_host_dev,g_state,g_split);
    if(b>=0&&b<nch)arn_ag_finish_bf16_kernel<<<blocks(len(b)),256,0,s>>>(data+b*chunk,len(b),g_rank,g_world,g_host_dev,g_state,g_split);
  }
  return (int)cudaGetLastError();
}
// Calls in flight of the row-block reduce-scatter / all-gather (one call per chunk, so at most about K unfinished, against
// NSLOT 32 slots): GLM53_RDMA_ARN_ROWS_PIPE (3, at most 12; the large allreduce keeps GLM53_RDMA_ARN_PIPE <= 6: it has
// ~4K unfinished). Every chunk's round trip (send kernel, proxy, RDMA write, flag, finish kernel) is a latency the deeper
// pipeline hides: DS41 TP3 32k prefill (two 2048-row parts per pass) 3 -> 7018 ms, 6 6875, 8 6823, 12 6761 (10-26;
// start-ds41.sh / bench/ds41/tp3-run.sh set 12); GLM TP2 prefill level within noise (8k 6390 / 6420 ms, 32k 25640 /
// 25820 ms), so the default stays 3. The sums are per element in rank order whatever the chunking: the same bits.
static int arn_rows_pipe(){
  const char* e=spark_env("SPARK_RDMA_ARN_ROWS_PIPE","GLM53_RDMA_ARN_ROWS_PIPE");
  const int k=e?std::atoi(e):3;return k<1?1:(k>12?12:k);
}

// All ranks need the same bytes from each source. Use the proxy's
// full-slot broadcast (mode 0); gather directly into the two destinations.
// A packet can straddle the end of the first tensor. No concatenation or
// temporary receive matrix is needed. m and offset are measured in bytes.
namespace {
struct AgFields {
  const unsigned char *x, *s;
  unsigned char *out_x, *out_s;
  long long xbytes, sbytes;
  __device__ int length(long long offset) const {
    const long long remain = xbytes+sbytes-offset;
    return int(remain < (long long)SLOT_BYTES ? remain : SLOT_BYTES);
  }
};

template<bool Send>
__global__ void arn_ag_fields(AgFields f, long long off, int rank, int world, Host* h, DevState* st) {
  const unsigned y=blockIdx.y;
  const unsigned long long start=Send ? st->seq : st->fseq;
  const unsigned long long seq=start+y+1;
  const int slot=int(seq%NSLOT);
  off += (long long)y*SLOT_BYTES;
  const int m=f.length(off);
  const int first=blockIdx.x*blockDim.x+threadIdx.x, step=gridDim.x*blockDim.x;
  const long long in_x=f.xbytes-off;
  const int mx=in_x>m ? m : in_x>0 ? int(in_x) : 0;
  const long long soff=off+mx-f.xbytes;
  if constexpr (Send) {
    if (mx) copy16(h->send[slot],f.x+off,mx,first,step);
    if (m>mx) copy16(h->send[slot]+mx,f.s+soff,m-mx,first,step);
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0 && atomicAdd(&st->group_done[y],1u)==gridDim.x-1) {
      st->group_done[y]=0;
      h->ready_bytes[slot]=m;
      __threadfence_system();
      h->ready_seq[slot]=seq;
      __threadfence_system();
      if (atomicAdd(&st->done,1u)==gridDim.y-1) {
        st->done=0;
        st->seq=start+gridDim.y;
      }
    }
  } else {
    for (int r=0;r<world;++r) {
      if (mx) {
        auto* dst=f.out_x+r*f.xbytes+off;
        if (r==rank) copy16(dst,f.x+off,mx,first,step);
        else copy16_cv(dst,h->recv[r][slot],mx,first,step);
      }
      if (m>mx) {
        auto* dst=f.out_s+r*f.sbytes+soff;
        if (r==rank) copy16(dst,f.s+soff,m-mx,first,step);
        else copy16_cv(dst,h->recv[r][slot]+mx,m-mx,first,step);
      }
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x==0 && atomicAdd(&st->fdone,1u)==gridDim.x*gridDim.y-1) {
      st->fdone=0;
      st->fseq=start+gridDim.y;
    }
  }
}

__global__ void arn_ag_fields_wait(AgFields f,long long off,int rank,int world,
                                    const Host* h,const DevState* st,unsigned long long split) {
  if (threadIdx.x!=0) return;
  const auto seq=st->fseq+1+blockIdx.x;
  const int slot=int(seq%NSLOT);
  const int m=f.length(off+(long long)blockIdx.x*SLOT_BYTES);
  for (int r=0;r<world;++r) {
    if (r==rank) continue;
    const bool two=split && (unsigned long long)m>=split && ((st->dual_mask>>r)&1u);
    long long spins=0;
    while (h->recv_flag[r][0][slot]!=seq || (two && h->recv_flag[r][1][slot]!=seq))
      if (++spins>(1ll<<34)) __trap();
  }
}

static int ag_fields_launch(AgFields f, int rank, int world, int group, int depth,
                            Host* h, DevState* st, unsigned long long split, cudaStream_t stream) {
  if (!h || !st || rank<0 || rank>=world || (world!=2 && world!=3) ||
      group<1 || group>4 || depth<1 || depth>12 || !f.x || !f.out_x ||
      (f.sbytes && (!f.s || !f.out_s)) || f.xbytes<=0 || f.sbytes<0 ||
      f.xbytes>(1ll<<40) || f.sbytes>(1ll<<40) ||
      ((uintptr_t(f.x)|uintptr_t(f.s)|uintptr_t(f.out_x)|uintptr_t(f.out_s)|
        uintptr_t(f.xbytes)|uintptr_t(f.sbytes))&15)) return 1;
  // At most depth+group packets ahead, <= half the ring in both directions.
  static_assert(NSLOT>=2*(12+4));
  const long long total=f.xbytes+f.sbytes;
  const int packets=int((total+SLOT_BYTES-1)/SLOT_BYTES);
  auto grid=[&](long long off,int count) {
    return dim3(unsigned(std::min(96ll,(total-off+4095)/4096)),count);
  };
  for (int t=0;t<packets+depth;) {
    const int a=t-depth;
    if (t>=packets && a<0) { t=depth; continue; }
    int w=std::min(group,depth);
    if (t<packets) w=std::min(w,packets-t);
    w=std::min(w,a<0 ? depth-t : packets-a);
    if (t<packets) {
      const long long off=(long long)t*SLOT_BYTES;
      arn_ag_fields<true><<<grid(off,w),256,0,stream>>>(f,off,rank,world,h,st);
    }
    if (a>=0) {
      const long long off=(long long)a*SLOT_BYTES;
      arn_ag_fields_wait<<<w,32,0,stream>>>(f,off,rank,world,h,st,split);
      arn_ag_fields<false><<<grid(off,w),256,0,stream>>>(f,off,rank,world,h,st);
    }
    t+=w;
  }
  return int(cudaGetLastError());
}
} // namespace

extern "C" int ds41_arn_fields_cuda(const void* x,void* q,long long m,const void* s,void* scales,
                                    long long n,int group,cudaStream_t stream) {
  AgFields f{static_cast<const unsigned char*>(x),static_cast<const unsigned char*>(s),
             static_cast<unsigned char*>(q),static_cast<unsigned char*>(scales),m,n};
  static const int depth=arn_rows_pipe();
  const int rc=ag_fields_launch(f,g_rank,g_world,group,depth,g_host_dev,g_state,g_split,stream);
  if (!rc) {
    if (n) {
      static const int trace=(std::fprintf(stderr,"[rdma_arn] paired FFN gather group=%d\n",group),1);
      (void)trace;
    } else {
      static const int trace=(std::fprintf(stderr,"[rdma_arn] full-slot gather group=%d\n",group),1);
      (void)trace;
    }
  }
  return rc;
}

// CED hidden rows are a disjoint set on each rank. All ranks know
// all three sizes from the same prompt geometry. Use the existing
// full-slot broadcast descriptor and request only actual bytes.
// Empty pieces still participate in the sequence/flag protocol.
namespace {
struct CedLengths {
  long long bytes[3];
  __host__ __device__ long long piece(int r,long long offset) const {
    const auto left = bytes[r]-offset;
    return left<=0 ? 0 : left<(long long)SLOT_BYTES ? left : (long long)SLOT_BYTES;
  }
};
__global__ void arn_ced_finish(unsigned char* out,const unsigned char* mine,CedLengths sizes,
                               long long off,int rank,int world,const Host* h,DevState* st,
                               unsigned long long split) {
  const auto s=st->fseq+1;
  const int slot=int(s%NSLOT);
  if(threadIdx.x==0){
    for(int r=0;r<world;++r){
      if(r==rank) continue;
      // The proxy chooses the number of links using this sender's
      // actual length, including a possible zero in a partial round.
      const bool two=split && (unsigned long long)sizes.piece(r,off)>=split &&
                     ((st->dual_mask>>r)&1u);
      long long spins=0;
      while(h->recv_flag[r][0][slot]!=s||(two&&h->recv_flag[r][1][slot]!=s)){
        if(++spins>(1ll<<34)) __trap();
      }
    }
  }
  __syncthreads();
  const long long first=(long long)blockIdx.x*blockDim.x+threadIdx.x;
  const long long stride=(long long)gridDim.x*blockDim.x;
  long long at=0;
  for(int r=0;r<world;++r){
    const auto m=sizes.piece(r,off);
    if(m){
      if(r==rank) copy16(out+at+off,mine+off,m,first,stride);
      else copy16_cv(out+at+off,h->recv[r][slot],m,first,stride);
    }
    at+=sizes.bytes[r];
  }
  __threadfence();__syncthreads();
  if(threadIdx.x==0&&atomicAdd(&st->fdone,1u)==gridDim.x-1){st->fdone=0;st->fseq=s;}
}
} // namespace

extern "C" int ds41_arn_ced_cuda(const void* in,void* out,const long long* bytes,
                                 int world,cudaStream_t stream){
  if(!g_host || !bytes || !out || world!=g_world || (world!=2 && world!=3)) return 1;
  CedLengths sizes{};
  long long maximum=0;
  for(int r=0;r<world;++r){
    if(bytes[r]<0 || bytes[r]>(1ll<<43) || bytes[r]%128) return 1;
    sizes.bytes[r]=bytes[r];
    maximum=std::max(maximum,bytes[r]);
  }
  if(!maximum || (sizes.bytes[g_rank] && !in) ||
     ((uintptr_t(out)|uintptr_t(in))&15)) return 1;
  const auto* src=static_cast<const unsigned char*>(in);
  auto* dst=static_cast<unsigned char*>(out);
  static const int depth=arn_rows_pipe();
  const long long rounds=(maximum+SLOT_BYTES-1)/SLOT_BYTES;
  auto blocks=[](long long n) { return int(std::max(1ll,std::min(96ll,(n+4095)/4096))); };
  for(long long t=0;t<rounds+depth;++t) {
    if(t<rounds){
      const long long off=t*SLOT_BYTES, n=sizes.piece(g_rank,off);
      // No read at n=0. A null input is valid on an entirely empty sender.
      const float* p=n?reinterpret_cast<const float*>(src+off):nullptr;
      arn_send_kernel<<<blocks(n),256,0,stream>>>(p,n/4,g_host_dev,g_state);
    }
    if(t>=depth){
      const long long off=(t-depth)*SLOT_BYTES;
      arn_ced_finish<<<blocks(maximum-off),256,0,stream>>>(
          dst,src,sizes,off,g_rank,world,g_host_dev,g_state,g_split);
    }
  }
  return (int)cudaGetLastError();
}

// Stream only live CED records. Each kernel receives one small by-value
// descriptor per row in this slot. The complete packet is produced in
// registered memory and unpacked straight into position order on receipt.
// Source matrices are neither concatenated nor individually gathered.
namespace {
constexpr int CED_H = 2560;       // 4 * 5120 BF16 values in 16-byte words
constexpr int CED_W = CED_H + 2; // also four FP32 mixes, count, zero fill
constexpr int CED_ROWS = int(SLOT_BYTES / (16 * CED_W));
constexpr int CED_CTA = 5;
static_assert(CED_ROWS == 25 && CED_H == 2 * CED_CTA * 256);
struct CedSource {
  const uint4* h;
  const uint4* mix;
  const unsigned* count;
};
struct CedRun { CedSource src; int rank, len; };
static_assert(sizeof(CedRun)==32);
struct CedInput { CedSource src[CED_ROWS]; int used; };
struct CedOutput {
  int used[3];
  int pos[3][CED_ROWS];
};
__global__ void arn_ced_stream_send(const __grid_constant__ CedInput tile,Host* h,DevState* st){
  const auto s=st->seq+1;
  const int slot=int(s%NSLOT);
  const int row=blockIdx.x/CED_CTA;
  if(row<tile.used) {
    const auto v=tile.src[row];
    auto* out=reinterpret_cast<uint4*>(h->send[slot])+row*CED_W;
    const int i=blockIdx.x%CED_CTA*256+threadIdx.x;
    out[i]=v.h[i];
    out[i+CED_H/2]=v.h[i+CED_H/2];
    if(i==0){
      out[CED_H]=*v.mix;
      out[CED_H+1]=make_uint4(v.count?*v.count:0,0,0,0);
    }
  }
  __threadfence_system();__syncthreads();
  if(threadIdx.x==0){
    if(atomicAdd(&st->arrive,1u)==gridDim.x-1){
      st->arrive=0;
      h->ready_bytes[slot]=(unsigned long long)tile.used*16*CED_W;
      __threadfence_system();h->ready_seq[slot]=s;__threadfence_system();
    }
    if(atomicAdd(&st->done,1u)==gridDim.x-1){st->done=0;st->seq=s;}
  }
}
__global__ void arn_ced_stream_finish(const __grid_constant__ CedOutput tile,
                                      uint4* out,uint4* mix,unsigned* count,
                                      int rank,int world,const Host* h,DevState* st,
                                      unsigned long long split){
  const auto s=st->fseq+1;
  const int slot=int(s%NSLOT);
  if(threadIdx.x==0){
    for(int r=0;r<world;++r){
      if(r==rank) continue;
      const bool two=split && (unsigned long long)tile.used[r]*CED_W*16>=split &&
                     ((st->dual_mask>>r)&1u);
      long long spins=0;
      while(h->recv_flag[r][0][slot]!=s||(two&&h->recv_flag[r][1][slot]!=s)){
        if(++spins>(1ll<<34)) __trap();
      }
    }
  }
  __syncthreads();
  // Every block handles one slice of one row. Read our own slice
  // through the same slot, which cannot be recycled before finish.
  int r=0,b=blockIdx.x/CED_CTA;
  while(b>=tile.used[r]){ b-=tile.used[r]; ++r; }
  const auto* src=reinterpret_cast<const uint4*>(r==rank?h->send[slot]:h->recv[r][slot])+b*CED_W;
  const int row=tile.pos[r][b];
  const int i=blockIdx.x%CED_CTA*256+threadIdx.x;
  auto* dst=out+(long long)row*CED_H;
  dst[i]=__ldcv(src+i);
  dst[i+CED_H/2]=__ldcv(src+(i+CED_H/2));
  if(i==0){
    mix[row]=__ldcv(src+CED_H);
    if(count) count[row]=__ldcv(src+CED_H+1).x;
  }
  __threadfence();__syncthreads();
  if(threadIdx.x==0&&atomicAdd(&st->fdone,1u)==gridDim.x-1){st->fdone=0;st->fseq=s;}
}
} // namespace

extern "C" int ds41_arn_ced_stream_cuda(const void* runs,int nr,int world,int rows,
                                        void* out,void* mix,void* count,cudaStream_t stream){
  if(!g_host||!runs||nr<=0||nr>128||world!=g_world||(world!=2&&world!=3)||
     g_rank<0||g_rank>=world||rows<=0||rows>(1<<20)||!out||!mix||
     ((uintptr_t(out)|uintptr_t(mix))&15)||(uintptr_t(count)&3)) return 1;
  int each[3]={},base[128],packed[128],total=0;
  const auto* v=static_cast<const CedRun*>(runs);
  for(int i=0;i<nr;++i){
    const auto& a=v[i];
    if(a.rank<0||a.rank>=world||a.len<=0||a.len>rows-total) return 1;
    if(a.rank==g_rank&&(!a.src.h||!a.src.mix||bool(a.src.count)!=bool(count)||
       ((uintptr_t(a.src.h)|uintptr_t(a.src.mix))&15)||(uintptr_t(a.src.count)&3)))return 1;
    base[i]=total;packed[i]=each[a.rank];
    each[a.rank]+=a.len;total+=a.len;
  }
  if(total!=rows)return 1;
  const int depth=arn_rows_pipe();
  const int rounds=(*std::max_element(each,each+world)+CED_ROWS-1)/CED_ROWS;
  CedOutput ring[NSLOT];
  for(int t=0;t<rounds+depth;++t){
    if(t<rounds){
      CedInput in{};
      auto& dst=ring[t%NSLOT];
      dst=CedOutput{};
      const int lo=t*CED_ROWS;
      for(int i=0;i<nr;++i){
        const int r=v[i].rank;
        const int l=std::max(0,lo-packed[i]);
        const int u=std::min(v[i].len,lo+CED_ROWS-packed[i]);
        for(int j=l;j<u;++j){
          dst.pos[r][dst.used[r]++]=base[i]+j;
          if(r==g_rank) {
            const auto& p=v[i].src;
            in.src[in.used++]={p.h+(long long)j*CED_H,p.mix+j,p.count?p.count+j:nullptr};
          }
        }
      }
      arn_ced_stream_send<<<std::max(1,in.used*CED_CTA),256,0,stream>>>(in,g_host_dev,g_state);
    }
    if(t>=depth){
      const auto& dst=ring[(t-depth)%NSLOT];
      const int blocks=CED_CTA*(dst.used[0]+dst.used[1]+dst.used[2]);
      arn_ced_stream_finish<<<blocks,256,0,stream>>>(dst,static_cast<uint4*>(out),
          static_cast<uint4*>(mix),static_cast<unsigned*>(count),g_rank,world,g_host_dev,g_state,g_split);
    }
  }
  return (int)cudaGetLastError();
}

// Fallback consumer of a send-only call: data = rank-ordered sum in place (optionally Half-rounded).
// Row-block reduce-scatter (ag = 0: FP32; `in` world blocks of blk bytes, `out` this rank's block) or all-gather (ag = 1:
// any element size; `in` this rank's block, `out` world blocks). blk: a multiple of 16 bytes. Chunks of up to a slot's
// share per block, K (GLM53_RDMA_ARN_PIPE) calls in flight as the large allreduce. Each rank sends (world - 1) / world of
// the buffer, as NCCL's ring does; the reduce-scatter sums in rank order (every rank's block bitwise as the allreduce's).
extern "C" int glm53_rdma_arn_rows_bf16_cuda(const float* in,float* out,long long blk,cudaStream_t s);
extern "C" int glm53_rdma_arn_rows_cuda(const void* in,void* out,long long blk,int ag,cudaStream_t s){
  if(!g_host||blk<16||blk%16)return 1;
  static const bool rs_bf16=[]{const char* e=spark_env("SPARK_RDMA_ARN_RS_BF16","GLM53_RDMA_ARN_RS_BF16");return e&&e[0]=='1';}();
  if(!ag&&rs_bf16)return glm53_rdma_arn_rows_bf16_cuda((const float*)in,(float*)out,blk,s);
  static const int K=arn_rows_pipe();
  static const int nb=[]{const char* e=spark_env("SPARK_RDMA_ARN_BIG_BLOCKS","GLM53_RDMA_ARN_BIG_BLOCKS");int b=e?std::atoi(e):96;return b<1?1:b;}();
  const long long mmax=(long long)(SLOT_BYTES/g_world)/64*64,nch=(blk+mmax-1)/mmax;
  auto len=[&](long long i){return std::min(mmax,blk-i*mmax);};
  auto blocks=[&](long long m){long long b=(m/16+255)/256;return (int)std::max(1ll,std::min<long long>(nb,b));};
  // the proxy reads the element size from the flags only to split the slot into parts: 2-byte units keep every region
  // boundary exact for any m (a multiple of 16)
  const unsigned long long flags=(ag==1?MODE_AG:MODE_RS)|MODE_BF16;
  const unsigned char* i8=(const unsigned char*)in;unsigned char* o8=(unsigned char*)out;
  for(long long t=0;t<nch+K;++t){
    if(t<nch)arn_rows_send_kernel<<<blocks(len(t)),256,0,s>>>(i8,blk,t*mmax,len(t),g_rank,g_world,ag,flags,g_host_dev,g_state);
    const long long a=t-K;
    if(a>=0){const int w=!arn_wait_split();if(!w)arn_rows_wait_kernel<<<1,32,0,s>>>(g_rank,g_world,(unsigned long long)len(a),g_host_dev,g_state,g_split);
      arn_rows_finish_kernel<<<blocks(len(a)),256,0,s>>>(o8,i8,blk,a*mmax,len(a),g_rank,g_world,ag,g_host_dev,g_state,g_split,w);}
  }
  return (int)cudaGetLastError();
}
// Row-block reduce-scatter with BF16 on the wire (FP32 blocks of blk bytes): half the bytes; the peers' partials are rounded
// to BF16, this rank's own stays FP32, the rank-ordered sum is FP32 (L1: GLM53_RDMA_ARN_RS_BF16=1).
extern "C" int glm53_rdma_arn_rows_bf16_cuda(const float* in,float* out,long long blk,cudaStream_t s){
  if(!g_host||blk<16||blk%16)return 1;
  static const int K=arn_rows_pipe();
  static const int nb=[]{const char* e=spark_env("SPARK_RDMA_ARN_BIG_BLOCKS","GLM53_RDMA_ARN_BIG_BLOCKS");int b=e?std::atoi(e):96;return b<1?1:b;}();
  const long long blk_f=blk/4,mmax=(long long)(SLOT_BYTES/2/g_world)/32*32,nch=(blk_f+mmax-1)/mmax;   // FP32 elements per region
  auto len=[&](long long i){return std::min(mmax,blk_f-i*mmax);};
  auto blocks=[&](long long m){long long b=(m/2+255)/256;return (int)std::max(1ll,std::min<long long>(nb,b));};
  const unsigned long long flags=MODE_RS|MODE_BF16;
  for(long long t=0;t<nch+K;++t){
    if(t<nch)arn_rows_send_bf16_kernel<<<blocks(len(t)),256,0,s>>>(in,blk_f,t*mmax,len(t),g_world,flags,g_host_dev,g_state);
    const long long a=t-K;
    if(a>=0){const int w=!arn_wait_split();if(!w)arn_rows_wait_kernel<<<1,32,0,s>>>(g_rank,g_world,(unsigned long long)len(a)*2,g_host_dev,g_state,g_split);
      arn_rows_finish_bf16_kernel<<<blocks(len(a)),256,0,s>>>(out,in,blk_f,a*mmax,len(a),g_rank,g_world,g_host_dev,g_state,g_split,w);}
  }
  return (int)cudaGetLastError();
}
// Each warp sends 8 BF16 values per lane. The main stream retains the
// exact low bytes and a sign plus three bits from every high byte. Store
// the missing nibbles only on lanes outside the common exponent interval.
// A singleton extension goes directly into the header. Other extensions
// use an independent word per flagged lane in ballot order.
namespace {
namespace comb_wire {
template<int Bias>
__device__ __forceinline__ uint4 encode(uint4 u) {
  const unsigned a = __byte_perm(u.x, u.y, 0x7531);
  const unsigned b = __byte_perm(u.z, u.w, 0x7531);
  auto diff = [](unsigned v) {
    if constexpr (Bias == 56) return v ^ 0x38383838u;
    else return (v | 0x80808080u) - 0x01010101u*Bias;
  };
  const unsigned x = diff(a), y = diff(b);
  const unsigned q = (x & 0x07070707u) | ((a >> 4) & 0x08080808u) |
                     ((y << 4) & 0x70707070u) | (b & 0x80808080u);
  const unsigned e = ((x >> 3) & 0x0f0f0f0fu) | ((y << 1) & 0xf0f0f0f0u);
  return make_uint4(__byte_perm(u.x,u.y,0x6420), __byte_perm(u.z,u.w,0x6420), q, e);
}
template<int Bias>
__device__ __forceinline__ uint4 decode(uint2 lo, unsigned q, unsigned e) {
  auto undo = [](unsigned v) {
    if constexpr (Bias == 56) return v ^ 0x38383838u;
    else return (v + 0x01010101u*Bias) & 0x7f7f7f7fu;
  };
  const unsigned a = undo((q & 0x07070707u) | ((e << 3) & 0x78787878u)) | ((q << 4) & 0x80808080u);
  const unsigned b = undo(((q >> 4) & 0x07070707u) | ((e >> 1) & 0x78787878u)) | (q & 0x80808080u);
  return make_uint4(__byte_perm(lo.x,a,0x5140), __byte_perm(lo.x,a,0x7362),
                    __byte_perm(lo.y,b,0x5140), __byte_perm(lo.y,b,0x7362));
}
template<int Bias>
__device__ __forceinline__ void store(unsigned* dst,int m,int i,uint4 u,unsigned* sizes,int peer) {
  const int lane = i & 31;
  const uint4 z = encode<Bias>(u);
  reinterpret_cast<uint2*>(dst)[i] = make_uint2(z.x,z.y);
  dst[m/4+i] = z.z;
  const unsigned flags = __ballot_sync(0xffffffffu,z.w != 0);
  const int n = __popc(flags);
  unsigned base = 0;
  if (n > 1) {
    // During this grid only, arrive contains two independent 16-bit
    // bump allocators, bounded even on a completely literal packet.
    const int shift = 16*peer;
    if (lane == 0) base = (atomicAdd(sizes,unsigned(n)<<shift)>>shift) & 65535u;
    base = __shfl_sync(0xffffffffu,base,0);
    if (z.w) dst[(m/tile)*base_words+base+__popc(flags & ((1u<<lane)-1))] = z.w;
  } else if (n) {
    base = __shfl_sync(0xffffffffu,z.w,__ffs(flags)-1);
  }
  if (!lane) reinterpret_cast<uint2*>(dst+(m/8)*3)[i/32] = make_uint2(flags,base);
}
template<int Bias>
__device__ __forceinline__ uint4 load(const unsigned* src,int m,int i) {
  const uint2 meta = __ldcv(reinterpret_cast<const uint2*>(src+(m/8)*3)+i/32);
  const uint2 lo = __ldcv(reinterpret_cast<const uint2*>(src)+i);
  const unsigned hi = __ldcv(src + m/4 + i);
  const unsigned here = 1u << (i&31);
  unsigned e = 0;
  if (here & meta.x) {
    e = meta.y;
    if (meta.x != here) e = __ldcv(src+(m/tile)*base_words+meta.y+__popc(meta.x & (here-1)));
  }
  return decode<Bias>(lo,hi,e);
}

// Move the four nibbles from each half of the fourth word into
// the gaps left by coding the first three. Keep all sign bits.
template<>
__device__ __forceinline__ uint4 encode<pair_code>(uint4 v) {
  auto diff = [](unsigned a) { return (a | 0x80008000u) - 0x37003700u; };
  const unsigned a = diff(v.x), b = diff(v.y), c = diff(v.z), d = diff(v.w);
  constexpr unsigned bits = 0x78007800u, keep = 0x07ff07ffu;
  return make_uint4((a & keep) | (v.x & 0x80008000u) | ((d << 11) & bits),
                    (b & keep) | (v.y & 0x80008000u) | ((d << 7) & bits),
                    (c & keep) | (v.z & 0x80008000u) | ((d << 3) & 0x38003800u) | ((v.w >> 1) & 0x40004000u),
                    ((a & bits) >> 11) | ((b & bits) >> 7) | ((c & bits) >> 3) | ((d & bits) << 1));
}
template<>
__device__ __forceinline__ uint4 decode<pair_code>(uint2 lo, unsigned hi, unsigned e) {
  auto undo = [](unsigned v) { return (v + 0x37003700u) & 0x7fff7fffu; };
  constexpr unsigned bits = 0x78007800u, keep = 0x07ff07ffu;
  return make_uint4(undo((lo.x & keep) | ((e << 11) & bits)) | (lo.x & 0x80008000u),
                    undo((lo.y & keep) | ((e << 7) & bits)) | (lo.y & 0x80008000u),
                    undo((hi & keep) | ((e << 3) & bits)) | (hi & 0x80008000u),
                    undo(((lo.x & bits) >> 11) | ((lo.y & bits) >> 7) | ((hi & 0x38003800u) >> 3) |
                         ((e >> 1) & bits)) | ((hi << 1) & 0x80008000u));
}
template<>
__device__ __forceinline__ void store<pair_code>(unsigned* dst, int m, int i, uint4 v, unsigned* sizes, int peer) {
  const int lane = i & 31;
  const uint4 z = encode<pair_code>(v);
  const unsigned flags = __ballot_sync(0xffffffffu, z.w != 0);
  const int n = __popc(flags), rank = __popc(flags & ((1u << lane) - 1u));
  unsigned base = 0;
  if (n > pair_inline) {
    const int shift = 16 * peer;
    if (!lane) base = (atomicAdd(sizes, unsigned(n - pair_inline) << shift) >> shift) & 65535u;
    base = __shfl_sync(0xffffffffu, base, 0);
    if (z.w && rank >= pair_inline) dst[(m / tile) * pair_words + base + rank - pair_inline] = z.w;
  }
  reinterpret_cast<uint2*>(dst)[i] = make_uint2(z.x, z.y);
  auto* aux = dst + m / 4 + (i / 32) * (34 + pair_inline);
  aux[lane] = z.z;
  if (!lane) *reinterpret_cast<uint2*>(aux + 32) = make_uint2(flags, base);
  if (z.w && rank < pair_inline) aux[34 + rank] = z.w;
  // No unused bytes from an earlier packet may be transmitted.
  if (lane >= n && lane < pair_inline) aux[34 + lane] = 0u;
}
template<>
__device__ __forceinline__ uint4 load<pair_code>(const unsigned* src, int m, int i) {
  const int lane = i & 31;
  const uint2 lo = __ldcv(reinterpret_cast<const uint2*>(src) + i);
  const auto* aux = src + m / 4 + (i / 32) * (34 + pair_inline);
  uint2 v = {};
  if (lane < 17 + pair_inline / 2) v = __ldcv(reinterpret_cast<const uint2*>(aux) + lane);
  const unsigned a = __shfl_sync(0xffffffffu, v.x, lane / 2);
  const unsigned b = __shfl_sync(0xffffffffu, v.y, lane / 2);
  const unsigned flags = __shfl_sync(0xffffffffu, v.x, 16);
  const unsigned base = __shfl_sync(0xffffffffu, v.y, 16);
  const unsigned here = 1u << lane;
  const int rank = __popc(flags & (here - 1u));
  const unsigned x = __shfl_sync(0xffffffffu, v.x, (17 + rank / 2) & 31);
  const unsigned y = __shfl_sync(0xffffffffu, v.y, (17 + rank / 2) & 31);
  unsigned e = (rank & 1) ? y : x;
  if ((flags & here) && rank >= pair_inline) e = __ldcv(src + (m / tile) * pair_words + base + rank - pair_inline);
  return decode<pair_code>(lo, (lane & 1) ? b : a, (flags & here) ? e : 0u);
}
} // namespace comb_wire
} // namespace

// Comb only. Host proxies send just the addressee's part of a MODE_RS
// slot. The local part needs no host-mapped storage or network fence.
// g and m are counts of BF16 elements. All offsets are 8-aligned.
template<bool Packet, bool AnyFormat=false>
__device__ __forceinline__ uint4 comb_block8(const Comb& cb, int g, int valid) {
  return g < valid ? comb8_bf16<Packet, Packet || !AnyFormat>(cb, g) : make_uint4(0,0,0,0);
}

template<int World, int Bias=-1>
__device__ __forceinline__ uint4 reduce_chunk8(uint4 local, const Host* h, int slot, int rank, int m, int i) {
  float2 sum[4];
#pragma unroll
  for (int r = 0; r < World; ++r) {
    uint4 u;
    if (r == rank) u = local;
    else if constexpr (Bias < 0) u = __ldcv(
        reinterpret_cast<const uint4*>(h->recv[r][slot]) + rank * (m / 8) + i);
    else if constexpr (Bias == 0) u = __ldcv(reinterpret_cast<const uint4*>(h->recv[r][slot])+i);
    else u = comb_wire::load<Bias>(reinterpret_cast<const unsigned*>(h->recv[r][slot]),m,i);
    const unsigned w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 v = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(w+k));
      if (r == 0) sum[k] = v;
      else {
        sum[k].x = __fadd_rn(sum[k].x, v.x);
        sum[k].y = __fadd_rn(sum[k].y, v.y);
      }
    }
  }
  uint4 out;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const auto v = __floats2bfloat162_rn(sum[k].x, sum[k].y);
    reinterpret_cast<unsigned*>(&out)[k] = *reinterpret_cast<const unsigned*>(&v);
  }
  return out;
}

// send_m and recv_m may differ in the final chunk. For K slots in
// flight, finish a=t-K while publishing t. Both counters advance once
// per non-empty stage on the same ordered stream, as for separate calls.
template<bool Packet, int World, bool Send, bool Finish, int Bias=-1, bool Group=false>
__global__ void arn_comb_pump(Comb cb, __nv_bfloat16* out, int blk, int valid, int rank,
                             int send_off, int send_m, int recv_off, int recv_m,
                             Host* h, DevState* st, unsigned long long split, bool wait) {
  const int first = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = blockDim.x * gridDim.x;
  // Each y-plane owns one complete packet. All of its writers have
  // crossed the fence and captured seq before its last CTA publishes.
  // The proxy still consumes ready_seq in increasing packet order.
  const unsigned y = Group ? blockIdx.y : 0u;
  const unsigned count = Group ? gridDim.y : 1u;
  if constexpr (Send) {
    const unsigned long long s = st->seq + 1 + y;
    if constexpr (Group) {
      send_off += y * send_m;
      send_m = min(send_m, blk - send_off);
    }
    unsigned* const done = Group ? st->group_done+y : &st->done;
    unsigned* const counters = Group ? st->group_sizes+y : &st->arrive;
    const int slot = int(s % NSLOT);
    if constexpr (Bias >= 0) {
#pragma unroll
      for (int r = 0; r < World; ++r) {
        if (r == rank) continue;
        const int peer = comb_wire::peer_index(rank,r);
        auto* dst = h->send[slot] + peer*comb_wire::span(World);
        for (int i = first; i < send_m / 8; i += stride) {
          const uint4 x = comb_block8<Packet,true>(cb, r*blk + send_off + i*8, valid);
          if constexpr (Bias == 0) reinterpret_cast<uint4*>(dst)[i] = x;
          else comb_wire::store<Bias>(reinterpret_cast<unsigned*>(dst),send_m,i,x,counters,peer);
        }
      }
      // Each producer publishes its writes before signalling completion.
      // All lanes have read seq by this barrier. The last CTA finalizes
      // both lengths, resets the counters, then releases the slot as usual.
      __threadfence_system();
      __syncthreads();
      if (threadIdx.x == 0 && atomicAdd(done,1u) == gridDim.x-1) {
        const unsigned sizes = atomicExch(counters,0u);
        constexpr unsigned words = Bias == comb_wire::pair_code ? comb_wire::pair_words : comb_wire::base_words;
        const unsigned body = Bias ? (send_m / comb_wire::tile) * words * 4u : 2u * send_m;
        const unsigned a = body + (sizes&65535u)*4u;
        const unsigned b = World == 2 ? 0u : body + (sizes>>16)*4u;
        h->ready_bytes[slot] = comb_wire::descriptor(a,b,send_m);
        __threadfence_system();
        h->ready_seq[slot] = s;
        __threadfence_system();
        *done = 0;
        if (!Group || atomicAdd(&st->done,1u) == count-1) {
          if constexpr (Group) st->done = 0;
          st->seq = s - y + (count - 1);
        }
      }
    } else {
      uint4* snd = reinterpret_cast<uint4*>(h->send[slot]);
#pragma unroll
      for (int r = 0; r < World; ++r) {
        if (r == rank) continue;
        for (int i = first; i < send_m / 8; i += stride)
          snd[r * (send_m / 8) + i] = comb_block8<Packet>(cb, r * blk + send_off + i * 8, valid);
      }
      __threadfence_system();
      __syncthreads();
      if (threadIdx.x == 0) {
        if (atomicAdd(counters, 1u) == gridDim.x - 1) {
          *counters = 0;
          h->ready_bytes[slot] = (World * send_m * 2ull) | MODE_RS | MODE_BF16;
          __threadfence_system();
          h->ready_seq[slot] = s;
          __threadfence_system();
        }
        if (atomicAdd(&st->done, 1u) == gridDim.x * count - 1) {
          st->done = 0;
          st->seq = s - y + (count - 1);
        }
      }
    }
  }
  if constexpr (Finish) {
    const unsigned long long s = st->fseq + 1 + y;
    if constexpr (Group) {
      recv_off += y * recv_m;
      recv_m = min(recv_m, blk - recv_off);
    }
    const int slot = int(s % NSLOT);
    uint4* dst = reinterpret_cast<uint4*>(out + recv_off);
    auto mine = [&](int i) {
      return comb_block8<Packet,(Bias>=0)>(cb, rank * blk + recv_off + i * 8, valid);
    };
    // Form the local BF16 contribution in registers. The first vector
    // straddles any in-grid wait. Peer reads follow the block barrier.
    const uint4 a = first < recv_m / 8 ? mine(first) : make_uint4(0,0,0,0);
    if (wait && threadIdx.x == 0) {
      const bool big = split && recv_m * 2ull >= split;
      for (int r = 0; r < World; ++r) {
        if (r == rank) continue;
        const bool two = big && ((st->dual_mask >> r) & 1u);
        long long spins = 0;
        while (h->recv_flag[r][0][slot] != s || (two && h->recv_flag[r][1][slot] != s))
          if (++spins > (1ll << 34)) __trap();
      }
    }
    __syncthreads();
    if (first < recv_m / 8) dst[first] = reduce_chunk8<World,Bias>(a, h, slot, rank, recv_m, first);
    for (int i = first + stride; i < recv_m / 8; i += stride)
      dst[i] = reduce_chunk8<World,Bias>(mine(i), h, slot, rank, recv_m, i);
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0 && atomicAdd(&st->fdone, 1u) == gridDim.x * count - 1) {
      st->fdone = 0;
      st->fseq = s - y + (count - 1);
    }
  }
}

static int comb_packet_group() {
  static const int w = [] {
    const char* e = std::getenv("DS41_ARN_GROUP");
    return e && *e >= '2' && *e <= '4' && e[1] == '\0' ? *e-'0' : 1;
  }();
  return w;
}

__global__ void arn_comb_wait_group(int rank, int world, int off, int mm, int blk,
                                    const Host* h, const DevState* st, unsigned long long split) {
  if (threadIdx.x) return;
  const unsigned long long s = st->fseq + 1 + blockIdx.x;
  const int slot = int(s % NSLOT);
  const int m = min(mm, blk - off - int(blockIdx.x)*mm);
  for (int r=0; r<world; ++r) {
    if (r == rank) continue;
    const bool two = split && 2ull*m >= split && ((st->dual_mask >> r)&1u);
    long long spins = 0;
    while (h->recv_flag[r][0][slot] != s || (two && h->recv_flag[r][1][slot] != s))
      if (++spins > (1ll << 34)) __trap();
  }
}

template<int World, bool Packet, int Bias=-1>
static int pump_comb_rows(Comb cb, __nv_bfloat16* out, int blk, int valid, int rank, Host* host, DevState* st,
                     unsigned long long split, int nb, int depth, bool separate, cudaStream_t stream, int group=comb_packet_group()) {
  // Never wait for a packet from this iteration. All CTAs can
  // complete using messages already produced by earlier grid launches.
  constexpr int mm = Bias < 0 ? int((SLOT_BYTES/2/World)/32)*32 : comb_wire::limit(World);
  const int nch = (blk+mm-1)/mm;
  auto len = [&](int i) { return std::min(mm, blk - i*mm); };
  auto blocks = [&](int m) { return std::min(nb, (m/8+255)/256); };
  for (int t = 0; t < nch+depth; ++t) {
    const int a = t-depth;
    // Keep all dependencies in previously launched grids. With pipe
    // depth d <= 12, w <= min(d,4), posting packet s requires finishing
    // at least s-d-w. A peer had finished >= s-2*(d+w) >= s-NSLOT
    // before posting that packet, even across a change of group size.
    if constexpr (Packet && (Bias <= 0 || Bias == comb_wire::pair_code)) {
      static_assert(NSLOT >= 2*(12+4));
      if (group > 1 && depth >= 2 && depth <= 12 && (t < nch || a >= 0)) {
        int w = std::min(std::min(group,4),depth);
        if (t < nch) w = std::min(w,nch-t);
        w = std::min(w, a >= 0 ? nch-a : depth-t);
        if (w > 1) {
          static const int trace = [w] {
            std::fprintf(stderr, "[rdma_arn] grouped MoE send/finish world=%d bias=%d first=%d\n",World,Bias,w);
            return 1;
          }();
          (void)trace;
          if (separate && a >= 0)
            arn_comb_wait_group<<<w,32,0,stream>>>(rank,World,a*mm,mm,blk,host,st,split);
          const dim3 grid(blocks(mm),w);
          if (t < nch && a >= 0)
            arn_comb_pump<Packet,World,true,true,Bias,true><<<grid,256,0,stream>>>(
                cb,out,blk,valid,rank,t*mm,mm,a*mm,mm,host,st,split,!separate);
          else if (t < nch)
            arn_comb_pump<Packet,World,true,false,Bias,true><<<grid,256,0,stream>>>(
                cb,out,blk,valid,rank,t*mm,mm,0,0,host,st,split,false);
          else
            arn_comb_pump<Packet,World,false,true,Bias,true><<<grid,256,0,stream>>>(
                cb,out,blk,valid,rank,0,0,a*mm,mm,host,st,split,!separate);
          t += w-1;
          continue;
        }
      }
    }
    // A single waiting warp leaves other SMs free for concurrent work.
    // Depth >= 1. The counter advances only in the following grid, and
    // every rank has already posted its first depth sends before waiting.
    if (separate && a >= 0)
      arn_rows_wait_kernel<<<1,32,0,stream>>>(rank,World,2ull*len(a),host,st,split);
    if (t < nch && a >= 0) {
      const int grid = blocks(std::max(len(t),len(a)));
      arn_comb_pump<Packet,World,true,true,Bias><<<grid,256,0,stream>>>(
          cb,out,blk,valid,rank,t*mm,len(t),a*mm,len(a),host,st,split,!separate);
      continue;
    }
    if (t < nch)
      arn_comb_pump<Packet,World,true,false,Bias><<<blocks(len(t)),256,0,stream>>>(
          cb,out,blk,valid,rank,t*mm,len(t),0,0,host,st,split,false);
    if (a >= 0) {
      arn_comb_pump<Packet,World,false,true,Bias><<<blocks(len(a)),256,0,stream>>>(
          cb,out,blk,valid,rank,0,0,a*mm,len(a),host,st,split,!separate);
    }
  }
  return int(cudaGetLastError());
}

// 1 respects the configured row wait. 2 uses the inline variant only
// for these routed MoE packets. Other collectives are unaffected.
static int comb_pump_mode() {
  static const int mode = [] {
    const char* v = std::getenv("DS41_ARN_COMB_FUSE");
    return v && (v[0] == '1' || v[0] == '2') && !v[1] ? v[0] - '0' : 0;
  }();
  return mode;
}
static bool use_comb_pump(const Comb& cb, void* out, long long blk, long long valid) {
  return comb_pump_mode() && (g_world == 2 || g_world == 3) &&
         cb.b16 && cb.vec8 && cb.hcols == 5120 && cb.topk == 6 &&
         blk > 0 && blk <= 32768LL * 5120 && blk % 8 == 0 && valid >= 0 &&
         valid <= blk * g_world && valid % 8 == 0 && cb.out && cb.pairmap && out &&
         out != cb.out && out != cb.add &&
         ((uintptr_t(cb.out) | uintptr_t(cb.add) | uintptr_t(out)) & 15u) == 0;
}

// The slot count may change. Rank order and rounding stay fixed.
// All ranks check the effective protocol before entering prefill. Use the
// same number of rows for wide and encoded controls, independent of data.
extern "C" int ds41_arn_wire_mode() {
  static const int mode = [] {
    const char* vec = spark_env("SPARK_RDMA_ARN_COMB_VEC8","GLM53_RDMA_ARN_COMB_VEC8");
    const char* w = std::getenv("DS41_ARN_WIRE");
    if (!w || (vec && vec[0] == '0')) return 0;
    if (!std::strcmp(w,"wide")) return 1;
    if (!std::strcmp(w,"xor")) return 2;
    if (!std::strcmp(w,"shift")) return 3;
    if (!std::strcmp(w,"pair")) return 4;
    return 0;
  }();
  return mode;
}

template<bool Packet, int Bias>
static int send_comb_rows(Comb in, void* out, int blk, int valid, int nb, int depth, cudaStream_t s) {
  const bool separate = comb_pump_mode() != 2 && arn_wait_split();
  static const int log = [depth,separate] {
    fprintf(stderr, "[rdma_arn] direct MoE wire bias=%d world=%d depth=%d packet=%d separate=%d\n",
            Bias, g_world, depth, int(Packet), int(separate));
    return 1;
  }();
  (void)log;
  auto* dst = static_cast<__nv_bfloat16*>(out);
  return g_world == 2 ?
      pump_comb_rows<2,Packet,Bias>(in,dst,blk,valid,g_rank,g_host_dev,g_state,g_split,nb,depth,separate,s) :
      pump_comb_rows<3,Packet,Bias>(in,dst,blk,valid,g_rank,g_host_dev,g_state,g_split,nb,depth,separate,s);
}


// The BF16 allreduce's sum as a row-block reduce-scatter (arn_rows_finish_bf16r_kernel): `in` FP32, world blocks of blk_f
// elements of which the first n_valid exist; `out` this rank's block as BF16. blk_f: a multiple of 8.
template<class T, bool Packet = false> static int rows_bf16r(typename std::conditional<std::is_same<T,Comb>::value,Comb,const T*>::type in,void* out,long long blk_f,long long n_valid,cudaStream_t s){
  if(!g_host||blk_f<8||blk_f%8)return 1;
  static const int K=arn_rows_pipe();
  static const int nb=[]{const char* e=spark_env("SPARK_RDMA_ARN_BIG_BLOCKS","GLM53_RDMA_ARN_BIG_BLOCKS");int b=e?std::atoi(e):96;return b<1?1:b;}();
  if constexpr (std::is_same<T,Comb>::value) {
    // Only global dimensions select the wire. The local layout of the
    // input (float, BF16 or pair12) never changes the protocol.
    const int wire = ds41_arn_wire_mode();
    if (wire && (g_world == 2 || g_world == 3) && in.hcols == 5120 && in.topk == 6 &&
        blk_f <= 32768LL * 5120 && blk_f % 5120 == 0 && n_valid >= 0 &&
        n_valid <= blk_f*g_world && n_valid % 5120 == 0) {
      if (!in.out || !in.pairmap || !out || out == in.out || out == in.add ||
          ((uintptr_t(in.out) | uintptr_t(in.add) | uintptr_t(out)) & 15u)) return 1;
      if (wire == 4) return send_comb_rows<Packet,comb_wire::pair_code>(in,out,int(blk_f),int(n_valid),nb,K,s);
      if (wire == 2) return send_comb_rows<Packet,56>(in,out,int(blk_f),int(n_valid),nb,K,s);
      if (wire == 3) return send_comb_rows<Packet,55>(in,out,int(blk_f),int(n_valid),nb,K,s);
      return send_comb_rows<Packet,0>(in,out,int(blk_f),int(n_valid),nb,K,s);
    }
    if (use_comb_pump(in, out, blk_f, n_valid)) {
      const bool separate = comb_pump_mode() == 1 && arn_wait_split();
      static const int once = [separate] {
        fprintf(stderr, "[rdma_arn] fused ordered MoE exchange world=%d depth=%d packet=%d separate=%d\n",
                g_world, K, int(Packet), int(separate));
        return 1;
      }();
      (void)once;
      auto* dst = static_cast<__nv_bfloat16*>(out);
      return g_world == 2 ?
          pump_comb_rows<2,Packet>(in,dst,int(blk_f),int(n_valid),g_rank,g_host_dev,g_state,g_split,nb,K,separate,s) :
          pump_comb_rows<3,Packet>(in,dst,int(blk_f),int(n_valid),g_rank,g_host_dev,g_state,g_split,nb,K,separate,s);
    }
  }
  const long long mmax=(long long)(SLOT_BYTES/2/g_world)/32*32,nch=(blk_f+mmax-1)/mmax;
  auto len=[&](long long i){return std::min(mmax,blk_f-i*mmax);};
  auto blocks=[&](long long m){long long b=(m/2+255)/256;return (int)std::max(1ll,std::min<long long>(nb,b));};
  const unsigned long long flags=MODE_RS|MODE_BF16;
  for(long long t=0;t<nch+K;++t){
    if(t<nch)arn_rows_send_bf16v_kernel<T, Packet><<<blocks(len(t)),256,0,s>>>(in,blk_f,t*mmax,len(t),n_valid,g_world,flags,g_host_dev,g_state);
    const long long a=t-K;
    if(a>=0){const int w=!arn_wait_split();if(!w)arn_rows_wait_kernel<<<1,32,0,s>>>(g_rank,g_world,(unsigned long long)len(a)*2,g_host_dev,g_state,g_split);
      arn_rows_finish_bf16r_kernel<<<blocks(len(a)),256,0,s>>>((__nv_bfloat16*)out,len(a),a*mmax,g_rank,g_world,g_host_dev,g_state,g_split,w);}
  }
  return (int)cudaGetLastError();
}
extern "C" int glm53_rdma_arn_rows_bf16r_cuda(const float* in,void* out,long long blk_f,long long n_valid,cudaStream_t s){ return rows_bf16r<float>(in,out,blk_f,n_valid,s); }
// the same with a BF16 partial (`in` BF16 values: bitwise the FP32 call on their FP32 copy)
extern "C" int glm53_rdma_arn_rows_bf16r_b16_cuda(const void* in,void* out,long long blk_f,long long n_valid,cudaStream_t s){ return rows_bf16r<__nv_bfloat16>((const __nv_bfloat16*)in,out,blk_f,n_valid,s); }
// the same of a routed-expert combine (Comb: `pairmap` / `add` at the part's first row, out [P, hcols] FP32)
extern "C" int glm53_rdma_arn_rows_bf16r_comb_cuda(const void* pout,int pair_b16,const int* pairmap,const float* add,int topk,int hcols,void* out,long long blk_f,long long n_valid,cudaStream_t s){
  if(hcols%2)return 1;
  // GLM53_RDMA_ARN_COMB_VEC8=0: comb1 per element pair (the same sums)
  static const int vec8=[]{const char* e=spark_env("SPARK_RDMA_ARN_COMB_VEC8","GLM53_RDMA_ARN_COMB_VEC8");return e&&e[0]=='0'?0:1;}();
  const bool folded = (pair_b16 & ds41_pair12::kFolded) != 0;
  const int pairs=(pair_b16 & ~ds41_pair12::kFolded)>>2;
  if (folded && !pairs) return 1;
  if (pairs) {
    if (!(pair_b16&1) || pairs<4096*6 || pairs>32768*6 || pairs%6 || topk!=6 || hcols!=5120 ||
        n_valid<0 || n_valid>(long long)pairs/6*hcols) return 1;
    return rows_bf16r<Comb,true>(Comb{pout,pairmap,(const void*)add,6,5120,pairs*5120,vec8,(pair_b16>>1)&1,int(folded)},out,blk_f,n_valid,s);
  }
  return rows_bf16r<Comb>(Comb{pout,pairmap,(const void*)add,topk,hcols,pair_b16&1,vec8,(pair_b16>>1)&1},out,blk_f,n_valid,s);
}
extern "C" int glm53_rdma_arn_materialize_cuda(float* data,long long n,int round,cudaStream_t s){
  if(!g_host||n<1||(size_t)n*4>SLOT_BYTES)return 1;
  arn_materialize_kernel<<<arn_blocks(n),256,0,s>>>(data,n,g_rank,g_world,g_host_dev,g_state,round);
  return (int)cudaGetLastError();
}
// Device view for fused consumers: recv area of sender 0 (sender r at + r*rank_stride floats), slot = seq % nslot.
extern "C" int glm53_rdma_arn_peer(const float** recv_base,const unsigned long long** seq,int* slot_floats,int* nslot,
                                   long long* rank_stride,int* rank,int* world){
  if(!g_host)return 1;
  *recv_base=reinterpret_cast<const float*>(g_host_dev->recv[0][0]);*seq=&g_state->seq;*slot_floats=(int)(SLOT_BYTES/4);
  *nslot=NSLOT;*rank_stride=(long long)NSLOT*SLOT_BYTES/4;*rank=g_rank;*world=g_world;return 0;
}
