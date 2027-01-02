#pragma once

// A large prompt has up to 196608 routed pairs but only 384 experts.
// Read each index once, storing the segment-local position above the
// 9-bit id in the final map. The count scratch aliases hq only before
// the first projection. One block per segment avoids grid-wide atomics.
template<int Span, int Threads, bool Split>
__global__ void route_segments(const int64_t* __restrict__ idx, int P, const int* __restrict__ slot,
                               int* __restrict__ pm, int* __restrict__ bins) {
  pdl_entry();
  constexpr int NE=384;
  __shared__ int cnt[NE];
  const int t=threadIdx.x;
  for(int e=t;e<NE;e+=Threads)cnt[e]=0;
  __syncthreads();
  const int base=blockIdx.x*Span;
#pragma unroll
  for(int j=0;j<Span;j+=Threads){
    const int p=base+j+t;
    if(p<P){
      const int e=int(idx[p]);
      int value=-1;
      if(e>=NE)asm volatile("trap;");
      if(e>=0 && (Split || !slot || slot[e]>=0)){
        int rank=atomicAdd(&cnt[e],1);
        value=e+(rank<<9);
      }
      pm[p]=value;
    }
  }
  __syncthreads();
  for(int e=t;e<NE;e+=Threads)bins[blockIdx.x*NE+e]=cnt[e];
}

// Optional second index, built while the segment counts are still
// available. It never changes the route permutation, the up projection,
// or the 64-row boundary on which an output scale is addressed.
struct DownLists {
  int* counts = nullptr; // two counts + padding, then two lists of Gm Items
  int early_chunks = 0;
  int cut = 0;
  int budget = 0;
  __host__ __device__ Item* head() const { return reinterpret_cast<Item*>(counts + 4); }
  __host__ __device__ Item* tail(int Gm) const { return head() + Gm; }
};

// Combined prefix of hot group count and deferred cold expert count.
// At most P/GR+384 groups and 384 experts; no carry across the fields.
// Spare items at the end suffice for one record per cold expert because
// the hot experts use <= P/GR + number of nonempty hot experts.
template<bool Split, int Unroll, bool Front = false>
__global__ void route_prefix(int chunks,int GR,int Gm,const int* __restrict__ slot,
                             int* __restrict__ bins,Item* __restrict__ items,int* __restrict__ G, DownLists list = {}){
  pdl_entry();
  constexpr int NE=384;
  using Scan=cub::BlockScan<int,512>;
  __shared__ typename Scan::TempStorage temp;
  const int e=threadIdx.x;
  int count=0, early=0;
  if(e<NE){
#pragma unroll Unroll
    for(int j=0;j<chunks;++j) {
      const int x = bins[j*NE+e];
      count += x;
      if constexpr (Front) if (j < list.early_chunks) early += x;
    }
  }
  int off, gi, total;
  Scan(temp).ExclusiveSum(count,off);
  const int se=(e<NE && slot)?slot[e]:e;
  const int ng=(count+GR-1)/GR;
  const bool cold=Split&&se<0&&count!=0;
  __syncthreads();
  Scan(temp).ExclusiveSum(cold?65536:ng,gi,total);
  if(!e){
    G[0]=total&65535;
    G[1]=total>>16;
  }
  if constexpr (Front) {
    // Even within a segment whose atomics ran out of order all its
    // positions precede the next segment. Round outward twice, first
    // to a segment, then to an item. Only whole items move to the tail.
    // No late-bound slot goes into either list. Those get a full pass
    // after the cache bind and before the first reduce-scatter.
    const int first=(early+GR-1)/GR;
    int take=(!first || ng-first>=list.cut) ? first : ng;
    if (list.budget) {
      // Fill a bounded second grid. An expert absent from the first
      // part costs no second weight visit. Among the others, choosing
      // the longest available suffixes first minimizes repeat visits.
      // The low 9 bits transport the original expert through a stable
      // sort; equal priorities therefore retain ascending expert ID.
      using Sort = cub::BlockRadixSort<unsigned,512,1>;
      __shared__ typename Sort::TempStorage sort_mem;
      __shared__ int chosen[512];
      const int room = cold ? 0 : ng-first;
      unsigned priority = (first ? 4096u : 0u) + (4095u - room);
      unsigned key[1] = {(priority << 9) | unsigned(e)};
      Sort(sort_mem).Sort(key, 9, 22);
      const int span = 4095 - int((key[0] >> 9) & 4095u);
      int before;
      __syncthreads();
      Scan(temp).ExclusiveSum(span, before);
      chosen[key[0] & 511u] = min(span, max(0, list.budget-before));
      __syncthreads();
      take = ng - chosen[e];
    }
    const int late=ng-take;
    int prefix, sizes;
    __syncthreads();
    Scan(temp).ExclusiveSum(cold ? 0 : take+(late<<16),prefix,sizes);
    if (!e) {
      list.counts[0]=sizes&65535;
      list.counts[1]=sizes>>16;
    }
    if (!cold && ng) {
      const int lo=se>=kDirectExpert?slot[NE+e]:0;
      for(int i=0;i<ng;++i){
        const bool now=i<take;
        const int k=now ? i : i-take;
        Item* dest=now ? list.head()+(prefix&65535) : list.tail(Gm)+(prefix>>16);
        dest[k]=Item{se,off+i*GR,min(GR,count-i*GR),
                     expert_run(se,lo,GR,k,now?take:late)};
      }
    }
  }
  if(e<NE) {
    if(cold){
      items[Gm-1-(gi>>16)]=Item{e,off,count,0};
    }else if(ng){
      const int lo=se>=kDirectExpert?slot[NE+e]:0;
      for(int i=0;i<ng;++i)items[(gi&65535)+i]=Item{se,off+i*GR,min(GR,count-i*GR),expert_run(se,lo,GR,i,ng)};
    }
    int begin=off;
#pragma unroll Unroll
    for(int j=0;j<chunks;++j){
      const int n=bins[j*NE+e];
      bins[j*NE+e]=begin;
      begin+=n;
    }
  }
}
template<int Span>
__global__ void route_permute(int P,const int* __restrict__ bins,int* __restrict__ pm,int* __restrict__ prow){
  pdl_entry();
  const int p=blockIdx.x*blockDim.x+threadIdx.x;
  if(p<P){
    const int tag=pm[p];
    if(tag>=0){
      const int pos=bins[(p/Span)*384+(tag&511)]+(tag>>9);
      pm[p]=pos;
      prow[pos]=p;
    }
  }
}
__global__ void route_rebind(int GR,int Gm,const int* __restrict__ slot,Item* __restrict__ items,int* __restrict__ G){
  pdl_entry();
  using Scan=cub::BlockScan<int,512>;
  __shared__ typename Scan::TempStorage temp;
  const int i=threadIdx.x;
  const int cold=G[1];
  Item saved={0,0,0,0};
  if(i<cold)saved=items[Gm-1-i];
  const int count=(saved.n+GR-1)/GR;
  int gi,total;
  // The last input records can alias the newly produced group list.
  __syncthreads();
  Scan(temp).ExclusiveSum(count,gi,total);
  if(!i) G[0]=total;
  if(i<cold){
    const int e=saved.e,se=slot[e];
    if(se<0)asm volatile("trap;");
    const int lo=se>=kDirectExpert?slot[384+e]:0;
    for(int j=0;j<count;++j)items[gi+j]=Item{se,saved.off+j*GR,min(GR,saved.n-j*GR),expert_run(se,lo,GR,j,count)};
  }
}
template<int Span, int Threads, int Unroll, bool Split>
inline void segmented_routes(const int64_t* idx,int P,int GR,int Gm,int* G,Item* items,int* pm,int* prow,
  const int* slot,int* bins,cudaStream_t st, DownLists list = {}) {
  static_assert(Span%Threads==0 && Span>=512 && Span<=8192);
  const int chunks=(P+Span-1)/Span;
  pdl_launch((route_segments<Span,Threads,Split>),dim3(chunks),dim3(Threads),0,st,idx,P,slot,pm,bins);
  if (list.counts)
    pdl_launch((route_prefix<Split,Unroll,true>),dim3(1),dim3(512),0,st,chunks,GR,Gm,slot,bins,items,G,list);
  else
    pdl_launch((route_prefix<Split,Unroll>),dim3(1),dim3(512),0,st,chunks,GR,Gm,slot,bins,items,G,DownLists{});
  pdl_launch((route_permute<Span>),dim3((P+255)/256),dim3(256),0,st,P,bins,pm,prow);
}

// Bit 3 belongs to an ordered hot/late pair only. It permits positive
// positions for rows still awaiting IO. The second call MUST bind every
// saved record, even if the final table is a union of hot and late slots.
// A standalone slot pass never gets that contract.
inline void group_routes(const int64_t* idx, int P, int GR, int E, int Gm, int I, int topk, int* G,
                         Item* items, int* pm, int* prow, const int* slot, uint8_t* hq, int mode,
                         bool planned, cudaStream_t st, DownLists list = {}) {
  if (E == 384 && (I == 768 || I == 1152) && topk == 6 && P >= 6 * 4096 && P <= 6 * 32768
      && (GR == 64 || GR == 128)) {
    static const bool enable = []{
      const char* v = std::getenv("DS41_ROUTE_SEGMENTS");
      return v && v[0] == '1' && !v[1];
    }();
    if (enable || list.counts) {
      if (planned && mode >= 2) {
        pdl_launch(route_rebind, dim3(1), dim3(512), 0, st, GR, Gm, slot, items, G);
        return;
      }
      if (mode <= 1) {
        // At most ceil(P/4096)*384*4 bytes, versus P*I available.
        // hq is dead until after permutation. No scratch on late bind.
        auto* bins = reinterpret_cast<int*>(hq);
        auto group = [&](auto split) {
          constexpr bool S = decltype(split)::value;
          if (P <= 6 * 8192)
            segmented_routes<4096,512,4,S>(idx,P,GR,Gm,G,items,pm,prow,slot,bins,st,list);
          else
            segmented_routes<4096,512,16,S>(idx,P,GR,Gm,G,items,pm,prow,slot,bins,st,list);
        };
        if (planned) group(std::true_type{});
        else group(std::false_type{});
        return;
      }
    }
  }
  if (mode == 3) launch_group_kernel<true,true>(idx, P, GR, E, G, items, pm, prow, slot, st);
  else if (mode == 2) launch_group_kernel<true>(idx, P, GR, E, G, items, pm, prow, slot, st);
  else launch_group_kernel<false>(idx, P, GR, E, G, items, pm, prow, slot, st);
}
