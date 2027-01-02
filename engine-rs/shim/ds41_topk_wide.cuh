// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Included after both the single CTA and the six-stage wide top-k.
#pragma once

// Store per-slice histograms instead of adding into a global histogram.
// A bin never exceeds SL (<=8192). The low digit histogram also records
// the count strictly above the high byte. Together these give the exact
// slice counts without another pass over scores. Hist, row and count
// storage is overwritten, never read on entry, and private to the call.
template<int SL, int Style, bool Low>
__global__ __launch_bounds__(256) void topk_local_hist(const __nv_bfloat16* __restrict__ score, int tc,
    const TkwRow* __restrict__ st, unsigned short* __restrict__ hist, int2* __restrict__ cnt) {
  constexpr int NS = (Style & 1) ? 8 : 1;
  const int tid = threadIdx.x, lane = tid & 31;
  const int t = blockIdx.y, p = blockIdx.x, part = t * gridDim.x + p, off = p * SL;
  const auto* row = score + (long long)t * tc;
  const unsigned want = Low ? st[t].prefix : 0u;
  __shared__ unsigned h[NS][256];
  using Red = cub::BlockReduce<int,256>;
  __shared__ typename Red::TempStorage temp;
#pragma unroll
  for (int i=0;i<NS;++i) h[i][tid] = 0;
  __syncthreads();
  int gt = 0;
#pragma unroll 4
  for (int a = 0; a < SL; a += 256) {
    const int i = off + a + tid;
    const unsigned key = i < tc ? tk_key(row[i]) : 0;
    const unsigned high = key >> 8;
    const unsigned bin = Low ? key & 255u : high;
    const bool ok = i < tc && (!Low || high == want);
    gt += i < tc && high > want;
    auto* addr = &h[NS == 1 ? 0 : tid >> 5][bin];
    if constexpr (Style & (Low ? 4 : 2)) {
      const unsigned peers = __match_any_sync(0xffffffffu, ok ? bin : 256u);
      if (ok && lane == __ffs(peers)-1) atomicAdd(addr, (unsigned)__popc(peers));
    } else if (ok) atomicAdd(addr, 1u);
  }
  __syncthreads();
  unsigned value = h[0][tid];
#pragma unroll
  for (int i=1;i<NS;++i) value += h[i][tid];
  hist[part*256+tid] = (unsigned short)value;
  if constexpr (Low) {
    const int n = Red(temp).Sum(gt);
    if (tid==0) cnt[part] = make_int2(n,0);
  }
}

template<bool Low>
__global__ __launch_bounds__(256) void topk_local_digit(const unsigned short* __restrict__ hist, int slices,
    int k, TkwRow* __restrict__ st, int2* __restrict__ cnt) {
  const int tid = threadIdx.x, t = blockIdx.x, bin = 255-tid, lane = tid&31;
  const auto* bins = hist + t * slices * 256;
  __shared__ TkwRow in;
  if (tid == 0) in = Low ? st[t] : TkwRow{0u,k};
  __syncthreads();
  const unsigned need = (unsigned)in.need;
  using Scan = cub::BlockScan<unsigned,256>;
  __shared__ typename Scan::TempStorage tmp;
  __shared__ unsigned digit;
  unsigned sum = 0;
#pragma unroll 4
  for (int p = 0; p < slices; ++p) sum += bins[p*256 + bin];
  unsigned before;
  Scan(tmp).ExclusiveSum(sum,before);
  if (before < need && need <= before+sum) {
    digit = bin;
    st[t] = TkwRow{Low ? (in.prefix << 8) | (unsigned)bin : (unsigned)bin, (int)(need-before)};
  }
  if constexpr (Low) {
    __syncthreads();
    const unsigned d = digit;
    for (int p=tid>>5;p<slices;p+=8) {
      const auto* h = bins + p*256;
      unsigned gt = 0;
#pragma unroll
      for (int a=0;a<256;a+=32) {
        const unsigned b = a+lane;
        gt += b>d ? h[b] : 0;
      }
      gt = __reduce_add_sync(0xffffffffu,gt);
      const int g = t*slices+p;
      if (!lane) cnt[g]=make_int2(cnt[g].x+(int)gt,h[d]);
    }
  }
}

// Once earlier slices are accounted for, classify all 32-element groups
// at once. The packed add has independent 16-bit fields for > and ==.
// Clamp only the equals prefix: ties always go to the lower key index.
template<int SL, bool Vector>
__global__ __launch_bounds__(256) void topk_mask_write(const __nv_bfloat16* __restrict__ score,const int64_t* __restrict__ pos,
    int ratio,int tc,int k,long long offset,const TkwRow* __restrict__ st,const int2* __restrict__ cnt,
    int64_t* __restrict__ out) {
  static_assert(SL<=8192 && SL%256==0);
  const int t = blockIdx.y, p = blockIdx.x, tid = threadIdx.x, lane = tid&31;
  const unsigned threshold = st[t].prefix;
  const int need = st[t].need;
  const int2* parts=cnt+t*gridDim.x;
  const int2 mine=parts[p];
  if (!mine.x && !mine.y) return;
  const auto* row=score+(long long)t*tc;
  const long long len=(pos[t]+1)/ratio;
  constexpr int Width = SL/256;
  using Scan = cub::BlockScan<unsigned,256>;
  __shared__ typename Scan::TempStorage tmp;
  __shared__ int2 prev;
  __shared__ uint2 masks[SL/32];
  if (tid < 32) {
    int gt = 0, eq = 0;
    for (int j=lane;j<p;j+=32) {
      const int2 v = parts[j];
      gt += v.x; eq += v.y;
    }
    gt = __reduce_add_sync(0xffffffffu,gt);
    eq = __reduce_add_sync(0xffffffffu,eq);
    if (!tid) prev=make_int2(gt,eq);
  }
  unsigned above=0,equal=0;
  const int off = p*SL;
  if constexpr (!Vector) {
#pragma unroll 4
    for (int a=0;a<SL;a+=256) {
      const int i = off + a + tid;
      const unsigned key = i<tc ? tk_key(row[i]) : 0;
      const unsigned gt = __ballot_sync(0xffffffffu, i<tc && key>threshold);
      const unsigned eq = __ballot_sync(0xffffffffu, i<tc && key==threshold);
      if (!lane) masks[(a+tid)>>5] = make_uint2(gt,eq);
    }
  }
  __syncthreads();
  if (mine.x==0 && prev.y>=need) return;
  const int first=off+tid*Width;
  if constexpr (!Vector) {
    const uint2 bits=masks[tid*Width/32];
    constexpr unsigned full=0xffffffffu>>(32-Width);
    above = (bits.x >> ((tid*Width)&31)) & full;
    equal = (bits.y >> ((tid*Width)&31)) & full;
  } else {
#pragma unroll
    for(int j=0;j<Width;j+=8){
      const int i=first+j;
      if ((reinterpret_cast<uintptr_t>(row) & 15) == 0 && i+7<tc) {
        uint4 words=*reinterpret_cast<const uint4*>(row+i);
#pragma unroll
        for(int z=0;z<8;z++){
          const unsigned b=((z<4 ? (z<2 ? words.x : words.y) : (z<6 ? words.z : words.w))>>(16*(z&1)))&65535;
          const unsigned key=b&0x8000u ? b^0xffffu : b|0x8000u;
          if(key>threshold)above|=1u<<(j+z);
          if(key==threshold)equal|=1u<<(j+z);
        }
      }else{
#pragma unroll
        for(int z=0;z<8;z++)if(i+z<tc){
          const unsigned key=tk_key(row[i+z]);
          if(key>threshold)above|=1u<<(j+z);
          if(key==threshold)equal|=1u<<(j+z);
        }
      }
    }
  }
  unsigned before;
  Scan(tmp).ExclusiveSum((unsigned)__popc(above) | (unsigned(__popc(equal))<<16),before);
  const int prior_eq=prev.y+int(before>>16);
  int written=prev.x+(int)(before&65535)+min(prior_eq,need);
  int left=need-prior_eq;
  if (left<=0) equal=0;
  while (above|equal) {
    const int z = __ffs(above|equal)-1;
    const unsigned bit=1u<<z;
    const int index=first+z;
    out[(long long)t*k+written++] = index<len ? index+offset : -1;
    above &= ~bit;
    if (equal&bit) { equal &= ~bit; if (--left==0) equal=0; }
  }
}

template<int SL,int Style,bool Vector=false>
static void select_local(const __nv_bfloat16* score,const int64_t* pos,int ratio,int t,int tc,int k,long long offset,
                         int64_t* out,void* scratch,cudaStream_t stream) {
  const int p = 1+(tc-1)/SL;
  auto* st = reinterpret_cast<TkwRow*>(scratch);
  auto* cnt = reinterpret_cast<int2*>(st+t);
  auto* hist = reinterpret_cast<unsigned short*>(cnt+t*p);
  const dim3 grid(p,t);
  topk_local_hist<SL,Style,false><<<grid,256,0,stream>>>(score,tc,st,hist,cnt);
  topk_local_digit<false><<<t,256,0,stream>>>(hist,p,k,st,cnt);
  topk_local_hist<SL,Style,true><<<grid,256,0,stream>>>(score,tc,st,hist,cnt);
  topk_local_digit<true><<<t,256,0,stream>>>(hist,p,k,st,cnt);
  topk_mask_write<SL,Vector><<<grid,256,0,stream>>>(score,pos,ratio,tc,k,offset,st,cnt,out);
}

// Except for this test override the plan is a function of (T, Tc)
// and immutable process configuration only.
static thread_local int g_tkw_force = -1;
extern "C" void ds41_topk_wide_force(int v) { g_tkw_force = v; }
static int tkw_slice(int t, int tc) {
  static const int wide_min = std::getenv("DS41_TOPK_WIDE_MIN") ? std::atoi(std::getenv("DS41_TOPK_WIDE_MIN")) : 65536;
  if (t < 1 || t > 16 || tc < 1 || tc > 67108864 || g_tkw_force == 0 ||
      (g_tkw_force < 0 && (wide_min <= 0 || tc < wide_min))) return 0;
  static const bool local = std::getenv("DS41_TOPK_PIECES") && std::getenv("DS41_TOPK_PIECES")[0] == '1';
  if (!local) return TKW_SL;
  // More rows already supply enough independent blocks. As the context
  // grows, use wider slices to bound the digit reduction and its scratch.
  if (tc <= (t <= 4 ? 65536 : 32768)) return 2048;
  if (tc <= (t <= 4 ? 262144 : 65536)) return 4096;
  return 8192;
}

extern "C" size_t ds41_topk_idx_ws_bytes(int t, int tc) {
  const int sl = tkw_slice(t, tc);
  if (!sl) return 0;
  static_assert(sizeof(TkwRow) == 8 && sizeof(int2) == 8);
  const size_t parts = size_t(t) * (1 + (tc-1)/sl);
  const size_t hist = sl == TKW_SL ? t * 256 * sizeof(unsigned) : parts * 256 * sizeof(unsigned short);
  return t * sizeof(TkwRow) + parts * sizeof(int2) + hist;
}

extern "C" int ds41_topk_idx(const void* raw, const int64_t* pos, int ratio, int T, int Tc, int k, long long offset,
                            int64_t* out, void* scratch, size_t bytes, cudaStream_t stream) {
  if (T < 1 || k < 1 || k > Tc || ratio <= 0) return int(cudaErrorInvalidValue);
  const auto* score = static_cast<const __nv_bfloat16*>(raw);
  const int sl = tkw_slice(T, Tc);
  if (!sl) {
    static const bool resident = [] {
      const char* e = std::getenv("DS41_TOPK_RESIDENT");
      if (!e || std::strcmp(e, "1") != 0) return false;
      std::fprintf(stderr, "[ds41-attn] single-read BF16 top-k up to 32768 columns\n");
      return true;
    }();
    if (resident && Tc <= 32768 && g_tkw_force < 0)
      return resident_select(score, pos, ratio, T, Tc, k, offset, out, stream);
    return int(pdl_launch(topk_idx_kernel, dim3(T), dim3(TK_THREADS), 0, stream, score, pos, ratio, Tc, k, offset, out));
  }
  if (!scratch || (reinterpret_cast<uintptr_t>(scratch) & 7) || bytes < ds41_topk_idx_ws_bytes(T, Tc))
    return int(cudaErrorInvalidValue);

  if (sl == TKW_SL) {
    // The old digit pass clears bins after consuming them. The first
    // pass must initialize its private histogram on the consumer stream.
    const dim3 grid(1 + (Tc-1) / TKW_SL, T);
    auto* hist = static_cast<unsigned*>(scratch);
    auto* state = reinterpret_cast<TkwRow*>(hist + T * 256);
    auto* cnt = reinterpret_cast<int2*>(state + T);
    const auto rc = cudaMemsetAsync(hist, 0, T * 256 * sizeof(unsigned), stream);
    if (rc != cudaSuccess) return int(rc);
    tkw_hist_kernel<<<grid,TKW_NT,0,stream>>>(score,Tc,hist,state,0);
    tkw_digit_kernel<<<T,32,0,stream>>>(hist,state,k,0);
    tkw_hist_kernel<<<grid,TKW_NT,0,stream>>>(score,Tc,hist,state,1);
    tkw_digit_kernel<<<T,32,0,stream>>>(hist,state,k,1);
    tkw_count_kernel<<<grid,TKW_NT,0,stream>>>(score,Tc,state,cnt);
    tkw_write_kernel<<<grid,TKW_NT,0,stream>>>(score,pos,ratio,Tc,k,offset,state,cnt,out);
  } else {
    if (sl == 2048) select_local<2048,1,true>(score,pos,ratio,T,Tc,k,offset,out,scratch,stream);
    else if (sl == 4096) select_local<4096,1,true>(score,pos,ratio,T,Tc,k,offset,out,scratch,stream);
    else select_local<8192,1,true>(score,pos,ratio,T,Tc,k,offset,out,scratch,stream);
  }
  return int(cudaGetLastError());
}
