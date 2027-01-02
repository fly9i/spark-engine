// SPDX-License-Identifier: LicenseRef-MITNC-1.0
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cublasLt.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>
#include <memory>
#include <cstdio>
#include <vector>
#include <algorithm>

extern "C" void* rs_current_stream();
extern "C" void* rs_cublas_handle();
static inline cudaStream_t cur_stream() { return (cudaStream_t)rs_current_stream(); }

#define TORCH_CHECK(cond, ...) do { if (!(cond)) { throw std::runtime_error("lt check failed: " #cond); } } while (0)

struct WsBuf {
    void* ptr = nullptr;
    size_t bytes = 0;
    void* data_ptr() const { return ptr; }
    size_t numel() const { return bytes; }
};

struct Plan {
    cublasLtMatmulDesc_t op=nullptr;
    cublasLtMatrixLayout_t a=nullptr,b=nullptr,c=nullptr;
    cublasLtMatmulHeuristicResult_t algorithms[32];int count=0;
    ~Plan(){if(op)cublasLtMatmulDescDestroy(op);if(a)cublasLtMatrixLayoutDestroy(a);if(b)cublasLtMatrixLayoutDestroy(b);if(c)cublasLtMatrixLayoutDestroy(c);}
};
// This engine serializes all CUDA work per process. Scratch has process
// lifetime so graph executions retain a stable workspace address.
struct Runtime {
    cublasLtHandle_t handle=nullptr;WsBuf workspace;
    std::map<std::tuple<int,int,int,int>,std::unique_ptr<Plan>> plans;
    Runtime(){
        TORCH_CHECK(cublasLtCreate(&handle)==CUBLAS_STATUS_SUCCESS);
        workspace.bytes = 32*1024*1024;
        TORCH_CHECK(cudaMalloc(&workspace.ptr, workspace.bytes)==cudaSuccess);
    }
};
static Runtime& runtime(){static auto* r=new Runtime();return *r;}
static Plan& plan(int m,int n,int k,int fp32) {
    auto& r=runtime();auto key=std::make_tuple(m,n,k,fp32);auto found=r.plans.find(key);if(found!=r.plans.end())return *found->second;
    cudaStreamCaptureStatus captured;cudaStreamIsCapturing(cur_stream(),&captured);
    TORCH_CHECK(captured==cudaStreamCaptureStatusNone,"Lt shape must be warmed before graph capture");
    auto p=std::make_unique<Plan>();
    TORCH_CHECK(cublasLtMatmulDescCreate(&p->op,CUBLAS_COMPUTE_32F,CUDA_R_32F)==CUBLAS_STATUS_SUCCESS);
    cublasOperation_t trans=CUBLAS_OP_T;
    TORCH_CHECK(cublasLtMatmulDescSetAttribute(p->op,CUBLASLT_MATMUL_DESC_TRANSA,&trans,sizeof(trans))==CUBLAS_STATUS_SUCCESS);
    TORCH_CHECK(cublasLtMatrixLayoutCreate(&p->a,CUDA_R_16F,k,n,k)==CUBLAS_STATUS_SUCCESS);
    TORCH_CHECK(cublasLtMatrixLayoutCreate(&p->b,CUDA_R_16F,k,m,k)==CUBLAS_STATUS_SUCCESS);
    TORCH_CHECK(cublasLtMatrixLayoutCreate(&p->c,fp32?CUDA_R_32F:CUDA_R_16F,n,m,n)==CUBLAS_STATUS_SUCCESS);
    cublasLtMatmulPreference_t pref;TORCH_CHECK(cublasLtMatmulPreferenceCreate(&pref)==CUBLAS_STATUS_SUCCESS);
    size_t bytes=r.workspace.numel();cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&bytes,sizeof(bytes));
    auto rc=cublasLtMatmulAlgoGetHeuristic(r.handle,p->op,p->a,p->b,p->c,p->c,pref,32,p->algorithms,&p->count);
    cublasLtMatmulPreferenceDestroy(pref);TORCH_CHECK(rc==CUBLAS_STATUS_SUCCESS && p->count>0,"Lt heuristic failed");
    auto* raw=p.get();r.plans.emplace(key,std::move(p));return *raw;
}
extern "C" int rs_lt_count(int m,int n,int k,int fp32){try{return plan(m,n,k,fp32).count;}catch(const std::exception& e){fprintf(stderr,"[Lt] %s\n",e.what());return -1;}}
extern "C" int rs_lt_mm16(const void* x,const void* w,void* y,int m,int n,int k,int fp32,int algorithm) {
    try{auto& p=plan(m,n,k,fp32);auto& r=runtime();if(algorithm<0||algorithm>=p.count)return -2;
        float alpha=1.f,beta=0.f;
        return int(cublasLtMatmul(r.handle,p.op,&alpha,w,p.a,x,p.b,&beta,y,p.c,y,p.c,&p.algorithms[algorithm].algo,r.workspace.data_ptr(),r.workspace.numel(),cur_stream()));
    }catch(const std::exception& e){fprintf(stderr,"[Lt] %s\n",e.what());return -1;}
}

// ---- FP32 GEMM of a row subset with the bits of the whole call (the DS41 router, sequence-parallel routing)
// y [m, n] = x [m, k] . w [n, k]^T in FP32 as at::matmul computes it for `full` rows (cuBLAS's SIMT sgemm: each output
// element one thread's FMA chain over its K slice, the split-K slices summed in order inside the kernel), for any m:
// the cublasLt configuration (algorithm, tile, stages, split-K, reduction, swizzle) that gives at::matmul's bits for the
// full call and for row subsets of it is found once per (full, n, k) on random data and then run on m rows. A row's
// result then depends only on that configuration (no other row enters it). Not found: rs_lt_rows_mm returns 1 and the
// caller keeps the full-shape call.
namespace {
struct Lay { cublasLtMatmulDesc_t op=nullptr; cublasLtMatrixLayout_t a=nullptr,b=nullptr,c=nullptr; };
Lay& lay32(int m,int n,int k) {
    static std::map<std::tuple<int,int,int>,Lay> ls; auto key=std::make_tuple(m,n,k); auto f=ls.find(key); if(f!=ls.end()) return f->second;
    Lay l; cublasOperation_t t=CUBLAS_OP_T;
    TORCH_CHECK(cublasLtMatmulDescCreate(&l.op,CUBLAS_COMPUTE_32F,CUDA_R_32F)==CUBLAS_STATUS_SUCCESS);
    TORCH_CHECK(cublasLtMatmulDescSetAttribute(l.op,CUBLASLT_MATMUL_DESC_TRANSA,&t,sizeof(t))==CUBLAS_STATUS_SUCCESS);
    TORCH_CHECK(cublasLtMatrixLayoutCreate(&l.a,CUDA_R_32F,k,n,k)==CUBLAS_STATUS_SUCCESS);
    TORCH_CHECK(cublasLtMatrixLayoutCreate(&l.b,CUDA_R_32F,k,m,k)==CUBLAS_STATUS_SUCCESS);
    TORCH_CHECK(cublasLtMatrixLayoutCreate(&l.c,CUDA_R_32F,n,m,n)==CUBLAS_STATUS_SUCCESS);
    return ls.emplace(key,l).first->second;
}
int run32(const cublasLtMatmulAlgo_t& al,const float* x,const float* w,float* y,int m,int n,int k) {
    auto& r=runtime(); auto& l=lay32(m,n,k); float one=1.f,zero=0.f;
    return int(cublasLtMatmul(r.handle,l.op,&one,w,l.a,x,l.b,&zero,y,l.c,y,l.c,&al,r.workspace.data_ptr(),r.workspace.numel(),cur_stream()));
}
bool check32(const cublasLtMatmulAlgo_t& al,int m,int n,int k) {
    auto& r=runtime(); auto& l=lay32(m,n,k); cublasLtMatmulHeuristicResult_t h{};
    return cublasLtMatmulAlgoCheck(r.handle,l.op,l.a,l.b,l.c,l.c,&al,&h)==CUBLAS_STATUS_SUCCESS && h.workspaceSize<=(size_t)r.workspace.numel();
}
template<class T> std::vector<T> cap(const cublasLtMatmulAlgo_t& al,cublasLtMatmulAlgoCapAttributes_t a) {
    size_t sz=0; cublasLtMatmulAlgoCapGetAttribute(&al,a,nullptr,0,&sz); std::vector<T> v(sz/sizeof(T));
    if(sz) cublasLtMatmulAlgoCapGetAttribute(&al,a,v.data(),sz,&sz); return v;
}
template<class T> T cap1(const cublasLtMatmulAlgo_t& al,cublasLtMatmulAlgoCapAttributes_t a) { T v{}; size_t sz=0; cublasLtMatmulAlgoCapGetAttribute(&al,a,&v,sizeof(v),&sz); return v; }
template<class T> void cfg(cublasLtMatmulAlgo_t& al,cublasLtMatmulAlgoConfigAttributes_t a,T v) { cublasLtMatmulAlgoConfigSetAttribute(&al,a,&v,sizeof(v)); }
template<class T> T cfgget(const cublasLtMatmulAlgo_t& al,cublasLtMatmulAlgoConfigAttributes_t a) { T v{}; size_t sz=0; cublasLtMatmulAlgoConfigGetAttribute(&al,a,&v,sizeof(v),&sz); return v; }
struct Found { bool ok=false; cublasLtMatmulAlgo_t algo; };
std::map<std::tuple<int,int,int>,Found>& found() { static std::map<std::tuple<int,int,int>,Found> f; return f; }
}
// the configuration for (full, n, k) with weights w [n, k] FP32 (device); 0 found, 1 none; verbose: print it
extern "C" int rs_lt_rows_find(const float* w,int full,int n,int k,int verbose) {
    try {
        auto key=std::make_tuple(full,n,k); auto f=found().find(key); if(f!=found().end()) return f->second.ok?0:1;
        cudaStreamCaptureStatus cs; cudaStreamIsCapturing(cur_stream(),&cs);
        TORCH_CHECK(cs==cudaStreamCaptureStatusNone,"rs_lt_rows_find inside a graph capture");
        // test rows: BF16-valued, irregular, made on host and copied to device (no RNG state touched)
        const size_t x_elems = (size_t)full * (size_t)k;
        const size_t y_elems = (size_t)full * (size_t)n;
        std::vector<float> hx(x_elems);
        for (size_t idx = 0; idx < x_elems; ++idx) {
            float v = std::sin((float)idx * 0.7548776662f + 0.31f) * std::cos((float)idx * 0.0123f) * 4.f;
            uint32_t bits; std::memcpy(&bits, &v, 4);
            bits = (bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u;
            std::memcpy(&hx[idx], &bits, 4);
        }
        struct DevBuf {
            float* p = nullptr;
            DevBuf(size_t n) { TORCH_CHECK(cudaMalloc(&p, n * sizeof(float)) == cudaSuccess); }
            ~DevBuf() { if (p) cudaFree(p); }
        };
        DevBuf dX(x_elems), dRef(y_elems), dY(y_elems);
        TORCH_CHECK(cudaMemcpy(dX.p, hx.data(), x_elems * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
        float one = 1.f, zero = 0.f;
        cublasHandle_t bh = (cublasHandle_t)rs_cublas_handle();
        TORCH_CHECK(cublasSgemm(bh, CUBLAS_OP_T, CUBLAS_OP_N, n, full, k, &one, w, k, dX.p, k, &zero, dRef.p, n) == CUBLAS_STATUS_SUCCESS);
        TORCH_CHECK(cudaStreamSynchronize(cur_stream()) == cudaSuccess);
        std::vector<float> hRef(y_elems), hY(y_elems);
        TORCH_CHECK(cudaMemcpy(hRef.data(), dRef.p, y_elems * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
        const int subs[][2]={{0,full/3},{full/3,full/3+1},{1,1},{129,64},{full-full/3,full/3},{7,full-7}};
        auto eq_sub = [&](const float* dev_p, size_t off_rows, size_t m_rows) -> bool {
            const size_t cnt = m_rows * (size_t)n;
            if (cudaStreamSynchronize(cur_stream()) != cudaSuccess) return false;
            if (cudaMemcpy(hY.data(), dev_p, cnt * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return false;
            return std::memcmp(hY.data(), hRef.data() + off_rows * (size_t)n, cnt * sizeof(float)) == 0;
        };
        auto test=[&](cublasLtMatmulAlgo_t al)->bool {
            if(!check32(al,full,n,k) || run32(al,dX.p,w,dY.p,full,n,k)) return false;
            if(!eq_sub(dY.p, 0, (size_t)full)) return false;
            for(auto& s:subs) { int o=s[0],m=s[1]; if(m<1||o+m>full) continue;
                if(!check32(al,m,n,k)) return false;
                if(run32(al,dX.p+(long long)o*k,w,dY.p,m,n,k) || !eq_sub(dY.p, (size_t)o, (size_t)m)) return false; }
            return true; };
        auto& r=runtime(); auto& l=lay32(full,n,k);
        std::vector<cublasLtMatmulAlgo_t> cands;
        { cublasLtMatmulPreference_t pref; cublasLtMatmulPreferenceCreate(&pref); size_t b=r.workspace.numel();
          cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&b,sizeof(b));
          cublasLtMatmulHeuristicResult_t hr[64]; int cnt=0; cublasLtMatmulAlgoGetHeuristic(r.handle,l.op,l.a,l.b,l.c,l.c,pref,64,hr,&cnt); cublasLtMatmulPreferenceDestroy(pref);
          for(int i=0;i<cnt;++i) cands.push_back(hr[i].algo); }
        Found res; int tried=0;
        for(auto& c:cands) { ++tried; if(test(c)) { res.ok=true; res.algo=c; break; } }
        if(!res.ok) {
            // not among the heuristic's: every enumerated configuration
            cands.clear();
            int ids[256],nid=0; cublasLtMatmulAlgoGetIds(r.handle,CUBLAS_COMPUTE_32F,CUDA_R_32F,CUDA_R_32F,CUDA_R_32F,CUDA_R_32F,CUDA_R_32F,256,ids,&nid);
            for(int i=0;i<nid;++i) { cublasLtMatmulAlgo_t al; if(cublasLtMatmulAlgoInit(r.handle,CUBLAS_COMPUTE_32F,CUDA_R_32F,CUDA_R_32F,CUDA_R_32F,CUDA_R_32F,CUDA_R_32F,ids[i],&al)) continue;
                auto tiles=cap<uint32_t>(al,CUBLASLT_ALGO_CAP_TILE_IDS); if(tiles.empty()) tiles.push_back(CUBLASLT_MATMUL_TILE_UNDEFINED);
                auto stages=cap<uint32_t>(al,CUBLASLT_ALGO_CAP_STAGES_IDS); if(stages.empty()) stages.push_back(CUBLASLT_MATMUL_STAGES_UNDEFINED);
                const int splitk=cap1<int32_t>(al,CUBLASLT_ALGO_CAP_SPLITK_SUPPORT); const uint32_t red=cap1<uint32_t>(al,CUBLASLT_ALGO_CAP_REDUCTION_SCHEME_MASK);
                const int swz=cap1<uint32_t>(al,CUBLASLT_ALGO_CAP_CTA_SWIZZLING_SUPPORT);
                for(auto t:tiles) for(auto s:stages) for(int sk=1;sk<=(splitk?16:1);++sk) for(uint32_t rs=0;rs<=8;rs=rs?rs<<1:1) for(int z=0;z<=swz;++z) {
                    if(sk==1&&rs) continue; if(sk>1&&rs&&!(red&rs)) continue; if(sk>1&&!rs) continue;
                    cublasLtMatmulAlgo_t c=al; cfg<uint32_t>(c,CUBLASLT_ALGO_CONFIG_TILE_ID,t); cfg<uint32_t>(c,CUBLASLT_ALGO_CONFIG_STAGES_ID,s);
                    cfg<int32_t>(c,CUBLASLT_ALGO_CONFIG_SPLITK_NUM,sk); cfg<uint32_t>(c,CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,rs); cfg<uint32_t>(c,CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING,(uint32_t)z);
                    cands.push_back(c); } }
            // the heuristic's own list first, then the enumerated configurations with cuBLAS's SIMT sgemm tile (128 x 256) first
            { std::stable_partition(cands.begin(),cands.end(),[](const cublasLtMatmulAlgo_t& c){ return cfgget<uint32_t>(c,CUBLASLT_ALGO_CONFIG_TILE_ID)==CUBLASLT_MATMUL_TILE_128x256; }); }
            for(auto& c:cands) { ++tried; if(test(c)) { res.ok=true; res.algo=c; break; } }
        }
        cudaGetLastError();
        if(verbose) {
            if(res.ok) fprintf(stderr,"[Lt rows] full %d n %d k %d: config found after %d of %zu (algo %d tile %u stages %u splitk %d reduction %u swizzle %u)\n",full,n,k,tried,cands.size(),
                cfgget<int32_t>(res.algo,CUBLASLT_ALGO_CONFIG_ID),cfgget<uint32_t>(res.algo,CUBLASLT_ALGO_CONFIG_TILE_ID),cfgget<uint32_t>(res.algo,CUBLASLT_ALGO_CONFIG_STAGES_ID),
                cfgget<int32_t>(res.algo,CUBLASLT_ALGO_CONFIG_SPLITK_NUM),cfgget<uint32_t>(res.algo,CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME),cfgget<uint32_t>(res.algo,CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING));
            else fprintf(stderr,"[Lt rows] full %d n %d k %d: no configuration among %zu reproduces at::matmul\n",full,n,k,cands.size());
        }
        found()[key]=res; return res.ok?0:1;
    } catch(const std::exception& e) { fprintf(stderr,"[Lt rows] %s\n",e.what()); return -1; }
}
// y [m, n] = x [m, k] . w^T with the bits of rows of an at::matmul over `full` rows (rs_lt_rows_find first; 1: none)
extern "C" int rs_lt_rows_mm(const float* x,const float* w,float* y,int full,int m,int n,int k) {
    try { auto f=found().find(std::make_tuple(full,n,k)); if(f==found().end()||!f->second.ok) return 1;
          if(!check32(f->second.algo,m,n,k)) return 2; return run32(f->second.algo,x,w,y,m,n,k)?3:0; }
    catch(const std::exception& e) { fprintf(stderr,"[Lt rows] %s\n",e.what()); return -1; }
}

// ---- Exact BF16 x BF16 -> FP32 Tensor Core GEMM (CUBLAS_COMPUTE_32F): y [m, n] = x [m, k] . w [n, k]^T
// Zero input/weight truncation (both inputs are native BF16 -> exact in BF16 MMA with FP32 accumulation).
static Plan* plan_bf16_f32(int m, int n, int k) {
    static auto* cache = new std::map<std::tuple<int,int,int>, std::unique_ptr<Plan>>();
    auto key = std::make_tuple(m, n, k);
    auto found = cache->find(key);
    if (found != cache->end()) return found->second.get();
    cudaStreamCaptureStatus captured;
    cudaStreamIsCapturing(cur_stream(), &captured);
    if (captured != cudaStreamCaptureStatusNone) return nullptr;
    auto& r = runtime();
    auto p = std::make_unique<Plan>();
    if (cublasLtMatmulDescCreate(&p->op, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return nullptr;
    cublasOperation_t trans = CUBLAS_OP_T;
    if (cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_TRANSA, &trans, sizeof(trans)) != CUBLAS_STATUS_SUCCESS) return nullptr;
    if (cublasLtMatrixLayoutCreate(&p->a, CUDA_R_16BF, k, n, k) != CUBLAS_STATUS_SUCCESS) return nullptr;
    if (cublasLtMatrixLayoutCreate(&p->b, CUDA_R_16BF, k, m, k) != CUBLAS_STATUS_SUCCESS) return nullptr;
    if (cublasLtMatrixLayoutCreate(&p->c, CUDA_R_32F, n, m, n) != CUBLAS_STATUS_SUCCESS) return nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) return nullptr;
    size_t bytes = r.workspace.numel();
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &bytes, sizeof(bytes));
    auto rc = cublasLtMatmulAlgoGetHeuristic(r.handle, p->op, p->a, p->b, p->c, p->c, pref, 1, p->algorithms, &p->count);
    cublasLtMatmulPreferenceDestroy(pref);
    if (rc != CUBLAS_STATUS_SUCCESS || p->count <= 0) return nullptr;
    auto* raw = p.get();
    cache->emplace(key, std::move(p));
    return raw;
}
extern "C" int rs_lt_bf16_f32(const void* x, const void* w, float* y, int m, int n, int k) {
    try {
        auto* p = plan_bf16_f32(m, n, k);
        if (!p) return 1;
        auto& r = runtime();
        float alpha = 1.f, beta = 0.f;
        return int(cublasLtMatmul(r.handle, p->op, &alpha, w, p->a, x, p->b, &beta, y, p->c, y, p->c,
                                  &p->algorithms[0].algo, r.workspace.data_ptr(), r.workspace.numel(),
                                  cur_stream()));
    } catch (const std::exception& e) {
        fprintf(stderr, "[Lt bf16] %s\n", e.what());
        return -1;
    }
}

// TP-safe warmed BF16xBF16->FP32 cuBLASLt path:
// On SM121, the first cublasLtMatmul launch of any >48KB-SMEM nvjet kernel calls cuKernelSetAttribute()
// inside the CUDA driver, which can deadlock if a device-side RDMA polling kernel is active on another
// stream. Warming ONE fixed algo per (n, k) at startup (with zero RDMA ops in flight) and reusing ONLY
// that pre-warmed algo at runtime eliminates cuKernelSetAttribute() during serving for all M.
struct WarmBf16 {
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatmulAlgo_t algo{};
    bool ok = false;
};
static std::map<std::pair<int,int>, WarmBf16>& warm_bf16_map() {
    static auto* m = new std::map<std::pair<int,int>, WarmBf16>();
    return *m;
}
struct SafeLayout {
    cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
    bool ok = false;
    ~SafeLayout() {
        if (a) cublasLtMatrixLayoutDestroy(a);
        if (b) cublasLtMatrixLayoutDestroy(b);
        if (c) cublasLtMatrixLayoutDestroy(c);
    }
};
extern "C" int rs_lt_bf16_f32_warm(int n, int k) {
    try {
        auto key = std::make_pair(n, k);
        auto& mp = warm_bf16_map();
        if (mp.count(key)) return mp[key].ok ? 0 : 1;
        auto& r = runtime();
        WarmBf16 wb;
        if (cublasLtMatmulDescCreate(&wb.op, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return 1;
        cublasOperation_t trans = CUBLAS_OP_T;
        if (cublasLtMatmulDescSetAttribute(wb.op, CUBLASLT_MATMUL_DESC_TRANSA, &trans, sizeof(trans)) != CUBLAS_STATUS_SUCCESS) return 1;
        const int m_ref = 2048;
        cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
        cublasLtMatmulPreference_t pref = nullptr;
        cublasLtMatmulHeuristicResult_t res{};
        int count = 0;
        bool ok =
            cublasLtMatrixLayoutCreate(&a, CUDA_R_16BF, k, n, k) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatrixLayoutCreate(&b, CUDA_R_16BF, k, m_ref, k) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatrixLayoutCreate(&c, CUDA_R_32F, n, m_ref, n) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS;
        if (ok) {
            size_t bytes = r.workspace.numel();
            cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &bytes, sizeof(bytes));
            ok = cublasLtMatmulAlgoGetHeuristic(r.handle, wb.op, a, b, c, c, pref, 1, &res, &count) == CUBLAS_STATUS_SUCCESS && count > 0;
        }
        if (ok) {
            wb.algo = res.algo;
            // Execute once at startup (no RDMA active) so cuKernelSetAttribute completes permanently.
            void *dx = nullptr, *dw = nullptr, *dy = nullptr;
            const size_t bx = (size_t)m_ref * k * 2, bw = (size_t)n * k * 2, by = (size_t)m_ref * n * 4;
            ok = cudaMalloc(&dx, bx) == cudaSuccess && cudaMalloc(&dw, bw) == cudaSuccess && cudaMalloc(&dy, by) == cudaSuccess;
            if (ok) {
                cudaMemset(dx, 0, bx); cudaMemset(dw, 0, bw);
                float alpha = 1.f, beta = 0.f;
                auto st = cur_stream();
                ok = cublasLtMatmul(r.handle, wb.op, &alpha, dw, a, dx, b, &beta,
                                    dy, c, dy, c, &wb.algo,
                                    r.workspace.data_ptr(), r.workspace.numel(), st) == CUBLAS_STATUS_SUCCESS;
                if (ok) cudaStreamSynchronize(st);
            }
            if (dx) cudaFree(dx); if (dw) cudaFree(dw); if (dy) cudaFree(dy);
        }
        if (pref) cublasLtMatmulPreferenceDestroy(pref);
        if (a) cublasLtMatrixLayoutDestroy(a);
        if (b) cublasLtMatrixLayoutDestroy(b);
        if (c) cublasLtMatrixLayoutDestroy(c);
        wb.ok = ok;
        mp.emplace(key, wb);
        return ok ? 0 : 1;
    } catch (const std::exception& e) {
        fprintf(stderr, "[Lt bf16 warm] %s\n", e.what());
        return -1;
    }
}
extern "C" int rs_lt_bf16_f32_safe(const void* x, const void* w, float* y, int m, int n, int k) {
    try {
        auto& mp = warm_bf16_map();
        auto it = mp.find(std::make_pair(n, k));
        if (it == mp.end() || !it->second.ok) return 1;
        auto& wb = it->second;
        auto& r = runtime();
        static auto* lcache = new std::map<std::tuple<int,int,int>, std::unique_ptr<SafeLayout>>();
        auto lkey = std::make_tuple(m, n, k);
        auto lit = lcache->find(lkey);
        SafeLayout* sl = nullptr;
        if (lit != lcache->end()) {
            sl = lit->second.get();
        } else {
            cudaStreamCaptureStatus captured;
            cudaStreamIsCapturing(cur_stream(), &captured);
            if (captured != cudaStreamCaptureStatusNone) return 1;
            auto p = std::make_unique<SafeLayout>();
            cublasLtMatmulHeuristicResult_t chk{};
            bool ok =
                cublasLtMatrixLayoutCreate(&p->a, CUDA_R_16BF, k, n, k) == CUBLAS_STATUS_SUCCESS &&
                cublasLtMatrixLayoutCreate(&p->b, CUDA_R_16BF, k, m, k) == CUBLAS_STATUS_SUCCESS &&
                cublasLtMatrixLayoutCreate(&p->c, CUDA_R_32F, n, m, n) == CUBLAS_STATUS_SUCCESS &&
                cublasLtMatmulAlgoCheck(r.handle, wb.op, p->a, p->b, p->c, p->c, &wb.algo, &chk) == CUBLAS_STATUS_SUCCESS &&
                chk.state == CUBLAS_STATUS_SUCCESS && chk.workspaceSize <= (size_t) r.workspace.numel();
            p->ok = ok;
            sl = p.get();
            lcache->emplace(lkey, std::move(p));
        }
        if (!sl || !sl->ok) return 1;
        float alpha = 1.f, beta = 0.f;
        return int(cublasLtMatmul(r.handle, wb.op, &alpha, w, sl->a, x, sl->b, &beta, y, sl->c, y, sl->c,
                                  &wb.algo, r.workspace.data_ptr(), r.workspace.numel(),
                                  cur_stream()));
    } catch (const std::exception& e) {
        fprintf(stderr, "[Lt bf16 safe] %s\n", e.what());
        return -1;
    }
}

// ---- Native Blackwell MXFP8 GEMM (CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0, L1 lossless) ----
// Y[M, N] (BF16 or FP32) = A[M, K] (E4M3 + UE8M0 [M, K/32]) . W[N, K]^T (E4M3 + UE8M0 [N/32, K/32]).
// Also supports grouped wo_a direct MXFP8 output (D_OUT_SCALE_MODE = VEC32_UE8M0, BATCH_COUNT = groups).
// Startup warmup (rs_lt_mxfp8_warm / rs_lt_mxfp8_grouped_q8_warm) pre-tunes & executes each bucket's
// winning algo once at model load (zero RDMA active) so runtime never triggers cuKernelSetAttribute().
#include <mutex>
#include <unordered_map>
#include <fstream>

extern "C" int ds41_swizzle_sf_u32(const void* src, void* dst, int R, int K_blk, int row_div, cudaStream_t st);
extern "C" int ds41_swizzle_sf_strided_u32(const void* src, void* dst, int R, int K_blk, int row_stride_blk, int groups, cudaStream_t st);
extern "C" int ds41_swizzle_sf_w_grouped_u32(const void* src, void* dst, int N, int K_blk, int groups, cudaStream_t st);
extern "C" int ds41_unswizzle_sf_dout_u32(const void* src, void* dst, int M, int N_blk, int dst_row_blk, int groups, cudaStream_t st);
extern "C" int ds41_fp8_gemm_mx_native(const void* aq, const void* as_, const void* w, const void* ws, void* y,
                                       int M, int N, int K, int bf16out, cudaStream_t st);
extern "C" int ds41_fp8_gemm_mx_grouped_q8_native(const void* aq, const void* as_, const void* w, const void* ws,
                                                  void* yq, void* ysc, int M, int N, int K, int groups, int ld_out, cudaStream_t st);

namespace {
struct MxPlan {
    bool use_lt = false;
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t lA = nullptr, lB = nullptr, lC = nullptr, lD = nullptr;
    cublasLtMatmulAlgo_t algo{};
    size_t ws_bytes = 0;
    ~MxPlan() {
        if (op) cublasLtMatmulDescDestroy(op);
        if (lA) cublasLtMatrixLayoutDestroy(lA);
        if (lB) cublasLtMatrixLayoutDestroy(lB);
        if (lC) cublasLtMatrixLayoutDestroy(lC);
        if (lD) cublasLtMatrixLayoutDestroy(lD);
    }
};

struct MxWarmBucket {
    bool valid = false;
    bool use_lt = false;
    cublasLtMatmulAlgo_t algo{};
    size_t ws_bytes = 0;
};

struct MxStreamBuf {
    void* sa = nullptr; size_t sa_cap = 0;
    void* sb = nullptr; size_t sb_cap = 0;
    void* sd = nullptr; size_t sd_cap = 0;
    void* ws = nullptr; size_t ws_cap = 0;
    bool ensure(size_t need_sa, size_t need_sb, size_t need_sd, size_t need_ws) {
        auto grow = [](void*& ptr, size_t& cap, size_t need, size_t min_cap) -> bool {
            if (need <= cap) return true;
            if (ptr) cudaFree(ptr);
            size_t c = std::max(need, min_cap);
            if (cudaMalloc(&ptr, c) != cudaSuccess) { ptr = nullptr; cap = 0; return false; }
            cap = c;
            return true;
        };
        return grow(sa, sa_cap, need_sa, (size_t)2 << 20) &&
               grow(sb, sb_cap, need_sb, (size_t)2 << 20) &&
               grow(sd, sd_cap, need_sd, (size_t)1 << 20) &&
               grow(ws, ws_cap, need_ws, (size_t)16 << 20);
    }
};

static std::mutex g_mx_mu;
static std::map<std::tuple<int, int, int, int>, std::unique_ptr<MxPlan>> g_mx_plans;
static std::map<std::tuple<int, int, int, int>, MxWarmBucket> g_mx_warm; // (bucket, N, K, bf16out)
static std::map<std::tuple<int, int, int, int, int>, std::unique_ptr<MxPlan>> g_gq8_plans; // (M, N, K, G, ld_out)
static std::map<std::tuple<int, int, int, int>, MxWarmBucket> g_gq8_warm; // (bucket, N, K, G)
static std::unordered_map<cudaStream_t, MxStreamBuf> g_mx_bufs;

static inline int mx_bucket(int M) { return M <= 1024 ? 0 : M <= 2048 ? 1 : 2; }
static inline int mx_bucket_m(int b) { return b == 0 ? 683 : b == 1 ? 1366 : 2731; }

// DeepSeek V4.1 Flash, GB10, 1214 packed shards. The original warmed MX
// plans from all three ranks, reduced to public cuBLASLt config attributes.
// No library object or input data is serialized. Compare by attributes rather
// than heuristic position, which may change with shape or library order.

namespace ds41_profile {
struct Algo {
    uint32_t id, tile, split, reduction, custom, stages, cluster;
};
constexpr Algo algos[] = {
    {67, 20, 1, 0, 22, 36, 0},
    {67, 20, 1, 0, 23, 36, 0},
    {67, 23, 1, 0, 15, 35, 0},
    {67, 23, 1, 0, 23, 35, 0},
    {67, 23, 1, 0, 31, 35, 0},
    {67, 24, 1, 0, 22, 35, 0},
    {67, 24, 1, 0, 23, 35, 0},
    {67, 24, 1, 0, 30, 35, 0},
    {67, 24, 1, 0, 31, 35, 0},
    {70, 20, 1, 0, 0, 36, 0},
    {70, 20, 1, 0, 0, 36, 2},
    {70, 20, uint32_t(-2), 2, 0, 36, 0},
};
struct Shape {
    int n, k, groups; // groups == 0: regular BF16 output, positive: grouped Q8
    int plan[3][3];   // [rank][row bucket], -1 for unused shapes
};
constexpr Shape shapes[] = {
    {1024, 4096, 2, {{-1, -1, -1}, {-1, -1, -1}, {10, 10, 10}}},
    {1024, 4096, 3, {{10, 10, 10}, {10, 10, 10}, {-1, -1, -1}}},
    {1024, 4096, 4, {{10, 10, 10}, {10, 10, 10}, {-1, -1, -1}}},
    {1024, 4096, 8, {{10, 10, 10}, {10, 10, 10}, {10, 10, 10}}},
    {1536, 5120, 0, {{11, 9, 7}, {11, 9, 6}, {0, 11, 7}}},
    {1792, 5120, 0, {{2, 11, 11}, {5, 11, 11}, {5, 11, 11}}},
    {2304, 5120, 0, {{11, 11, 11}, {11, 11, 11}, {-1, -1, -1}}},
    {4096, 1280, 0, {{2, 9, 9}, {4, 9, 9}, {8, 9, 9}}},
    {5120, 768, 0, {{9, 9, 11}, {9, 0, 11}, {9, 9, 11}}},
    {5120, 1152, 0, {{9, 9, 9}, {9, 0, 11}, {-1, -1, -1}}},
    {5120, 2048, 0, {{-1, -1, -1}, {-1, -1, -1}, {9, 9, 9}}},
    {5120, 3072, 0, {{9, 2, 9}, {11, 2, 9}, {-1, -1, -1}}},
    {5120, 4096, 0, {{9, 2, 9}, {9, 2, 9}, {-1, -1, -1}}},
    {5120, 8192, 0, {{0, 3, 0}, {0, 11, 0}, {1, 3, 0}}},
    {8192, 1280, 0, {{-1, -1, -1}, {-1, -1, -1}, {9, 9, 9}}},
    {8512, 6144, 0, {{-1, -1, -1}, {-1, -1, -1}, {11, 11, 0}}},
    {8544, 6144, 0, {{11, 11, 7}, {11, 11, 7}, {-1, -1, -1}}},
    {12288, 1280, 0, {{9, 9, 9}, {9, 9, 9}, {-1, -1, -1}}},
    {12800, 6144, 0, {{11, 11, 7}, {1, 11, 0}, {-1, -1, -1}}},
    {16384, 1280, 0, {{9, 9, 9}, {9, 9, 9}, {-1, -1, -1}}},
    {25536, 6144, 0, {{-1, -1, -1}, {-1, -1, -1}, {1, 9, 0}}},
    {25600, 6144, 0, {{1, 3, 9}, {1, 3, 9}, {1, 3, 9}}},
    {25632, 6144, 0, {{11, 9, 9}, {0, 9, 9}, {-1, -1, -1}}},
    {32768, 1280, 0, {{9, 9, 9}, {9, 9, 9}, {9, 9, 9}}},
};

inline int plan_id(int rank, int bucket, int n, int k, int g) {
    if (rank < 0 || rank > 2 || bucket < 0 || bucket > 2) return -1;
    for (const auto& shape : shapes)
        if (shape.n == n && shape.k == k && shape.groups == g)
            return shape.plan[rank][bucket];
    return -1;
}
} // namespace ds41_profile

// Use a fixed profile at startup and never race timed candidates on a live
// activation. DS41_PF_LT_STABLE=0 is the legacy v1 file / timed tuner.
static bool mx_stable() {
    static const bool on = !std::getenv("DS41_PF_LT_STABLE") || std::getenv("DS41_PF_LT_STABLE")[0] != '0';
    return on;
}

static int config_id(const cublasLtMatmulAlgo_t& algo) {
    uint32_t v[9]{};
    size_t got = 0;
    for (int j=0;j<9;j++) {
        const size_t bytes = j>=7 ? 2 : 4;
        auto attr = static_cast<cublasLtMatmulAlgoConfigAttributes_t>(j);
        if (cublasLtMatmulAlgoConfigGetAttribute(&algo,attr,&v[j],bytes,&got)!=CUBLAS_STATUS_SUCCESS) return -1;
    }
    if (v[4] || v[7]) return -1;
    int id = 0;
    for (const auto& a : ds41_profile::algos) {
        if (a.id==v[0] && a.tile==v[1] && a.split==v[2] && a.reduction==v[3]
            && a.custom==v[5] && a.stages==v[6] && a.cluster==v[8]) return id;
        ++id;
    }
    return -1;
}

static bool mx_log() {
    static const bool log = std::getenv("DS41_PF_LT_LOG") && std::getenv("DS41_PF_LT_LOG")[0]=='1';
    return log;
}

// Profile independent of heuristic order. New shapes use the first supported
// non-split candidate. Never use a timed winner as a fallback.
static int mx_choose(const cublasLtMatmulHeuristicResult_t* hr, int nr,
                     int M, int N, int K, int groups, bool bf16) {
    static const int rank = std::getenv("SPARK_TP_RANK") ? std::atoi(std::getenv("SPARK_TP_RANK")) : 0;
    static const bool target = []{
        cudaDeviceProp prop{}; int device=0;
        return cublasLtGetVersion()==131100 && cudaGetDevice(&device)==cudaSuccess &&
               cudaGetDeviceProperties(&prop,device)==cudaSuccess && prop.major==12 && prop.minor==1;
    }();
    const int desired = target && (bf16 || groups)
        ? ds41_profile::plan_id(rank,mx_bucket(M),N,K,groups) : -1;
    int selected = -1;
    for (int i=0;i<nr;i++) {
        if (hr[i].state!=CUBLAS_STATUS_SUCCESS || hr[i].workspaceSize > (32u<<20)) continue;
        if (desired>=0 && config_id(hr[i].algo)==desired) { selected=i; break; }
        uint32_t split=0; size_t len=0;
        if (selected<0 && cublasLtMatmulAlgoConfigGetAttribute(&hr[i].algo,CUBLASLT_ALGO_CONFIG_SPLITK_NUM,
                &split,sizeof(split),&len)==CUBLAS_STATUS_SUCCESS && split<=1) selected=i;
    }
    if (mx_log()) fprintf(stderr,"[mx-fixed] M=%d N=%d K=%d G=%d bf16=%d ref=%d selected=%d config=%d\n",
        M,N,K,groups,(int)bf16,desired,selected,selected<0?-1:config_id(hr[selected].algo));
    return selected;
}

struct MxCacheRec {
    uint32_t magic;
    int32_t kind, bucket, N, K, G, bf16out;
    int32_t use_lt;
    size_t ws_bytes;
    cublasLtMatmulAlgo_t algo;
};
static constexpr uint32_t MX_CACHE_MAGIC = 0x4D584C54u; // "MXLT"
static bool g_mx_cache_loaded = false;
static const char* mx_cache_path() {
    const char* p = std::getenv("DS41_PF_LT_CACHE");
    if (p && *p) return p;
    static std::string def = []() {
        return std::string("/tmp/ds41_lt_mx_v1_") + std::to_string(cublasLtGetVersion()) + ".bin";
    }();
    return def.c_str();
}
static void mx_cache_load_locked() {
    if (mx_stable()) return;
    if (g_mx_cache_loaded) return;
    g_mx_cache_loaded = true;
    std::ifstream ifs(mx_cache_path(), std::ios::binary);
    if (!ifs) return;
    MxCacheRec rec{};
    while (ifs.read(reinterpret_cast<char*>(&rec), sizeof(rec))) {
        if (rec.magic != MX_CACHE_MAGIC) break;
        MxWarmBucket wb{};
        wb.valid = true;
        wb.use_lt = rec.use_lt != 0;
        wb.ws_bytes = rec.ws_bytes;
        wb.algo = rec.algo;
        if (rec.kind == 0) g_mx_warm[std::make_tuple(rec.bucket, rec.N, rec.K, rec.bf16out)] = wb;
        else if (rec.kind == 1) g_gq8_warm[std::make_tuple(rec.bucket, rec.N, rec.K, rec.G)] = wb;
    }
}
static void mx_cache_append_locked(int kind, int bucket, int N, int K, int G, int bf16out, const MxWarmBucket& wb) {
    if (mx_stable()) return;
    MxCacheRec rec{};
    rec.magic = MX_CACHE_MAGIC;
    rec.kind = kind; rec.bucket = bucket; rec.N = N; rec.K = K; rec.G = G; rec.bf16out = bf16out;
    rec.use_lt = wb.use_lt ? 1 : 0; rec.ws_bytes = wb.ws_bytes; rec.algo = wb.algo;
    std::ofstream ofs(mx_cache_path(), std::ios::binary | std::ios::app);
    if (ofs) ofs.write(reinterpret_cast<const char*>(&rec), sizeof(rec));
}

static MxStreamBuf* mx_buf_for(cudaStream_t st, size_t need_sa, size_t need_sb, size_t need_sd, size_t need_ws) {
    auto& b = g_mx_bufs[st];
    return b.ensure(need_sa, need_sb, need_sd, need_ws) ? &b : nullptr;
}

static bool init_mx_desc(MxPlan* p, int M, int N, int K, int bf16out, void* dSB, void* dSA) {
    if (cublasLtMatmulDescCreate(&p->op, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return false;
    cublasOperation_t opA = CUBLAS_OP_T, opB = CUBLAS_OP_N;
    cublasLtMatmulMatrixScale_t sm = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
    cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA));
    cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB));
    cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm, sizeof(sm));
    cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm, sizeof(sm));
    cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dSB, sizeof(dSB));
    cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dSA, sizeof(dSA));
    if (cublasLtMatrixLayoutCreate(&p->lA, CUDA_R_8F_E4M3, K, N, K) != CUBLAS_STATUS_SUCCESS) return false;
    if (cublasLtMatrixLayoutCreate(&p->lB, CUDA_R_8F_E4M3, K, M, K) != CUBLAS_STATUS_SUCCESS) return false;
    if (cublasLtMatrixLayoutCreate(&p->lC, bf16out ? CUDA_R_16BF : CUDA_R_32F, N, M, N) != CUBLAS_STATUS_SUCCESS) return false;
    return true;
}

static bool init_gq8_desc(MxPlan* p, int M, int N, int K, int G, int ld_out, void* dSB, void* dSA, void* dSD) {
    if (cublasLtMatmulDescCreate(&p->op, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return false;
    cublasOperation_t opA = CUBLAS_OP_T, opB = CUBLAS_OP_N;
    cublasLtMatmulMatrixScale_t sm = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
    cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA));
    cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB));
    cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm, sizeof(sm));
    cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm, sizeof(sm));
    cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_D_OUT_SCALE_MODE, &sm, sizeof(sm));
    cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dSB, sizeof(dSB));
    cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dSA, sizeof(dSA));
    cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_D_OUT_SCALE_POINTER, &dSD, sizeof(dSD));
    if (cublasLtMatrixLayoutCreate(&p->lA, CUDA_R_8F_E4M3, K, N, K) != CUBLAS_STATUS_SUCCESS) return false;
    if (cublasLtMatrixLayoutCreate(&p->lB, CUDA_R_8F_E4M3, K, M, G * K) != CUBLAS_STATUS_SUCCESS) return false;
    if (cublasLtMatrixLayoutCreate(&p->lC, CUDA_R_16BF, N, M, ld_out) != CUBLAS_STATUS_SUCCESS) return false;
    if (cublasLtMatrixLayoutCreate(&p->lD, CUDA_R_8F_E4M3, N, M, ld_out) != CUBLAS_STATUS_SUCCESS) return false;
    int32_t bc = G;
    int64_t stA = (int64_t)N * K, stB = K, stC = N;
    cublasLtMatrixLayoutSetAttribute(p->lA, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc));
    cublasLtMatrixLayoutSetAttribute(p->lB, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc));
    cublasLtMatrixLayoutSetAttribute(p->lC, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc));
    cublasLtMatrixLayoutSetAttribute(p->lD, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc));
    cublasLtMatrixLayoutSetAttribute(p->lA, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stA, sizeof(stA));
    cublasLtMatrixLayoutSetAttribute(p->lB, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stB, sizeof(stB));
    cublasLtMatrixLayoutSetAttribute(p->lC, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stC, sizeof(stC));
    cublasLtMatrixLayoutSetAttribute(p->lD, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stC, sizeof(stC));
    return true;
}

static bool tune_mx_plan(MxPlan* p, MxStreamBuf* buf, const void* aq, const void* as_, const void* w, const void* ws, void* y,
                         int M, int N, int K, int bf16out, cudaStream_t st, bool warm=false) {
    auto& r = runtime();
    const int k_blk = K >> 5;
    const size_t tune_ws = mx_stable() ? (32ULL<<20) : buf->ws_cap;
    cublasLtMatmulPreference_t pref = nullptr;
    cublasLtMatmulPreferenceCreate(&pref);
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &tune_ws, sizeof(tune_ws));
    cublasLtMatmulHeuristicResult_t hr[6];
    int nres = 0;
    const auto hrc = cublasLtMatmulAlgoGetHeuristic(r.handle, p->op, p->lA, p->lB, p->lC, p->lC, pref, 6, hr, &nres);
    cublasLtMatmulPreferenceDestroy(pref);
    if (hrc != CUBLAS_STATUS_SUCCESS || nres == 0) return false;

    if (mx_stable()) {
        const int i = mx_choose(hr,nres,M,N,K,0, bf16out);
        if (i<0 || hr[i].workspaceSize>buf->ws_cap) return false;
        if (!warm) {
            p->algo=hr[i].algo;
            p->ws_bytes=hr[i].workspaceSize;
            p->use_lt=true;
            return true;
        }
        // Load the selected kernel before any request starts.
        const float alpha=1.f, beta=0.f;
        if (ds41_swizzle_sf_u32(as_,buf->sa,M,k_blk,1,st)!=0 ||
            ds41_swizzle_sf_u32(ws,buf->sb,N,k_blk,32,st)!=0) return false;
        if (cublasLtMatmul(r.handle,p->op,&alpha,w,p->lA,aq,p->lB,&beta,
                           y, p->lC, y, p->lC,&hr[i].algo,buf->ws,buf->ws_cap,st)!=CUBLAS_STATUS_SUCCESS) return false;
        p->algo=hr[i].algo;
        p->ws_bytes=hr[i].workspaceSize;
        p->use_lt=true;
        return true;
    }
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    const float alpha = 1.f, beta = 0.f;

    ds41_fp8_gemm_mx_native(aq, as_, w, ws, y, M, N, K, bf16out, st);
    cudaEventRecord(e0, st);
    ds41_fp8_gemm_mx_native(aq, as_, w, ws, y, M, N, K, bf16out, st);
    ds41_fp8_gemm_mx_native(aq, as_, w, ws, y, M, N, K, bf16out, st);
    cudaEventRecord(e1, st);
    cudaEventSynchronize(e1);
    float nat_ms = 0.f; cudaEventElapsedTime(&nat_ms, e0, e1);
    const double nat_us = nat_ms * 500.0;

    void* dSB = buf->sb;
    void* dSA = buf->sa;
    cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dSB, sizeof(dSB));
    cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dSA, sizeof(dSA));
    ds41_swizzle_sf_u32(as_, dSA, M, k_blk, 1, st);
    ds41_swizzle_sf_u32(ws, dSB, N, k_blk, 32, st);
    cudaEventRecord(e0, st);
    ds41_swizzle_sf_u32(as_, dSA, M, k_blk, 1, st);
    ds41_swizzle_sf_u32(ws, dSB, N, k_blk, 32, st);
    cudaEventRecord(e1, st);
    cudaEventSynchronize(e1);
    float sw_ms = 0.f; cudaEventElapsedTime(&sw_ms, e0, e1);
    const double sw_us = sw_ms * 1000.0;

    double best_us = 1e18;
    int best_i = -1;
    for (int i = 0; i < nres; ++i) {
        if (hr[i].workspaceSize > buf->ws_cap) continue;
        if (cublasLtMatmul(r.handle, p->op, &alpha, w, p->lA, aq, p->lB, &beta, y, p->lC, y, p->lC,
                           &hr[i].algo, buf->ws, buf->ws_cap, st) != CUBLAS_STATUS_SUCCESS) continue;
        cudaEventRecord(e0, st);
        cublasLtMatmul(r.handle, p->op, &alpha, w, p->lA, aq, p->lB, &beta, y, p->lC, y, p->lC,
                       &hr[i].algo, buf->ws, buf->ws_cap, st);
        cublasLtMatmul(r.handle, p->op, &alpha, w, p->lA, aq, p->lB, &beta, y, p->lC, y, p->lC,
                       &hr[i].algo, buf->ws, buf->ws_cap, st);
        cudaEventRecord(e1, st);
        cudaEventSynchronize(e1);
        float ms = 0.f; cudaEventElapsedTime(&ms, e0, e1);
        const double us = ms * 500.0;
        if (us < best_us) { best_us = us; best_i = i; }
    }
    cudaEventDestroy(e0); cudaEventDestroy(e1);

    if (best_i >= 0 && (best_us + sw_us) < nat_us * 0.98) {
        p->use_lt = true;
        p->algo = hr[best_i].algo;
        p->ws_bytes = hr[best_i].workspaceSize;
    }
    static const bool log_tune = std::getenv("DS41_PF_LT_LOG") && std::getenv("DS41_PF_LT_LOG")[0] == '1';
    if (log_tune) {
        fprintf(stderr, "[ds41-lt-mx] M=%d N=%d K=%d %s: native=%.1f us, lt[%d]=%.1f+%.1f=%.1f us -> %s\n",
                M, N, K, bf16out ? "bf16" : "f32", nat_us, best_i, best_us, sw_us, best_us + sw_us,
                p->use_lt ? "LT" : "NATIVE");
    }
    return p->use_lt;
}

static bool tune_gq8_plan(MxPlan* p, MxStreamBuf* buf, const void* aq, const void* as_, const void* w, const void* ws,
                          void* yq, void* ysc, int M, int N, int K, int G, int ld_out, cudaStream_t st, bool warm=false) {
    auto& r = runtime();
    const int k_blk = K >> 5, n_blk = N >> 5;
    const size_t tune_ws = mx_stable() ? (32ULL<<20) : buf->ws_cap;
    cublasLtMatmulPreference_t pref = nullptr;
    cublasLtMatmulPreferenceCreate(&pref);
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &tune_ws, sizeof(tune_ws));
    cublasLtMatmulHeuristicResult_t hr[6];
    int nres = 0;
    const auto hrc = cublasLtMatmulAlgoGetHeuristic(r.handle, p->op, p->lA, p->lB, p->lC, p->lD, pref, 6, hr, &nres);
    cublasLtMatmulPreferenceDestroy(pref);
    if (hrc != CUBLAS_STATUS_SUCCESS || nres == 0) return false;

    if (mx_stable()) {
        const int i = mx_choose(hr,nres,M,N,K,G, false);
        if (i<0 || hr[i].workspaceSize>buf->ws_cap) return false;
        if (!warm) {
            p->algo=hr[i].algo;
            p->ws_bytes=hr[i].workspaceSize;
            p->use_lt=true;
            return true;
        }
        // Load the selected kernel before any request starts.
        const float alpha=1.f, beta=0.f;
        if (ds41_swizzle_sf_strided_u32(as_,buf->sa,M,k_blk,G*k_blk,G,st)!=0 ||
            ds41_swizzle_sf_w_grouped_u32(ws,buf->sb,N,k_blk,G,st)!=0) return false;
        if (cublasLtMatmul(r.handle,p->op,&alpha,w,p->lA,aq,p->lB,&beta,
                           nullptr, p->lC, yq, p->lD,&hr[i].algo,buf->ws,buf->ws_cap,st)!=CUBLAS_STATUS_SUCCESS) return false;
        p->algo=hr[i].algo;
        p->ws_bytes=hr[i].workspaceSize;
        p->use_lt=true;
        return true;
    }
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    const float alpha = 1.f, beta = 0.f;

    ds41_fp8_gemm_mx_grouped_q8_native(aq, as_, w, ws, yq, ysc, M, N, K, G, ld_out, st);
    cudaEventRecord(e0, st);
    ds41_fp8_gemm_mx_grouped_q8_native(aq, as_, w, ws, yq, ysc, M, N, K, G, ld_out, st);
    ds41_fp8_gemm_mx_grouped_q8_native(aq, as_, w, ws, yq, ysc, M, N, K, G, ld_out, st);
    cudaEventRecord(e1, st);
    cudaEventSynchronize(e1);
    float nat_ms = 0.f; cudaEventElapsedTime(&nat_ms, e0, e1);
    const double nat_us = nat_ms * 500.0;

    void *dSB = buf->sb, *dSA = buf->sa, *dSD = buf->sd;
    cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dSB, sizeof(dSB));
    cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dSA, sizeof(dSA));
    cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_D_OUT_SCALE_POINTER, &dSD, sizeof(dSD));
    ds41_swizzle_sf_strided_u32(as_, dSA, M, k_blk, G * k_blk, G, st);
    ds41_swizzle_sf_w_grouped_u32(ws, dSB, N, k_blk, G, st);
    ds41_unswizzle_sf_dout_u32(dSD, ysc, M, n_blk, ld_out >> 5, G, st);
    cudaEventRecord(e0, st);
    ds41_swizzle_sf_strided_u32(as_, dSA, M, k_blk, G * k_blk, G, st);
    ds41_swizzle_sf_w_grouped_u32(ws, dSB, N, k_blk, G, st);
    ds41_unswizzle_sf_dout_u32(dSD, ysc, M, n_blk, ld_out >> 5, G, st);
    cudaEventRecord(e1, st);
    cudaEventSynchronize(e1);
    float sw_ms = 0.f; cudaEventElapsedTime(&sw_ms, e0, e1);
    const double sw_us = sw_ms * 1000.0;

    double best_us = 1e18;
    int best_i = -1;
    for (int i = 0; i < nres; ++i) {
        if (hr[i].workspaceSize > buf->ws_cap) continue;
        if (cublasLtMatmul(r.handle, p->op, &alpha, w, p->lA, aq, p->lB, &beta, nullptr, p->lC, yq, p->lD,
                           &hr[i].algo, buf->ws, buf->ws_cap, st) != CUBLAS_STATUS_SUCCESS) continue;
        cudaEventRecord(e0, st);
        cublasLtMatmul(r.handle, p->op, &alpha, w, p->lA, aq, p->lB, &beta, nullptr, p->lC, yq, p->lD,
                       &hr[i].algo, buf->ws, buf->ws_cap, st);
        cublasLtMatmul(r.handle, p->op, &alpha, w, p->lA, aq, p->lB, &beta, nullptr, p->lC, yq, p->lD,
                       &hr[i].algo, buf->ws, buf->ws_cap, st);
        cudaEventRecord(e1, st);
        cudaEventSynchronize(e1);
        float ms = 0.f; cudaEventElapsedTime(&ms, e0, e1);
        const double us = ms * 500.0;
        if (us < best_us) { best_us = us; best_i = i; }
    }
    cudaEventDestroy(e0); cudaEventDestroy(e1);

    if (best_i >= 0 && (best_us + sw_us) < nat_us * 0.98) {
        p->use_lt = true;
        p->algo = hr[best_i].algo;
        p->ws_bytes = hr[best_i].workspaceSize;
    }
    static const bool log_tune = std::getenv("DS41_PF_LT_LOG") && std::getenv("DS41_PF_LT_LOG")[0] == '1';
    if (log_tune) {
        fprintf(stderr, "[ds41-lt-gq8] G=%d M=%d N=%d K=%d ld=%d: native=%.1f us, lt[%d]=%.1f+%.1f=%.1f us -> %s\n",
                G, M, N, K, ld_out, nat_us, best_i, best_us, sw_us, best_us + sw_us,
                p->use_lt ? "LT" : "NATIVE");
    }
    return p->use_lt;
}
} // namespace

// Startup pre-warming (call at Model::load with zero RDMA ops in flight):
// Uses disk cache /tmp/ds41_lt_mx_v1.bin + raw cudaMalloc/cudaFree (0 LibTorch pool retention, ~3 ms total on warm cache!)
extern "C" int rs_lt_mxfp8_warm(int N, int K, int bf16out) {
    try {
        if ((K & 127) || (N & 31)) return 1;
        std::lock_guard<std::mutex> lk(g_mx_mu);
        mx_cache_load_locked();
        const int b16 = bf16out ? 1 : 0;
        auto st = cur_stream();
        const int k_blk = K >> 5;
        bool need_tune = false;
        for (int b = 0; b < 3; ++b)
            if (!g_mx_warm.count(std::make_tuple(b, N, K, b16))) { need_tune = true; break; }

        const int maxM = need_tune ? mx_bucket_m(2) : 256;
        const size_t sa_sz = (size_t)((maxM + 127) & ~127) * (size_t)k_blk;
        const size_t sb_sz = (size_t)((N + 127) & ~127) * (size_t)k_blk;
        auto* buf = mx_buf_for(st, sa_sz, sb_sz, 0, 32ULL << 20);
        if (!buf) return 1;

        void *dA = nullptr, *dAs = nullptr, *dW = nullptr, *dWs = nullptr, *dY = nullptr;
        bool alloc_ok =
            cudaMalloc(&dA, (size_t)maxM * K) == cudaSuccess &&
            cudaMalloc(&dAs, (size_t)maxM * k_blk) == cudaSuccess &&
            cudaMalloc(&dW, (size_t)N * K) == cudaSuccess &&
            cudaMalloc(&dWs, (size_t)(N / 32) * k_blk) == cudaSuccess &&
            cudaMalloc(&dY, (size_t)maxM * N * (b16 ? 2 : 4)) == cudaSuccess;
        if (alloc_ok) {
            cudaMemsetAsync(dA, 0x38, (size_t)maxM * K, st);
            cudaMemsetAsync(dAs, 0x7f, (size_t)maxM * k_blk, st);
            cudaMemsetAsync(dW, 0x38, (size_t)N * K, st);
            cudaMemsetAsync(dWs, 0x7f, (size_t)(N / 32) * k_blk, st);
            auto& r = runtime();
            const float alpha = 1.f, beta = 0.f;
            for (int b = 0; b < 3; ++b) {
                auto key = std::make_tuple(b, N, K, b16);
                auto it = g_mx_warm.find(key);
                if (it != g_mx_warm.end()) {
                    // Cache hit: execute winning algo ONCE on M=256 to finish cuKernelSetAttribute with zero RDMA!
                    if (it->second.use_lt) {
                        auto p = std::make_unique<MxPlan>();
                        if (init_mx_desc(p.get(), 256, N, K, b16, buf->sb, buf->sa)) {
                            cublasLtMatmul(r.handle, p->op, &alpha, dW, p->lA, dA, p->lB, &beta,
                                           dY, p->lC, dY, p->lC, &it->second.algo, buf->ws, buf->ws_cap, st);
                        }
                    }
                    continue;
                }
                const int M = mx_bucket_m(b);
                auto p = std::make_unique<MxPlan>();
                MxWarmBucket wb{};
                wb.valid = true;
                if (init_mx_desc(p.get(), M, N, K, b16, buf->sb, buf->sa)) {
                    if (tune_mx_plan(p.get(), buf, dA, dAs, dW, dWs, dY, M, N, K, b16, st, true)) {
                        wb.use_lt = true;
                        wb.algo = p->algo;
                        wb.ws_bytes = p->ws_bytes;
                    }
                }
                g_mx_warm[key] = wb;
                mx_cache_append_locked(0, b, N, K, 1, b16, wb);
            }
            cudaStreamSynchronize(st);
        }
        if (dA) cudaFree(dA); if (dAs) cudaFree(dAs); if (dW) cudaFree(dW); if (dWs) cudaFree(dWs); if (dY) cudaFree(dY);
        return alloc_ok ? 0 : 1;
    } catch (...) {
        return 1;
    }
}

extern "C" int rs_lt_mxfp8_grouped_q8_warm(int G, int N, int K) {
    try {
        if (G < 1 || (K & 127) || (N & 127)) return 1;
        std::lock_guard<std::mutex> lk(g_mx_mu);
        mx_cache_load_locked();
        auto st = cur_stream();
        const int k_blk = K >> 5, n_blk = N >> 5;
        bool need_tune = false;
        for (int b = 0; b < 3; ++b)
            if (!g_gq8_warm.count(std::make_tuple(b, N, K, G))) { need_tune = true; break; }

        const int maxM = need_tune ? mx_bucket_m(2) : 256;
        const int maxMpad = (maxM + 127) & ~127, Npad = (N + 127) & ~127;
        auto* buf = mx_buf_for(st, (size_t)G * maxMpad * k_blk, (size_t)G * Npad * k_blk, (size_t)G * maxMpad * n_blk, 32ULL << 20);
        if (!buf) return 1;

        void *dA = nullptr, *dAs = nullptr, *dW = nullptr, *dWs = nullptr, *dYq = nullptr, *dYs = nullptr;
        bool alloc_ok =
            cudaMalloc(&dA, (size_t)maxM * G * K) == cudaSuccess &&
            cudaMalloc(&dAs, (size_t)maxM * G * k_blk) == cudaSuccess &&
            cudaMalloc(&dW, (size_t)G * N * K) == cudaSuccess &&
            cudaMalloc(&dWs, (size_t)G * n_blk * k_blk) == cudaSuccess &&
            cudaMalloc(&dYq, (size_t)maxM * G * N) == cudaSuccess &&
            cudaMalloc(&dYs, (size_t)maxM * G * n_blk) == cudaSuccess;
        if (alloc_ok) {
            cudaMemsetAsync(dA, 0x38, (size_t)maxM * G * K, st);
            cudaMemsetAsync(dAs, 0x7f, (size_t)maxM * G * k_blk, st);
            cudaMemsetAsync(dW, 0x38, (size_t)G * N * K, st);
            cudaMemsetAsync(dWs, 0x7f, (size_t)G * n_blk * k_blk, st);
            auto& r = runtime();
            const float alpha = 1.f, beta = 0.f;
            for (int b = 0; b < 3; ++b) {
                auto key = std::make_tuple(b, N, K, G);
                auto it = g_gq8_warm.find(key);
                if (it != g_gq8_warm.end()) {
                    if (it->second.use_lt) {
                        auto p = std::make_unique<MxPlan>();
                        if (init_gq8_desc(p.get(), 256, N, K, G, G * N, buf->sb, buf->sa, buf->sd)) {
                            cublasLtMatmul(r.handle, p->op, &alpha, dW, p->lA, dA, p->lB, &beta,
                                           nullptr, p->lC, dYq, p->lD, &it->second.algo, buf->ws, buf->ws_cap, st);
                        }
                    }
                    continue;
                }
                const int M = mx_bucket_m(b);
                auto p = std::make_unique<MxPlan>();
                MxWarmBucket wb{};
                wb.valid = true;
                if (init_gq8_desc(p.get(), M, N, K, G, G * N, buf->sb, buf->sa, buf->sd)) {
                    if (tune_gq8_plan(p.get(), buf, dA, dAs, dW, dWs, dYq, dYs, M, N, K, G, G * N, st, true)) {
                        wb.use_lt = true;
                        wb.algo = p->algo;
                        wb.ws_bytes = p->ws_bytes;
                    }
                }
                g_gq8_warm[key] = wb;
                mx_cache_append_locked(1, b, N, K, G, 1, wb);
            }
            cudaStreamSynchronize(st);
        }
        if (dA) cudaFree(dA); if (dAs) cudaFree(dAs); if (dW) cudaFree(dW); if (dWs) cudaFree(dWs); if (dYq) cudaFree(dYq); if (dYs) cudaFree(dYs);
        return alloc_ok ? 0 : 1;
    } catch (...) {
        return 1;
    }
}

// Optional single-call diagnostic. Same stream, real operands and scale layout.
// Record counts only. Never alias the live output or replace its plan.
static void mx_audit(const MxPlan& plan, const MxStreamBuf& buf,
                     const void* w, const void* aq, const void* y,
                     int M, int N, int K, int bf16, cudaStream_t st) {
    static const bool audit = std::getenv("DS41_PF_LT_AUDIT") && std::getenv("DS41_PF_LT_AUDIT")[0]=='1';
    if (!audit) return;
    const bool gate = !bf16 && M>=256 && M<=258 && K==5120 && (N==1536 || N==2304);
    const bool eg = bf16 && N==25600 && K==6144 && (M==1021 || M==1191);
    if (!gate && !eg) return;
    static std::map<std::tuple<int,int,int>,bool> checked;
    if (!checked.emplace(std::make_tuple(M,N,K),true).second) return;
    const size_t words=(size_t)M*N;
    const size_t bytes=words*(bf16?2:4);
    std::vector<uint32_t> ref((bytes+3)/4), alt((bytes+3)/4);
    cublasLtMatmulHeuristicResult_t hr[6]{};
    cublasLtMatmulPreference_t pref=nullptr;
    if(cublasLtMatmulPreferenceCreate(&pref)!=CUBLAS_STATUS_SUCCESS) return;
    cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&buf.ws_cap,sizeof(size_t));
    int nr=0;
    auto& r=runtime();
    auto rc=cublasLtMatmulAlgoGetHeuristic(r.handle,plan.op,plan.lA,plan.lB,plan.lC,plan.lC,pref,6,hr,&nr);
    cublasLtMatmulPreferenceDestroy(pref);
    void* scratch=nullptr;
    if(rc!=CUBLAS_STATUS_SUCCESS || cudaMemcpyAsync(ref.data(),y,bytes,cudaMemcpyDeviceToHost,st)!=cudaSuccess ||
       cudaStreamSynchronize(st)!=cudaSuccess || cudaMalloc(&scratch,bytes)!=cudaSuccess) return;
    const float alpha=1.f,beta=0.f;
    auto read16=[](const std::vector<uint32_t>& v,size_t j,bool b) {
        if(b) return (v[j/2]>>(16*(j%2)))&65535u;
        return (v[j]+32767u+((v[j]>>16)&1u))>>16;
    };
    for(int i=0;i<nr;i++) {
        if(hr[i].workspaceSize>buf.ws_cap || hr[i].state!=CUBLAS_STATUS_SUCCESS) continue;
        if(cublasLtMatmul(r.handle,plan.op,&alpha,w,plan.lA,aq,plan.lB,&beta,scratch,plan.lC,scratch,plan.lC,
                          &hr[i].algo,buf.ws,buf.ws_cap,st)!=CUBLAS_STATUS_SUCCESS) continue;
        if(cudaMemcpyAsync(alt.data(),scratch,bytes,cudaMemcpyDeviceToHost,st)!=cudaSuccess ||
           cudaStreamSynchronize(st)!=cudaSuccess) break;
        size_t diffs=0,rounded=0,first=words;
        for(size_t j=0;j<words;j++) {
            const bool d=read16(ref,j,bf16)!=read16(alt,j,bf16);
            if(d) { ++rounded; if(first==words) first=j; }
            diffs+=bf16?d:(ref[j]!=alt[j]);
        }
        fprintf(stderr,"[mx-audit] M=%d N=%d K=%d index=%d base=%d alt=%d diff=%zu bf16=%zu first=%zu\n",
                M,N,K,i,config_id(plan.algo),config_id(hr[i].algo),diffs,rounded,first);
    }
    cudaFree(scratch);
}
extern "C" int ds41_sf_pair(const void*,const void*,void*,void*,int,int,int,int,int,void*,cudaStream_t);
extern "C" int ds41_sf_check(const void*,const void*,void*,size_t,size_t,cudaStream_t);
namespace {
int sf_mode() {
    static const int mode=[] {
        const char* v=std::getenv("DS41_MX_SF");
        if (!v) return 0;
        if (!strcmp(v,"check2")) return -2;
        if (!strcmp(v,"2")) return 2;
        if (!strcmp(v,"check")) return -1;
        return !strcmp(v,"1") ? 1 : 0;
    }();
    return mode;
}

// Both buffers are private to this stream. No change to the matmul plan,
// workspace size, row count, or cold-path tuning.
int prepare_sf(MxStreamBuf* buf, const void* a, const void* b, int m, int n,
               int kb, int g, cudaStream_t st) {
    auto original=[&](void* sa,void* sb) {
        if (g==1) return ds41_swizzle_sf_u32(a,sa,m,kb,1,st)!=0 ||
                        ds41_swizzle_sf_u32(b,sb,n,kb,32,st)!=0;
        return ds41_swizzle_sf_strided_u32(a,sa,m,kb,kb*g,g,st)!=0 ||
               ds41_swizzle_sf_w_grouped_u32(b,sb,n,kb,g,st)!=0;
    };
    const int mode=sf_mode();
    if (!mode) return original(buf->sa,buf->sb);
    int rc=ds41_sf_pair(a,b,buf->sa,buf->sb,m,n,kb/4,g,0,nullptr,st);
    if (rc<0) return original(buf->sa,buf->sb);
    if (rc) return 1;
    if (mode<0) {
        const size_t na=size_t((m+127)&~127)*g*kb, nb=size_t((n+127)&~127)*g*kb;
        // Borrow the as yet unused Lt workspace, or a temporary buffer for large shapes.
        void* ref=buf->ws;
        const bool big=na+nb+4>buf->ws_cap;
        if (big && cudaMalloc(&ref,na+nb+4)!=cudaSuccess) std::abort();
        const int mismatch=original(ref,(char*)ref+na) ? -1 :
            ds41_sf_check(buf->sa,buf->sb,ref,na,nb,st);
        if (big) cudaFree(ref);
        if (mismatch) {
            fprintf(stderr,"[mx-sf] M=%d N=%d K=%d G=%d mismatch=%d\n",m,n,kb*32,g,mismatch);
            std::abort();
        }
    }
    static thread_local unsigned seen=0;
    const unsigned flag=g==1?1:2;
    if (!(seen&flag)) {
        seen|=flag;
        fprintf(stderr,"[mx-sf] M=%d N=%d K=%d G=%d mode=%d\n",m,n,kb*32,g,mode);
    }
    return 0;
}
}

extern "C" int rs_lt_mxfp8(const void* aq, const void* as_, const void* w, const void* ws, void* y,
                           int M, int N, int K, int bf16out, cudaStream_t st) {
    try {
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(st, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone) return 1;
        if (M < 1 || (K & 127) || (N & 31)) return 1;

        const int k_blk = K >> 5;
        const size_t sa_sz = (size_t)((M + 127) & ~127) * (size_t)k_blk;
        const size_t sb_sz = (size_t)((N + 127) & ~127) * (size_t)k_blk;
        const auto key = std::make_tuple(M, N, K, bf16out ? 1 : 0);

        MxPlan* plan = nullptr;
        MxStreamBuf* buf = nullptr;
        auto& r = runtime();
        {
            std::lock_guard<std::mutex> lk(g_mx_mu);
            auto it = g_mx_plans.find(key);
            if (it != g_mx_plans.end()) {
                plan = it->second.get();
                if (!plan->use_lt) return 1;
                buf = mx_buf_for(st, sa_sz, sb_sz, 0, std::max(plan->ws_bytes, (size_t)16 << 20));
                if (!buf) return 1;
            } else {
                // Prefer pre-warmed RDMA-safe bucket algo if available (zero cuKernelSetAttribute at runtime!)
                auto wit = g_mx_warm.find(std::make_tuple(mx_bucket(M), N, K, bf16out ? 1 : 0));
                if (wit != g_mx_warm.end() && wit->second.valid) {
                    auto p = std::make_unique<MxPlan>();
                    if (wit->second.use_lt) {
                        buf = mx_buf_for(st, sa_sz, sb_sz, 0, std::max(wit->second.ws_bytes, (size_t)16 << 20));
                        if (buf && init_mx_desc(p.get(), M, N, K, bf16out, buf->sb, buf->sa)) {
                            cublasLtMatmulHeuristicResult_t chk{};
                            if (cublasLtMatmulAlgoCheck(r.handle, p->op, p->lA, p->lB, p->lC, p->lC, &wit->second.algo, &chk) == CUBLAS_STATUS_SUCCESS &&
                                chk.state == CUBLAS_STATUS_SUCCESS && chk.workspaceSize <= buf->ws_cap) {
                                p->use_lt = true;
                                p->algo = wit->second.algo;
                                p->ws_bytes = chk.workspaceSize;
                            }
                        }
                    }
                    plan = p.get();
                    g_mx_plans.emplace(key, std::move(p));
                    if (!plan->use_lt) return 1;
                } else {
                    if (mx_log()) fprintf(stderr,"[mx-live] M=%d N=%d K=%d bf16=%d\n",M,N,K,bf16out);
                    buf = mx_buf_for(st, sa_sz, sb_sz, 0, 32ULL << 20);
                    if (!buf) return 1;
                    auto p = std::make_unique<MxPlan>();
                    if (init_mx_desc(p.get(), M, N, K, bf16out, buf->sb, buf->sa)) {
                        tune_mx_plan(p.get(), buf, aq, as_, w, ws, y, M, N, K, bf16out, st);
                    }
                    plan = p.get();
                    g_mx_plans.emplace(key, std::move(p));
                    if (!plan->use_lt) return 1;
                }
            }
        }

        if (prepare_sf(buf,as_,ws,M,N,k_blk,1,st)) return 1;
        void* dSB = buf->sb;
        void* dSA = buf->sa;
        const float alpha = 1.f, beta = 0.f;
        std::lock_guard<std::mutex> lk(g_mx_mu);
        cublasLtMatmulDescSetAttribute(plan->op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dSB, sizeof(dSB));
        cublasLtMatmulDescSetAttribute(plan->op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dSA, sizeof(dSA));
        const auto rc = cublasLtMatmul(r.handle, plan->op, &alpha, w, plan->lA, aq, plan->lB, &beta,
                                       y, plan->lC, y, plan->lC, &plan->algo, buf->ws, buf->ws_cap, st);
        if (rc==CUBLAS_STATUS_SUCCESS) mx_audit(*plan,*buf,w,aq,y,M,N,K,bf16out,st);
        return rc == CUBLAS_STATUS_SUCCESS ? 0 : 1;
    } catch (...) {
        return 1;
    }
}

extern "C" int rs_lt_mxfp8_grouped_q8(const void* aq, const void* as_, const void* w, const void* ws,
                                      void* yq, void* ysc, int M, int N, int K, int G, int ld_out, cudaStream_t st) {
    try {
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(st, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone) return 1;
        if (M < 1 || G < 1 || (K & 127) || (N & 127) || (ld_out & 127) || ld_out < G * N) return 1;

        const int k_blk = K >> 5, n_blk = N >> 5;
        const int Mpad = (M + 127) & ~127, Npad = (N + 127) & ~127;
        const size_t sa_sz = (size_t)G * Mpad * k_blk;
        const size_t sb_sz = (size_t)G * Npad * k_blk;
        const size_t sd_sz = (size_t)G * Mpad * n_blk;
        const auto key = std::make_tuple(M, N, K, G, ld_out);

        MxPlan* plan = nullptr;
        MxStreamBuf* buf = nullptr;
        auto& r = runtime();
        {
            std::lock_guard<std::mutex> lk(g_mx_mu);
            auto it = g_gq8_plans.find(key);
            if (it != g_gq8_plans.end()) {
                plan = it->second.get();
                if (!plan->use_lt) return 1;
                buf = mx_buf_for(st, sa_sz, sb_sz, sd_sz, std::max(plan->ws_bytes, (size_t)16 << 20));
                if (!buf) return 1;
            } else {
                auto wit = g_gq8_warm.find(std::make_tuple(mx_bucket(M), N, K, G));
                if (wit != g_gq8_warm.end() && wit->second.valid) {
                    auto p = std::make_unique<MxPlan>();
                    if (wit->second.use_lt) {
                        buf = mx_buf_for(st, sa_sz, sb_sz, sd_sz, std::max(wit->second.ws_bytes, (size_t)16 << 20));
                        if (buf && init_gq8_desc(p.get(), M, N, K, G, ld_out, buf->sb, buf->sa, buf->sd)) {
                            cublasLtMatmulHeuristicResult_t chk{};
                            if (cublasLtMatmulAlgoCheck(r.handle, p->op, p->lA, p->lB, p->lC, p->lD, &wit->second.algo, &chk) == CUBLAS_STATUS_SUCCESS &&
                                chk.state == CUBLAS_STATUS_SUCCESS && chk.workspaceSize <= buf->ws_cap) {
                                p->use_lt = true;
                                p->algo = wit->second.algo;
                                p->ws_bytes = chk.workspaceSize;
                            }
                        }
                    }
                    plan = p.get();
                    g_gq8_plans.emplace(key, std::move(p));
                    if (!plan->use_lt) return 1;
                } else {
                    if (mx_log()) fprintf(stderr,"[mx-live-gq8] M=%d N=%d K=%d G=%d\n",M,N,K,G);
                    buf = mx_buf_for(st, sa_sz, sb_sz, sd_sz, 32ULL << 20);
                    if (!buf) return 1;
                    auto p = std::make_unique<MxPlan>();
                    if (init_gq8_desc(p.get(), M, N, K, G, ld_out, buf->sb, buf->sa, buf->sd)) {
                        tune_gq8_plan(p.get(), buf, aq, as_, w, ws, yq, ysc, M, N, K, G, ld_out, st);
                    }
                    plan = p.get();
                    g_gq8_plans.emplace(key, std::move(p));
                    if (!plan->use_lt) return 1;
                }
            }
        }

        if (prepare_sf(buf,as_,ws,M,N,k_blk,G,st)) return 1;
        void *dSB = buf->sb, *dSA = buf->sa, *dSD = buf->sd;
        const float alpha = 1.f, beta = 0.f;
        cublasStatus_t rc;
        {
            std::lock_guard<std::mutex> lk(g_mx_mu);
            cublasLtMatmulDescSetAttribute(plan->op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dSB, sizeof(dSB));
            cublasLtMatmulDescSetAttribute(plan->op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dSA, sizeof(dSA));
            cublasLtMatmulDescSetAttribute(plan->op, CUBLASLT_MATMUL_DESC_D_OUT_SCALE_POINTER, &dSD, sizeof(dSD));
            rc = cublasLtMatmul(r.handle, plan->op, &alpha, w, plan->lA, aq, plan->lB, &beta,
                                nullptr, plan->lC, yq, plan->lD, &plan->algo, buf->ws, buf->ws_cap, st);
        }
        if (rc != CUBLAS_STATUS_SUCCESS) return 1;
        return ds41_unswizzle_sf_dout_u32(buf->sd, ysc, M, n_blk, ld_out >> 5, G, st) == 0 ? 0 : 1;
    } catch (...) {
        return 1;
    }
}

// Join the two existing, warmed projections without materializing the
// intermediate row-major scale tensor. Use their exact descriptors, plan
// IDs and workspace policy. Never tune on pre-swizzled input.
extern "C" int rs_lt_toa_pair(const void* x,const void* xs,const void* wa,const void* sa,
                              const void* wb,const void* sb,void* yq,void* out,
                              int rows,int m,cudaStream_t st) {
    try {
        const int mode=sf_mode();
        if ((mode!=2 && mode!=-2) || rows<=64 || m<rows || m>131072 || m-rows>2 ||
            !x || !xs || !wa || !sa || !wb || !sb || !yq || !out ||
            (uintptr_t(yq)&15u)) return 1;
        cudaStreamCaptureStatus cs=cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(st,&cs)!=cudaSuccess || cs!=cudaStreamCaptureStatusNone) return 1;
        auto& r=runtime();
        std::lock_guard<std::mutex> lk(g_mx_mu);
        auto ia=g_gq8_plans.find(std::make_tuple(rows,1024,4096,8,8192));
        auto ib=g_mx_plans.find(std::make_tuple(m,5120,8192,1));
        if (ia==g_gq8_plans.end() || ib==g_mx_plans.end() ||
            !ia->second->use_lt || !ib->second->use_lt) return 1;
        const auto& a=*ia->second;
        const auto& b=*ib->second;
        const size_t ra=(rows+127)&~127, rb=(m+127)&~127;
        auto* buf=mx_buf_for(st,std::max(ra*1024,rb*256),5120*256,ra*256,
            std::max({a.ws_bytes,b.ws_bytes,size_t(16)<<20}));
        if (!buf) return 1;
        // Keep the stream buffer reserved until both consumers are enqueued.
        // The first Lt epilogue writes sd. The second consumes the relayed
        // sa and sb, and yq has the same two or fewer padded rows as before.
        if (prepare_sf(buf,xs,sa,rows,1024,128,8,st)) return 1;
        const float alpha=1.f,beta=0.f;
        auto bind_scales=[&](const MxPlan& p) {
            return cublasLtMatmulDescSetAttribute(p.op,CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                                                  &buf->sb,sizeof(buf->sb))==CUBLAS_STATUS_SUCCESS &&
                   cublasLtMatmulDescSetAttribute(p.op,CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                                                  &buf->sa,sizeof(buf->sa))==CUBLAS_STATUS_SUCCESS;
        };
        if (!bind_scales(a) ||
            cublasLtMatmulDescSetAttribute(a.op,CUBLASLT_MATMUL_DESC_D_OUT_SCALE_POINTER,
                                            &buf->sd,sizeof(buf->sd))!=CUBLAS_STATUS_SUCCESS ||
            cublasLtMatmul(r.handle,a.op,&alpha,wa,a.lA,x,a.lB,&beta,nullptr,a.lC,
                           yq,a.lD,&a.algo,buf->ws,buf->ws_cap,st)!=CUBLAS_STATUS_SUCCESS) return 1;
        if (ds41_sf_pair(buf->sd,sb,buf->sa,buf->sb,m,5120,64,1,rows,yq,st)!=0) return 1;
        if (!bind_scales(b) ||
            cublasLtMatmul(r.handle,b.op,&alpha,wb,b.lA,yq,b.lB,&beta,out,b.lC,
                           out,b.lC,&b.algo,buf->ws,buf->ws_cap,st)!=CUBLAS_STATUS_SUCCESS) return 1;
        mx_audit(b,*buf,wb,yq,out,m,5120,8192,1,st);
        static thread_local bool seen=false;
        if (!seen) {
            seen=true;
            fprintf(stderr,"[mx-sf] relay rows=%d M=%d mode=%d\n",rows,m,mode);
        }
        return 0;
    } catch (...) {
        return 1;
    }
}

// Only accept the exact unsplit projection already tested at all three
// local row counts. Unknown and native plans retain the dense path.
extern "C" int rs_lt_first_query(int m) {
    std::lock_guard<std::mutex> lk(g_mx_mu);
    auto it = g_mx_plans.find(std::make_tuple(m, 32768, 1280, 1));
    return it != g_mx_plans.end() && it->second->use_lt && config_id(it->second->algo) == 9;
}
