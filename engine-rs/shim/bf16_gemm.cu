// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Many-row GEMM with BF16 weights and FP32 activations (prefill), the companion of bf16_gemv.cu (decode rows):
// y[m, n] = sum_k x[m, k] * W[n, k], W row-major [N, K] bf16 as stored (no derived copy of the weights), x fp32 [M, K]
// (row stride ldx), y fp32 [M, N] (row stride ldy). Model-independent (first user: Qwen4's dense projections and HC / router /
// GDN a,b / PLE key,value on prompt rows).
//
// Numerics: x is split into `terms` bf16 planes (split kernel, one pass over x):
//   1: hi = bf16(x)                                   (x rounded to bf16: 2^-9 relative, lossy)
//   2: hi + lo, lo = bf16(x - hi)                     (16 mantissa bits: 2^-17 relative)
//   3: hi + mid + lo                                  (24 bits: x itself for any normal fp32 value, as bf16_gemv)
// and the products run on BF16 tensor cores with FP32 accumulation and FP32 output (gemm_kernel: all terms of a k chunk
// from one staged weight tile, each 32-wide chunk summed from zero and promoted with fp32 adds). The weights are exact in every
// case; the error of terms = 3 is the FP32 summation order only.
// M5b: gemm2_kernel (tile shape / stages as template parameters, grouped raster; the default for T <= 2, QWEN_BF16_TC2) and
// spark_bf16_gemm_hcmix (Qwen4 HC up GEMM fused with the mix): both with gemm_kernel's per-output MMA sequence (bitwise).
// QWEN_BF16_GEMM=lt (read once): cuBLASLt instead, one GEMM per term into the same output (smallest term first, beta 0 then 1;
// its tensor cores accumulate long k chains with truncation: 2..5e-6 relative even for exact operands). Plans are cached per
// (M, N, K, ldy); the workspace is a process-lifetime allocation (prefill only: not captured into graphs).
#include <cuda_bf16.h>
#include <cublasLt.h>
#include <cstdint>
#include <cstdio>
#include <map>
#include <tuple>
#include <mutex>
#include <cstdlib>

namespace sbf16g {

// grid (ceil(M * K / 4 / 256)), 256 threads: 4 elements per thread (K % 4 == 0)
template <int T>
__global__ void split_kernel(const float* __restrict__ x, int64_t ldx, int M, int K, __nv_bfloat16* __restrict__ out)
{
    const int64_t i = ((int64_t) blockIdx.x * blockDim.x + threadIdx.x) * 4;
    const int64_t plane = (int64_t) M * K;
    if (i >= plane) return;
    const int64_t m = i / K, k = i % K;
    const float4 v = *(const float4*) (x + m * ldx + k);
    const float a[4] = {v.x, v.y, v.z, v.w};
    __align__(8) __nv_bfloat16 h[T][4];
    #pragma unroll
    for (int j = 0; j < 4; ++j)
    {
        float r = a[j];
        #pragma unroll
        for (int t = 0; t < T; ++t)
        {
            h[t][j] = __float2bfloat16_rn(r);
            r = r - __bfloat162float(h[t][j]);
        }
    }
    #pragma unroll
    for (int t = 0; t < T; ++t) *(uint2*) (out + t * plane + i) = *(const uint2*) h[t];
}

// ---- the engine's tensor-core GEMM on the planes (default; QWEN_BF16_GEMM=lt: cuBLASLt) ----
// Block tile 128 rows (x) x 128 outputs (W rows), k chunks of 32 through a GST-stage cp.async pipeline (XOR-swizzled 16-byte
// units: ldmatrix rows in distinct banks); 8 warps = 2 (rows) x 4 (outputs), warp tile 64 x 32 (4 x 4 m16n8 tiles).
// Each 32-wide k chunk is summed by the tensor cores from zero (the terms smallest first, as bf16_gemv) and added to the fp32
// accumulators with IEEE adds: the MMA's internal accumulation of a long k chain truncates (cuBLASLt on these shapes:
// 2..5e-6 relative with exact operands; per-chunk promotion: fp32 level).
constexpr int TBM = 128, TBN = 128, TBK = 32;
__device__ __forceinline__ void mma_bf16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1)
{
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldsm4(uint32_t* a, const void* p)
{
    const unsigned s = (unsigned) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(s));
}
__device__ __forceinline__ void cpa16z(void* s, const void* g, bool v)
{
    const unsigned a = (unsigned) __cvta_generic_to_shared(s);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(a), "l"(g), "r"(v ? 16 : 0));
}
// byte offset of 16-byte unit c (0..3) of tile row r (64 bytes a row)
__device__ __forceinline__ int swz(int r, int c) { return r * 64 + ((c ^ ((r >> 1) & 3)) << 4); }

template <int T, int TST, int MINB>
__global__ __launch_bounds__(256, MINB) void gemm_kernel(const __nv_bfloat16* __restrict__ planes, int M, int K, const __nv_bfloat16* __restrict__ W,
                                                   int N, float* __restrict__ y, int64_t ldy)
{
    constexpr int AB = TBM * TBK * 2, BB = TBN * TBK * 2, SB = T * AB + BB;
    extern __shared__ __align__(16) uint8_t sm[];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int wm = warp & 1, wn = warp >> 1;
    const int n0 = blockIdx.x * TBN, m0 = blockIdx.y * TBM;
    const int64_t plane = (int64_t) M * K;
    const int nk = K / TBK;
    auto load = [&](int stg, int kc) {
        uint8_t* s = sm + stg * SB;
        const int k = kc * TBK;
        #pragma unroll
        for (int j = 0; j < 2 * T; ++j)
        {
            const int i = tid + j * 256, tt = i >> 9, r = (i >> 2) & 127, c = i & 3;
            const bool v = m0 + r < M;
            cpa16z(s + tt * AB + swz(r, c), v ? planes + tt * plane + (int64_t) (m0 + r) * K + k + c * 8 : planes, v);
        }
        #pragma unroll
        for (int j = 0; j < 2; ++j)
        {
            const int i = tid + j * 256, r = i >> 2, c = i & 3;
            const bool v = n0 + r < N;
            cpa16z(s + T * AB + swz(r, c), v ? W + (int64_t) (n0 + r) * K + k + c * 8 : W, v);
        }
    };
    float acc[4][4][4];
    #pragma unroll
    for (int a = 0; a < 4; ++a)
        #pragma unroll
        for (int b = 0; b < 4; ++b) acc[a][b][0] = acc[a][b][1] = acc[a][b][2] = acc[a][b][3] = 0.f;
    #pragma unroll
    for (int s = 0; s < TST - 1; ++s)
    {
        if (s < nk) load(s, s);
        asm volatile("cp.async.commit_group;\n" ::);
    }
    for (int kc = 0; kc < nk; ++kc)
    {
        asm volatile("cp.async.wait_group %0;\n" :: "n"(TST - 2));
        __syncthreads();
        if (kc + TST - 1 < nk) load((kc + TST - 1) % TST, kc + TST - 1);
        asm volatile("cp.async.commit_group;\n" ::);
        const uint8_t* s = sm + (kc % TST) * SB;
        // B fragments of the chunk: n tiles (2 per ldmatrix.x4) x 2 k16 halves
        uint32_t b[2][4][2];
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk)
            #pragma unroll
            for (int np = 0; np < 2; ++np)
            {
                const int r = wn * 32 + np * 16 + (lane & 7) + ((lane >> 4) << 3), c = kk * 2 + ((lane >> 3) & 1);
                uint32_t v[4];
                ldsm4(v, s + T * AB + swz(r, c));
                b[kk][2 * np][0] = v[0]; b[kk][2 * np][1] = v[1]; b[kk][2 * np + 1][0] = v[2]; b[kk][2 * np + 1][1] = v[3];
            }
        float tmp[4][4][4];
        #pragma unroll
        for (int a = 0; a < 4; ++a)
            #pragma unroll
            for (int bb = 0; bb < 4; ++bb) tmp[a][bb][0] = tmp[a][bb][1] = tmp[a][bb][2] = tmp[a][bb][3] = 0.f;
        #pragma unroll
        for (int tt = T - 1; tt >= 0; --tt)
            #pragma unroll
            for (int kk = 0; kk < 2; ++kk)
            {
                uint32_t a[4][4];
                #pragma unroll
                for (int mt = 0; mt < 4; ++mt)
                {
                    const int r = wm * 64 + mt * 16 + (lane & 15), c = kk * 2 + (lane >> 4);
                    ldsm4(a[mt], s + tt * AB + swz(r, c));
                }
                #pragma unroll
                for (int mt = 0; mt < 4; ++mt)
                    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt) mma_bf16(tmp[mt][nt], a[mt], b[kk][nt][0], b[kk][nt][1]);
            }
        #pragma unroll
        for (int a = 0; a < 4; ++a)
            #pragma unroll
            for (int bb = 0; bb < 4; ++bb)
                #pragma unroll
                for (int i = 0; i < 4; ++i) acc[a][bb][i] += tmp[a][bb][i];
    }
    asm volatile("cp.async.wait_group 0;\n" ::);
    #pragma unroll
    for (int mt = 0; mt < 4; ++mt)
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt)
        {
            const int r = m0 + wm * 64 + mt * 16 + g, n = n0 + wn * 32 + nt * 8 + 2 * t;
            if (n + 1 < N)
            {
                if (r < M) *(float2*) (y + (int64_t) r * ldy + n) = make_float2(acc[mt][nt][0], acc[mt][nt][1]);
                if (r + 8 < M) *(float2*) (y + (int64_t) (r + 8) * ldy + n) = make_float2(acc[mt][nt][2], acc[mt][nt][3]);
            }
            else if (n < N)
            {
                if (r < M) y[(int64_t) r * ldy + n] = acc[mt][nt][0];
                if (r + 8 < M) y[(int64_t) (r + 8) * ldy + n] = acc[mt][nt][2];
            }
        }
}
template <int T, int TST, int MINB>
static int launch_tc1(const __nv_bfloat16* planes, int M, int K, const __nv_bfloat16* W, int N, float* y, int64_t ldy, cudaStream_t st)
{
    constexpr int SMEM = TST * (T * TBM * TBK * 2 + TBN * TBK * 2);
    static bool attr = false;
    if (!attr) { cudaFuncSetAttribute(gemm_kernel<T, TST, MINB>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM); attr = true; }
    gemm_kernel<T, TST, MINB><<<dim3((N + TBN - 1) / TBN, (M + TBM - 1) / TBM), 256, SMEM, st>>>(planes, M, K, W, N, y, ldy);
    return (int) cudaGetLastError();
}
// ---- v2 (M5b): tile shape / stages as template parameters, grouped raster, per-output MMA order of gemm_kernel ----
// Every output still sees exactly gemm_kernel's arithmetic: per 32-wide k chunk tmp = 0, MMAs over the terms (smallest first)
// x the two k16 halves, then acc += tmp (fp32), chunks in k order; only the schedule changes (bitwise equal: test_kern_m5b.py).
// - block tile BM (x rows) x BN (W rows), warps WM x WN (warp tile BM/WM x BN/WN); the chunk's MMAs run one m16 row tile at a
//   time (tmp for one row tile only: a 64 x 64 warp tile fits in registers next to its fp32 accumulators);
// - grouped raster: consecutive blocks walk the N tiles of a group of GM row tiles (W tiles are reused from L2 by the GM row
//   tiles instead of streaming all of W once per row tile; gemm_kernel: grid x = N tiles, so a 32 MB W came from DRAM once
//   per 128 rows).
// - MIX (HC up GEMM fused with the mix, M5b): the block's BN W rows are BN / 4 columns j0.. of each of the 4 streams
//   (W row s * D + j, D = N / 4) and the epilogue, instead of storing g [M, N], forms qhc::mix2x_kernel's
//   mixed[r][j] = ((v0 + v1) + (v2 + v3)) * 0.25, v_s = n_s / (1 + exp(-g_s)), n_s = X[r][s][j] * sc[4 r + s] * w1[s D + j]
//   from the g tile in shared memory (same expressions: bitwise the unfused GEMM + mix2x; g never reaches memory).
struct Mix { const float* X; const float* sc; const float* w1; };
template <int T, int BM, int BN, int WM_, int WN_, int ST, int MINB, int GM, bool MIX = false>
__global__ __launch_bounds__(32 * WM_ * WN_, MINB) void gemm2_kernel(const __nv_bfloat16* __restrict__ planes, int M, int K,
                                                                   const __nv_bfloat16* __restrict__ W, int N, float* __restrict__ y, int64_t ldy,
                                                                   Mix mx)
{
    constexpr int NTH = 32 * WM_ * WN_;
    constexpr int AB = BM * TBK * 2, BB = BN * TBK * 2, SB = T * AB + BB;
    constexpr int WTM = BM / WM_, WTN = BN / WN_, MT = WTM / 16, NT = WTN / 8;
    constexpr int AU = T * BM * 4, BU = BN * 4;   // 16-byte units per stage
    static_assert(NT % 2 == 0 && AU % NTH == 0 && BU % NTH == 0, "tile config");
    extern __shared__ __align__(16) uint8_t sm[];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int wm = warp % WM_, wn = warp / WM_;
    constexpr int BJ = BN / 4;   // MIX: columns per stream
    const int D = N / 4;
    const int nbm = (M + BM - 1) / BM, nbn = MIX ? D / BJ : (N + BN - 1) / BN;
    const int per = GM * nbn, grp = blockIdx.x / per, first = grp * GM, gsz = min(nbm - first, GM), inb = blockIdx.x % per;
    const int m0 = (first + inb % gsz) * BM, n0 = (inb / gsz) * (MIX ? BJ : BN);
    const int64_t plane = (int64_t) M * K;
    const int nk = K / TBK;
    auto load = [&](int stg, int kc) {
        uint8_t* s = sm + stg * SB;
        const int k = kc * TBK;
        #pragma unroll
        for (int j = 0; j < AU / NTH; ++j)
        {
            const int i = tid + j * NTH, tt = i / (BM * 4), r = (i >> 2) % BM, c = i & 3;
            const bool v = m0 + r < M;
            cpa16z(s + tt * AB + swz(r, c), v ? planes + tt * plane + (int64_t) (m0 + r) * K + k + c * 8 : planes, v);
        }
        #pragma unroll
        for (int j = 0; j < BU / NTH; ++j)
        {
            const int i = tid + j * NTH, r = i >> 2, c = i & 3;
            const int wr = MIX ? (r / BJ) * D + n0 + r % BJ : n0 + r;
            const bool v = MIX || wr < N;
            cpa16z(s + T * AB + swz(r, c), v ? W + (int64_t) wr * K + k + c * 8 : W, v);
        }
    };
    float acc[MT][NT][4];
    #pragma unroll
    for (int a = 0; a < MT; ++a)
        #pragma unroll
        for (int b = 0; b < NT; ++b) acc[a][b][0] = acc[a][b][1] = acc[a][b][2] = acc[a][b][3] = 0.f;
    #pragma unroll
    for (int s = 0; s < ST - 1; ++s)
    {
        if (s < nk) load(s, s);
        asm volatile("cp.async.commit_group;\n" ::);
    }
    for (int kc = 0; kc < nk; ++kc)
    {
        asm volatile("cp.async.wait_group %0;\n" :: "n"(ST - 2));
        __syncthreads();
        if (kc + ST - 1 < nk) load((kc + ST - 1) % ST, kc + ST - 1);
        asm volatile("cp.async.commit_group;\n" ::);
        const uint8_t* s = sm + (kc % ST) * SB;
        uint32_t b[2][NT][2];
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk)
            #pragma unroll
            for (int np = 0; np < NT / 2; ++np)
            {
                const int r = wn * WTN + np * 16 + (lane & 7) + ((lane >> 4) << 3), c = kk * 2 + ((lane >> 3) & 1);
                uint32_t v[4];
                ldsm4(v, s + T * AB + swz(r, c));
                b[kk][2 * np][0] = v[0]; b[kk][2 * np][1] = v[1]; b[kk][2 * np + 1][0] = v[2]; b[kk][2 * np + 1][1] = v[3];
            }
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt)
        {
            uint32_t a[T][2][4];
            #pragma unroll
            for (int tt = 0; tt < T; ++tt)
                #pragma unroll
                for (int kk = 0; kk < 2; ++kk)
                    ldsm4(a[tt][kk], s + tt * AB + swz(wm * WTM + mt * 16 + (lane & 15), kk * 2 + (lane >> 4)));
            float tmp[NT][4];
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) tmp[nt][0] = tmp[nt][1] = tmp[nt][2] = tmp[nt][3] = 0.f;
            #pragma unroll
            for (int tt = T - 1; tt >= 0; --tt)
                #pragma unroll
                for (int kk = 0; kk < 2; ++kk)
                    #pragma unroll
                    for (int nt = 0; nt < NT; ++nt) mma_bf16(tmp[nt], a[tt][kk], b[kk][nt][0], b[kk][nt][1]);
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt)
                #pragma unroll
                for (int i = 0; i < 4; ++i) acc[mt][nt][i] += tmp[nt][i];
        }
    }
    asm volatile("cp.async.wait_group 0;\n" ::);
    if constexpr (MIX)
    {
        constexpr int LG = BN + 4;   // g tile row stride (floats)
        static_assert(BM * LG * 4 <= ST * SB, "g tile in the stage buffers");
        float* sg = (float*) sm;
        __syncthreads();
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt)
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt)
            {
                const int r = wm * WTM + mt * 16 + g, c = wn * WTN + nt * 8 + 2 * t;
                sg[r * LG + c] = acc[mt][nt][0]; sg[r * LG + c + 1] = acc[mt][nt][1];
                sg[(r + 8) * LG + c] = acc[mt][nt][2]; sg[(r + 8) * LG + c + 1] = acc[mt][nt][3];
            }
        __syncthreads();
        for (int i = tid; i < BM * BJ; i += NTH)
        {
            const int r = i / BJ, jj = i % BJ, row = m0 + r, j = n0 + jj;
            if (row >= M) break;
            const float* xr = mx.X + (int64_t) row * N;
            float v[4];
            #pragma unroll
            for (int s = 0; s < 4; ++s)
            {
                const float n = xr[s * D + j] * mx.sc[row * 4 + s] * mx.w1[s * D + j];
                v[s] = n / (1.0f + __expf(-sg[r * LG + s * BJ + jj]));
            }
            y[(int64_t) row * ldy + j] = ((v[0] + v[1]) + (v[2] + v[3])) * 0.25f;
        }
    }
    else
    {
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt)
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt)
            {
                const int r = m0 + wm * WTM + mt * 16 + g, n = n0 + wn * WTN + nt * 8 + 2 * t;
                if (n + 1 < N)
                {
                    if (r < M) *(float2*) (y + (int64_t) r * ldy + n) = make_float2(acc[mt][nt][0], acc[mt][nt][1]);
                    if (r + 8 < M) *(float2*) (y + (int64_t) (r + 8) * ldy + n) = make_float2(acc[mt][nt][2], acc[mt][nt][3]);
                }
                else if (n < N)
                {
                    if (r < M) y[(int64_t) r * ldy + n] = acc[mt][nt][0];
                    if (r + 8 < M) y[(int64_t) (r + 8) * ldy + n] = acc[mt][nt][2];
                }
            }
    }
}
// HC up GEMM + mix writing directly as OT BF16 planes [OT, M, D] (bitwise spark_bf16_gemm_hcmix + spark_bf16_split)
template <int T, int OT>
__global__ __launch_bounds__(256, 2) void gemm2_hcmix_p_kernel(const __nv_bfloat16* __restrict__ planes, int M, int K,
                                                               const __nv_bfloat16* __restrict__ W, int N, __nv_bfloat16* __restrict__ out_planes,
                                                               Mix mx)
{
    constexpr int BM = 64, BN = 128, WM_ = 2, WN_ = 4, ST = 3, GM = 8, NTH = 256;
    constexpr int AB = BM * TBK * 2, BB = BN * TBK * 2, SB = T * AB + BB;
    constexpr int WTM = BM / WM_, WTN = BN / WN_, MT = WTM / 16, NT = WTN / 8;
    constexpr int AU = T * BM * 4, BU = BN * 4;
    extern __shared__ __align__(16) uint8_t sm[];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int wm = warp % WM_, wn = warp / WM_;
    constexpr int BJ = BN / 4;
    const int D = N / 4;
    const int nbm = (M + BM - 1) / BM, nbn = D / BJ;
    const int per = GM * nbn, grp = blockIdx.x / per, first = grp * GM, gsz = min(nbm - first, GM), inb = blockIdx.x % per;
    const int m0 = (first + inb % gsz) * BM, n0 = (inb / gsz) * BJ;
    const int64_t plane = (int64_t) M * K;
    const int nk = K / TBK;
    auto load = [&](int stg, int kc) {
        uint8_t* s = sm + stg * SB;
        const int k = kc * TBK;
        #pragma unroll
        for (int j = 0; j < AU / NTH; ++j)
        {
            const int i = tid + j * NTH, tt = i / (BM * 4), r = (i >> 2) % BM, c = i & 3;
            const bool v = m0 + r < M;
            cpa16z(s + tt * AB + swz(r, c), v ? planes + tt * plane + (int64_t) (m0 + r) * K + k + c * 8 : planes, v);
        }
        #pragma unroll
        for (int j = 0; j < BU / NTH; ++j)
        {
            const int i = tid + j * NTH, r = i >> 2, c = i & 3;
            const int wr = (r / BJ) * D + n0 + r % BJ;
            cpa16z(s + T * AB + swz(r, c), W + (int64_t) wr * K + k + c * 8, true);
        }
    };
    float acc[MT][NT][4];
    #pragma unroll
    for (int a = 0; a < MT; ++a)
        #pragma unroll
        for (int b = 0; b < NT; ++b) acc[a][b][0] = acc[a][b][1] = acc[a][b][2] = acc[a][b][3] = 0.f;
    #pragma unroll
    for (int s = 0; s < ST - 1; ++s)
    {
        if (s < nk) load(s, s);
        asm volatile("cp.async.commit_group;\n" ::);
    }
    for (int kc = 0; kc < nk; ++kc)
    {
        asm volatile("cp.async.wait_group %0;\n" :: "n"(ST - 2));
        __syncthreads();
        if (kc + ST - 1 < nk) load((kc + ST - 1) % ST, kc + ST - 1);
        asm volatile("cp.async.commit_group;\n" ::);
        const uint8_t* s = sm + (kc % ST) * SB;
        uint32_t b[2][NT][2];
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk)
            #pragma unroll
            for (int np = 0; np < NT / 2; ++np)
            {
                const int r = wn * WTN + np * 16 + (lane & 7) + ((lane >> 4) << 3), c = kk * 2 + ((lane >> 3) & 1);
                uint32_t v[4];
                ldsm4(v, s + T * AB + swz(r, c));
                b[kk][2 * np][0] = v[0]; b[kk][2 * np][1] = v[1]; b[kk][2 * np + 1][0] = v[2]; b[kk][2 * np + 1][1] = v[3];
            }
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt)
        {
            uint32_t a[T][2][4];
            #pragma unroll
            for (int tt = 0; tt < T; ++tt)
                #pragma unroll
                for (int kk = 0; kk < 2; ++kk)
                    ldsm4(a[tt][kk], s + tt * AB + swz(wm * WTM + mt * 16 + (lane & 15), kk * 2 + (lane >> 4)));
            float tmp[NT][4];
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) tmp[nt][0] = tmp[nt][1] = tmp[nt][2] = tmp[nt][3] = 0.f;
            #pragma unroll
            for (int tt = T - 1; tt >= 0; --tt)
                #pragma unroll
                for (int kk = 0; kk < 2; ++kk)
                    #pragma unroll
                    for (int nt = 0; nt < NT; ++nt) mma_bf16(tmp[nt], a[tt][kk], b[kk][nt][0], b[kk][nt][1]);
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt)
                #pragma unroll
                for (int i = 0; i < 4; ++i) acc[mt][nt][i] += tmp[nt][i];
        }
    }
    asm volatile("cp.async.wait_group 0;\n" ::);
    constexpr int LG = BN + 4;
    float* sg = (float*) sm;
    __syncthreads();
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt)
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt)
        {
            const int r = wm * WTM + mt * 16 + g, c = wn * WTN + nt * 8 + 2 * t;
            sg[r * LG + c] = acc[mt][nt][0]; sg[r * LG + c + 1] = acc[mt][nt][1];
            sg[(r + 8) * LG + c] = acc[mt][nt][2]; sg[(r + 8) * LG + c + 1] = acc[mt][nt][3];
        }
    __syncthreads();
    const int64_t oplane = (int64_t) M * D;
    for (int i = tid; i < BM * BJ; i += NTH)
    {
        const int r = i / BJ, jj = i % BJ, row = m0 + r, j = n0 + jj;
        if (row >= M) break;
        const float* xr = mx.X + (int64_t) row * N;
        float v[4];
        #pragma unroll
        for (int s = 0; s < 4; ++s)
        {
            const float n = xr[s * D + j] * mx.sc[row * 4 + s] * mx.w1[s * D + j];
            v[s] = n / (1.0f + __expf(-sg[r * LG + s * BJ + jj]));
        }
        float rem = ((v[0] + v[1]) + (v[2] + v[3])) * 0.25f;
        const int64_t oidx = (int64_t) row * D + j;
        #pragma unroll
        for (int ot = 0; ot < OT; ++ot)
        {
            const __nv_bfloat16 h = __float2bfloat16_rn(rem);
            out_planes[ot * oplane + oidx] = h;
            rem = rem - __bfloat162float(h);
        }
    }
}
template <int T, int BM, int BN, int WM_, int WN_, int ST, int MINB, int GM, bool MIX = false>
static int launch_tc2(const __nv_bfloat16* planes, int M, int K, const __nv_bfloat16* W, int N, float* y, int64_t ldy, cudaStream_t st,
                      Mix mx = Mix{})
{
    constexpr int SMEM = ST * (T * BM * TBK * 2 + BN * TBK * 2);
    auto kern = gemm2_kernel<T, BM, BN, WM_, WN_, ST, MINB, GM, MIX>;
    static bool attr = false;
    if (!attr) { cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM); attr = true; }
    const int nb = ((M + BM - 1) / BM) * (MIX ? N / BN : (N + BN - 1) / BN);
    kern<<<nb, 32 * WM_ * WN_, SMEM, st>>>(planes, M, K, W, N, y, ldy, mx);
    return (int) cudaGetLastError();
}
// ---- M5b: HC prefill down GEMM on the normed streams computed while staging (no bf16 planes of n in memory) ----
// norm_sc_kernel: qhc::norm_p_kernel without the planes: [X += post * y;] sc[4 r + s] = rsqrt(mean x^2 + 1e-6) (same loop / reduction
//   order, so the same sc and the same updated X).
// hcdown_kernel: d = n @ Wd^T with n = X * sc * w1 formed per 32-wide k chunk in shared memory and split into the T bf16 terms
//   exactly as norm_p_kernel writes its planes; then gemm2_kernel's per-output MMA sequence on them (tiles 64 x 128, 8 warps of
//   32 x 32, 2 stages of fp32 X + W). Bitwise qwen_hc_norm_p + spark_bf16_gemm_planes (test_kern_m5b.py hcnorm).
__global__ __launch_bounds__(256) void norm_sc_kernel(float* __restrict__ X, const float* __restrict__ post, const float* __restrict__ y, int D,
                                                      float* __restrict__ scale)
{
    __shared__ float red[8];
    const int rs = blockIdx.x, r = rs / 4, s = rs % 4;
    float* x = X + (int64_t) rs * D;
    float ss = 0.f;
    if (post)
    {
        const float* yr = y + (int64_t) r * D;
        const float p = post[r * 4 + s];
        for (int i = threadIdx.x; i < D; i += 256) { float v = x[i] + p * yr[i]; x[i] = v; ss += v * v; }
    }
    else
        for (int i = threadIdx.x; i < D; i += 256) ss += x[i] * x[i];
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, m);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    float t = 0.f;
    for (int i = 0; i < 8; ++i) t += red[i];
    if (threadIdx.x == 0) scale[rs] = rsqrtf(t / D + 1e-6f);
}
template <int T>
__global__ __launch_bounds__(256, 2) void hcdown_kernel(const float* __restrict__ X, const float* __restrict__ sc, const float* __restrict__ w1,
                                                        int D, int M, const __nv_bfloat16* __restrict__ W, int N, float* __restrict__ y, int64_t ldy)
{
    constexpr int BM = 64, BN = 128, WM_ = 2, WN_ = 4, ST = 2, GM = 8, NTH = 256;
    constexpr int XB = BM * TBK * 4, BB = BN * TBK * 2, SB = XB + BB, AB = BM * TBK * 2;
    constexpr int WTM = BM / WM_, WTN = BN / WN_, MT = WTM / 16, NT = WTN / 8;
    extern __shared__ __align__(16) uint8_t sm[];
    uint8_t* sp = sm + ST * SB;                     // the T planes of the current chunk
    __shared__ float ssc[BM * 4];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int wm = warp % WM_, wn = warp / WM_;
    const int K = 4 * D;
    const int nbm = (M + BM - 1) / BM, nbn = (N + BN - 1) / BN;
    const int per = GM * nbn, grp = blockIdx.x / per, first = grp * GM, gsz = min(nbm - first, GM), inb = blockIdx.x % per;
    const int m0 = (first + inb % gsz) * BM, n0 = (inb / gsz) * BN;
    const int nk = K / TBK;
    for (int i = tid; i < BM * 4; i += NTH) ssc[i] = m0 + i / 4 < M ? sc[(int64_t) m0 * 4 + i] : 0.f;
    auto load = [&](int stg, int kc) {
        uint8_t* s = sm + stg * SB;
        const int k = kc * TBK;
        #pragma unroll
        for (int j = 0; j < BM * 8 / NTH; ++j)
        {
            const int i = tid + j * NTH, r = i >> 3, c = i & 7;
            const bool v = m0 + r < M;
            cpa16z(s + r * (TBK * 4) + c * 16, v ? X + (int64_t) (m0 + r) * K + k + c * 4 : X, v);
        }
        #pragma unroll
        for (int j = 0; j < BN * 4 / NTH; ++j)
        {
            const int i = tid + j * NTH, r = i >> 2, c = i & 3;
            const bool v = n0 + r < N;
            cpa16z(s + XB + swz(r, c), v ? W + (int64_t) (n0 + r) * K + k + c * 8 : W, v);
        }
    };
    float acc[MT][NT][4];
    #pragma unroll
    for (int a = 0; a < MT; ++a)
        #pragma unroll
        for (int b = 0; b < NT; ++b) acc[a][b][0] = acc[a][b][1] = acc[a][b][2] = acc[a][b][3] = 0.f;
    #pragma unroll
    for (int s = 0; s < ST - 1; ++s)
    {
        if (s < nk) load(s, s);
        asm volatile("cp.async.commit_group;\n" ::);
    }
    for (int kc = 0; kc < nk; ++kc)
    {
        asm volatile("cp.async.wait_group %0;\n" :: "n"(ST - 2));
        __syncthreads();   // chunk kc landed; the previous chunk's planes and stage are consumed
        if (kc + ST - 1 < nk) load((kc + ST - 1) % ST, kc + ST - 1);
        asm volatile("cp.async.commit_group;\n" ::);
        const uint8_t* s = sm + (kc % ST) * SB;
        {
            // planes of n: one 16-byte unit (8 k) of one row per thread (rows >= M: x = 0 -> n = 0, as zero-filled planes)
            const int r = tid >> 2, c = tid & 3, k = kc * TBK + c * 8, st_ = k / D;
            const float4 a = *(const float4*) (s + r * (TBK * 4) + c * 32), b = *(const float4*) (s + r * (TBK * 4) + c * 32 + 16);
            const float xv[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
            const float sv = ssc[r * 4 + st_];
            __align__(16) __nv_bfloat16 h[T][8];
            #pragma unroll
            for (int e = 0; e < 8; ++e)
            {
                float v = xv[e] * sv * w1[k + e];
                #pragma unroll
                for (int tt = 0; tt < T; ++tt)
                {
                    const __nv_bfloat16 hh = __float2bfloat16_rn(v);
                    h[tt][e] = hh;
                    v = v - __bfloat162float(hh);
                }
            }
            #pragma unroll
            for (int tt = 0; tt < T; ++tt) *(uint4*) (sp + tt * AB + swz(r, c)) = *(const uint4*) h[tt];
        }
        __syncthreads();
        uint32_t b[2][NT][2];
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk)
            #pragma unroll
            for (int np = 0; np < NT / 2; ++np)
            {
                const int r = wn * WTN + np * 16 + (lane & 7) + ((lane >> 4) << 3), c = kk * 2 + ((lane >> 3) & 1);
                uint32_t v[4];
                ldsm4(v, s + XB + swz(r, c));
                b[kk][2 * np][0] = v[0]; b[kk][2 * np][1] = v[1]; b[kk][2 * np + 1][0] = v[2]; b[kk][2 * np + 1][1] = v[3];
            }
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt)
        {
            uint32_t a[T][2][4];
            #pragma unroll
            for (int tt = 0; tt < T; ++tt)
                #pragma unroll
                for (int kk = 0; kk < 2; ++kk)
                    ldsm4(a[tt][kk], sp + tt * AB + swz(wm * WTM + mt * 16 + (lane & 15), kk * 2 + (lane >> 4)));
            float tmp[NT][4];
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) tmp[nt][0] = tmp[nt][1] = tmp[nt][2] = tmp[nt][3] = 0.f;
            #pragma unroll
            for (int tt = T - 1; tt >= 0; --tt)
                #pragma unroll
                for (int kk = 0; kk < 2; ++kk)
                    #pragma unroll
                    for (int nt = 0; nt < NT; ++nt) mma_bf16(tmp[nt], a[tt][kk], b[kk][nt][0], b[kk][nt][1]);
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt)
                #pragma unroll
                for (int i = 0; i < 4; ++i) acc[mt][nt][i] += tmp[nt][i];
        }
    }
    asm volatile("cp.async.wait_group 0;\n" ::);
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt)
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt)
        {
            const int r = m0 + wm * WTM + mt * 16 + g, n = n0 + wn * WTN + nt * 8 + 2 * t;
            if (n + 1 < N)
            {
                if (r < M) *(float2*) (y + (int64_t) r * ldy + n) = make_float2(acc[mt][nt][0], acc[mt][nt][1]);
                if (r + 8 < M) *(float2*) (y + (int64_t) (r + 8) * ldy + n) = make_float2(acc[mt][nt][2], acc[mt][nt][3]);
            }
            else if (n < N)
            {
                if (r < M) y[(int64_t) r * ldy + n] = acc[mt][nt][0];
                if (r + 8 < M) y[(int64_t) (r + 8) * ldy + n] = acc[mt][nt][2];
            }
        }
}
// QWEN_BF16_TC2=<n> (read per call; A/B of the v2 configs): 0 = gemm_kernel; unset =
// the default choice below (T <= 2: c17 for N >= 2048 and K >= 1024, c12 for other K >= 512, gemm_kernel otherwise and for T = 3)
template <int T>
static int launch_v2(int cfg, const __nv_bfloat16* planes, int M, int K, const __nv_bfloat16* W, int N, float* y, int64_t ldy, cudaStream_t st)
{
    switch (cfg)
    {
        case 2: return launch_tc2<T, 128, 128, 2, 4, 2, 2, 8>(planes, M, K, W, N, y, ldy, st);    // gemm_kernel's tile, grouped raster
        case 6: return launch_tc2<T, 128, 128, 2, 2, 2, 2, 8>(planes, M, K, W, N, y, ldy, st);    // 4 warps of 64 x 64
        case 12: return launch_tc2<T, 64, 128, 2, 4, 3, 2, 8>(planes, M, K, W, N, y, ldy, st);   // 8 warps of 32 x 32, 3 stages
        case 16: return launch_tc2<T, 64, 64, 2, 2, 3, 2, 8>(planes, M, K, W, N, y, ldy, st);
        case 17: return launch_tc2<T, 128, 128, 2, 2, 2, 2, 4>(planes, M, K, W, N, y, ldy, st);   // 4 warps of 64 x 64, groups of 4
        case 20: return launch_tc2<T, 64, 96, 2, 2, 3, 2, 8>(planes, M, K, W, N, y, ldy, st);    // N = 260 (HC down): 3 x 96 columns
        case 21: return launch_tc2<T, 128, 96, 2, 2, 2, 2, 8>(planes, M, K, W, N, y, ldy, st);
        default: return -20;
    }
}
// QWEN_BF16_TC=<stages><blocks per SM> (gemm_kernel's tuning A/B), default "22": two blocks per SM (2 stages; T <= 2 fits)
template <int T>
static int launch_tc(const __nv_bfloat16* planes, int M, int K, const __nv_bfloat16* W, int N, float* y, int64_t ldy, cudaStream_t st)
{
    const char* v2 = getenv("QWEN_BF16_TC2");
    const int c2 = v2 ? atoi(v2) : T > 2 ? 0 : N >= 2048 && K >= 1024 ? 17 : K >= 512 ? 12 : 0;
    if (c2 > 0) return launch_v2<T>(c2, planes, M, K, W, N, y, ldy, st);
    const char* v = getenv("QWEN_BF16_TC");
    const int cfg = v ? atoi(v) : (T <= 2 ? 22 : 31);
    switch (cfg)
    {
        case 31: return launch_tc1<T, 3, 1>(planes, M, K, W, N, y, ldy, st);
        case 41: return launch_tc1<T, 4, 1>(planes, M, K, W, N, y, ldy, st);
        case 22: if (T <= 2) return launch_tc1<T, 2, 2>(planes, M, K, W, N, y, ldy, st); return launch_tc1<T, 2, 1>(planes, M, K, W, N, y, ldy, st);
        default: return launch_tc1<T, 2, 1>(planes, M, K, W, N, y, ldy, st);
    }
}

struct Plan
{
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
    cublasLtMatmulAlgo_t algo;
    size_t ws = 0;
};
struct Rt
{
    cublasLtHandle_t h = nullptr;
    void* ws = nullptr;
    size_t wsb = 32u << 20;
    std::map<std::tuple<int, int, int, int64_t>, Plan> plans;
    std::mutex mu;
};
static Rt& rt()
{
    static Rt* r = [] {
        Rt* p = new Rt();
        if (cublasLtCreate(&p->h) != CUBLAS_STATUS_SUCCESS) { fprintf(stderr, "[bf16_gemm] cublasLtCreate failed\n"); return p; }
        if (cudaMalloc(&p->ws, p->wsb) != cudaSuccess) { p->ws = nullptr; p->wsb = 0; }
        return p;
    }();
    return *r;
}
// y^T [N, M] (column-major, ld ldy) = W [N, K] (row-major = column-major K x N, transposed) * x^T (column-major K x M, ld K)
static Plan* plan(int M, int N, int K, int64_t ldy)
{
    Rt& r = rt();
    std::lock_guard<std::mutex> g(r.mu);
    const auto key = std::make_tuple(M, N, K, ldy);
    auto f = r.plans.find(key);
    if (f != r.plans.end()) return &f->second;
    Plan p;
    bool ok = cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS;
    const cublasOperation_t tr = CUBLAS_OP_T;
    ok = ok && cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &tr, sizeof(tr)) == CUBLAS_STATUS_SUCCESS;
    ok = ok && cublasLtMatrixLayoutCreate(&p.a, CUDA_R_16BF, K, N, K) == CUBLAS_STATUS_SUCCESS;
    ok = ok && cublasLtMatrixLayoutCreate(&p.b, CUDA_R_16BF, K, M, K) == CUBLAS_STATUS_SUCCESS;
    ok = ok && cublasLtMatrixLayoutCreate(&p.c, CUDA_R_32F, N, M, ldy) == CUBLAS_STATUS_SUCCESS;
    if (!ok) { fprintf(stderr, "[bf16_gemm] layout setup failed\n"); return nullptr; }
    cublasLtMatmulPreference_t pref;
    cublasLtMatmulPreferenceCreate(&pref);
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &r.wsb, sizeof(r.wsb));
    cublasLtMatmulHeuristicResult_t res[8];
    int cnt = 0;
    const auto rc = cublasLtMatmulAlgoGetHeuristic(r.h, p.op, p.a, p.b, p.c, p.c, pref, 8, res, &cnt);
    cublasLtMatmulPreferenceDestroy(pref);
    if (rc != CUBLAS_STATUS_SUCCESS || cnt < 1) { fprintf(stderr, "[bf16_gemm] no cuBLASLt algorithm for %d x %d x %d\n", M, N, K); return nullptr; }
    p.algo = res[0].algo;
    p.ws = res[0].workspaceSize;
    return &r.plans.emplace(key, p).first->second;
}

}  // namespace sbf16g

extern "C" {

// scratch bytes of spark_bf16_gemm: the bf16 planes of x
size_t spark_bf16_gemm_ws_bytes(int M, int K, int terms) { return (size_t) terms * M * K * 2 + 256; }

// x [M, K] fp32 (row stride ldx; K % 8 == 0, ldx % 4 == 0, 16-byte aligned) -> planes [terms][M][K] bf16 (the split; one pass, so
// several linears on the same input share it: spark_bf16_gemm_planes)
int spark_bf16_split(const void* x, int64_t ldx, int M, int K, int terms, void* planes, cudaStream_t st)
{
    if (M < 1 || K % 8 || ldx % 4 || terms < 1 || terms > 3) return (int) cudaErrorInvalidValue;
    const int64_t n4 = (int64_t) M * K / 4;
    const unsigned grid = (unsigned) ((n4 + 255) / 256);
    __nv_bfloat16* p = (__nv_bfloat16*) planes;
    switch (terms)
    {
        case 1: sbf16g::split_kernel<1><<<grid, 256, 0, st>>>((const float*) x, ldx, M, K, p); break;
        case 2: sbf16g::split_kernel<2><<<grid, 256, 0, st>>>((const float*) x, ldx, M, K, p); break;
        default: sbf16g::split_kernel<3><<<grid, 256, 0, st>>>((const float*) x, ldx, M, K, p); break;
    }
    return (int) cudaGetLastError();
}
// spark_bf16_gemm_hcmix writing directly as out_terms BF16 planes [out_terms, M, D] (bitwise hcmix + split)
int spark_bf16_gemm_hcmix_planes(const void* planes_, int M, int K, const void* up, int D, const void* X, const void* sc, const void* w1,
                                 void* out_planes, int terms, int out_terms, cudaStream_t st)
{
    if (M < 1 || K % sbf16g::TBK || D % 32 || terms < 1 || terms > 2 || out_terms < 1 || out_terms > 2) return (int) cudaErrorInvalidValue;
    const sbf16g::Mix mx{(const float*) X, (const float*) sc, (const float*) w1};
    const __nv_bfloat16* p = (const __nv_bfloat16*) planes_;
    const __nv_bfloat16* w = (const __nv_bfloat16*) up;
    __nv_bfloat16* op = (__nv_bfloat16*) out_planes;
    const int nb = ((M + 63) / 64) * (D / 32);
    auto go = [&](auto kern, int T, bool& attr) {
        const int smem = 3 * (T * 64 * sbf16g::TBK * 2 + 128 * sbf16g::TBK * 2);
        if (!attr) { cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); attr = true; }
        kern<<<nb, 256, smem, st>>>(p, M, K, w, 4 * D, op, mx);
    };
    static bool a11 = false, a12 = false, a21 = false, a22 = false;
    if (terms == 1 && out_terms == 1) go(sbf16g::gemm2_hcmix_p_kernel<1, 1>, 1, a11);
    else if (terms == 1 && out_terms == 2) go(sbf16g::gemm2_hcmix_p_kernel<1, 2>, 1, a12);
    else if (terms == 2 && out_terms == 1) go(sbf16g::gemm2_hcmix_p_kernel<2, 1>, 2, a21);
    else go(sbf16g::gemm2_hcmix_p_kernel<2, 2>, 2, a22);
    return (int) cudaGetLastError();
}
int spark_bf16_gemm_planes(const void* planes_, int M, int K, const void* W, int N, void* y, int64_t ldy, int terms, cudaStream_t st);
// x [M, K] fp32 (row stride ldx; K % 8 == 0, ldx % 4 == 0, 16-byte aligned), W [N, K] bf16 -> y [M, N] fp32 (row stride ldy);
// terms 1..3 (see the header); ws >= spark_bf16_gemm_ws_bytes(M, K, terms).
int spark_bf16_gemm(const void* x, int64_t ldx, int M, const void* W, int K, int N, void* y, int64_t ldy, int terms, void* ws, cudaStream_t st)
{
    if (N < 1 || ldy < N) return (int) cudaErrorInvalidValue;
    if (spark_bf16_split(x, ldx, M, K, terms, ws, st)) return -10;
    return spark_bf16_gemm_planes(ws, M, K, W, N, y, ldy, terms, st);
}
// M5b, HC prefill rows (Qwen4): [X += post * y;] scale [R * 4] (qwen_hc_norm_p without the planes), then d [R, N] (row stride ldd) =
// n @ Wd^T with n = X * sc * w1 split into `terms` bf16 terms on the fly. Bitwise qwen_hc_norm_p + spark_bf16_gemm_planes.
int spark_bf16_hc_norm_down(void* X, const void* post, const void* y, const void* w1, int D, int R, void* scale, const void* Wd, int N, void* d,
                            int64_t ldd, int terms, cudaStream_t st)
{
    if (R < 1 || D % 32 || terms < 1 || terms > 2 || (ldd & 1)) return (int) cudaErrorInvalidValue;
    sbf16g::norm_sc_kernel<<<R * 4, 256, 0, st>>>((float*) X, (const float*) post, (const float*) y, D, (float*) scale);
    const int nb = ((R + 63) / 64) * ((N + 127) / 128);
    auto go = [&](auto kern, int T) {
        const int smem = 2 * (64 * 32 * 4 + 128 * 32 * 2) + T * 64 * 32 * 2;
        static bool attr[3] = {false, false, false};
        if (!attr[T]) { cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); attr[T] = true; }
        kern<<<nb, 256, smem, st>>>((const float*) X, (const float*) scale, (const float*) w1, D, R, (const __nv_bfloat16*) Wd, N, (float*) d, ldd);
    };
    if (terms == 1) go(sbf16g::hcdown_kernel<1>, 1); else go(sbf16g::hcdown_kernel<2>, 2);
    return (int) cudaGetLastError();
}
// M5b, HC up GEMM fused with the mix (Qwen4 prefill rows): mixed [M, D] (row stride ldm) = qwen_hc_mix2x(g, X, sc, w1) with
// g = planes [terms][M][K] @ up^T, up [4 D, K] bf16 (K % 32 == 0, D % 32 == 0), X [M, 4, D] fp32, sc [M * 4], w1 [4 D]; g is never
// stored. Bitwise spark_bf16_gemm_planes + qwen_hc_mix2x (test_kern_m5b.py).
int spark_bf16_gemm_hcmix(const void* planes_, int M, int K, const void* up, int D, const void* X, const void* sc, const void* w1,
                          void* mixed, int64_t ldm, int terms, cudaStream_t st)
{
    if (M < 1 || K % sbf16g::TBK || D % 32 || terms < 1 || terms > 2) return (int) cudaErrorInvalidValue;
    const sbf16g::Mix mx{(const float*) X, (const float*) sc, (const float*) w1};
    const __nv_bfloat16* p = (const __nv_bfloat16*) planes_;
    const __nv_bfloat16* w = (const __nv_bfloat16*) up;
    if (terms == 1) return sbf16g::launch_tc2<1, 64, 128, 2, 4, 3, 2, 8, true>(p, M, K, w, 4 * D, (float*) mixed, ldm, st, mx);
    return sbf16g::launch_tc2<2, 64, 128, 2, 4, 3, 2, 8, true>(p, M, K, w, 4 * D, (float*) mixed, ldm, st, mx);
}
// y [M, N] fp32 = sum of the planes [terms][M][K] bf16 (spark_bf16_split, or a producer that writes them) @ W^T
int spark_bf16_gemm_planes(const void* planes_, int M, int K, const void* W, int N, void* y, int64_t ldy, int terms, cudaStream_t st)
{
    if (M < 1 || N < 1 || K % 8 || terms < 1 || terms > 3 || ldy < N) return (int) cudaErrorInvalidValue;
    const __nv_bfloat16* planes = (const __nv_bfloat16*) planes_;
    const char* lv = getenv("QWEN_BF16_GEMM");
    const bool lt = lv && lv[0] == 'l';
    if (!lt)
    {
        if (K % sbf16g::TBK || (ldy & 1)) return (int) cudaErrorInvalidValue;
        switch (terms)
        {
            case 1: return sbf16g::launch_tc<1>(planes, M, K, (const __nv_bfloat16*) W, N, (float*) y, ldy, st);
            case 2: return sbf16g::launch_tc<2>(planes, M, K, (const __nv_bfloat16*) W, N, (float*) y, ldy, st);
            default: return sbf16g::launch_tc<3>(planes, M, K, (const __nv_bfloat16*) W, N, (float*) y, ldy, st);
        }
    }
    sbf16g::Plan* p = sbf16g::plan(M, N, K, ldy);
    if (!p) return -11;
    sbf16g::Rt& r = sbf16g::rt();
    const float one = 1.f;
    // smallest term first: plane terms - 1 (lo) .. plane 0 (hi)
    for (int t = terms - 1; t >= 0; --t)
    {
        const float beta = t == terms - 1 ? 0.f : 1.f;
        const auto rc = cublasLtMatmul(r.h, p->op, &one, W, p->a, planes + (int64_t) t * M * K, p->b, &beta, y, p->c, y, p->c, &p->algo,
                                       r.ws, r.wsb, st);
        if (rc != CUBLAS_STATUS_SUCCESS) return -12 - (int) rc;
    }
    return (int) cudaGetLastError();
}

}
