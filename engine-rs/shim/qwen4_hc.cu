// SPDX-License-Identifier: MIT
// Qwen4-35B-A3B Gated-residual hyper-connections (hc_count 4, hidden 2048, rank 256).
//   n = RMSNorm_per_stream(X) * (1 + w)                         X [R, 4, 2048] fp32
//   d = n_flat @ [down | inject]^T   (260 outputs)              weights [260, 8192]
//   g = sigmoid(silu(d[:256] / 4) @ up^T)                       up [8192, 256]
//   mixed = mean_s(g[s] * n[s])  (block input, fp32)            post = 2 sigmoid(d[256:] / 4)
//   apply after the sublayer: X[s] += post[s] * y
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace q4hc {

constexpr int H = 4, D = 2048, F = H * D, RK = 256, NO = 260;

// X[r][s][i] += post[r][s] * y[r][i]
__global__ void apply_kernel(float* __restrict__ X, const float* __restrict__ post, const float* __restrict__ y, int R)
{
    int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (int64_t) R * F) return;
    int r = idx / F, s = (idx / D) % H, i = idx % D;
    X[idx] += post[r * H + s] * y[(int64_t) r * D + i];
}

// n[r][s*2048 + i] = X[r][s][i] * rsqrt(mean_i X^2 + eps) * w1[s*2048 + i]; one block (256) per (r, s), 2 float4 per thread kept in registers.
__global__ __launch_bounds__(256) void norm_kernel(const float* __restrict__ X, const float* __restrict__ w1, float* __restrict__ n)
{
    __shared__ float red[8];
    const int rs = blockIdx.x, s = rs % H, tid = threadIdx.x;
    const float4* x4 = reinterpret_cast<const float4*>(X + (int64_t) rs * D);
    const float4* w4 = reinterpret_cast<const float4*>(w1 + s * D);
    float4* n4 = reinterpret_cast<float4*>(n + (int64_t) rs * D);
    const float4 a = x4[tid], b = x4[tid + 256];
    float ss = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w
             + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, m);
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    __syncthreads();
    float t = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) t += red[i];
    const float sc = rsqrtf(t / D + 1e-6f);
    const float4 wa = w4[tid], wb = w4[tid + 256];
    n4[tid]       = make_float4(a.x * sc * wa.x, a.y * sc * wa.y, a.z * sc * wa.z, a.w * sc * wa.w);
    n4[tid + 256] = make_float4(b.x * sc * wb.x, b.y * sc * wb.y, b.z * sc * wb.z, b.w * sc * wb.w);
}

// apply_kernel followed by norm_kernel in one pass (2 float4 per thread kept in registers, so X is read once)
__global__ __launch_bounds__(256) void apply_norm_kernel(float* __restrict__ X, const float* __restrict__ post, const float* __restrict__ y,
                                                         const float* __restrict__ w1, float* __restrict__ n)
{
    __shared__ float red[8];
    const int rs = blockIdx.x, r = rs / H, s = rs % H, tid = threadIdx.x;
    float4* x4 = reinterpret_cast<float4*>(X + (int64_t) rs * D);
    const float4* y4 = reinterpret_cast<const float4*>(y + (int64_t) r * D);
    const float4* w4 = reinterpret_cast<const float4*>(w1 + s * D);
    float4* n4 = reinterpret_cast<float4*>(n + (int64_t) rs * D);
    const float p = post[r * H + s];
    float4 a = x4[tid], b = x4[tid + 256];
    const float4 ya = y4[tid], yb = y4[tid + 256];
    a.x += p * ya.x; a.y += p * ya.y; a.z += p * ya.z; a.w += p * ya.w;
    b.x += p * yb.x; b.y += p * yb.y; b.z += p * yb.z; b.w += p * yb.w;
    x4[tid] = a; x4[tid + 256] = b;
    float ss = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w
             + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, m);
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    __syncthreads();
    float t = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) t += red[i];
    const float sc = rsqrtf(t / D + 1e-6f);
    const float4 wa = w4[tid], wb = w4[tid + 256];
    n4[tid]       = make_float4(a.x * sc * wa.x, a.y * sc * wa.y, a.z * sc * wa.z, a.w * sc * wa.w);
    n4[tid + 256] = make_float4(b.x * sc * wb.x, b.y * sc * wb.y, b.z * sc * wb.z, b.w * sc * wb.w);
}

// t[r][j] = silu(d[r][j] / 4) (j < 256); post[r][s] = 2 sigmoid(d[r][256 + s] / 4); d [R, ldd]
__global__ void mid2_kernel(const float* __restrict__ d, int ldd, float* __restrict__ t, float* __restrict__ post, int R, int inject)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= R * NO) return;
    int r = i / NO, o = i % NO;
    if (o >= RK && !inject) return;
    float v = d[(int64_t) r * ldd + o];
    if (o < RK) { float a = v * 0.25f; t[r * RK + o] = a / (1.0f + __expf(-a)); }
    else if (inject) post[r * H + (o - RK)] = 2.0f / (1.0f + __expf(-v * 0.25f));
}

// mixed[r][i] = (1/4) sum_s sigmoid(g[r][s*2048 + i]) * n[r][s*2048 + i]  (streams in order)
__global__ void mix2_kernel(const float* __restrict__ g, const float* __restrict__ n, float* __restrict__ mixed, int R)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= R * D) return;
    int r = idx / D, i = idx % D;
    const float* gr = g + (int64_t) r * F;
    const float* nr = n + (int64_t) r * F;
    float v0 = nr[i] / (1.0f + __expf(-gr[i])), v1 = nr[D + i] / (1.0f + __expf(-gr[D + i]));
    float v2 = nr[2 * D + i] / (1.0f + __expf(-gr[2 * D + i])), v3 = nr[3 * D + i] / (1.0f + __expf(-gr[3 * D + i]));
    mixed[idx] = ((v0 + v1) + (v2 + v3)) * 0.25f;
}

// ---- prefill rows (bf16 matmul operands, vectorized float4 + uint2 BF16x4, X read once) ----
__global__ void mid2_bf16_kernel(const __nv_bfloat16* __restrict__ d, int ldd, __nv_bfloat16* __restrict__ t, float* __restrict__ post, int R, int inject)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= R * NO) return;
    int r = i / NO, o = i % NO;
    if (o >= RK && !inject) return;
    float v = __bfloat162float(d[(int64_t) r * ldd + o]);
    if (o < RK) { float a = v * 0.25f; t[r * RK + o] = __float2bfloat16_rn(a / (1.0f + __expf(-a))); }
    else if (inject) post[r * H + (o - RK)] = 2.0f / (1.0f + __expf(-v * 0.25f));
}

// ---- BF16-residual prefill kernels (X [R, 4, 2048] BF16: half the residual DRAM traffic) ----
__device__ __forceinline__ float4 u2_to_f4(uint2 u)
{
    float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    return make_float4(a.x, a.y, b.x, b.y);
}
__device__ __forceinline__ uint2 f4_to_u2(float4 v)
{
    __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y);
    __nv_bfloat162 b = __floats2bfloat162_rn(v.z, v.w);
    return make_uint2(*reinterpret_cast<uint32_t*>(&a), *reinterpret_cast<uint32_t*>(&b));
}

__global__ void apply_xbf16_yf32_kernel(__nv_bfloat16* __restrict__ X, const float* __restrict__ post, const float* __restrict__ y, int R)
{
    int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (int64_t) R * (F / 4)) return;
    int r = (int) (idx / (F / 4));
    int s = (int) ((idx / (D / 4)) % H);
    int i4 = (int) (idx % (D / 4));
    uint2* x2 = reinterpret_cast<uint2*>(X);
    const float4* y4 = reinterpret_cast<const float4*>(y + (int64_t) r * D);
    float4 a = u2_to_f4(x2[idx]);
    float4 ya = y4[i4];
    float p = post[r * H + s];
    a.x += p * ya.x; a.y += p * ya.y; a.z += p * ya.z; a.w += p * ya.w;
    x2[idx] = f4_to_u2(a);
}

__global__ __launch_bounds__(256) void norm_bf16_xbf16_kernel(const __nv_bfloat16* __restrict__ X, const float* __restrict__ w1,
                                                              __nv_bfloat16* __restrict__ n)
{
    __shared__ float red[8];
    const int rs = blockIdx.x, s = rs % H, tid = threadIdx.x;
    const uint2* x2 = reinterpret_cast<const uint2*>(X + (int64_t) rs * D);
    const float4* w4 = reinterpret_cast<const float4*>(w1 + s * D);
    uint2* n2 = reinterpret_cast<uint2*>(n + (int64_t) rs * D);
    const float4 a = u2_to_f4(x2[tid]), b = u2_to_f4(x2[tid + 256]);
    float ss = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w
             + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, m);
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    __syncthreads();
    float t = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) t += red[i];
    const float sc = rsqrtf(t / D + 1e-6f);
    const float4 wa = w4[tid], wb = w4[tid + 256];
    n2[tid]       = f4_to_u2(make_float4(a.x * sc * wa.x, a.y * sc * wa.y, a.z * sc * wa.z, a.w * sc * wa.w));
    n2[tid + 256] = f4_to_u2(make_float4(b.x * sc * wb.x, b.y * sc * wb.y, b.z * sc * wb.z, b.w * sc * wb.w));
}

template <typename YT>
__global__ __launch_bounds__(256) void apply_norm_bf16_xbf16_kernel(__nv_bfloat16* __restrict__ X, const float* __restrict__ post,
                                                                    const YT* __restrict__ y, const float* __restrict__ w1,
                                                                    __nv_bfloat16* __restrict__ n)
{
    __shared__ float red[8];
    const int rs = blockIdx.x, r = rs / H, s = rs % H, tid = threadIdx.x;
    uint2* x2 = reinterpret_cast<uint2*>(X + (int64_t) rs * D);
    const float4* w4 = reinterpret_cast<const float4*>(w1 + s * D);
    uint2* n2 = reinterpret_cast<uint2*>(n + (int64_t) rs * D);
    const float p = post[r * H + s];
    float4 a = u2_to_f4(x2[tid]), b = u2_to_f4(x2[tid + 256]);
    float4 ya, yb;
    if constexpr (sizeof(YT) == 4)
    {
        const float4* y4 = reinterpret_cast<const float4*>(y + (int64_t) r * D);
        ya = y4[tid]; yb = y4[tid + 256];
    }
    else
    {
        const uint2* y2 = reinterpret_cast<const uint2*>(y + (int64_t) r * D);
        ya = u2_to_f4(y2[tid]); yb = u2_to_f4(y2[tid + 256]);
    }
    a.x += p * ya.x; a.y += p * ya.y; a.z += p * ya.z; a.w += p * ya.w;
    b.x += p * yb.x; b.y += p * yb.y; b.z += p * yb.z; b.w += p * yb.w;
    x2[tid] = f4_to_u2(a); x2[tid + 256] = f4_to_u2(b);
    float ss = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w
             + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, m);
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    __syncthreads();
    float t = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) t += red[i];
    const float sc = rsqrtf(t / D + 1e-6f);
    const float4 wa = w4[tid], wb = w4[tid + 256];
    n2[tid]       = f4_to_u2(make_float4(a.x * sc * wa.x, a.y * sc * wa.y, a.z * sc * wa.z, a.w * sc * wa.w));
    n2[tid + 256] = f4_to_u2(make_float4(b.x * sc * wb.x, b.y * sc * wb.y, b.z * sc * wb.z, b.w * sc * wb.w));
}

// Fused up GEMM + mix for prefill rows (BF16 operands, FP32 accum -> mixed [R, 2048] OutT)
constexpr int UM_BM = 64, UM_BN = 128, UM_BI = 32, UM_KC = 32, UM_LD = UM_KC + 8, UM_GLD = 4 * UM_BI + 4;
constexpr size_t UM_SMEM_MAIN = (size_t) 2 * (UM_BM + UM_BN) * UM_LD * 2, UM_SMEM_EPI = (size_t) UM_BM * UM_GLD * 4;
constexpr size_t UM_SMEM = UM_SMEM_MAIN > UM_SMEM_EPI ? UM_SMEM_MAIN : UM_SMEM_EPI;

__device__ __forceinline__ void um_cp16(void* sm, const void* g)
{
    unsigned a = (unsigned) __cvta_generic_to_shared(sm);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(a), "l"(g));
}
__device__ __forceinline__ void um_mma_bf16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1)
{
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
template <typename OutT>
__global__ __launch_bounds__(256) void upmix_bf16_kernel(const __nv_bfloat16* __restrict__ t, const __nv_bfloat16* __restrict__ up,
                                                         const __nv_bfloat16* __restrict__ nh, OutT* __restrict__ mixed, int R)
{
    extern __shared__ __align__(16) __nv_bfloat16 um[];
    const int i0 = blockIdx.x * UM_BI, r0 = blockIdx.y * UM_BM;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wr = warp & 1, wc = warp >> 1;
    auto sa = [&](int b) { return um + (size_t) b * (UM_BM + UM_BN) * UM_LD; };
    auto sb = [&](int b) { return sa(b) + UM_BM * UM_LD; };
    auto load = [&](int kc, int b)
    {
        for (int q = tid; q < (UM_BM + UM_BN) * (UM_KC / 8); q += 256)
        {
            const int row = q / (UM_KC / 8), c = (q % (UM_KC / 8)) * 8;
            if (row < UM_BM)
            {
                const int ra = min(r0 + row, R - 1);
                um_cp16(sa(b) + row * UM_LD + c, t + (int64_t) ra * RK + kc * UM_KC + c);
            }
            else
            {
                const int br = row - UM_BM, gcol = (br / UM_BI) * D + i0 + br % UM_BI;
                um_cp16(sb(b) + br * UM_LD + c, up + (int64_t) gcol * RK + kc * UM_KC + c);
            }
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    float c[2][4][4] = {};
    constexpr int NKC = RK / UM_KC;
    load(0, 0);
    // Read already-normalized BF16 nh (half the DRAM bytes of FP32 X + scale + w1)
    __nv_bfloat16 nv[UM_BM * UM_BI / 256][4];
    #pragma unroll
    for (int j = 0; j < UM_BM * UM_BI / 256; ++j)
    {
        const int q = tid + 256 * j, row = q / UM_BI, ii = q % UM_BI, r = r0 + row, i = i0 + ii;
        const __nv_bfloat16* nr = nh + (int64_t) min(r, R - 1) * F;
        #pragma unroll
        for (int s = 0; s < 4; ++s) nv[j][s] = __ldg(nr + s * D + i);
    }
    for (int kc = 0; kc < NKC; ++kc)
    {
        if (kc + 1 < NKC) { load(kc + 1, (kc + 1) & 1); asm volatile("cp.async.wait_group 1;\n" ::); }
        else asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();
        const __nv_bfloat16* A = sa(kc & 1);
        const __nv_bfloat16* B = sb(kc & 1);
        #pragma unroll
        for (int kk = 0; kk < UM_KC / 16; ++kk)
        {
            uint32_t a[2][4];
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt)
            {
                const __nv_bfloat16* ap = A + (wr * 32 + mt * 16 + (lane & 15)) * UM_LD + kk * 16 + (lane >> 4) * 8;
                unsigned sp = (unsigned) __cvta_generic_to_shared(ap);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a[mt][0]), "=r"(a[mt][1]), "=r"(a[mt][2]), "=r"(a[mt][3]) : "r"(sp));
            }
            #pragma unroll
            for (int np = 0; np < 2; ++np)
            {
                uint32_t b[4];
                const __nv_bfloat16* bp = B + (wc * 32 + np * 16 + (lane & 7) + ((lane >> 4) << 3)) * UM_LD + kk * 16 + ((lane >> 3) & 1) * 8;
                unsigned sp = (unsigned) __cvta_generic_to_shared(bp);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]) : "r"(sp));
                #pragma unroll
                for (int mt = 0; mt < 2; ++mt)
                {
                    um_mma_bf16(c[mt][np * 2], a[mt], b[0], b[1]);
                    um_mma_bf16(c[mt][np * 2 + 1], a[mt], b[2], b[3]);
                }
            }
        }
        __syncthreads();
    }
    float* sg = (float*) um;
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt)
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt)
        {
            const int row = wr * 32 + mt * 16 + (lane >> 2), col = wc * 32 + nt * 8 + (lane & 3) * 2;
            sg[row * UM_GLD + col] = c[mt][nt][0]; sg[row * UM_GLD + col + 1] = c[mt][nt][1];
            sg[(row + 8) * UM_GLD + col] = c[mt][nt][2]; sg[(row + 8) * UM_GLD + col + 1] = c[mt][nt][3];
        }
    __syncthreads();
    #pragma unroll
    for (int j = 0; j < UM_BM * UM_BI / 256; ++j)
    {
        const int q = tid + 256 * j, row = q / UM_BI, ii = q % UM_BI, r = r0 + row, i = i0 + ii;
        if (r >= R) break;
        float v[4];
        #pragma unroll
        for (int s = 0; s < 4; ++s)
        {
            const float n = __bfloat162float(nv[j][s]);
            v[s] = n / (1.0f + __expf(-sg[row * UM_GLD + s * UM_BI + ii]));
        }
        float out_v = ((v[0] + v[1]) + (v[2] + v[3])) * 0.25f;
        if constexpr (sizeof(OutT) == 2) mixed[(int64_t) r * D + i] = __float2bfloat16_rn(out_v);
        else mixed[(int64_t) r * D + i] = out_v;
    }
}

}  // namespace q4hc

extern "C" {

int qwen4_hc_apply(void* X, const void* post, const void* y, int R, cudaStream_t st)
{
    int64_t n = (int64_t) R * q4hc::F;
    q4hc::apply_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, st>>>((float*) X, (const float*) post, (const float*) y, R);
    return (int) cudaGetLastError();
}

int qwen4_hc_norm(const void* X, int R, const void* w1, void* n, cudaStream_t st)
{
    q4hc::norm_kernel<<<R * q4hc::H, 256, 0, st>>>((const float*) X, (const float*) w1, (float*) n);
    return (int) cudaGetLastError();
}

int qwen4_hc_apply_norm(void* X, const void* post, const void* y, const void* w1, void* n, int R, cudaStream_t st)
{
    q4hc::apply_norm_kernel<<<R * q4hc::H, 256, 0, st>>>((float*) X, (const float*) post, (const float*) y, (const float*) w1, (float*) n);
    return (int) cudaGetLastError();
}

int qwen4_hc_mid2(const void* d, int ldd, void* t, void* post, int R, int inject, cudaStream_t st)
{
    q4hc::mid2_kernel<<<(R * q4hc::NO + 255) / 256, 256, 0, st>>>((const float*) d, ldd, (float*) t, (float*) post, R, inject);
    return (int) cudaGetLastError();
}

int qwen4_hc_mix2(const void* g, const void* n, void* mixed, int R, cudaStream_t st)
{
    q4hc::mix2_kernel<<<(R * q4hc::D + 255) / 256, 256, 0, st>>>((const float*) g, (const float*) n, (float*) mixed, R);
    return (int) cudaGetLastError();
}

int qwen4_hc_mid2_bf16(const void* d, int ldd, void* t, void* post, int R, int inject, cudaStream_t st)
{
    q4hc::mid2_bf16_kernel<<<(R * q4hc::NO + 255) / 256, 256, 0, st>>>((const __nv_bfloat16*) d, ldd, (__nv_bfloat16*) t, (float*) post, R, inject);
    return (int) cudaGetLastError();
}

int qwen4_hc_upmix_bf16_outbf16(const void* t, const void* up, const void* nh, void* mixed, int R, cudaStream_t st)
{
    static bool attr = false;
    if (!attr) { cudaFuncSetAttribute(q4hc::upmix_bf16_kernel<__nv_bfloat16>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) q4hc::UM_SMEM); attr = true; }
    q4hc::upmix_bf16_kernel<__nv_bfloat16><<<dim3(q4hc::D / q4hc::UM_BI, (R + q4hc::UM_BM - 1) / q4hc::UM_BM), 256, q4hc::UM_SMEM, st>>>(
        (const __nv_bfloat16*) t, (const __nv_bfloat16*) up, (const __nv_bfloat16*) nh, (__nv_bfloat16*) mixed, R);
    return (int) cudaGetLastError();
}

int qwen4_hc_apply_xbf16_yf32(void* X, const void* post, const void* y, int R, cudaStream_t st)
{
    int64_t n = (int64_t) R * (q4hc::F / 4);
    q4hc::apply_xbf16_yf32_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, st>>>((__nv_bfloat16*) X, (const float*) post, (const float*) y, R);
    return (int) cudaGetLastError();
}

int qwen4_hc_norm_bf16_xbf16(const void* X, int R, const void* w1, void* n, cudaStream_t st)
{
    q4hc::norm_bf16_xbf16_kernel<<<R * q4hc::H, 256, 0, st>>>((const __nv_bfloat16*) X, (const float*) w1, (__nv_bfloat16*) n);
    return (int) cudaGetLastError();
}

int qwen4_hc_apply_norm_bf16_xbf16_yf32(void* X, const void* post, const void* y, const void* w1, void* n, int R, cudaStream_t st)
{
    q4hc::apply_norm_bf16_xbf16_kernel<float><<<R * q4hc::H, 256, 0, st>>>(
        (__nv_bfloat16*) X, (const float*) post, (const float*) y, (const float*) w1, (__nv_bfloat16*) n);
    return (int) cudaGetLastError();
}

int qwen4_hc_apply_norm_bf16_xbf16_ybf16(void* X, const void* post, const void* y, const void* w1, void* n, int R, cudaStream_t st)
{
    q4hc::apply_norm_bf16_xbf16_kernel<__nv_bfloat16><<<R * q4hc::H, 256, 0, st>>>(
        (__nv_bfloat16*) X, (const float*) post, (const __nv_bfloat16*) y, (const float*) w1, (__nv_bfloat16*) n);
    return (int) cudaGetLastError();
}

}
