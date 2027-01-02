// Qwen4 hyper-connections. Normalize four streams, mix down to rank 256,
// compute their gates, and apply the sublayer result to the residual streams.
#include <cuda_fp16.h>
#include <cstdint>
#include "qwen_dims.cuh"

namespace qhc {

// per model (template parameter M, qwen_dims.cuh): D hidden, F = H * D stack width, RK = M::HC_RK rank, NO = RK + H down outputs
constexpr int H = 4;

__device__ __forceinline__ float warp_sum(float v)
{
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}

// X[r][s][i] += post[r][s] * y[r][i]
template <class M>
__global__ void apply_kernel(float* __restrict__ X, const float* __restrict__ post, const float* __restrict__ y, int R)
{
    constexpr int D = M::D, F = H * D;
    int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (int64_t) R * F) return;
    int r = idx / F, s = (idx / D) % H, i = idx % D;
    X[idx] += post[r * H + s] * y[(int64_t) r * D + i];
}

// v2 pieces (the GEMVs run in qwen_f16.cu with 16-byte weight loads):
// n[r][s*2048 + i] = X[r][s][i] * rsqrt(mean_i X^2 + eps) * w1[s*2048 + i]; one block (256) per (r, s)
template <class M>
__global__ __launch_bounds__(256) void norm_kernel(const float* __restrict__ X, const float* __restrict__ w1, float* __restrict__ n)
{
    constexpr int D = M::D;
    __shared__ float red[8];
    int rs = blockIdx.x;
    const float* x = X + (int64_t) rs * D;
    float ss = 0.f;
    for (int i = threadIdx.x; i < D; i += 256) ss += x[i] * x[i];
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, m);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    float t = 0.f;
    for (int i = 0; i < 8; ++i) t += red[i];
    float sc = rsqrtf(t / D + 1e-6f);
    int s = rs % H;
    for (int i = threadIdx.x; i < D; i += 256) n[(int64_t) rs * D + i] = x[i] * sc * w1[s * D + i];
}

// t[r][j] = silu(d[r][j] / 4) (j < 256); post[r][s] = 2 sigmoid(d[r][256 + s] / 4); d [R, ldd]
template <class M>
__global__ void mid2_kernel(const float* __restrict__ d, int ldd, float* __restrict__ t, float* __restrict__ post, int R, int inject)
{
    constexpr int RK = M::HC_RK, NO = RK + H;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= R * NO) return;
    int r = i / NO, o = i % NO;
    if (o >= RK && !inject) return;
    float v = d[(int64_t) r * ldd + o];
    if (o < RK) { float a = v * 0.25f; t[r * RK + o] = a / (1.0f + __expf(-a)); }
    else if (inject) post[r * H + (o - RK)] = 2.0f / (1.0f + __expf(-v * 0.25f));
}

// mixed[r][i] = (1/4) sum_s sigmoid(g[r][s*2048 + i]) * n[r][s*2048 + i]  (streams in order)
// mid2 writing t directly as T BF16 planes [T, R, RK] (bitwise mid2_kernel + spark_bf16_split)
template <class M, int T>
__global__ void mid2_planes_kernel(const float* __restrict__ d, int ldd, __nv_bfloat16* __restrict__ planes, float* __restrict__ post, int R, int inject)
{
    constexpr int RK = M::HC_RK, NO = RK + H;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= R * NO) return;
    int r = i / NO, o = i % NO;
    if (o >= RK && !inject) return;
    float v = d[(int64_t) r * ldd + o];
    if (o < RK)
    {
        float a = v * 0.25f;
        float rem = a / (1.0f + __expf(-a));
        const int64_t plane = (int64_t) R * RK;
        const int64_t idx = (int64_t) r * RK + o;
        #pragma unroll
        for (int tt = 0; tt < T; ++tt)
        {
            const __nv_bfloat16 h = __float2bfloat16_rn(rem);
            planes[tt * plane + idx] = h;
            rem = rem - __bfloat162float(h);
        }
    }
    else if (inject) post[r * H + (o - RK)] = 2.0f / (1.0f + __expf(-v * 0.25f));
}
template <class M>
__global__ void mix2_kernel(const float* __restrict__ g, const float* __restrict__ n, float* __restrict__ mixed, int R)
{
    constexpr int D = M::D, F = H * D;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= R * D) return;
    int r = idx / D, i = idx % D;
    const float* gr = g + (int64_t) r * F;
    const float* nr = n + (int64_t) r * F;
    float v0 = nr[i] / (1.0f + __expf(-gr[i])), v1 = nr[D + i] / (1.0f + __expf(-gr[D + i]));
    float v2 = nr[2 * D + i] / (1.0f + __expf(-gr[2 * D + i])), v3 = nr[3 * D + i] / (1.0f + __expf(-gr[3 * D + i]));
    mixed[idx] = ((v0 + v1) + (v2 + v3)) * 0.25f;
}

// decode rows: apply_kernel followed by norm_kernel in one pass (fp32 n; bitwise equal to the two kernels)
template <class M>
__global__ __launch_bounds__(256) void apply_norm_kernel(float* __restrict__ X, const float* __restrict__ post, const float* __restrict__ y,
                                                         const float* __restrict__ w1, float* __restrict__ n)
{
    constexpr int D = M::D;
    __shared__ float red[8];
    int rs = blockIdx.x, r = rs / H, s = rs % H;
    float* x = X + (int64_t) rs * D;
    const float* yr = y + (int64_t) r * D;
    const float p = post[r * H + s];
    float ss = 0.f;
    for (int i = threadIdx.x; i < D; i += 256) { float v = x[i] + p * yr[i]; x[i] = v; ss += v * v; }
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, m);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    float t = 0.f;
    for (int i = 0; i < 8; ++i) t += red[i];
    float sc = rsqrtf(t / D + 1e-6f);
    for (int i = threadIdx.x; i < D; i += 256) n[(int64_t) rs * D + i] = x[i] * sc * w1[s * D + i];
}

// ---- prefill rows with BF16 HC weights (Qwen4): no fp32 n buffer ----
// [apply_kernel +] norm_kernel whose n goes straight into the T bf16 planes of the HC down GEMM's input (bf16_gemm.cu
// split: hi, lo, ..: n exactly for T = 3), plus the row-stream scale sc for mix2x_kernel. Same expressions and reduction
// order as norm_kernel / apply_norm_kernel (the planes are the split of the same fp32 n).
template <class M, int T>
__global__ __launch_bounds__(256) void norm_p_kernel(float* __restrict__ X, const float* __restrict__ post, const float* __restrict__ y,
                                                     const float* __restrict__ w1, __nv_bfloat16* __restrict__ planes, int64_t plane,
                                                     float* __restrict__ scale)
{
    constexpr int D = M::D;
    __shared__ float red[8];
    int rs = blockIdx.x, r = rs / H, s = rs % H;
    float* x = X + (int64_t) rs * D;
    float ss = 0.f;
    if (post)
    {
        const float* yr = y + (int64_t) r * D;
        const float p = post[r * H + s];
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
    float sc = rsqrtf(t / D + 1e-6f);
    if (threadIdx.x == 0) scale[rs] = sc;
    for (int i = threadIdx.x; i < D; i += 256)
    {
        float v = x[i] * sc * w1[s * D + i];
        #pragma unroll
        for (int tt = 0; tt < T; ++tt)
        {
            const __nv_bfloat16 h = __float2bfloat16_rn(v);
            planes[tt * plane + (int64_t) rs * D + i] = h;
            v = v - __bfloat162float(h);
        }
    }
}
// mix2_kernel with n recomputed from X and the norm's scale (n = x * sc * w1, norm_kernel's expression: bitwise the same n)
template <class M>
__global__ void mix2x_kernel(const float* __restrict__ g, const float* __restrict__ X, const float* __restrict__ scale,
                             const float* __restrict__ w1, float* __restrict__ mixed, int R)
{
    constexpr int D = M::D, F = H * D;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= R * D) return;
    int r = idx / D, i = idx % D;
    const float* gr = g + (int64_t) r * F;
    const float* xr = X + (int64_t) r * F;
    float v[H];
    #pragma unroll
    for (int s = 0; s < H; ++s)
    {
        const float n = xr[s * D + i] * scale[r * H + s] * w1[s * D + i];
        v[s] = n / (1.0f + __expf(-gr[s * D + i]));
    }
    mixed[idx] = ((v[0] + v[1]) + (v[2] + v[3])) * 0.25f;
}

}  // namespace qhc

extern "C" {

int qwen_hc_apply(void* X, const void* post, const void* y, int R, cudaStream_t st)
{
    return qwen_dispatch([&](auto m) {
        using M = decltype(m);
        int64_t n = (int64_t) R * qhc::H * M::D;
        qhc::apply_kernel<M><<<(unsigned) ((n + 255) / 256), 256, 0, st>>>((float*) X, (const float*) post, (const float*) y, R);
        return (int) cudaGetLastError();
    });
}


int qwen_hc_norm(const void* X, int R, const void* w1, void* n, cudaStream_t st)
{
    return qwen_dispatch([&](auto m) {
        qhc::norm_kernel<decltype(m)><<<R * qhc::H, 256, 0, st>>>((const float*) X, (const float*) w1, (float*) n);
        return (int) cudaGetLastError();
    });
}
int qwen_hc_mid2(const void* d, int ldd, void* t, void* post, int R, int inject, cudaStream_t st)
{
    return qwen_dispatch([&](auto m) {
        using M = decltype(m);
        constexpr int NO = M::HC_RK + qhc::H;
        qhc::mid2_kernel<M><<<(R * NO + 255) / 256, 256, 0, st>>>((const float*) d, ldd, (float*) t, (float*) post, R, inject);
        return (int) cudaGetLastError();
    });
}
int qwen_hc_mid2_planes(const void* d, int ldd, void* planes, void* post, int R, int inject, int terms, cudaStream_t st)
{
    if (terms < 1 || terms > 2) return (int) cudaErrorInvalidValue;
    return qwen_dispatch([&](auto m) {
        using M = decltype(m);
        constexpr int NO = M::HC_RK + qhc::H;
        if (terms == 1)
            qhc::mid2_planes_kernel<M, 1><<<(R * NO + 255) / 256, 256, 0, st>>>((const float*) d, ldd, (__nv_bfloat16*) planes, (float*) post, R, inject);
        else
            qhc::mid2_planes_kernel<M, 2><<<(R * NO + 255) / 256, 256, 0, st>>>((const float*) d, ldd, (__nv_bfloat16*) planes, (float*) post, R, inject);
        return (int) cudaGetLastError();
    });
}
int qwen_hc_mix2(const void* g, const void* n, void* mixed, int R, cudaStream_t st)
{
    return qwen_dispatch([&](auto m) {
        using M = decltype(m);
        qhc::mix2_kernel<M><<<(R * M::D + 255) / 256, 256, 0, st>>>((const float*) g, (const float*) n, (float*) mixed, R);
        return (int) cudaGetLastError();
    });
}

int qwen_hc_apply_norm(void* X, const void* post, const void* y, const void* w1, void* n, int R, cudaStream_t st)
{
    return qwen_dispatch([&](auto m) {
        qhc::apply_norm_kernel<decltype(m)><<<R * qhc::H, 256, 0, st>>>((float*) X, (const float*) post, (const float*) y, (const float*) w1, (float*) n);
        return (int) cudaGetLastError();
    });
}

// prefill rows, BF16 HC (see norm_p_kernel): [X += post * y;] planes [terms][R][4 D] bf16 of n, scale [R * 4]; post / y null: no apply
int qwen_hc_norm_p(void* X, const void* post, const void* y, const void* w1, void* planes, void* scale, int R, int terms, cudaStream_t st)
{
    return qwen_dispatch([&](auto m) {
        using M = decltype(m);
        const int64_t plane = (int64_t) R * qhc::H * M::D;
        auto go = [&](auto kern) {
            kern<<<R * qhc::H, 256, 0, st>>>((float*) X, (const float*) post, (const float*) y, (const float*) w1, (__nv_bfloat16*) planes, plane, (float*) scale);
        };
        if (terms == 1) go(qhc::norm_p_kernel<M, 1>); else if (terms == 2) go(qhc::norm_p_kernel<M, 2>); else if (terms == 3) go(qhc::norm_p_kernel<M, 3>);
        else return (int) cudaErrorInvalidValue;
        return (int) cudaGetLastError();
    });
}
int qwen_hc_mix2x(const void* g, const void* X, const void* scale, const void* w1, void* mixed, int R, cudaStream_t st)
{
    return qwen_dispatch([&](auto m) {
        using M = decltype(m);
        qhc::mix2x_kernel<M><<<(R * M::D + 255) / 256, 256, 0, st>>>((const float*) g, (const float*) X, (const float*) scale, (const float*) w1,
                                                                     (float*) mixed, R);
        return (int) cudaGetLastError();
    });
}

}
