// M9 stage C: Qwen4 gated-residual hyper-connections with EXL3 (trellis) down / up weights, decode / verify rows (R <= 64).
// Semantics of the BF16 v2 path (qwen_hc.cu norm / mid2 / mix2 around the down and up linears), the linears as the EXL3
// decode linear (had_in + gemv + finish, qwen_exl3.cuh); five launches per site:
//   1 norm:  [X += post * y;] n = RMSNorm_per_stream(X) * w1 (fp32, as apply_norm_kernel / norm_kernel, bitwise),
//            xh = fp16(had128(n * suh_down)) (as had_in_kernel on n, bitwise), inject partial dots injp[r][s][j] =
//            sum over stream s of n * W_inject[j] (BF16 inject rows [4, 4D] stay BF16; fixed order)
//   2 gemv:  part_down [S, R, RK] = xh @ inner_down (qwen_exl3_gemv)
//   3 mid:   d = had128(sum_s part) * svh_down (as finish_row), t = silu(d / 4) (as mid2_kernel), xh2 = fp16(had128(t *
//            suh_up)) (as had_in_kernel on t); post[r][j] = 2 sigmoid((sum_s injp[r][s][j]) / 4)
//   4 gemv:  part_up [S, R, 4D] = xh2 @ inner_up
//   5 upmix: g = had128(sum_s part_up) * svh_up (as finish_row), mixed = mean_s sigmoid(g[s]) * n[s] (as mix2_kernel)
// The only value not bitwise equal to the unfused EXL3 form (Linear fwd + mid2 + mix2) is post: the inject dot order.
// Qwen4 only (the kernels are instantiated for qdims::Q4; other variants return -1).
// fwht128 is a copy of qexl3::fwht128 (qwen_exl3.cuh is not included: its static kernels would get a second instance in
// this object, which changes the SASS comparison of the existing EXL3 kernels).
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>
#include "qwen_dims.cuh"

namespace qhcx {

constexpr int H = 4;
using M = qdims::Q4;
constexpr int D = M::D, F = H * D, RK = M::HC_RK;
static_assert(D % 128 == 0 && RK % 128 == 0, "128-blocks");

// In-place normalized Walsh-Hadamard over 128 values held 4 per lane (lane l: elements 4l..4l+3); as qexl3::fwht128.
__device__ __forceinline__ void fwht128(float* v, int lane)
{
    float a0 = v[0] + v[1], a1 = v[0] - v[1], a2 = v[2] + v[3], a3 = v[2] - v[3];
    v[0] = a0 + a2; v[1] = a1 + a3; v[2] = a0 - a2; v[3] = a1 - a3;
    #pragma unroll
    for (int m = 1; m < 32; m <<= 1)
    {
        bool upper = lane & m;
        #pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            float o = __shfl_xor_sync(0xffffffffu, v[i], m);
            v[i] = upper ? o - v[i] : v[i] + o;
        }
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] *= 0.08838834764831845f;
}

__device__ __forceinline__ float wsum(float v)
{
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}

// grid R * H blocks of NT threads (one per row and stream); post / y null: no apply; winj null: no inject.
// The sum of squares runs on threads 0..255 with the loop of apply_norm_kernel / norm_kernel (n bitwise equal to theirs); n is
// staged in shared memory for the input transform; all NT threads share the n / inject pass.
constexpr int NT = 512;
__global__ __launch_bounds__(NT) void norm_kernel(float* __restrict__ X, const float* __restrict__ post, const float* __restrict__ y,
                                                  const float* __restrict__ w1, const half* __restrict__ suh,
                                                  const __nv_bfloat16* __restrict__ winj, float* __restrict__ n,
                                                  half* __restrict__ xh, float* __restrict__ injp)
{
    __shared__ float red[8];
    __shared__ float red4[NT / 32][4];
    __shared__ float ns[D];
    const int rs = blockIdx.x, r = rs / H, s = rs % H;
    float* x = X + (int64_t) rs * D;
    if (threadIdx.x < 256)
    {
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
    }
    __syncthreads();
    float t = 0.f;
    for (int i = 0; i < 8; ++i) t += red[i];
    const float sc = rsqrtf(t / D + 1e-6f);
    float* nr = n + (int64_t) rs * D;
    float a[4] = {0.f, 0.f, 0.f, 0.f};
    for (int i = threadIdx.x; i < D; i += NT)
    {
        const float v = x[i] * sc * w1[s * D + i];
        nr[i] = v;
        ns[i] = v;
        if (winj)
            #pragma unroll
            for (int j = 0; j < 4; ++j) a[j] += v * __bfloat162float(winj[(int64_t) j * F + s * D + i]);
    }
    if (winj)
    {
        #pragma unroll
        for (int j = 0; j < 4; ++j) a[j] = wsum(a[j]);
        if ((threadIdx.x & 31) == 0)
            #pragma unroll
            for (int j = 0; j < 4; ++j) red4[threadIdx.x >> 5][j] = a[j];
    }
    __syncthreads();
    if (winj && threadIdx.x < 4)
    {
        float v = 0.f;
        for (int w = 0; w < NT / 32; ++w) v += red4[w][threadIdx.x];
        injp[(r * H + s) * 4 + threadIdx.x] = v;
    }
    // had_in of the down linear on this stream's D values (D / 128 blocks over the warps)
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int kb = warp; kb < D / 128; kb += NT / 32)
    {
        float v[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            const int k = kb * 128 + lane * 4 + i;
            v[i] = ns[k] * __half2float(suh[s * D + k]);
        }
        fwht128(v, lane);
        #pragma unroll
        for (int i = 0; i < 4; ++i) xh[(int64_t) r * F + s * D + kb * 128 + lane * 4 + i] = __float2half_rn(v[i]);
    }
}

// grid R blocks of RK / 4 threads (one warp per 128-block of the rank)
__global__ void mid_kernel(const float* __restrict__ part, int S, const half* __restrict__ svh, const half* __restrict__ suh2,
                           const float* __restrict__ injp, half* __restrict__ xh2, float* __restrict__ post, int R, int inject)
{
    const int r = blockIdx.x, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float v[4] = {};
    for (int sl = 0; sl < S; ++sl)
        #pragma unroll
        for (int i = 0; i < 4; ++i) v[i] += part[((int64_t) sl * R + r) * RK + w * 128 + lane * 4 + i];
    fwht128(v, lane);
    float u[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        const int k = w * 128 + lane * 4 + i;
        const float d = v[i] * __half2float(svh[k]);
        const float a = d * 0.25f;
        const float t = a / (1.0f + __expf(-a));
        u[i] = t * __half2float(suh2[k]);
    }
    fwht128(u, lane);
    #pragma unroll
    for (int i = 0; i < 4; ++i) xh2[(int64_t) r * RK + w * 128 + lane * 4 + i] = __float2half_rn(u[i]);
    if (inject && w == 0 && lane < 4)
    {
        const float* ip = injp + r * H * 4 + lane;
        const float d = ((ip[0] + ip[4]) + ip[8]) + ip[12];
        post[r * H + lane] = 2.0f / (1.0f + __expf(-d * 0.25f));
    }
}

// one warp per (row, 128-block of D); blocks of 256
__global__ void upmix_kernel(const float* __restrict__ part, int S, const half* __restrict__ svh, const float* __restrict__ n,
                             float* __restrict__ mixed, int R)
{
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    constexpr int NB = D / 128;
    if (warp >= R * NB) return;
    const int r = warp / NB, b = warp % NB;
    float o[H][4];
    #pragma unroll
    for (int s = 0; s < H; ++s)
    {
        float v[4] = {};
        for (int sl = 0; sl < S; ++sl)
            #pragma unroll
            for (int i = 0; i < 4; ++i) v[i] += part[((int64_t) sl * R + r) * F + s * D + b * 128 + lane * 4 + i];
        fwht128(v, lane);
        #pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            const int k = s * D + b * 128 + lane * 4 + i;
            const float g = v[i] * __half2float(svh[k]);
            o[s][i] = n[(int64_t) r * F + k] / (1.0f + __expf(-g));
        }
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) mixed[(int64_t) r * D + b * 128 + lane * 4 + i] = ((o[0][i] + o[1][i]) + (o[2][i] + o[3][i])) * 0.25f;
}

}  // namespace qhcx

extern "C" {

int qwen_hcx_norm(void* X, const void* post, const void* y, const void* w1, const void* suh, const void* winj, void* n, void* xh,
                  void* injp, int R, cudaStream_t st)
{
    if (qdims::g_variant != qdims::Q4::VARIANT) return -1;
    qhcx::norm_kernel<<<R * qhcx::H, qhcx::NT, 0, st>>>((float*) X, (const float*) post, (const float*) y, (const float*) w1, (const half*) suh,
                                                   (const __nv_bfloat16*) winj, (float*) n, (half*) xh, (float*) injp);
    return (int) cudaGetLastError();
}
int qwen_hcx_mid(const void* part, int S, const void* svh, const void* suh2, const void* injp, void* xh2, void* post, int R, int inject,
                 cudaStream_t st)
{
    if (qdims::g_variant != qdims::Q4::VARIANT) return -1;
    qhcx::mid_kernel<<<R, qhcx::RK / 4, 0, st>>>((const float*) part, S, (const half*) svh, (const half*) suh2, (const float*) injp,
                                                 (half*) xh2, (float*) post, R, inject);
    return (int) cudaGetLastError();
}
int qwen_hcx_upmix(const void* part, int S, const void* svh, const void* n, void* mixed, int R, cudaStream_t st)
{
    if (qdims::g_variant != qdims::Q4::VARIANT) return -1;
    const int warps = R * (qhcx::D / 128);
    qhcx::upmix_kernel<<<(warps * 32 + 255) / 256, 256, 0, st>>>((const float*) part, S, (const half*) svh, (const float*) n,
                                                                 (float*) mixed, R);
    return (int) cudaGetLastError();
}

}
