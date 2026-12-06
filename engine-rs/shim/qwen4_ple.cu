// SPDX-License-Identifier: MIT
// Qwen4-35B-A3B PLE (Per-Layer N-gram Embedding, layer 1 only, FP8 E4M3 table):
//   emb[r] = fp8_e4m3(packed[r, 16, 128]) * weight_scale        [R, 2048] fp32
//   key = GroupRMS(emb @ key_proj^T) * (1+nk)                   [R, 4, 2048]
//   value = emb @ value_proj^T                                  [R, 2048]
//   query = GroupRMS(X) * (1+nq)                                [R, 4, 2048]
//   d_s = key_s . query_s / sqrt(2048); gate_s = sigmoid(sign(d) * sqrt(max(|d|, 1e-6)))
//   gated_s = gate_s * value; nrm = GroupRMS(gated) * (1+nc)    [R, 8192]
//   X += gated + silu(w0 nrm[t-9] + w1 nrm[t-6] + w2 nrm[t-3] + w3 nrm[t])
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>

namespace q4ple {

constexpr int H = 4, D = 2048, F = H * D, WIN = 9;

// packed [R * 16, 128] FP8 E4M3 bytes -> emb [R, 2048] fp32
__global__ void decode_fp8_kernel(const uint8_t* __restrict__ packed, float weight_scale, float* __restrict__ emb, int R)
{
    int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t) R * D;
    if (i >= total) return;
    __nv_fp8_e4m3 v;
    v.__x = packed[i];
    emb[i] = (float) v * weight_scale;
}

__device__ __forceinline__ float block_sum(float v, float* red)
{
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    float s = 0.f;
    for (int i = 0; i < (int) (blockDim.x >> 5); ++i) s += red[i];
    return s;
}

// grid (R, 4 streams), 256 threads. gated [R, 4, 2048], nrm [R, 8192].
__global__ __launch_bounds__(256) void gate_kernel(const float* __restrict__ X, const float* __restrict__ key,
                                                   const float* __restrict__ value, const float* __restrict__ nk1,
                                                   const float* __restrict__ nq1, const float* __restrict__ nc1,
                                                   float* __restrict__ gated, float* __restrict__ nrm)
{
    __shared__ float red[8];
    int r = blockIdx.x, s = blockIdx.y;
    const float* x = X + ((int64_t) r * H + s) * D;
    const float* k = key + ((int64_t) r * H + s) * D;
    const float* v = value + (int64_t) r * D;
    float sx = 0.f, sk = 0.f;
    for (int i = threadIdx.x; i < D; i += 256) { sx += x[i] * x[i]; sk += k[i] * k[i]; }
    float ix = rsqrtf(block_sum(sx, red) / D + 1e-6f);
    float ik = rsqrtf(block_sum(sk, red) / D + 1e-6f);
    float dot = 0.f;
    for (int i = threadIdx.x; i < D; i += 256)
        dot += (k[i] * ik * nk1[s * D + i]) * (x[i] * ix * nq1[s * D + i]);
    float d = block_sum(dot, red) * 0.02209708691207961f;           // 1 / sqrt(2048)
    float sg = d > 0.f ? 1.f : (d < 0.f ? -1.f : 0.f);
    float gate = 1.0f / (1.0f + __expf(-sg * sqrtf(fmaxf(fabsf(d), 1e-6f))));
    float sv = 0.f;
    for (int i = threadIdx.x; i < D; i += 256) { float g = gate * v[i]; gated[((int64_t) r * H + s) * D + i] = g; sv += g * g; }
    float iv = rsqrtf(block_sum(sv, red) / D + 1e-6f);
    for (int i = threadIdx.x; i < D; i += 256)
        nrm[(int64_t) r * F + s * D + i] = gated[((int64_t) r * H + s) * D + i] * iv * nc1[s * D + i];
}

// X[r][c] += gated[r][c] + silu(conv) over history = window (9 rows, oldest first) ++ nrm rows.
// conv_w: BF16 [8192, 4].
__global__ void conv_add_kernel(float* __restrict__ X, const float* __restrict__ gated, const float* __restrict__ nrm,
                                const float* __restrict__ win, const __nv_bfloat16* __restrict__ w, int R)
{
    int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t) R * F) return;
    int r = i / F, c = i % F;
    auto hist = [&](int t) -> float { return t < WIN ? win[(int64_t) t * F + c] : nrm[(int64_t) (t - WIN) * F + c]; };
    int t = r + WIN;
    float conv = __bfloat162float(w[c * 4 + 0]) * hist(t - 9) + __bfloat162float(w[c * 4 + 1]) * hist(t - 6)
               + __bfloat162float(w[c * 4 + 2]) * hist(t - 3) + __bfloat162float(w[c * 4 + 3]) * hist(t);
    X[i] += gated[i] + conv / (1.0f + __expf(-conv));
}

// window <- last 9 of (window ++ nrm[0..n)): only rows n - 9.. can survive, so a prefill chunk reads 9 rows per channel
// instead of all n (a pure selection: bitwise equal)
__global__ void commit_kernel(float* __restrict__ win, const float* __restrict__ nrm, int n, const int* __restrict__ nd)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (nd) n = min(max(*nd, 0), n);
    if (c >= F || n <= 0) return;
    float h[WIN];
    #pragma unroll
    for (int t = 0; t < WIN; ++t) h[t] = win[(int64_t) t * F + c];
    for (int t = max(n - WIN, 0); t < n; ++t)
    {
        #pragma unroll
        for (int q = 0; q < WIN - 1; ++q) h[q] = h[q + 1];
        h[WIN - 1] = nrm[(int64_t) t * F + c];
    }
    #pragma unroll
    for (int t = 0; t < WIN; ++t) win[(int64_t) t * F + c] = h[t];
}

}  // namespace q4ple

extern "C" {

int qwen4_ple_decode_fp8(const void* packed, float weight_scale, void* emb, int R, cudaStream_t st)
{
    int64_t n = (int64_t) R * q4ple::D;
    q4ple::decode_fp8_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, st>>>((const uint8_t*) packed, weight_scale, (float*) emb, R);
    return (int) cudaGetLastError();
}

int qwen4_ple_apply(void* X, const void* key, const void* value, const void* nk1, const void* nq1, const void* nc1,
                    const void* conv_w, const void* win, void* gated, void* nrm, int R, cudaStream_t st)
{
    q4ple::gate_kernel<<<dim3(R, q4ple::H), 256, 0, st>>>((const float*) X, (const float*) key, (const float*) value,
                                                          (const float*) nk1, (const float*) nq1, (const float*) nc1,
                                                          (float*) gated, (float*) nrm);
    int64_t n = (int64_t) R * q4ple::F;
    q4ple::conv_add_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, st>>>((float*) X, (const float*) gated, (const float*) nrm,
                                                                         (const float*) win, (const __nv_bfloat16*) conv_w, R);
    return (int) cudaGetLastError();
}

int qwen4_ple_commit(void* win, const void* nrm, int n, const int* nd, cudaStream_t st)
{
    q4ple::commit_kernel<<<(q4ple::F + 255) / 256, 256, 0, st>>>((float*) win, (const float*) nrm, n, nd);
    return (int) cudaGetLastError();
}

}
