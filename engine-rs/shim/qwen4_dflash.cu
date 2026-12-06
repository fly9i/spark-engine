// SPDX-License-Identifier: MIT
// Qwen4-35B-A3B DFlash2 drafter CUDA kernels (5-layer Qwen3, D=2048, HQ=16, HK=2, HD=128,
// sliding_window=2048, causal block-8, dynamic grouped conv G=128/GS=16/K=2, selector R=256/K=16).
#include <cuda_bf16.h>
#include <cstdint>
#include <cfloat>
#include <cmath>

namespace q4df {

constexpr int D = 2048, HQ = 16, HK = 2, GQA = HQ / HK, HD = 128, WIN = 2048;
constexpr int CONV_G = 128, CONV_GS = 16;
constexpr int SEL_R = 256, SEL_K = 16;
constexpr int ATTN_U = 8;   // attn_kernel: keys in flight per warp

__device__ double df_inv_freq[HD / 2];

__global__ void df_rope_init_kernel()
{
    int i = threadIdx.x;
    if (i < HD / 2) df_inv_freq[i] = exp(-(2.0 * i / HD) * log(1e7));
}

__device__ __forceinline__ float warp_sum(float v)
{
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}

// Plain RMSNorm (NO +1, eps=1e-6): x [R, D] f32 -> out [R, D] f32, optional residual add:
// if res_in != null: sum = x + res_in, written to res_out, normalized into out.
__global__ __launch_bounds__(256) void rmsnorm_kernel(const float* __restrict__ x, const float* __restrict__ res_in,
                                                      const __nv_bfloat16* __restrict__ w, float* __restrict__ out,
                                                      float* __restrict__ res_out, int D_dim)
{
    __shared__ float red[8];
    int r = blockIdx.x;
    const float* xr = x + (int64_t) r * D_dim;
    const float* rr = res_in ? res_in + (int64_t) r * D_dim : nullptr;
    float* ro = res_out ? res_out + (int64_t) r * D_dim : nullptr;
    float* o = out + (int64_t) r * D_dim;
    float ss = 0.f;
    for (int i = threadIdx.x; i < D_dim; i += 256)
    {
        float v = rr ? (xr[i] + rr[i]) : xr[i];
        if (ro) ro[i] = v;
        ss += v * v;
    }
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, m);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    float t = 0.f;
    for (int i = 0; i < 8; ++i) t += red[i];
    float sc = rsqrtf(t / D_dim + 1e-6f);
    for (int i = threadIdx.x; i < D_dim; i += 256)
    {
        float v = ro ? ro[i] : xr[i];
        o[i] = v * sc * __bfloat162float(w[i]);
    }
}

// Per-head plain RMSNorm (128 dims, eps=1e-6) + full 128-dim NeoX RoPE (pairs (i, i+64)) -> BF16
// pos0_dev: device int[1]; row r uses position (*pos0_dev) + r.
__global__ __launch_bounds__(256) void head_norm_rope_kernel(const float* __restrict__ x, const __nv_bfloat16* __restrict__ w,
                                                             const int* __restrict__ pos0_dev, __nv_bfloat16* __restrict__ out,
                                                             int R, int heads)
{
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (warp >= R * heads) return;
    int r = warp / heads, h = warp % heads;
    int pos = *pos0_dev + r;
    const float* src = x + ((int64_t) r * heads + h) * HD;
    float a0 = src[lane], a1 = src[lane + 32], b0 = src[lane + 64], b1 = src[lane + 96];
    float ss = warp_sum(a0 * a0 + a1 * a1 + b0 * b0 + b1 * b1);
    float sc = rsqrtf(ss / HD + 1e-6f);
    a0 *= sc * __bfloat162float(w[lane]);
    a1 *= sc * __bfloat162float(w[lane + 32]);
    b0 *= sc * __bfloat162float(w[lane + 64]);
    b1 *= sc * __bfloat162float(w[lane + 96]);
    float c0, s0, c1, s1;
    sincosf((float) ((double) pos * df_inv_freq[lane]), &s0, &c0);
    sincosf((float) ((double) pos * df_inv_freq[lane + 32]), &s1, &c1);
    __nv_bfloat16* dst = out + ((int64_t) r * heads + h) * HD;
    dst[lane]      = __float2bfloat16_rn(a0 * c0 - b0 * s0);
    dst[lane + 64] = __float2bfloat16_rn(b0 * c0 + a0 * s0);
    dst[lane + 32] = __float2bfloat16_rn(a1 * c1 - b1 * s1);
    dst[lane + 96] = __float2bfloat16_rn(b1 * c1 + a1 * s1);
}

// Write n rows of K, V [n, HK, HD] bf16 into sliding-window ring [WIN, HK, HD] bf16 at meta = [ctx_len, ring_start]
// and update meta in place (if update_meta != 0).
__global__ void kv_append_kernel(const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ v,
                                 __nv_bfloat16* __restrict__ ck, __nv_bfloat16* __restrict__ cv,
                                 int* __restrict__ meta, int n, int max_n)
{
    int actual_n = max_n > 0 ? min(n, max_n) : n;
    int len = meta[0], start = meta[1];
    int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t) actual_n * HK * HD;
    if (idx < total)
    {
        int r = (int) (idx / (HK * HD));
        int rem = (int) (idx % (HK * HD));
        int dst_pos = (start + len + r) % WIN;
        ck[(int64_t) dst_pos * HK * HD + rem] = k[idx];
        cv[(int64_t) dst_pos * HK * HD + rem] = v[idx];
    }
}

__global__ void kv_meta_advance_kernel(int* __restrict__ meta, const int* __restrict__ n_dev, int n_const)
{
    if (threadIdx.x != 0) return;
    int add = n_dev ? *n_dev : n_const;
    if (add <= 0) return;
    int len = meta[0], start = meta[1];
    int nl = len + add;
    if (nl > WIN)
    {
        start = (start + (nl - WIN)) % WIN;
        nl = WIN;
    }
    meta[0] = nl;
    meta[1] = start;
}

// Causal 2-tap block-local dynamic grouped conv:
// delta [R, 2, 2, 128] f32 (side, tap, group), base [2, 2, 2048] bf16 (side, tap, c)
__global__ void conv_kernel(const float* __restrict__ x, const float* __restrict__ delta,
                            const __nv_bfloat16* __restrict__ base, int side, float* __restrict__ out, int R)
{
    int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (int64_t) R * D) return;
    int r = (int) (idx / D), c = (int) (idx % D), g = c / CONV_GS;
    float w0 = __bfloat162float(base[((int64_t) side * 2 + 0) * D + c]) + delta[((int64_t) r * 4 + side * 2 + 0) * CONV_G + g];
    float w1 = __bfloat162float(base[((int64_t) side * 2 + 1) * D + c]) + delta[((int64_t) r * 4 + side * 2 + 1) * CONV_G + g];
    float cur = x[idx];
    float prev = r > 0 ? x[(int64_t) (r - 1) * D + c] : 0.f;
    out[idx] = w0 * cur + w1 * prev;
}

// Causal sliding-window attention for DFlash2 block of n <= 8 rows.
// Grid (n, HQ), 256 threads (8 warps split the context KV length, warp 0 combines).
__global__ __launch_bounds__(256) void attn_kernel(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ ck, const __nv_bfloat16* __restrict__ cv,
    const __nv_bfloat16* __restrict__ bk, const __nv_bfloat16* __restrict__ bv,
    const int* __restrict__ meta, float* __restrict__ out, int n)
{
    __shared__ float sm_m[8], sm_l[8], sm_o[8][HD];
    int r = blockIdx.x, h = blockIdx.y, kh = h / GQA;
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int ctx_len = meta[0], ring_start = meta[1];
    // causal over context ++ block rows 0..r, limited to the trained sliding window (HF: keys in (pos - WIN, pos]): once
    // the ring is full, row r skips the r + 1 oldest ring entries; t is the logical ring order, so the ring index holds
    int total = ctx_len + r + 1, skip = max(0, total - WIN);

    const __nv_bfloat16* qr = q + ((int64_t) r * HQ + h) * HD;
    float qv[4];
    {
        uint2 uq = *reinterpret_cast<const uint2*>(qr + lane * 4);
        float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uq.x));
        float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uq.y));
        qv[0] = f0.x * 0.08838834764831845f; qv[1] = f0.y * 0.08838834764831845f;
        qv[2] = f1.x * 0.08838834764831845f; qv[3] = f1.y * 0.08838834764831845f;
    }

    // Warp w folds keys skip + w + 8j in j order (the online softmax is order-dependent: this partition and order fix
    // the output bits). ATTN_U keys per step: their K / V loads and score butterflies (same xor order as warp_sum) are
    // independent and overlap, only the fold is serial. One key per step was load-latency-bound once the window filled
    // (propose 2.2 -> 3.3 ms per round from short to 16K+ context; now 2.1 -> 2.35-2.55).
    float m = -FLT_MAX, l = 0.f, acc[4] = {};
    for (int t0 = skip + warp; t0 < total; t0 += 8 * ATTN_U)
    {
        uint2 uk[ATTN_U], uv[ATTN_U];
        #pragma unroll
        for (int j = 0; j < ATTN_U; ++j)
        {
            int t = t0 + 8 * j;
            if (t >= total) break;
            const __nv_bfloat16* kr;
            const __nv_bfloat16* vr;
            if (t < ctx_len)
            {
                int pos = (ring_start + t) % WIN;
                kr = ck + ((int64_t) pos * HK + kh) * HD;
                vr = cv + ((int64_t) pos * HK + kh) * HD;
            }
            else
            {
                int br = t - ctx_len;
                kr = bk + ((int64_t) br * HK + kh) * HD;
                vr = bv + ((int64_t) br * HK + kh) * HD;
            }
            uk[j] = __ldg(reinterpret_cast<const uint2*>(kr + lane * 4));
            uv[j] = __ldg(reinterpret_cast<const uint2*>(vr + lane * 4));
        }
        float s[ATTN_U] = {};
        #pragma unroll
        for (int j = 0; j < ATTN_U; ++j)
        {
            if (t0 + 8 * j >= total) break;
            float2 k0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uk[j].x));
            float2 k1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uk[j].y));
            s[j] = qv[0] * k0.x + qv[1] * k0.y + qv[2] * k1.x + qv[3] * k1.y;
        }
        #pragma unroll
        for (int i = 16; i > 0; i >>= 1)
        {
            #pragma unroll
            for (int j = 0; j < ATTN_U; ++j) s[j] += __shfl_xor_sync(0xffffffffu, s[j], i);
        }
        #pragma unroll
        for (int j = 0; j < ATTN_U; ++j)
        {
            if (t0 + 8 * j >= total) break;
            float mn = fmaxf(m, s[j]), corr = (m == -FLT_MAX) ? 0.f : __expf(m - mn), p = __expf(s[j] - mn);
            l = l * corr + p;
            float2 v0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uv[j].x));
            float2 v1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uv[j].y));
            acc[0] = acc[0] * corr + p * v0.x;
            acc[1] = acc[1] * corr + p * v0.y;
            acc[2] = acc[2] * corr + p * v1.x;
            acc[3] = acc[3] * corr + p * v1.y;
            m = mn;
        }
    }
    if (lane == 0) { sm_m[warp] = m; sm_l[warp] = l; }
    #pragma unroll
    for (int i = 0; i < 4; ++i) sm_o[warp][lane * 4 + i] = acc[i];
    __syncthreads();
    if (warp == 0)
    {
        float M = sm_m[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) M = fmaxf(M, sm_m[w]);
        float L = 0.f, A[4] = {};
        #pragma unroll
        for (int w = 0; w < 8; ++w)
        {
            if (sm_l[w] == 0.f) continue;
            float alpha = __expf(sm_m[w] - M);
            L += alpha * sm_l[w];
            #pragma unroll
            for (int i = 0; i < 4; ++i) A[i] += alpha * sm_o[w][lane * 4 + i];
        }
        float invL = L > 0.f ? (1.0f / L) : 0.f;
        float* dst = out + ((int64_t) r * HQ + h) * HD;
        #pragma unroll
        for (int i = 0; i < 4; ++i) dst[lane * 4 + i] = A[i] * invL;
    }
}

// Greedy selector lattice walk over n_slots (1..7): 1 block of 16 warps (512 threads, 1 warp per candidate k=0..15).
__global__ __launch_bounds__(512) void selector_walk_kernel(
    const float* __restrict__ unary, const int64_t* __restrict__ ids, const float* __restrict__ gate,
    const __nv_bfloat16* __restrict__ pred, const __nv_bfloat16* __restrict__ succ,
    const int64_t* __restrict__ anchor_dev, int64_t* __restrict__ out_tokens, int n_slots)
{
    __shared__ float sc[SEL_K];
    __shared__ int64_t cur_pred;
    int k = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (threadIdx.x == 0) cur_pred = *anchor_dev;
    __syncthreads();
    for (int p = 0; p < n_slots; ++p)
    {
        int64_t a = cur_pred;
        int64_t c = ids[(int64_t) p * SEL_K + k];
        const __nv_bfloat16* pa = pred + a * SEL_R;
        const __nv_bfloat16* sb = succ + c * SEL_R;
        const float* gp = gate + (int64_t) p * SEL_R;
        float dot = 0.f;
        #pragma unroll
        for (int i = 0; i < 8; ++i)
        {
            int d = lane + 32 * i;
            dot += (__bfloat162float(pa[d]) * gp[d]) * __bfloat162float(sb[d]);
        }
        dot = warp_sum(dot);
        if (lane == 0) sc[k] = unary[(int64_t) p * SEL_K + k] + dot;
        __syncthreads();
        if (threadIdx.x == 0)
        {
            int best = 0;
            float best_s = sc[0];
            for (int j = 1; j < SEL_K; ++j)
            {
                if (sc[j] > best_s) { best_s = sc[j]; best = j; }
            }
            int64_t tok = ids[(int64_t) p * SEL_K + best];
            out_tokens[p] = tok;
            cur_pred = tok;
        }
        __syncthreads();
    }
}

// Exact 2-stage TopK-16 over [R, V] F32 (replaces PyTorch topk ~0.9ms -> ~0.04ms).
// Stage 1: each block covers 2048 elements (256 threads x 8 regs), extracts exact top-16.
__global__ __launch_bounds__(256) void topk16_stage1_kernel(
    const float* __restrict__ logits, int V, int chunks,
    float* __restrict__ part_val, int* __restrict__ part_id)
{
    __shared__ float sm_v[8];
    __shared__ int sm_i[8], sm_win;
    int b = blockIdx.x, r = blockIdx.y;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const float* row = logits + (int64_t) r * V;
    int base = b * 2048;
    float v[8];
    int id[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i)
    {
        int idx = base + i * 256 + tid;
        if (idx < V) { v[i] = row[idx]; id[i] = idx; }
        else { v[i] = -FLT_MAX; id[i] = 0x7fffffff; }
    }
    int64_t out_off = ((int64_t) r * chunks + b) * SEL_K;
    for (int t = 0; t < SEL_K; ++t)
    {
        float bv = v[0];
        int bi = id[0], bslot = 0;
        #pragma unroll
        for (int i = 1; i < 8; ++i)
        {
            if (v[i] > bv || (v[i] == bv && id[i] < bi)) { bv = v[i]; bi = id[i]; bslot = i; }
        }
        int my_bi = bi;
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1)
        {
            float ov = __shfl_xor_sync(0xffffffffu, bv, m);
            int oi = __shfl_xor_sync(0xffffffffu, bi, m);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { sm_v[warp] = bv; sm_i[warp] = bi; }
        __syncthreads();
        if (tid == 0)
        {
            float wv = sm_v[0];
            int wi = sm_i[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w)
            {
                if (sm_v[w] > wv || (sm_v[w] == wv && sm_i[w] < wi)) { wv = sm_v[w]; wi = sm_i[w]; }
            }
            sm_win = wi;
            part_val[out_off + t] = wv;
            part_id[out_off + t] = wi;
        }
        __syncthreads();
        if (my_bi == sm_win) v[bslot] = -FLT_MAX;
    }
}

__global__ __launch_bounds__(256) void topk16_stage2_kernel(
    const float* __restrict__ part_val, const int* __restrict__ part_id, int N,
    float* __restrict__ out_val, int64_t* __restrict__ out_id)
{
    __shared__ float sm_v[8];
    __shared__ int sm_i[8], sm_win;
    int r = blockIdx.x;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const float* pv = part_val + (int64_t) r * N;
    const int* pi = part_id + (int64_t) r * N;
    float v[8];
    int id[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i)
    {
        int idx = i * 256 + tid;
        if (idx < N) { v[i] = pv[idx]; id[i] = pi[idx]; }
        else { v[i] = -FLT_MAX; id[i] = 0x7fffffff; }
    }
    int64_t out_off = (int64_t) r * SEL_K;
    for (int t = 0; t < SEL_K; ++t)
    {
        float bv = v[0];
        int bi = id[0], bslot = 0;
        #pragma unroll
        for (int i = 1; i < 8; ++i)
        {
            if (v[i] > bv || (v[i] == bv && id[i] < bi)) { bv = v[i]; bi = id[i]; bslot = i; }
        }
        int my_bi = bi;
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1)
        {
            float ov = __shfl_xor_sync(0xffffffffu, bv, m);
            int oi = __shfl_xor_sync(0xffffffffu, bi, m);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { sm_v[warp] = bv; sm_i[warp] = bi; }
        __syncthreads();
        if (tid == 0)
        {
            float wv = sm_v[0];
            int wi = sm_i[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w)
            {
                if (sm_v[w] > wv || (sm_v[w] == wv && sm_i[w] < wi)) { wv = sm_v[w]; wi = sm_i[w]; }
            }
            sm_win = wi;
            out_val[out_off + t] = wv;
            out_id[out_off + t] = (int64_t) wi;
        }
        __syncthreads();
        if (my_bi == sm_win) v[bslot] = -FLT_MAX;
    }
}

}  // namespace q4df

extern "C" {

static void q4_df_rope_init(cudaStream_t st)
{
    static bool done = false;
    if (done) return;
    q4df::df_rope_init_kernel<<<1, 64, 0, st>>>();
    cudaStreamSynchronize(st);
    done = true;
}

int qwen4_df_rmsnorm(const void* x, const void* res_in, const void* w, void* out, void* res_out, int R, int D_dim, cudaStream_t st)
{
    q4df::rmsnorm_kernel<<<R, 256, 0, st>>>((const float*) x, (const float*) res_in, (const __nv_bfloat16*) w,
                                            (float*) out, (float*) res_out, D_dim);
    return (int) cudaGetLastError();
}

int qwen4_df_head_norm_rope(const void* x, const void* w, const void* pos0_dev, void* out, int R, int heads, cudaStream_t st)
{
    q4_df_rope_init(st);
    int warps = R * heads;
    q4df::head_norm_rope_kernel<<<(warps * 32 + 255) / 256, 256, 0, st>>>(
        (const float*) x, (const __nv_bfloat16*) w, (const int*) pos0_dev, (__nv_bfloat16*) out, R, heads);
    return (int) cudaGetLastError();
}

int qwen4_df_kv_append(const void* k, const void* v, void* ck, void* cv, void* meta, int n, cudaStream_t st)
{
    int64_t total = (int64_t) n * q4df::HK * q4df::HD;
    q4df::kv_append_kernel<<<(unsigned) ((total + 255) / 256), 256, 0, st>>>(
        (const __nv_bfloat16*) k, (const __nv_bfloat16*) v, (__nv_bfloat16*) ck, (__nv_bfloat16*) cv, (int*) meta, n, 0);
    return (int) cudaGetLastError();
}

int qwen4_df_kv_advance(void* meta, const void* n_dev, int n_const, cudaStream_t st)
{
    q4df::kv_meta_advance_kernel<<<1, 1, 0, st>>>((int*) meta, (const int*) n_dev, n_const);
    return (int) cudaGetLastError();
}

int qwen4_df_conv(const void* x, const void* delta, const void* base, int side, void* out, int R, cudaStream_t st)
{
    int64_t total = (int64_t) R * q4df::D;
    q4df::conv_kernel<<<(unsigned) ((total + 255) / 256), 256, 0, st>>>(
        (const float*) x, (const float*) delta, (const __nv_bfloat16*) base, side, (float*) out, R);
    return (int) cudaGetLastError();
}

int qwen4_df_attn(const void* q, const void* ck, const void* cv, const void* bk, const void* bv,
                  const void* meta, void* out, int n, cudaStream_t st)
{
    q4df::attn_kernel<<<dim3(n, q4df::HQ), 256, 0, st>>>(
        (const __nv_bfloat16*) q, (const __nv_bfloat16*) ck, (const __nv_bfloat16*) cv,
        (const __nv_bfloat16*) bk, (const __nv_bfloat16*) bv, (const int*) meta, (float*) out, n);
    return (int) cudaGetLastError();
}

int qwen4_df_selector(const void* unary, const void* ids, const void* gate, const void* pred, const void* succ,
                      const void* anchor_dev, void* out_tokens, int n_slots, cudaStream_t st)
{
    q4df::selector_walk_kernel<<<1, 512, 0, st>>>(
        (const float*) unary, (const int64_t*) ids, (const float*) gate,
        (const __nv_bfloat16*) pred, (const __nv_bfloat16*) succ,
        (const int64_t*) anchor_dev, (int64_t*) out_tokens, n_slots);
    return (int) cudaGetLastError();
}

int qwen4_df_topk16(const void* logits, int R, int V, void* part_val, void* part_id,
                    void* out_val, void* out_id, cudaStream_t st)
{
    int chunks = (V + 2047) / 2048;
    q4df::topk16_stage1_kernel<<<dim3(chunks, R), 256, 0, st>>>(
        (const float*) logits, V, chunks, (float*) part_val, (int*) part_id);
    q4df::topk16_stage2_kernel<<<R, 256, 0, st>>>(
        (const float*) part_val, (const int*) part_id, chunks * q4df::SEL_K, (float*) out_val, (int64_t*) out_id);
    return (int) cudaGetLastError();
}

}
