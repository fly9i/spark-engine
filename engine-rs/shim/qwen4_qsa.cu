// SPDX-License-Identifier: MIT
// Qwen4-35B-A3B QSA (Qwen Sparse Attention): 16 q heads / 2 kv heads (GQA 8:1), head_dim 256,
// first 64 dims NeoX-rotated (theta 1e7, native 1M, no YaRN), Gemma RMSNorm (1 + w) on q and k,
// sigmoid output gate interleaved per head in q_proj ([q 256 | gate 256] x 16 = 8192).
// KV cache: FP8 E4M3 with one fp32 scale per (token, kv head).
// Indexer: 4 heads x 128 queries (Gemma norm + 64-dim RoPE), 1 raw key pooled per 4-token group
// (mean -> bf16 -> Gemma norm -> 64-dim RoPE at group's first position), scores sum_h relu(q_h . k_g) / sqrt(128).
// Row r of a chain sits at position pos0 + r; rows attend causally to the selected tokens.
// split_h2 / fp8x2 / mma16816 / attn_combine / okey / select2 are qwen_qsa.cu's (qqsa) line for line and attn_tcp / attn_fl /
// prep / pool the same kernels with GQA 8 instead of 12 (m16 rows 8..15 unused): mirror fixes in both files.
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cooperative_groups.h>
#include <cstdint>
#include <cfloat>
#include <cstdlib>
#include <cmath>

namespace q4qsa {

constexpr int HQ = 16, HK = 2, GQA = HQ / HK, D = 256, ROT = 64, IH = 4, ID = 128, RING = 32;
constexpr int SLOTS = HQ + HK + IH + 1;   // 16 + 2 + 4 + 1 = 23 warps per row
// shared-memory row stride of staged fp8 K / V rows (bytes): 256 + 16 keeps the 8 rows of a fragment load in distinct banks
constexpr int FL_LD = D + 16;

__device__ double inv_freq[ROT / 2];

__global__ void inv_freq_init_kernel()
{
    const int i = threadIdx.x;
    if (i < ROT / 2) inv_freq[i] = exp(-(2.0 * i / ROT) * log(1e7));
}

__device__ __forceinline__ void rope_pair(float& a, float& b, int pos, int i)
{
    double inv = inv_freq[i];
    float ang = (float) ((double) pos * inv);
    float c, s;
    sincosf(ang, &s, &c);
    float x1 = a, x2 = b;
    a = x1 * c - x2 * s;
    b = x2 * c + x1 * s;
}

// mRoPE position of token `tok` on axis a (as qwen_qsa.cu): the sequence's table for its multimodal prompt (mctl[0] tokens),
// else tok - mctl[1]. Reserved for vision input: the text-only engine passes no table (mctl null), so the position is tok.
__device__ __forceinline__ int rope_pos(int tok, int a, const int* __restrict__ mtab, const int* __restrict__ mctl)
{
    if (!mctl) return tok;
    return tok < mctl[0] ? mtab[(int64_t) tok * 3 + a] : tok - mctl[1];
}

__device__ __forceinline__ float warp_sum(float v)
{
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}

__device__ __forceinline__ float to_f32(float v) { return v; }
__device__ __forceinline__ float to_f32(__nv_bfloat16 v) { return __bfloat162float(v); }

// One warp per (row, head-slot): slots 0..15 q heads, 16..17 k heads, 18..21 indexer q heads, 22 raw idx key.
// qp [R, 8192] InT, kp/vp [R, 512], ip [R, 640].
template <typename InT>
__global__ __launch_bounds__(256) void prep_kernel(const InT* __restrict__ qp, int64_t ldq, const InT* __restrict__ kp, int64_t ldk,
                            const InT* __restrict__ vp, int64_t ldv, const InT* __restrict__ ip, int64_t ldi, int R, const int* __restrict__ pos0p,
                            const __nv_bfloat16* __restrict__ qn, const __nv_bfloat16* __restrict__ kn,
                            const __nv_bfloat16* __restrict__ iqn,
                            float* __restrict__ q, float* __restrict__ gate,
                            uint8_t* __restrict__ kc, float* __restrict__ ksc, uint8_t* __restrict__ vc, float* __restrict__ vsc,
                            float* __restrict__ qi, float* __restrict__ ring,
                            const int* __restrict__ mtab = nullptr, const int* __restrict__ mctl = nullptr)
{
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (warp >= R * SLOTS) return;
    const int pos0 = *pos0p;
    int r = warp / SLOTS, slot = warp % SLOTS, pos = pos0 + r;
    if (slot < HQ + HK)
    {
        bool isq = slot < HQ;
        int h = isq ? slot : slot - HQ;
        const InT* src = isq ? qp + (int64_t) r * ldq + h * 512 : kp + (int64_t) r * ldk + h * D;
        float v[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = to_f32(src[lane + 32 * i]);
        float ss = 0.f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) ss += v[i] * v[i];
        float inv = rsqrtf(warp_sum(ss) / D + 1e-6f);
        const __nv_bfloat16* w = isq ? qn : kn;
        #pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = v[i] * inv * (1.0f + __bfloat162float(w[lane + 32 * i]));
        rope_pair(v[0], v[1], rope_pos(pos, lane % 3, mtab, mctl), lane);
        if (isq)
        {
            float* dq = q + ((int64_t) r * HQ + h) * D;
            float* dg = gate + ((int64_t) r * HQ + h) * D;
            const InT* gs = src + D;
            #pragma unroll
            for (int i = 0; i < 8; ++i)
            {
                dq[lane + 32 * i] = v[i];
                dg[lane + 32 * i] = 1.0f / (1.0f + __expf(-to_f32(gs[lane + 32 * i])));
            }
        }
        else
        {
            const InT* vs = vp + (int64_t) r * ldv + h * D;
            float vv[8], ka = 0.f, va = 0.f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) { vv[i] = to_f32(vs[lane + 32 * i]); ka = fmaxf(ka, fabsf(v[i])); va = fmaxf(va, fabsf(vv[i])); }
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) { ka = fmaxf(ka, __shfl_xor_sync(0xffffffffu, ka, m)); va = fmaxf(va, __shfl_xor_sync(0xffffffffu, va, m)); }
            float kscale = ka > 0.f ? ka / 448.0f : 1.0f, vscale = va > 0.f ? va / 448.0f : 1.0f;
            int64_t row = ((int64_t) pos * HK + h);
            #pragma unroll
            for (int i = 0; i < 8; ++i)
            {
                kc[row * D + lane + 32 * i] = __nv_fp8_e4m3(v[i] / kscale).__x;
                vc[row * D + lane + 32 * i] = __nv_fp8_e4m3(vv[i] / vscale).__x;
            }
            if (lane == 0) { ksc[row] = kscale; vsc[row] = vscale; }
        }
    }
    else if (slot < HQ + HK + IH)
    {
        int h = slot - HQ - HK;
        const InT* src = ip + (int64_t) r * ldi + h * ID;
        float v[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = to_f32(src[lane + 32 * i]);
        float ss = 0.f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) ss += v[i] * v[i];
        float inv = rsqrtf(warp_sum(ss) / ID + 1e-6f);
        #pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = v[i] * inv * (1.0f + __bfloat162float(iqn[lane + 32 * i]));
        rope_pair(v[0], v[1], rope_pos(pos, lane % 3, mtab, mctl), lane);
        float* d = qi + ((int64_t) r * IH + h) * ID;
        #pragma unroll
        for (int i = 0; i < 4; ++i) d[lane + 32 * i] = v[i];
    }
    else if (r >= R - RING)       // the ring keeps the last RING positions (earlier rows would collide)
    {
        const InT* src = ip + (int64_t) r * ldi + IH * ID;
        float* d = ring + (pos % RING) * ID;
        #pragma unroll
        for (int i = 0; i < 4; ++i) d[lane + 32 * i] = to_f32(src[lane + 32 * i]);
    }
}

// For rows closing a 4-token group: pooled[g] = rope_{4g}(GemmaRMS(bf16(mean(raw 4g..4g+3)))) as bf16.
template <typename InT>
__global__ void pool_kernel(const float* __restrict__ ring, const InT* __restrict__ ip, int64_t ldi, int R, const int* __restrict__ pos0p,
                            const __nv_bfloat16* __restrict__ ikn, __nv_bfloat16* __restrict__ pooled,
                            const int* __restrict__ mtab = nullptr, const int* __restrict__ mctl = nullptr)
{
    int r = blockIdx.x, lane = threadIdx.x;
    const int pos0 = *pos0p;
    int pos = pos0 + r;
    if ((pos + 1) % 4) return;
    int g = pos / 4;
    float v[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        int e = lane + 32 * i;
        float s = 0.f;
        for (int t = 0; t < 4; ++t)
        {
            int tok = 4 * g + t;
            s += tok >= pos0 ? to_f32(ip[(int64_t) (tok - pos0) * ldi + IH * ID + e]) : ring[(tok % RING) * ID + e];
        }
        v[i] = __bfloat162float(__float2bfloat16(s * 0.25f));
    }
    float ss = 0.f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) ss += v[i] * v[i];
    float inv = rsqrtf(warp_sum(ss) / ID + 1e-6f);
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = v[i] * inv * (1.0f + __bfloat162float(ikn[lane + 32 * i]));
    rope_pair(v[0], v[1], rope_pos(4 * g, lane % 3, mtab, mctl), lane);
    #pragma unroll
    for (int i = 0; i < 4; ++i) pooled[(int64_t) g * ID + lane + 32 * i] = __float2bfloat16(v[i]);
}

// Split-K partials: grid (R, HK, splits of SPLIT_TOK selected tokens), (m, l, acc[256]) per (row, q head, split) to scratch,
// merged by attn_combine_kernel.
constexpr int SPLIT_TOK = 128;

__device__ __forceinline__ uint32_t h2u(__half2 h) { return *(uint32_t*) &h; }
__device__ __forceinline__ __half2 fp8x2(const uint8_t* p0, const uint8_t* p1)
{
    __nv_fp8_e4m3 a, b; a.__x = *p0; b.__x = *p1;
    return __halves2half2(__half(a), __half(b));
}
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1)
{
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// fp32 -> fp16 hi + lo (two MMAs at ~fp32 accuracy): K / V raw fp8 are exact in fp16, the K scale goes on the scores and
// the V scale into P, and every MMA starts from zero with its result added in fp32 (the tensor cores' own accumulation
// truncates small terms against a large accumulator).
__device__ __forceinline__ void split_h2(float a, float b, uint32_t& hi, uint32_t& lo)
{
    const __half2 h = __floats2half2_rn(a, b);
    const float2 f = __half22float2(h);
    hi = h2u(h);
    lo = h2u(__floats2half2_rn(a - f.x, b - f.y));
}

// Decode / verify split-K attention on tensor cores at ~fp32 accuracy (8 Q heads per KV head fit in rows 0..7 of m16).
__global__ __launch_bounds__(128) void attn_tcp_kernel(
    const float* __restrict__ q, int R, const int* __restrict__ pos0p, const int* __restrict__ sel, const int* __restrict__ cnt, int sel_ld,
    const uint8_t* __restrict__ kc, const float* __restrict__ ksc, const uint8_t* __restrict__ vc, const float* __restrict__ vsc,
    float* __restrict__ part_ml, float* __restrict__ part_acc, int splits)
{
    constexpr int TS = SPLIT_TOK, SP = TS + 4;
    __shared__ __align__(16) uint8_t sV[TS * FL_LD];
    __shared__ float sS[8 * SP];
    __shared__ float sVs[TS], sKs[TS], sM[8], sL[8];
    __shared__ int sTok[TS];
    const int r = blockIdx.x, kh = blockIdx.y, sp = blockIdx.z;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, qr = lane >> 2, qc = (lane & 3) * 2;
    const int pos = *pos0p + r;
    const int n = sel ? cnt[r] : pos + 1;
    const int t0 = sp * TS, nt = min(n, t0 + TS) - t0;
    if (nt <= 0)
    {
        if (tid < GQA)
        {
            int64_t pi = (int64_t) (r * HQ + kh * GQA + tid) * splits + sp;
            part_ml[pi * 2] = -FLT_MAX;
            part_ml[pi * 2 + 1] = 0.f;
        }
        return;
    }
    for (int i = tid; i < TS; i += 128)
    {
        int tok = i < nt ? (sel ? sel[(int64_t) r * sel_ld + t0 + i] : t0 + i) : -1;
        sTok[i] = tok;
        sKs[i] = tok >= 0 ? ksc[(int64_t) tok * HK + kh] : 0.f;
        sVs[i] = tok >= 0 ? vsc[(int64_t) tok * HK + kh] : 0.f;
    }
    __syncthreads();
    for (int i = tid; i < TS * (D / 16); i += 128)
    {
        int t = i / (D / 16), c = i % (D / 16), tok = sTok[t];
        uint4 v = tok >= 0 ? *(const uint4*) (vc + ((int64_t) tok * HK + kh) * D + c * 16) : make_uint4(0, 0, 0, 0);
        *(uint4*) (sV + t * FL_LD + c * 16) = v;
    }
    {
        const float* q0 = q + ((int64_t) r * HQ + kh * GQA + qr) * D;
        const uint8_t* kr[4];
        bool kv[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j)
        {
            const int tok = sTok[warp * 32 + j * 8 + qr];
            kv[j] = tok >= 0;
            kr[j] = kc + ((int64_t) (tok >= 0 ? tok : 0) * HK + kh) * D;
        }
        float c[4][4] = {};
        #pragma unroll 4
        for (int ks = 0; ks < 16; ++ks)
        {
            const int k = ks * 16 + qc;
            const float2 x0 = *(const float2*) (q0 + k), x2 = *(const float2*) (q0 + k + 8);
            uint32_t ah[4] = {}, al[4] = {};
            split_h2(x0.x * 0.0625f, x0.y * 0.0625f, ah[0], al[0]);
            split_h2(x2.x * 0.0625f, x2.y * 0.0625f, ah[2], al[2]);
            #pragma unroll
            for (int j = 0; j < 4; ++j)
            {
                const uint32_t b0 = kv[j] ? h2u(fp8x2(kr[j] + k, kr[j] + k + 1)) : 0u;
                const uint32_t b1 = kv[j] ? h2u(fp8x2(kr[j] + k + 8, kr[j] + k + 9)) : 0u;
                float th[4] = {}, tl[4] = {};
                mma16816(th, ah, b0, b1);
                mma16816(tl, al, b0, b1);
                c[j][0] += th[0] + tl[0];
                c[j][1] += th[1] + tl[1];
            }
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j)
        {
            int col0 = warp * 32 + j * 8 + qc;
            sS[qr * SP + col0] = col0 < nt ? c[j][0] * sKs[col0] : -FLT_MAX;
            sS[qr * SP + col0 + 1] = (col0 + 1) < nt ? c[j][1] * sKs[col0 + 1] : -FLT_MAX;
        }
    }
    __syncthreads();
    // 4 warps, 8 rows -> 2 rows per warp
    #pragma unroll
    for (int i = 0; i < 2; ++i)
    {
        int row = warp * 2 + i;
        float mx = -FLT_MAX;
        for (int c2 = lane; c2 < TS; c2 += 32) mx = fmaxf(mx, sS[row * SP + c2]);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        float l = 0.f;
        for (int c2 = lane; c2 < TS; c2 += 32)
        {
            float pv = c2 < nt ? __expf(sS[row * SP + c2] - mx) : 0.f;
            sS[row * SP + c2] = pv;
            l += pv;
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) l += __shfl_xor_sync(0xffffffffu, l, o);
        if (lane == 0) { sM[row] = mx; sL[row] = l; }
    }
    __syncthreads();
    float o[8][4] = {};
    #pragma unroll 2
    for (int kt = 0; kt < TS / 16; ++kt)
    {
        const int tk = kt * 16 + qc;
        uint32_t ah[4] = {}, al[4] = {};
        split_h2(sS[qr * SP + tk] * sVs[tk], sS[qr * SP + tk + 1] * sVs[tk + 1], ah[0], al[0]);
        split_h2(sS[qr * SP + tk + 8] * sVs[tk + 8], sS[qr * SP + tk + 9] * sVs[tk + 9], ah[2], al[2]);
        #pragma unroll
        for (int j = 0; j < 8; ++j)
        {
            const int d = warp * 64 + j * 8 + qr;
            const uint32_t b0 = h2u(fp8x2(sV + tk * FL_LD + d, sV + (tk + 1) * FL_LD + d));
            const uint32_t b1 = h2u(fp8x2(sV + (tk + 8) * FL_LD + d, sV + (tk + 9) * FL_LD + d));
            float th[4] = {}, tl[4] = {};
            mma16816(th, ah, b0, b1);
            mma16816(tl, al, b0, b1);
            o[j][0] += th[0] + tl[0];
            o[j][1] += th[1] + tl[1];
        }
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j)
    {
        int d = warp * 64 + j * 8 + qc;
        part_acc[((int64_t) (r * HQ + kh * GQA + qr) * splits + sp) * D + d] = o[j][0];
        part_acc[((int64_t) (r * HQ + kh * GQA + qr) * splits + sp) * D + d + 1] = o[j][1];
    }
    if (tid < GQA)
    {
        int64_t pi = (int64_t) (r * HQ + kh * GQA + tid) * splits + sp;
        part_ml[pi * 2] = sM[tid];
        part_ml[pi * 2 + 1] = sL[tid];
    }
}

// Prefill attention, flash style (R > 16): one block of 128 threads per (row, kv head) walks the row's tokens in tiles of
// 64: K and V rows go to shared memory with cp.async, S = Q K^T on tensor cores (8 q heads as rows 0..7 of m16 tiles,
// q fp16 * 1/16, the per-token K scale on the score columns), online softmax per head (running max / sum, accumulators
// rescaled per tile, tiles in order: deterministic), O += P V (P fp16, V fp8 -> fp16 * per-token scale). Out = O / l * gate.
constexpr int FT = 64;
__device__ __forceinline__ void cpa16(void* s, const void* g)
{
    unsigned a = (unsigned) __cvta_generic_to_shared(s);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(a), "l"(g));
}
template <typename OutT>
__global__ __launch_bounds__(128, 4) void attn_fl_kernel(
    const float* __restrict__ q, int R, const int* __restrict__ pos0p, const int* __restrict__ sel, const int* __restrict__ cnt, int sel_ld,
    const uint8_t* __restrict__ kc, const float* __restrict__ ksc, const uint8_t* __restrict__ vc, const float* __restrict__ vsc,
    const float* __restrict__ gate, OutT* __restrict__ out)
{
    constexpr int SP = FT + 4;
    // one tile buffer for K, then V: V's load is issued once the scores are done and overlaps the softmax (one 17 KB
    // tile instead of two)
    __shared__ __align__(16) uint8_t sKV[FT * FL_LD];
    uint8_t* const sK = sKV;
    uint8_t* const sV = sKV;
    __shared__ float sS[8 * SP];
    __shared__ float sKs[FT], sVs[FT], sM[8], sL[8], sC[8];
    __shared__ int sTok[FT];
    const int r = blockIdx.x, kh = blockIdx.y;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, qr = lane >> 2, qc = (lane & 3) * 2;
    const int pos = *pos0p + r;
    const int n = sel ? cnt[r] : pos + 1;
    uint32_t qa[16][4];
    {
        const float* q0 = q + ((int64_t) r * HQ + kh * GQA + qr) * D;
        #pragma unroll
        for (int ks = 0; ks < 16; ++ks)
        {
            int k = ks * 16 + qc;
            qa[ks][0] = h2u(__floats2half2_rn(q0[k] * 0.0625f, q0[k + 1] * 0.0625f));
            qa[ks][1] = 0u;
            qa[ks][2] = h2u(__floats2half2_rn(q0[k + 8] * 0.0625f, q0[k + 9] * 0.0625f));
            qa[ks][3] = 0u;
        }
    }
    if (tid < GQA) { sM[tid] = -FLT_MAX; sL[tid] = 0.f; }
    float o[8][4] = {};
    for (int t0 = 0; t0 < n; t0 += FT)
    {
        const int nt = min(FT, n - t0);
        __syncthreads();
        if (tid < FT)
        {
            int tok = tid < nt ? (sel ? sel[(int64_t) r * sel_ld + t0 + tid] : t0 + tid) : -1;
            sTok[tid] = tok;
            sKs[tid] = tok >= 0 ? ksc[(int64_t) tok * HK + kh] : 0.f;
            sVs[tid] = tok >= 0 ? vsc[(int64_t) tok * HK + kh] : 0.f;
        }
        __syncthreads();
        for (int i = tid; i < FT * (D / 16); i += 128)
        {
            int t = i / (D / 16), c = i % (D / 16), tok = sTok[t];
            if (tok >= 0) cpa16(sK + t * FL_LD + c * 16, kc + ((int64_t) tok * HK + kh) * D + c * 16);
            else *(uint4*) (sK + t * FL_LD + c * 16) = make_uint4(0, 0, 0, 0);
        }
        asm volatile("cp.async.commit_group;\n" ::);
        asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < 2; ++j)
        {
            const int tb = warp * 16 + j * 8;
            const uint8_t* kr = sK + (tb + qr) * FL_LD;
            float c[4] = {};
            #pragma unroll
            for (int ks = 0; ks < 16; ++ks)
            {
                int k = ks * 16 + qc;
                mma16816(c, qa[ks], h2u(fp8x2(kr + k, kr + k + 1)), h2u(fp8x2(kr + k + 8, kr + k + 9)));
            }
            int col0 = tb + qc;
            sS[qr * SP + col0] = col0 < nt ? c[0] * sKs[col0] : -FLT_MAX;
            sS[qr * SP + col0 + 1] = (col0 + 1) < nt ? c[1] * sKs[col0 + 1] : -FLT_MAX;
        }
        __syncthreads();
        for (int i = tid; i < FT * (D / 16); i += 128)
        {
            int t = i / (D / 16), c = i % (D / 16), tok = sTok[t];
            if (tok >= 0) cpa16(sV + t * FL_LD + c * 16, vc + ((int64_t) tok * HK + kh) * D + c * 16);
            else *(uint4*) (sV + t * FL_LD + c * 16) = make_uint4(0, 0, 0, 0);
        }
        asm volatile("cp.async.commit_group;\n" ::);
        #pragma unroll
        for (int i = 0; i < 2; ++i)
        {
            const int row = warp * 2 + i;
            float mx = -FLT_MAX;
            for (int c2 = lane; c2 < FT; c2 += 32) mx = fmaxf(mx, sS[row * SP + c2]);
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, m));
            const float mo = sM[row], mn = fmaxf(mo, mx);
            float l = 0.f;
            for (int c2 = lane; c2 < FT; c2 += 32)
            {
                float pv = c2 < nt ? __expf(sS[row * SP + c2] - mn) : 0.f;
                sS[row * SP + c2] = pv;
                l += pv;
            }
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) l += __shfl_xor_sync(0xffffffffu, l, m);
            if (lane == 0)
            {
                const float corr = mo == -FLT_MAX ? 0.f : __expf(mo - mn);
                sC[row] = corr; sM[row] = mn; sL[row] = sL[row] * corr + l;
            }
        }
        asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();
        const float c0 = sC[qr];
        #pragma unroll
        for (int j = 0; j < 8; ++j) { o[j][0] *= c0; o[j][1] *= c0; }
        #pragma unroll
        for (int kt = 0; kt < FT / 16; ++kt)
        {
            const int tk = kt * 16 + qc;
            uint32_t a[4] = {};
            a[0] = h2u(__floats2half2_rn(sS[qr * SP + tk], sS[qr * SP + tk + 1]));
            a[2] = h2u(__floats2half2_rn(sS[qr * SP + tk + 8], sS[qr * SP + tk + 9]));
            const __half2 s01 = __floats2half2_rn(sVs[tk], sVs[tk + 1]), s89 = __floats2half2_rn(sVs[tk + 8], sVs[tk + 9]);
            #pragma unroll
            for (int j = 0; j < 8; ++j)
            {
                const int d = warp * 64 + j * 8 + qr;
                uint32_t b0 = h2u(__hmul2(fp8x2(sV + tk * FL_LD + d, sV + (tk + 1) * FL_LD + d), s01));
                uint32_t b1 = h2u(__hmul2(fp8x2(sV + (tk + 8) * FL_LD + d, sV + (tk + 9) * FL_LD + d), s89));
                mma16816(o[j], a, b0, b1);
            }
        }
    }
    __syncthreads();
    #pragma unroll
    for (int j = 0; j < 8; ++j)
    {
        int d = warp * 64 + j * 8 + qc;
        int64_t oi0 = ((int64_t) r * HQ + kh * GQA + qr) * D + d;
        float v0 = o[j][0] / sL[qr] * gate[oi0];
        float v1 = o[j][1] / sL[qr] * gate[oi0 + 1];
        if constexpr (sizeof(OutT) == 2)
        {
            out[oi0]     = __float2bfloat16_rn(v0);
            out[oi0 + 1] = __float2bfloat16_rn(v1);
        }
        else
        {
            out[oi0]     = v0;
            out[oi0 + 1] = v1;
        }
    }
}

// out[r, h*256 + d] = gate * sum_s exp(m_s - M) acc_s / sum_s exp(m_s - M) l_s, splits in order.
__global__ void attn_combine_kernel(const float* __restrict__ part_ml, const float* __restrict__ part_acc,
                                    const float* __restrict__ gate, float* __restrict__ out, int splits)
{
    int rh = blockIdx.x, d = threadIdx.x;
    float M = -FLT_MAX;
    for (int s = 0; s < splits; ++s) M = fmaxf(M, part_ml[((int64_t) rh * splits + s) * 2]);
    float L = 0.f, A = 0.f;
    for (int s = 0; s < splits; ++s)
    {
        float m = part_ml[((int64_t) rh * splits + s) * 2], l = part_ml[((int64_t) rh * splits + s) * 2 + 1];
        if (l == 0.f) continue;
        float w = __expf(m - M);
        L += w * l;
        A += w * part_acc[((int64_t) rh * splits + s) * D + d];
    }
    out[(int64_t) rh * D + d] = A / L * gate[(int64_t) rh * D + d];
}

__device__ __forceinline__ void mma16816_bf16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1)
{
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t f2_bf16x2(float a, float b)
{
    __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<uint32_t*>(&h);
}

// Native BF16 MMA indexer scoring for prefill (2-3x faster than split_h2 + bf2h2).
__global__ __launch_bounds__(128) void score_tc_kernel(const float* __restrict__ qi, const __nv_bfloat16* __restrict__ pooled, int R,
                                                       const int* __restrict__ pos0p, int ld, float* __restrict__ scores)
{
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gq = lane >> 2, t = lane & 3;
    const int r0 = blockIdx.y * 16, g0 = blockIdx.x * 64 + warp * 16;
    const int pos0 = *pos0p;
    const int vis_max = (pos0 + min(R, r0 + 16) - 1 + 1) / 4;
    if (g0 >= min(ld, vis_max)) return;
    float c[IH][2][4];
    #pragma unroll
    for (int h = 0; h < IH; ++h)
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) c[h][nt][0] = c[h][nt][1] = c[h][nt][2] = c[h][nt][3] = 0.f;
    const int ra = min(r0 + gq, R - 1), rb = min(r0 + gq + 8, R - 1);
    const __nv_bfloat16* pg[2];
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) pg[nt] = pooled + (int64_t) min(g0 + nt * 8 + gq, ld - 1) * ID;
    #pragma unroll 2
    for (int ks = 0; ks < ID / 16; ++ks)
    {
        const int k = ks * 16 + 2 * t;
        uint32_t b[2][2];
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt)
        {
            b[nt][0] = __ldg(reinterpret_cast<const uint32_t*>(pg[nt] + k));
            b[nt][1] = __ldg(reinterpret_cast<const uint32_t*>(pg[nt] + k + 8));
        }
        #pragma unroll
        for (int h = 0; h < IH; ++h)
        {
            const float* qa = qi + ((int64_t) ra * IH + h) * ID + k;
            const float* qb = qi + ((int64_t) rb * IH + h) * ID + k;
            const float2 x0 = *(const float2*) qa, x1 = *(const float2*) qb, x2 = *(const float2*) (qa + 8), x3 = *(const float2*) (qb + 8);
            uint32_t a[4] = {f2_bf16x2(x0.x, x0.y), f2_bf16x2(x1.x, x1.y), f2_bf16x2(x2.x, x2.y), f2_bf16x2(x3.x, x3.y)};
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) mma16816_bf16(c[h][nt], a, b[nt][0], b[nt][1]);
        }
    }
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt)
        #pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            const int r = r0 + gq + (i >= 2 ? 8 : 0), g = g0 + nt * 8 + 2 * t + (i & 1);
            if (r >= R || g >= ld) continue;
            if (g >= (pos0 + r + 1) / 4) continue;
            float sc = 0.f;
            #pragma unroll
            for (int h = 0; h < IH; ++h) sc += fmaxf(c[h][nt][i], 0.f);
            scores[(int64_t) r * ld + g] = sc * 0.08838834764831845f;
        }
}

// Fast decode/verify indexer scoring (R <= 8): 1 warp per pooled group (32 lanes x 4 BF16s = 128 dims),
// reads pooled once per group instead of running a 16-row MMA padded from R rows.
template <int RM>
__global__ __launch_bounds__(128) void score_dec_kernel(const float* __restrict__ qi, const __nv_bfloat16* __restrict__ pooled, int R,
                                                        const int* __restrict__ pos0p, int ld, float* __restrict__ scores)
{
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = blockIdx.x * 4 + warp;
    const int pos0 = *pos0p;
    const int vis_max = (pos0 + R) / 4;
    if (g >= min(ld, vis_max)) return;
    const uint2 pk = __ldg(reinterpret_cast<const uint2*>(pooled + (int64_t) g * ID + lane * 4));
    const float2 k0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pk.x));
    const float2 k1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pk.y));
    #pragma unroll
    for (int r = 0; r < RM; ++r)
    {
        if (r >= R) break;
        if (g >= (pos0 + r + 1) / 4) continue;
        float sc = 0.f;
        #pragma unroll
        for (int h = 0; h < IH; ++h)
        {
            const float4 q4 = *(const float4*) (qi + ((int64_t) r * IH + h) * ID + lane * 4);
            float d = warp_sum(q4.x * k0.x + q4.y * k0.y + q4.z * k1.x + q4.w * k1.y);
            sc += fmaxf(d, 0.f);
        }
        if (lane == 0) scores[(int64_t) r * ld + g] = sc * 0.08838834764831845f;
    }
}

__device__ __forceinline__ uint32_t okey(float f)
{
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// One block (1024 threads) per row: token list sel[r][0..cnt) = the top-512 visible pooled groups (radix select on the
// order-preserving score keys, ties taken in index order; groups ascending, 4 tokens each), then the unpooled tail.
// Rows with <= 512 visible groups take every token 0..pos. Run by all 1024 threads of a block.
__device__ __forceinline__ void select2_row(const float* __restrict__ sc, int pos, int* __restrict__ out, int* __restrict__ cntr)
{
    constexpr int K = 512;
    __shared__ uint32_t hist[256];
    __shared__ uint32_t prefix, need_s;
    __shared__ int weq[32], wtk[32];
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int vis = (pos + 1) / 4;
    if (vis <= K)
    {
        for (int t = tid; t <= pos; t += 1024) out[t] = t;
        if (tid == 0) *cntr = pos + 1;
        return;
    }
    uint32_t pre = 0, mask = 0, need = K;
    for (int shift = 24; shift >= 0; shift -= 8)
    {
        for (int i = tid; i < 256; i += 1024) hist[i] = 0;
        __syncthreads();
        // bin counts aggregated per warp (the keys of similar scores share their top bytes: one shared atomic per
        // distinct bin and warp instead of one per lane on the same address)
        for (int g0 = 0; g0 < vis; g0 += 1024)
        {
            const int g = g0 + tid;
            uint32_t k = g < vis ? okey(sc[g]) : 0;
            const bool in = g < vis && (k & mask) == pre;
            const int bin = in ? (int) ((k >> shift) & 255) : -1;
            const uint32_t peers = __match_any_sync(0xffffffffu, bin);
            if (in && (peers & ((1u << lane) - 1u)) == 0) atomicAdd(&hist[bin], (uint32_t) __popc(peers));
        }
        __syncthreads();
        if (tid == 0)
        {
            uint32_t acc = 0;
            int b = 255;
            for (; b > 0; --b) { if (acc + hist[b] >= need) break; acc += hist[b]; }
            prefix = pre | ((uint32_t) b << shift);
            need_s = need - acc;
        }
        __syncthreads();
        pre = prefix; need = need_s; mask |= 255u << shift;
        __syncthreads();
    }
    const uint32_t lt = (1u << lane) - 1u;
    int eq_before = 0, base = 0;   // ties seen in earlier chunks, groups taken in earlier chunks (same in every thread)
    for (int g0 = 0; g0 < vis; g0 += 1024)
    {
        int g = g0 + tid;
        uint32_t k = g < vis ? okey(sc[g]) : 0;
        const bool gt = g < vis && k > pre, eq = g < vis && k == pre;
        const uint32_t be = __ballot_sync(0xffffffffu, eq);
        if (lane == 0) weq[warp] = __popc(be);
        __syncthreads();
        int eq_w = 0, eq_all = 0;
        for (int w = 0; w < 32; ++w) { const int c = weq[w]; eq_w += w < warp ? c : 0; eq_all += c; }
        const int eq_rank = eq_before + eq_w + __popc(be & lt);
        const bool take = gt || (eq && eq_rank < (int) need);
        const uint32_t bt = __ballot_sync(0xffffffffu, take);
        if (lane == 0) wtk[warp] = __popc(bt);
        __syncthreads();
        int tk_w = 0, tk_all = 0;
        for (int w = 0; w < 32; ++w) { const int c = wtk[w]; tk_w += w < warp ? c : 0; tk_all += c; }
        if (take)
        {
            const int slot = base + tk_w + __popc(bt & lt);
            out[slot * 4 + 0] = 4 * g; out[slot * 4 + 1] = 4 * g + 1; out[slot * 4 + 2] = 4 * g + 2; out[slot * 4 + 3] = 4 * g + 3;
        }
        base += tk_all;
        eq_before += eq_all;
        __syncthreads();   // weq / wtk reused by the next chunk
    }
    int n = base * 4;
    for (int t = 4 * vis + tid; t <= pos; t += 1024) out[n + t - 4 * vis] = t;
    if (tid == 0) *cntr = n + (pos + 1 - 4 * vis);
}

__global__ __launch_bounds__(1024) void select2_kernel(const float* __restrict__ scores, int R, const int* __restrict__ pos0p, int ld,
                                                       int* __restrict__ sel, int* __restrict__ cnt, int sel_ld)
{
    const int r = blockIdx.x;
    select2_row(scores + (int64_t) r * ld, *pos0p + r, sel + (int64_t) r * sel_ld, cnt + r);
}

// Decode / verify selection (R <= 8 rows): select2_kernel's result, bit for bit, from a cluster of SEL_CL blocks per row
// instead of one block on one SM (at 128K context a row has 32K groups and the single block took ~100 us). Block `rank`
// owns the contiguous groups [rank * nj * 1024, (rank + 1) * nj * 1024) and keeps their keys in registers; each radix pass
// sums the SEL_CL block histograms over distributed shared memory and every block picks the same bin (integer counts, so
// the order of the sums does not matter; a parallel suffix scan finds the bin the serial loop would). The compaction
// offsets every block by the groups taken and ties seen in the lower blocks, so groups stay ascending and ties go to the
// lower index exactly as before. Rows with more than SEL_CL * SEL_KPT * 1024 visible groups fall back to the one-block
// path in rank 0.
constexpr int SEL_CL = 8, SEL_KPT = 8;

__global__ void __cluster_dims__(SEL_CL, 1, 1) __launch_bounds__(1024)
select2_cl_kernel(const float* __restrict__ scores, int R, const int* __restrict__ pos0p, int ld,
                  int* __restrict__ sel, int* __restrict__ cnt, int sel_ld)
{
    namespace cg = cooperative_groups;
    constexpr int K = 512;
    __shared__ uint32_t hist[4][256];
    __shared__ uint32_t wsum[8];
    __shared__ uint32_t prefix_s, need_s;
    __shared__ int blk_gt, blk_eq, base_s, eqb_s;
    __shared__ int weq[32], wtk[32];
    cg::cluster_group cl = cg::this_cluster();
    const int rank = (int) cl.block_rank();
    const int r = blockIdx.y, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int pos = *pos0p + r, vis = (pos + 1) / 4;
    const float* sc = scores + (int64_t) r * ld;
    int* out = sel + (int64_t) r * sel_ld;
    const int nj = (vis + SEL_CL * 1024 - 1) / (SEL_CL * 1024);   // 1024-group chunks per block
    if (vis <= K || nj > SEL_KPT)   // the same for the whole cluster: no block reaches a cluster barrier
    {
        if (rank == 0) select2_row(sc, pos, out, cnt + r);
        return;
    }
    const int g_lo = rank * nj * 1024;
    uint32_t key[SEL_KPT];
    #pragma unroll
    for (int j = 0; j < SEL_KPT; ++j)
    {
        const int g = g_lo + j * 1024 + tid;
        key[j] = (j < nj && g < vis) ? okey(sc[g]) : 0u;
    }
    hist[tid >> 8][tid & 255] = 0;
    cl.sync();   // every block of the cluster runs and has cleared its histograms
    uint32_t pre = 0, mask = 0, need = K;
    #pragma unroll
    for (int p = 0; p < 4; ++p)
    {
        const int shift = 24 - 8 * p;
        #pragma unroll
        for (int j = 0; j < SEL_KPT; ++j)
        {
            if (j >= nj) break;
            const int g = g_lo + j * 1024 + tid;
            const bool in = g < vis && (key[j] & mask) == pre;
            const int bin = in ? (int) ((key[j] >> shift) & 255) : -1;
            const uint32_t peers = __match_any_sync(0xffffffffu, bin);
            if (in && (peers & ((1u << lane) - 1u)) == 0) atomicAdd(&hist[p][bin], (uint32_t) __popc(peers));
        }
        cl.sync();
        // thread i < 256 holds bin 255 - i; the inclusive scan gives S(bin) = number of keys in bins >= bin
        uint32_t t = 0, s = 0;
        if (tid < 256)
        {
            const int bin = 255 - tid;
            #pragma unroll
            for (int c = 0; c < SEL_CL; ++c) t += cl.map_shared_rank(&hist[p][0], c)[bin];
            s = t;
            #pragma unroll
            for (int o = 1; o < 32; o <<= 1)
            {
                const uint32_t v = __shfl_up_sync(0xffffffffu, s, o);
                if (lane >= o) s += v;
            }
            if (lane == 31) wsum[warp] = s;
        }
        __syncthreads();
        if (tid < 256)
        {
            for (int w = 0; w < warp; ++w) s += wsum[w];
            // the serial loop takes the largest bin >= 1 with S(bin) >= need, else bin 0 (S(0) >= need always holds)
            if (s >= need && s - t < need)
            {
                prefix_s = pre | ((uint32_t) (255 - tid) << shift);
                need_s = need - (s - t);
            }
        }
        __syncthreads();
        pre = prefix_s; need = need_s; mask |= 255u << shift;
        // wsum / prefix_s are rewritten only after the next cluster barrier, which every thread passes after this read
    }
    // this block's keys above and equal to the threshold
    int gt = 0, eq = 0;
    #pragma unroll
    for (int j = 0; j < SEL_KPT; ++j)
    {
        if (j >= nj) break;
        const int g = g_lo + j * 1024 + tid;
        gt += g < vis && key[j] > pre;
        eq += g < vis && key[j] == pre;
    }
    gt = __reduce_add_sync(0xffffffffu, gt);
    eq = __reduce_add_sync(0xffffffffu, eq);
    if (lane == 0) { wtk[warp] = gt; weq[warp] = eq; }
    __syncthreads();
    if (tid == 0)
    {
        int a = 0, b = 0;
        for (int w = 0; w < 32; ++w) { a += wtk[w]; b += weq[w]; }
        blk_gt = a; blk_eq = b;
    }
    cl.sync();
    if (tid == 0)
    {
        int base = 0, eqb = 0;
        for (int c = 0; c < rank; ++c)
        {
            const int cg_ = *cl.map_shared_rank(&blk_gt, c), ce = *cl.map_shared_rank(&blk_eq, c);
            base += cg_ + min(max((int) need - eqb, 0), ce);
            eqb += ce;
        }
        base_s = base; eqb_s = eqb;
    }
    __syncthreads();
    const uint32_t lt = (1u << lane) - 1u;
    int eq_before = eqb_s, base = base_s;   // ties and groups taken before this chunk, cluster-wide
    #pragma unroll
    for (int j = 0; j < SEL_KPT; ++j)
    {
        if (j >= nj) break;
        const int g = g_lo + j * 1024 + tid;
        const uint32_t k = key[j];
        const bool gtk = g < vis && k > pre, eqk = g < vis && k == pre;
        const uint32_t be = __ballot_sync(0xffffffffu, eqk);
        if (lane == 0) weq[warp] = __popc(be);
        __syncthreads();
        int eq_w = 0, eq_all = 0;
        for (int w = 0; w < 32; ++w) { const int c = weq[w]; eq_w += w < warp ? c : 0; eq_all += c; }
        const int eq_rank = eq_before + eq_w + __popc(be & lt);
        const bool take = gtk || (eqk && eq_rank < (int) need);
        const uint32_t bt = __ballot_sync(0xffffffffu, take);
        if (lane == 0) wtk[warp] = __popc(bt);
        __syncthreads();
        int tk_w = 0, tk_all = 0;
        for (int w = 0; w < 32; ++w) { const int c = wtk[w]; tk_w += w < warp ? c : 0; tk_all += c; }
        if (take)
        {
            const int slot = base + tk_w + __popc(bt & lt);
            out[slot * 4 + 0] = 4 * g; out[slot * 4 + 1] = 4 * g + 1; out[slot * 4 + 2] = 4 * g + 2; out[slot * 4 + 3] = 4 * g + 3;
        }
        base += tk_all;
        eq_before += eq_all;
        __syncthreads();
    }
    if (rank == 0)
    {
        // K groups are taken in all: the unpooled tail follows them
        for (int t = 4 * vis + tid; t <= pos; t += 1024) out[4 * K + t - 4 * vis] = t;
        if (tid == 0) cnt[r] = 4 * K + (pos + 1 - 4 * vis);
    }
    cl.sync();   // no block leaves while another may still read its blk_gt / blk_eq
}

}  // namespace q4qsa

extern "C" {

static void q4_rope_init(cudaStream_t st)
{
    static bool done = false;
    if (done) return;
    q4qsa::inv_freq_init_kernel<<<1, 32, 0, st>>>();
    cudaStreamSynchronize(st);
    done = true;
}

// mtab / mctl (prep, pool): mRoPE position table + control, reserved for vision input; the text engine passes null.
int qwen4_qsa_prep(const void* qp, int64_t ldq, const void* kp, int64_t ldk,
                   const void* vp, int64_t ldv, const void* ip, int64_t ldi, int R, const void* pos0,
                   const void* qn, const void* kn, const void* iqn, void* q, void* gate,
                   void* kc, void* ksc, void* vc, void* vsc, void* qi, void* ring,
                   const void* mtab, const void* mctl, cudaStream_t st)
{
    q4_rope_init(st);
    int warps = R * q4qsa::SLOTS, threads = 256;
    q4qsa::prep_kernel<float><<<(warps * 32 + threads - 1) / threads, threads, 0, st>>>(
        (const float*) qp, ldq, (const float*) kp, ldk, (const float*) vp, ldv, (const float*) ip, ldi, R, (const int*) pos0,
        (const __nv_bfloat16*) qn, (const __nv_bfloat16*) kn, (const __nv_bfloat16*) iqn,
        (float*) q, (float*) gate, (uint8_t*) kc, (float*) ksc, (uint8_t*) vc, (float*) vsc, (float*) qi, (float*) ring,
        (const int*) mtab, (const int*) mctl);
    return (int) cudaGetLastError();
}

int qwen4_qsa_prep_bf16(const void* qp, int64_t ldq, const void* kp, int64_t ldk,
                        const void* vp, int64_t ldv, const void* ip, int64_t ldi, int R, const void* pos0,
                        const void* qn, const void* kn, const void* iqn, void* q, void* gate,
                        void* kc, void* ksc, void* vc, void* vsc, void* qi, void* ring,
                        const void* mtab, const void* mctl, cudaStream_t st)
{
    q4_rope_init(st);
    int warps = R * q4qsa::SLOTS, threads = 256;
    q4qsa::prep_kernel<__nv_bfloat16><<<(warps * 32 + threads - 1) / threads, threads, 0, st>>>(
        (const __nv_bfloat16*) qp, ldq, (const __nv_bfloat16*) kp, ldk, (const __nv_bfloat16*) vp, ldv, (const __nv_bfloat16*) ip, ldi, R, (const int*) pos0,
        (const __nv_bfloat16*) qn, (const __nv_bfloat16*) kn, (const __nv_bfloat16*) iqn,
        (float*) q, (float*) gate, (uint8_t*) kc, (float*) ksc, (uint8_t*) vc, (float*) vsc, (float*) qi, (float*) ring,
        (const int*) mtab, (const int*) mctl);
    return (int) cudaGetLastError();
}

int qwen4_qsa_pool(const void* ring, const void* ip, int64_t ldi, int R, const void* pos0, const void* ikn, void* pooled,
                   const void* mtab, const void* mctl, cudaStream_t st)
{
    q4_rope_init(st);
    q4qsa::pool_kernel<float><<<R, 32, 0, st>>>((const float*) ring, (const float*) ip, ldi, R, (const int*) pos0,
                                                (const __nv_bfloat16*) ikn, (__nv_bfloat16*) pooled,
                                                (const int*) mtab, (const int*) mctl);
    return (int) cudaGetLastError();
}

int qwen4_qsa_pool_bf16(const void* ring, const void* ip, int64_t ldi, int R, const void* pos0, const void* ikn, void* pooled,
                        const void* mtab, const void* mctl, cudaStream_t st)
{
    q4_rope_init(st);
    q4qsa::pool_kernel<__nv_bfloat16><<<R, 32, 0, st>>>((const float*) ring, (const __nv_bfloat16*) ip, ldi, R, (const int*) pos0,
                                                        (const __nv_bfloat16*) ikn, (__nv_bfloat16*) pooled,
                                                        (const int*) mtab, (const int*) mctl);
    return (int) cudaGetLastError();
}

int qwen4_qsa_attn(const void* q, int R, const void* pos0, const void* sel, const void* cnt, int sel_ld,
                   const void* kc, const void* ksc, const void* vc, const void* vsc, const void* gate,
                   void* part_ml, void* part_acc, int splits, void* out, cudaStream_t st)
{
    if (R > 16)
    {
        q4qsa::attn_fl_kernel<float><<<dim3(R, q4qsa::HK), 128, 0, st>>>(
            (const float*) q, R, (const int*) pos0, (const int*) sel, (const int*) cnt, sel_ld,
            (const uint8_t*) kc, (const float*) ksc, (const uint8_t*) vc, (const float*) vsc,
            (const float*) gate, (float*) out);
        return (int) cudaGetLastError();
    }
    dim3 grid(R, q4qsa::HK, splits);
    q4qsa::attn_tcp_kernel<<<grid, 128, 0, st>>>(
        (const float*) q, R, (const int*) pos0, (const int*) sel, (const int*) cnt, sel_ld,
        (const uint8_t*) kc, (const float*) ksc, (const uint8_t*) vc, (const float*) vsc,
        (float*) part_ml, (float*) part_acc, splits);
    q4qsa::attn_combine_kernel<<<R * q4qsa::HQ, q4qsa::D, 0, st>>>(
        (const float*) part_ml, (const float*) part_acc, (const float*) gate, (float*) out, splits);
    return (int) cudaGetLastError();
}

int qwen4_qsa_attn_bf16(const void* q, int R, const void* pos0, const void* sel, const void* cnt, int sel_ld,
                        const void* kc, const void* ksc, const void* vc, const void* vsc, const void* gate,
                        void* out_bf16, cudaStream_t st)
{
    q4qsa::attn_fl_kernel<__nv_bfloat16><<<dim3(R, q4qsa::HK), 128, 0, st>>>(
        (const float*) q, R, (const int*) pos0, (const int*) sel, (const int*) cnt, sel_ld,
        (const uint8_t*) kc, (const float*) ksc, (const uint8_t*) vc, (const float*) vsc,
        (const float*) gate, (__nv_bfloat16*) out_bf16);
    return (int) cudaGetLastError();
}

int qwen4_qsa_select(const void* qi, const void* pooled, int R, const void* pos0, void* scores, int ld,
                     void* sel, void* cnt, int sel_ld, cudaStream_t st)
{
    if (R <= 1)
        q4qsa::score_dec_kernel<1><<<(ld + 3) / 4, 128, 0, st>>>((const float*) qi, (const __nv_bfloat16*) pooled, R, (const int*) pos0, ld, (float*) scores);
    else if (R <= 4)
        q4qsa::score_dec_kernel<4><<<(ld + 3) / 4, 128, 0, st>>>((const float*) qi, (const __nv_bfloat16*) pooled, R, (const int*) pos0, ld, (float*) scores);
    else if (R <= 8)
        q4qsa::score_dec_kernel<8><<<(ld + 3) / 4, 128, 0, st>>>((const float*) qi, (const __nv_bfloat16*) pooled, R, (const int*) pos0, ld, (float*) scores);
    else
        q4qsa::score_tc_kernel<<<dim3((ld + 63) / 64, (R + 15) / 16), 128, 0, st>>>(
            (const float*) qi, (const __nv_bfloat16*) pooled, R, (const int*) pos0, ld, (float*) scores);
    if (R <= 8)
        q4qsa::select2_cl_kernel<<<dim3(q4qsa::SEL_CL, R), 1024, 0, st>>>((const float*) scores, R, (const int*) pos0, ld, (int*) sel, (int*) cnt, sel_ld);
    else
        q4qsa::select2_kernel<<<R, 1024, 0, st>>>((const float*) scores, R, (const int*) pos0, ld, (int*) sel, (int*) cnt, sel_ld);
    return (int) cudaGetLastError();
}

}
