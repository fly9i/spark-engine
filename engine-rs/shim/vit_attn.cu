// Non-causal multi-segment attention at fp32 accuracy on fp16 tensor cores (M7, for vision towers; model independent).
//
// out[s*n + i, h, :] = softmax_j(scale * q[s*n + i, h] . k[s*n + j, h]) v[s*n + j, h]   for i, j < n, every segment s < g
//
// Operands: each fp32 value x is split into fp16 x_hi = rn(x) and x_lo = rn(x - x_hi) (22 significant bits; remainders below
// fp16's normal range keep an absolute 2^-25 resolution) by spark_vit_attn_split, into a padded workspace
// [g][heads][np][HDP] halves per (tensor, hi / lo) (np = n rounded up to 64, HDP = hd rounded up to 16; the padding is zero).
// Every product is formed as lo*hi + hi*lo + hi*hi on the fp16 MMA (m16n8k16, fp32 accumulate), S = Q K^T and O = P V with P,
// the fp32 softmax weights in [0, 1], split the same way in registers. The dropped lo*lo term is 2^-22 relative: the result
// matches an fp32 SIMT attention to ~1e-6.
// Flash form: one block (8 warps, 16 query rows each) per 128 query rows of a (segment, head); key tiles of 64 in order with an
// fp32 online softmax (expf). K and V tiles each have one shared buffer filled by cp.async: V(t) loads during S(t), K(t + 1)
// during the softmax and P V of tile t. Each tile's P V is summed by the tensor cores from zero, then O = O * corr + tile in
// fp32 (as qwen_qsa.cu attn_flb_kernel).
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cfloat>

namespace vit {

constexpr int QT = 128, KT = 64, NW = QT / 16;

__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1)
{
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldsm4(uint32_t* r, const void* p, bool trans)
{
    const unsigned s = (unsigned) __cvta_generic_to_shared(p);
    if (trans) asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s));
    else asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s));
}
__device__ __forceinline__ void cpa16(void* s, const void* g)
{
    const unsigned a = (unsigned) __cvta_generic_to_shared(s);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(a), "l"(g));
}
__device__ __forceinline__ void cpa_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cpa_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }
// (a, b) -> packed fp16x2 hi and lo
__device__ __forceinline__ void split2(float a, float b, uint32_t& hi, uint32_t& lo)
{
    const __half ha = __float2half_rn(a), hb = __float2half_rn(b);
    const __half la = __float2half_rn(a - __half2float(ha)), lb = __float2half_rn(b - __half2float(hb));
    hi = (uint32_t) __half_as_ushort(ha) | ((uint32_t) __half_as_ushort(hb) << 16);
    lo = (uint32_t) __half_as_ushort(la) | ((uint32_t) __half_as_ushort(lb) << 16);
}

// rows [r0, r0 + nr) of x fp32 [nr, heads, hd] (row stride xrs floats, heads contiguous) -> hi / lo halves at [s][h][i][HDP]
// (s = row / n, i = row % n); optionally rotated first (cos / sin [nr, hd]: x * cos + rotate_half(x) * sin, rotate_half(x) =
// [-x2, x1], each product and the sum rounded to fp32 as the separate tensor ops do), then times scale. The pad dims hd..HDP are
// written as zeros; the pad rows stay as the caller zeroed them.
__global__ void split_kernel(const float* __restrict__ x, int64_t xrs, const float* __restrict__ cs, const float* __restrict__ sn,
                             int r0, int nr, int n, int np, int heads, int hd, int hdp, float scale, __half* __restrict__ hi,
                             __half* __restrict__ lo)
{
    const int h2 = hdp / 2;   // pairs per padded row
    const int64_t total = (int64_t) nr * heads * h2;
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < total; i += (int64_t) gridDim.x * blockDim.x)
    {
        const int c = (int) (i % h2) * 2;
        const int64_t rh = i / h2;
        const int h = (int) (rh % heads), r = r0 + (int) (rh / heads);
        float a = 0.f, b = 0.f;
        if (c < hd)
        {
            const float* xr = x + (int64_t) (r - r0) * xrs + (int64_t) h * hd;
            float2 v = *(const float2*) (xr + c);
            if (cs)
            {
                const int half = hd / 2;
                const float2 w = c < half ? *(const float2*) (xr + c + half) : *(const float2*) (xr + c - half);
                const float2 cc = *(const float2*) (cs + (int64_t) (r - r0) * hd + c), ss = *(const float2*) (sn + (int64_t) (r - r0) * hd + c);
                const float wx = c < half ? -w.x : w.x, wy = c < half ? -w.y : w.y;
                v.x = __fadd_rn(__fmul_rn(v.x, cc.x), __fmul_rn(wx, ss.x));
                v.y = __fadd_rn(__fmul_rn(v.y, cc.y), __fmul_rn(wy, ss.y));
            }
            a = v.x * scale; b = v.y * scale;
        }
        uint32_t ph, pl;
        split2(a, b, ph, pl);
        const int64_t o = (((int64_t) (r / n) * heads + h) * np + r % n) * hdp + c;
        *(uint32_t*) (hi + o) = ph;
        *(uint32_t*) (lo + o) = pl;
    }
}

// BF16-input variant of split_kernel: reads BF16 directly from fused qkv without a temporary FP32 copy,
// computes NeoX 2D RoPE and scale in exact FP32 (matching split_kernel bit-for-bit on BF16 inputs).
__global__ void split_bf16_kernel(const __nv_bfloat16* __restrict__ x, int64_t xrs, const float* __restrict__ cs, const float* __restrict__ sn,
                                  int r0, int nr, int n, int np, int heads, int hd, int hdp, float scale, __half* __restrict__ hi,
                                  __half* __restrict__ lo)
{
    const int h2 = hdp / 2;
    const int64_t total = (int64_t) nr * heads * h2;
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < total; i += (int64_t) gridDim.x * blockDim.x)
    {
        const int c = (int) (i % h2) * 2;
        const int64_t rh = i / h2;
        const int h = (int) (rh % heads), r = r0 + (int) (rh / heads);
        float a = 0.f, b = 0.f;
        if (c < hd)
        {
            const __nv_bfloat16* xr = x + (int64_t) (r - r0) * xrs + (int64_t) h * hd;
            float2 v = __bfloat1622float2(*(const __nv_bfloat162*) (xr + c));
            if (cs)
            {
                const int half = hd / 2;
                const float2 w = __bfloat1622float2(*(const __nv_bfloat162*) (c < half ? (xr + c + half) : (xr + c - half)));
                const float2 cc = *(const float2*) (cs + (int64_t) (r - r0) * hd + c), ss = *(const float2*) (sn + (int64_t) (r - r0) * hd + c);
                const float wx = c < half ? -w.x : w.x, wy = c < half ? -w.y : w.y;
                v.x = __fadd_rn(__fmul_rn(v.x, cc.x), __fmul_rn(wx, ss.x));
                v.y = __fadd_rn(__fmul_rn(v.y, cc.y), __fmul_rn(wy, ss.y));
            }
            a = v.x * scale; b = v.y * scale;
        }
        uint32_t ph, pl;
        split2(a, b, ph, pl);
        const int64_t o = (((int64_t) (r / n) * heads + h) * np + r % n) * hdp + c;
        *(uint32_t*) (hi + o) = ph;
        *(uint32_t*) (lo + o) = pl;
    }
}

template <int HDP> struct L { static constexpr int LD = HDP + 8; };   // staged row: +16 bytes, ldmatrix rows in distinct banks

// one 64 x HDP tile of hi and lo (rows k0.. of a padded (segment, head) block) -> shared memory, cp.async
template <int HDP>
__device__ __forceinline__ void load_tile(const __half* __restrict__ ghi, const __half* __restrict__ glo, int64_t off, int rows,
                                          __half* shi, __half* slo, int tid)
{
    constexpr int LD = L<HDP>::LD, C = HDP / 8;   // 16-byte chunks per row
    for (int i = tid; i < rows * C; i += NW * 32)
    {
        const int r = i / C, c = (i % C) * 8;
        cpa16(shi + r * LD + c, ghi + off + (int64_t) r * HDP + c);
        cpa16(slo + r * LD + c, glo + off + (int64_t) r * HDP + c);
    }
}

template <int HDP, bool OUT_BF16 = false>
__global__ __launch_bounds__(NW * 32, 1) void attn_kernel(const __half* __restrict__ ws, void* __restrict__ out_v, int g, int n, int np,
                                                           int heads, int hd)
{
    constexpr int LD = L<HDP>::LD, KS = HDP / 16, NT = HDP / 8;
    extern __shared__ __align__(16) __half sm[];
    __half* kh = sm;                 // K hi / lo, V hi / lo: [64][LD] each (the Q tile passes through K / V first)
    __half* kl = kh + KT * LD;
    __half* vh = kl + KT * LD;
    __half* vl = vh + KT * LD;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gq = lane >> 2, t = lane & 3;
    const int q0 = blockIdx.x * QT, h = blockIdx.y, s = blockIdx.z;
    const int64_t plane = (int64_t) g * heads * np * HDP;           // one (tensor, hi / lo) plane of the workspace
    const int64_t hb = ((int64_t) s * heads + h) * np * HDP;        // (segment, head) block
    const __half *qh_g = ws, *ql_g = ws + plane, *kh_g = ws + 2 * plane, *kl_g = ws + 3 * plane, *vh_g = ws + 4 * plane, *vl_g = ws + 5 * plane;
    // Q: rows q0..q0+127 through the K (rows 0..63) and V (64..127) buffers
    load_tile<HDP>(qh_g, ql_g, hb + (int64_t) q0 * HDP, min(KT, np - q0), kh, kl, tid);
    if (q0 + KT < np) load_tile<HDP>(qh_g, ql_g, hb + (int64_t) (q0 + KT) * HDP, KT, vh, vl, tid);
    cpa_commit(); cpa_wait<0>();
    __syncthreads();
    uint32_t qa[KS][2][4];
    {
        const int r = (warp & 3) * 16 + (lane & 15), c = (lane >> 4) * 8;
        const __half* bh = warp < 4 ? kh : vh;
        const __half* bl = warp < 4 ? kl : vl;
        #pragma unroll
        for (int ks = 0; ks < KS; ++ks)
        {
            ldsm4(qa[ks][0], bh + r * LD + ks * 16 + c, false);
            ldsm4(qa[ks][1], bl + r * LD + ks * 16 + c, false);
        }
    }
    __syncthreads();
    load_tile<HDP>(kh_g, kl_g, hb, KT, kh, kl, tid);
    cpa_commit();
    float o[NT][4];
    #pragma unroll
    for (int j = 0; j < NT; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
    float m0 = -FLT_MAX, m1 = -FLT_MAX, l0 = 0.f, l1 = 0.f;   // rows gq, gq + 8 of this warp
    for (int k0 = 0; k0 < n; k0 += KT)
    {
        const int nv = min(KT, n - k0);
        // V(t) in flight during S(t)
        load_tile<HDP>(vh_g, vl_g, hb + (int64_t) k0 * HDP, KT, vh, vl, tid);
        cpa_commit();
        cpa_wait<1>();          // K(t) arrived
        __syncthreads();
        float sc[8][4];
        #pragma unroll
        for (int j = 0; j < 8; ++j) sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.f;
        #pragma unroll
        for (int jp = 0; jp < 4; ++jp)   // pairs of n-tiles (16 keys)
        {
            const int key = jp * 16 + (lane & 7) + ((lane >> 4) << 3);
            #pragma unroll
            for (int ks = 0; ks < KS; ++ks)
            {
                const int c = ks * 16 + ((lane >> 3) & 1) * 8;
                uint32_t bh[4], bl[4];
                ldsm4(bh, kh + key * LD + c, false);
                ldsm4(bl, kl + key * LD + c, false);
                mma16816(sc[2 * jp], qa[ks][1], bh[0], bh[1]);
                mma16816(sc[2 * jp], qa[ks][0], bl[0], bl[1]);
                mma16816(sc[2 * jp], qa[ks][0], bh[0], bh[1]);
                mma16816(sc[2 * jp + 1], qa[ks][1], bh[2], bh[3]);
                mma16816(sc[2 * jp + 1], qa[ks][0], bl[2], bl[3]);
                mma16816(sc[2 * jp + 1], qa[ks][0], bh[2], bh[3]);
            }
        }
        __syncthreads();        // every warp is done with K(t)
        if (k0 + KT < n) load_tile<HDP>(kh_g, kl_g, hb + (int64_t) (k0 + KT) * HDP, KT, kh, kl, tid);
        cpa_commit();           // (possibly empty: keeps the group count)
        // mask keys past the segment, online softmax (rows gq: c0 c1, gq + 8: c2 c3)
        float mx0 = -FLT_MAX, mx1 = -FLT_MAX;
        #pragma unroll
        for (int j = 0; j < 8; ++j)
        {
            const int c = j * 8 + 2 * t;
            if (c >= nv) { sc[j][0] = -FLT_MAX; sc[j][2] = -FLT_MAX; }
            if (c + 1 >= nv) { sc[j][1] = -FLT_MAX; sc[j][3] = -FLT_MAX; }
            mx0 = fmaxf(mx0, fmaxf(sc[j][0], sc[j][1]));
            mx1 = fmaxf(mx1, fmaxf(sc[j][2], sc[j][3]));
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1)); mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1)); mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
        const float n0 = fmaxf(m0, mx0), n1 = fmaxf(m1, mx1);
        const float c0 = m0 == -FLT_MAX ? 0.f : expf(m0 - n0), c1 = m1 == -FLT_MAX ? 0.f : expf(m1 - n1);
        float s0 = 0.f, s1 = 0.f;
        #pragma unroll
        for (int j = 0; j < 8; ++j)
        {
            sc[j][0] = sc[j][0] == -FLT_MAX ? 0.f : expf(sc[j][0] - n0);
            sc[j][1] = sc[j][1] == -FLT_MAX ? 0.f : expf(sc[j][1] - n0);
            sc[j][2] = sc[j][2] == -FLT_MAX ? 0.f : expf(sc[j][2] - n1);
            sc[j][3] = sc[j][3] == -FLT_MAX ? 0.f : expf(sc[j][3] - n1);
            s0 += sc[j][0] + sc[j][1]; s1 += sc[j][2] + sc[j][3];
        }
        s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
        s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
        l0 = l0 * c0 + s0; l1 = l1 * c1 + s1; m0 = n0; m1 = n1;
        cpa_wait<1>();          // V(t) arrived (K(t + 1) may still be in flight)
        __syncthreads();
        float ot[NT][4];
        #pragma unroll
        for (int j = 0; j < NT; ++j) ot[j][0] = ot[j][1] = ot[j][2] = ot[j][3] = 0.f;
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk)
        {
            uint32_t ph[4], pl[4];
            split2(sc[2 * kk][0], sc[2 * kk][1], ph[0], pl[0]);
            split2(sc[2 * kk][2], sc[2 * kk][3], ph[1], pl[1]);
            split2(sc[2 * kk + 1][0], sc[2 * kk + 1][1], ph[2], pl[2]);
            split2(sc[2 * kk + 1][2], sc[2 * kk + 1][3], ph[3], pl[3]);
            const int key = kk * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
            #pragma unroll
            for (int dp = 0; dp < NT / 2; ++dp)   // pairs of 8-dim tiles
            {
                const int c = dp * 16 + (lane >> 4) * 8;
                uint32_t bh[4], bl[4];
                ldsm4(bh, vh + key * LD + c, true);
                ldsm4(bl, vl + key * LD + c, true);
                mma16816(ot[2 * dp], pl, bh[0], bh[1]);
                mma16816(ot[2 * dp], ph, bl[0], bl[1]);
                mma16816(ot[2 * dp], ph, bh[0], bh[1]);
                mma16816(ot[2 * dp + 1], pl, bh[2], bh[3]);
                mma16816(ot[2 * dp + 1], ph, bl[2], bl[3]);
                mma16816(ot[2 * dp + 1], ph, bh[2], bh[3]);
            }
        }
        #pragma unroll
        for (int j = 0; j < NT; ++j)
        {
            o[j][0] = o[j][0] * c0 + ot[j][0]; o[j][1] = o[j][1] * c0 + ot[j][1];
            o[j][2] = o[j][2] * c1 + ot[j][2]; o[j][3] = o[j][3] * c1 + ot[j][3];
        }
        __syncthreads();        // every warp is done with V(t)
    }
    cpa_wait<0>();
    // out rows q0 + warp*16 + gq (+ 8), dims 8j + 2t (+1)
    const int64_t rs = (int64_t) heads * hd;
    const int r0 = q0 + warp * 16 + gq, r1 = r0 + 8;
    if constexpr (OUT_BF16) {
        __nv_bfloat16* ob = (__nv_bfloat16*) out_v + (int64_t) s * n * rs + (int64_t) h * hd;
        #pragma unroll
        for (int j = 0; j < NT; ++j)
        {
            const int d = j * 8 + 2 * t;
            if (d >= hd) continue;
            if (r0 < n) *(__nv_bfloat162*) (ob + (int64_t) r0 * rs + d) = __floats2bfloat162_rn(o[j][0] / l0, o[j][1] / l0);
            if (r1 < n) *(__nv_bfloat162*) (ob + (int64_t) r1 * rs + d) = __floats2bfloat162_rn(o[j][2] / l1, o[j][3] / l1);
        }
    } else {
        float* ob = (float*) out_v + (int64_t) s * n * rs + (int64_t) h * hd;
        #pragma unroll
        for (int j = 0; j < NT; ++j)
        {
            const int d = j * 8 + 2 * t;
            if (d >= hd) continue;
            if (r0 < n) *(float2*) (ob + (int64_t) r0 * rs + d) = make_float2(o[j][0] / l0, o[j][1] / l0);
            if (r1 < n) *(float2*) (ob + (int64_t) r1 * rs + d) = make_float2(o[j][2] / l1, o[j][3] / l1);
        }
    }
}

inline int hdp_of(int hd) { return hd <= 64 ? 64 : hd <= 80 ? 80 : 0; }

template <int HDP, bool OUT_BF16 = false>
int launch(const __half* ws, void* out, int g, int n, int np, int heads, int hd, cudaStream_t st)
{
    constexpr int SMEM = 4 * KT * L<HDP>::LD * 2;
    static bool init = false;
    if (!init)
    {
        cudaError_t e = cudaFuncSetAttribute(attn_kernel<HDP, OUT_BF16>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
        if (e != cudaSuccess) return (int) e;
        init = true;
    }
    const dim3 grid((n + QT - 1) / QT, heads, g);
    attn_kernel<HDP, OUT_BF16><<<grid, NW * 32, SMEM, st>>>(ws, out, g, n, np, heads, hd);
    return (int) cudaGetLastError();
}

}  // namespace vit

// Workspace of spark_vit_attn_f32x in halves: 6 planes (q, k, v x hi, lo) of g * heads * np * HDP, np = n rounded up to 128
// (whole query tiles). 0 for an unsupported head size (hd a multiple of 4 up to 80).
extern "C" int64_t spark_vit_attn_ws_halves(int g, int n, int heads, int hd)
{
    const int hdp = vit::hdp_of(hd);
    if (!hdp || hd % 4) return 0;
    const int64_t np = (n + vit::QT - 1) / vit::QT * vit::QT;
    return 6 * (int64_t) g * heads * np * hdp;
}
// Split rows [r0, r0 + nr) of one of q / k / v (which 0 / 1 / 2; x fp32 [nr, heads, hd], row stride xrs floats, e.g. one third
// of a fused qkv row) into the workspace: rotated by cos / sin [nr, hd] when given (NeoX rotate_half over the whole head, as a
// vision tower's 2D rope), times scale (the softmax scale for q, 1 for k / v). The workspace must be zeroed before the first
// split (pad rows).
extern "C" int spark_vit_attn_split(const float* x, int64_t xrs, const float* cs, const float* sn, int which, int r0, int nr, int g, int n,
                                    int heads, int hd, float scale, void* ws, cudaStream_t st)
{
    const int hdp = vit::hdp_of(hd);
    if (!hdp || hd % 4 || which < 0 || which > 2) return (int) cudaErrorInvalidValue;
    const int np = (n + vit::QT - 1) / vit::QT * vit::QT;
    const int64_t plane = (int64_t) g * heads * np * hdp;
    __half* hi = (__half*) ws + 2 * which * plane;
    const int64_t total = (int64_t) nr * heads * (hdp / 2);
    const int blocks = (int) ((total + 255) / 256 < 4096 ? (total + 255) / 256 : 4096);
    vit::split_kernel<<<blocks, 256, 0, st>>>(x, xrs, cs, sn, r0, nr, n, np, heads, hd, hdp, scale, hi, hi + plane);
    return (int) cudaGetLastError();
}
// out fp32 [g*n, heads, hd] (contiguous) = non-causal attention within each of the g segments of n rows, from the split workspace.
extern "C" int spark_vit_attn_f32x(const void* ws, float* out, int g, int n, int heads, int hd, cudaStream_t st)
{
    const int hdp = vit::hdp_of(hd);
    if (!hdp || hd % 4 || n <= 0 || g <= 0) return (int) cudaErrorInvalidValue;
    const int np = (n + vit::QT - 1) / vit::QT * vit::QT;
    if (hdp == 64) return vit::launch<64, false>((const __half*) ws, out, g, n, np, heads, hd, st);
    return vit::launch<80, false>((const __half*) ws, out, g, n, np, heads, hd, st);
}
extern "C" int spark_vit_attn_split_bf16(const void* x, int64_t xrs, const float* cs, const float* sn, int which, int r0, int nr, int g, int n,
                                         int heads, int hd, float scale, void* ws, cudaStream_t st)
{
    const int hdp = vit::hdp_of(hd);
    if (!hdp || hd % 4 || which < 0 || which > 2) return (int) cudaErrorInvalidValue;
    const int np = (n + vit::QT - 1) / vit::QT * vit::QT;
    const int64_t plane = (int64_t) g * heads * np * hdp;
    __half* hi = (__half*) ws + 2 * which * plane;
    const int64_t total = (int64_t) nr * heads * (hdp / 2);
    const int blocks = (int) ((total + 255) / 256 < 4096 ? (total + 255) / 256 : 4096);
    vit::split_bf16_kernel<<<blocks, 256, 0, st>>>((const __nv_bfloat16*) x, xrs, cs, sn, r0, nr, n, np, heads, hd, hdp, scale, hi, hi + plane);
    return (int) cudaGetLastError();
}
extern "C" int spark_vit_attn_f32x_bf16(const void* ws, void* out, int g, int n, int heads, int hd, cudaStream_t st)
{
    const int hdp = vit::hdp_of(hd);
    if (!hdp || hd % 4 || n <= 0 || g <= 0) return (int) cudaErrorInvalidValue;
    const int np = (n + vit::QT - 1) / vit::QT * vit::QT;
    if (hdp == 64) return vit::launch<64, true>((const __half*) ws, out, g, n, np, heads, hd, st);
    return vit::launch<80, true>((const __half*) ws, out, g, n, np, heads, hd, st);
}
