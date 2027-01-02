// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Skinny GEMV with BF16 weights and FP32 activations, exact in the weights: y[m, n] = sum_k x[m, k] * W[n, k] for decode /
// verify rows (M <= 64). W row-major [N, K] (the checkpoint's Linear orientation, bf16), x fp32 [M, K] (row stride ldx),
// y fp32 [M, N] (row stride ldy). Model-independent (first user: Qwen4's dense projections, HC, router, a/b, PLE).
//
// Numerics: tensor cores (mma m16n8k16 bf16, fp32 accumulation). The BF16 weights are the operand as stored (exact); every
// x element is split into three bf16 terms hi + mid + lo (8 + 8 + 8 mantissa bits: x itself for any normal fp32 value), so
// each product is the exact fp32 x * w. Each 32-wide chunk is summed by the tensor cores from zero (lo, mid, hi into one
// accumulator: the small terms first) and added to the fp32 accumulator; K slices are summed in slice order.
// Per output the work does not depend on M (the same chunks, slices and MMA sequence): results are batch-independent.
//
// Layout (as qwen_f16.cu gemv_tc_kernel): a warp computes 32 W rows (two m16 tiles) for all x rows (n8 tiles); inside each
// 32-wide k chunk lane t holds columns 8t..8t+7 of its rows (one 16-byte load per row and chunk) and the same permutation of
// k is applied to A and B, so every output sums the same products.
//
// The weight stream is the template policy `Src`: `Bf16Src` reads the raw BF16 rows; a C12-coded source (shim/c12*.cuh,
// 12 bits / weight, bit-exact) only has to provide the same 8 BF16 values per (row, chunk, lane) to plug in here.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdlib>
#include "pdl.cuh"
#include "topk_select.cuh"
#include <cuda_fp8.h>
#include <cfloat>

namespace sbf16 {

struct Bf16Src
{
    const __nv_bfloat16* w;
    int K;
    // 8 bf16 of row `row`, columns kc + 8t .. kc + 8t + 7 (as 4 x bf16x2 words); streaming load (read once per pass)
    __device__ __forceinline__ uint4 load(int row, int kc, int t) const
    {
        return __ldcs((const uint4*) (w + (int64_t) row * K + kc + 8 * t));
    }
};

__device__ __forceinline__ void mma_bf16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1)
{
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t pack_bf2(__nv_bfloat16 a, __nv_bfloat16 b)
{
    return (uint32_t) __bfloat16_as_ushort(a) | ((uint32_t) __bfloat16_as_ushort(b) << 16);
}
// two e4m3 bytes -> bf16x2 (exact)
__device__ __forceinline__ uint32_t cvt2_bf8(uint32_t two)
{
    const __half2_raw r = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) two, __NV_E4M3);
    const float2 f = __half22float2(*reinterpret_cast<const half2*>(&r));
    const __nv_bfloat162 b = __floats2bfloat162_rn(f.x, f.y);
    return *reinterpret_cast<const uint32_t*>(&b);
}
// (v0, v1) -> bf16x2 words hi, mid, lo with v = hi + mid + lo exactly (normal fp32 v; the residuals are exact in fp32)
__device__ __forceinline__ void split3(float v0, float v1, uint32_t& hi, uint32_t& mid, uint32_t& lo)
{
    const __nv_bfloat16 h0 = __float2bfloat16_rn(v0), h1 = __float2bfloat16_rn(v1);
    const float r0 = v0 - __bfloat162float(h0), r1 = v1 - __bfloat162float(h1);
    const __nv_bfloat16 m0 = __float2bfloat16_rn(r0), m1 = __float2bfloat16_rn(r1);
    const __nv_bfloat16 l0 = __float2bfloat16_rn(r0 - __bfloat162float(m0)), l1 = __float2bfloat16_rn(r1 - __bfloat162float(m1));
    hi = pack_bf2(h0, h1); mid = pack_bf2(m0, m1); lo = pack_bf2(l0, l1);
}

// grid (ceil(N / 128), S), 128 threads = 4 warps x 32 W rows. MT8 = ceil(M / 8) x-row tiles, PF chunks of weights in flight.
template <class Src, int MT8, int PF = (MT8 <= 2 ? 4 : MT8 <= 4 ? 3 : 2)>
__global__ __launch_bounds__(128) void gemv_kernel(const float* __restrict__ x, int64_t ldx, int M, const Src src,
                                                   int K, int N, int kslice, float* __restrict__ part, float* __restrict__ y, int64_t ldy)
{
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int n0 = (blockIdx.x * 4 + warp) * 32;
    if (n0 >= N) return;
    const int k0 = blockIdx.y * kslice, k1 = min(K, k0 + kslice);
    float c[2][MT8][4];
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt)
        #pragma unroll
        for (int nt = 0; nt < MT8; ++nt) c[mt][nt][0] = c[mt][nt][1] = c[mt][nt][2] = c[mt][nt][3] = 0.f;
    int wrow[4];
    bool wv[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        const int row = n0 + (i >> 1) * 16 + (i & 1) * 8 + g;
        wv[i] = row < N;
        wrow[i] = wv[i] ? row : 0;
    }
    const float* xr[MT8];
    bool xv[MT8];
    #pragma unroll
    for (int nt = 0; nt < MT8; ++nt) { const int r = nt * 8 + g; xv[nt] = r < M; xr[nt] = x + (int64_t) (xv[nt] ? r : 0) * ldx + 8 * t; }
    uint4 wn[PF][4];
    auto ldw = [&](int kc, uint4 (&d)[4]) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) d[i] = wv[i] && kc < k1 ? src.load(wrow[i], kc, t) : make_uint4(0, 0, 0, 0);
    };
    #pragma unroll
    for (int d = 0; d < PF; ++d) ldw(k0 + 32 * d, wn[d]);
    for (int kb = k0; kb < k1; kb += 32 * PF)
    #pragma unroll
    for (int d = 0; d < PF; ++d)
    {
        const int kc = kb + 32 * d;
        if (kc >= k1) break;
        uint4 wa[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) wa[i] = wn[d][i];
        ldw(kc + 32 * PF, wn[d]);
        #pragma unroll
        for (int nt = 0; nt < MT8; ++nt)
        {
            if (nt * 8 >= M) break;   // warp-uniform
            float4 xa = make_float4(0.f, 0.f, 0.f, 0.f), xb = xa;
            if (xv[nt]) { xa = *(const float4*) (xr[nt] + kc); xb = *(const float4*) (xr[nt] + kc + 4); }
            uint32_t hi[4], mi[4], lo[4];
            split3(xa.x, xa.y, hi[0], mi[0], lo[0]); split3(xa.z, xa.w, hi[1], mi[1], lo[1]);
            split3(xb.x, xb.y, hi[2], mi[2], lo[2]); split3(xb.z, xb.w, hi[3], mi[3], lo[3]);
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt)
            {
                const uint32_t a0[4] = {wa[2 * mt].x, wa[2 * mt + 1].x, wa[2 * mt].y, wa[2 * mt + 1].y};
                const uint32_t a1[4] = {wa[2 * mt].z, wa[2 * mt + 1].z, wa[2 * mt].w, wa[2 * mt + 1].w};
                float tmp[4] = {0.f, 0.f, 0.f, 0.f};
                mma_bf16(tmp, a0, lo[0], lo[1]);
                mma_bf16(tmp, a1, lo[2], lo[3]);
                mma_bf16(tmp, a0, mi[0], mi[1]);
                mma_bf16(tmp, a1, mi[2], mi[3]);
                mma_bf16(tmp, a0, hi[0], hi[1]);
                mma_bf16(tmp, a1, hi[2], hi[3]);
                #pragma unroll
                for (int i = 0; i < 4; ++i) c[mt][nt][i] += tmp[i];
            }
        }
    }
    // c[mt][nt]: (W row n0 + 16 mt + g (+8), x row 8 nt + 2t (+1))
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt)
        #pragma unroll
        for (int nt = 0; nt < MT8; ++nt)
            #pragma unroll
            for (int i = 0; i < 4; ++i)
            {
                const int n = n0 + mt * 16 + g + (i >= 2 ? 8 : 0), m = nt * 8 + 2 * t + (i & 1);
                if (n < N && m < M)
                {
                    if (y) y[(int64_t) m * ldy + n] = c[mt][nt][i];
                    else part[((int64_t) blockIdx.y * M + m) * N + n] = c[mt][nt][i];
                }
            }
}

__global__ void sum_kernel(const float* __restrict__ part, int S, int M, int N, float* __restrict__ y, int64_t ldy)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M * N) return;
    int m = i / N, n = i % N;
    float v = 0.f;
    for (int s = 0; s < S; ++s) v += part[(int64_t) s * M * N + i];
    y[(int64_t) m * ldy + n] = v;
}

// K slices: one when the W rows give >= 256 warps, else about 384 warps in all (slices of a multiple of 32 columns)
// QWEN4_GEMV_WARPS (read once; M11, L1, default 384): the grouped GEMV's (gemv_multi) K-slice target of warp tasks per launch. More slices put more
// weight bytes in flight per launch but change each output's summation order (not bitwise the default).
static int slice_target()
{
    static const int t = [] { const char* e = std::getenv("QWEN4_GEMV_WARPS"); const int v = e ? std::atoi(e) : 0; return v > 0 ? v : 384; }();
    return t;
}
static int slices(int N, int K, int* kslice, int tg = 384)
{
    const int w = (N + 31) / 32, S = w >= tg * 2 / 3 ? 1 : (tg + w - 1) / w;
    const int ks = ((K + S - 1) / S + 31) / 32 * 32;
    *kslice = ks;
    return (K + ks - 1) / ks;
}

template <class Src>
static int launch(const float* x, int64_t ldx, int M, const Src& src, int K, int N, float* y, int64_t ldy, float* part, cudaStream_t st)
{
    if (M < 1 || M > 64 || K % 32 || N < 1) return (int) cudaErrorInvalidValue;
    int ks;
    const int S = slices(N, K, &ks);
    dim3 grid((N + 127) / 128, S);
    float* yo = S == 1 ? y : nullptr;
    switch ((M + 7) / 8)
    {
#define G(m8) case m8: gemv_kernel<Src, m8><<<grid, 128, 0, st>>>(x, ldx, M, src, K, N, ks, part, yo, ldy); break;
        G(1) G(2) G(3) G(4) G(5) G(6) G(7) G(8)
#undef G
    }
    if (S > 1) sum_kernel<<<(M * N + 255) / 256, 256, 0, st>>>(part, S, M, N, y, ldy);
    return (int) cudaGetLastError();
}


// ---------------------------------------------------------------------------------------------------------------------
// M5a: C12-coded weights (shim/c12.cuh format, 12 bits / weight, bit-exact) and the grouped launch.
//
// C12Src reads the C12 coding of a BF16 W [N, K] (m8: sign | 7-bit mantissa per weight, e4: 4-bit exponent index below the
// row's maximum exponent eb, 15 = escape; escapes as exact BF16 bits in a CSR per row; storage order of c12.cuh, whose lane
// k-permutation is this kernel's: lane t of chunk c holds k = 32 c + 8 t .. + 7). It is decoded straight to the BF16 bits
// (sign << 15 | exponent << 7 | mantissa), i.e. exactly the operand Bf16Src loads, and fed to the same MMA sequence: the
// output is bitwise the BF16 path's. Loads are per quad (4 chunks = 128 k: two 16-byte m8 words + one 16-byte e4 word per
// row and lane, 48 bytes instead of 64); a K slice starting or ending inside a quad loads only the pairs it needs and skips
// the chunks outside it (the BF16 path's slices, multiples of 32 columns, are kept: same partial sums).
// Requirements (host-checked at encode time): K % 128 == 0, every row's eb >= 15 (no borrow in the exponent subtraction).
struct C12Src
{
    const uint8_t* m8;
    const uint8_t* e4;
    const uint8_t* eb;
    const int* ep;        // escape CSR row pointers [rows + 1]
    const int* ec;        // escape columns (ascending per row)
    const uint16_t* ev;   // escape BF16 bits
    int K;
};
struct C12Buf { uint4 a, b, e; };

__device__ __noinline__ uint32_t c12x_escape(const C12Src s, int row, int col)
{
    for (int i = s.ep[row], e = s.ep[row + 1]; i < e; ++i)
        if (s.ec[i] == col) return s.ev[i];
    return 0x7fc0u;   // unreachable for a verified coding (NaN makes a broken table visible)
}
// chunk u (0..3) of a quad buffer -> the 8 BF16 weights k = 32 c + 8 t .. + 7 as 4 bf16x2 words (Bf16Src's operand)
template <int u>
__device__ __forceinline__ uint4 c12_chunk(const C12Buf& d, uint32_t eb7, const C12Src& s, int row, int col0)
{
    const uint4 P = u < 2 ? d.a : d.b;
    const uint32_t mlo = (u & 1) ? P.z : P.x, mhi = (u & 1) ? P.w : P.y;
    const uint32_t e = u == 0 ? d.e.x : u == 1 ? d.e.y : u == 2 ? d.e.z : d.e.w;
    const uint32_t elo = e & 0x0f0f0f0fu, ehi = (e >> 4) & 0x0f0f0f0fu;
    uint32_t w[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j)
    {
        const uint32_t mw = j < 2 ? mlo : mhi;
        const uint32_t jj = (j & 1) * 2;
        // bytes [b, b, b', b'] & 0x807f807f: sign to bit 15, mantissa to bits 0..6 of each half
        const uint32_t ms = __byte_perm(mw, 0, jj | jj << 4 | (jj + 1) << 8 | (jj + 1) << 12) & 0x807f807fu;
        // exponent indices of weights 2j, 2j + 1 into the two halves
        const uint32_t x = __byte_perm(elo, ehi, j | j << 4 | (4 + j) << 8 | (4 + j) << 12) & 0x000f000fu;
        w[j] = ms | (eb7 - (x << 7));
    }
    if (__builtin_expect((e & (e >> 1) & (e >> 2) & (e >> 3) & 0x11111111u) != 0, 0))
    {
        #pragma unroll 1
        for (int i = 0; i < 8; ++i)
            if (((e >> (4 * i)) & 0xfu) == 15u)
            {
                const uint32_t v = c12x_escape(s, row, col0 + i);
                w[i >> 1] = (i & 1) ? (w[i >> 1] & 0xffffu) | (v << 16) : (w[i >> 1] & 0xffff0000u) | v;
            }
    }
    return make_uint4(w[0], w[1], w[2], w[3]);
}

// One 32-wide chunk of the MMA sequence of gemv_kernel (same operand order, same accumulation): wa = 4 rows' operands.
// silu(g) * u of qwen_moe.cu silu_mul_kernel (the same expression)
__device__ __forceinline__ float silu_mul(float g, float u) { const float sl = g / (1.0f + expf(-g)); return sl * u; }
// GU (gated input): x = silu(x) * u elementwise, u at the same offsets as x plus `ud` floats (M5a: shared expert down)
template <int MT8, bool GU = false, int XTERMS = 3>
__device__ __forceinline__ void chunk_mma(float (&c)[2][MT8][4], const uint4 (&wa)[4], const float* const (&xr)[MT8],
                                          const bool (&xv)[MT8], int kc, int M, int64_t ud = 0)
{
    #pragma unroll
    for (int nt = 0; nt < MT8; ++nt)
    {
        if (nt * 8 >= M) break;   // warp-uniform
        float4 xa = make_float4(0.f, 0.f, 0.f, 0.f), xb = xa;
        if (xv[nt]) { xa = *(const float4*) (xr[nt] + kc); xb = *(const float4*) (xr[nt] + kc + 4); }
        if (GU && xv[nt])
        {
            const float4 ua = *(const float4*) (xr[nt] + ud + kc), ub = *(const float4*) (xr[nt] + ud + kc + 4);
            xa = make_float4(silu_mul(xa.x, ua.x), silu_mul(xa.y, ua.y), silu_mul(xa.z, ua.z), silu_mul(xa.w, ua.w));
            xb = make_float4(silu_mul(xb.x, ub.x), silu_mul(xb.y, ub.y), silu_mul(xb.z, ub.z), silu_mul(xb.w, ub.w));
        }
        if constexpr (XTERMS == 1)
        {
            const __nv_bfloat162 b0 = __floats2bfloat162_rn(xa.x, xa.y), b1 = __floats2bfloat162_rn(xa.z, xa.w);
            const __nv_bfloat162 b2 = __floats2bfloat162_rn(xb.x, xb.y), b3 = __floats2bfloat162_rn(xb.z, xb.w);
            const uint32_t hi[4] = {*reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1),
                                    *reinterpret_cast<const uint32_t*>(&b2), *reinterpret_cast<const uint32_t*>(&b3)};
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt)
            {
                const uint32_t a0[4] = {wa[2 * mt].x, wa[2 * mt + 1].x, wa[2 * mt].y, wa[2 * mt + 1].y};
                const uint32_t a1[4] = {wa[2 * mt].z, wa[2 * mt + 1].z, wa[2 * mt].w, wa[2 * mt + 1].w};
                mma_bf16(c[mt][nt], a0, hi[0], hi[1]);
                mma_bf16(c[mt][nt], a1, hi[2], hi[3]);
            }
        }
        else
        {
            uint32_t hi[4], mi[4], lo[4];
            split3(xa.x, xa.y, hi[0], mi[0], lo[0]); split3(xa.z, xa.w, hi[1], mi[1], lo[1]);
            split3(xb.x, xb.y, hi[2], mi[2], lo[2]); split3(xb.z, xb.w, hi[3], mi[3], lo[3]);
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt)
            {
                const uint32_t a0[4] = {wa[2 * mt].x, wa[2 * mt + 1].x, wa[2 * mt].y, wa[2 * mt + 1].y};
                const uint32_t a1[4] = {wa[2 * mt].z, wa[2 * mt + 1].z, wa[2 * mt].w, wa[2 * mt + 1].w};
                float tmp[4] = {0.f, 0.f, 0.f, 0.f};
                mma_bf16(tmp, a0, lo[0], lo[1]);
                mma_bf16(tmp, a1, lo[2], lo[3]);
                mma_bf16(tmp, a0, mi[0], mi[1]);
                mma_bf16(tmp, a1, mi[2], mi[3]);
                mma_bf16(tmp, a0, hi[0], hi[1]);
                mma_bf16(tmp, a1, hi[2], hi[3]);
                #pragma unroll
                for (int i = 0; i < 4; ++i) c[mt][nt][i] += tmp[i];
            }
        }
    }
}

// A GEMV of the grouped launch: weights (BF16 rows, or C12 when e4 != nullptr), output, K slicing (slices(): the single
// launch's), the slice partials and the per-128-row-block arrival counters of the fused slice sum.
struct Job
{
    const void* w;            // BF16 W [N, K], or the C12 m8
    const uint8_t* e4;        // C12: e4, eb, escape CSR; nullptr for BF16
    const uint8_t* eb;
    const int* ep;
    const int* ec;
    const uint16_t* ev;
    float* y;
    int64_t ldy;
    float* part;              // [S, M, N] when S > 1
    unsigned* cnt;            // [ceil(N / 128)] zero-initialized, left zeroed (S > 1)
    int N, K, S, ks, b0;      // b0: first block of this job in the grid
};
constexpr int MAXJ = 6;
struct Jobs { Job j[MAXJ]; int n; const int* guard; int64_t ud; };   // ud: gated input (silu(x) * u, u = x + ud) when the kernel's GU   // guard: if set and *guard == 0 the launch does nothing

// tile of one block (4 warps x 32 rows, one K slice) of job J: BF16 source
template <int MT8, int PF, bool GU = false, int XTERMS = 3>
__device__ __forceinline__ void tile_bf16(float (&c)[2][MT8][4], const Job& J, const int (&wrow)[4], const bool (&wv)[4],
                                          const float* const (&xr)[MT8], const bool (&xv)[MT8], int M, int k0, int k1, int t, int64_t ud = 0)
{
    const Bf16Src src{(const __nv_bfloat16*) J.w, J.K};
    uint4 wn[PF][4];
    auto ldw = [&](int kc, uint4 (&d)[4]) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) d[i] = wv[i] && kc < k1 ? src.load(wrow[i], kc, t) : make_uint4(0, 0, 0, 0);
    };
    #pragma unroll
    for (int d = 0; d < PF; ++d) ldw(k0 + 32 * d, wn[d]);
    pdl_wait();   // (PDL launch) the weights above are in flight; x is the previous kernel's output
    for (int kb = k0; kb < k1; kb += 32 * PF)
    #pragma unroll
    for (int d = 0; d < PF; ++d)
    {
        const int kc = kb + 32 * d;
        if (kc >= k1) break;
        uint4 wa[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) wa[i] = wn[d][i];
        ldw(kc + 32 * PF, wn[d]);
        chunk_mma<MT8, GU, XTERMS>(c, wa, xr, xv, kc, M, ud);
    }
}
// C12 source: quads of 4 chunks, PFQ quads in flight
template <int MT8, int PFQ, bool GU = false, int XTERMS = 3>
__device__ __forceinline__ void tile_c12(float (&c)[2][MT8][4], const Job& J, const int (&wrow)[4], const bool (&wv)[4],
                                         const float* const (&xr)[MT8], const bool (&xv)[MT8], int M, int k0, int k1, int t, int64_t ud = 0)
{
    const C12Src s{(const uint8_t*) J.w, J.e4, J.eb, J.ep, J.ec, J.ev, J.K};
    const int c0 = k0 >> 5, c1 = k1 >> 5, q0 = c0 >> 2, q1 = (c1 + 3) >> 2;
    uint32_t eb7[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) { const uint32_t e = s.eb[wrow[i]]; eb7[i] = e << 7 | e << 23; }
    C12Buf buf[PFQ][4];
    auto ldq = [&](int q, C12Buf (&d)[4]) {
        const bool in = q < q1, lo = in && 4 * q + 1 >= c0 && 4 * q < c1, hi = in && 4 * q + 3 >= c0 && 4 * q + 2 < c1;
        #pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            const uint8_t* pm = s.m8 + (((int64_t) wrow[i] * (s.K >> 6) + 2 * q) * 4 + t) * 16;
            const uint8_t* pe = s.e4 + (((int64_t) wrow[i] * (s.K >> 7) + q) * 4 + t) * 16;
            d[i].a = wv[i] && lo ? __ldcs((const uint4*) pm) : make_uint4(0, 0, 0, 0);
            d[i].b = wv[i] && hi ? __ldcs((const uint4*) (pm + 64)) : make_uint4(0, 0, 0, 0);
            d[i].e = wv[i] && in ? __ldcs((const uint4*) pe) : make_uint4(0, 0, 0, 0);
        }
    };
    #pragma unroll
    for (int d = 0; d < PFQ; ++d) ldq(q0 + d, buf[d]);
    pdl_wait();
    for (int qb = q0; qb < q1; qb += PFQ)
    #pragma unroll
    for (int d = 0; d < PFQ; ++d)
    {
        const int q = qb + d;
        if (q >= q1) break;
        C12Buf cur[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) cur[i] = buf[d][i];
        ldq(q + PFQ, buf[d]);
        #pragma unroll
        for (int u = 0; u < 4; ++u)
        {
            const int cc = 4 * q + u;
            if (cc < c0 || cc >= c1) continue;   // warp-uniform
            uint4 wa[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i)
            {
                switch (u)
                {
                case 0: wa[i] = c12_chunk<0>(cur[i], eb7[i], s, wrow[i], 32 * cc + 8 * t); break;
                case 1: wa[i] = c12_chunk<1>(cur[i], eb7[i], s, wrow[i], 32 * cc + 8 * t); break;
                case 2: wa[i] = c12_chunk<2>(cur[i], eb7[i], s, wrow[i], 32 * cc + 8 * t); break;
                default: wa[i] = c12_chunk<3>(cur[i], eb7[i], s, wrow[i], 32 * cc + 8 * t); break;
                }
            }
            chunk_mma<MT8, GU, XTERMS>(c, wa, xr, xv, 32 * cc, M, ud);
        }
    }
}

// Grouped GEMV: every job's blocks in one grid (block b of job j: 128-row block (b - b0) / S, K slice (b - b0) % S). Per
// output the chunks, slices and MMA sequence of gemv_kernel; S > 1: the block that completes a 128-row block's slices sums
// them in slice order from zero (sum_kernel's order: bitwise the two-kernel result) and resets the counter.
template <int MT8, bool C12, bool GU = false, int XTERMS = 3>
__global__ __launch_bounds__(128) void gemv_multi_kernel(const float* __restrict__ x, int64_t ldx, int M, const Jobs jobs, int deep)
{
    (void) deep;
    if (jobs.guard && *(volatile const int*) jobs.guard == 0) return;
    int jn = 0;
    #pragma unroll 1
    while (jn + 1 < jobs.n && (int) blockIdx.x >= jobs.j[jn + 1].b0) ++jn;
    const Job& J = jobs.j[jn];
    const int lb = blockIdx.x - J.b0, rb = lb / J.S, sl = lb % J.S;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int n0 = (rb * 4 + warp) * 32;
    const int k0 = sl * J.ks, k1 = min(J.K, k0 + J.ks);
    if (n0 < J.N)
    {
        float c[2][MT8][4];
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt)
            #pragma unroll
            for (int nt = 0; nt < MT8; ++nt) c[mt][nt][0] = c[mt][nt][1] = c[mt][nt][2] = c[mt][nt][3] = 0.f;
        int wrow[4];
        bool wv[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            const int row = n0 + (i >> 1) * 16 + (i & 1) * 8 + g;
            wv[i] = row < J.N;
            wrow[i] = wv[i] ? row : 0;
        }
        const float* xr[MT8];
        bool xv[MT8];
        #pragma unroll
        for (int nt = 0; nt < MT8; ++nt) { const int r = nt * 8 + g; xv[nt] = r < M; xr[nt] = x + (int64_t) (xv[nt] ? r : 0) * ldx + 8 * t; }
        if (C12 && J.e4) tile_c12<MT8, 1, GU, XTERMS>(c, J, wrow, wv, xr, xv, M, k0, k1, t, jobs.ud);
        else tile_bf16<MT8, 2, GU, XTERMS>(c, J, wrow, wv, xr, xv, M, k0, k1, t, jobs.ud);
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt)
            #pragma unroll
            for (int nt = 0; nt < MT8; ++nt)
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                {
                    const int n = n0 + mt * 16 + g + (i >= 2 ? 8 : 0), m = nt * 8 + 2 * t + (i & 1);
                    if (n < J.N && m < M)
                    {
                        if (J.S == 1) J.y[(int64_t) m * J.ldy + n] = c[mt][nt][i];
                        else J.part[((int64_t) sl * M + m) * J.N + n] = c[mt][nt][i];
                    }
                }
    }
    else pdl_wait();
    if (J.S == 1) return;
    __shared__ int last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(&J.cnt[rb], 1u) == (unsigned) J.S - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    const int nb = rb * 128, nn = min(128, J.N - nb);
    const int64_t sst = (int64_t) M * J.N;
    for (int i = threadIdx.x; i < M * nn; i += 128)
    {
        const int m = i / nn, n = nb + i % nn;
        const float* pp = J.part + (int64_t) m * J.N + n;
        // sum_kernel's order (0 + p0 + p1 + ..); the loads of 16 slices are issued before their adds
        float v = 0.f;
        int s = 0;
        for (; s + 16 <= J.S; s += 16)
        {
            float a[16];
            #pragma unroll
            for (int u = 0; u < 16; ++u) a[u] = __ldcg(pp + (s + u) * sst);
            #pragma unroll
            for (int u = 0; u < 16; ++u) v += a[u];
        }
        for (; s < J.S; ++s) v += __ldcg(pp + s * sst);
        J.y[(int64_t) m * J.ldy + n] = v;
    }
    if (threadIdx.x == 0) J.cnt[rb] = 0;
}

// ---- M5b: decode-row HC (Qwen4 BF16 HC) GEMVs with their elementwise neighbours fused (L0) ----
// hc_down_kernel: d = n @ Wd^T (Wd [N = RK (+ 4 inject), K = 4 D]) with gemv_multi_kernel's per-output arithmetic (same chunks,
//   K slices of slices(N, K), MMA sequence, slice sum 0 + p0 + p1 .. in order), one warp per (32-row group, slice) task (no idle
//   warps: the 128-row blocks of the grouped launch left 3 of 4 warps idle in the last block of N = 260), the slice sum by the
//   group's last-arriving warp, followed by qhc::mid2_kernel's expressions: t = silu(d / 4) (o < RK), post = 2 sigmoid(d / 4)
//   (inject rows) -- d is never stored.
// hc_upmix_kernel: g = t @ Wu^T (Wu [4 D, RK], one K slice as slices(4 D, RK)) with a warp's 32 W rows taken as 8 columns j of all
//   4 streams (rows s D + j), so every lane holds the 4 streams of its (x row, j) and forms qhc::mix2_kernel's
//   mixed = ((v0 + v1) + (v2 + v3)) / 4, v_s = n_s / (1 + exp(-g_s)) in registers -- g is never stored.
// Bitwise the grouped GEMV + qwen_hc_mid2 / + qwen_hc_mix2 (test_kern_m5b.py hcdec).
template <int MT8, bool C12 = false, int XTERMS = 3>
__global__ __launch_bounds__(128) void hc_down_kernel(const float* __restrict__ x, int64_t ldx, int M, Job J, int N,
                                                      int K, int S, int ks, int RK, float* __restrict__ part, unsigned* __restrict__ cnt,
                                                      float* __restrict__ t_out, float* __restrict__ post)
{
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int task = blockIdx.x * 4 + (threadIdx.x >> 5), ngr = (N + 31) / 32;
    if (task >= ngr * S) return;
    const int gr = task / S, sl = task % S, n0 = gr * 32;
    const int k0 = sl * ks, k1 = min(K, k0 + ks);
    float c[2][MT8][4];
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt)
        #pragma unroll
        for (int nt = 0; nt < MT8; ++nt) c[mt][nt][0] = c[mt][nt][1] = c[mt][nt][2] = c[mt][nt][3] = 0.f;
    int wrow[4];
    bool wv[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        const int row = n0 + (i >> 1) * 16 + (i & 1) * 8 + g;
        wv[i] = row < N;
        wrow[i] = wv[i] ? row : 0;
    }
    const float* xr[MT8];
    bool xv[MT8];
    #pragma unroll
    for (int nt = 0; nt < MT8; ++nt) { const int r = nt * 8 + g; xv[nt] = r < M; xr[nt] = x + (int64_t) (xv[nt] ? r : 0) * ldx + 8 * t; }
    if constexpr (C12) tile_c12<MT8, 1, false, XTERMS>(c, J, wrow, wv, xr, xv, M, k0, k1, t);
    else tile_bf16<MT8, 2, false, XTERMS>(c, J, wrow, wv, xr, xv, M, k0, k1, t);
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt)
        #pragma unroll
        for (int nt = 0; nt < MT8; ++nt)
            #pragma unroll
            for (int i = 0; i < 4; ++i)
            {
                const int n = n0 + mt * 16 + g + (i >= 2 ? 8 : 0), m = nt * 8 + 2 * t + (i & 1);
                if (n < N && m < M) part[((int64_t) sl * M + m) * N + n] = c[mt][nt][i];
            }
    __threadfence();
    __syncwarp();
    unsigned last = 0;
    if (lane == 0) last = atomicAdd(&cnt[gr], 1u) == (unsigned) S - 1;
    last = __shfl_sync(0xffffffffu, last, 0);
    if (!last) return;
    __threadfence();
    const int nn = min(32, N - n0);
    const int64_t sst = (int64_t) M * N;
    for (int i = lane; i < M * nn; i += 32)
    {
        const int m = i / nn, n = n0 + i % nn;
        const float* pp = part + (int64_t) m * N + n;
        float v = 0.f;
        int s = 0;
        for (; s + 16 <= S; s += 16)
        {
            float a[16];
            #pragma unroll
            for (int u = 0; u < 16; ++u) a[u] = __ldcg(pp + (s + u) * sst);
            #pragma unroll
            for (int u = 0; u < 16; ++u) v += a[u];
        }
        for (; s < S; ++s) v += __ldcg(pp + s * sst);
        // qhc::mid2_kernel
        if (n < RK) { const float a = v * 0.25f; t_out[m * RK + n] = a / (1.0f + __expf(-a)); }
        else if (post) post[m * 4 + (n - RK)] = 2.0f / (1.0f + __expf(-v * 0.25f));
    }
    if (lane == 0) cnt[gr] = 0;
}
template <int MT8, bool C12 = false, int XTERMS = 3>
__global__ __launch_bounds__(128) void hc_upmix_kernel(const float* __restrict__ x, int64_t ldx, int M, Job J, int D,
                                                       int K, const float* __restrict__ nb, float* __restrict__ mixed, int64_t ldm)
{
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int j0 = (blockIdx.x * 4 + warp) * 8;
    if (j0 >= D) return;
    float c[2][MT8][4];
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt)
        #pragma unroll
        for (int nt = 0; nt < MT8; ++nt) c[mt][nt][0] = c[mt][nt][1] = c[mt][nt][2] = c[mt][nt][3] = 0.f;
    // fragment row (i >> 1) * 16 + (i & 1) * 8 + g = stream 2 (i >> 1) + (i & 1), column j0 + g
    int wrow[4];
    bool wv[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) { wrow[i] = (2 * (i >> 1) + (i & 1)) * D + j0 + g; wv[i] = true; }
    const float* xr[MT8];
    bool xv[MT8];
    #pragma unroll
    for (int nt = 0; nt < MT8; ++nt) { const int r = nt * 8 + g; xv[nt] = r < M; xr[nt] = x + (int64_t) (xv[nt] ? r : 0) * ldx + 8 * t; }
    if constexpr (C12) tile_c12<MT8, 1, false, XTERMS>(c, J, wrow, wv, xr, xv, M, 0, K, t);
    else tile_bf16<MT8, 2, false, XTERMS>(c, J, wrow, wv, xr, xv, M, 0, K, t);
    const int F = 4 * D, j = j0 + g;
    #pragma unroll
    for (int nt = 0; nt < MT8; ++nt)
        #pragma unroll
        for (int e = 0; e < 2; ++e)
        {
            const int m = nt * 8 + 2 * t + e;
            if (m >= M) continue;
            const float* nr = nb + (int64_t) m * F;
            // c[mt][nt][2 h + e]: stream 2 mt + h
            const float v0 = nr[j] / (1.0f + __expf(-c[0][nt][e])), v1 = nr[D + j] / (1.0f + __expf(-c[0][nt][2 + e]));
            const float v2 = nr[2 * D + j] / (1.0f + __expf(-c[1][nt][e])), v3 = nr[3 * D + j] / (1.0f + __expf(-c[1][nt][2 + e]));
            mixed[(int64_t) m * ldm + j] = ((v0 + v1) + (v2 + v3)) * 0.25f;
        }
}

// load-time proof: every weight decoded by c12_chunk equals its BF16 source bits (one thread per row, quad, lane)
__global__ void c12_verify_kernel(const uint16_t* __restrict__ W, const C12Src s, int N, unsigned long long* bad)
{
    const int64_t id = (int64_t) blockIdx.x * blockDim.x + threadIdx.x, per = (int64_t) (s.K >> 7) * 4;
    if (id >= (int64_t) N * per) return;
    const int row = (int) (id / per), q = (int) ((id % per) >> 2), t = (int) (id & 3);
    C12Buf d;
    const uint8_t* pm = s.m8 + (((int64_t) row * (s.K >> 6) + 2 * q) * 4 + t) * 16;
    d.a = *(const uint4*) pm;
    d.b = *(const uint4*) (pm + 64);
    d.e = *(const uint4*) (s.e4 + (((int64_t) row * (s.K >> 7) + q) * 4 + t) * 16);
    const uint32_t e = s.eb[row], eb7 = e << 7 | e << 23;
    unsigned n = 0;
    #pragma unroll
    for (int u = 0; u < 4; ++u)
    {
        const int col = 128 * q + 32 * u + 8 * t;
        uint4 v;
        switch (u)
        {
        case 0: v = c12_chunk<0>(d, eb7, s, row, col); break;
        case 1: v = c12_chunk<1>(d, eb7, s, row, col); break;
        case 2: v = c12_chunk<2>(d, eb7, s, row, col); break;
        default: v = c12_chunk<3>(d, eb7, s, row, col); break;
        }
        const uint32_t got[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int i = 0; i < 8; ++i) n += ((got[i >> 1] >> (16 * (i & 1))) & 0xffffu) != W[(int64_t) row * s.K + col + i];
    }
    if (n) atomicAdd(bad, (unsigned long long) n);
}


// ---- M5a output head: coarse FP8 pass + exact rescoring of the candidates (QWEN4_HEAD=coarse) and the FP8 head (=fp8).
// FP8 copy of the head: q [V, K] e4m3 per row (scale amax / 448), and per row the bound coefficient
//   b_n >= ||w_n - s_n q_n||_2 + 2^-12 max(||w_n||_2, ||s_n q_n||_2),
// so that for any x: |coarse_n - exact_n| <= ||x||_2 b_n, with coarse_n, exact_n the fp32 results of this kernel and of the exact
// GEMV (Cauchy-Schwarz on the weight error, plus a bound of both fp32 summations: K 2^-24 sum|x w| <= 2^-13 ||x|| ||w||, K <= 8192).
__global__ void head_fp8_encode_kernel(const __nv_bfloat16* __restrict__ W, int K, uint8_t* __restrict__ q, float* __restrict__ sc,
                                       float* __restrict__ b)   // b: [V, 2]
{
    const int n = blockIdx.x;
    const __nv_bfloat16* w = W + (int64_t) n * K;
    __shared__ float smax[32];
    __shared__ double sd[3][32];
    float m = 0.f;
    for (int k = threadIdx.x; k < K; k += blockDim.x) m = fmaxf(m, fabsf(__bfloat162float(w[k])));
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((threadIdx.x & 31) == 0) smax[threadIdx.x >> 5] = m;
    __syncthreads();
    m = 0.f;
    for (int i = 0; i < (int) (blockDim.x >> 5); ++i) m = fmaxf(m, smax[i]);
    const float s = m > 0.f ? m / 448.f : 1.f;
    double e2 = 0, w2 = 0, q2 = 0;
    for (int k = threadIdx.x; k < K; k += blockDim.x)
    {
        const float v = __bfloat162float(w[k]);
        const __nv_fp8_storage_t c = __nv_cvt_float_to_fp8(v / s, __NV_SATFINITE, __NV_E4M3);
        q[(int64_t) n * K + k] = c;
        const __half_raw hr = __nv_cvt_fp8_to_halfraw(c, __NV_E4M3);
        const double d = (double) __half2float(*(const __half*) &hr) * s;
        e2 += (v - d) * (v - d); w2 += (double) v * v; q2 += d * d;
    }
    for (int o = 16; o; o >>= 1) { e2 += __shfl_xor_sync(0xffffffffu, e2, o); w2 += __shfl_xor_sync(0xffffffffu, w2, o); q2 += __shfl_xor_sync(0xffffffffu, q2, o); }
    if ((threadIdx.x & 31) == 0) { sd[0][threadIdx.x >> 5] = e2; sd[1][threadIdx.x >> 5] = w2; sd[2][threadIdx.x >> 5] = q2; }
    __syncthreads();
    if (threadIdx.x == 0)
    {
        e2 = w2 = q2 = 0;
        for (int i = 0; i < (int) (blockDim.x >> 5); ++i) { e2 += sd[0][i]; w2 += sd[1][i]; q2 += sd[2][i]; }
        const double bb = sqrt(e2) + ldexp(1.0, -12) * sqrt(fmax(w2, q2));
        sc[n] = s;
        // (b_n, ||s_n q_n||) rounded up: the coarse bound is ||x|| b_n + ||x - x16|| ||s_n q_n|| (plus fp32 rounding margins)
        b[2 * n] = (float) (bb * (1 + 1e-6)) * (1 + 1e-6f);
        b[2 * n + 1] = (float) (sqrt(q2) * (1 + 1e-3)) * (1 + 1e-6f);
    }
}
// per head-input row: ||x_m|| (rounded up) to xn[m]; out[m, :] = -inf; *guard = 0 (block 0)
__global__ void head_prep_kernel(const float* __restrict__ x, int64_t ldx, int K, float2* __restrict__ xn, half* __restrict__ xf16,
                                 float* __restrict__ out, int64_t ldo, int V, int* guard)
{
    const int m = blockIdx.y;
    if (blockIdx.x == 0)
    {
        __shared__ double sd[32];
        __shared__ double se[32];
        double a = 0, e = 0;
        for (int k = threadIdx.x; k < K; k += blockDim.x)
        {
            const float v = x[(int64_t) m * ldx + k];
            const half hv = __float2half_rn(v);
            if (xf16) xf16[(int64_t) m * K + k] = hv;
            const double d = (double) v - (double) __half2float(hv);
            a += (double) v * v; e += d * d;
        }
        for (int o = 16; o; o >>= 1) { a += __shfl_xor_sync(0xffffffffu, a, o); e += __shfl_xor_sync(0xffffffffu, e, o); }
        if ((threadIdx.x & 31) == 0) { sd[threadIdx.x >> 5] = a; se[threadIdx.x >> 5] = e; }
        __syncthreads();
        if (threadIdx.x == 0)
        {
            a = e = 0;
            for (int i = 0; i < (int) (blockDim.x >> 5); ++i) { a += sd[i]; e += se[i]; }
            // the f16 MMA's own fp32 accumulation is covered by b_n's 2^-12 margin (|x16| <= (1 + 2^-11) |x|): ||x|| scaled up
            xn[m] = make_float2((float) (sqrt(a) * (1 + 1e-3)) * (1 + 1e-6f), (float) (sqrt(e) * (1 + 1e-6)) * (1 + 1e-6f));
            if (m == 0) *guard = 0;
        }
    }
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < V; i += (int64_t) gridDim.x * blockDim.x)
        out[(int64_t) m * ldo + i] = -INFINITY;
}
// coarse head: y[m, n] = s_n (x_m . q_n) (+ the bound when b is set). f16 MMA: e4m3 -> f16 exact (one cvt per two weights), x as
// TERMS f16 terms (1: x rounded to f16, its error bounded by ||x - x16|| ||s_n q_n||; 2: hi + lo); each lane streams 16 bytes of a row
// per 64 columns (k = 64 p + 16 t + 8 h + i for its half h; x gathered in the same order). The k order and the f16 operands differ
// from the exact GEMV: only the bound links the two.
__device__ __forceinline__ void mma_f16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1)
{
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t e4m3x2_f16(uint32_t two)
{
    const __half2_raw r = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) two, __NV_E4M3);
    return *reinterpret_cast<const uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t h2(float a, float b) { const half2 h = __floats2half2_rn(a, b); return *reinterpret_cast<const uint32_t*>(&h); }
template <int MT8, int TERMS>
__global__ __launch_bounds__(128) void head_fp8_kernel(const float* __restrict__ x, int64_t ldx, const half* __restrict__ xf16, int M,
                                                       const uint8_t* __restrict__ q, const float* __restrict__ sc, const float2* __restrict__ b,
                                                       const float2* __restrict__ xn, int N, int K, float* __restrict__ y, int64_t ldy)
{
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int n0 = (blockIdx.x * 4 + warp) * 32;
    if (n0 >= N) return;
    float c[2][MT8][4];
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt)
        #pragma unroll
        for (int nt = 0; nt < MT8; ++nt) c[mt][nt][0] = c[mt][nt][1] = c[mt][nt][2] = c[mt][nt][3] = 0.f;
    int wrow[4];
    bool wv[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) { const int row = n0 + (i >> 1) * 16 + (i & 1) * 8 + g; wv[i] = row < N; wrow[i] = wv[i] ? row : 0; }
    const float* xr[MT8];
    const half* xhr[MT8];
    bool xv[MT8];
    #pragma unroll
    for (int nt = 0; nt < MT8; ++nt)
    {
        const int r = nt * 8 + g; xv[nt] = r < M;
        const int rr = xv[nt] ? r : 0;
        xr[nt] = x + (int64_t) rr * ldx + 16 * t;
        xhr[nt] = xf16 ? (xf16 + (int64_t) rr * K + 16 * t) : nullptr;
    }
    constexpr int PF = 2;
    uint4 wn[PF][4];
    auto ldw = [&](int kc, uint4 (&d)[4]) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) d[i] = wv[i] && kc < K ? __ldcs((const uint4*) (q + (int64_t) wrow[i] * K + kc + 16 * t)) : make_uint4(0, 0, 0, 0);
    };
    #pragma unroll
    for (int d = 0; d < PF; ++d) ldw(64 * d, wn[d]);
    for (int kb = 0; kb < K; kb += 64 * PF)
    #pragma unroll
    for (int d = 0; d < PF; ++d)
    {
        const int kc = kb + 64 * d;
        if (kc >= K) break;
        uint4 wq[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) wq[i] = wn[d][i];
        ldw(kc + 64 * PF, wn[d]);
        #pragma unroll
        for (int h = 0; h < 2; ++h)
        {
            uint4 wa[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i)
            {
                const uint32_t lo = h ? wq[i].z : wq[i].x, hi = h ? wq[i].w : wq[i].y;
                wa[i] = make_uint4(e4m3x2_f16(lo & 0xffff), e4m3x2_f16(lo >> 16), e4m3x2_f16(hi & 0xffff), e4m3x2_f16(hi >> 16));
            }
            #pragma unroll
            for (int nt = 0; nt < MT8; ++nt)
            {
                if (nt * 8 >= M) break;
                uint32_t xh[4] = {0, 0, 0, 0}, xl[4] = {0, 0, 0, 0};
                if constexpr (TERMS == 1)
                {
                    if (xv[nt])
                    {
                        const uint4 v = *(const uint4*) (xhr[nt] + kc + 8 * h);
                        xh[0] = v.x; xh[1] = v.y; xh[2] = v.z; xh[3] = v.w;
                    }
                }
                else
                {
                    float4 xa = make_float4(0.f, 0.f, 0.f, 0.f), xb = xa;
                    if (xv[nt]) { xa = *(const float4*) (xr[nt] + kc + 8 * h); xb = *(const float4*) (xr[nt] + kc + 8 * h + 4); }
                    xh[0] = h2(xa.x, xa.y); xh[1] = h2(xa.z, xa.w); xh[2] = h2(xb.x, xb.y); xh[3] = h2(xb.z, xb.w);
                    const float2 a0 = __half22float2(*(const half2*) &xh[0]), a1 = __half22float2(*(const half2*) &xh[1]);
                    const float2 a2 = __half22float2(*(const half2*) &xh[2]), a3 = __half22float2(*(const half2*) &xh[3]);
                    xl[0] = h2(xa.x - a0.x, xa.y - a0.y); xl[1] = h2(xa.z - a1.x, xa.w - a1.y);
                    xl[2] = h2(xb.x - a2.x, xb.y - a2.y); xl[3] = h2(xb.z - a3.x, xb.w - a3.y);
                }
                #pragma unroll
                for (int mt = 0; mt < 2; ++mt)
                {
                    const uint32_t a0[4] = {wa[2 * mt].x, wa[2 * mt + 1].x, wa[2 * mt].y, wa[2 * mt + 1].y};
                    const uint32_t a1[4] = {wa[2 * mt].z, wa[2 * mt + 1].z, wa[2 * mt].w, wa[2 * mt + 1].w};
                    if (TERMS == 2) { mma_f16(c[mt][nt], a0, xl[0], xl[1]); mma_f16(c[mt][nt], a1, xl[2], xl[3]); }
                    mma_f16(c[mt][nt], a0, xh[0], xh[1]);
                    mma_f16(c[mt][nt], a1, xh[2], xh[3]);
                }
            }
        }
    }
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt)
        #pragma unroll
        for (int nt = 0; nt < MT8; ++nt)
            #pragma unroll
            for (int i = 0; i < 4; ++i)
            {
                const int n = n0 + mt * 16 + g + (i >= 2 ? 8 : 0), m = nt * 8 + 2 * t + (i & 1);
                if (n < N && m < M)
                {
                    float v = c[mt][nt][i] * sc[n];
                    if (b) { const float2 bb = b[n], xx = xn[m]; v += xx.x * bb.x + xx.y * bb.y; }
                    y[(int64_t) m * ldy + n] = v;
                }
            }
}
__device__ __forceinline__ unsigned fkey(float f) { const unsigned u = __float_as_uint(f); return (u & 0x80000000u) ? ~u : (u | 0x80000000u); }
__device__ __forceinline__ float kfloat(unsigned k) { return __uint_as_float((k & 0x80000000u) ? (k & 0x7fffffffu) : ~k); }
// per row (one CTA of 1024): T = the (C+1)-th largest upper bound; candidates = rows whose bound is > T (at most C, any order),
// count to cnt[m], the threshold value to thr[m]; unused slots get -1.
__global__ __launch_bounds__(1024) void head_select_kernel(const float* __restrict__ ub, int64_t ldu, int V, int C, int* __restrict__ cand,
                                                          int* __restrict__ cnt, float* __restrict__ thr)
{
    const int m = blockIdx.x;
    const float* u = ub + (int64_t) m * ldu;
    __shared__ TopkSelectSmem sm;
    __shared__ int n;
    unsigned T;
    int need;
    topk_threshold<4, 1024>(sm, [&](int i) { return fkey(u[i]); }, V, C + 1, 0, 0u, T, need);
    if (threadIdx.x == 0) n = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < V; i += 1024)
        if (fkey(u[i]) > T) { const int p = atomicAdd(&n, 1); if (p < C) cand[(int64_t) m * C + p] = i; }
    __syncthreads();
    for (int i = n + threadIdx.x; i < C; i += 1024) cand[(int64_t) m * C + i] = -1;
    if (threadIdx.x == 0) { cnt[m] = min(n, C); thr[m] = kfloat(T); }
}
// exact logits of the candidates: block (j, m) rescoring candidate rows 128 j .. of row m with the exact head's tile
// (C12 or BF16 source, one K slice, x row m alone: bitwise the full head's value); out[m, cand] = value, val[m, j] = value
template <bool C12>
__global__ __launch_bounds__(128) void head_rescore_kernel(const float* __restrict__ x, int64_t ldx, const Job J, const int* __restrict__ cand, int C,
                                                          float* __restrict__ out, int64_t ldo, float* __restrict__ val)
{
    const int m = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int j0 = (blockIdx.x * 4 + warp) * 32;
    if (j0 >= C) return;
    const int* cr = cand + (int64_t) m * C;
    float c[2][1][4] = {};
    int wrow[4], jj[4];
    bool wv[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        jj[i] = j0 + (i >> 1) * 16 + (i & 1) * 8 + g;
        const int r = jj[i] < C ? cr[jj[i]] : -1;
        wv[i] = r >= 0;
        wrow[i] = wv[i] ? r : 0;
    }
    const float* xr[1] = {x + (int64_t) m * ldx + 8 * t};
    const bool xv[1] = {g == 0};
    if (C12) tile_c12<1, 2>(c, J, wrow, wv, xr, xv, 1, 0, J.K, t);
    else tile_bf16<1, 4>(c, J, wrow, wv, xr, xv, 1, 0, J.K, t);
    // c[mt][0][i]: W row slot 16 mt + g (+8 for i >= 2), x row 2t + (i & 1): x row 0 lives in t == 0, i even
    if (t == 0)
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt)
            #pragma unroll
            for (int i = 0; i < 4; i += 2)
            {
                const int slot = mt * 2 + (i >= 2 ? 1 : 0);
                if (wv[slot]) { out[(int64_t) m * ldo + wrow[slot]] = c[mt][0][i]; val[(int64_t) m * C + jj[slot]] = c[mt][0][i]; }
                else if (jj[slot] < C) val[(int64_t) m * C + jj[slot]] = -INFINITY;
            }
}
// certificate per row: the TOP-th largest exact candidate value > thr[m] (every non-candidate's exact logit <= its bound <= thr[m])
// proves the candidates hold the exact top-TOP; otherwise ++*guard (the guarded exact head then recomputes all rows).
__global__ __launch_bounds__(256) void head_cert_kernel(const float* __restrict__ val, int C, const int* __restrict__ cnt, const float* __restrict__ thr,
                                                       int top, int* guard, int* cert)
{
    const int m = blockIdx.x;
    __shared__ TopkSelectSmem sm;
    const int n = cnt[m];
    bool ok = n >= top;
    if (ok)
    {
        unsigned T;
        int need;
        topk_threshold<4, 256>(sm, [&](int i) { return fkey(val[(int64_t) m * C + i]); }, n, top, 0, 0u, T, need);
        // Equality may still hide a tied token outside the candidates.
        ok = kfloat(T) > thr[m];
    }
    if (threadIdx.x == 0) { cert[m] = ok; if (!ok) atomicAdd(guard, 1); }
}

}  // namespace sbf16

extern "C" {

// scratch bytes of spark_bf16_gemv for M rows of an [N, K] weight
size_t spark_bf16_gemv_ws_bytes(int M, int N, int K)
{
    int ks;
    const int S = sbf16::slices(N, K, &ks);
    return S > 1 ? (size_t) S * M * N * 4 + 256 : 256;
}

// x [M <= 64, K] fp32 (row stride ldx, K % 32 == 0), W [N, K] bf16 -> y [M, N] fp32 (row stride ldy); ws >= spark_bf16_gemv_ws_bytes
int spark_bf16_gemv(const void* x, int64_t ldx, int M, const void* W, int K, int N, void* y, int64_t ldy, void* ws, cudaStream_t st)
{
    const sbf16::Bf16Src src{(const __nv_bfloat16*) W, K};
    return sbf16::launch((const float*) x, ldx, M, src, K, N, (float*) y, ldy, (float*) ws, st);
}


// ---- M5a grouped / C12 entry points
// One job of spark_bf16_gemv_multi: W = BF16 [N, K] (e4 == nullptr) or the C12 coding (W = m8, e4, eb, ep, ec, ev).
struct SparkGemvJob
{
    const void* w; const void* e4; const void* eb; const int* ep; const int* ec; const void* ev;
    void* y; int64_t ldy; unsigned* cnt; int N, K;
};
// scratch bytes of spark_bf16_gemv_multi (the jobs' slice partials, 256-byte aligned each)
size_t spark_bf16_gemv_multi_ws_bytes(int M, const SparkGemvJob* jobs, int nj)
{
    size_t b = 256;
    for (int i = 0; i < nj; ++i)
    {
        int ks;
        const int S = sbf16::slices(jobs[i].N, jobs[i].K, &ks, sbf16::slice_target());
        if (S > 1) b += ((size_t) S * M * jobs[i].N * 4 + 255) / 256 * 256;
    }
    return b;
}
// y_j [M, N_j] = x [M, K_j] W_j^T for up to 6 linears on the same x (M <= 64) in one launch; per output bitwise
// spark_bf16_gemv (same slices, chunk order, MMA sequence and slice-sum order; C12 weights decode to the same BF16).
// cnt_j: zero-initialized [ceil(N_j / 128)] counters (left zeroed), needed when the job's K is split (S > 1).
// pdl != 0: launched with programmatic stream serialization (the weight prefetch overlaps the previous kernel's tail; x and
// every global write come after griddepcontrol.wait)
int spark_bf16_gemv_multi_guarded(const void* x, int64_t ldx, int M, const SparkGemvJob* jobs, int nj, void* ws, int pdl, const int* guard,
                                  cudaStream_t st);
int spark_bf16_gemv_multi(const void* x, int64_t ldx, int M, const SparkGemvJob* jobs, int nj, void* ws, int pdl, cudaStream_t st)
{
    return spark_bf16_gemv_multi_guarded(x, ldx, M, jobs, nj, ws, pdl, nullptr, st);
}
int spark_bf16_gemv_multi_gu(const void* x, int64_t ldx, int M, const SparkGemvJob* jobs, int nj, void* ws, int pdl, const int* guard,
                             const void* u, cudaStream_t st);
// (guard: device int; when *guard == 0 at run time the launch does nothing)
int spark_bf16_gemv_multi_guarded(const void* x, int64_t ldx, int M, const SparkGemvJob* jobs, int nj, void* ws, int pdl, const int* guard,
                                  cudaStream_t st)
{
    return spark_bf16_gemv_multi_gu(x, ldx, M, jobs, nj, ws, pdl, guard, nullptr, st);
}
// u != null (M5a, shared expert down): the input is silu(x) * u elementwise (qwen_moe_silu_mul's expression, computed while loading:
// bitwise the GEMV of the materialized product); u has x's row stride.
int spark_bf16_gemv_multi_gu(const void* x, int64_t ldx, int M, const SparkGemvJob* jobs, int nj, void* ws, int pdl, const int* guard,
                             const void* u, cudaStream_t st)
{
    if (M < 1 || M > 64 || nj < 1 || nj > sbf16::MAXJ) return (int) cudaErrorInvalidValue;
    sbf16::Jobs J{};
    J.n = nj;
    J.guard = guard;
    J.ud = u ? (const float*) u - (const float*) x : 0;
    int blocks = 0;
    char* w = (char*) ws;
    for (int i = 0; i < nj; ++i)
    {
        const SparkGemvJob& s = jobs[i];
        if (s.K % 32 || s.N < 1 || (s.e4 && s.K % 128)) return (int) cudaErrorInvalidValue;
        sbf16::Job& j = J.j[i];
        j.w = s.w; j.e4 = (const uint8_t*) s.e4; j.eb = (const uint8_t*) s.eb; j.ep = s.ep; j.ec = s.ec; j.ev = (const uint16_t*) s.ev;
        j.y = (float*) s.y; j.ldy = s.ldy; j.N = s.N; j.K = s.K;
        j.S = sbf16::slices(s.N, s.K, &j.ks, sbf16::slice_target());
        j.part = nullptr; j.cnt = s.cnt;
        if (j.S > 1)
        {
            if (!s.cnt) return (int) cudaErrorInvalidValue;
            j.part = (float*) w;
            w += ((size_t) j.S * M * s.N * 4 + 255) / 256 * 256;
        }
        j.b0 = blocks;
        blocks += (s.N + 127) / 128 * j.S;
    }
    const int deep = 0;
    const bool x1 = !(std::getenv("QWEN4_DEC_X1") && std::getenv("QWEN4_DEC_X1")[0] == '0');
    bool c12 = false;
    for (int i = 0; i < nj; ++i) c12 |= jobs[i].e4 != nullptr;
    switch ((M + 7) / 8)
    {
#define G(m8) case m8: if (x1 && !u) { \
                           if (c12) pdl_launch_if(pdl, sbf16::gemv_multi_kernel<m8, true, false, 1>, dim3(blocks), dim3(128), 0, st, (const float*) x, ldx, M, J, deep); \
                           else pdl_launch_if(pdl, sbf16::gemv_multi_kernel<m8, false, false, 1>, dim3(blocks), dim3(128), 0, st, (const float*) x, ldx, M, J, deep); } \
                       else if (u) { if (c12) pdl_launch_if(pdl, sbf16::gemv_multi_kernel<m8, true, true>, dim3(blocks), dim3(128), 0, st, (const float*) x, ldx, M, J, deep); \
                                 else pdl_launch_if(pdl, sbf16::gemv_multi_kernel<m8, false, true>, dim3(blocks), dim3(128), 0, st, (const float*) x, ldx, M, J, deep); } \
                       else if (c12) pdl_launch_if(pdl, sbf16::gemv_multi_kernel<m8, true>, dim3(blocks), dim3(128), 0, st, (const float*) x, ldx, M, J, deep); \
                       else pdl_launch_if(pdl, sbf16::gemv_multi_kernel<m8, false>, dim3(blocks), dim3(128), 0, st, (const float*) x, ldx, M, J, deep); break;
        G(1) G(2) G(3) G(4) G(5) G(6) G(7) G(8)
#undef G
    }
    return (int) cudaGetLastError();
}
// Load-time check of a C12 coding of the BF16 W [N, K] (the kernel's own decoder): mismatching weights are added to *bad.
// M5b decode-row HC: n [M, K] (fp32, row stride ldn) @ Wd^T [N, K] -> t [M, RK], post [M, 4] (inject: N = RK + 4; else N = RK,
// post null), bitwise spark_bf16_gemv_multi + qwen_hc_mid2. cnt: ceil(N / 32) zero-initialized counters (left zeroed); ws >=
// spark_bf16_hc_down_ws_bytes.
size_t spark_bf16_hc_down_ws_bytes(int M, int N, int K) { int ks; return (size_t) sbf16::slices(N, K, &ks) * M * N * 4 + 256; }
static int launch_hc_down(const void* n, int64_t ldn, int M, const sbf16::Job& J, int N, int K, int RK, void* t, void* post, unsigned* cnt, void* ws,
                          cudaStream_t st)
{
    if (M < 1 || M > 64 || K % 32 || (J.e4 && K % 128) || N < RK || N > RK + 4 || !cnt) return (int) cudaErrorInvalidValue;
    int ks;
    const int S = sbf16::slices(N, K, &ks);
    const int tasks = (N + 31) / 32 * S;
    const bool c12 = J.e4 != nullptr;
    const bool x1 = !(std::getenv("QWEN4_DEC_X1") && std::getenv("QWEN4_DEC_X1")[0] == '0');
    switch ((M + 7) / 8)
    {
#define G(m8) case m8: if (c12) { if (x1) sbf16::hc_down_kernel<m8, true, 1><<<(tasks + 3) / 4, 128, 0, st>>>((const float*) n, ldn, M, J, N, K, S, ks, RK, (float*) ws, cnt, (float*) t, (float*) post); \
                                  else sbf16::hc_down_kernel<m8, true, 3><<<(tasks + 3) / 4, 128, 0, st>>>((const float*) n, ldn, M, J, N, K, S, ks, RK, (float*) ws, cnt, (float*) t, (float*) post); } \
                       else { if (x1) sbf16::hc_down_kernel<m8, false, 1><<<(tasks + 3) / 4, 128, 0, st>>>((const float*) n, ldn, M, J, N, K, S, ks, RK, (float*) ws, cnt, (float*) t, (float*) post); \
                              else sbf16::hc_down_kernel<m8, false, 3><<<(tasks + 3) / 4, 128, 0, st>>>((const float*) n, ldn, M, J, N, K, S, ks, RK, (float*) ws, cnt, (float*) t, (float*) post); } break;
        G(1) G(2) G(3) G(4) G(5) G(6) G(7) G(8)
#undef G
    }
    return (int) cudaGetLastError();
}
int spark_bf16_hc_down(const void* n, int64_t ldn, int M, const void* Wd, int N, int K, int RK, void* t, void* post, unsigned* cnt, void* ws,
                       cudaStream_t st)
{
    sbf16::Job J{}; J.w = Wd; J.K = K;
    return launch_hc_down(n, ldn, M, J, N, K, RK, t, post, cnt, ws, st);
}
int spark_bf16_hc_down_c12(const void* n, int64_t ldn, int M, const void* m8, const void* e4, const void* eb, const int* ep, const int* ec,
                           const void* ev, int N, int K, int RK, void* t, void* post, unsigned* cnt, void* ws, cudaStream_t st)
{
    sbf16::Job J{};
    J.w = m8; J.e4 = (const uint8_t*) e4; J.eb = (const uint8_t*) eb; J.ep = ep; J.ec = ec; J.ev = (const uint16_t*) ev; J.K = K;
    return launch_hc_down(n, ldn, M, J, N, K, RK, t, post, cnt, ws, st);
}
static int launch_hc_upmix(const void* t, int64_t ldt, int M, const sbf16::Job& J, int D, int K, const void* n, void* mixed, int64_t ldm, cudaStream_t st)
{
    int ks;
    if (M < 1 || M > 64 || K % 32 || (J.e4 && K % 128) || D % 32 || sbf16::slices(4 * D, K, &ks) != 1) return (int) cudaErrorInvalidValue;
    const int blocks = D / 32;
    const bool c12 = J.e4 != nullptr;
    const bool x1 = !(std::getenv("QWEN4_DEC_X1") && std::getenv("QWEN4_DEC_X1")[0] == '0');
    switch ((M + 7) / 8)
    {
#define G(m8) case m8: if (c12) { if (x1) sbf16::hc_upmix_kernel<m8, true, 1><<<blocks, 128, 0, st>>>((const float*) t, ldt, M, J, D, K, (const float*) n, (float*) mixed, ldm); \
                                  else sbf16::hc_upmix_kernel<m8, true, 3><<<blocks, 128, 0, st>>>((const float*) t, ldt, M, J, D, K, (const float*) n, (float*) mixed, ldm); } \
                       else { if (x1) sbf16::hc_upmix_kernel<m8, false, 1><<<blocks, 128, 0, st>>>((const float*) t, ldt, M, J, D, K, (const float*) n, (float*) mixed, ldm); \
                              else sbf16::hc_upmix_kernel<m8, false, 3><<<blocks, 128, 0, st>>>((const float*) t, ldt, M, J, D, K, (const float*) n, (float*) mixed, ldm); } break;
        G(1) G(2) G(3) G(4) G(5) G(6) G(7) G(8)
#undef G
    }
    return (int) cudaGetLastError();
}
int spark_bf16_hc_upmix(const void* t, int64_t ldt, int M, const void* Wu, int D, int K, const void* n, void* mixed, int64_t ldm, cudaStream_t st)
{
    sbf16::Job J{}; J.w = Wu; J.K = K;
    return launch_hc_upmix(t, ldt, M, J, D, K, n, mixed, ldm, st);
}
int spark_bf16_hc_upmix_c12(const void* t, int64_t ldt, int M, const void* m8, const void* e4, const void* eb, const int* ep, const int* ec,
                            const void* ev, int D, int K, const void* n, void* mixed, int64_t ldm, cudaStream_t st)
{
    sbf16::Job J{};
    J.w = m8; J.e4 = (const uint8_t*) e4; J.eb = (const uint8_t*) eb; J.ep = ep; J.ec = ec; J.ev = (const uint16_t*) ev; J.K = K;
    return launch_hc_upmix(t, ldt, M, J, D, K, n, mixed, ldm, st);
}
int spark_bf16_c12_verify(const void* W, const void* m8, const void* e4, const void* eb, const int* ep, const int* ec, const void* ev,
                          int N, int K, unsigned long long* bad, cudaStream_t st)
{
    if (K % 128 || N < 1) return (int) cudaErrorInvalidValue;
    const sbf16::C12Src s{(const uint8_t*) m8, (const uint8_t*) e4, (const uint8_t*) eb, ep, ec, (const uint16_t*) ev, K};
    const int64_t th = (int64_t) N * (K / 128) * 4;
    sbf16::c12_verify_kernel<<<(unsigned) ((th + 255) / 256), 256, 0, st>>>((const uint16_t*) W, s, N, bad);
    return (int) cudaGetLastError();
}


// ---- M5a output head entry points
// FP8 per-row copy of W [V, K] bf16: q [V, K] e4m3, sc [V] scales, b [V, 2] bound coefficients (see head_fp8_encode_kernel)
int spark_head_fp8_encode(const void* W, int V, int K, void* q, float* sc, float* b, cudaStream_t st)
{
    sbf16::head_fp8_encode_kernel<<<V, 256, 0, st>>>((const __nv_bfloat16*) W, K, (uint8_t*) q, sc, b);
    return (int) cudaGetLastError();
}
// QWEN4_HEAD=fp8: out [M, V] = the FP8 head's logits of x [M <= 64, K]
int spark_head_fp8(const void* x, int64_t ldx, int M, const void* q, const float* sc, int V, int K, void* out, int64_t ldo, cudaStream_t st)
{
    if (M < 1 || M > 64 || K % 256) return (int) cudaErrorInvalidValue;
    const int blocks = (V + 127) / 128;
    switch ((M + 7) / 8)
    {
#define G(m8) case m8: sbf16::head_fp8_kernel<m8, 2><<<blocks, 128, 0, st>>>((const float*) x, ldx, nullptr, M, (const uint8_t*) q, sc, nullptr, nullptr, V, K, (float*) out, ldo); break;
        G(1) G(2) G(3) G(4) G(5) G(6) G(7) G(8)
#undef G
    }
    return (int) cudaGetLastError();
}
size_t spark_head_coarse_ws_bytes(int M, int V, int C) { return (size_t) M * V * 4 + (size_t) M * C * 8 + (size_t) M * 24 + (size_t) M * 8192 * 2 + 1024; }
// QWEN4_HEAD=coarse: out [M, V] = -inf except the exact logits of the candidates (top-C of the coarse upper bounds), when the
// certificate proves the exact top-`top` lies inside them for every row; else (guard > 0) the full exact head (job `exact`,
// guarded launch: its blocks return at once when every row is certified). cert [M] int: per-row certificate (diagnostics).
int spark_head_coarse(const void* x, int64_t ldx, int M, const void* q, const float* sc, const float* b, int V, int K, int C, int top,
                      const SparkGemvJob* exact, void* out, int64_t ldo, void* ws, int* guard, int* cert, cudaStream_t st)
{
    if (M < 1 || M > 64 || K % 256 || C < top || C > V - 1 || exact->N != V || exact->K != K) return (int) cudaErrorInvalidValue;
    char* w = (char*) ws;
    float* ub = (float*) w; w += (size_t) M * V * 4;
    int* cand = (int*) w; w += (size_t) M * C * 4;
    float* val = (float*) w; w += (size_t) M * C * 4;
    int* cnt = (int*) w; w += (size_t) M * 4;
    float* thr = (float*) w; w += (size_t) M * 4;
    float2* xn = (float2*) w; w += (size_t) M * 8;
    w = (char*) (((uintptr_t) w + 15u) & ~(uintptr_t) 15u);
    half* xf16 = (half*) w;
    sbf16::head_prep_kernel<<<dim3(64, M), 256, 0, st>>>((const float*) x, ldx, K, xn, xf16, (float*) out, ldo, V, guard);
    const int blocks = (V + 127) / 128;
    switch ((M + 7) / 8)
    {
#define G(m8) case m8: sbf16::head_fp8_kernel<m8, 1><<<blocks, 128, 0, st>>>((const float*) x, ldx, xf16, M, (const uint8_t*) q, sc, (const float2*) b, xn, V, K, ub, V); break;
        G(1) G(2) G(3) G(4) G(5) G(6) G(7) G(8)
#undef G
    }
    sbf16::head_select_kernel<<<M, 1024, 0, st>>>(ub, V, V, C, cand, cnt, thr);
    sbf16::Job J{};
    J.w = exact->w; J.e4 = (const uint8_t*) exact->e4; J.eb = (const uint8_t*) exact->eb; J.ep = exact->ep; J.ec = exact->ec;
    J.ev = (const uint16_t*) exact->ev; J.N = V; J.K = K; J.S = 1; J.ks = K;
    const dim3 g((C + 127) / 128, M);
    if (J.e4) sbf16::head_rescore_kernel<true><<<g, 128, 0, st>>>((const float*) x, ldx, J, cand, C, (float*) out, ldo, val);
    else sbf16::head_rescore_kernel<false><<<g, 128, 0, st>>>((const float*) x, ldx, J, cand, C, (float*) out, ldo, val);
    sbf16::head_cert_kernel<<<M, 256, 0, st>>>(val, C, cnt, thr, top, guard, cert);
    // the guarded exact head (writes every logit of every row when some row is not certified)
    SparkGemvJob e = *exact;
    e.y = out; e.ldy = ldo;
    return spark_bf16_gemv_multi_guarded(x, ldx, M, &e, 1, nullptr, 0, guard, st);
}

}

// M4b/M4c: spark_head_coarse with the certificate of shim/sampling.cu (spark_samp_head_cert_cuda): per row the consumer's own top-k
// and its (logit-lowering) penalties, rows = SampRow [M] in device memory (src/qwen/sampler.rs). Otherwise the same launches.
extern "C" int spark_samp_head_cert_cuda(const float* val, const int* cand, int C, const int* cnt, const float* thr, const void* rows, int top,
                                         int* guard, int* cert, int M, cudaStream_t s);
extern "C" int spark_head_coarse_pen(const void* x, int64_t ldx, int M, const void* q, const float* sc, const float* b, int V, int K, int C, int top,
                                     const SparkGemvJob* exact, void* out, int64_t ldo, void* ws, int* guard, int* cert, const void* rows, cudaStream_t st)
{
    if (M < 1 || M > 64 || K % 256 || C < top || C > V - 1 || exact->N != V || exact->K != K) return (int) cudaErrorInvalidValue;
    char* w = (char*) ws;
    float* ub = (float*) w; w += (size_t) M * V * 4;
    int* cand = (int*) w; w += (size_t) M * C * 4;
    float* val = (float*) w; w += (size_t) M * C * 4;
    int* cnt = (int*) w; w += (size_t) M * 4;
    float* thr = (float*) w; w += (size_t) M * 4;
    float2* xn = (float2*) w; w += (size_t) M * 8;
    w = (char*) (((uintptr_t) w + 15u) & ~(uintptr_t) 15u);
    half* xf16 = (half*) w;
    sbf16::head_prep_kernel<<<dim3(64, M), 256, 0, st>>>((const float*) x, ldx, K, xn, xf16, (float*) out, ldo, V, guard);
    const int blocks = (V + 127) / 128;
    switch ((M + 7) / 8)
    {
#define G(m8) case m8: sbf16::head_fp8_kernel<m8, 1><<<blocks, 128, 0, st>>>((const float*) x, ldx, xf16, M, (const uint8_t*) q, sc, (const float2*) b, xn, V, K, ub, V); break;
        G(1) G(2) G(3) G(4) G(5) G(6) G(7) G(8)
#undef G
    }
    sbf16::head_select_kernel<<<M, 1024, 0, st>>>(ub, V, V, C, cand, cnt, thr);
    sbf16::Job J{};
    J.w = exact->w; J.e4 = (const uint8_t*) exact->e4; J.eb = (const uint8_t*) exact->eb; J.ep = exact->ep; J.ec = exact->ec;
    J.ev = (const uint16_t*) exact->ev; J.N = V; J.K = K; J.S = 1; J.ks = K;
    const dim3 g((C + 127) / 128, M);
    if (J.e4) sbf16::head_rescore_kernel<true><<<g, 128, 0, st>>>((const float*) x, ldx, J, cand, C, (float*) out, ldo, val);
    else sbf16::head_rescore_kernel<false><<<g, 128, 0, st>>>((const float*) x, ldx, J, cand, C, (float*) out, ldo, val);
    int e0 = spark_samp_head_cert_cuda(val, cand, C, cnt, thr, rows, top, guard, cert, M, st);
    if (e0) return e0;
    SparkGemvJob e = *exact;
    e.y = out; e.ldy = ldo;
    return spark_bf16_gemv_multi_guarded(x, ldx, M, &e, 1, nullptr, 0, guard, st);
}
