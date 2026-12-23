// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Routed-expert MoE on FP8 E4M3 experts with 128 x 128 FP32 block scales (fp8_b128.cuh), decode / verify rows (R <= 64,
// top-k <= 16, E <= 1024 experts). Model-independent; first user: Qwen4-35B-A3B (H 2048, I 512, 256 experts top-8).
//   out[r] = add[r] + sum_k w[r][k] * down_e(silu(gate_e(x[r])) * up_e(x[r])),  e = idx[r][k]
// Data flow (all on the device, graph-capturable, one launch each):
//   group   : pairs p = r * topk + k grouped by expert: distinct experts (ascending) and each one's pairs (ascending p)
//   quant x : the activation operand of every input row (ACT_A8: e4m3 + scale per 128; ACT_A16: fp16 hi / lo + 2^e)
//   up      : block (expert, 16 intermediate rows): 8 warps = {gate, up} x 4 k slices of 512, each warp 16 W rows held
//             in registers (read once for all the expert's rows: 16 rows per pass of the token tiles), k slices summed in
//             order through shared memory, h = silu(gate) * up (fp32) for each of the expert's pairs
//   quant h : the operand of h (per pair, 128-wide groups of the intermediate dimension)
//   down    : block (expert, 128 output rows): 8 warps x 16 W rows over the whole K = I -> y[pair] (fp32)
//   combine : out[r] = add[r] + sum_k w[r][k] * y[r * topk + k] (slots in order)
// Only the routed experts' weights are read, each once per call (2 * I * H + H * I bytes + scales).
#include "fp8_b128.cuh"
#include <cstdlib>

namespace b128 {

// grp: [0] U distinct experts; uniq [E] at 1; off [E] at 1 + E; cnt [E] at 1 + 2E; pair list [npairs] at 1 + 3E
__global__ void group_kernel(const int* __restrict__ idx, int npairs, int E, int* __restrict__ grp)
{
    extern __shared__ int sm[];
    int* sidx = sm;
    int* wsum = sm + npairs;   // [warps + 1]
    const int e = threadIdx.x, lane = e & 31, wp = e >> 5, nw = blockDim.x >> 5;
    for (int i = e; i < npairs; i += blockDim.x) sidx[i] = idx[i];
    __syncthreads();
    int c = 0;
    if (e < E)
        for (int p = 0; p < npairs; ++p) c += sidx[p] == e;
    // one exclusive scan of (pair count | expert present << 16) over e (npairs < 65536, E <= 1024)
    const int v = c | ((c > 0 ? 1 : 0) << 16);
    int inc = v;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int t = __shfl_up_sync(0xffffffffu, inc, o); if (lane >= o) inc += t; }
    if (lane == 31) wsum[wp] = inc;
    __syncthreads();
    if (e == 0) { int s = 0; for (int i = 0; i < nw; ++i) { const int t = wsum[i]; wsum[i] = s; s += t; } wsum[nw] = s; }
    __syncthreads();
    const int ex = inc - v + wsum[wp];
    const int off = ex & 0xffff, u = ex >> 16;
    if (e == 0) grp[0] = wsum[nw] >> 16;
    if (c > 0)
    {
        grp[1 + u] = e; grp[1 + E + u] = off; grp[1 + 2 * E + u] = c;
        int* pl = grp + 1 + 3 * E + off;
        int j = 0;
        for (int p = 0; p < npairs && j < c; ++p) if (sidx[p] == e) pl[j++] = p;
    }
}

// M5a (decode rows, QWEN4_MOE_FUSE): the pair grouping (block 0, group_kernel's code) and the activation quantization of x
// (blocks 1.., one 128-wide group per warp, quant_kernel's code) in one launch; 256 threads, dynamic smem of group_kernel.
template <int MODE>
__global__ __launch_bounds__(256) void group_quant_kernel(const int* __restrict__ idx, int npairs, int E, int* __restrict__ grp,
                                                          const float* __restrict__ src, int64_t lds, int nrows, int K, uint8_t* __restrict__ act,
                                                          int64_t ldact, float* __restrict__ sa)
{
    if (blockIdx.x == 0)
    {
        extern __shared__ int sm[];
        int* sidx = sm;
        int* wsum = sm + npairs;
        const int e = threadIdx.x, lane = e & 31, wp = e >> 5, nw = blockDim.x >> 5;
        for (int i = e; i < npairs; i += blockDim.x) sidx[i] = idx[i];
        __syncthreads();
        int c = 0;
        if (e < E)
            for (int p = 0; p < npairs; ++p) c += sidx[p] == e;
        const int v = c | ((c > 0 ? 1 : 0) << 16);
        int inc = v;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) { const int t = __shfl_up_sync(0xffffffffu, inc, o); if (lane >= o) inc += t; }
        if (lane == 31) wsum[wp] = inc;
        __syncthreads();
        if (e == 0) { int s2 = 0; for (int i = 0; i < nw; ++i) { const int t = wsum[i]; wsum[i] = s2; s2 += t; } wsum[nw] = s2; }
        __syncthreads();
        const int ex = inc - v + wsum[wp];
        const int off = ex & 0xffff, u = ex >> 16;
        if (e == 0) grp[0] = wsum[nw] >> 16;
        if (c > 0)
        {
            grp[1 + u] = e; grp[1 + E + u] = off; grp[1 + 2 * E + u] = c;
            int* pl = grp + 1 + 3 * E + off;
            int j = 0;
            for (int p = 0; p < npairs && j < c; ++p) if (sidx[p] == e) pl[j++] = p;
        }
        return;
    }
    const int gpr = K / BLK, gi = (blockIdx.x - 1) * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const int r = gi / gpr, g = gi % gpr;
    if (r >= nrows) return;
    const float4 x = *(const float4*) (src + (int64_t) r * lds + g * BLK + 4 * lane);
    const float v[4] = {x.x, x.y, x.z, x.w};
    const float s = quant_group<MODE>(v, act + (int64_t) r * ldact, K, g, lane);
    if (lane == 0) sa[(int64_t) r * (K / BLK) + g] = s;
}
// M5a: combine with the shared expert's sigmoid gate folded in: out = sum_k w y + sigmoid(gl[r, gcol]) * dd[r] (gate_scale_kernel's
// expression, then combine_kernel's addition: bitwise the two kernels)
__global__ void combine_gate_kernel(const float* __restrict__ y, const float* __restrict__ w, int topk, int H, const float* __restrict__ gl,
                                    int64_t ldg, int gcol, const float* __restrict__ dd, int64_t ldd, float* __restrict__ out, int64_t ldo)
{
    const int r = blockIdx.x, d = blockIdx.y * 256 + threadIdx.x;
    if (d >= H) return;
    float v = 0.f;
    for (int k = 0; k < topk; ++k) v += w[r * topk + k] * y[(int64_t) (r * topk + k) * H + d];
    const float a = gl[(int64_t) r * ldg + gcol];
    const float sg = 1.0f / (1.0f + expf(-a));
    const float sh = sg * dd[(int64_t) r * ldd + d];
    out[(int64_t) r * ldo + d] = v + sh;
}

// grid (rows, ceil(K / 512)), 128 threads: warp = one 128-wide group of one row
template <int MODE>
__global__ __launch_bounds__(128) void quant_kernel(const float* __restrict__ src, int64_t lds, int K, uint8_t* __restrict__ act,
                                                    int64_t ldact, float* __restrict__ sa)
{
    const int r = blockIdx.x, grp = blockIdx.y * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (grp * BLK >= K) return;
    const float4 x = *(const float4*) (src + (int64_t) r * lds + grp * BLK + 4 * lane);
    const float v[4] = {x.x, x.y, x.z, x.w};
    const float s = quant_group<MODE>(v, act + (int64_t) r * ldact, K, grp, lane);
    if (lane == 0) sa[(int64_t) r * (K / BLK) + grp] = s;
}

// The activation columns of one pass (TT tiles of 8 pairs of one expert): per tile and lane the operand row of column g
// (B fragment) and of columns 2t, 2t + 1 (scales); -1 past the expert's pairs.
template <int TT> struct Cols { int b[TT], s0[TT], s1[TT]; bool live[TT]; };
template <int TT>
__device__ __forceinline__ void cols_of(const int* __restrict__ pl, int cnt, int p0, int div, int g, int t, Cols<TT>& c)
{
    #pragma unroll
    for (int tt = 0; tt < TT; ++tt)
    {
        const int base = p0 + tt * 8;
        c.live[tt] = base < cnt;
        c.b[tt] = base + g < cnt ? pl[base + g] / div : -1;
        c.s0[tt] = base + 2 * t < cnt ? pl[base + 2 * t] / div : -1;
        c.s1[tt] = base + 2 * t + 1 < cnt ? pl[base + 2 * t + 1] / div : -1;
    }
}

// rows row0, row0 + 8 of W [*, K] (fp8), chunks kc0 .. kc0 + NCH of 64 k: 16 bytes per row and chunk at 16 t
template <int NCH>
__device__ __forceinline__ void load_w(const uint8_t* __restrict__ W, int K, int row0, int kc0, int t, uint4 (&w)[NCH][2])
{
    #pragma unroll
    for (int c = 0; c < NCH; ++c)
    {
        const int k = (kc0 + c) * 64 + 16 * t;
        w[c][0] = __ldcs((const uint4*) (W + (int64_t) row0 * K + k));
        w[c][1] = __ldcs((const uint4*) (W + (int64_t) (row0 + 8) * K + k));
    }
}

// acc[tt] (16 W rows x 8 columns, mma C layout) = sum over the k blocks of chunks kc0 .. kc0 + NCH (kc0 even) of
// part_block * s_w[kb] * s_a[column][kb]; each block's part summed by the tensor cores from zero.
template <int MODE, int TT, int NCH>
__device__ __forceinline__ void tile_mma(const uint4 (&w)[NCH][2], int kc0, const float* __restrict__ wsc,
                                         const uint8_t* __restrict__ act, int64_t ldact, int K, const float* __restrict__ sa,
                                         const Cols<TT>& cl, int t, float (&acc)[TT][4])
{
    static_assert(NCH % 2 == 0, "whole 128-wide blocks");
    const int nkb = K / BLK;
    #pragma unroll
    for (int tt = 0; tt < TT; ++tt) acc[tt][0] = acc[tt][1] = acc[tt][2] = acc[tt][3] = 0.f;
    #pragma unroll
    for (int b = 0; b < NCH / 2; ++b)
    {
        float p[TT][4];
        #pragma unroll
        for (int tt = 0; tt < TT; ++tt) p[tt][0] = p[tt][1] = p[tt][2] = p[tt][3] = 0.f;
        #pragma unroll
        for (int cc = 0; cc < 2; ++cc)
        {
            const int c = 2 * b + cc, k = (kc0 + c) * 64 + 16 * t;
            if constexpr (MODE == ACT_A8)
            {
                #pragma unroll
                for (int tt = 0; tt < TT; ++tt)
                {
                    if (!cl.live[tt]) continue;   // warp-uniform
                    const uint4 x = cl.b[tt] >= 0 ? *(const uint4*) (act + (int64_t) cl.b[tt] * ldact + k) : make_uint4(0, 0, 0, 0);
                    mma_e4m3(p[tt], w[c][0].x, w[c][1].x, w[c][0].y, w[c][1].y, x.x, x.y);
                    mma_e4m3(p[tt], w[c][0].z, w[c][1].z, w[c][0].w, w[c][1].w, x.z, x.w);
                }
            }
            else
            {
                uint32_t h0[8], h1[8];
                e4m3x16_h2(w[c][0], h0);
                e4m3x16_h2(w[c][1], h1);
                #pragma unroll
                for (int tt = 0; tt < TT; ++tt)
                {
                    if (!cl.live[tt]) continue;
                    uint4 xh[2] = {make_uint4(0, 0, 0, 0), make_uint4(0, 0, 0, 0)}, xl[2] = {xh[0], xh[0]};
                    if (cl.b[tt] >= 0)
                    {
                        const half* hp = (const half*) (act + (int64_t) cl.b[tt] * ldact) + k;
                        xh[0] = *(const uint4*) hp; xh[1] = *(const uint4*) (hp + 8);
                        xl[0] = *(const uint4*) (hp + K); xl[1] = *(const uint4*) (hp + K + 8);
                    }
                    const uint32_t* hw = (const uint32_t*) xh;
                    const uint32_t* lw = (const uint32_t*) xl;
                    // the lo products first, then hi (one accumulator from zero per block)
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) mma_f16(p[tt], h0[2 * j], h1[2 * j], h0[2 * j + 1], h1[2 * j + 1], lw[2 * j], lw[2 * j + 1]);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) mma_f16(p[tt], h0[2 * j], h1[2 * j], h0[2 * j + 1], h1[2 * j + 1], hw[2 * j], hw[2 * j + 1]);
                }
            }
        }
        const int kb = kc0 / 2 + b;
        const float sw = wsc[kb];
        #pragma unroll
        for (int tt = 0; tt < TT; ++tt)
        {
            if (!cl.live[tt]) continue;
            const float a0 = cl.s0[tt] >= 0 ? sa[(int64_t) cl.s0[tt] * nkb + kb] * sw : 0.f;
            const float a1 = cl.s1[tt] >= 0 ? sa[(int64_t) cl.s1[tt] * nkb + kb] * sw : 0.f;
            acc[tt][0] += p[tt][0] * a0; acc[tt][1] += p[tt][1] * a1;
            acc[tt][2] += p[tt][2] * a0; acc[tt][3] += p[tt][3] * a1;
        }
    }
}

// tab: [6][E] device pointers (gate, up, down weights [I, H] / [I, H] / [H, I] fp8; their scales [I/128, H/128] /
// [I/128, H/128] / [H/128, I/128] f32). grid (U max, I / 16), 256 threads.
template <int MODE, int TT>
__global__ __launch_bounds__(256) void up_kernel(const int64_t* __restrict__ tab, int E, const int* __restrict__ grp, int topk,
                                                 const uint8_t* __restrict__ act, const float* __restrict__ sa, int H, int I,
                                                 float* __restrict__ h)
{
    constexpr int KS = 4, NCH = 8;   // H = KS * NCH * 64 (host-checked)
    __shared__ float red[2][KS][TT * 8][17];
    const int u = blockIdx.x;
    if (u >= grp[0]) return;
    const int e = grp[1 + u], off = grp[1 + E + u], cnt = grp[1 + 2 * E + u];
    const int* pl = grp + 1 + 3 * E + off;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int mat = warp / KS, ks = warp % KS, n0 = blockIdx.y * 16;
    const uint8_t* W = (const uint8_t*) tab[mat * E + e];
    const float* wsc = (const float*) tab[(3 + mat) * E + e] + (n0 / BLK) * (H / BLK);
    uint4 w[NCH][2];
    load_w<NCH>(W, H, n0 + g, ks * NCH, t, w);
    const int64_t ldact = MODE == ACT_A8 ? H : 4 * H;
    for (int p0 = 0; p0 < cnt; p0 += TT * 8)
    {
        Cols<TT> cl;
        cols_of<TT>(pl, cnt, p0, topk, g, t, cl);
        float acc[TT][4];
        tile_mma<MODE, TT, NCH>(w, ks * NCH, wsc, act, ldact, H, sa, cl, t, acc);
        #pragma unroll
        for (int tt = 0; tt < TT; ++tt)
        {
            const int c0 = tt * 8 + 2 * t;
            red[mat][ks][c0][g] = acc[tt][0]; red[mat][ks][c0 + 1][g] = acc[tt][1];
            red[mat][ks][c0][g + 8] = acc[tt][2]; red[mat][ks][c0 + 1][g + 8] = acc[tt][3];
        }
        __syncthreads();
        for (int i = threadIdx.x; i < TT * 8 * 16; i += 256)
        {
            const int col = i >> 4, row = i & 15;
            if (p0 + col >= cnt) continue;
            float gs = red[0][0][col][row], us = red[1][0][col][row];
            #pragma unroll
            for (int s = 1; s < KS; ++s) { gs += red[0][s][col][row]; us += red[1][s][col][row]; }
            const float sl = gs / (1.0f + expf(-gs));
            h[(int64_t) pl[p0 + col] * I + n0 + row] = sl * us;
        }
        __syncthreads();
    }
}

// grid (U max, H / 128), 256 threads: warp = 16 rows of down [H, I] over K = I -> y [pairs, H]
template <int MODE, int TT>
__global__ __launch_bounds__(256) void down_kernel(const int64_t* __restrict__ tab, int E, const int* __restrict__ grp,
                                                   const uint8_t* __restrict__ act, const float* __restrict__ sa, int I, int H,
                                                   float* __restrict__ y)
{
    constexpr int NCH = 8;   // I = NCH * 64 (host-checked)
    const int u = blockIdx.x;
    if (u >= grp[0]) return;
    const int e = grp[1 + u], off = grp[1 + E + u], cnt = grp[1 + 2 * E + u];
    const int* pl = grp + 1 + 3 * E + off;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int n0 = blockIdx.y * 128 + warp * 16;
    const uint8_t* W = (const uint8_t*) tab[2 * E + e];
    const float* wsc = (const float*) tab[5 * E + e] + (n0 / BLK) * (I / BLK);
    uint4 w[NCH][2];
    load_w<NCH>(W, I, n0 + g, 0, t, w);
    const int64_t ldact = MODE == ACT_A8 ? I : 4 * I;
    for (int p0 = 0; p0 < cnt; p0 += TT * 8)
    {
        Cols<TT> cl;
        cols_of<TT>(pl, cnt, p0, 1, g, t, cl);
        float acc[TT][4];
        tile_mma<MODE, TT, NCH>(w, 0, wsc, act, ldact, I, sa, cl, t, acc);
        #pragma unroll
        for (int tt = 0; tt < TT; ++tt)
        {
            const int c0 = p0 + tt * 8 + 2 * t;
            if (c0 < cnt) { float* yr = y + (int64_t) pl[c0] * H + n0 + g; yr[0] = acc[tt][0]; yr[8] = acc[tt][2]; }
            if (c0 + 1 < cnt) { float* yr = y + (int64_t) pl[c0 + 1] * H + n0 + g; yr[0] = acc[tt][1]; yr[8] = acc[tt][3]; }
        }
    }
}

template <int MODE>
__global__ __launch_bounds__(256) void up_kernel_s(const int64_t* __restrict__ tab, int E, const int* __restrict__ grp, int topk,
                                                   const uint8_t* __restrict__ act, const float* __restrict__ sa, int H, int I,
                                                   float* __restrict__ h)
{
    constexpr int KS = 4, NCH = 8;
    __shared__ float red[2][KS][8][17];
    const int u = blockIdx.x;
    if (u >= grp[0]) return;
    const int e = grp[1 + u], off = grp[1 + E + u], cnt = grp[1 + 2 * E + u];
    const int* pl = grp + 1 + 3 * E + off;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int mat = warp / KS, ks = warp % KS, n0 = blockIdx.y * 16;
    const uint8_t* W = (const uint8_t*) tab[mat * E + e];
    const float* wsc = (const float*) tab[(3 + mat) * E + e] + (n0 / BLK) * (H / BLK);
    const int64_t ldact = MODE == ACT_A8 ? H : 4 * H;
    Cols<1> cl;
    cols_of<1>(pl, cnt, 0, topk, g, t, cl);
    float acc[1][4] = {{0.f, 0.f, 0.f, 0.f}};
    uint4 wn[2][2];
    load_w<2>(W, H, n0 + g, ks * NCH, t, wn);
    #pragma unroll 1
    for (int b = 0; b < NCH / 2; ++b)
    {
        uint4 wb[2][2] = {{wn[0][0], wn[0][1]}, {wn[1][0], wn[1][1]}};
        if (b + 1 < NCH / 2) load_w<2>(W, H, n0 + g, ks * NCH + 2 * (b + 1), t, wn);
        float blk_acc[1][4];
        tile_mma<MODE, 1, 2>(wb, ks * NCH + 2 * b, wsc, act, ldact, H, sa, cl, t, blk_acc);
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc[0][j] += blk_acc[0][j];
    }
    const int c0 = 2 * t;
    red[mat][ks][c0][g] = acc[0][0]; red[mat][ks][c0 + 1][g] = acc[0][1];
    red[mat][ks][c0][g + 8] = acc[0][2]; red[mat][ks][c0 + 1][g + 8] = acc[0][3];
    __syncthreads();
    if (threadIdx.x < 128)
    {
        const int col = threadIdx.x >> 4, row = threadIdx.x & 15;
        if (col < cnt)
        {
            float gs = red[0][0][col][row], us = red[1][0][col][row];
            #pragma unroll
            for (int s = 1; s < KS; ++s) { gs += red[0][s][col][row]; us += red[1][s][col][row]; }
            const float sl = gs / (1.0f + expf(-gs));
            h[(int64_t) pl[col] * I + n0 + row] = sl * us;
        }
    }
}

template <int MODE>
__global__ __launch_bounds__(256) void down_kernel_s(const int64_t* __restrict__ tab, int E, const int* __restrict__ grp,
                                                     const uint8_t* __restrict__ act, const float* __restrict__ sa, int I, int H,
                                                     float* __restrict__ y)
{
    constexpr int NCH = 8;
    const int u = blockIdx.x;
    if (u >= grp[0]) return;
    const int e = grp[1 + u], off = grp[1 + E + u], cnt = grp[1 + 2 * E + u];
    const int* pl = grp + 1 + 3 * E + off;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int n0 = blockIdx.y * 128 + warp * 16;
    const uint8_t* W = (const uint8_t*) tab[2 * E + e];
    const float* wsc = (const float*) tab[5 * E + e] + (n0 / BLK) * (I / BLK);
    const int64_t ldact = MODE == ACT_A8 ? I : 4 * I;
    Cols<1> cl;
    cols_of<1>(pl, cnt, 0, 1, g, t, cl);
    float acc[1][4] = {{0.f, 0.f, 0.f, 0.f}};
    uint4 wn[2][2];
    load_w<2>(W, I, n0 + g, 0, t, wn);
    #pragma unroll 1
    for (int b = 0; b < NCH / 2; ++b)
    {
        uint4 wb[2][2] = {{wn[0][0], wn[0][1]}, {wn[1][0], wn[1][1]}};
        if (b + 1 < NCH / 2) load_w<2>(W, I, n0 + g, 2 * (b + 1), t, wn);
        float blk_acc[1][4];
        tile_mma<MODE, 1, 2>(wb, 2 * b, wsc, act, ldact, I, sa, cl, t, blk_acc);
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc[0][j] += blk_acc[0][j];
    }
    const int c0 = 2 * t;
    if (c0 < cnt) { float* yr = y + (int64_t) pl[c0] * H + n0 + g; yr[0] = acc[0][0]; yr[8] = acc[0][2]; }
    if (c0 + 1 < cnt) { float* yr = y + (int64_t) pl[c0 + 1] * H + n0 + g; yr[0] = acc[0][1]; yr[8] = acc[0][3]; }
}

// grid (R, H / 256), 256 threads
__global__ void combine_kernel(const float* __restrict__ y, const float* __restrict__ w, int topk, int H,
                               const float* __restrict__ add, int64_t lda, float* __restrict__ out, int64_t ldo)
{
    const int r = blockIdx.x, d = blockIdx.y * 256 + threadIdx.x;
    if (d >= H) return;
    float v = 0.f;
    for (int k = 0; k < topk; ++k) v += w[r * topk + k] * y[(int64_t) (r * topk + k) * H + d];
    out[(int64_t) r * ldo + d] = add ? v + add[(int64_t) r * lda + d] : v;
}

struct Ws { int* grp; uint8_t* actx; float* sax; float* h; uint8_t* acth; float* sah; float* y; size_t bytes; };
static Ws carve(void* base, int R, int topk, int E, int H, int I)
{
    const size_t np = (size_t) R * topk;
    auto al = [](size_t n) { return (n + 255) / 256 * 256; };
    size_t o = 0;
    Ws w;
    char* b = (char*) base;
    w.grp = (int*) (b + o); o += al((1 + 3 * (size_t) E + np) * 4);
    w.actx = (uint8_t*) (b + o); o += al((size_t) R * H * 4);
    w.sax = (float*) (b + o); o += al((size_t) R * (H / BLK) * 4);
    w.h = (float*) (b + o); o += al(np * I * 4);
    w.acth = (uint8_t*) (b + o); o += al(np * I * 4);
    w.sah = (float*) (b + o); o += al(np * (I / BLK) * 4);
    w.y = (float*) (b + o); o += al(np * H * 4);
    w.bytes = o;
    return w;
}

// gate (M5a fused form, gl != null): add = sigmoid(gl[r, gcol]) * dd[r] folded into the combine; group + quant x in one launch
template <int MODE>
static int run(const float* x, int64_t ldx, int R, const int* idx, const float* wt, int topk, const int64_t* tab, int E, int H, int I,
               const float* add, int64_t lda, float* out, int64_t ldo, void* ws, cudaStream_t st,
               const float* gl = nullptr, int64_t ldg = 0, int gcol = 0)
{
    constexpr int TT = 2;
    const int np = R * topk, maxu = np < E ? np : E;
    Ws w = carve(ws, R, topk, E, H, I);
    const int threads = (E + 31) / 32 * 32;
    const int64_t ldx_op = MODE == ACT_A8 ? H : 4 * H, ldh_op = MODE == ACT_A8 ? I : 4 * I;
    if (gl && threads <= 256)
        group_quant_kernel<MODE><<<1 + (R * (H / BLK) + 7) / 8, 256, (np + 256 / 32 + 1) * 4, st>>>(idx, np, E, w.grp, x, ldx, R, H, w.actx, ldx_op, w.sax);
    else
    {
        group_kernel<<<1, threads, (np + threads / 32 + 1) * 4, st>>>(idx, np, E, w.grp);
        quant_kernel<MODE><<<dim3(R, (H + 511) / 512), 128, 0, st>>>(x, ldx, H, w.actx, ldx_op, w.sax);
    }
    const bool use_stream = (R <= 8) && !(std::getenv("QWEN4_B128_STREAM") && std::atoi(std::getenv("QWEN4_B128_STREAM")) == 0);
    if (use_stream) up_kernel_s<MODE><<<dim3(maxu, I / 16), 256, 0, st>>>(tab, E, w.grp, topk, w.actx, w.sax, H, I, w.h);
    else up_kernel<MODE, TT><<<dim3(maxu, I / 16), 256, 0, st>>>(tab, E, w.grp, topk, w.actx, w.sax, H, I, w.h);
    quant_kernel<MODE><<<dim3(np, (I + 511) / 512), 128, 0, st>>>(w.h, I, I, w.acth, ldh_op, w.sah);
    if (use_stream) down_kernel_s<MODE><<<dim3(maxu, H / 128), 256, 0, st>>>(tab, E, w.grp, w.acth, w.sah, I, H, w.y);
    else down_kernel<MODE, TT><<<dim3(maxu, H / 128), 256, 0, st>>>(tab, E, w.grp, w.acth, w.sah, I, H, w.y);
    if (gl) combine_gate_kernel<<<dim3(R, (H + 255) / 256), 256, 0, st>>>(w.y, wt, topk, H, gl, ldg, gcol, add, lda, out, ldo);
    else combine_kernel<<<dim3(R, (H + 255) / 256), 256, 0, st>>>(w.y, wt, topk, H, add, lda, out, ldo);
    return (int) cudaGetLastError();
}


// ---- prefill rows: grouped GEMMs (R up to 16384 per call) ----
// Same operands, scales and per-output arithmetic as the decode kernels above (group -> quant x -> up -> quant h -> down ->
// combine), so a row's output does not depend on which path ran it (bitwise equal: test_kern_m3.py). What changes is the
// schedule: pairs (row, expert) are bucketed per expert by a counting sort (any R), each block takes one tile of GT pairs of
// one expert, stages the weight tile (fp8, read once per tile instead of once per 16 pairs) and the gathered activation
// rows in shared memory with cp.async (ST-stage pipeline), and runs the MMAs of the decode kernels' tile_mma per (16 W rows,
// 8 pairs) fragment in the same order: per 128-wide k block the tensor cores sum from zero (A16: chunk 0 lo, hi; chunk 1 lo,
// hi; A8: two k32 MMAs per chunk), then acc += part * (s_a * s_w); up: k slices of 512 summed in order as up_kernel's
// shared-memory reduction ((s0 + s1) + s2) + s3; down: one accumulator over K = I as down_kernel.
// Within a tile the pairs (columns) are independent, so the bucket order (atomics) does not change any value.
constexpr int GT = 64;     // pairs per tile
constexpr int GST = 3;     // pipeline stages
template <int MODE> struct GCfg
{
    static constexpr int WB = 128 * 64;                        // weight tile bytes per stage: 128 rows x 64 k (fp8)
    static constexpr int AS = MODE == ACT_A8 ? 64 : 144;      // activation row stride per plane (bytes; A16: 128 + 16 pad)
    static constexpr int AP = MODE == ACT_A8 ? 1 : 2;         // planes: e4m3 | fp16 hi, lo
    static constexpr int SB = WB + GT * AS * AP;               // stage bytes
    static constexpr int SMEM = GST * SB > 128 * (GT + 1) * 4 ? GST * SB : 128 * (GT + 1) * 4;
};

// grouping header (ints): [0] tiles; cnt [E]; off [E]; cur [E]; tile expert [maxt]; tile first pair [maxt]; pair list [np]
struct GG { int* hdr; int* cnt; int* off; int* cur; int* te; int* tp; int* pl; };
__host__ __device__ inline GG gg_at(int* b, int E, int maxt) { return GG{b, b + 1, b + 1 + E, b + 1 + 2 * E, b + 1 + 3 * E, b + 1 + 3 * E + maxt, b + 1 + 3 * E + 2 * maxt}; }
inline int gg_maxt(int np, int E) { return (np + GT - 1) / GT + E; }
inline size_t gg_ints(int np, int E) { return 1 + 3 * (size_t) E + 2 * (size_t) gg_maxt(np, E) + np; }

__global__ void gcount_kernel(const int* __restrict__ idx, int np, int* __restrict__ cnt)
{
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p < np) atomicAdd(&cnt[idx[p]], 1);
}
// one block of 1024 threads (E <= 1024): offsets, cursors and the tile list
__global__ __launch_bounds__(1024) void gscan_kernel(int E, GG g)
{
    __shared__ int so[1024], stl[1024];
    const int e = threadIdx.x;
    const int c = e < E ? g.cnt[e] : 0, nt = (c + GT - 1) / GT;
    so[e] = c; stl[e] = nt;
    __syncthreads();
    for (int o = 1; o < 1024; o <<= 1)
    {
        const int a = e >= o ? so[e - o] : 0, b = e >= o ? stl[e - o] : 0;
        __syncthreads();
        so[e] += a; stl[e] += b;
        __syncthreads();
    }
    const int ex = so[e] - c, tx = stl[e] - nt;
    if (e < E)
    {
        g.off[e] = ex; g.cur[e] = ex;
        for (int j = 0; j < nt; ++j) { g.te[tx + j] = e; g.tp[tx + j] = j * GT; }
    }
    if (e == 1023) g.hdr[0] = stl[1023];
}
__global__ void gfill_kernel(const int* __restrict__ idx, int np, GG g)
{
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p < np) g.pl[atomicAdd(&g.cur[idx[p]], 1)] = p;
}

// the MMAs without `volatile`: the compiler may interleave independent accumulators (each one's MMA order is its data
// dependence, so the results are the same as with the decode kernels' volatile forms)
__device__ __forceinline__ void mma_e4m3_s(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1)
{
    asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_f16_s(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1)
{
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void cpa16z(void* s, const void* gsrc, bool v)
{
    const unsigned a = (unsigned) __cvta_generic_to_shared(s);
    const int sz = v ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(a), "l"(gsrc), "r"(sz));
}

// UP = true : grid (I / 64, maxt): block = one tile x 64 intermediate columns n0..: W rows 0..63 gate, 64..127 up
//             (rows n0..n0 + 63 of each), K = H; out h[pair][n0 + c] = silu(gate) * up.
// UP = false: grid (H / 128, maxt): W rows n0..n0 + 127 of down, K = I; out y[pair][n0 + c].
// 256 threads: warp (mw = warp & 3, nw = warp >> 2) computes W rows 32 mw .. + 32 (two m16 tiles) x pairs 32 nw .. + 32
// (four n8 tiles) of the block tile.
template <int MODE, bool UP>
__global__ __launch_bounds__(256) void gemm_kernel(const int64_t* __restrict__ tab, int E, const int* __restrict__ gbase, int maxt, int topk,
                                                   const uint8_t* __restrict__ act, const float* __restrict__ sa, int K, int Nout,
                                                   float* __restrict__ out)
{
    using C = GCfg<MODE>;
    extern __shared__ __align__(16) uint8_t gsm[];
    __shared__ int srow[GT];
    __shared__ int spair[GT];
    __shared__ float ssa[GT][17];       // the pairs' activation scales per k block (K / 128 <= 16)
    __shared__ float ssw[2][16];        // the weight rows' scales per k block (gate / up; down: both the same)
    const GG g = gg_at((int*) gbase, E, maxt);
    // grid x = the column blocks of one tile (they run together, so the tile's gathered activation rows come from DRAM once
    // and from L2 for the others; with the tiles fastest every column pass re-streamed all rows: 8 GB per layer at 8192 rows)
    const int tile = blockIdx.y;
    if (tile >= g.hdr[0]) return;
    const int e = g.te[tile], p0 = g.tp[tile], cnt = g.cnt[e];
    const int* pl = g.pl + g.off[e];
    const int nv = min(GT, cnt - p0);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gq = lane >> 2, t = lane & 3;
    const int mw = warp & 3, nw = warp >> 2;
    const int n0 = blockIdx.x * (UP ? 64 : 128);
    const int nkb = K / BLK, nks = K / 64;
    const int64_t ldact = MODE == ACT_A8 ? K : 4 * (int64_t) K;
    if (tid < GT)
    {
        const int pp = tid < nv ? pl[p0 + tid] : -1;
        spair[tid] = pp;
        srow[tid] = pp < 0 ? -1 : UP ? pp / topk : pp;
    }
    // weight rows of the block (and their k-block scales)
    const uint8_t* W0;
    const uint8_t* W1;
    const float* ws0;
    const float* ws1;
    if (UP)
    {
        W0 = (const uint8_t*) tab[e] + (int64_t) n0 * K;            // gate rows n0..
        W1 = (const uint8_t*) tab[E + e] + (int64_t) n0 * K;        // up rows n0..
        ws0 = (const float*) tab[3 * E + e] + (n0 / BLK) * nkb;
        ws1 = (const float*) tab[4 * E + e] + (n0 / BLK) * nkb;
    }
    else
    {
        W0 = (const uint8_t*) tab[2 * E + e] + (int64_t) n0 * K;
        W1 = W0 + (int64_t) 64 * K;
        ws0 = ws1 = (const float*) tab[5 * E + e] + (n0 / BLK) * nkb;
    }
    __syncthreads();
    // scales into shared memory once (the promotions read them every 128 k: global loads there stalled the MMA loop)
    for (int i = tid; i < GT * nkb; i += 256)
    {
        const int c = i / nkb, kb = i % nkb, r = srow[c];
        ssa[c][kb] = r >= 0 ? sa[(int64_t) r * nkb + kb] : 0.f;
    }
    if (tid < 2 * nkb) ssw[tid / nkb][tid % nkb] = (tid < nkb ? ws0 : ws1)[tid % nkb];
    __syncthreads();
    auto load = [&](int stg, int ks) {
        uint8_t* sW = gsm + stg * C::SB;
        uint8_t* sA = sW + C::WB;
        #pragma unroll
        for (int j = 0; j < 2; ++j)
        {
            const int i = tid + j * 256, row = i >> 2, c = i & 3;
            const uint8_t* src = (row < 64 ? W0 + (int64_t) row * K : W1 + (int64_t) (row - 64) * K) + ks * 64 + c * 16;
            cpa16z(sW + row * 64 + c * 16, src, true);
        }
        if constexpr (MODE == ACT_A8)
        {
            const int tok = tid >> 2, c = tid & 3, r = srow[tok];
            cpa16z(sA + tok * C::AS + c * 16, r >= 0 ? act + (int64_t) r * ldact + ks * 64 + c * 16 : act, r >= 0);
        }
        else
        {
            #pragma unroll
            for (int j = 0; j < 4; ++j)
            {
                const int i = tid + j * 256, tok = i >> 4, pln = (i >> 3) & 1, c = i & 7, r = srow[tok];
                const uint8_t* src = r >= 0 ? act + (int64_t) r * ldact + (int64_t) pln * 2 * K + ks * 128 + c * 16 : act;
                cpa16z(sA + pln * GT * C::AS + tok * C::AS + c * 16, src, r >= 0);
            }
        }
    };
    float p[2][4][4], acc[2][4][4], tot[2][4][4];
    #pragma unroll
    for (int a = 0; a < 2; ++a)
        #pragma unroll
        for (int b = 0; b < 4; ++b)
            #pragma unroll
            for (int c = 0; c < 4; ++c) p[a][b][c] = acc[a][b][c] = tot[a][b][c] = 0.f;
    #pragma unroll
    for (int s = 0; s < GST - 1; ++s)
    {
        if (s < nks) load(s, s);
        asm volatile("cp.async.commit_group;\n" ::);
    }
    // the pairs' scale rows (per n8 tile: columns 2t, 2t + 1)
    int sr0[4], sr1[4];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) { const int c0 = nw * 32 + nt * 8 + 2 * t; sr0[nt] = srow[c0]; sr1[nt] = srow[c0 + 1]; }
    for (int ks = 0; ks < nks; ++ks)
    {
        asm volatile("cp.async.wait_group %0;\n" :: "n"(GST - 2));
        __syncthreads();
        if (ks + GST - 1 < nks) load((ks + GST - 1) % GST, ks + GST - 1);
        asm volatile("cp.async.commit_group;\n" ::);
        const uint8_t* sW = gsm + (ks % GST) * C::SB;
        const uint8_t* sA = sW + C::WB;
        uint4 w[2][2];
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt)
        {
            const int r = mw * 32 + mt * 16 + gq;
            w[mt][0] = *(const uint4*) (sW + r * 64 + 16 * t);
            w[mt][1] = *(const uint4*) (sW + (r + 8) * 64 + 16 * t);
        }
        // per accumulator the decode kernels' MMA order (A8: bytes 0..7, then 8..15; A16: lo j = 0..3, then hi j = 0..3),
        // the 8 accumulators interleaved
        if constexpr (MODE == ACT_A8)
        {
            uint4 x[4];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) x[nt] = *(const uint4*) (sA + (nw * 32 + nt * 8 + gq) * C::AS + 16 * t);
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt)
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) mma_e4m3_s(p[mt][nt], w[mt][0].x, w[mt][1].x, w[mt][0].y, w[mt][1].y, x[nt].x, x[nt].y);
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt)
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) mma_e4m3_s(p[mt][nt], w[mt][0].z, w[mt][1].z, w[mt][0].w, w[mt][1].w, x[nt].z, x[nt].w);
        }
        else
        {
            uint32_t h[2][2][8];
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) { e4m3x16_h2(w[mt][0], h[mt][0]); e4m3x16_h2(w[mt][1], h[mt][1]); }
            uint4 xv[4][2][2];   // [nt][hi, lo][2 x 8 halves]
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt)
            {
                const uint8_t* hp = sA + (nw * 32 + nt * 8 + gq) * C::AS + 32 * t;
                xv[nt][0][0] = *(const uint4*) hp; xv[nt][0][1] = *(const uint4*) (hp + 16);
                xv[nt][1][0] = *(const uint4*) (hp + GT * C::AS); xv[nt][1][1] = *(const uint4*) (hp + GT * C::AS + 16);
            }
            #pragma unroll
            for (int hl = 1; hl >= 0; --hl)   // lo, then hi
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    #pragma unroll
                    for (int mt = 0; mt < 2; ++mt)
                        #pragma unroll
                        for (int nt = 0; nt < 4; ++nt)
                        {
                            const uint32_t* xw = (const uint32_t*) xv[nt][hl];
                            mma_f16_s(p[mt][nt], h[mt][0][2 * j], h[mt][1][2 * j], h[mt][0][2 * j + 1], h[mt][1][2 * j + 1], xw[2 * j], xw[2 * j + 1]);
                        }
        }
        if (ks & 1)
        {
            // end of a 128-wide k block: promote with the scales (decode tile_mma's expressions)
            const int kb = ks >> 1;
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt)
            {
                const float sw = ssw[(UP && mw >= 2) ? 1 : 0][kb];
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt)
                {
                    const int c0 = nw * 32 + nt * 8 + 2 * t;
                    const float a0 = sr0[nt] >= 0 ? ssa[c0][kb] * sw : 0.f;
                    const float a1 = sr1[nt] >= 0 ? ssa[c0 + 1][kb] * sw : 0.f;
                    acc[mt][nt][0] += p[mt][nt][0] * a0; acc[mt][nt][1] += p[mt][nt][1] * a1;
                    acc[mt][nt][2] += p[mt][nt][2] * a0; acc[mt][nt][3] += p[mt][nt][3] * a1;
                    p[mt][nt][0] = p[mt][nt][1] = p[mt][nt][2] = p[mt][nt][3] = 0.f;
                }
            }
            // end of a 512-wide k slice (up_kernel's KS slices; down: K = 512, one slice)
            if ((kb & 3) == 3)
            {
                #pragma unroll
                for (int mt = 0; mt < 2; ++mt)
                    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt)
                        #pragma unroll
                        for (int c = 0; c < 4; ++c)
                        {
                            tot[mt][nt][c] = kb == 3 ? acc[mt][nt][c] : tot[mt][nt][c] + acc[mt][nt][c];
                            acc[mt][nt][c] = 0.f;
                        }
            }
        }
    }
    asm volatile("cp.async.wait_group 0;\n" ::);
    __syncthreads();
    // epilogue through shared memory: red[row][pair] (row 0..127 of the block tile)
    float* red = (float*) gsm;
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt)
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt)
        {
            const int r = mw * 32 + mt * 16 + gq, c0 = nw * 32 + nt * 8 + 2 * t;
            red[r * (GT + 1) + c0] = tot[mt][nt][0]; red[r * (GT + 1) + c0 + 1] = tot[mt][nt][1];
            red[(r + 8) * (GT + 1) + c0] = tot[mt][nt][2]; red[(r + 8) * (GT + 1) + c0 + 1] = tot[mt][nt][3];
        }
    __syncthreads();
    if (UP)
    {
        for (int i = tid; i < GT * 64; i += 256)
        {
            const int col = i >> 6, row = i & 63;
            if (col >= nv) break;
            const float gs = red[row * (GT + 1) + col], us = red[(64 + row) * (GT + 1) + col];
            const float sl = gs / (1.0f + expf(-gs));
            out[(int64_t) spair[col] * Nout + n0 + row] = sl * us;
        }
    }
    else
    {
        for (int i = tid; i < GT * 128; i += 256)
        {
            const int col = i >> 7, row = i & 127;
            if (col >= nv) break;
            out[(int64_t) spair[col] * Nout + n0 + row] = red[row * (GT + 1) + col];
        }
    }
}

// vectorized combine_gate (float4; bitwise combine_gate_kernel)
__global__ void combine_gate_v4_kernel(const float* __restrict__ y, const float* __restrict__ w, int topk, int H, const float* __restrict__ gl,
                                       int64_t ldg, int gcol, const float* __restrict__ dd, int64_t ldd, float* __restrict__ out, int64_t ldo)
{
    const int r = blockIdx.x, d4 = blockIdx.y * 256 + threadIdx.x;
    if (d4 * 4 >= H) return;
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int k = 0; k < topk; ++k)
    {
        const float wk = w[r * topk + k];
        const float4 yv = *(const float4*) (y + (int64_t) (r * topk + k) * H + d4 * 4);
        v.x += wk * yv.x; v.y += wk * yv.y; v.z += wk * yv.z; v.w += wk * yv.w;
    }
    const float sg = 1.0f / (1.0f + expf(-gl[(int64_t) r * ldg + gcol]));
    const float4 dv = *(const float4*) (dd + (int64_t) r * ldd + d4 * 4);
    *(float4*) (out + (int64_t) r * ldo + d4 * 4) = make_float4(v.x + sg * dv.x, v.y + sg * dv.y, v.z + sg * dv.z, v.w + sg * dv.w);
}

__global__ void init_out_gate_kernel(int R, int H, const float* __restrict__ gl, int64_t ldg, int gcol,
                                     const float* __restrict__ dd, int64_t ldd, float* __restrict__ out, int64_t ldo)
{
    const int r = blockIdx.x, d4 = blockIdx.y * 256 + threadIdx.x;
    if (d4 * 4 >= H) return;
    if (gl)
    {
        const float sg = 1.0f / (1.0f + expf(-gl[(int64_t) r * ldg + gcol]));
        const float4 dv = *(const float4*) (dd + (int64_t) r * ldd + d4 * 4);
        *(float4*) (out + (int64_t) r * ldo + d4 * 4) = make_float4(sg * dv.x, sg * dv.y, sg * dv.z, sg * dv.w);
    }
    else if (dd)
        *(float4*) (out + (int64_t) r * ldo + d4 * 4) = *(const float4*) (dd + (int64_t) r * ldd + d4 * 4);
    else
        *(float4*) (out + (int64_t) r * ldo + d4 * 4) = make_float4(0.f, 0.f, 0.f, 0.f);
}

template <bool FUSE_COMBINE = false>
__global__ __launch_bounds__(256, 2) void down_a16_v2_kernel(
    const int64_t* __restrict__ tab, int E, const int* __restrict__ gbase, int maxt, int topk,
    const uint8_t* __restrict__ act, const float* __restrict__ sa, int K, int Nout, float* __restrict__ out,
    const float* __restrict__ wt = nullptr, int64_t ldo = 0)
{
    constexpr int WB = 128 * 64, AB = GT * 128;
    extern __shared__ __align__(16) uint8_t gsm[];
    __shared__ int srow[GT], spair[GT];
    __shared__ float ssa[GT][17], ssw[16], swt[GT];
    const GG g = gg_at((int*) gbase, E, maxt);
    const int tile = blockIdx.y;
    if (tile >= g.hdr[0]) return;
    const int e = g.te[tile], p0 = g.tp[tile], cnt = g.cnt[e];
    const int* pl = g.pl + g.off[e];
    const int nv = min(GT, cnt - p0);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gq = lane >> 2, t = lane & 3;
    const int mw = warp & 3, nw = warp >> 2;
    const int n0 = blockIdx.x * 128, nkb = K / BLK, nks = K / 64;
    const int64_t ldact = 4 * (int64_t) K;
    if (tid < GT)
    {
        const int pp = tid < nv ? pl[p0 + tid] : -1;
        spair[tid] = pp;
        srow[tid] = pp;
        if constexpr (FUSE_COMBINE) swt[tid] = pp >= 0 ? wt[pp] : 0.f;
    }
    const uint8_t* W0 = (const uint8_t*) tab[2 * E + e] + (int64_t) n0 * K;
    const uint8_t* W1 = W0 + (int64_t) 64 * K;
    const float* ws = (const float*) tab[5 * E + e] + (n0 / BLK) * nkb;
    __syncthreads();
    for (int i = tid; i < GT * nkb; i += 256)
    {
        const int c = i / nkb, kb = i % nkb, r = srow[c];
        ssa[c][kb] = r >= 0 ? sa[(int64_t) r * nkb + kb] : 0.f;
    }
    if (tid < nkb) ssw[tid] = ws[tid];
    __syncthreads();
    auto swW = [](int row, int c) { return row * 64 + ((c ^ (row & 3)) << 4); };
    auto swA = [](int row, int c) { return row * 128 + ((c ^ (row & 7)) << 4); };
    uint8_t* sW_base = gsm;
    uint8_t* sA_base = gsm + 2 * WB;
    auto loadW = [&](int slot, int ks) {
        uint8_t* sW = sW_base + slot * WB;
        #pragma unroll
        for (int j = 0; j < 2; ++j)
        {
            const int i = tid + j * 256, row = i >> 2, c = i & 3;
            const uint8_t* src = (row < 64 ? W0 + (int64_t) row * K : W1 + (int64_t) (row - 64) * K) + ks * 64 + c * 16;
            cpa16z(sW + swW(row, c), src, true);
        }
    };
    auto loadA = [&](int slot, int ks, int pln) {
        uint8_t* sA = sA_base + slot * AB;
        #pragma unroll
        for (int j = 0; j < 2; ++j)
        {
            const int i = tid + j * 256, tok = i >> 3, c = i & 7, r = srow[tok];
            const uint8_t* src = r >= 0 ? act + (int64_t) r * ldact + (int64_t) pln * 2 * K + ks * 128 + c * 16 : act;
            cpa16z(sA + swA(tok, c), src, r >= 0);
        }
    };
    float p[2][4][4] = {}, acc[2][4][4] = {};
    loadW(0, 0);
    loadA(0, 0, 1);
    asm volatile("cp.async.commit_group;\n" ::);
    for (int ks = 0; ks < nks; ++ks)
    {
        const int ws_cur = ks & 1, ws_nxt = ws_cur ^ 1;
        loadA(1, ks, 0);
        if (ks + 1 < nks) loadW(ws_nxt, ks + 1);
        asm volatile("cp.async.commit_group;\n" ::);
        asm volatile("cp.async.wait_group 1;\n" ::);
        __syncthreads();
        const uint8_t* sW = sW_base + ws_cur * WB;
        auto do_plane = [&](const uint8_t* sA) {
            #pragma unroll
            for (int half = 0; half < 2; ++half)
            {
                uint4 xh[4];
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt)
                    xh[nt] = *(const uint4*) (sA + swA(nw * 32 + nt * 8 + gq, 2 * t + half));
                #pragma unroll
                for (int mt = 0; mt < 2; ++mt)
                {
                    const int r = mw * 32 + mt * 16 + gq;
                    const uint2 w0 = *(const uint2*) (sW + swW(r, t) + half * 8);
                    const uint2 w1 = *(const uint2*) (sW + swW(r + 8, t) + half * 8);
                    const uint32_t w0a[2] = {w0.x, w0.y}, w1a[2] = {w1.x, w1.y};
                    #pragma unroll
                    for (int jj = 0; jj < 2; ++jj)
                    {
                        const uint32_t a0 = e4m3x2_h2(w0a[jj]), a2 = e4m3x2_h2(w0a[jj] >> 16);
                        const uint32_t a1 = e4m3x2_h2(w1a[jj]), a3 = e4m3x2_h2(w1a[jj] >> 16);
                        #pragma unroll
                        for (int nt = 0; nt < 4; ++nt)
                        {
                            const uint32_t* xw = (const uint32_t*) &xh[nt];
                            mma_f16_s(p[mt][nt], a0, a1, a2, a3, xw[2 * jj], xw[2 * jj + 1]);
                        }
                    }
                }
            }
        };
        do_plane(sA_base);
        __syncthreads();
        if (ks + 1 < nks) loadA(0, ks + 1, 1);
        asm volatile("cp.async.commit_group;\n" ::);
        asm volatile("cp.async.wait_group 1;\n" ::);
        __syncthreads();
        do_plane(sA_base + AB);
        __syncthreads();
        if (ks & 1)
        {
            const int kb = ks >> 1;
            const float sw = ssw[kb];
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt)
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt)
                {
                    const int c0 = nw * 32 + nt * 8 + 2 * t;
                    const float a0 = ssa[c0][kb] * sw, a1 = ssa[c0 + 1][kb] * sw;
                    acc[mt][nt][0] += p[mt][nt][0] * a0; acc[mt][nt][1] += p[mt][nt][1] * a1;
                    acc[mt][nt][2] += p[mt][nt][2] * a0; acc[mt][nt][3] += p[mt][nt][3] * a1;
                    p[mt][nt][0] = p[mt][nt][1] = p[mt][nt][2] = p[mt][nt][3] = 0.f;
                }
        }
    }
    asm volatile("cp.async.wait_group 0;\n" ::);
    __syncthreads();
    float* red = (float*) gsm;
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt)
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt)
        {
            const int r = mw * 32 + mt * 16 + gq, c0 = nw * 32 + nt * 8 + 2 * t;
            red[r * (GT + 1) + c0] = acc[mt][nt][0]; red[r * (GT + 1) + c0 + 1] = acc[mt][nt][1];
            red[(r + 8) * (GT + 1) + c0] = acc[mt][nt][2]; red[(r + 8) * (GT + 1) + c0 + 1] = acc[mt][nt][3];
        }
    __syncthreads();
    for (int i = tid; i < GT * 128; i += 256)
    {
        const int col = i >> 7, row = i & 127;
        if (col >= nv) break;
        if constexpr (FUSE_COMBINE)
            atomicAdd(out + (int64_t) (spair[col] / topk) * ldo + n0 + row, red[row * (GT + 1) + col] * swt[col]);
        else
            out[(int64_t) spair[col] * Nout + n0 + row] = red[row * (GT + 1) + col];
    }
}

// A16 up GEMM 64x64 (32 gate + 32 up, 2 blocks/SM, 104 regs, 0 spills, 24KB smem; bitwise gemm_kernel<ACT_A16, true>)
__global__ __launch_bounds__(256, 2) void up_a16_64x64_kernel(
    const int64_t* __restrict__ tab, int E, const int* __restrict__ gbase, int maxt, int topk,
    const uint8_t* __restrict__ act, const float* __restrict__ sa, int K, int Nout, float* __restrict__ out)
{
    constexpr int WB = 64 * 64, AB = GT * 128;
    extern __shared__ __align__(16) uint8_t gsm[];
    __shared__ int srow[GT], spair[GT];
    __shared__ float ssa[GT][17], ssw[2][16];
    const GG g = gg_at((int*) gbase, E, maxt);
    const int tile = blockIdx.y;
    if (tile >= g.hdr[0]) return;
    const int e = g.te[tile], p0 = g.tp[tile], cnt = g.cnt[e];
    const int* pl = g.pl + g.off[e];
    const int nv = min(GT, cnt - p0);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gq = lane >> 2, t = lane & 3;
    const int mw = warp & 3, nw = warp >> 2;
    const int n0 = blockIdx.x * 32, nkb = K / BLK, nks = K / 64;
    const int64_t ldact = 4 * (int64_t) K;
    if (tid < GT)
    {
        const int pp = tid < nv ? pl[p0 + tid] : -1;
        spair[tid] = pp;
        srow[tid] = pp < 0 ? -1 : pp / topk;
    }
    const uint8_t* W0 = (const uint8_t*) tab[e] + (int64_t) n0 * K;
    const uint8_t* W1 = (const uint8_t*) tab[E + e] + (int64_t) n0 * K;
    const float* ws0 = (const float*) tab[3 * E + e] + (n0 / BLK) * nkb;
    const float* ws1 = (const float*) tab[4 * E + e] + (n0 / BLK) * nkb;
    __syncthreads();
    for (int i = tid; i < GT * nkb; i += 256)
    {
        const int c = i / nkb, kb = i % nkb, r = srow[c];
        ssa[c][kb] = r >= 0 ? sa[(int64_t) r * nkb + kb] : 0.f;
    }
    if (tid < 2 * nkb) ssw[tid / nkb][tid % nkb] = (tid < nkb ? ws0 : ws1)[tid % nkb];
    __syncthreads();
    auto swW = [](int row, int c) { return row * 64 + ((c ^ (row & 3)) << 4); };
    auto swA = [](int row, int c) { return row * 128 + ((c ^ (row & 7)) << 4); };
    uint8_t* sW_base = gsm;
    uint8_t* sA_base = gsm + 2 * WB;
    auto loadW = [&](int slot, int ks) {
        uint8_t* sW = sW_base + slot * WB;
        const int row = tid >> 2, c = tid & 3;
        const uint8_t* src = (row < 32 ? W0 + (int64_t) row * K : W1 + (int64_t) (row - 32) * K) + ks * 64 + c * 16;
        cpa16z(sW + swW(row, c), src, true);
    };
    auto loadA = [&](int slot, int ks, int pln) {
        uint8_t* sA = sA_base + slot * AB;
        #pragma unroll
        for (int j = 0; j < 2; ++j)
        {
            const int i = tid + j * 256, tok = i >> 3, c = i & 7, r = srow[tok];
            const uint8_t* src = r >= 0 ? act + (int64_t) r * ldact + (int64_t) pln * 2 * K + ks * 128 + c * 16 : act;
            cpa16z(sA + swA(tok, c), src, r >= 0);
        }
    };
    float p[4][4] = {}, acc[4][4] = {}, tot[4][4] = {};
    loadW(0, 0);
    loadA(0, 0, 1);
    asm volatile("cp.async.commit_group;\n" ::);
    for (int ks = 0; ks < nks; ++ks)
    {
        const int ws_cur = ks & 1, ws_nxt = ws_cur ^ 1;
        loadA(1, ks, 0);
        if (ks + 1 < nks) loadW(ws_nxt, ks + 1);
        asm volatile("cp.async.commit_group;\n" ::);
        asm volatile("cp.async.wait_group 1;\n" ::);
        __syncthreads();
        const uint8_t* sW = sW_base + ws_cur * WB;
        const int r = mw * 16 + gq;
        uint32_t h0[8], h1[8];
        e4m3x16_h2(*(const uint4*) (sW + swW(r, t)), h0);
        e4m3x16_h2(*(const uint4*) (sW + swW(r + 8, t)), h1);
        auto do_plane = [&](const uint8_t* sA) {
            uint4 xv[4][2];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt)
            {
                const int col = nw * 32 + nt * 8 + gq;
                xv[nt][0] = *(const uint4*) (sA + swA(col, 2 * t));
                xv[nt][1] = *(const uint4*) (sA + swA(col, 2 * t + 1));
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt)
                {
                    const uint32_t* xw = (const uint32_t*) xv[nt];
                    mma_f16_s(p[nt], h0[2 * j], h1[2 * j], h0[2 * j + 1], h1[2 * j + 1], xw[2 * j], xw[2 * j + 1]);
                }
        };
        do_plane(sA_base);
        __syncthreads();
        if (ks + 1 < nks) loadA(0, ks + 1, 1);
        asm volatile("cp.async.commit_group;\n" ::);
        asm volatile("cp.async.wait_group 1;\n" ::);
        __syncthreads();
        do_plane(sA_base + AB);
        __syncthreads();
        if (ks & 1)
        {
            const int kb = ks >> 1;
            const float sw = ssw[mw >= 2 ? 1 : 0][kb];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt)
            {
                const int c0 = nw * 32 + nt * 8 + 2 * t;
                const float a0 = ssa[c0][kb] * sw, a1 = ssa[c0 + 1][kb] * sw;
                acc[nt][0] += p[nt][0] * a0; acc[nt][1] += p[nt][1] * a1;
                acc[nt][2] += p[nt][2] * a0; acc[nt][3] += p[nt][3] * a1;
                p[nt][0] = p[nt][1] = p[nt][2] = p[nt][3] = 0.f;
            }
            if ((kb & 3) == 3)
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt)
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) { tot[nt][c] = kb == 3 ? acc[nt][c] : tot[nt][c] + acc[nt][c]; acc[nt][c] = 0.f; }
        }
    }
    asm volatile("cp.async.wait_group 0;\n" ::);
    __syncthreads();
    float* red = (float*) gsm;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt)
    {
        const int r = mw * 16 + gq, c0 = nw * 32 + nt * 8 + 2 * t;
        red[r * (GT + 1) + c0] = tot[nt][0]; red[r * (GT + 1) + c0 + 1] = tot[nt][1];
        red[(r + 8) * (GT + 1) + c0] = tot[nt][2]; red[(r + 8) * (GT + 1) + c0 + 1] = tot[nt][3];
    }
    __syncthreads();
    for (int i = tid; i < GT * 32; i += 256)
    {
        const int col = i >> 5, row = i & 31;
        if (col >= nv) break;
        const float gs = red[row * (GT + 1) + col], us = red[(32 + row) * (GT + 1) + col];
        out[(int64_t) spair[col] * Nout + n0 + row] = (gs / (1.0f + expf(-gs))) * us;
    }
}

// L1 (opt-in QWEN4_FP8_MOE_NOTOT=1, default off): A16 up GEMM 128x64 without 512-k tot slice reduction
// (only changes FP32 addition order of the 16 k-blocks; 2 blocks/SM, 128 regs, 32KB smem)
__global__ __launch_bounds__(256, 2) void up_a16_notot_kernel(
    const int64_t* __restrict__ tab, int E, const int* __restrict__ gbase, int maxt, int topk,
    const uint8_t* __restrict__ act, const float* __restrict__ sa, int K, int Nout, float* __restrict__ out)
{
    constexpr int WB = 128 * 64, AB = GT * 128;
    extern __shared__ __align__(16) uint8_t gsm[];
    __shared__ int srow[GT], spair[GT];
    __shared__ float ssa[GT][17], ssw[2][16];
    const GG g = gg_at((int*) gbase, E, maxt);
    const int tile = blockIdx.y;
    if (tile >= g.hdr[0]) return;
    const int e = g.te[tile], p0 = g.tp[tile], cnt = g.cnt[e];
    const int* pl = g.pl + g.off[e];
    const int nv = min(GT, cnt - p0);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gq = lane >> 2, t = lane & 3;
    const int mw = warp & 3, nw = warp >> 2;
    const int n0 = blockIdx.x * 64, nkb = K / BLK, nks = K / 64;
    const int64_t ldact = 4 * (int64_t) K;
    if (tid < GT)
    {
        const int pp = tid < nv ? pl[p0 + tid] : -1;
        spair[tid] = pp;
        srow[tid] = pp < 0 ? -1 : pp / topk;
    }
    const uint8_t* W0 = (const uint8_t*) tab[e] + (int64_t) n0 * K;
    const uint8_t* W1 = (const uint8_t*) tab[E + e] + (int64_t) n0 * K;
    const float* ws0 = (const float*) tab[3 * E + e] + (n0 / BLK) * nkb;
    const float* ws1 = (const float*) tab[4 * E + e] + (n0 / BLK) * nkb;
    __syncthreads();
    for (int i = tid; i < GT * nkb; i += 256)
    {
        const int c = i / nkb, kb = i % nkb, r = srow[c];
        ssa[c][kb] = r >= 0 ? sa[(int64_t) r * nkb + kb] : 0.f;
    }
    if (tid < 2 * nkb) ssw[tid / nkb][tid % nkb] = (tid < nkb ? ws0 : ws1)[tid % nkb];
    __syncthreads();
    auto swW = [](int row, int c) { return row * 64 + ((c ^ (row & 3)) << 4); };
    auto swA = [](int row, int c) { return row * 128 + ((c ^ (row & 7)) << 4); };
    uint8_t* sW_base = gsm;
    uint8_t* sA_base = gsm + 2 * WB;
    auto loadW = [&](int slot, int ks) {
        uint8_t* sW = sW_base + slot * WB;
        #pragma unroll
        for (int j = 0; j < 2; ++j)
        {
            const int i = tid + j * 256, row = i >> 2, c = i & 3;
            const uint8_t* src = (row < 64 ? W0 + (int64_t) row * K : W1 + (int64_t) (row - 64) * K) + ks * 64 + c * 16;
            cpa16z(sW + swW(row, c), src, true);
        }
    };
    auto loadA = [&](int slot, int ks, int pln) {
        uint8_t* sA = sA_base + slot * AB;
        #pragma unroll
        for (int j = 0; j < 2; ++j)
        {
            const int i = tid + j * 256, tok = i >> 3, c = i & 7, r = srow[tok];
            const uint8_t* src = r >= 0 ? act + (int64_t) r * ldact + (int64_t) pln * 2 * K + ks * 128 + c * 16 : act;
            cpa16z(sA + swA(tok, c), src, r >= 0);
        }
    };
    float p[2][4][4] = {}, acc[2][4][4] = {};
    loadW(0, 0);
    loadA(0, 0, 1);
    asm volatile("cp.async.commit_group;\n" ::);
    for (int ks = 0; ks < nks; ++ks)
    {
        const int ws_cur = ks & 1, ws_nxt = ws_cur ^ 1;
        loadA(1, ks, 0);
        if (ks + 1 < nks) loadW(ws_nxt, ks + 1);
        asm volatile("cp.async.commit_group;\n" ::);
        asm volatile("cp.async.wait_group 1;\n" ::);
        __syncthreads();
        const uint8_t* sW = sW_base + ws_cur * WB;
        auto do_plane = [&](const uint8_t* sA) {
            #pragma unroll
            for (int half = 0; half < 2; ++half)
            {
                uint4 xh[4];
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt)
                    xh[nt] = *(const uint4*) (sA + swA(nw * 32 + nt * 8 + gq, 2 * t + half));
                #pragma unroll
                for (int mt = 0; mt < 2; ++mt)
                {
                    const int r = mw * 32 + mt * 16 + gq;
                    const uint2 w0 = *(const uint2*) (sW + swW(r, t) + half * 8);
                    const uint2 w1 = *(const uint2*) (sW + swW(r + 8, t) + half * 8);
                    const uint32_t w0a[2] = {w0.x, w0.y}, w1a[2] = {w1.x, w1.y};
                    #pragma unroll
                    for (int jj = 0; jj < 2; ++jj)
                    {
                        const uint32_t a0 = e4m3x2_h2(w0a[jj]), a2 = e4m3x2_h2(w0a[jj] >> 16);
                        const uint32_t a1 = e4m3x2_h2(w1a[jj]), a3 = e4m3x2_h2(w1a[jj] >> 16);
                        #pragma unroll
                        for (int nt = 0; nt < 4; ++nt)
                        {
                            const uint32_t* xw = (const uint32_t*) &xh[nt];
                            mma_f16_s(p[mt][nt], a0, a1, a2, a3, xw[2 * jj], xw[2 * jj + 1]);
                        }
                    }
                }
            }
        };
        do_plane(sA_base);
        __syncthreads();
        if (ks + 1 < nks) loadA(0, ks + 1, 1);
        asm volatile("cp.async.commit_group;\n" ::);
        asm volatile("cp.async.wait_group 1;\n" ::);
        __syncthreads();
        do_plane(sA_base + AB);
        __syncthreads();
        if (ks & 1)
        {
            const int kb = ks >> 1;
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt)
            {
                const float sw = ssw[mw >= 2 ? 1 : 0][kb];
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt)
                {
                    const int c0 = nw * 32 + nt * 8 + 2 * t;
                    const float a0 = ssa[c0][kb] * sw, a1 = ssa[c0 + 1][kb] * sw;
                    acc[mt][nt][0] += p[mt][nt][0] * a0; acc[mt][nt][1] += p[mt][nt][1] * a1;
                    acc[mt][nt][2] += p[mt][nt][2] * a0; acc[mt][nt][3] += p[mt][nt][3] * a1;
                    p[mt][nt][0] = p[mt][nt][1] = p[mt][nt][2] = p[mt][nt][3] = 0.f;
                }
            }
        }
    }
    asm volatile("cp.async.wait_group 0;\n" ::);
    __syncthreads();
    float* red = (float*) gsm;
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt)
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt)
        {
            const int r = mw * 32 + mt * 16 + gq, c0 = nw * 32 + nt * 8 + 2 * t;
            red[r * (GT + 1) + c0] = acc[mt][nt][0]; red[r * (GT + 1) + c0 + 1] = acc[mt][nt][1];
            red[(r + 8) * (GT + 1) + c0] = acc[mt][nt][2]; red[(r + 8) * (GT + 1) + c0 + 1] = acc[mt][nt][3];
        }
    __syncthreads();
    for (int i = tid; i < GT * 64; i += 256)
    {
        const int col = i >> 6, row = i & 63;
        if (col >= nv) break;
        const float gs = red[row * (GT + 1) + col], us = red[(64 + row) * (GT + 1) + col];
        out[(int64_t) spair[col] * Nout + n0 + row] = (gs / (1.0f + expf(-gs))) * us;
    }
}


struct GWs { int* grp; uint8_t* actx; float* sax; float* h; uint8_t* acth; float* sah; float* y; size_t bytes; };
static GWs gcarve(void* base, int R, int topk, int E, int H, int I)
{
    const size_t np = (size_t) R * topk;
    auto al = [](size_t n) { return (n + 255) / 256 * 256; };
    size_t o = 0;
    GWs w;
    char* b = (char*) base;
    w.grp = (int*) (b + o); o += al(gg_ints((int) np, E) * 4);
    w.actx = (uint8_t*) (b + o); o += al((size_t) R * H * 4);
    w.sax = (float*) (b + o); o += al((size_t) R * (H / BLK) * 4);
    w.h = (float*) (b + o); o += al(np * I * 4);
    w.acth = (uint8_t*) (b + o); o += al(np * I * 4);
    w.sah = (float*) (b + o); o += al(np * (I / BLK) * 4);
    w.y = (float*) (b + o); o += al(np * H * 4);
    w.bytes = o;
    return w;
}

// gl != null (M5b): the shared expert's gate folded into the combine (combine_gate_kernel, add = dd: bitwise add = gate_scale(gl, dd))
template <int MODE>
static int run_gemm(const float* x, int64_t ldx, int R, const int* idx, const float* wt, int topk, const int64_t* tab, int E, int H, int I,
                    const float* add, int64_t lda, float* out, int64_t ldo, void* ws, cudaStream_t st,
                    const float* gl = nullptr, int64_t ldg = 0, int gcol = 0)
{
    using C = GCfg<MODE>;
    const int np = R * topk, maxt = gg_maxt(np, E);
    GWs w = gcarve(ws, R, topk, E, H, I);
    const GG g = gg_at(w.grp, E, maxt);
    cudaMemsetAsync(g.cnt, 0, sizeof(int) * E, st);
    gcount_kernel<<<(np + 255) / 256, 256, 0, st>>>(idx, np, g.cnt);
    gscan_kernel<<<1, 1024, 0, st>>>(E, g);
    gfill_kernel<<<(np + 255) / 256, 256, 0, st>>>(idx, np, g);
    const int64_t ldx_op = MODE == ACT_A8 ? H : 4 * H, ldh_op = MODE == ACT_A8 ? I : 4 * I;
    quant_kernel<MODE><<<dim3(R, (H + 511) / 512), 128, 0, st>>>(x, ldx, H, w.actx, ldx_op, w.sax);
    const char* v1e = getenv("QWEN4_FP8_MOE_V1");
    const bool use_v1 = v1e && v1e[0] == '1';
    if constexpr (MODE == ACT_A16)
    {
        if (!use_v1)
        {
            constexpr int SM_DN = 128 * (GT + 1) * 4;
            constexpr int SM_U64 = 2 * 64 * 64 + 2 * GT * 128;
            static bool attr2 = false;
            if (!attr2)
            {
                cudaFuncSetAttribute(down_a16_v2_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, SM_DN);
                cudaFuncSetAttribute(down_a16_v2_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, SM_DN);
                cudaFuncSetAttribute(up_a16_64x64_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SM_U64);
                cudaFuncSetAttribute(up_a16_notot_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SM_DN);
                attr2 = true;
            }
            const char* nte = getenv("QWEN4_FP8_MOE_NOTOT");
            if (!(nte && nte[0] == '0'))
                up_a16_notot_kernel<<<dim3(I / 64, maxt), 256, SM_DN, st>>>(tab, E, w.grp, maxt, topk, w.actx, w.sax, H, I, w.h);
            else
                up_a16_64x64_kernel<<<dim3(I / 32, maxt), 256, SM_U64, st>>>(tab, E, w.grp, maxt, topk, w.actx, w.sax, H, I, w.h);
            quant_kernel<MODE><<<dim3(np, (I + 511) / 512), 128, 0, st>>>(w.h, I, I, w.acth, ldh_op, w.sah);
            const char* fce = getenv("QWEN4_FP8_MOE_COMBINE");
            const bool fuse_comb = !(fce && fce[0] == '0') && (H & 3) == 0 && (ldo & 3) == 0 && (!add || ((lda & 3) == 0 && (((uintptr_t) add & 15) == 0))) && (((uintptr_t) out & 15) == 0);
            if (fuse_comb)
            {
                init_out_gate_kernel<<<dim3(R, (H / 4 + 255) / 256), 256, 0, st>>>(R, H, gl, ldg, gcol, add, lda, out, ldo);
                down_a16_v2_kernel<true><<<dim3(H / 128, maxt), 256, SM_DN, st>>>(tab, E, w.grp, maxt, topk, w.acth, w.sah, I, H, out, wt, ldo);
            }
            else
            {
                down_a16_v2_kernel<false><<<dim3(H / 128, maxt), 256, SM_DN, st>>>(tab, E, w.grp, maxt, topk, w.acth, w.sah, I, H, w.y);
                if (gl && (H & 3) == 0 && (lda & 3) == 0 && (ldo & 3) == 0 && (((uintptr_t) add & 15) == 0) && (((uintptr_t) out & 15) == 0))
                    combine_gate_v4_kernel<<<dim3(R, (H / 4 + 255) / 256), 256, 0, st>>>(w.y, wt, topk, H, gl, ldg, gcol, add, lda, out, ldo);
                else if (gl) combine_gate_kernel<<<dim3(R, (H + 255) / 256), 256, 0, st>>>(w.y, wt, topk, H, gl, ldg, gcol, add, lda, out, ldo);
                else combine_kernel<<<dim3(R, (H + 255) / 256), 256, 0, st>>>(w.y, wt, topk, H, add, lda, out, ldo);
            }
            return (int) cudaGetLastError();
        }
    }
    static bool attr = false;   // per instantiation
    if (!attr)
    {
        cudaFuncSetAttribute(gemm_kernel<MODE, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM);
        cudaFuncSetAttribute(gemm_kernel<MODE, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM);
        attr = true;
    }
    gemm_kernel<MODE, true><<<dim3(I / 64, maxt), 256, C::SMEM, st>>>(tab, E, w.grp, maxt, topk, w.actx, w.sax, H, I, w.h);
    quant_kernel<MODE><<<dim3(np, (I + 511) / 512), 128, 0, st>>>(w.h, I, I, w.acth, ldh_op, w.sah);
    gemm_kernel<MODE, false><<<dim3(H / 128, maxt), 256, C::SMEM, st>>>(tab, E, w.grp, maxt, topk, w.acth, w.sah, I, H, w.y);
    if (gl) combine_gate_kernel<<<dim3(R, (H + 255) / 256), 256, 0, st>>>(w.y, wt, topk, H, gl, ldg, gcol, add, lda, out, ldo);
    else combine_kernel<<<dim3(R, (H + 255) / 256), 256, 0, st>>>(w.y, wt, topk, H, add, lda, out, ldo);
    return (int) cudaGetLastError();
}

}  // namespace b128

extern "C" {

size_t spark_fp8_b128_moe_ws_bytes(int R, int topk, int E, int H, int I) { return b128::carve(nullptr, R, topk, E, H, I).bytes; }

// x [R, H] fp32 (row stride ldx), idx [R, topk] int32, w [R, topk] f32 (renormalized router weights), tab [6, E] int64 device
// pointers (see up_kernel), add [R, H] fp32 (row stride lda; null: none) -> out [R, H] fp32 (row stride ldo).
// mode: b128::ACT_A8 (0, W8A8 dynamic per-token-group-128) or ACT_A16 (1, W8A16). Supported shapes: H = 2048, I = 512.
int spark_fp8_b128_moe(const void* x, int64_t ldx, int R, const void* idx, const void* w, int topk, const void* tab, int E, int H, int I,
                       const void* add, int64_t lda, void* out, int64_t ldo, int mode, void* ws, cudaStream_t st)
{
    if (H != 2048 || I != 512 || R < 1 || R * topk > 4096 || E < 1 || E > 1024 || topk < 1) return (int) cudaErrorInvalidValue;
    if (mode == b128::ACT_A8)
        return b128::run<b128::ACT_A8>((const float*) x, ldx, R, (const int*) idx, (const float*) w, topk, (const int64_t*) tab, E, H, I,
                                      (const float*) add, lda, (float*) out, ldo, ws, st);
    if (mode == b128::ACT_A16)
        return b128::run<b128::ACT_A16>((const float*) x, ldx, R, (const int*) idx, (const float*) w, topk, (const int64_t*) tab, E, H, I,
                                       (const float*) add, lda, (float*) out, ldo, ws, st);
    return (int) cudaErrorInvalidValue;
}

// M5a decode-row form with the shared expert's gate folded in: out = routed sum + sigmoid(gl[r, gcol]) * dd[r] (dd: the shared
// expert's down output, row stride ldd), bitwise spark_fp8_b128_moe with add = qwen_moe_gate_scale(gl, gcol, dd); the pair grouping
// and the x quantization share one launch.
int spark_fp8_b128_moe_gate(const void* x, int64_t ldx, int R, const void* idx, const void* w, int topk, const void* tab, int E, int H, int I,
                            const void* gl, int64_t ldg, int gcol, const void* dd, int64_t ldd, void* out, int64_t ldo, int mode, void* ws,
                            cudaStream_t st)
{
    if (H != 2048 || I != 512 || R < 1 || R * topk > 4096 || E < 1 || E > 1024 || topk < 1 || !gl || !dd) return (int) cudaErrorInvalidValue;
    if (mode == b128::ACT_A8)
        return b128::run<b128::ACT_A8>((const float*) x, ldx, R, (const int*) idx, (const float*) w, topk, (const int64_t*) tab, E, H, I,
                                      (const float*) dd, ldd, (float*) out, ldo, ws, st, (const float*) gl, ldg, gcol);
    if (mode == b128::ACT_A16)
        return b128::run<b128::ACT_A16>((const float*) x, ldx, R, (const int*) idx, (const float*) w, topk, (const int64_t*) tab, E, H, I,
                                       (const float*) dd, ldd, (float*) out, ldo, ws, st, (const float*) gl, ldg, gcol);
    return (int) cudaErrorInvalidValue;
}

size_t spark_fp8_b128_moe_gemm_ws_bytes(int R, int topk, int E, int H, int I) { return b128::gcarve(nullptr, R, topk, E, H, I).bytes; }

// spark_fp8_b128_moe for many rows (prefill: R * topk up to 2^20 pairs): the grouped GEMMs (see gemm_kernel); same arguments
// and the same per-row results (bitwise) as the decode-row entry.
int spark_fp8_b128_moe_gemm(const void* x, int64_t ldx, int R, const void* idx, const void* w, int topk, const void* tab, int E, int H, int I,
                            const void* add, int64_t lda, void* out, int64_t ldo, int mode, void* ws, cudaStream_t st)
{
    if (H != 2048 || I != 512 || R < 1 || (int64_t) R * topk > (1 << 20) || E < 1 || E > 1024 || topk < 1) return (int) cudaErrorInvalidValue;
    if (mode == b128::ACT_A8)
        return b128::run_gemm<b128::ACT_A8>((const float*) x, ldx, R, (const int*) idx, (const float*) w, topk, (const int64_t*) tab, E, H, I,
                                           (const float*) add, lda, (float*) out, ldo, ws, st);
    if (mode == b128::ACT_A16)
        return b128::run_gemm<b128::ACT_A16>((const float*) x, ldx, R, (const int*) idx, (const float*) w, topk, (const int64_t*) tab, E, H, I,
                                            (const float*) add, lda, (float*) out, ldo, ws, st);
    return (int) cudaErrorInvalidValue;
}
// M5b: spark_fp8_b128_moe_gemm with the shared expert's gate folded into the combine (out = routed sum + sigmoid(gl[r, gcol]) *
// dd[r]): bitwise spark_fp8_b128_moe_gemm with add = qwen_moe_gate_scale(gl, gcol, dd) (no add buffer, one kernel less).
int spark_fp8_b128_moe_gemm_gate(const void* x, int64_t ldx, int R, const void* idx, const void* w, int topk, const void* tab, int E, int H,
                                 int I, const void* gl, int64_t ldg, int gcol, const void* dd, int64_t ldd, void* out, int64_t ldo, int mode,
                                 void* ws, cudaStream_t st)
{
    if (H != 2048 || I != 512 || R < 1 || (int64_t) R * topk > (1 << 20) || E < 1 || E > 1024 || topk < 1 || !gl || !dd)
        return (int) cudaErrorInvalidValue;
    if (mode == b128::ACT_A8)
        return b128::run_gemm<b128::ACT_A8>((const float*) x, ldx, R, (const int*) idx, (const float*) w, topk, (const int64_t*) tab, E, H, I,
                                           (const float*) dd, ldd, (float*) out, ldo, ws, st, (const float*) gl, ldg, gcol);
    if (mode == b128::ACT_A16)
        return b128::run_gemm<b128::ACT_A16>((const float*) x, ldx, R, (const int*) idx, (const float*) w, topk, (const int64_t*) tab, E, H, I,
                                            (const float*) dd, ldd, (float*) out, ldo, ws, st, (const float*) gl, ldg, gcol);
    return (int) cudaErrorInvalidValue;
}

}
