// SPDX-License-Identifier: MIT
// Qwen4-35B-A3B Gated DeltaNet (linear attention): causal conv + sequential delta-rule recurrence.
// Same structure as qwen_gdn.cu (Qwen3.8-Flash-Next) with this model's shapes and fp32 / BF16 inputs instead of the
// EXL3 fp16 projection parts.
// Per layer: 16 q/k heads, 32 v heads (v head j reads q/k head j/2), head dim 128, conv kernel 4 over
// 8192 q|k|v channels. State S[j] is [v=128][k=128] fp32 (2 MB per layer); conv state [8192, 3] fp32.
// One block per v head, thread i owns row S[j][i][:] in registers. Rows are processed in order:
//   S = exp(g) S;  v' = beta (v - S k);  S += v' k^T;  o = S q
//   g = -exp(A_log) softplus(a + dt_bias), beta = sigmoid(b), q,k L2-normalized (eps 1e-6), q * 128^-0.5.
//   Output: RMSNorm_128(o) * norm_w * sigmoid(z) (plain norm_w, not 1 + w).
// Speculative chains: verify runs with write_state = 0 (the base state is only read); commit replays the accepted
// rows on the base state with write_state = 1, or (QWEN4_GDN_FUSED_COMMIT, default) only copies their inputs to the
// sequence's pending buffers, and the next recurrence launch applies them first (PN below).
// Segments (blockIdx.y): up to 8 sequences batched in one launch, rows [r0, r0 + T) with their own state; a commit
// may read its row count from the device (nd[seg], capped at T) so one captured graph serves any acceptance.
#include <cuda_bf16.h>
#include <cstdint>
#include <cstdlib>

namespace q4gdn {

constexpr int C = 8192, NK = 16, NV = 32, D = 128, MAXSEG = 8;

// PN[g] (null: none): rows of segment g's last chain accepted but not yet applied to S (the fused commit only copied
// their inputs to PY[g] [rows, C] / PAB[g] [rows, 64]); the decode recurrence kernels apply them to S first, with the
// commit's arithmetic (commit_row), write S back, then run the segment's rows. The row-parallel prefill kernels do not
// read PN: the caller flushes pending rows before a step of more than GDN_PEND_ROWS (8) rows.
struct Segs { int n; int r0[MAXSEG]; int T[MAXSEG]; float* S[MAXSEG]; const float* PY[MAXSEG]; const float* PAB[MAXSEG]; const int* PN[MAXSEG]; };

// Segment fields by a runtime index through a select chain: indexing the by-value parameter array directly puts it
// in local memory (stack frame + spills in the recurrence kernels).
template <typename T> __device__ __forceinline__ T pick(const T (&a)[MAXSEG], int g)
{
    return g == 0 ? a[0] : g == 1 ? a[1] : g == 2 ? a[2] : g == 3 ? a[3] : g == 4 ? a[4] : g == 5 ? a[5] : g == 6 ? a[6] : a[7];
}
__device__ __forceinline__ int seg_rows(const Segs& sg, const int* nd, int g)
{
    const int T = pick(sg.T, g);
    return nd ? min(max(nd[g], 0), T) : T;
}

__device__ __forceinline__ float to_f32(float v) { return v; }
__device__ __forceinline__ float to_f32(__nv_bfloat16 v) { return __bfloat162float(v); }

// y[t, c] = silu(sum_j w[c, j] * x[t - 3 + j, c]); rows before 0 come from state[c][0..3) (oldest first).
// grid (C / 256, segments, row blocks of CONV_RT): no recurrence (outputs only read inputs), so rows run in parallel;
// each thread walks CONV_RT rows of one channel starting from the 3 inputs before its block.
constexpr int CONV_RT = 16;
template <typename InT>
__global__ void conv_kernel(const InT* __restrict__ x, int64_t ldx, const Segs sg,
                            const __nv_bfloat16* __restrict__ w, float* __restrict__ y)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int g = blockIdx.y, T = pick(sg.T, g), ta = blockIdx.z * CONV_RT;
    if (ta >= T) return;
    x += (int64_t) pick(sg.r0, g) * ldx;
    y += (int64_t) pick(sg.r0, g) * C;
    const float* state = pick(sg.S, g);
    float w0 = __bfloat162float(w[c * 4 + 0]), w1 = __bfloat162float(w[c * 4 + 1]);
    float w2 = __bfloat162float(w[c * 4 + 2]), w3 = __bfloat162float(w[c * 4 + 3]);
    auto in = [&](int t) { return t >= 0 ? to_f32(x[(int64_t) t * ldx + c]) : state[c * 3 + 3 + t]; };
    float h0 = in(ta - 3), h1 = in(ta - 2), h2 = in(ta - 1);
    for (int t = ta; t < min(T, ta + CONV_RT); ++t)
    {
        float cur = to_f32(x[(int64_t) t * ldx + c]);
        float s = w0 * h0 + w1 * h1 + w2 * h2 + w3 * cur;
        y[(int64_t) t * C + c] = s / (1.0f + __expf(-s));
        h0 = h1; h1 = h2; h2 = cur;
    }
}

// state <- last 3 of (state ++ x[0..n)), n = the segment's committed rows
template <typename InT>
__global__ void conv_commit_kernel(const InT* __restrict__ x, int64_t ldx, const Segs sg, const int* __restrict__ nd)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int g = blockIdx.y, n = seg_rows(sg, nd, g);
    if (c >= C || n <= 0) return;
    x += (int64_t) pick(sg.r0, g) * ldx;
    float* state = pick(sg.S, g);
    float h[3] = {state[c * 3 + 0], state[c * 3 + 1], state[c * 3 + 2]};
    for (int t = 0; t < n; ++t) { h[0] = h[1]; h[1] = h[2]; h[2] = to_f32(x[(int64_t) t * ldx + c]); }
    state[c * 3 + 0] = h[0]; state[c * 3 + 1] = h[1]; state[c * 3 + 2] = h[2];
}

__device__ __forceinline__ float block_sum128(float v, float* red)
{
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    return (red[0] + red[1]) + (red[2] + red[3]);
}

__device__ __forceinline__ float softplus(float x) { return x > 20.0f ? x : log1pf(__expf(x)); }

// One row of the recurrence without the output (a pending row of the fused commit): s = thread i's row of S[j], updated
// in place. The same operations in the same order as the recurrence kernels' loop body, so applying a pending row here
// is bitwise equal to replaying it with write_state = 1.
__device__ __forceinline__ void commit_row(float (&s)[D], const float* yt, const float* abt, int j, int kh, int i, float alog, float dtb,
                                           float* qs, float* ks, float* red)
{
    float q = yt[kh * D + i], k = yt[2048 + kh * D + i], v = yt[4096 + j * D + i];
    float qn = block_sum128(q * q, red);
    float kn = block_sum128(k * k, red);
    __syncthreads();
    qs[i] = q * rsqrtf(qn + 1e-6f) * 0.08838834764831845f;
    ks[i] = k * rsqrtf(kn + 1e-6f);
    __syncthreads();
    float g = -__expf(alog) * softplus(abt[j] + dtb);
    float beta = 1.0f / (1.0f + __expf(-abt[NV + j]));
    float decay = __expf(g);
    float kv = 0.0f;
    #pragma unroll
    for (int kk = 0; kk < D; ++kk) { s[kk] *= decay; kv += s[kk] * ks[kk]; }
    float vp = beta * (v - kv);
    #pragma unroll
    for (int kk = 0; kk < D; ++kk) { s[kk] += vp * ks[kk]; }
}
__device__ __forceinline__ int pend_rows(const Segs& sg, int g) { const int* pn = pick(sg.PN, g); return pn ? *pn : 0; }

// grid (NV, segments) x 128 threads. y [T, 8192] conv output (q 0..2047 | k 2048..4095 | v 4096..),
// ab [T, ldab] (a 0..31 | b 32..63), z [T, ldz]; out [T, 4096] (fp32, null when only committing).
__global__ __launch_bounds__(128) void recur_kernel(
    const float* __restrict__ y, const float* __restrict__ ab, int64_t ldab, const float* __restrict__ z, int64_t ldz,
    const float* __restrict__ A_log, const float* __restrict__ dt_bias,
    const float* __restrict__ norm_w, const Segs sg, const int* __restrict__ nd, float* __restrict__ out, int write_state)
{
    const int j = blockIdx.x, i = threadIdx.x, kh = j >> 1, g = blockIdx.y;
    const int T = seg_rows(sg, nd, g), P = pend_rows(sg, g);
    if (T <= 0 && P <= 0) return;
    const int64_t r0 = pick(sg.r0, g);
    y += r0 * C; ab += r0 * ldab; z += r0 * ldz;
    if (out) out += r0 * (NV * D);
    float* S = pick(sg.S, g);
    __shared__ float qs[D], ks[D], red[4];
    float s[D];
    float* Sj = S + ((int64_t) j * D + i) * D;
    #pragma unroll
    for (int k = 0; k < D; k += 4)
    {
        float4 v = *(const float4*) (Sj + k);
        s[k] = v.x; s[k + 1] = v.y; s[k + 2] = v.z; s[k + 3] = v.w;
    }
    const float alog = A_log[j], dtb = dt_bias[j], nw = norm_w[i];
    if (P > 0)
    {
        const float* py = pick(sg.PY, g);
        const float* pab = pick(sg.PAB, g);
        for (int t = 0; t < P; ++t) commit_row(s, py + (int64_t) t * C, pab + t * 2 * NV, j, kh, i, alog, dtb, qs, ks, red);
        #pragma unroll
        for (int k = 0; k < D; k += 4) *(float4*) (Sj + k) = make_float4(s[k], s[k + 1], s[k + 2], s[k + 3]);
    }
    for (int t = 0; t < T; ++t)
    {
        const float* yt = y + (int64_t) t * C;
        float q = yt[kh * D + i], k = yt[2048 + kh * D + i], v = yt[4096 + j * D + i];
        float qn = block_sum128(q * q, red);
        float kn = block_sum128(k * k, red);
        __syncthreads();
        qs[i] = q * rsqrtf(qn + 1e-6f) * 0.08838834764831845f;
        ks[i] = k * rsqrtf(kn + 1e-6f);
        __syncthreads();
        float gg = -__expf(alog) * softplus(ab[t * ldab + j] + dtb);
        float beta = 1.0f / (1.0f + __expf(-ab[t * ldab + NV + j]));
        float decay = __expf(gg);
        float kv = 0.0f;
        #pragma unroll
        for (int kk = 0; kk < D; ++kk) { s[kk] *= decay; kv += s[kk] * ks[kk]; }
        float vp = beta * (v - kv);
        float o = 0.0f;
        #pragma unroll
        for (int kk = 0; kk < D; ++kk) { s[kk] += vp * ks[kk]; o += s[kk] * qs[kk]; }
        if (out)
        {
            float ms = block_sum128(o * o, red) * (1.0f / D);
            float zz = z[t * ldz + j * D + i];
            out[(int64_t) t * (NV * D) + j * D + i] = o * rsqrtf(ms + 1e-6f) * nw / (1.0f + __expf(-zz));
        }
    }
    if (write_state)
        #pragma unroll
        for (int k = 0; k < D; k += 4)
            *(float4*) (Sj + k) = make_float4(s[k], s[k + 1], s[k + 2], s[k + 3]);
}

// recur_kernel with the state block of head j (128 rows x 128, 64 KB) moved between global and registers through
// shared memory: coalesced 16-byte loads / stores (each thread otherwise walks its own 512-byte row: 32 rows per warp
// instruction). Rows padded to 132 floats (conflict-free 16-byte row reads). Same arithmetic (bitwise equal).
constexpr int SLD = D + 4;
__global__ __launch_bounds__(128) void recur2_kernel(
    const float* __restrict__ y, const float* __restrict__ ab, int64_t ldab, const float* __restrict__ z, int64_t ldz,
    const float* __restrict__ A_log, const float* __restrict__ dt_bias,
    const float* __restrict__ norm_w, const Segs sg, const int* __restrict__ nd, float* __restrict__ out, int write_state)
{
    extern __shared__ __align__(16) float st_sm[];
    const int j = blockIdx.x, i = threadIdx.x, kh = j >> 1, g = blockIdx.y;
    const int T = seg_rows(sg, nd, g), P = pend_rows(sg, g);
    if (T <= 0 && P <= 0) return;
    const int64_t r0 = pick(sg.r0, g);
    y += r0 * C; ab += r0 * ldab; z += r0 * ldz;
    if (out) out += r0 * (NV * D);
    float* S = pick(sg.S, g) + (int64_t) j * D * D;
    __shared__ float qs[D], ks[D], red[4];
    #pragma unroll 8
    for (int q = i; q < D * D / 4; q += 128)
    {
        const float4 v = *(const float4*) (S + 4 * q);
        *(float4*) (st_sm + (q >> 5) * SLD + (q & 31) * 4) = v;
    }
    __syncthreads();
    float s[D];
    #pragma unroll
    for (int k = 0; k < D; k += 4)
    {
        float4 v = *(const float4*) (st_sm + i * SLD + k);
        s[k] = v.x; s[k + 1] = v.y; s[k + 2] = v.z; s[k + 3] = v.w;
    }
    const float alog = A_log[j], dtb = dt_bias[j], nw = norm_w[i];
    if (P > 0)
    {
        const float* py = pick(sg.PY, g);
        const float* pab = pick(sg.PAB, g);
        for (int t = 0; t < P; ++t) commit_row(s, py + (int64_t) t * C, pab + t * 2 * NV, j, kh, i, alog, dtb, qs, ks, red);
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < D; k += 4) *(float4*) (st_sm + i * SLD + k) = make_float4(s[k], s[k + 1], s[k + 2], s[k + 3]);
        __syncthreads();
        #pragma unroll 8
        for (int q = i; q < D * D / 4; q += 128) *(float4*) (S + 4 * q) = *(const float4*) (st_sm + (q >> 5) * SLD + (q & 31) * 4);
    }
    for (int t = 0; t < T; ++t)
    {
        const float* yt = y + (int64_t) t * C;
        float q = yt[kh * D + i], k = yt[2048 + kh * D + i], v = yt[4096 + j * D + i];
        float qn = block_sum128(q * q, red);
        float kn = block_sum128(k * k, red);
        __syncthreads();
        qs[i] = q * rsqrtf(qn + 1e-6f) * 0.08838834764831845f;
        ks[i] = k * rsqrtf(kn + 1e-6f);
        __syncthreads();
        float gg = -__expf(alog) * softplus(ab[t * ldab + j] + dtb);
        float beta = 1.0f / (1.0f + __expf(-ab[t * ldab + NV + j]));
        float decay = __expf(gg);
        float kv = 0.0f;
        #pragma unroll
        for (int kk = 0; kk < D; ++kk) { s[kk] *= decay; kv += s[kk] * ks[kk]; }
        float vp = beta * (v - kv);
        float o = 0.0f;
        #pragma unroll
        for (int kk = 0; kk < D; ++kk) { s[kk] += vp * ks[kk]; o += s[kk] * qs[kk]; }
        if (out)
        {
            float ms = block_sum128(o * o, red) * (1.0f / D);
            float zz = z[t * ldz + j * D + i];
            out[(int64_t) t * (NV * D) + j * D + i] = o * rsqrtf(ms + 1e-6f) * nw / (1.0f + __expf(-zz));
        }
    }
    if (write_state)
    {
        #pragma unroll
        for (int k = 0; k < D; k += 4) *(float4*) (st_sm + i * SLD + k) = make_float4(s[k], s[k + 1], s[k + 2], s[k + 3]);
        __syncthreads();
        #pragma unroll 8
        for (int q = i; q < D * D / 4; q += 128) *(float4*) (S + 4 * q) = *(const float4*) (st_sm + (q >> 5) * SLD + (q & 31) * 4);
    }
}

// ---- row-parallel recurrence for prefill chunks (> 16 rows a segment) ----
// Rows of S never interact: row i only needs the shared k_t, q_t, decay and beta of its head. So:
//   prep_kernel   grid (R, 16 k heads) x 128: normalized q (* 128^-0.5), k; decay = exp(g), beta for the 2 v heads
//   rows4_kernel  grid (32 v heads, 16 row groups, segments) x 32: LPR = 4 lanes per S row, tokens in order, raw o
//   onorm_kernel  grid (R, 32) x 128: out = RMSNorm_128(o) * w * sigmoid(z)
// Same per-row operations as recur_kernel, but the row dot products are summed per lane part and then across the
// 4 lanes, so the results differ from recur_kernel at rounding level.
template <typename AbT>
__global__ __launch_bounds__(128) void prep_kernel(const float* __restrict__ y, const AbT* __restrict__ ab, int64_t ldab,
                                                   const float* __restrict__ A_log, const float* __restrict__ dt_bias,
                                                   float* __restrict__ qk, float* __restrict__ db)
{
    __shared__ float red[4];
    const int t = blockIdx.x, kh = blockIdx.y, i = threadIdx.x;
    const float* yt = y + (int64_t) t * C;
    float q = yt[kh * D + i], k = yt[2048 + kh * D + i];
    float qn = block_sum128(q * q, red);
    float kn = block_sum128(k * k, red);
    qk[((int64_t) t * NK + kh) * 2 * D + i] = q * rsqrtf(qn + 1e-6f) * 0.08838834764831845f;
    qk[((int64_t) t * NK + kh) * 2 * D + D + i] = k * rsqrtf(kn + 1e-6f);
    if (i < 2)
    {
        int j = kh * 2 + i;
        float g = -__expf(A_log[j]) * softplus(to_f32(ab[(int64_t) t * ldab + j]) + dt_bias[j]);
        db[((int64_t) t * NV + j) * 2] = __expf(g);
        db[((int64_t) t * NV + j) * 2 + 1] = 1.0f / (1.0f + __expf(-to_f32(ab[(int64_t) t * ldab + NV + j])));
    }
}

// LPR lanes share one S row, lane part p holding its CPL = 32 columns p, p + 4, ... (interleaved); q / k are regrouped
// per part in shared memory at stride PS = CPL + 4, so the parts' 16-byte reads land in different banks. Token t + 1's
// inputs are loaded while token t computes.
constexpr int LPR = 4, CPL = D / LPR;
__global__ __launch_bounds__(32) void rows4_kernel(const float* __restrict__ y, const float* __restrict__ qk, const float* __restrict__ db,
                                                   const Segs sg, const int* __restrict__ nd, float* __restrict__ out, int write_state)
{
    constexpr int PS = CPL + 4;
    __shared__ __align__(16) float sq[LPR * PS], sk[LPR * PS];
    const int j = blockIdx.x, kh = j >> 1, g = blockIdx.z, lane = threadIdx.x;
    const int i = blockIdx.y * (32 / LPR) + lane / LPR, part = lane % LPR;
    const int T = seg_rows(sg, nd, g);
    if (T <= 0) return;
    const int64_t r0 = pick(sg.r0, g);
    float* Sj = pick(sg.S, g) + ((int64_t) j * D + i) * D + part;
    float s[CPL];
    #pragma unroll
    for (int k = 0; k < CPL; ++k) s[k] = Sj[k * LPR];
    auto fetch = [&](int t, float4& q4, float4& k4, float2& d2, float& v)
    {
        const int64_t row = r0 + t;
        const float* src = qk + (row * NK + kh) * 2 * D;
        q4 = *(const float4*) (src + lane * 4);
        k4 = *(const float4*) (src + D + lane * 4);
        d2 = *(const float2*) (db + (row * NV + j) * 2);
        v = y[row * C + 4096 + j * D + i];
    };
    float4 nq, nk;
    float2 nd2;
    float nv;
    fetch(0, nq, nk, nd2, nv);
    for (int t = 0; t < T; ++t)
    {
        const int64_t row = r0 + t;
        __syncwarp();
        {
            const float qv[4] = {nq.x, nq.y, nq.z, nq.w}, kv4[4] = {nk.x, nk.y, nk.z, nk.w};
            #pragma unroll
            for (int u = 0; u < 4; ++u) { sq[u * PS + lane] = qv[u]; sk[u * PS + lane] = kv4[u]; }
        }
        __syncwarp();
        const float decay = nd2.x, beta = nd2.y, v = nv;
        if (t + 1 < T) fetch(t + 1, nq, nk, nd2, nv);
        const float* skp = sk + part * PS;
        const float* sqp = sq + part * PS;
        float kv = 0.0f;
        #pragma unroll
        for (int kk = 0; kk < CPL; kk += 4)
        {
            const float4 k4 = *(const float4*) (skp + kk);
            const float ka[4] = {k4.x, k4.y, k4.z, k4.w};
            #pragma unroll
            for (int u = 0; u < 4; ++u) { s[kk + u] *= decay; kv += s[kk + u] * ka[u]; }
        }
        #pragma unroll
        for (int m = 1; m < LPR; m <<= 1) kv += __shfl_xor_sync(0xffffffffu, kv, m);
        float vp = beta * (v - kv);
        float o = 0.0f;
        #pragma unroll
        for (int kk = 0; kk < CPL; kk += 4)
        {
            const float4 k4 = *(const float4*) (skp + kk), q4 = *(const float4*) (sqp + kk);
            const float ka[4] = {k4.x, k4.y, k4.z, k4.w}, qa[4] = {q4.x, q4.y, q4.z, q4.w};
            #pragma unroll
            for (int u = 0; u < 4; ++u) { s[kk + u] += vp * ka[u]; o += s[kk + u] * qa[u]; }
        }
        #pragma unroll
        for (int m = 1; m < LPR; m <<= 1) o += __shfl_xor_sync(0xffffffffu, o, m);
        if (out && part == 0) out[row * (NV * D) + j * D + i] = o;
    }
    if (write_state)
        #pragma unroll
        for (int k = 0; k < CPL; ++k) Sj[k * LPR] = s[k];
}

template <typename ZT, typename OutT>
__global__ __launch_bounds__(128) void onorm_kernel(const float* in_o, OutT* out, const ZT* __restrict__ z, int64_t ldz,
                                                    const float* __restrict__ norm_w)
{
    __shared__ float red[4];
    const int t = blockIdx.x, j = blockIdx.y, i = threadIdx.x;
    const int64_t off = (int64_t) t * (NV * D) + j * D;
    float ov = in_o[off + i];
    float ms = block_sum128(ov * ov, red) * (1.0f / D);
    float zz = to_f32(z[(int64_t) t * ldz + j * D + i]);
    float res = ov * rsqrtf(ms + 1e-6f) * norm_w[i] / (1.0f + __expf(-zz));
    if constexpr (sizeof(OutT) == 2) out[off + i] = __float2bfloat16_rn(res);
    else out[off + i] = res;
}

// Fused commit (QWEN4_GDN_FUSED_COMMIT): copy the first nd[g] rows of segment g's recurrence inputs (y [.., C] from
// row r0, ab [.., 64] at row stride ldab) to its pending buffers and set its pending row count. grid (rows, segments)
// x 256.
struct PendPtrs { float* py[MAXSEG]; float* pab[MAXSEG]; int* pn[MAXSEG]; };
__global__ void pend_copy_kernel(const float* __restrict__ y, const float* __restrict__ ab, int64_t ldab, const Segs sg,
                                 const int* __restrict__ nd, const PendPtrs pp)
{
    const int t = blockIdx.x, g = blockIdx.y;
    const int n = seg_rows(sg, nd, g);
    if (t == 0 && threadIdx.x == 0) *pp.pn[g] = n;
    if (t >= n) return;
    const int64_t r = pick(sg.r0, g) + t;
    const float4* src = (const float4*) (y + r * C);
    float4* dst = (float4*) (pp.py[g] + (int64_t) t * C);
    for (int c = threadIdx.x; c < C / 4; c += blockDim.x) dst[c] = src[c];
    if (threadIdx.x < 2 * NV) pp.pab[g][t * 2 * NV + threadIdx.x] = ab[r * ldab + threadIdx.x];
}

}  // namespace q4gdn

// Pending pointers for the next recurrence launch (qwen4_gdn_recur_segs_p), consumed by segs4.
static struct { int n; const void* py[q4gdn::MAXSEG]; const void* pab[q4gdn::MAXSEG]; const int* pn[q4gdn::MAXSEG]; } g4_pend = {};
static int segs4(q4gdn::Segs& sg, int n, const int* r0, const int* T, void* const* S)
{
    if (n < 1 || n > q4gdn::MAXSEG) return -1;
    sg = q4gdn::Segs{}; sg.n = n;
    for (int g = 0; g < n; ++g) { sg.r0[g] = r0[g]; sg.T[g] = T[g]; sg.S[g] = (float*) S[g]; }
    if (g4_pend.n)
    {
        if (g4_pend.n != n) { g4_pend.n = 0; return -1; }
        for (int g = 0; g < n; ++g) { sg.PY[g] = (const float*) g4_pend.py[g]; sg.PAB[g] = (const float*) g4_pend.pab[g]; sg.PN[g] = g4_pend.pn[g]; }
        g4_pend.n = 0;
    }
    return 0;
}

extern "C" {

size_t qwen4_gdn_ws_bytes(int R) { return (size_t) R * (q4gdn::NK * 2 * q4gdn::D + q4gdn::NV * 2) * 4 + 256; }
size_t qwen4_gdn_ws_bytes_bf16(int R) { return (size_t) R * (q4gdn::NK * 2 * q4gdn::D + q4gdn::NV * 2 + q4gdn::NV * q4gdn::D) * 4 + 256; }

int qwen4_gdn_conv_segs(const void* x, int64_t ldx, int nseg, const int* r0, const int* T, void* const* state, const void* w, void* y, cudaStream_t st)
{
    q4gdn::Segs sg;
    if (segs4(sg, nseg, r0, T, state)) return -1;
    int tmax = 0;
    for (int g = 0; g < nseg; ++g) tmax = T[g] > tmax ? T[g] : tmax;
    q4gdn::conv_kernel<float><<<dim3(q4gdn::C / 256, nseg, (tmax + q4gdn::CONV_RT - 1) / q4gdn::CONV_RT), 256, 0, st>>>(
        (const float*) x, ldx, sg, (const __nv_bfloat16*) w, (float*) y);
    return (int) cudaGetLastError();
}

int qwen4_gdn_conv_segs_bf16(const void* x, int64_t ldx, int nseg, const int* r0, const int* T, void* const* state, const void* w, void* y, cudaStream_t st)
{
    q4gdn::Segs sg;
    if (segs4(sg, nseg, r0, T, state)) return -1;
    int tmax = 0;
    for (int g = 0; g < nseg; ++g) tmax = T[g] > tmax ? T[g] : tmax;
    q4gdn::conv_kernel<__nv_bfloat16><<<dim3(q4gdn::C / 256, nseg, (tmax + q4gdn::CONV_RT - 1) / q4gdn::CONV_RT), 256, 0, st>>>(
        (const __nv_bfloat16*) x, ldx, sg, (const __nv_bfloat16*) w, (float*) y);
    return (int) cudaGetLastError();
}

int qwen4_gdn_conv_commit_segs(const void* x, int64_t ldx, int nseg, const int* r0, const int* T, void* const* state, const int* nd, cudaStream_t st)
{
    q4gdn::Segs sg;
    if (segs4(sg, nseg, r0, T, state)) return -1;
    q4gdn::conv_commit_kernel<float><<<dim3(q4gdn::C / 256, nseg), 256, 0, st>>>((const float*) x, ldx, sg, nd);
    return (int) cudaGetLastError();
}

int qwen4_gdn_conv_commit_segs_bf16(const void* x, int64_t ldx, int nseg, const int* r0, const int* T, void* const* state, const int* nd, cudaStream_t st)
{
    q4gdn::Segs sg;
    if (segs4(sg, nseg, r0, T, state)) return -1;
    q4gdn::conv_commit_kernel<__nv_bfloat16><<<dim3(q4gdn::C / 256, nseg), 256, 0, st>>>((const __nv_bfloat16*) x, ldx, sg, nd);
    return (int) cudaGetLastError();
}

int qwen4_gdn_pend_copy(const void* y, const void* ab, int64_t ldab, int nseg, const int* r0, const int* T, const int* nd,
                        void* const* py, void* const* pab, int* const* pn, int rows, cudaStream_t st)
{
    q4gdn::Segs sg;
    void* dummy[q4gdn::MAXSEG] = {};
    if (segs4(sg, nseg, r0, T, dummy)) return -1;
    q4gdn::PendPtrs pp{};
    for (int g = 0; g < nseg; ++g) { pp.py[g] = (float*) py[g]; pp.pab[g] = (float*) pab[g]; pp.pn[g] = pn[g]; }
    q4gdn::pend_copy_kernel<<<dim3(rows, nseg), 256, 0, st>>>((const float*) y, (const float*) ab, ldab, sg, nd, pp);
    return (int) cudaGetLastError();
}

int qwen4_gdn_recur_segs(const void* y, const void* ab, int64_t ldab, const void* z, int64_t ldz, const void* A_log,
                         const void* dt_bias, const void* norm_w, int nseg, const int* r0, const int* T, void* const* S, const int* nd,
                         void* out, int write_state, void* ws, cudaStream_t st)
{
    q4gdn::Segs sg;
    if (segs4(sg, nseg, r0, T, S)) return -1;
    int tmax = 0;
    for (int g = 0; g < nseg; ++g) tmax = T[g] > tmax ? T[g] : tmax;
    if (tmax <= 16)
    {
        // decode / verify chains: the row-parallel kernels' extra launches cost more than they save. recur2_kernel
        // (staged state, one shared-memory-bound block per SM) for small work, recur_kernel for many segments x long
        // chains; the 16 / 44 thresholds come from qwen_gdn.cu (measured with 48 v heads) and were not re-tuned here.
        const int work = nseg * tmax;
        if (work > (write_state ? 44 : 16))
            q4gdn::recur_kernel<<<dim3(q4gdn::NV, nseg), 128, 0, st>>>((const float*) y, (const float*) ab, ldab, (const float*) z, ldz,
                (const float*) A_log, (const float*) dt_bias, (const float*) norm_w, sg, nd, (float*) out, write_state);
        else
        {
            constexpr int sm = q4gdn::D * q4gdn::SLD * 4;
            static bool attr = false;
            if (!attr) { cudaFuncSetAttribute(q4gdn::recur2_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, sm); attr = true; }
            q4gdn::recur2_kernel<<<dim3(q4gdn::NV, nseg), 128, sm, st>>>((const float*) y, (const float*) ab, ldab, (const float*) z, ldz,
                (const float*) A_log, (const float*) dt_bias, (const float*) norm_w, sg, nd, (float*) out, write_state);
        }
        return (int) cudaGetLastError();
    }
    int R = 0;
    for (int g = 0; g < nseg; ++g) R = r0[g] + T[g] > R ? r0[g] + T[g] : R;
    float* qk = (float*) ws;
    float* db = qk + (size_t) R * q4gdn::NK * 2 * q4gdn::D;
    q4gdn::prep_kernel<float><<<dim3(R, q4gdn::NK), 128, 0, st>>>((const float*) y, (const float*) ab, ldab,
        (const float*) A_log, (const float*) dt_bias, qk, db);
    q4gdn::rows4_kernel<<<dim3(q4gdn::NV, q4gdn::D * q4gdn::LPR / 32, nseg), 32, 0, st>>>((const float*) y, qk, db, sg, nd, (float*) out, write_state);
    if (out)
        q4gdn::onorm_kernel<float, float><<<dim3(R, q4gdn::NV), 128, 0, st>>>((const float*) out, (float*) out, (const float*) z, ldz, (const float*) norm_w);
    return (int) cudaGetLastError();
}

int qwen4_gdn_recur_segs_bf16(const void* y, const void* ab_bf16, int64_t ldab, const void* z_bf16, int64_t ldz, const void* A_log,
                              const void* dt_bias, const void* norm_w, int nseg, const int* r0, const int* T, void* const* S, const int* nd,
                              void* out_bf16, int write_state, void* ws, cudaStream_t st)
{
    q4gdn::Segs sg;
    if (segs4(sg, nseg, r0, T, S)) return -1;
    int R = 0;
    for (int g = 0; g < nseg; ++g) R = r0[g] + T[g] > R ? r0[g] + T[g] : R;
    float* qk = (float*) ws;
    float* db = qk + (size_t) R * q4gdn::NK * 2 * q4gdn::D;
    float* otmp = out_bf16 ? (db + (size_t) R * q4gdn::NV * 2) : nullptr;
    q4gdn::prep_kernel<__nv_bfloat16><<<dim3(R, q4gdn::NK), 128, 0, st>>>((const float*) y, (const __nv_bfloat16*) ab_bf16, ldab,
        (const float*) A_log, (const float*) dt_bias, qk, db);
    q4gdn::rows4_kernel<<<dim3(q4gdn::NV, q4gdn::D * q4gdn::LPR / 32, nseg), 32, 0, st>>>((const float*) y, qk, db, sg, nd, otmp, write_state);
    if (out_bf16)
        q4gdn::onorm_kernel<__nv_bfloat16, __nv_bfloat16><<<dim3(R, q4gdn::NV), 128, 0, st>>>(
            otmp, (__nv_bfloat16*) out_bf16, (const __nv_bfloat16*) z_bf16, ldz, (const float*) norm_w);
    return (int) cudaGetLastError();
}

int qwen4_gdn_recur_segs_p(const void* y, const void* ab, int64_t ldab, const void* z, int64_t ldz, const void* A_log,
                           const void* dt_bias, const void* norm_w, int nseg, const int* r0, const int* T, void* const* S, const int* nd,
                           void* out, int write_state, void* ws, const void* const* py, const void* const* pab, const int* const* pn, cudaStream_t st)
{
    if (nseg < 1 || nseg > q4gdn::MAXSEG) return -1;
    g4_pend.n = nseg;
    for (int g = 0; g < nseg; ++g) { g4_pend.py[g] = py[g]; g4_pend.pab[g] = pab[g]; g4_pend.pn[g] = pn[g]; }
    const int r = qwen4_gdn_recur_segs(y, ab, ldab, z, ldz, A_log, dt_bias, norm_w, nseg, r0, T, S, nd, out, write_state, ws, st);
    g4_pend.n = 0;
    return r;
}

}
