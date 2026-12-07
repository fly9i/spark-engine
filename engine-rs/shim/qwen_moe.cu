// Qwen MoE: softmax top-k routing (Qwen3.8: top-10 of 512 experts, Qwen4: top-8 of 256; template on the model's dims,
// qwen_dims.cuh) and the shared expert's small kernels. The routed experts: EXL3 experts are the shared EXL3 MoE
// (moe_exl3.cuh; Qwen3.8: config moex::QwenMoe; Qwen4's X6 6-bit experts (M12): moex::Qwen4Moe); Qwen4's official FP8
// (128 x 128 block-scaled) experts are another backend (fp8_b128.cu, src/qwen/model.rs Experts::Fp8B128).
#include "moe_exl3.cuh"
#include "qwen_dims.cuh"

static_assert(moex::QwenMoe::E == qdims::Q38::MOE_E && moex::QwenMoe::TOPK == qdims::Q38::MOE_TOPK && moex::QwenMoe::H == qdims::Q38::D,
              "moex::QwenMoe is Qwen3.8's routed-expert config");
static_assert(moex::Qwen4Moe::E == qdims::Q4::MOE_E && moex::Qwen4Moe::TOPK == qdims::Q4::MOE_TOPK && moex::Qwen4Moe::H == qdims::Q4::D,
              "moex::Qwen4Moe is Qwen4's routed-expert config");

namespace qmoe {

// one block of E threads per row: softmax over logits, top-k by repeated argmax (ties -> lower index)
template <class M>
__global__ __launch_bounds__(M::MOE_E) void route_kernel(const float* __restrict__ logits, int* __restrict__ idx,
                                                         float* __restrict__ w, int64_t ld = M::MOE_E)
{
    constexpr int E = M::MOE_E, TOPK = M::MOE_TOPK, NW = E / 32;   // NW warps (16 for Qwen3.8)
    static_assert(E % 32 == 0 && E <= 1024);
    __shared__ float sv[E];
    __shared__ float red_v[NW];
    __shared__ int red_i[NW];
    __shared__ float top_v[TOPK];
    int r = blockIdx.x, e = threadIdx.x, lane = e & 31, wp = e >> 5;
    float x = logits[(int64_t) r * ld + e];
    // softmax
    float m = x;
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane == 0) red_v[wp] = m;
    __syncthreads();
    m = red_v[0];
    for (int i = 1; i < NW; ++i) m = fmaxf(m, red_v[i]);
    __syncthreads();
    float p = expf(x - m), s = p;
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if (lane == 0) red_v[wp] = s;
    __syncthreads();
    s = 0.f;
    for (int i = 0; i < NW; ++i) s += red_v[i];
    p = p / s;
    sv[e] = p;
    __syncthreads();
    for (int k = 0; k < TOPK; ++k)
    {
        float v = sv[e];
        int bi = e;
        for (int o = 16; o > 0; o >>= 1)
        {
            float ov = __shfl_xor_sync(0xffffffffu, v, o);
            int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > v || (ov == v && oi < bi)) { v = ov; bi = oi; }
        }
        if (lane == 0) { red_v[wp] = v; red_i[wp] = bi; }
        __syncthreads();
        if (e == 0)
        {
            float bv = red_v[0];
            int bb = red_i[0];
            for (int i = 1; i < NW; ++i)
                if (red_v[i] > bv || (red_v[i] == bv && red_i[i] < bb)) { bv = red_v[i]; bb = red_i[i]; }
            idx[r * TOPK + k] = bb;
            top_v[k] = bv;
            sv[bb] = -1.0f;
        }
        __syncthreads();
    }
    if (e == 0)
    {
        float t = 0.f;
        for (int k = 0; k < TOPK; ++k) t += top_v[k];
        for (int k = 0; k < TOPK; ++k) w[r * TOPK + k] = top_v[k] / t;
    }
}

// shared expert (decode): h = silu(g) * u, then out = sigmoid(gl[r][col]) * d (the torch ops' expressions)
__global__ void silu_mul_kernel(const float* __restrict__ g, const float* __restrict__ u, float* __restrict__ h, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float x = g[i];
    const float sl = x / (1.0f + expf(-x));
    h[i] = sl * u[i];
}
// shared expert silu_mul writing directly as T BF16 planes [T, n] (bitwise silu_mul_kernel + spark_bf16_split)
template <int T>
__global__ void silu_mul_planes_kernel(const float* __restrict__ g, const float* __restrict__ u, __nv_bfloat16* __restrict__ planes, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float x = g[i];
    float rem = (x / (1.0f + expf(-x))) * u[i];
    const int64_t plane = (int64_t) n;
    #pragma unroll
    for (int tt = 0; tt < T; ++tt)
    {
        const __nv_bfloat16 h = __float2bfloat16_rn(rem);
        planes[tt * plane + i] = h;
        rem = rem - __bfloat162float(h);
    }
}
__global__ void gate_scale_kernel(const float* __restrict__ gl, int64_t ldg, int col, const float* __restrict__ d, float* __restrict__ out, int R, int N)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= R * N) return;
    const float a = gl[(int64_t) (i / N) * ldg + col];
    const float sg = 1.0f / (1.0f + expf(-a));
    out[i] = sg * d[i];
}

}  // namespace qmoe

extern "C" {

// logits [R, E] fp32 -> idx [R, TOPK] int, w [R, TOPK] fp32 (renormalized)
int qwen_moe_route(const void* logits, int R, void* idx, void* w, cudaStream_t st)
{
    return qwen_dispatch([&](auto m) {
        using M = decltype(m);
        qmoe::route_kernel<M><<<R, M::MOE_E, 0, st>>>((const float*) logits, (int*) idx, (float*) w);
        return (int) cudaGetLastError();
    });
}
// logits with row stride ld (the router GEMM output, no copy)
int qwen_moe_route_ld(const void* logits, int64_t ld, int R, void* idx, void* w, cudaStream_t st)
{
    return qwen_dispatch([&](auto m) {
        using M = decltype(m);
        qmoe::route_kernel<M><<<R, M::MOE_E, 0, st>>>((const float*) logits, (int*) idx, (float*) w, ld);
        return (int) cudaGetLastError();
    });
}
int qwen_moe_silu_mul(const void* g, const void* u, void* h, int n, cudaStream_t st)
{
    qmoe::silu_mul_kernel<<<(n + 255) / 256, 256, 0, st>>>((const float*) g, (const float*) u, (float*) h, n);
    return (int) cudaGetLastError();
}
int qwen_moe_silu_mul_planes(const void* g, const void* u, void* planes, int n, int terms, cudaStream_t st)
{
    if (terms < 1 || terms > 2) return (int) cudaErrorInvalidValue;
    if (terms == 1) qmoe::silu_mul_planes_kernel<1><<<(n + 255) / 256, 256, 0, st>>>((const float*) g, (const float*) u, (__nv_bfloat16*) planes, n);
    else qmoe::silu_mul_planes_kernel<2><<<(n + 255) / 256, 256, 0, st>>>((const float*) g, (const float*) u, (__nv_bfloat16*) planes, n);
    return (int) cudaGetLastError();
}
int qwen_moe_gate_scale(const void* gl, int64_t ldg, int col, const void* d, void* out, int R, int N, cudaStream_t st)
{
    qmoe::gate_scale_kernel<<<(R * N + 255) / 256, 256, 0, st>>>((const float*) gl, ldg, col, (const float*) d, (float*) out, R, N);
    return (int) cudaGetLastError();
}
// EXL3 routed experts: Qwen3.8 (moex::QwenMoe) or Qwen4 (moex::Qwen4Moe, M12)
size_t qwen_moe_ws_bytes(int R, int S)
{
    if (qdims::g_variant == qdims::Q38::VARIANT) return moex::ws_bytes<moex::QwenMoe>(R, S);
    if (qdims::g_variant == qdims::Q4::VARIANT) return moex::ws_bytes<moex::Qwen4Moe>(R, S);
    return 0;
}
int qwen_moe_experts(const void* x, int64_t ldx, int R, const void* idx, const void* w, const void* tab,
                     const void* add, void* out, void* ws, int S, int kmask, cudaStream_t st)
{
    if (qdims::g_variant == qdims::Q38::VARIANT) return moex::experts<moex::QwenMoe>(x, ldx, R, idx, w, tab, add, out, ws, S, st, nullptr, kmask);
    if (qdims::g_variant == qdims::Q4::VARIANT) return moex::experts<moex::Qwen4Moe>(x, ldx, R, idx, w, tab, add, out, ws, S, st, nullptr, kmask);
    return -2;
}
// M12 (Qwen4): qwen_moe_experts with the shared expert's gate folded into the combine: out = routed sum + sigmoid(gl[r, gcol]) *
// dd[r] (gl row stride ldg, dd row stride ldd); bitwise qwen_moe_experts with add = qwen_moe_gate_scale(gl, ldg, gcol, dd).
int qwen_moe_experts_gate(const void* x, int64_t ldx, int R, const void* idx, const void* w, const void* tab, const void* gl, int64_t ldg,
                          int gcol, const void* dd, int64_t ldd, void* out, void* ws, int S, int kmask, cudaStream_t st)
{
    if (qdims::g_variant != qdims::Q4::VARIANT) return -2;
    const moex::GateFold gf{(const float*) gl, ldg, gcol, (const float*) dd, ldd};
    return moex::experts<moex::Qwen4Moe>(x, ldx, R, idx, w, tab, nullptr, out, ws, S, st, nullptr, kmask, &gf);
}

}
