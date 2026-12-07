#pragma once
// Model dimensions of the Qwen kernels (shim/qwen_*.cu). Qwen3.8-Flash-Next (qwen4_exp) and Qwen4-35B-A3B (qwen4_moe) are
// one architecture at two sizes, so every kernel whose work depends on a
// model size takes one of these structs as a template parameter: the sizes stay compile-time constants (loop bounds,
// register arrays, shared memory, launch bounds, divisions), and the Q38 instantiation is the code from before the
// parameterization (its SASS was compared against the old objects, see bench/qwen/README.md 2026-12-04).
// The extern "C" wrappers pick the instantiation of the loaded model through qwen_dispatch: the model variant is set once
// at load (qwen_set_variant, from src/qwen/cfg.rs) and is process-wide (one model per engine process).
// Sizes both models share (and the kernels keep as plain constants): 4 HC streams, GDN 16 q/k heads of 128 with a
// 4-tap conv, QSA 2 kv heads of 256 (rotary 64), indexer 4 x 128 + 1 key, budget 2048 / ratio 4, PLE 16 heads, window 9.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

namespace qdims {

struct Q38   // Qwen3.8-Flash-Next
{
    static constexpr int VARIANT = 0;
    static constexpr int D = 2560;                          // hidden size (one HC stream)
    static constexpr int HC_RK = 320;                       // HC mix low rank
    static constexpr int GDN_NV = 48;                       // GDN value heads (q/k heads: 16)
    static constexpr int QSA_HQ = 24;                       // QSA q heads (kv heads: 2)
    static constexpr int MOE_E = 512, MOE_TOPK = 10;        // routed experts, experts per token
    static constexpr int PLE_RD = 160;                      // PLE n-gram head width (16 heads)
    static constexpr double NATIVE_CTX = 262144.0;          // max_position_embeddings (the YaRN table's original length)
    static constexpr float INV_SQRT_D = 0.019764235376052372f;   // 1 / sqrt(D), as the literal the PLE gate always used
    using PleConv = half;                                   // PLE conv1d weight as the checkpoint stores it (EXL3 repo: F16)
};

struct Q4    // Qwen4-35B-A3B
{
    static constexpr int VARIANT = 1;
    static constexpr int D = 2048;
    static constexpr int HC_RK = 256;
    static constexpr int GDN_NV = 32;
    static constexpr int QSA_HQ = 16;
    static constexpr int MOE_E = 256, MOE_TOPK = 8;
    static constexpr int PLE_RD = 128;
    static constexpr double NATIVE_CTX = 1048576.0;
    static constexpr float INV_SQRT_D = 0.022097086912079608f;   // 1 / sqrt(2048)
    using PleConv = __nv_bfloat16;                          // official repos: BF16 (read as is, no F16 copy)
};

// The loaded model's variant (Q38 by default, so callers that never set it, like the Python kernel tests, keep Qwen3.8).
inline int g_variant = 0;

}  // namespace qdims

// f(Q38{}) or f(Q4{}) for the loaded model (f: a generic lambda; its body is instantiated once per model); -2 / 0 when the
// variant has no instantiation.
template <class F> inline auto qwen_dispatch(F&& f) -> decltype(f(qdims::Q38{}))
{
    switch (qdims::g_variant)
    {
    case qdims::Q38::VARIANT: return f(qdims::Q38{});
    case qdims::Q4::VARIANT: return f(qdims::Q4{});
    default: return (decltype(f(qdims::Q38{}))) -2;
    }
}
