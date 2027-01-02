#pragma once
// Single Qwen4-35B-A3B kernel layout. Checkpoint dimensions are validated
// against this layout in src/qwen/cfg.rs before touching any device state.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

namespace qdims {

struct Q4    // Qwen4-35B-A3B
{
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

}  // namespace qdims

// Instantiate each launch wrapper once. There is no mutable per-process selector.
template <class F> inline auto qwen_dispatch(F&& f)
{
    return f(qdims::Q4{});
}
