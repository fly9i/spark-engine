// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Pure-CUDA tensor ops & cuBLAS GEMM backend for src/rtorch (zero libtorch dependency).

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cublas_v2.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <vector>

extern "C" void* rs_current_stream();
extern "C" void* rs_cublas_handle();
extern "C" int rs_tf32_enabled();

static inline cudaStream_t st() { return (cudaStream_t)rs_current_stream(); }

enum RKind : int {
    K_U8 = 0, K_I8 = 1, K_I16 = 2, K_I32 = 3, K_I64 = 4,
    K_F16 = 5, K_F32 = 6, K_F64 = 7, K_BOOL = 8, K_BF16 = 9, K_F8E4M3 = 10
};

struct Shape8 {
    int64_t dims[8];
    int64_t strides[8];
    int ndim;
};

__device__ __forceinline__ double load_as_f64(const void* p, int64_t idx, int kind) {
    switch (kind) {
        case K_U8:   return (double)reinterpret_cast<const uint8_t*>(p)[idx];
        case K_I8:   return (double)reinterpret_cast<const int8_t*>(p)[idx];
        case K_I16:  return (double)reinterpret_cast<const int16_t*>(p)[idx];
        case K_I32:  return (double)reinterpret_cast<const int32_t*>(p)[idx];
        case K_I64:  return (double)reinterpret_cast<const int64_t*>(p)[idx];
        case K_F16:  return (double)__half2float(reinterpret_cast<const __half*>(p)[idx]);
        case K_F32:  return (double)reinterpret_cast<const float*>(p)[idx];
        case K_F64:  return reinterpret_cast<const double*>(p)[idx];
        case K_BOOL: return reinterpret_cast<const uint8_t*>(p)[idx] ? 1.0 : 0.0;
        case K_BF16: return (double)__bfloat162float(reinterpret_cast<const __nv_bfloat16*>(p)[idx]);
        case K_F8E4M3: return (double)(float)reinterpret_cast<const __nv_fp8_e4m3*>(p)[idx];
        default:     return 0.0;
    }
}

__device__ __forceinline__ float load_as_f32(const void* p, int64_t idx, int kind) {
    switch (kind) {
        case K_U8:   return (float)reinterpret_cast<const uint8_t*>(p)[idx];
        case K_I8:   return (float)reinterpret_cast<const int8_t*>(p)[idx];
        case K_I16:  return (float)reinterpret_cast<const int16_t*>(p)[idx];
        case K_I32:  return (float)reinterpret_cast<const int32_t*>(p)[idx];
        case K_I64:  return (float)reinterpret_cast<const int64_t*>(p)[idx];
        case K_F16:  return __half2float(reinterpret_cast<const __half*>(p)[idx]);
        case K_F32:  return reinterpret_cast<const float*>(p)[idx];
        case K_F64:  return (float)reinterpret_cast<const double*>(p)[idx];
        case K_BOOL: return reinterpret_cast<const uint8_t*>(p)[idx] ? 1.0f : 0.0f;
        case K_BF16: return __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(p)[idx]);
        case K_F8E4M3: return (float)reinterpret_cast<const __nv_fp8_e4m3*>(p)[idx];
        default:     return 0.0f;
    }
}

__device__ __forceinline__ void store_from_f32(void* p, int64_t idx, int kind, float v) {
    switch (kind) {
        case K_U8:   reinterpret_cast<uint8_t*>(p)[idx] = (uint8_t)v; break;
        case K_I8:   reinterpret_cast<int8_t*>(p)[idx] = (int8_t)v; break;
        case K_I16:  reinterpret_cast<int16_t*>(p)[idx] = (int16_t)v; break;
        case K_I32:  reinterpret_cast<int32_t*>(p)[idx] = (int32_t)v; break;
        case K_I64:  reinterpret_cast<int64_t*>(p)[idx] = (int64_t)v; break;
        case K_F16:  reinterpret_cast<__half*>(p)[idx] = __float2half_rn(v); break;
        case K_F32:  reinterpret_cast<float*>(p)[idx] = v; break;
        case K_F64:  reinterpret_cast<double*>(p)[idx] = (double)v; break;
        case K_BOOL: reinterpret_cast<uint8_t*>(p)[idx] = (v != 0.0f) ? 1 : 0; break;
        case K_BF16: reinterpret_cast<__nv_bfloat16*>(p)[idx] = __float2bfloat16_rn(v); break;
        case K_F8E4M3: reinterpret_cast<__nv_fp8_e4m3*>(p)[idx] = __nv_fp8_e4m3(v); break;
    }
}

__device__ __forceinline__ int64_t load_as_i64(const void* p, int64_t idx, int kind) {
    switch (kind) {
        case K_U8:   return (int64_t)reinterpret_cast<const uint8_t*>(p)[idx];
        case K_I8:   return (int64_t)reinterpret_cast<const int8_t*>(p)[idx];
        case K_I16:  return (int64_t)reinterpret_cast<const int16_t*>(p)[idx];
        case K_I32:  return (int64_t)reinterpret_cast<const int32_t*>(p)[idx];
        case K_I64:  return reinterpret_cast<const int64_t*>(p)[idx];
        case K_BOOL: return reinterpret_cast<const uint8_t*>(p)[idx] ? 1 : 0;
        default:     return (int64_t)load_as_f64(p, idx, kind);
    }
}

__device__ __forceinline__ void store_from_f64(void* p, int64_t idx, int kind, double v) {
    switch (kind) {
        case K_U8:   reinterpret_cast<uint8_t*>(p)[idx] = (uint8_t)v; break;
        case K_I8:   reinterpret_cast<int8_t*>(p)[idx] = (int8_t)v; break;
        case K_I16:  reinterpret_cast<int16_t*>(p)[idx] = (int16_t)v; break;
        case K_I32:  reinterpret_cast<int32_t*>(p)[idx] = (int32_t)v; break;
        case K_I64:  reinterpret_cast<int64_t*>(p)[idx] = (int64_t)v; break;
        case K_F16:  reinterpret_cast<__half*>(p)[idx] = __float2half_rn((float)v); break;
        case K_F32:  reinterpret_cast<float*>(p)[idx] = (float)v; break;
        case K_F64:  reinterpret_cast<double*>(p)[idx] = v; break;
        case K_BOOL: reinterpret_cast<uint8_t*>(p)[idx] = (v != 0.0) ? 1 : 0; break;
        case K_BF16: reinterpret_cast<__nv_bfloat16*>(p)[idx] = __float2bfloat16_rn((float)v); break;
        case K_F8E4M3: reinterpret_cast<__nv_fp8_e4m3*>(p)[idx] = __nv_fp8_e4m3((float)v); break;
    }
}

__device__ __forceinline__ void store_from_i64(void* p, int64_t idx, int kind, int64_t v) {
    switch (kind) {
        case K_U8:   reinterpret_cast<uint8_t*>(p)[idx] = (uint8_t)v; break;
        case K_I8:   reinterpret_cast<int8_t*>(p)[idx] = (int8_t)v; break;
        case K_I16:  reinterpret_cast<int16_t*>(p)[idx] = (int16_t)v; break;
        case K_I32:  reinterpret_cast<int32_t*>(p)[idx] = (int32_t)v; break;
        case K_I64:  reinterpret_cast<int64_t*>(p)[idx] = v; break;
        case K_BOOL: reinterpret_cast<uint8_t*>(p)[idx] = (v != 0) ? 1 : 0; break;
        default:     store_from_f64(p, idx, kind, (double)v); break;
    }
}

__device__ __forceinline__ int64_t flat_to_off(int64_t flat, const Shape8& sh) {
    int64_t off = 0;
    for (int d = sh.ndim - 1; d >= 0; --d) {
        int64_t dim = sh.dims[d];
        int64_t c = flat % dim;
        flat /= dim;
        off += c * sh.strides[d];
    }
    return off;
}

static inline Shape8 make_shape8(const int64_t* dims, const int64_t* strides, int ndim) {
    Shape8 s{};
    s.ndim = ndim;
    for (int i = 0; i < ndim && i < 8; ++i) { s.dims[i] = dims[i]; s.strides[i] = strides[i]; }
    return s;
}

static inline int grid_n(int64_t n) {
    int64_t g = (n + 255) / 256;
    return (int)(g > 65535 ? 65535 : (g < 1 ? 1 : g));
}

// ---- 1. General strided copy / cast ----
__global__ void k_strided_copy(const void* src, void* dst, Shape8 sh_src, Shape8 sh_dst, int src_kind, int dst_kind, int64_t n) {
    const bool use_f64 = (src_kind == K_F64 || dst_kind == K_F64);
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t)gridDim.x * blockDim.x) {
        int64_t so = flat_to_off(i, sh_src);
        int64_t doff = flat_to_off(i, sh_dst);
        if (src_kind == dst_kind) {
            switch (src_kind) {
                case K_U8: case K_I8: case K_BOOL: case K_F8E4M3:
                    reinterpret_cast<uint8_t*>(dst)[doff] = reinterpret_cast<const uint8_t*>(src)[so]; break;
                case K_I16: case K_F16: case K_BF16:
                    reinterpret_cast<uint16_t*>(dst)[doff] = reinterpret_cast<const uint16_t*>(src)[so]; break;
                case K_I32: case K_F32:
                    reinterpret_cast<uint32_t*>(dst)[doff] = reinterpret_cast<const uint32_t*>(src)[so]; break;
                case K_I64: case K_F64:
                    reinterpret_cast<uint64_t*>(dst)[doff] = reinterpret_cast<const uint64_t*>(src)[so]; break;
            }
        } else if ((src_kind == K_I64 || src_kind == K_I32 || src_kind == K_I16 || src_kind == K_I8 || src_kind == K_U8 || src_kind == K_BOOL) &&
                   (dst_kind == K_I64 || dst_kind == K_I32 || dst_kind == K_I16 || dst_kind == K_I8 || dst_kind == K_U8 || dst_kind == K_BOOL)) {
            store_from_i64(dst, doff, dst_kind, load_as_i64(src, so, src_kind));
        } else if (use_f64) {
            store_from_f64(dst, doff, dst_kind, load_as_f64(src, so, src_kind));
        } else {
            store_from_f32(dst, doff, dst_kind, load_as_f32(src, so, src_kind));
        }
    }
}

extern "C" int rtorch_strided_copy(const void* src, void* dst, const int64_t* dims, const int64_t* s_str, const int64_t* d_str, int ndim, int src_kind, int dst_kind, int64_t n) {
    if (n == 0) return 0;
    Shape8 ss = make_shape8(dims, s_str, ndim);
    Shape8 ds = make_shape8(dims, d_str, ndim);
    k_strided_copy<<<grid_n(n), 256, 0, st()>>>(src, dst, ss, ds, src_kind, dst_kind, n);
    return (int)cudaGetLastError();
}

// Vectorized 4-wide BF16 <-> F32 contiguous cast
__global__ void k_cast_bf16_to_f32_v4(const uint2* src, float4* dst, int64_t n4) {
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (int64_t)gridDim.x * blockDim.x) {
        uint2 u = src[i];
        __nv_bfloat162 a = *reinterpret_cast<__nv_bfloat162*>(&u.x);
        __nv_bfloat162 b = *reinterpret_cast<__nv_bfloat162*>(&u.y);
        float2 fa = __bfloat1622float2(a);
        float2 fb = __bfloat1622float2(b);
        dst[i] = make_float4(fa.x, fa.y, fb.x, fb.y);
    }
}

__global__ void k_cast_f32_to_bf16_v4(const float4* src, uint2* dst, int64_t n4) {
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (int64_t)gridDim.x * blockDim.x) {
        float4 f = src[i];
        __nv_bfloat162 a = __float22bfloat162_rn(make_float2(f.x, f.y));
        __nv_bfloat162 b = __float22bfloat162_rn(make_float2(f.z, f.w));
        uint2 u;
        u.x = *reinterpret_cast<uint32_t*>(&a);
        u.y = *reinterpret_cast<uint32_t*>(&b);
        dst[i] = u;
    }
}

// Fast contiguous cast (FP32 fast path for all non-F64 pairs)
__global__ void k_cast_contig(const void* src, void* dst, int src_kind, int dst_kind, int64_t n) {
    const bool use_f64 = (src_kind == K_F64 || dst_kind == K_F64);
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t)gridDim.x * blockDim.x) {
        if (src_kind == K_BF16 && dst_kind == K_F32) {
            reinterpret_cast<float*>(dst)[i] = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(src)[i]);
        } else if (src_kind == K_F32 && dst_kind == K_BF16) {
            reinterpret_cast<__nv_bfloat16*>(dst)[i] = __float2bfloat16_rn(reinterpret_cast<const float*>(src)[i]);
        } else if (src_kind == K_F16 && dst_kind == K_F32) {
            reinterpret_cast<float*>(dst)[i] = __half2float(reinterpret_cast<const __half*>(src)[i]);
        } else if (src_kind == K_F32 && dst_kind == K_F16) {
            reinterpret_cast<__half*>(dst)[i] = __float2half_rn(reinterpret_cast<const float*>(src)[i]);
        } else if ((src_kind == K_I64 || src_kind == K_I32 || src_kind == K_I16 || src_kind == K_I8 || src_kind == K_U8 || src_kind == K_BOOL) &&
                   (dst_kind == K_I64 || dst_kind == K_I32 || dst_kind == K_I16 || dst_kind == K_I8 || dst_kind == K_U8 || dst_kind == K_BOOL)) {
            store_from_i64(dst, i, dst_kind, load_as_i64(src, i, src_kind));
        } else if (use_f64) {
            store_from_f64(dst, i, dst_kind, load_as_f64(src, i, src_kind));
        } else {
            store_from_f32(dst, i, dst_kind, load_as_f32(src, i, src_kind));
        }
    }
}

extern "C" int rtorch_cast_contig(const void* src, void* dst, int src_kind, int dst_kind, int64_t n) {
    if (n == 0) return 0;
    if ((n & 3) == 0 && (((uintptr_t)src & 7) == 0) && (((uintptr_t)dst & 15) == 0) &&
        src_kind == K_BF16 && dst_kind == K_F32) {
        int64_t n4 = n >> 2;
        k_cast_bf16_to_f32_v4<<<grid_n(n4), 256, 0, st()>>>((const uint2*)src, (float4*)dst, n4);
        return (int)cudaGetLastError();
    }
    if ((n & 3) == 0 && (((uintptr_t)src & 15) == 0) && (((uintptr_t)dst & 7) == 0) &&
        src_kind == K_F32 && dst_kind == K_BF16) {
        int64_t n4 = n >> 2;
        k_cast_f32_to_bf16_v4<<<grid_n(n4), 256, 0, st()>>>((const float4*)src, (uint2*)dst, n4);
        return (int)cudaGetLastError();
    }
    k_cast_contig<<<grid_n(n), 256, 0, st()>>>(src, dst, src_kind, dst_kind, n);
    return (int)cudaGetLastError();
}

// ---- 2. Fill / Arange / RNG ----
__global__ void k_fill(void* dst, int kind, double fv, int64_t iv, int is_int, int64_t n) {
    const bool use_f64 = (kind == K_F64);
    float fv32 = (float)fv;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t)gridDim.x * blockDim.x) {
        if (is_int) store_from_i64(dst, i, kind, iv);
        else if (use_f64) store_from_f64(dst, i, kind, fv);
        else store_from_f32(dst, i, kind, fv32);
    }
}

extern "C" int rtorch_fill(void* dst, int kind, double fv, int64_t iv, int is_int, int64_t n) {
    if (n == 0) return 0;
    k_fill<<<grid_n(n), 256, 0, st()>>>(dst, kind, fv, iv, is_int, n);
    return (int)cudaGetLastError();
}

__global__ void k_arange(void* dst, int kind, double start, double step, int64_t start_i, int64_t step_i, int is_int, int64_t n) {
    const bool use_f64 = (kind == K_F64);
    float sf = (float)start, stf = (float)step;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t)gridDim.x * blockDim.x) {
        if (kind == K_I64 || kind == K_I32 || kind == K_I16 || kind == K_I8 || kind == K_U8) {
            int64_t v = is_int ? (start_i + i * step_i) : ((int64_t)start + i * (int64_t)step);
            store_from_i64(dst, i, kind, v);
        } else if (use_f64) {
            store_from_f64(dst, i, kind, start + (double)i * step);
        } else {
            store_from_f32(dst, i, kind, sf + (float)i * stf);
        }
    }
}

extern "C" int rtorch_arange(void* dst, int kind, double start, double step, int64_t start_i, int64_t step_i, int is_int, int64_t n) {
    if (n == 0) return 0;
    k_arange<<<grid_n(n), 256, 0, st()>>>(dst, kind, start, step, start_i, step_i, is_int, n);
    return (int)cudaGetLastError();
}

__device__ __forceinline__ uint64_t sm64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

// mode: 0=rand [0,1), 1=randn N(0,1), 2=randint [lo, hi)
__global__ void k_rng(void* dst, int kind, int mode, uint64_t seed, int64_t lo, int64_t hi, int64_t n) {
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t)gridDim.x * blockDim.x) {
        uint64_t r0 = sm64(seed ^ ((uint64_t)i * 0x9e3779b97f4a7c15ull));
        if (mode == 2) {
            uint64_t span = (uint64_t)(hi > lo ? (hi - lo) : 1);
            int64_t v = lo + (int64_t)(r0 % span);
            store_from_i64(dst, i, kind, v);
        } else if (mode == 0) {
            double u = (double)(r0 >> 11) * (1.0 / 9007199254740992.0);
            store_from_f64(dst, i, kind, u);
        } else {
            uint64_t r1 = sm64(r0 ^ 0xd1b54a32d192ed03ull);
            double u1 = ((double)(r0 >> 11) + 0.5) * (1.0 / 9007199254740992.0);
            double u2 = (double)(r1 >> 11) * (1.0 / 9007199254740992.0);
            double z = sqrt(-2.0 * log(u1)) * cos(6.28318530717958647692 * u2);
            store_from_f64(dst, i, kind, z);
        }
    }
}

extern "C" int rtorch_rng(void* dst, int kind, int mode, uint64_t seed, int64_t lo, int64_t hi, int64_t n) {
    if (n == 0) return 0;
    k_rng<<<grid_n(n), 256, 0, st()>>>(dst, kind, mode, seed, lo, hi, n);
    return (int)cudaGetLastError();
}

// ---- 3. Elementwise Unary ops ----
// op: 0=neg,1=abs,2=exp,3=log,4=sqrt,5=rsqrt,6=sin,7=cos,8=relu,9=silu,10=sigmoid,11=tanh,
//     12=gelu_exact,13=gelu_tanh,14=isnan,15=clamp,16=pow_scalar,17=logical_not,
//     18=isfinite,19=round,20=softplus,21=reciprocal
__global__ void k_unary(const void* src, void* dst, int sk, int dk, int op, double p0, double p1, int64_t n) {
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t)gridDim.x * blockDim.x) {
        if (op == 17) {
            reinterpret_cast<uint8_t*>(dst)[i] = load_as_i64(src, i, sk) == 0 ? 1 : 0;
            continue;
        }
        double x = load_as_f64(src, i, sk);
        if (op == 14) {
            reinterpret_cast<uint8_t*>(dst)[i] = isnan(x) ? 1 : 0;
            continue;
        }
        if (op == 18) {
            reinterpret_cast<uint8_t*>(dst)[i] = isfinite(x) ? 1 : 0;
            continue;
        }
        double y = x;
        switch (op) {
            case 0: y = -x; break;
            case 1: y = fabs(x); break;
            case 2: y = exp(x); break;
            case 3: y = log(x); break;
            case 4: y = sqrt(x); break;
            case 5: y = rsqrt(x); break;
            case 6: y = sin(x); break;
            case 7: y = cos(x); break;
            case 8: y = x > 0.0 ? x : 0.0; break;
            case 9: y = x / (1.0 + exp(-x)); break;
            case 10: y = 1.0 / (1.0 + exp(-x)); break;
            case 11: y = tanh(x); break;
            case 12: y = 0.5 * x * (1.0 + erf(x * 0.7071067811865475244)); break;
            case 13: {
                const double c = 0.7978845608028654; // sqrt(2/pi)
                y = 0.5 * x * (1.0 + tanh(c * (x + 0.044715 * x * x * x)));
                break;
            }
            case 15: {
                if (!isnan(p0) && y < p0) y = p0;
                if (!isnan(p1) && y > p1) y = p1;
                break;
            }
            case 16: y = pow(x, p0); break;
            case 19: y = rint(x); break;
            case 20: y = (x > 20.0) ? x : log1p(exp(x)); break;
            case 21: y = 1.0 / x; break;
            case 22: y = log2(x); break;
            case 23: y = floor(x); break;
            case 24: y = exp2(x); break;
        }
        store_from_f64(dst, i, dk, y);
    }
}

__global__ void k_unary_f32(const void* src, void* dst, int sk, int dk, int op, float p0, float p1, int64_t n) {
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t)gridDim.x * blockDim.x) {
        if (op == 17) { reinterpret_cast<uint8_t*>(dst)[i] = load_as_i64(src, i, sk) == 0 ? 1 : 0; continue; }
        float x = load_as_f32(src, i, sk);
        if (op == 14) { reinterpret_cast<uint8_t*>(dst)[i] = isnan(x) ? 1 : 0; continue; }
        if (op == 18) { reinterpret_cast<uint8_t*>(dst)[i] = isfinite(x) ? 1 : 0; continue; }
        float y = x;
        switch (op) {
            case 0: y = -x; break;
            case 1: y = fabsf(x); break;
            case 2: y = expf(x); break;
            case 3: y = logf(x); break;
            case 4: y = sqrtf(x); break;
            case 5: y = rsqrtf(x); break;
            case 6: y = sinf(x); break;
            case 7: y = cosf(x); break;
            case 8: y = x > 0.f ? x : 0.f; break;
            case 9: y = x / (1.f + expf(-x)); break;
            case 10: y = 1.f / (1.f + expf(-x)); break;
            case 11: y = tanhf(x); break;
            case 12: y = 0.5f * x * (1.f + erff(x * 0.7071067811865475244f)); break;
            case 13: y = 0.5f * x * (1.f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x))); break;
            case 15: if (!isnan(p0) && y < p0) y = p0; if (!isnan(p1) && y > p1) y = p1; break;
            case 16: y = powf(x, p0); break;
            case 19: y = rintf(x); break;
            case 20: y = (x > 20.f) ? x : log1pf(expf(x)); break;
            case 21: y = 1.f / x; break;
            case 22: y = log2f(x); break;
            case 23: y = floorf(x); break;
            case 24: y = exp2f(x); break;
        }
        store_from_f32(dst, i, dk, y);
    }
}

extern "C" int rtorch_unary(const void* src, void* dst, int sk, int dk, int op, double p0, double p1, int64_t n) {
    if (n == 0) return 0;
    if (sk != K_F64 && dk != K_F64) {
        k_unary_f32<<<grid_n(n), 256, 0, st()>>>(src, dst, sk, dk, op, (float)p0, (float)p1, n);
        return (int)cudaGetLastError();
    }
    k_unary<<<grid_n(n), 256, 0, st()>>>(src, dst, sk, dk, op, p0, p1, n);
    return (int)cudaGetLastError();
}

// ---- 4. Broadcast Binary & Scalar Binary ops ----
// op: 0=add,1=sub,2=mul,3=div,4=pow,5=max,6=min,7=eq,8=ne,9=gt,10=ge,11=lt,12=le,13=bitand,14=bitor,15=land,16=lor,
//     17=rem,18=floordiv,19=rshift,20=copysign
__device__ __forceinline__ bool is_int_kind(int k) {
    return k == K_U8 || k == K_I8 || k == K_I16 || k == K_I32 || k == K_I64 || k == K_BOOL;
}

__global__ void k_binary(const void* a, const void* b, void* out, Shape8 sa, Shape8 sb, int ak, int bk, int ok, int op, int64_t n) {
    const bool int_mode = (op == 13 || op == 14 || op == 15 || op == 16 || op == 19 || op == 21) ||
                          (is_int_kind(ak) && is_int_kind(bk) && is_int_kind(ok) && op != 3 && op != 4 && op != 20);
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t)gridDim.x * blockDim.x) {
        int64_t oa = flat_to_off(i, sa);
        int64_t ob = flat_to_off(i, sb);
        if (int_mode) {
            int64_t x = load_as_i64(a, oa, ak);
            int64_t y = load_as_i64(b, ob, bk);
            int64_t r = 0;
            switch (op) {
                case 0: r = x + y; break;
                case 1: r = x - y; break;
                case 2: r = x * y; break;
                case 5: r = x > y ? x : y; break;
                case 6: r = x < y ? x : y; break;
                case 7: r = x == y; break;
                case 8: r = x != y; break;
                case 9: r = x > y; break;
                case 10: r = x >= y; break;
                case 11: r = x < y; break;
                case 12: r = x <= y; break;
                case 13: r = x & y; break;
                case 14: r = x | y; break;
                case 15: r = (x != 0) && (y != 0); break;
                case 16: r = (x != 0) || (y != 0); break;
                case 17: { int64_t m = x % y; r = (m != 0 && ((m < 0) != (y < 0))) ? (m + y) : m; break; }
                case 18: { int64_t q = x / y; int64_t m = x % y; r = (m != 0 && ((m < 0) != (y < 0))) ? (q - 1) : q; break; }
                case 19: r = x >> y; break;
                case 21: r = x << y; break;
            }
            store_from_i64(out, i, ok, r);
        } else {
            double x = load_as_f64(a, oa, ak);
            double y = load_as_f64(b, ob, bk);
            double r = 0.0;
            switch (op) {
                case 0: r = x + y; break;
                case 1: r = x - y; break;
                case 2: r = x * y; break;
                case 3: r = x / y; break;
                case 4: r = pow(x, y); break;
                case 5: r = fmax(x, y); break;
                case 6: r = fmin(x, y); break;
                case 7: r = (x == y) ? 1.0 : 0.0; break;
                case 8: r = (x != y) ? 1.0 : 0.0; break;
                case 9: r = (x > y) ? 1.0 : 0.0; break;
                case 10: r = (x >= y) ? 1.0 : 0.0; break;
                case 11: r = (x < y) ? 1.0 : 0.0; break;
                case 12: r = (x <= y) ? 1.0 : 0.0; break;
                case 17: r = x - floor(x / y) * y; break;
                case 18: r = floor(x / y); break;
                case 20: r = copysign(x, y); break;
            }
            store_from_f64(out, i, ok, r);
        }
    }
}

__global__ void k_binary_f32(const void* a, const void* b, void* out, Shape8 sa, Shape8 sb, int ak, int bk, int ok, int op, int64_t n, int contig_both) {
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t)gridDim.x * blockDim.x) {
        int64_t oa = contig_both ? i : flat_to_off(i, sa);
        int64_t ob = contig_both ? i : flat_to_off(i, sb);
        float x = load_as_f32(a, oa, ak);
        float y = load_as_f32(b, ob, bk);
        float r = 0.f;
        switch (op) {
            case 0: r = x + y; break;
            case 1: r = x - y; break;
            case 2: r = x * y; break;
            case 3: r = x / y; break;
            case 4: r = powf(x, y); break;
            case 5: r = fmaxf(x, y); break;
            case 6: r = fminf(x, y); break;
            case 7: r = (x == y) ? 1.f : 0.f; break;
            case 8: r = (x != y) ? 1.f : 0.f; break;
            case 9: r = (x > y) ? 1.f : 0.f; break;
            case 10: r = (x >= y) ? 1.f : 0.f; break;
            case 11: r = (x < y) ? 1.f : 0.f; break;
            case 12: r = (x <= y) ? 1.f : 0.f; break;
            case 17: r = x - floorf(x / y) * y; break;
            case 18: r = floorf(x / y); break;
            case 20: r = copysignf(x, y); break;
        }
        store_from_f32(out, i, ok, r);
    }
}

static bool is_contig_shape(const int64_t* dims, const int64_t* str, int ndim) {
    int64_t expect = 1;
    for (int d = ndim - 1; d >= 0; --d) {
        if (dims[d] > 1 && str[d] != expect) return false;
        expect *= dims[d];
    }
    return true;
}

extern "C" int rtorch_binary(const void* a, const void* b, void* out,
                             const int64_t* dims, const int64_t* a_str, const int64_t* b_str, int ndim,
                             int ak, int bk, int ok, int op, int64_t n) {
    if (n == 0) return 0;
    Shape8 sa = make_shape8(dims, a_str, ndim);
    Shape8 sb = make_shape8(dims, b_str, ndim);
    const bool int_op = (op == 13 || op == 14 || op == 15 || op == 16 || op == 19 || op == 21);
    const bool any_f64 = (ak == K_F64 || bk == K_F64 || ok == K_F64);
    const bool all_int = (ak == K_U8 || ak == K_I8 || ak == K_I16 || ak == K_I32 || ak == K_I64 || ak == K_BOOL) &&
                         (bk == K_U8 || bk == K_I8 || bk == K_I16 || bk == K_I32 || bk == K_I64 || bk == K_BOOL) &&
                         (ok == K_U8 || ok == K_I8 || ok == K_I16 || ok == K_I32 || ok == K_I64 || ok == K_BOOL);
    if (!int_op && !any_f64 && !(all_int && op != 3 && op != 4 && op != 20)) {
        int cb = (is_contig_shape(dims, a_str, ndim) && is_contig_shape(dims, b_str, ndim)) ? 1 : 0;
        k_binary_f32<<<grid_n(n), 256, 0, st()>>>(a, b, out, sa, sb, ak, bk, ok, op, n, cb);
        return (int)cudaGetLastError();
    }
    k_binary<<<grid_n(n), 256, 0, st()>>>(a, b, out, sa, sb, ak, bk, ok, op, n);
    return (int)cudaGetLastError();
}

__global__ void k_binary_scalar(const void* a, void* out, int ak, int ok, int op, double sf, int64_t si, int64_t n) {
    const bool int_mode = (op == 13 || op == 14 || op == 15 || op == 16 || op == 19 || op == 21) ||
                          (is_int_kind(ak) && is_int_kind(ok) && op != 3 && op != 4 && op != 20);
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t)gridDim.x * blockDim.x) {
        if (int_mode) {
            int64_t x = load_as_i64(a, i, ak);
            int64_t r = 0;
            switch (op) {
                case 0: r = x + si; break;
                case 1: r = x - si; break;
                case 2: r = x * si; break;
                case 5: r = x > si ? x : si; break;
                case 6: r = x < si ? x : si; break;
                case 7: r = x == si; break;
                case 8: r = x != si; break;
                case 9: r = x > si; break;
                case 10: r = x >= si; break;
                case 11: r = x < si; break;
                case 12: r = x <= si; break;
                case 13: r = x & si; break;
                case 14: r = x | si; break;
                case 15: r = (x != 0) && (si != 0); break;
                case 16: r = (x != 0) || (si != 0); break;
                case 17: { int64_t m = x % si; r = (m != 0 && ((m < 0) != (si < 0))) ? (m + si) : m; break; }
                case 18: { int64_t q = x / si; int64_t m = x % si; r = (m != 0 && ((m < 0) != (si < 0))) ? (q - 1) : q; break; }
                case 19: r = x >> si; break;
                case 21: r = x << si; break;
            }
            store_from_i64(out, i, ok, r);
        } else {
            double x = load_as_f64(a, i, ak);
            double r = 0.0;
            switch (op) {
                case 0: r = x + sf; break;
                case 1: r = x - sf; break;
                case 2: r = x * sf; break;
                case 3: r = x / sf; break;
                case 4: r = pow(x, sf); break;
                case 5: r = fmax(x, sf); break;
                case 6: r = fmin(x, sf); break;
                case 7: r = (x == sf) ? 1.0 : 0.0; break;
                case 8: r = (x != sf) ? 1.0 : 0.0; break;
                case 9: r = (x > sf) ? 1.0 : 0.0; break;
                case 10: r = (x >= sf) ? 1.0 : 0.0; break;
                case 11: r = (x < sf) ? 1.0 : 0.0; break;
                case 12: r = (x <= sf) ? 1.0 : 0.0; break;
                case 17: r = x - floor(x / sf) * sf; break;
                case 18: r = floor(x / sf); break;
                case 20: r = copysign(x, sf); break;
            }
            store_from_f64(out, i, ok, r);
        }
    }
}

__global__ void k_binary_scalar_f32(const void* a, void* out, int ak, int ok, int op, float sf, int64_t n) {
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t)gridDim.x * blockDim.x) {
        float x = load_as_f32(a, i, ak);
        float r = 0.f;
        switch (op) {
            case 0: r = x + sf; break;
            case 1: r = x - sf; break;
            case 2: r = x * sf; break;
            case 3: r = x / sf; break;
            case 4: r = powf(x, sf); break;
            case 5: r = fmaxf(x, sf); break;
            case 6: r = fminf(x, sf); break;
            case 7: r = (x == sf) ? 1.f : 0.f; break;
            case 8: r = (x != sf) ? 1.f : 0.f; break;
            case 9: r = (x > sf) ? 1.f : 0.f; break;
            case 10: r = (x >= sf) ? 1.f : 0.f; break;
            case 11: r = (x < sf) ? 1.f : 0.f; break;
            case 12: r = (x <= sf) ? 1.f : 0.f; break;
            case 17: r = x - floorf(x / sf) * sf; break;
            case 18: r = floorf(x / sf); break;
            case 20: r = copysignf(x, sf); break;
        }
        store_from_f32(out, i, ok, r);
    }
}

extern "C" int rtorch_binary_scalar(const void* a, void* out, int ak, int ok, int op, double sf, int64_t si, int64_t n) {
    if (n == 0) return 0;
    const bool int_op = (op == 13 || op == 14 || op == 15 || op == 16 || op == 19 || op == 21);
    const bool any_f64 = (ak == K_F64 || ok == K_F64);
    const bool all_int = (ak == K_U8 || ak == K_I8 || ak == K_I16 || ak == K_I32 || ak == K_I64 || ak == K_BOOL) &&
                         (ok == K_U8 || ok == K_I8 || ok == K_I16 || ok == K_I32 || ok == K_I64 || ok == K_BOOL);
    if (!int_op && !any_f64 && !(all_int && op != 3 && op != 4 && op != 20)) {
        k_binary_scalar_f32<<<grid_n(n), 256, 0, st()>>>(a, out, ak, ok, op, (float)sf, n);
        return (int)cudaGetLastError();
    }
    k_binary_scalar<<<grid_n(n), 256, 0, st()>>>(a, out, ak, ok, op, sf, si, n);
    return (int)cudaGetLastError();
}

// ---- 5. Where / MaskedFill / IndexSelect / IndexCopy / IndexAdd / Gather / Scatter / Nonzero ----
__global__ void k_where(const void* cond, const void* a, const void* b, void* out,
                        Shape8 sc, Shape8 sa, Shape8 sb, int ck, int ak, int bk, int ok, int64_t n, int contig_all) {
    const bool use_f64 = (ak == K_F64 || bk == K_F64 || ok == K_F64);
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t)gridDim.x * blockDim.x) {
        int64_t oc = contig_all ? i : flat_to_off(i, sc);
        bool c = load_as_i64(cond, oc, ck) != 0;
        if (is_int_kind(ok)) {
            int64_t v = c ? load_as_i64(a, contig_all ? i : flat_to_off(i, sa), ak)
                          : load_as_i64(b, contig_all ? i : flat_to_off(i, sb), bk);
            store_from_i64(out, i, ok, v);
        } else if (use_f64) {
            double v = c ? load_as_f64(a, contig_all ? i : flat_to_off(i, sa), ak)
                         : load_as_f64(b, contig_all ? i : flat_to_off(i, sb), bk);
            store_from_f64(out, i, ok, v);
        } else {
            float v = c ? load_as_f32(a, contig_all ? i : flat_to_off(i, sa), ak)
                        : load_as_f32(b, contig_all ? i : flat_to_off(i, sb), bk);
            store_from_f32(out, i, ok, v);
        }
    }
}

extern "C" int rtorch_where(const void* cond, const void* a, const void* b, void* out,
                            const int64_t* dims, const int64_t* c_str, const int64_t* a_str, const int64_t* b_str, int ndim,
                            int ck, int ak, int bk, int ok, int64_t n) {
    if (n == 0) return 0;
    int ca = (is_contig_shape(dims, c_str, ndim) && is_contig_shape(dims, a_str, ndim) && is_contig_shape(dims, b_str, ndim)) ? 1 : 0;
    k_where<<<grid_n(n), 256, 0, st()>>>(cond, a, b, out,
        make_shape8(dims, c_str, ndim), make_shape8(dims, a_str, ndim), make_shape8(dims, b_str, ndim),
        ck, ak, bk, ok, n, ca);
    return (int)cudaGetLastError();
}

__global__ void k_masked_fill_scalar(const void* src, const void* mask, void* out,
                                     Shape8 ss, Shape8 sm, int kind, int mk,
                                     double fv, int64_t iv, int is_int, int64_t n, int contig_both) {
    const bool use_f64 = (kind == K_F64);
    float fv32 = (float)fv;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t)gridDim.x * blockDim.x) {
        int64_t om = contig_both ? i : flat_to_off(i, sm);
        bool m = load_as_i64(mask, om, mk) != 0;
        if (m) {
            if (is_int) store_from_i64(out, i, kind, iv);
            else if (use_f64) store_from_f64(out, i, kind, fv);
            else store_from_f32(out, i, kind, fv32);
        } else if (out != src || !contig_both) {
            int64_t os = contig_both ? i : flat_to_off(i, ss);
            if (is_int_kind(kind)) store_from_i64(out, i, kind, load_as_i64(src, os, kind));
            else if (use_f64) store_from_f64(out, i, kind, load_as_f64(src, os, kind));
            else store_from_f32(out, i, kind, load_as_f32(src, os, kind));
        }
    }
}

extern "C" int rtorch_masked_fill_scalar(const void* src, const void* mask, void* out,
                                         const int64_t* dims, const int64_t* s_str, const int64_t* m_str, int ndim,
                                         int kind, int mk, double fv, int64_t iv, int is_int, int64_t n) {
    if (n == 0) return 0;
    int cb = (is_contig_shape(dims, s_str, ndim) && is_contig_shape(dims, m_str, ndim)) ? 1 : 0;
    k_masked_fill_scalar<<<grid_n(n), 256, 0, st()>>>(src, mask, out,
        make_shape8(dims, s_str, ndim), make_shape8(dims, m_str, ndim),
        kind, mk, fv, iv, is_int, n, cb);
    return (int)cudaGetLastError();
}

__global__ void k_index_select_u4(const uint4* src, const void* idx, uint4* dst,
                                  int idx_kind, int64_t outer, int64_t src_dim, int64_t idx_len, int64_t inner_u4) {
    int64_t total = outer * idx_len * inner_u4;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (int64_t)gridDim.x * blockDim.x) {
        int64_t ib = i % inner_u4;
        int64_t t = i / inner_u4;
        int64_t j = t % idx_len;
        int64_t o = t / idx_len;
        int64_t k = load_as_i64(idx, j, idx_kind);
        if (k < 0) k += src_dim;
        dst[i] = src[((o * src_dim + k) * inner_u4) + ib];
    }
}

__global__ void k_index_select(const uint8_t* src, const void* idx, uint8_t* dst,
                               int idx_kind, int64_t outer, int64_t src_dim, int64_t idx_len, int64_t inner_bytes) {
    int64_t total = outer * idx_len * inner_bytes;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (int64_t)gridDim.x * blockDim.x) {
        int64_t ib = i % inner_bytes;
        int64_t t = i / inner_bytes;
        int64_t j = t % idx_len;
        int64_t o = t / idx_len;
        int64_t k = load_as_i64(idx, j, idx_kind);
        if (k < 0) k += src_dim;
        dst[i] = src[((o * src_dim + k) * inner_bytes) + ib];
    }
}

extern "C" int rtorch_index_select(const void* src, const void* idx, void* dst,
                                   int idx_kind, int64_t outer, int64_t src_dim, int64_t idx_len, int64_t inner_bytes) {
    int64_t total = outer * idx_len * inner_bytes;
    if (total == 0) return 0;
    if ((inner_bytes & 15) == 0 && (((uintptr_t)src & 15) == 0) && (((uintptr_t)dst & 15) == 0)) {
        int64_t u4 = inner_bytes >> 4;
        k_index_select_u4<<<grid_n(outer * idx_len * u4), 256, 0, st()>>>(
            (const uint4*)src, idx, (uint4*)dst, idx_kind, outer, src_dim, idx_len, u4);
        return (int)cudaGetLastError();
    }
    k_index_select<<<grid_n(total), 256, 0, st()>>>((const uint8_t*)src, idx, (uint8_t*)dst, idx_kind, outer, src_dim, idx_len, inner_bytes);
    return (int)cudaGetLastError();
}

__global__ void k_index_copy_u4(uint4* dst, const void* idx, const uint4* src,
                                int idx_kind, int64_t outer, int64_t dst_dim, int64_t idx_len, int64_t inner_u4) {
    int64_t total = outer * idx_len * inner_u4;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (int64_t)gridDim.x * blockDim.x) {
        int64_t ib = i % inner_u4;
        int64_t t = i / inner_u4;
        int64_t j = t % idx_len;
        int64_t o = t / idx_len;
        int64_t k = load_as_i64(idx, j, idx_kind);
        if (k < 0) k += dst_dim;
        dst[((o * dst_dim + k) * inner_u4) + ib] = src[i];
    }
}

__global__ void k_index_copy(uint8_t* dst, const void* idx, const uint8_t* src,
                             int idx_kind, int64_t outer, int64_t dst_dim, int64_t idx_len, int64_t inner_bytes) {
    int64_t total = outer * idx_len * inner_bytes;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (int64_t)gridDim.x * blockDim.x) {
        int64_t ib = i % inner_bytes;
        int64_t t = i / inner_bytes;
        int64_t j = t % idx_len;
        int64_t o = t / idx_len;
        int64_t k = load_as_i64(idx, j, idx_kind);
        if (k < 0) k += dst_dim;
        dst[((o * dst_dim + k) * inner_bytes) + ib] = src[i];
    }
}

extern "C" int rtorch_index_copy(void* dst, const void* idx, const void* src,
                                 int idx_kind, int64_t outer, int64_t dst_dim, int64_t idx_len, int64_t inner_bytes) {
    int64_t total = outer * idx_len * inner_bytes;
    if (total == 0) return 0;
    if ((inner_bytes & 15) == 0 && (((uintptr_t)src & 15) == 0) && (((uintptr_t)dst & 15) == 0)) {
        int64_t u4 = inner_bytes >> 4;
        k_index_copy_u4<<<grid_n(outer * idx_len * u4), 256, 0, st()>>>(
            (uint4*)dst, idx, (const uint4*)src, idx_kind, outer, dst_dim, idx_len, u4);
        return (int)cudaGetLastError();
    }
    k_index_copy<<<grid_n(total), 256, 0, st()>>>((uint8_t*)dst, idx, (const uint8_t*)src, idx_kind, outer, dst_dim, idx_len, inner_bytes);
    return (int)cudaGetLastError();
}

__global__ void k_index_add(void* dst, const void* idx, const void* src,
                            int kind, int idx_kind, int64_t outer, int64_t dst_dim, int64_t idx_len, int64_t inner) {
    int64_t total = outer * idx_len * inner;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (int64_t)gridDim.x * blockDim.x) {
        int64_t inn = i % inner;
        int64_t t = i / inner;
        int64_t j = t % idx_len;
        int64_t o = t / idx_len;
        int64_t k = load_as_i64(idx, j, idx_kind);
        if (k < 0) k += dst_dim;
        int64_t doff = (o * dst_dim + k) * inner + inn;
        switch (kind) {
            case K_F32:  atomicAdd(&reinterpret_cast<float*>(dst)[doff], reinterpret_cast<const float*>(src)[i]); break;
            case K_F64:  atomicAdd(&reinterpret_cast<double*>(dst)[doff], reinterpret_cast<const double*>(src)[i]); break;
            case K_BF16: atomicAdd(&reinterpret_cast<__nv_bfloat16*>(dst)[doff], reinterpret_cast<const __nv_bfloat16*>(src)[i]); break;
            case K_F16:  atomicAdd(&reinterpret_cast<__half*>(dst)[doff], reinterpret_cast<const __half*>(src)[i]); break;
            case K_I32:  atomicAdd(&reinterpret_cast<int32_t*>(dst)[doff], reinterpret_cast<const int32_t*>(src)[i]); break;
            case K_I64:  atomicAdd(reinterpret_cast<unsigned long long*>(&reinterpret_cast<int64_t*>(dst)[doff]),
                                   (unsigned long long)reinterpret_cast<const int64_t*>(src)[i]); break;
            default:     break;
        }
    }
}

extern "C" int rtorch_index_add(void* dst, const void* idx, const void* src,
                                int kind, int idx_kind, int64_t outer, int64_t dst_dim, int64_t idx_len, int64_t inner) {
    int64_t total = outer * idx_len * inner;
    if (total == 0) return 0;
    k_index_add<<<grid_n(total), 256, 0, st()>>>(dst, idx, src, kind, idx_kind, outer, dst_dim, idx_len, inner);
    return (int)cudaGetLastError();
}

__global__ void k_nonzero_scatter(const int64_t* flags, const int64_t* pos, int64_t* out, Shape8 sh, int64_t n) {
    int nd = sh.ndim;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t)gridDim.x * blockDim.x) {
        if (flags[i] != 0) {
            int64_t row = pos[i] - 1;
            if (nd == 1) {
                out[row] = i;
            } else {
                int64_t tmp = i;
                for (int d = nd - 1; d >= 0; --d) {
                    int64_t dim = sh.dims[d];
                    out[row * nd + d] = tmp % dim;
                    tmp /= dim;
                }
            }
        }
    }
}

extern "C" int rtorch_nonzero_scatter(const int64_t* flags, const int64_t* pos, int64_t* out, const int64_t* dims, int ndim, int64_t n) {
    if (n == 0) return 0;
    Shape8 s{};
    s.ndim = ndim;
    for (int i = 0; i < ndim && i < 8; ++i) s.dims[i] = dims[i];
    k_nonzero_scatter<<<grid_n(n), 256, 0, st()>>>(flags, pos, out, s, n);
    return (int)cudaGetLastError();
}

__global__ void k_gather(const void* src, const void* idx, void* dst,
                         int kind, int idx_kind, int64_t outer, int64_t src_dim, int64_t idx_dim, int64_t inner) {
    const bool use_f64 = (kind == K_F64);
    int64_t total = outer * idx_dim * inner;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (int64_t)gridDim.x * blockDim.x) {
        int64_t inn = i % inner;
        int64_t t = i / inner;
        int64_t o = t / idx_dim;
        int64_t k = load_as_i64(idx, i, idx_kind);
        if (k < 0) k += src_dim;
        int64_t so = (o * src_dim + k) * inner + inn;
        if (is_int_kind(kind)) store_from_i64(dst, i, kind, load_as_i64(src, so, kind));
        else if (use_f64) store_from_f64(dst, i, kind, load_as_f64(src, so, kind));
        else store_from_f32(dst, i, kind, load_as_f32(src, so, kind));
    }
}

extern "C" int rtorch_gather(const void* src, const void* idx, void* dst,
                             int kind, int idx_kind, int64_t outer, int64_t src_dim, int64_t idx_dim, int64_t inner) {
    int64_t total = outer * idx_dim * inner;
    if (total == 0) return 0;
    k_gather<<<grid_n(total), 256, 0, st()>>>(src, idx, dst, kind, idx_kind, outer, src_dim, idx_dim, inner);
    return (int)cudaGetLastError();
}

__global__ void k_scatter(void* dst, const void* idx, const void* src,
                          int kind, int idx_kind, int64_t outer, int64_t dst_dim, int64_t idx_dim, int64_t inner, int is_scalar, double sf, int64_t si) {
    const bool use_f64 = (kind == K_F64);
    float sf32 = (float)sf;
    int64_t total = outer * idx_dim * inner;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (int64_t)gridDim.x * blockDim.x) {
        int64_t inn = i % inner;
        int64_t t = i / inner;
        int64_t o = t / idx_dim;
        int64_t k = load_as_i64(idx, i, idx_kind);
        if (k < 0) k += dst_dim;
        int64_t doff = (o * dst_dim + k) * inner + inn;
        if (is_int_kind(kind)) store_from_i64(dst, doff, kind, is_scalar ? si : load_as_i64(src, i, kind));
        else if (use_f64) store_from_f64(dst, doff, kind, is_scalar ? sf : load_as_f64(src, i, kind));
        else store_from_f32(dst, doff, kind, is_scalar ? sf32 : load_as_f32(src, i, kind));
    }
}

extern "C" int rtorch_scatter(void* dst, const void* idx, const void* src,
                              int kind, int idx_kind, int64_t outer, int64_t dst_dim, int64_t idx_dim, int64_t inner, int is_scalar, double sf, int64_t si) {
    int64_t total = outer * idx_dim * inner;
    if (total == 0) return 0;
    k_scatter<<<grid_n(total), 256, 0, st()>>>(dst, idx, src, kind, idx_kind, outer, dst_dim, idx_dim, inner, is_scalar, sf, si);
    return (int)cudaGetLastError();
}

// ---- 6. Reductions along a dim ----
// op: 0=sum, 1=mean, 2=max, 3=min, 4=argmax, 5=argmin, 6=any, 7=all
template<typename T>
__device__ __forceinline__ bool better_ext_t(T nv, int64_t ni, T cv, int64_t ci, bool is_max) {
    if (ci < 0) return ni >= 0;
    if (ni < 0) return false;
    if (isnan(nv)) return !isnan(cv) || ni < ci;
    if (isnan(cv)) return false;
    return is_max ? (nv > cv || (nv == cv && ni < ci)) : (nv < cv || (nv == cv && ni < ci));
}

template<typename T>
__device__ __forceinline__ T load_t(const void* p, int64_t idx, int kind);
template<> __device__ __forceinline__ float load_t<float>(const void* p, int64_t idx, int kind) { return load_as_f32(p, idx, kind); }
template<> __device__ __forceinline__ double load_t<double>(const void* p, int64_t idx, int kind) { return load_as_f64(p, idx, kind); }

template<typename T>
__device__ __forceinline__ void store_t(void* p, int64_t idx, int kind, T v);
template<> __device__ __forceinline__ void store_t<float>(void* p, int64_t idx, int kind, float v) { store_from_f32(p, idx, kind, v); }
template<> __device__ __forceinline__ void store_t<double>(void* p, int64_t idx, int kind, double v) { store_from_f64(p, idx, kind, v); }

// 1 thread per output element: coalesced & zero-syncthreads for small dim_sz (e.g. compress ratio=4)
template<typename T>
__global__ void k_reduce_dim_small(const void* src, void* out_val, int64_t* out_idx,
                                   int sk, int ok, int op, int64_t outer, int64_t dim_sz, int64_t inner) {
    int64_t n_out = outer * inner;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; idx < n_out; idx += (int64_t)gridDim.x * blockDim.x) {
        int64_t o = idx / inner;
        int64_t inn = idx % inner;
        int64_t base = o * dim_sz * inner + inn;
        T acc = (op == 0 || op == 1 || op == 6) ? (T)0 : (op == 7 ? (T)1 : (op == 2 || op == 4 ? (T)(-INFINITY) : (T)INFINITY));
        int64_t best_i = -1;
        for (int64_t k = 0; k < dim_sz; ++k) {
            T v = load_t<T>(src, base + k * inner, sk);
            if (op == 0 || op == 1) acc += v;
            else if (op == 2 || op == 4) { if (better_ext_t(v, k, acc, best_i, true)) { acc = v; best_i = k; } }
            else if (op == 3 || op == 5) { if (better_ext_t(v, k, acc, best_i, false)) { acc = v; best_i = k; } }
            else if (op == 6) { if (v != (T)0) acc = (T)1; }
            else if (op == 7) { if (v == (T)0) acc = (T)0; }
        }
        if (op == 1 && dim_sz > 0) acc /= (T)dim_sz;
        if (out_val) store_t<T>(out_val, idx, ok, acc);
        if (out_idx) out_idx[idx] = best_i < 0 ? 0 : best_i;
    }
}

template<typename T>
__global__ void k_reduce_dim(const void* src, void* out_val, int64_t* out_idx,
                             int sk, int ok, int op, int64_t outer, int64_t dim_sz, int64_t inner) {
    int64_t n_out = outer * inner;
    for (int64_t idx = (int64_t)blockIdx.x; idx < n_out; idx += gridDim.x) {
        int64_t o = idx / inner;
        int64_t inn = idx % inner;
        int64_t base = o * dim_sz * inner + inn;
        __shared__ T sm_v[256];
        __shared__ int64_t sm_i[256];
        int tid = threadIdx.x;
        T acc = (op == 0 || op == 1 || op == 6) ? (T)0 : (op == 7 ? (T)1 : (op == 2 || op == 4 ? (T)(-INFINITY) : (T)INFINITY));
        int64_t best_i = -1;
        for (int64_t k = tid; k < dim_sz; k += blockDim.x) {
            T v = load_t<T>(src, base + k * inner, sk);
            if (op == 0 || op == 1) acc += v;
            else if (op == 2 || op == 4) { if (better_ext_t(v, k, acc, best_i, true)) { acc = v; best_i = k; } }
            else if (op == 3 || op == 5) { if (better_ext_t(v, k, acc, best_i, false)) { acc = v; best_i = k; } }
            else if (op == 6) { if (v != (T)0) acc = (T)1; }
            else if (op == 7) { if (v == (T)0) acc = (T)0; }
        }
        sm_v[tid] = acc;
        sm_i[tid] = best_i;
        __syncthreads();
        for (int stride = 128; stride > 0; stride >>= 1) {
            if (tid < stride && tid + stride < (int)min((int64_t)256, dim_sz)) {
                T ov = sm_v[tid + stride];
                int64_t oi = sm_i[tid + stride];
                if (op == 0 || op == 1) sm_v[tid] += ov;
                else if (op == 2 || op == 4) { if (better_ext_t(ov, oi, sm_v[tid], sm_i[tid], true)) { sm_v[tid] = ov; sm_i[tid] = oi; } }
                else if (op == 3 || op == 5) { if (better_ext_t(ov, oi, sm_v[tid], sm_i[tid], false)) { sm_v[tid] = ov; sm_i[tid] = oi; } }
                else if (op == 6) { if (ov != (T)0) sm_v[tid] = (T)1; }
                else if (op == 7) { if (ov == (T)0) sm_v[tid] = (T)0; }
            }
            __syncthreads();
        }
        if (tid == 0) {
            T r = sm_v[0];
            if (op == 1 && dim_sz > 0) r /= (T)dim_sz;
            if (out_val) store_t<T>(out_val, idx, ok, r);
            if (out_idx) out_idx[idx] = sm_i[0] < 0 ? 0 : sm_i[0];
        }
    }
}

extern "C" int rtorch_reduce_dim(const void* src, void* out_val, int64_t* out_idx,
                                 int sk, int ok, int op, int64_t outer, int64_t dim_sz, int64_t inner) {
    int64_t n_out = outer * inner;
    if (n_out == 0) return 0;
    const bool use_f64 = (sk == K_F64 || ok == K_F64);
    if (dim_sz <= 64 && n_out >= 128) {
        int g = grid_n(n_out);
        if (use_f64) k_reduce_dim_small<double><<<g, 256, 0, st()>>>(src, out_val, out_idx, sk, ok, op, outer, dim_sz, inner);
        else         k_reduce_dim_small<float><<<g, 256, 0, st()>>>(src, out_val, out_idx, sk, ok, op, outer, dim_sz, inner);
        return (int)cudaGetLastError();
    }
    int g = (int)(n_out > 65535 ? 65535 : n_out);
    if (use_f64) k_reduce_dim<double><<<g, 256, 0, st()>>>(src, out_val, out_idx, sk, ok, op, outer, dim_sz, inner);
    else         k_reduce_dim<float><<<g, 256, 0, st()>>>(src, out_val, out_idx, sk, ok, op, outer, dim_sz, inner);
    return (int)cudaGetLastError();
}

// ---- 7. Softmax / LogSoftmax ----
template<typename T>
__global__ void k_softmax_small(const void* src, void* dst, int sk, int dk, int64_t outer, int64_t dim_sz, int64_t inner, int log_mode) {
    int64_t n_out = outer * inner;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; idx < n_out; idx += (int64_t)gridDim.x * blockDim.x) {
        int64_t o = idx / inner, inn = idx % inner;
        int64_t base = o * dim_sz * inner + inn;
        T mx = (T)(-INFINITY);
        for (int64_t k = 0; k < dim_sz; ++k) {
            T v = load_t<T>(src, base + k * inner, sk);
            if (v > mx) mx = v;
        }
        T sum = (T)0;
        for (int64_t k = 0; k < dim_sz; ++k) {
            T v = load_t<T>(src, base + k * inner, sk);
            sum += exp(v - mx);
        }
        T log_tot = log(sum);
        for (int64_t k = 0; k < dim_sz; ++k) {
            T v = load_t<T>(src, base + k * inner, sk);
            T out = log_mode ? (v - mx - log_tot) : (exp(v - mx) / sum);
            store_t<T>(dst, base + k * inner, dk, out);
        }
    }
}

template<typename T>
__global__ void k_softmax(const void* src, void* dst, int sk, int dk, int64_t outer, int64_t dim_sz, int64_t inner, int log_mode) {
    int64_t n_out = outer * inner;
    for (int64_t idx = (int64_t)blockIdx.x; idx < n_out; idx += gridDim.x) {
        int64_t o = idx / inner, inn = idx % inner;
        int64_t base = o * dim_sz * inner + inn;
        __shared__ T sm[256];
        int tid = threadIdx.x;
        T mx = (T)(-INFINITY);
        for (int64_t k = tid; k < dim_sz; k += 256) {
            T v = load_t<T>(src, base + k * inner, sk);
            if (v > mx) mx = v;
        }
        sm[tid] = mx; __syncthreads();
        for (int s = 128; s > 0; s >>= 1) { if (tid < s) { if (sm[tid + s] > sm[tid]) sm[tid] = sm[tid + s]; } __syncthreads(); }
        mx = sm[0];
        T sum = (T)0;
        for (int64_t k = tid; k < dim_sz; k += 256) {
            T v = load_t<T>(src, base + k * inner, sk);
            sum += exp(v - mx);
        }
        sm[tid] = sum; __syncthreads();
        for (int s = 128; s > 0; s >>= 1) { if (tid < s) sm[tid] += sm[tid + s]; __syncthreads(); }
        T tot = sm[0];
        T log_tot = log(tot);
        for (int64_t k = tid; k < dim_sz; k += 256) {
            T v = load_t<T>(src, base + k * inner, sk);
            T out = log_mode ? (v - mx - log_tot) : (exp(v - mx) / tot);
            store_t<T>(dst, base + k * inner, dk, out);
        }
    }
}

extern "C" int rtorch_softmax(const void* src, void* dst, int sk, int dk, int64_t outer, int64_t dim_sz, int64_t inner, int log_mode) {
    int64_t n_out = outer * inner;
    if (n_out == 0) return 0;
    const bool use_f64 = (sk == K_F64 || dk == K_F64);
    if (dim_sz <= 64 && n_out >= 128) {
        int g = grid_n(n_out);
        if (use_f64) k_softmax_small<double><<<g, 256, 0, st()>>>(src, dst, sk, dk, outer, dim_sz, inner, log_mode);
        else         k_softmax_small<float><<<g, 256, 0, st()>>>(src, dst, sk, dk, outer, dim_sz, inner, log_mode);
        return (int)cudaGetLastError();
    }
    int g = (int)(n_out > 65535 ? 65535 : n_out);
    if (use_f64) k_softmax<double><<<g, 256, 0, st()>>>(src, dst, sk, dk, outer, dim_sz, inner, log_mode);
    else         k_softmax<float><<<g, 256, 0, st()>>>(src, dst, sk, dk, outer, dim_sz, inner, log_mode);
    return (int)cudaGetLastError();
}

// ---- 6b. Multi-block parallel whole-tensor reduction (stage 1 -> partials, stage 2 -> final) ----
template<typename T>
__global__ void k_reduce_all_stage1(const void* src, T* part_v, int64_t* part_i, int sk, int op, int64_t n) {
    __shared__ T sm_v[256];
    __shared__ int64_t sm_i[256];
    int tid = threadIdx.x;
    T acc = (op == 0 || op == 1 || op == 6) ? (T)0 : (op == 7 ? (T)1 : (op == 2 || op == 4 ? (T)(-INFINITY) : (T)INFINITY));
    int64_t best_i = -1;
    for (int64_t i = (int64_t)blockIdx.x * 256 + tid; i < n; i += (int64_t)gridDim.x * 256) {
        T v = load_t<T>(src, i, sk);
        if (op == 0 || op == 1) acc += v;
        else if (op == 2 || op == 4) { if (better_ext_t(v, i, acc, best_i, true)) { acc = v; best_i = i; } }
        else if (op == 3 || op == 5) { if (better_ext_t(v, i, acc, best_i, false)) { acc = v; best_i = i; } }
        else if (op == 6) { if (v != (T)0) acc = (T)1; }
        else if (op == 7) { if (v == (T)0) acc = (T)0; }
    }
    sm_v[tid] = acc;
    sm_i[tid] = best_i;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            T ov = sm_v[tid + stride];
            int64_t oi = sm_i[tid + stride];
            if (op == 0 || op == 1) sm_v[tid] += ov;
            else if (op == 2 || op == 4) { if (better_ext_t(ov, oi, sm_v[tid], sm_i[tid], true)) { sm_v[tid] = ov; sm_i[tid] = oi; } }
            else if (op == 3 || op == 5) { if (better_ext_t(ov, oi, sm_v[tid], sm_i[tid], false)) { sm_v[tid] = ov; sm_i[tid] = oi; } }
            else if (op == 6) { if (ov != (T)0) sm_v[tid] = (T)1; }
            else if (op == 7) { if (ov == (T)0) sm_v[tid] = (T)0; }
        }
        __syncthreads();
    }
    if (tid == 0) {
        part_v[blockIdx.x] = sm_v[0];
        if (part_i) part_i[blockIdx.x] = sm_i[0];
    }
}

template<typename T>
__global__ void k_reduce_all_stage2(const T* part_v, const int64_t* part_i, void* out_val, int64_t* out_idx, int ok, int op, int nparts, int64_t total_n) {
    __shared__ T sm_v[256];
    __shared__ int64_t sm_i[256];
    int tid = threadIdx.x;
    T acc = (op == 0 || op == 1 || op == 6) ? (T)0 : (op == 7 ? (T)1 : (op == 2 || op == 4 ? (T)(-INFINITY) : (T)INFINITY));
    int64_t best_i = -1;
    if (tid < nparts) {
        acc = part_v[tid];
        best_i = part_i ? part_i[tid] : tid;
    }
    sm_v[tid] = acc;
    sm_i[tid] = best_i;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride && tid + stride < nparts) {
            T ov = sm_v[tid + stride];
            int64_t oi = sm_i[tid + stride];
            if (op == 0 || op == 1) sm_v[tid] += ov;
            else if (op == 2 || op == 4) { if (better_ext_t(ov, oi, sm_v[tid], sm_i[tid], true)) { sm_v[tid] = ov; sm_i[tid] = oi; } }
            else if (op == 3 || op == 5) { if (better_ext_t(ov, oi, sm_v[tid], sm_i[tid], false)) { sm_v[tid] = ov; sm_i[tid] = oi; } }
            else if (op == 6) { if (ov != (T)0) sm_v[tid] = (T)1; }
            else if (op == 7) { if (ov == (T)0) sm_v[tid] = (T)0; }
        }
        __syncthreads();
    }
    if (tid == 0) {
        T r = sm_v[0];
        if (op == 1 && total_n > 0) r /= (T)total_n;
        if (out_val) store_t<T>(out_val, 0, ok, r);
        if (out_idx) out_idx[0] = sm_i[0] < 0 ? 0 : sm_i[0];
    }
}

extern "C" int rtorch_reduce_all(const void* src, void* out_val, int64_t* out_idx, void* ws_v, int64_t* ws_i,
                                 int sk, int ok, int op, int64_t n, int nparts) {
    if (n == 0) return 0;
    const bool use_f64 = (sk == K_F64 || ok == K_F64 || sk == K_I64 || ok == K_I64);
    if (use_f64) {
        k_reduce_all_stage1<double><<<nparts, 256, 0, st()>>>(src, (double*)ws_v, ws_i, sk, op, n);
        k_reduce_all_stage2<double><<<1, 256, 0, st()>>>((const double*)ws_v, ws_i, out_val, out_idx, ok, op, nparts, n);
    } else {
        k_reduce_all_stage1<float><<<nparts, 256, 0, st()>>>(src, (float*)ws_v, ws_i, sk, op, n);
        k_reduce_all_stage2<float><<<1, 256, 0, st()>>>((const float*)ws_v, ws_i, out_val, out_idx, ok, op, nparts, n);
    }
    return (int)cudaGetLastError();
}

// ---- 8. LayerNorm along last dim (pure FP32 fast path for non-F64!) ----
template<typename T>
__global__ void k_layer_norm_t(const void* x, const void* w, const void* b, void* out,
                               int kind, int64_t outer, int64_t norm_sz, T eps) {
    for (int64_t r = blockIdx.x; r < outer; r += gridDim.x) {
        __shared__ T sm[256];
        int tid = threadIdx.x;
        T s = (T)0;
        for (int64_t j = tid; j < norm_sz; j += 256) s += load_t<T>(x, r * norm_sz + j, kind);
        sm[tid] = s; __syncthreads();
        for (int k = 128; k > 0; k >>= 1) { if (tid < k) sm[tid] += sm[tid + k]; __syncthreads(); }
        T mean = sm[0] / (T)norm_sz;
        T v = (T)0;
        for (int64_t j = tid; j < norm_sz; j += 256) {
            T d = load_t<T>(x, r * norm_sz + j, kind) - mean;
            v += d * d;
        }
        sm[tid] = v; __syncthreads();
        for (int k = 128; k > 0; k >>= 1) { if (tid < k) sm[tid] += sm[tid + k]; __syncthreads(); }
        T inv = (T)1 / sqrt(sm[0] / (T)norm_sz + eps);
        for (int64_t j = tid; j < norm_sz; j += 256) {
            T val = (load_t<T>(x, r * norm_sz + j, kind) - mean) * inv;
            if (w) val *= load_t<T>(w, j, kind);
            if (b) val += load_t<T>(b, j, kind);
            store_t<T>(out, r * norm_sz + j, kind, val);
        }
    }
}

extern "C" int rtorch_layer_norm(const void* x, const void* w, const void* b, void* out,
                                 int kind, int64_t outer, int64_t norm_sz, double eps) {
    if (outer == 0) return 0;
    int g = (int)(outer > 65535 ? 65535 : outer);
    if (kind == K_F64) {
        k_layer_norm_t<double><<<g, 256, 0, st()>>>(x, w, b, out, kind, outer, norm_sz, eps);
    } else {
        k_layer_norm_t<float><<<g, 256, 0, st()>>>(x, w, b, out, kind, outer, norm_sz, (float)eps);
    }
    return (int)cudaGetLastError();
}

// ---- 9. Parallel 1D Cumsum + N-D Cumsum + Cumprod (FP32 fast path for non-F64) ----
template<typename T, bool IS_INT>
__global__ void k_cumsum_blocks(const void* src, void* dst, void* block_sums, int sk, int dk, int64_t n) {
    __shared__ T sm[256];
    int tid = threadIdx.x;
    int64_t base = (int64_t)blockIdx.x * 256;
    int64_t idx = base + tid;
    T v = (T)0;
    if (idx < n) {
        if constexpr (IS_INT) v = (T)load_as_i64(src, idx, sk);
        else v = load_t<T>(src, idx, sk);
    }
    sm[tid] = v;
    __syncthreads();
    for (int off = 1; off < 256; off <<= 1) {
        T t = (tid >= off) ? sm[tid - off] : (T)0;
        __syncthreads();
        sm[tid] += t;
        __syncthreads();
    }
    if (idx < n) {
        if constexpr (IS_INT) store_from_i64(dst, idx, dk, (int64_t)sm[tid]);
        else store_t<T>(dst, idx, dk, sm[tid]);
    }
    if (block_sums && tid == 255) {
        if constexpr (IS_INT) store_from_i64(block_sums, blockIdx.x, dk, (int64_t)sm[255]);
        else store_t<T>(block_sums, blockIdx.x, dk, sm[255]);
    }
}

template<typename T, bool IS_INT>
__global__ void k_cumsum_add_offsets(void* dst, const void* scanned_sums, int dk, int64_t n) {
    int64_t b = blockIdx.x + 1;
    int64_t idx = b * 256 + threadIdx.x;
    if (idx >= n) return;
    if constexpr (IS_INT) {
        int64_t add = load_as_i64(scanned_sums, b - 1, dk);
        int64_t cur = load_as_i64(dst, idx, dk);
        store_from_i64(dst, idx, dk, cur + add);
    } else {
        T add = load_t<T>(scanned_sums, b - 1, dk);
        T cur = load_t<T>(dst, idx, dk);
        store_t<T>(dst, idx, dk, cur + add);
    }
}

extern "C" int rtorch_cumsum_blocks(const void* src, void* dst, void* block_sums, int sk, int dk, int64_t n) {
    if (n == 0) return 0;
    int blocks = (int)((n + 255) / 256);
    if (dk == K_U8 || dk == K_I8 || dk == K_I16 || dk == K_I32 || dk == K_I64 || dk == K_BOOL) {
        k_cumsum_blocks<int64_t, true><<<blocks, 256, 0, st()>>>(src, dst, block_sums, sk, dk, n);
    } else if (sk == K_F64 || dk == K_F64) {
        k_cumsum_blocks<double, false><<<blocks, 256, 0, st()>>>(src, dst, block_sums, sk, dk, n);
    } else {
        k_cumsum_blocks<float, false><<<blocks, 256, 0, st()>>>(src, dst, block_sums, sk, dk, n);
    }
    return (int)cudaGetLastError();
}

extern "C" int rtorch_cumsum_add_offsets(void* dst, const void* scanned_sums, int dk, int64_t n) {
    int blocks = (int)((n + 255) / 256);
    if (blocks <= 1) return 0;
    if (dk == K_U8 || dk == K_I8 || dk == K_I16 || dk == K_I32 || dk == K_I64 || dk == K_BOOL) {
        k_cumsum_add_offsets<int64_t, true><<<blocks - 1, 256, 0, st()>>>(dst, scanned_sums, dk, n);
    } else if (dk == K_F64) {
        k_cumsum_add_offsets<double, false><<<blocks - 1, 256, 0, st()>>>(dst, scanned_sums, dk, n);
    } else {
        k_cumsum_add_offsets<float, false><<<blocks - 1, 256, 0, st()>>>(dst, scanned_sums, dk, n);
    }
    return (int)cudaGetLastError();
}

__global__ void k_cumsum_dim(const void* src, void* dst, int sk, int dk, int64_t outer, int64_t dim_sz, int64_t inner) {
    const bool use_f64 = (sk == K_F64 || dk == K_F64);
    int64_t n_out = outer * inner;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; idx < n_out; idx += (int64_t)gridDim.x * blockDim.x) {
        int64_t o = idx / inner, inn = idx % inner;
        int64_t base = o * dim_sz * inner + inn;
        if (is_int_kind(dk)) {
            int64_t acc = 0;
            for (int64_t k = 0; k < dim_sz; ++k) {
                acc += load_as_i64(src, base + k * inner, sk);
                store_from_i64(dst, base + k * inner, dk, acc);
            }
        } else if (use_f64) {
            double acc = 0.0;
            for (int64_t k = 0; k < dim_sz; ++k) {
                acc += load_as_f64(src, base + k * inner, sk);
                store_from_f64(dst, base + k * inner, dk, acc);
            }
        } else {
            float acc = 0.0f;
            for (int64_t k = 0; k < dim_sz; ++k) {
                acc += load_as_f32(src, base + k * inner, sk);
                store_from_f32(dst, base + k * inner, dk, acc);
            }
        }
    }
}

extern "C" int rtorch_cumsum_dim(const void* src, void* dst, int sk, int dk, int64_t outer, int64_t dim_sz, int64_t inner) {
    int64_t n_out = outer * inner;
    if (n_out == 0 || dim_sz == 0) return 0;
    k_cumsum_dim<<<grid_n(n_out), 256, 0, st()>>>(src, dst, sk, dk, outer, dim_sz, inner);
    return (int)cudaGetLastError();
}

__global__ void k_cumprod_dim(const void* src, void* dst, int sk, int dk, int64_t outer, int64_t dim_sz, int64_t inner) {
    const bool use_f64 = (sk == K_F64 || dk == K_F64);
    int64_t n_out = outer * inner;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; idx < n_out; idx += (int64_t)gridDim.x * blockDim.x) {
        int64_t o = idx / inner, inn = idx % inner;
        int64_t base = o * dim_sz * inner + inn;
        if (is_int_kind(dk)) {
            int64_t acc = 1;
            for (int64_t k = 0; k < dim_sz; ++k) {
                acc *= load_as_i64(src, base + k * inner, sk);
                store_from_i64(dst, base + k * inner, dk, acc);
            }
        } else if (use_f64) {
            double acc = 1.0;
            for (int64_t k = 0; k < dim_sz; ++k) {
                acc *= load_as_f64(src, base + k * inner, sk);
                store_from_f64(dst, base + k * inner, dk, acc);
            }
        } else {
            float acc = 1.0f;
            for (int64_t k = 0; k < dim_sz; ++k) {
                acc *= load_as_f32(src, base + k * inner, sk);
                store_from_f32(dst, base + k * inner, dk, acc);
            }
        }
    }
}

extern "C" int rtorch_cumprod_dim(const void* src, void* dst, int sk, int dk, int64_t outer, int64_t dim_sz, int64_t inner) {
    int64_t n_out = outer * inner;
    if (n_out == 0 || dim_sz == 0) return 0;
    k_cumprod_dim<<<grid_n(n_out), 256, 0, st()>>>(src, dst, sk, dk, outer, dim_sz, inner);
    return (int)cudaGetLastError();
}

// ---- 10. TopK along last dim (FP32 fast path for small K + 4-pass 8-bit Radix for arbitrary K) ----
template<typename T>
__global__ void k_topk_last_smallk_t(const void* src, void* out_v, int64_t* out_i,
                                     int kind, int64_t outer, int64_t dim_sz, int64_t k, int largest) {
    for (int64_t row = blockIdx.x; row < outer; row += gridDim.x) {
        __shared__ T sm_v[256];
        __shared__ int64_t sm_i[256];
        int tid = threadIdx.x;
        const int64_t base = row * dim_sz;
        for (int64_t pick = 0; pick < k; ++pick) {
            T best_v = largest ? (T)(-INFINITY) : (T)INFINITY;
            int64_t best_idx = -1;
            for (int64_t j = tid; j < dim_sz; j += 256) {
                bool used = false;
                for (int64_t p = 0; p < pick; ++p) {
                    if (out_i[row * k + p] == j) { used = true; break; }
                }
                if (used) continue;
                T v = load_t<T>(src, base + j, kind);
                bool better = better_ext_t(v, j, best_v, best_idx, largest != 0);
                if (better) { best_v = v; best_idx = j; }
            }
            sm_v[tid] = best_v;
            sm_i[tid] = best_idx;
            __syncthreads();
            for (int s = 128; s > 0; s >>= 1) {
                if (tid < s) {
                    T ov = sm_v[tid + s];
                    int64_t oi = sm_i[tid + s];
                    if (better_ext_t(ov, oi, sm_v[tid], sm_i[tid], largest != 0)) {
                        sm_v[tid] = ov;
                        sm_i[tid] = oi;
                    }
                }
                __syncthreads();
            }
            if (tid == 0) {
                store_t<T>(out_v, row * k + pick, kind, sm_v[0]);
                out_i[row * k + pick] = sm_i[0];
            }
            __syncthreads();
        }
    }
}

extern "C" int rtorch_topk_last_smallk(const void* src, void* out_v, int64_t* out_i,
                                       int kind, int64_t outer, int64_t dim_sz, int64_t k, int largest) {
    if (outer == 0 || k == 0) return 0;
    int g = (int)(outer > 65535 ? 65535 : outer);
    if (kind == K_F64) {
        k_topk_last_smallk_t<double><<<g, 256, 0, st()>>>(src, out_v, out_i, kind, outer, dim_sz, k, largest);
    } else {
        k_topk_last_smallk_t<float><<<g, 256, 0, st()>>>(src, out_v, out_i, kind, outer, dim_sz, k, largest);
    }
    return (int)cudaGetLastError();
}

// Fast GPU 4-pass 8-bit radix top-k along last dim for arbitrary k (unsorted, exact ties to lowest index).
__device__ __forceinline__ uint32_t f32_to_ord_key(float v, int largest) {
    uint32_t ord;
    if (isnan(v)) {
        ord = 0xFFFFFFFFu;
    } else {
        if (v == 0.0f) v = 0.0f;
        uint32_t u = __float_as_uint(v);
        ord = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    }
    return largest ? ord : ~ord;
}

__global__ void k_topk_last_radix(const void* src, void* out_v, int64_t* out_i,
                                  int kind, int64_t outer, int64_t dim_sz, int64_t k, int largest) {
    __shared__ uint32_t hist[256];
    __shared__ uint32_t sh_prefix;
    __shared__ uint32_t sh_rem;
    __shared__ uint32_t sh_out_pos;
    __shared__ uint32_t sh_eq_pos;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    for (int64_t row = blockIdx.x; row < outer; row += gridDim.x) {
        const int64_t base = row * dim_sz;
        uint32_t prefix = 0u;
        uint32_t mask = 0u;
        uint32_t rem = (uint32_t)k;
        for (int pass = 0; pass < 4; ++pass) {
            int shift = 24 - pass * 8;
            hist[tid] = 0u;
            __syncthreads();
            for (int64_t j = tid; j < dim_sz; j += 256) {
                uint32_t key = f32_to_ord_key(load_as_f32(src, base + j, kind), largest);
                if ((key & mask) == prefix) {
                    atomicAdd(&hist[(key >> shift) & 0xFFu], 1u);
                }
            }
            __syncthreads();
            if (tid == 0) {
                uint32_t r = rem;
                for (int b = 255; b >= 0; --b) {
                    uint32_t c = hist[b];
                    if (r <= c) {
                        sh_prefix = prefix | ((uint32_t)b << shift);
                        sh_rem = r;
                        break;
                    }
                    r -= c;
                }
            }
            __syncthreads();
            prefix = sh_prefix;
            rem = sh_rem;
            mask |= (0xFFu << shift);
        }
        uint32_t thresh = prefix;
        uint32_t eq_need = rem;
        uint32_t n_gt = (uint32_t)k - eq_need;
        if (tid == 0) {
            sh_out_pos = 0u;
            sh_eq_pos = 0u;
        }
        __syncthreads();
        // 1. Emit all strictly better elements (key > thresh) into [0, n_gt)
        for (int64_t j = tid; j < dim_sz; j += 256) {
            float v = load_as_f32(src, base + j, kind);
            uint32_t key = f32_to_ord_key(v, largest);
            if (key > thresh) {
                uint32_t p = atomicAdd(&sh_out_pos, 1u);
                store_from_f32(out_v, row * k + p, kind, v);
                out_i[row * k + p] = j;
            }
        }
        __syncthreads();
        // 2. Emit lowest-index tie elements (key == thresh) into [n_gt, k)
        for (int64_t c0 = 0; c0 < dim_sz && sh_eq_pos < eq_need; c0 += 256) {
            int64_t j = c0 + tid;
            float v = 0.0f;
            uint32_t match = 0u;
            if (j < dim_sz) {
                v = load_as_f32(src, base + j, kind);
                if (f32_to_ord_key(v, largest) == thresh) match = 1u;
            }
            unsigned ballot = __ballot_sync(0xFFFFFFFFu, match != 0u);
            uint32_t w_rank = __popc(ballot & ((1u << lane) - 1u));
            if (lane == 31) hist[wid] = w_rank + match;
            __syncthreads();
            uint32_t w_off = 0u;
            for (int w = 0; w < wid; ++w) w_off += hist[w];
            uint32_t rank = sh_eq_pos + w_off + w_rank;
            if (match && rank < eq_need) {
                uint32_t p = n_gt + rank;
                store_from_f32(out_v, row * k + p, kind, v);
                out_i[row * k + p] = j;
            }
            __syncthreads();
            if (tid == 0) {
                uint32_t tot = 0u;
                for (int w = 0; w < 8; ++w) tot += hist[w];
                sh_eq_pos += tot;
            }
            __syncthreads();
        }
    }
}

extern "C" int rtorch_topk_last_radix(const void* src, void* out_v, int64_t* out_i,
                                      int kind, int64_t outer, int64_t dim_sz, int64_t k, int largest) {
    if (outer == 0 || k == 0) return 0;
    int g = (int)(outer > 65535 ? 65535 : outer);
    k_topk_last_radix<<<g, 256, 0, st()>>>(src, out_v, out_i, kind, outer, dim_sz, k, largest);
    return (int)cudaGetLastError();
}

// ---- 11. cuBLAS GEMM & Strided Batched GEMM ----
// Row-major C [B, M, N] = A [B, M, K] @ B_mat [B, K, N]
// Equivalent to column-major C^T [N, M] = B_mat^T [N, K] @ A^T [K, M]
static cudaDataType_t to_cuda_dt(int kind) {
    switch (kind) {
        case K_F16:  return CUDA_R_16F;
        case K_BF16: return CUDA_R_16BF;
        case K_F32:  return CUDA_R_32F;
        case K_F64:  return CUDA_R_64F;
        default:     return CUDA_R_32F;
    }
}

extern "C" int rtorch_gemm_batched(
    const void* a, int trans_a, int64_t lda, int64_t stride_a,
    const void* b, int trans_b, int64_t ldb, int64_t stride_b,
    void* c, int64_t ldc, int64_t stride_c,
    int64_t m, int64_t n, int64_t k, int64_t batch, int kind)
{
    if (m == 0 || n == 0 || k == 0 || batch == 0) return 0;
    cublasHandle_t h = (cublasHandle_t)rs_cublas_handle();
    cublasOperation_t op_b = trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasOperation_t op_a = trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;
    cudaDataType_t dt = to_cuda_dt(kind);

    if (kind == K_F64) {
        double alpha = 1.0, beta = 0.0;
        cublasStatus_t rc;
        if (batch == 1) {
            rc = cublasGemmEx(h, op_b, op_a, (int)n, (int)m, (int)k,
                              &alpha, b, dt, (int)ldb, a, dt, (int)lda,
                              &beta, c, dt, (int)ldc, CUBLAS_COMPUTE_64F, CUBLAS_GEMM_DEFAULT);
        } else {
            rc = cublasGemmStridedBatchedEx(h, op_b, op_a, (int)n, (int)m, (int)k,
                                            &alpha, b, dt, (int)ldb, stride_b,
                                            a, dt, (int)lda, stride_a,
                                            &beta, c, dt, (int)ldc, stride_c,
                                            (int)batch, CUBLAS_COMPUTE_64F, CUBLAS_GEMM_DEFAULT);
        }
        return (int)rc;
    }

    float alpha = 1.f, beta = 0.f;
    cublasComputeType_t ct = (kind == K_F32 && rs_tf32_enabled())
                                 ? CUBLAS_COMPUTE_32F_FAST_TF32
                                 : CUBLAS_COMPUTE_32F;
    cublasStatus_t rc;
    if (batch == 1) {
        rc = cublasGemmEx(h, op_b, op_a, (int)n, (int)m, (int)k,
                          &alpha, b, dt, (int)ldb, a, dt, (int)lda,
                          &beta, c, dt, (int)ldc, ct, CUBLAS_GEMM_DEFAULT);
    } else {
        rc = cublasGemmStridedBatchedEx(h, op_b, op_a, (int)n, (int)m, (int)k,
                                        &alpha, b, dt, (int)ldb, stride_b,
                                        a, dt, (int)lda, stride_a,
                                        &beta, c, dt, (int)ldc, stride_c,
                                        (int)batch, ct, CUBLAS_GEMM_DEFAULT);
    }
    return (int)rc;
}
