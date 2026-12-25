#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cmath>

namespace fr_train {

// ---------------------------------------------------------------------------
// Portable SM75..SM120 FP16 / BF16 <-> FP32 conversion helpers
// ---------------------------------------------------------------------------
template <typename T>
__device__ __forceinline__ float to_f32(T v);

template <>
__device__ __forceinline__ float to_f32<__half>(__half v) {
    return __half2float(v);
}

template <>
__device__ __forceinline__ float to_f32<__nv_bfloat16>(__nv_bfloat16 v) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    return __bfloat162float(v);
#else
    uint16_t raw = *reinterpret_cast<const uint16_t*>(&v);
    uint32_t u = static_cast<uint32_t>(raw) << 16;
    return __uint_as_float(u);
#endif
}

template <typename T>
__device__ __forceinline__ T from_f32(float f);

template <>
__device__ __forceinline__ __half from_f32<__half>(float f) {
    return __float2half_rn(f);
}

template <>
__device__ __forceinline__ __nv_bfloat16 from_f32<__nv_bfloat16>(float f) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    return __float2bfloat16_rn(f);
#else
    uint32_t u = __float_as_uint(f);
    uint32_t abs_u = u & 0x7fffffffu;
    uint16_t raw;
    if (abs_u > 0x7f800000u) {
        raw = static_cast<uint16_t>((u >> 16) | 0x0040u);
    } else {
        uint32_t lsb = (u >> 16) & 1u;
        uint32_t rb = 0x7fffu + lsb;
        raw = static_cast<uint16_t>((u + rb) >> 16);
    }
    __nv_bfloat16 out;
    *reinterpret_cast<uint16_t*>(&out) = raw;
    return out;
#endif
}

// Vectorized 2-element (4-byte), 4-element (8-byte), and 8-element (16-byte) load/store helpers
template <typename T>
struct alignas(4) Vec2 {
    T v[2];
};

template <typename T>
struct alignas(8) Vec4 {
    T v[4];
};

// N elements per lane (N = C / 32): Vec4 at C = 128, 2 elements at C = 64, 6 at C = 192
template <typename T, int N>
struct alignas((N & (N - 1)) == 0 ? sizeof(T) * N : 2 * sizeof(T)) VecN {
    T v[N];
};

template <typename T>
struct alignas(16) Vec8 {
    T v[8];
};

// SM86-only streaming (.cs) global memory helpers (avoids thrashing 5 MiB L2 on RTX 3080;
// compiles to standard vectorized ld/st on SM75/SM80/SM89/SM120 for zero regression).
template <typename T>
__device__ __forceinline__ Vec2<T> ld_vec2_cs(const T* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 860)
    uint32_t u;
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(u) : "l"(ptr));
    Vec2<T> out;
    *reinterpret_cast<uint32_t*>(&out) = u;
    return out;
#else
    return *reinterpret_cast<const Vec2<T>*>(ptr);
#endif
}

template <typename T>
__device__ __forceinline__ void st_vec2_cs(T* ptr, const Vec2<T>& val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 860)
    uint32_t u = *reinterpret_cast<const uint32_t*>(&val);
    asm volatile("st.global.cs.u32 [%0], %1;" :: "l"(ptr), "r"(u));
#else
    *reinterpret_cast<Vec2<T>*>(ptr) = val;
#endif
}

template <typename T>
__device__ __forceinline__ Vec4<T> ld_vec4_cs(const T* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 860)
    uint2 u;
    asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];" : "=r"(u.x), "=r"(u.y) : "l"(ptr));
    Vec4<T> out;
    *reinterpret_cast<uint2*>(&out) = u;
    return out;
#else
    return *reinterpret_cast<const Vec4<T>*>(ptr);
#endif
}

template <typename T>
__device__ __forceinline__ void st_vec4_cs(T* ptr, const Vec4<T>& val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 860)
    uint2 u = *reinterpret_cast<const uint2*>(&val);
    asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};" :: "l"(ptr), "r"(u.x), "r"(u.y));
#else
    *reinterpret_cast<Vec4<T>*>(ptr) = val;
#endif
}

template <typename T>
__device__ __forceinline__ Vec8<T> ld_vec8_cs(const T* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 860)
    uint4 u;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(u.x), "=r"(u.y), "=r"(u.z), "=r"(u.w) : "l"(ptr));
    Vec8<T> out;
    *reinterpret_cast<uint4*>(&out) = u;
    return out;
#else
    return *reinterpret_cast<const Vec8<T>*>(ptr);
#endif
}

template <typename T>
__device__ __forceinline__ void st_vec8_cs(T* ptr, const Vec8<T>& val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 860)
    uint4 u = *reinterpret_cast<const uint4*>(&val);
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(ptr), "r"(u.x), "r"(u.y), "r"(u.z), "r"(u.w));
#else
    *reinterpret_cast<Vec8<T>*>(ptr) = val;
#endif
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float halfwarp_sum(float v) {
    const unsigned mask = ((threadIdx.x & 16) == 0) ? 0x0000ffffu : 0xffff0000u;
    v += __shfl_xor_sync(mask, v, 8);
    v += __shfl_xor_sync(mask, v, 4);
    v += __shfl_xor_sync(mask, v, 2);
    v += __shfl_xor_sync(mask, v, 1);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
    }
    return v;
}

// Exact GELU (approximate="none") and derivative in FP32
__device__ __forceinline__ float gelu_f32(float x) {
    constexpr float SQRT1_2 = 0.70710678118654752440f;
    return 0.5f * x * (1.0f + erff(x * SQRT1_2));
}

__device__ __forceinline__ float gelu_bwd_f32(float x) {
    constexpr float SQRT1_2 = 0.70710678118654752440f;
    constexpr float INV_SQRT_2PI = 0.39894228040143267794f;
    float cdf = 0.5f * (1.0f + erff(x * SQRT1_2));
    float pdf = INV_SQRT_2PI * expf(-0.5f * x * x);
    return cdf + x * pdf;
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// ---------------------------------------------------------------------------
// Exact reflection index matching _mirror_pad_bhwc(x, pt, pb, pl, pr)
// ---------------------------------------------------------------------------
__device__ __forceinline__ int mirror_idx(int p, int N, int p0, int p1) {
    if (p < p0) {
        return (N > p0) ? (p0 - p) : 0;
    }
    if (p < p0 + N) {
        return p - p0;
    }
    int k = p - (p0 + N);
    return (N > p1) ? (N - 2 - k) : (N - 1);
}

// Zero-stack register-only inverse for all normal N > max(p0, p1) (at most 3 images).
// Avoids local/stack memory completely across SM75..SM120!
struct MirrorImgs {
    int p0, p1, p2;
    int cnt;
    __device__ __forceinline__ int get(int i) const {
        return (i == 0) ? p0 : ((i == 1) ? p1 : p2);
    }
};

__device__ __forceinline__ MirrorImgs mirror_inverse_fast(int r, int N, int p0, int p1) {
    MirrorImgs m;
    m.p0 = 0; m.p1 = 0; m.p2 = 0;
    int c = 0;
    if (p0 > 0 && r >= 1 && r <= p0) {
        m.p0 = p0 - r;
        c = 1;
    }
    {
        int mid = r + p0;
        if (c == 0) m.p0 = mid;
        else m.p1 = mid;
        ++c;
    }
    if (p1 > 0 && r >= N - 1 - p1 && r <= N - 2) {
        int hi = p0 + 2 * N - 2 - r;
        if (c == 1) m.p1 = hi;
        else m.p2 = hi;
        ++c;
    }
    m.cnt = c;
    return m;
}

}  // namespace fr_train
