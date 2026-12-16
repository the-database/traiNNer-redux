// Tensor-core helpers (ldmatrix / mma.sync m16n8k16, SM80+) shared by the fused linear and window-attention kernels.
#pragma once
#include <cstdint>

#include "common.cuh"

namespace fr_train {
namespace tc {

template <typename T>
struct MmaType;
template <>
struct MmaType<__nv_bfloat16> {
    static constexpr bool bf16 = true;
};
template <>
struct MmaType<__half> {
    static constexpr bool bf16 = false;
};

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(smem_u32(p)));
#endif
}

__device__ __forceinline__ void ldsm_x4_t(uint32_t (&r)[4], const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(smem_u32(p)));
#endif
}

template <bool BF16>
__device__ __forceinline__ void mma16816(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (BF16) {
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
            "{%0,%1,%2,%3};\n"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    } else {
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
            "{%0,%1,%2,%3};\n"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    }
#endif
}

template <typename T>
__device__ __forceinline__ uint32_t pack2(float a, float b) {
    uint32_t l, h;
    if constexpr (MmaType<T>::bf16) {
        l = __bfloat16_as_ushort(from_f32<T>(a));
        h = __bfloat16_as_ushort(from_f32<T>(b));
    } else {
        l = __half_as_ushort(from_f32<T>(a));
        h = __half_as_ushort(from_f32<T>(b));
    }
    return l | (h << 16);
}

// halves of a packed pair as FP32, without taking addresses (keeps everything in registers)
template <typename T>
__device__ __forceinline__ float lo_f32(uint32_t v) {
    if constexpr (MmaType<T>::bf16) return __uint_as_float(v << 16);
    else return __half2float(__ushort_as_half(static_cast<unsigned short>(v & 0xffffu)));
}
template <typename T>
__device__ __forceinline__ float hi_f32(uint32_t v) {
    if constexpr (MmaType<T>::bf16) return __uint_as_float(v & 0xffff0000u);
    else return __half2float(__ushort_as_half(static_cast<unsigned short>(v >> 16)));
}

}  // namespace tc
}  // namespace fr_train
