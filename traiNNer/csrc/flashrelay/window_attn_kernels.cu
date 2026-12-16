// Window attention for 64-token windows at head dim 32 (FlashRelay's 8x8 near windows), forward and backward.
//
// q, k, v, o: [NW, 64, 32] contiguous BF16/FP16, no mask. One CTA (4 warps, 16 query rows each) per window: the whole
// 64 x 64 score tile lives in registers, so the softmax is exact (no online rescaling) and the backward needs no
// atomics or dq accumulation buffer. lse is kept in the log2 domain (only these kernels read it).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include "common.cuh"
#include "tc_common.cuh"

namespace fr_train {
namespace {
using namespace tc;

constexpr int WL = 64;   // tokens per window
constexpr int WD = 32;   // head dim
constexpr int DP = 40;   // padded smem row for [64][32] tiles
constexpr int LP = 72;   // padded smem row for [64][64] tiles

template <typename T>
__device__ __forceinline__ void load_tile(T* dst, const T* __restrict__ src, int tid) {
    // [64][32] -> smem [64][DP], 128 threads x 2 uint4
#pragma unroll
    for (int j = 0; j < 2; j++) {
        const int i = tid + 128 * j, r = i >> 2, c = (i & 3) * 8;
        *reinterpret_cast<uint4*>(dst + r * DP + c) = *reinterpret_cast<const uint4*>(src + r * WD + c);
    }
}

// s[8][4] = Q_w (16 x 32) K^T (32 x 64) for warp rows r0 .. r0 + 15
template <typename T>
__device__ __forceinline__ void qk16(float (&s)[8][4], const T* qs, const T* ks, int r0, int lane) {
#pragma unroll
    for (int j = 0; j < 8; j++) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
#pragma unroll
    for (int kk = 0; kk < 2; kk++) {
        uint32_t a[4];
        ldsm_x4(a, qs + (r0 + (lane & 15)) * DP + kk * 16 + (lane >> 4) * 8);
#pragma unroll
        for (int np = 0; np < 4; np++) {
            uint32_t b[4];
            ldsm_x4(b, ks + (np * 16 + (lane & 7) + ((lane >> 4) << 3)) * DP + kk * 16 + ((lane >> 3) & 1) * 8);
            mma16816<MmaType<T>::bf16>(s[2 * np], a, b[0], b[1]);
            mma16816<MmaType<T>::bf16>(s[2 * np + 1], a, b[2], b[3]);
        }
    }
}

// out[4][4] += A (16 x 64, from score-layout registers) x B (64 x 32, smem [64][DP], k = rows)
template <typename T>
__device__ __forceinline__ void pv16(float (&out)[4][4], const float (&p)[8][4], const T* vs, int lane) {
#pragma unroll
    for (int kk = 0; kk < 4; kk++) {
        uint32_t a[4];
        a[0] = pack2<T>(p[2 * kk][0], p[2 * kk][1]);
        a[1] = pack2<T>(p[2 * kk][2], p[2 * kk][3]);
        a[2] = pack2<T>(p[2 * kk + 1][0], p[2 * kk + 1][1]);
        a[3] = pack2<T>(p[2 * kk + 1][2], p[2 * kk + 1][3]);
#pragma unroll
        for (int np = 0; np < 2; np++) {
            uint32_t b[4];
            ldsm_x4_t(b, vs + (kk * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * DP + np * 16 + (lane >> 4) * 8);
            mma16816<MmaType<T>::bf16>(out[2 * np], a, b[0], b[1]);
            mma16816<MmaType<T>::bf16>(out[2 * np + 1], a, b[2], b[3]);
        }
    }
}

// out[4][4] = A^T (rows m0 .. m0 + 15 of the transposed [64][LP] smem tile) x B ([64][DP] smem, k = rows)
template <typename T>
__device__ __forceinline__ void tn16(float (&out)[4][4], const T* as, const T* bs, int m0, int lane) {
#pragma unroll
    for (int j = 0; j < 4; j++) out[j][0] = out[j][1] = out[j][2] = out[j][3] = 0.f;
#pragma unroll
    for (int kk = 0; kk < 4; kk++) {
        uint32_t a[4];
        ldsm_x4_t(a, as + (kk * 16 + (lane & 7) + (lane >> 4) * 8) * LP + m0 + ((lane >> 3) & 1) * 8);
#pragma unroll
        for (int np = 0; np < 2; np++) {
            uint32_t b[4];
            ldsm_x4_t(b, bs + (kk * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * DP + np * 16 + (lane >> 4) * 8);
            mma16816<MmaType<T>::bf16>(out[2 * np], a, b[0], b[1]);
            mma16816<MmaType<T>::bf16>(out[2 * np + 1], a, b[2], b[3]);
        }
    }
}

template <typename T>
__device__ __forceinline__ void store16(T* __restrict__ dst, const float (&o)[4][4], int r0, int lane, float s0, float s1) {
    const int g = lane >> 2, t4 = lane & 3;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const int c = j * 8 + 2 * t4;
        *reinterpret_cast<uint32_t*>(dst + (r0 + g) * WD + c) = pack2<T>(o[j][0] * s0, o[j][1] * s0);
        *reinterpret_cast<uint32_t*>(dst + (r0 + g + 8) * WD + c) = pack2<T>(o[j][2] * s1, o[j][3] * s1);
    }
}

template <typename T>
__global__ void __launch_bounds__(128) win64_fwd_kernel(const T* __restrict__ q, const T* __restrict__ k,
                                                       const T* __restrict__ v, T* __restrict__ o,
                                                       float* __restrict__ lse, float sl2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ __align__(16) T qs[WL * DP];
    __shared__ __align__(16) T ks[WL * DP];
    __shared__ __align__(16) T vs[WL * DP];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int64_t base = static_cast<int64_t>(blockIdx.x) * WL * WD;
    load_tile(qs, q + base, tid);
    load_tile(ks, k + base, tid);
    load_tile(vs, v + base, tid);
    __syncthreads();
    const int r0 = warp * 16;
    float s[8][4];
    qk16(s, qs, ks, r0, lane);
    float m0 = -INFINITY, m1 = -INFINITY;
#pragma unroll
    for (int j = 0; j < 8; j++) m0 = fmaxf(m0, fmaxf(s[j][0], s[j][1])), m1 = fmaxf(m1, fmaxf(s[j][2], s[j][3]));
    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 1));
    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 2));
    m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 1));
    m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 2));
    const float b0 = m0 * sl2, b1 = m1 * sl2;
    float l0 = 0.f, l1 = 0.f;
#pragma unroll
    for (int j = 0; j < 8; j++) {
        s[j][0] = exp2f(fmaf(s[j][0], sl2, -b0));
        s[j][1] = exp2f(fmaf(s[j][1], sl2, -b0));
        s[j][2] = exp2f(fmaf(s[j][2], sl2, -b1));
        s[j][3] = exp2f(fmaf(s[j][3], sl2, -b1));
        l0 += s[j][0] + s[j][1];
        l1 += s[j][2] + s[j][3];
    }
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    float out[4][4];
#pragma unroll
    for (int j = 0; j < 4; j++) out[j][0] = out[j][1] = out[j][2] = out[j][3] = 0.f;
    pv16(out, s, vs, lane);
    store16(o + base, out, r0, lane, 1.f / l0, 1.f / l1);
    if ((lane & 3) == 0) {
        const int g = lane >> 2;
        lse[static_cast<int64_t>(blockIdx.x) * WL + r0 + g] = b0 + __log2f(l0);
        lse[static_cast<int64_t>(blockIdx.x) * WL + r0 + g + 8] = b1 + __log2f(l1);
    }
#endif
}

template <typename T>
__global__ void __launch_bounds__(128) win64_bwd_kernel(const T* __restrict__ q, const T* __restrict__ k,
                                                       const T* __restrict__ v, const T* __restrict__ o,
                                                       const T* __restrict__ dout, const float* __restrict__ lse,
                                                       T* __restrict__ dq, T* __restrict__ dk, T* __restrict__ dv,
                                                       float sl2, float scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ __align__(16) T qs[WL * DP];
    __shared__ __align__(16) T ks[WL * DP];
    __shared__ __align__(16) T vs[WL * DP];
    __shared__ __align__(16) T dos[WL * DP];
    __shared__ __align__(16) T ps[WL * LP];
    __shared__ __align__(16) T dss[WL * LP];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 2, t4 = lane & 3;
    const int64_t base = static_cast<int64_t>(blockIdx.x) * WL * WD;
    load_tile(qs, q + base, tid);
    load_tile(ks, k + base, tid);
    load_tile(vs, v + base, tid);
    load_tile(dos, dout + base, tid);
    const int r0 = warp * 16;
    // D = rowsum(dO * O): two lanes per row
    float dsum;
    {
        const int r = r0 + (lane >> 1), c = (lane & 1) * 16;
        const T* po = o + base + r * WD + c;
        const T* pd = dout + base + r * WD + c;
        float acc = 0.f;
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const uint4 ov = *reinterpret_cast<const uint4*>(po + h * 8);
            const uint4 dv4 = *reinterpret_cast<const uint4*>(pd + h * 8);
            const T* a = reinterpret_cast<const T*>(&ov);
            const T* b = reinterpret_cast<const T*>(&dv4);
#pragma unroll
            for (int e = 0; e < 8; e++) acc = fmaf(to_f32<T>(a[e]), to_f32<T>(b[e]), acc);
        }
        dsum = acc + __shfl_xor_sync(0xffffffffu, acc, 1);
    }
    const float D0 = __shfl_sync(0xffffffffu, dsum, 2 * g), D1 = __shfl_sync(0xffffffffu, dsum, 2 * (g + 8));
    const float L0 = lse[static_cast<int64_t>(blockIdx.x) * WL + r0 + g];
    const float L1 = lse[static_cast<int64_t>(blockIdx.x) * WL + r0 + g + 8];
    __syncthreads();
    float p[8][4];
    qk16(p, qs, ks, r0, lane);
#pragma unroll
    for (int j = 0; j < 8; j++) {
        p[j][0] = exp2f(fmaf(p[j][0], sl2, -L0));
        p[j][1] = exp2f(fmaf(p[j][1], sl2, -L0));
        p[j][2] = exp2f(fmaf(p[j][2], sl2, -L1));
        p[j][3] = exp2f(fmaf(p[j][3], sl2, -L1));
        const int c = j * 8 + 2 * t4;
        *reinterpret_cast<uint32_t*>(ps + (r0 + g) * LP + c) = pack2<T>(p[j][0], p[j][1]);
        *reinterpret_cast<uint32_t*>(ps + (r0 + g + 8) * LP + c) = pack2<T>(p[j][2], p[j][3]);
    }
    // dP = dO V^T, then dS = P (dP - D)
    float ds[8][4];
    qk16(ds, dos, vs, r0, lane);
#pragma unroll
    for (int j = 0; j < 8; j++) {
        ds[j][0] = p[j][0] * (ds[j][0] - D0);
        ds[j][1] = p[j][1] * (ds[j][1] - D0);
        ds[j][2] = p[j][2] * (ds[j][2] - D1);
        ds[j][3] = p[j][3] * (ds[j][3] - D1);
        const int c = j * 8 + 2 * t4;
        *reinterpret_cast<uint32_t*>(dss + (r0 + g) * LP + c) = pack2<T>(ds[j][0], ds[j][1]);
        *reinterpret_cast<uint32_t*>(dss + (r0 + g + 8) * LP + c) = pack2<T>(ds[j][2], ds[j][3]);
    }
    // dQ = dS K * scale
    float acc[4][4];
#pragma unroll
    for (int j = 0; j < 4; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
    pv16(acc, ds, ks, lane);
    store16(dq + base, acc, r0, lane, scale, scale);
    __syncthreads();
    // dV = P^T dO, dK = dS^T Q * scale (this warp's 16 keys)
    tn16(acc, ps, dos, r0, lane);
    store16(dv + base, acc, r0, lane, 1.f, 1.f);
    tn16(acc, dss, qs, r0, lane);
    store16(dk + base, acc, r0, lane, scale, scale);
#endif
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor> win64_attn_fwd(const torch::Tensor& q, const torch::Tensor& k,
                                                        const torch::Tensor& v, double scale) {
    TORCH_CHECK(q.is_cuda() && q.is_contiguous() && k.is_contiguous() && v.is_contiguous(), "win64_attn: contiguous");
    TORCH_CHECK(q.size(-1) == WD && q.size(-2) == WL && k.sizes() == q.sizes() && v.sizes() == q.sizes(),
                "win64_attn: [..., 64, 32] q/k/v of one shape");
    TORCH_CHECK(q.scalar_type() == k.scalar_type() && q.scalar_type() == v.scalar_type() &&
                    (q.scalar_type() == torch::kBFloat16 || q.scalar_type() == torch::kHalf),
                "win64_attn: bf16/fp16");
    const int64_t nw = q.numel() / (WL * WD);
    auto o = torch::empty_like(q);
    auto lse = torch::empty({nw, WL}, q.options().dtype(torch::kFloat));
    if (nw == 0) return {o, lse};
    TORCH_CHECK(nw <= 0x7fffffff, "win64_attn: too many windows");
    const at::cuda::CUDAGuard guard(q.device());
    cudaStream_t s = at::cuda::getCurrentCUDAStream();
    const float sl2 = static_cast<float>(scale * 1.4426950408889634);
    if (q.scalar_type() == torch::kBFloat16) {
        using T = __nv_bfloat16;
        win64_fwd_kernel<T><<<static_cast<unsigned>(nw), 128, 0, s>>>(
            reinterpret_cast<const T*>(q.data_ptr()), reinterpret_cast<const T*>(k.data_ptr()),
            reinterpret_cast<const T*>(v.data_ptr()), reinterpret_cast<T*>(o.data_ptr()), lse.data_ptr<float>(), sl2);
    } else {
        using T = __half;
        win64_fwd_kernel<T><<<static_cast<unsigned>(nw), 128, 0, s>>>(
            reinterpret_cast<const T*>(q.data_ptr()), reinterpret_cast<const T*>(k.data_ptr()),
            reinterpret_cast<const T*>(v.data_ptr()), reinterpret_cast<T*>(o.data_ptr()), lse.data_ptr<float>(), sl2);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {o, lse};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> win64_attn_bwd(const torch::Tensor& dout, const torch::Tensor& q,
                                                                       const torch::Tensor& k, const torch::Tensor& v,
                                                                       const torch::Tensor& o, const torch::Tensor& lse,
                                                                       double scale) {
    TORCH_CHECK(dout.is_contiguous() && o.is_contiguous() && dout.sizes() == q.sizes() &&
                    dout.scalar_type() == q.scalar_type(),
                "win64_attn_bwd: dout must match q");
    const int64_t nw = q.numel() / (WL * WD);
    auto dq = torch::empty_like(q), dk = torch::empty_like(k), dv = torch::empty_like(v);
    if (nw == 0) return {dq, dk, dv};
    const at::cuda::CUDAGuard guard(q.device());
    cudaStream_t s = at::cuda::getCurrentCUDAStream();
    const float sl2 = static_cast<float>(scale * 1.4426950408889634);
    const float sc = static_cast<float>(scale);
#define FR_WIN_BWD(T)                                                                                               \
    win64_bwd_kernel<T><<<static_cast<unsigned>(nw), 128, 0, s>>>(                                                  \
        reinterpret_cast<const T*>(q.data_ptr()), reinterpret_cast<const T*>(k.data_ptr()),                         \
        reinterpret_cast<const T*>(v.data_ptr()), reinterpret_cast<const T*>(o.data_ptr()),                        \
        reinterpret_cast<const T*>(dout.data_ptr()), lse.data_ptr<float>(), reinterpret_cast<T*>(dq.data_ptr()),    \
        reinterpret_cast<T*>(dk.data_ptr()), reinterpret_cast<T*>(dv.data_ptr()), sl2, sc)
    if (q.scalar_type() == torch::kBFloat16) {
        FR_WIN_BWD(__nv_bfloat16);
    } else {
        FR_WIN_BWD(__half);
    }
#undef FR_WIN_BWD
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dq, dk, dv};
}

}  // namespace fr_train
