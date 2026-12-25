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

namespace {

// Sum of [L, 32] over its rows (L a multiple of 64), by all 256 threads: thread tid holds channels (tid & 3) * 8 .. + 7.
template <typename T>
__device__ __forceinline__ void token_sum(float (&out)[8], const T* __restrict__ x, int L, int tid, float (&sm)[8][32]) {
    const int c = (tid & 3) * 8, w = tid >> 5, lane = tid & 31;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int r = tid >> 2; r < L; r += 64) {
        const Vec8<T> v = *reinterpret_cast<const Vec8<T>*>(x + static_cast<int64_t>(r) * 32 + c);
#pragma unroll
        for (int k = 0; k < 8; k++) acc[k] += to_f32(v.v[k]);
    }
#pragma unroll
    for (int k = 0; k < 8; k++) {
#pragma unroll
        for (int d = 4; d < 32; d *= 2) acc[k] += __shfl_xor_sync(0xffffffffu, acc[k], d);
        if (lane < 4) sm[w][c + k] = acc[k];
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < 8; k++) {
        out[k] = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++) out[k] += sm[i][c + k];
    }
}

// Block 2n: ko = k - mean(k) over head n's tokens. Block 2n + 1: the same for v, which also writes its mean to
// v_mean (forward) or adds dv_mean / L (backward).
template <typename T>
__global__ void center_kv_kernel(const T* __restrict__ k, const T* __restrict__ v, T* __restrict__ ko,
                                 T* __restrict__ vo, float* __restrict__ v_mean, const float* __restrict__ dv_mean,
                                 int L) {
    __shared__ float sm[8][32];
    const int tid = threadIdx.x, c = (tid & 3) * 8;
    const int64_t n = blockIdx.x >> 1;
    const bool is_v = blockIdx.x & 1;
    const T* x = (is_v ? v : k) + n * L * 32;
    T* o = (is_v ? vo : ko) + n * L * 32;
    float mean[8];
    token_sum(mean, x, L, tid, sm);
    const float inv = 1.f / L;
#pragma unroll
    for (int i = 0; i < 8; i++) mean[i] *= inv;
    if (is_v && v_mean != nullptr && tid < 4) {
#pragma unroll
        for (int i = 0; i < 8; i++) v_mean[n * 32 + c + i] = mean[i];
    }
    if (is_v && dv_mean != nullptr) {
#pragma unroll
        for (int i = 0; i < 8; i++) mean[i] -= dv_mean[n * 32 + c + i] * inv;
    }
    for (int r = tid >> 2; r < L; r += 64) {
        Vec8<T> a = *reinterpret_cast<const Vec8<T>*>(x + static_cast<int64_t>(r) * 32 + c);
#pragma unroll
        for (int i = 0; i < 8; i++) a.v[i] = from_f32<T>(to_f32(a.v[i]) - mean[i]);
        *reinterpret_cast<Vec8<T>*>(o + static_cast<int64_t>(r) * 32 + c) = a;
    }
}

template <typename T>
__global__ void add_token_mean_fwd_kernel(const T* __restrict__ x, const float* __restrict__ mean, T* __restrict__ o,
                                          int64_t n8, int L) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n8) return;
    const float* m = mean + (i >> 2) / L * 32 + (i & 3) * 8;
    Vec8<T> a = *reinterpret_cast<const Vec8<T>*>(x + i * 8);
#pragma unroll
    for (int k = 0; k < 8; k++) a.v[k] = from_f32<T>(to_f32(a.v[k]) + m[k]);
    *reinterpret_cast<Vec8<T>*>(o + i * 8) = a;
}

template <typename T>
__global__ void token_sum_kernel(const T* __restrict__ x, float* __restrict__ o, int L) {
    __shared__ float sm[8][32];
    const int tid = threadIdx.x;
    const int64_t n = blockIdx.x;
    float acc[8];
    token_sum(acc, x + n * L * 32, L, tid, sm);
    if (tid < 4) {
#pragma unroll
        for (int k = 0; k < 8; k++) o[n * 32 + tid * 8 + k] = acc[k];
    }
}

// lo + span * sigmoid((g - 1) * inv_slope + bias), or its gradient dy * d/dg
template <bool BWD>
__global__ void pos_bound_gain_kernel(const float* __restrict__ g, const float* __restrict__ dy, float* __restrict__ o,
                                      int64_t n, float lo, float span, float inv_slope, float bias) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float s = 1.f / (1.f + expf(-((g[i] - 1.f) * inv_slope + bias)));
    o[i] = BWD ? dy[i] * (span * inv_slope) * s * (1.f - s) : lo + span * s;
}

// f(kernel element type, ATen element type)
template <typename F>
void with_half_type(const torch::Tensor& x, F&& f) {
    if (x.scalar_type() == torch::kBFloat16) {
        f(__nv_bfloat16{}, at::BFloat16{});
    } else {
        TORCH_CHECK(x.scalar_type() == torch::kHalf, "expected bf16 or fp16");
        f(__half{}, at::Half{});
    }
}

int checked_tokens(const torch::Tensor& x) {
    TORCH_CHECK(x.dim() == 4 && x.size(3) == 32 && x.size(2) % 64 == 0, "expected [N, heads, 64 * m, 32]");
    return static_cast<int>(x.size(2));
}

std::tuple<torch::Tensor, torch::Tensor> center_kv(const torch::Tensor& k_in, const torch::Tensor& v_in, float* v_mean,
                                                   const float* dv_mean) {
    auto k = k_in.contiguous(), v = v_in.contiguous();
    const int L = checked_tokens(k);
    TORCH_CHECK(k.sizes() == v.sizes() && k.scalar_type() == v.scalar_type(), "k and v must match");
    auto ko = torch::empty_like(k), vo = torch::empty_like(v);
    const int64_t heads = k.size(0) * k.size(1);
    if (heads == 0) return {ko, vo};
    auto stream = at::cuda::getCurrentCUDAStream();
    with_half_type(k, [&](auto t, auto pt) {
        using T = decltype(t);
        using P = decltype(pt);
        center_kv_kernel<T><<<2 * heads, 256, 0, stream>>>(
            reinterpret_cast<const T*>(k.data_ptr<P>()), reinterpret_cast<const T*>(v.data_ptr<P>()),
            reinterpret_cast<T*>(ko.data_ptr<P>()), reinterpret_cast<T*>(vo.data_ptr<P>()), v_mean, dv_mean, L);
    });
    return {ko, vo};
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> center_kv_fwd(const torch::Tensor& k, const torch::Tensor& v) {
    const c10::cuda::CUDAGuard device_guard(k.device());
    auto v_mean = torch::empty({v.size(0), v.size(1), 1, 32}, v.options().dtype(torch::kFloat32));
    auto [ko, vo] = center_kv(k, v, v_mean.data_ptr<float>(), nullptr);
    return {ko, vo, v_mean};
}

std::tuple<torch::Tensor, torch::Tensor> center_kv_bwd(const torch::Tensor& dk, const torch::Tensor& dv,
                                                       const torch::Tensor& dv_mean) {
    const c10::cuda::CUDAGuard device_guard(dk.device());
    auto m = dv_mean.contiguous();
    TORCH_CHECK(m.scalar_type() == torch::kFloat32 && m.numel() == dv.size(0) * dv.size(1) * 32, "bad dv_mean");
    return center_kv(dk, dv, nullptr, m.data_ptr<float>());
}

torch::Tensor add_token_mean_fwd(const torch::Tensor& x_in, const torch::Tensor& mean_in) {
    const c10::cuda::CUDAGuard device_guard(x_in.device());
    auto x = x_in.contiguous(), mean = mean_in.contiguous();
    const int L = checked_tokens(x);
    TORCH_CHECK(mean.scalar_type() == torch::kFloat32 && mean.numel() == x.size(0) * x.size(1) * 32, "bad mean");
    auto o = torch::empty_like(x);
    const int64_t n8 = x.numel() / 8;
    if (n8 == 0) return o;
    auto stream = at::cuda::getCurrentCUDAStream();
    with_half_type(x, [&](auto t, auto pt) {
        using T = decltype(t);
        using P = decltype(pt);
        add_token_mean_fwd_kernel<T><<<(n8 + 255) / 256, 256, 0, stream>>>(
            reinterpret_cast<const T*>(x.data_ptr<P>()), mean.data_ptr<float>(), reinterpret_cast<T*>(o.data_ptr<P>()),
            n8, L);
    });
    return o;
}

torch::Tensor add_token_mean_bwd(const torch::Tensor& dy_in) {
    const c10::cuda::CUDAGuard device_guard(dy_in.device());
    auto dy = dy_in.contiguous();
    const int L = checked_tokens(dy);
    auto o = torch::empty({dy.size(0), dy.size(1), 1, 32}, dy.options().dtype(torch::kFloat32));
    const int64_t heads = dy.size(0) * dy.size(1);
    if (heads == 0) return o;
    auto stream = at::cuda::getCurrentCUDAStream();
    with_half_type(dy, [&](auto t, auto pt) {
        using T = decltype(t);
        using P = decltype(pt);
        token_sum_kernel<T><<<heads, 256, 0, stream>>>(reinterpret_cast<const T*>(dy.data_ptr<P>()),
                                                       o.data_ptr<float>(), L);
    });
    return o;
}

torch::Tensor pos_bound_gain_fwd(const torch::Tensor& g_in, double lo, double span, double inv_slope, double bias) {
    const c10::cuda::CUDAGuard device_guard(g_in.device());
    auto g = g_in.contiguous();
    TORCH_CHECK(g.scalar_type() == torch::kFloat32, "pos_bound_gain takes fp32");
    auto o = torch::empty_like(g);
    auto stream = at::cuda::getCurrentCUDAStream();
    pos_bound_gain_kernel<false><<<(g.numel() + 255) / 256, 256, 0, stream>>>(
        g.data_ptr<float>(), nullptr, o.data_ptr<float>(), g.numel(), lo, span, inv_slope, bias);
    return o;
}

torch::Tensor pos_bound_gain_bwd(const torch::Tensor& dy_in, const torch::Tensor& g_in, double span, double inv_slope,
                                 double bias) {
    const c10::cuda::CUDAGuard device_guard(g_in.device());
    auto g = g_in.contiguous(), dy = dy_in.contiguous();
    TORCH_CHECK(g.scalar_type() == torch::kFloat32 && dy.scalar_type() == torch::kFloat32 && g.numel() == dy.numel(),
                "pos_bound_gain takes fp32");
    auto o = torch::empty_like(g);
    auto stream = at::cuda::getCurrentCUDAStream();
    pos_bound_gain_kernel<true><<<(g.numel() + 255) / 256, 256, 0, stream>>>(
        g.data_ptr<float>(), dy.data_ptr<float>(), o.data_ptr<float>(), g.numel(), 0.f, span, inv_slope, bias);
    return o;
}

}  // namespace fr_train
