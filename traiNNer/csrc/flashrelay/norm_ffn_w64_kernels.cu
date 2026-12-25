// Width-generic (C=64 or 192) SlowGain LN / gated-FFN / dw3x3 / qkvg weight-norm kernels used by
// FlashRelay tiny and FlashRelayFull. The C=128 path lives in norm_ffn_kernels.cu (upstream); its host functions
// forward here when the channel width is not 128.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include "common.cuh"

namespace fr_train {
namespace w64 {

// ===========================================================================
// 1. C=128 SlowGain LayerNorm32 (arbitrary row stride >= 128, 0-atomic bwd)
// ===========================================================================
template <typename T, int CC>
__global__ void ln128_gain_fwd_kernel(
    const T* __restrict__ x,
    const float* __restrict__ w_raw,
    const float* __restrict__ b,
    T* __restrict__ y,
    float* __restrict__ mean_out,
    float* __restrict__ rstd_out,
    int64_t M,
    int64_t x_row_stride,
    float w_gain,
    float eps) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * 4 + warp;
    if (row >= M) return;

    const int c0 = lane * (CC / 32);
    const VecN<T, CC / 32> xv = *reinterpret_cast<const VecN<T, CC / 32>*>(x + row * x_row_stride + c0);
    float xf[CC / 32];
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < CC / 32; ++i) {
        xf[i] = to_f32(xv.v[i]);
        sum += xf[i];
    }
    const float mean = warp_sum(sum) * (1.0f / CC);

    float var_sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < CC / 32; ++i) {
        float d = xf[i] - mean;
        var_sum += d * d;
    }
    const float rstd = rsqrtf(warp_sum(var_sum) * (1.0f / CC) + eps);

    if (lane == 0) {
        mean_out[row] = mean;
        rstd_out[row] = rstd;
    }

    float wv_[CC / 32];
    #pragma unroll
    for (int i = 0; i < CC / 32; ++i) wv_[i] = w_raw[c0 + i];
    float bv_[CC / 32];
    #pragma unroll
    for (int i = 0; i < CC / 32; ++i) bv_[i] = b[c0 + i];
    float wg[CC / 32];
    #pragma unroll
    for (int i = 0; i < CC / 32; ++i) wg[i] = wv_[i] * w_gain;
    float bf[CC / 32];
    #pragma unroll
    for (int i = 0; i < CC / 32; ++i) bf[i] = bv_[i];

    VecN<T, CC / 32> yv;
    #pragma unroll
    for (int i = 0; i < CC / 32; ++i) {
        yv.v[i] = from_f32<T>((xf[i] - mean) * rstd * wg[i] + bf[i]);
    }
    *reinterpret_cast<VecN<T, CC / 32>*>(y + row * CC + c0) = yv;
}

template <typename T, int CC, int ROWS_PER_WARP>
__global__ void ln128_gain_bwd_stage1_kernel(
    const T* __restrict__ dy,
    const T* __restrict__ x,
    const float* __restrict__ mean_in,
    const float* __restrict__ rstd_in,
    const float* __restrict__ w_raw,
    T* __restrict__ dx,
    float* __restrict__ partial_dw,
    float* __restrict__ partial_db,
    int64_t M,
    int64_t x_row_stride,
    float w_gain) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int c0 = lane * (CC / 32);

    float wv_[CC / 32];
    #pragma unroll
    for (int i = 0; i < CC / 32; ++i) wv_[i] = w_raw[c0 + i];
    float wg[CC / 32];
    #pragma unroll
    for (int i = 0; i < CC / 32; ++i) wg[i] = wv_[i] * w_gain;

    float acc_dw[CC / 32] = {};
    float acc_db[CC / 32] = {};

    constexpr int ROWS_PER_CTA = 4 * ROWS_PER_WARP;
    const int64_t step = static_cast<int64_t>(gridDim.x) * ROWS_PER_CTA;

    for (int64_t base = static_cast<int64_t>(blockIdx.x) * ROWS_PER_CTA; base < M; base += step) {
        const int64_t r_start = base + warp * ROWS_PER_WARP;
        const int64_t r_end = min(r_start + ROWS_PER_WARP, M);
        for (int64_t row = r_start; row < r_end; ++row) {
            const float mean = mean_in[row];
            const float rstd = rstd_in[row];
            const VecN<T, CC / 32> xv = *reinterpret_cast<const VecN<T, CC / 32>*>(x + row * x_row_stride + c0);
            const VecN<T, CC / 32> dyv = *reinterpret_cast<const VecN<T, CC / 32>*>(dy + row * CC + c0);

            float u[CC / 32], p[CC / 32];
            float sum_p = 0.0f, sum_pu = 0.0f;
            #pragma unroll
            for (int i = 0; i < CC / 32; ++i) {
                float xf = to_f32(xv.v[i]);
                float dyf = to_f32(dyv.v[i]);
                u[i] = (xf - mean) * rstd;
                p[i] = dyf * wg[i];
                sum_p += p[i];
                sum_pu += p[i] * u[i];
                acc_dw[i] += dyf * u[i];
                acc_db[i] += dyf;
            }
            const float c1 = warp_sum(sum_p) * (1.0f / CC);
            const float c2 = warp_sum(sum_pu) * (1.0f / CC);

            VecN<T, CC / 32> dxv;
            #pragma unroll
            for (int i = 0; i < CC / 32; ++i) {
                dxv.v[i] = from_f32<T>(rstd * (p[i] - c1 - u[i] * c2));
            }
            *reinterpret_cast<VecN<T, CC / 32>*>(dx + row * CC + c0) = dxv;
        }
    }

    __shared__ float sm_dw[4][CC];
    __shared__ float sm_db[4][CC];
    #pragma unroll
    for (int i = 0; i < CC / 32; ++i) {
        sm_dw[warp][c0 + i] = acc_dw[i];
        sm_db[warp][c0 + i] = acc_db[i];
    }
    __syncthreads();

    for (int c = threadIdx.x; c < CC; c += 128) {
        partial_dw[blockIdx.x * CC + c] = sm_dw[0][c] + sm_dw[1][c] + sm_dw[2][c] + sm_dw[3][c];
        partial_db[blockIdx.x * CC + c] = sm_db[0][c] + sm_db[1][c] + sm_db[2][c] + sm_db[3][c];
    }
}

template <int CC>
__global__ void ln128_reduce_partials_kernel(
    const float* __restrict__ partial_dw,
    const float* __restrict__ partial_db,
    float* __restrict__ dw_raw,
    float* __restrict__ db,
    int num_ctas,
    float w_gain) {
    // v4: 16 CTAs x 256 threads (8 contiguous channels/CTA x 32 workers/channel).
    // 4x SM parallelism & 4x shorter serial reduction loop; fixed-order deterministic tree!
    const int lc = threadIdx.x & 7;      // 0..7 channel within CTA
    const int worker = threadIdx.x >> 3; // 0..31 worker group
    const int c = blockIdx.x * 8 + lc;
    float s_dw = 0.0f;
    float s_db = 0.0f;
    for (int g = worker; g < num_ctas; g += 32) {
        s_dw += partial_dw[g * CC + c];
        s_db += partial_db[g * CC + c];
    }
    __shared__ float sm_dw[32][8];
    __shared__ float sm_db[32][8];
    sm_dw[worker][lc] = s_dw;
    sm_db[worker][lc] = s_db;
    __syncthreads();
    // Deterministic 2-step reduction: 32 -> 4 (warp 0), then 4 -> 1 (lanes 0..7).
    if (worker < 4) {
        float t_dw = 0.0f, t_db = 0.0f;
        const int base = worker * 8;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            t_dw += sm_dw[base + k][lc];
            t_db += sm_db[base + k][lc];
        }
        sm_dw[worker][lc] = t_dw;
        sm_db[worker][lc] = t_db;
    }
    __syncthreads();
    if (worker == 0) {
        const float tot_dw = sm_dw[0][lc] + sm_dw[1][lc] + sm_dw[2][lc] + sm_dw[3][lc];
        const float tot_db = sm_db[0][lc] + sm_db[1][lc] + sm_db[2][lc] + sm_db[3][lc];
        dw_raw[c] = tot_dw * w_gain;
        db[c] = tot_db;
    }
}

// ===========================================================================
// 2. Fused Residual Add + C=128 SlowGain LayerNorm32 (z = x + delta; y = LN(z))
// ===========================================================================
template <typename T, int CC>
__global__ void res_ln128_gain_fwd_kernel(
    const T* __restrict__ x,
    const T* __restrict__ delta,
    const float* __restrict__ w_raw,
    const float* __restrict__ b,
    T* __restrict__ z_out,
    T* __restrict__ y_out,
    float* __restrict__ mean_out,
    float* __restrict__ rstd_out,
    int64_t M,
    float w_gain,
    float eps) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * 4 + warp;
    if (row >= M) return;

    const int c0 = lane * (CC / 32);
    const VecN<T, CC / 32> xv = *reinterpret_cast<const VecN<T, CC / 32>*>(x + row * CC + c0);
    const VecN<T, CC / 32> dv = *reinterpret_cast<const VecN<T, CC / 32>*>(delta + row * CC + c0);

    VecN<T, CC / 32> zv;
    float zf[CC / 32];
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < CC / 32; ++i) {
        zv.v[i] = from_f32<T>(to_f32(xv.v[i]) + to_f32(dv.v[i]));
        zf[i] = to_f32(zv.v[i]);  // Exact low-precision rounding before LN32
        sum += zf[i];
    }
    *reinterpret_cast<VecN<T, CC / 32>*>(z_out + row * CC + c0) = zv;

    const float mean = warp_sum(sum) * (1.0f / CC);
    float var_sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < CC / 32; ++i) {
        float d = zf[i] - mean;
        var_sum += d * d;
    }
    const float rstd = rsqrtf(warp_sum(var_sum) * (1.0f / CC) + eps);
    if (lane == 0) {
        mean_out[row] = mean;
        rstd_out[row] = rstd;
    }

    float wv_[CC / 32];
    #pragma unroll
    for (int i = 0; i < CC / 32; ++i) wv_[i] = w_raw[c0 + i];
    float bv_[CC / 32];
    #pragma unroll
    for (int i = 0; i < CC / 32; ++i) bv_[i] = b[c0 + i];
    float wg[CC / 32];
    #pragma unroll
    for (int i = 0; i < CC / 32; ++i) wg[i] = wv_[i] * w_gain;
    float bf[CC / 32];
    #pragma unroll
    for (int i = 0; i < CC / 32; ++i) bf[i] = bv_[i];

    VecN<T, CC / 32> yv;
    #pragma unroll
    for (int i = 0; i < CC / 32; ++i) {
        yv.v[i] = from_f32<T>((zf[i] - mean) * rstd * wg[i] + bf[i]);
    }
    *reinterpret_cast<VecN<T, CC / 32>*>(y_out + row * CC + c0) = yv;
}

template <typename T, int CC, int ROWS_PER_WARP>
__global__ void res_ln128_gain_bwd_stage1_kernel(
    const T* __restrict__ dz_skip,
    const T* __restrict__ dy,
    const T* __restrict__ z_saved,
    const float* __restrict__ mean_in,
    const float* __restrict__ rstd_in,
    const float* __restrict__ w_raw,
    T* __restrict__ dz_tot,
    float* __restrict__ partial_dw,
    float* __restrict__ partial_db,
    int64_t M,
    float w_gain) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int c0 = lane * (CC / 32);

    float wv_[CC / 32];
    #pragma unroll
    for (int i = 0; i < CC / 32; ++i) wv_[i] = w_raw[c0 + i];
    float wg[CC / 32];
    #pragma unroll
    for (int i = 0; i < CC / 32; ++i) wg[i] = wv_[i] * w_gain;

    float acc_dw[CC / 32] = {};
    float acc_db[CC / 32] = {};

    constexpr int ROWS_PER_CTA = 4 * ROWS_PER_WARP;
    const int64_t step = static_cast<int64_t>(gridDim.x) * ROWS_PER_CTA;

    for (int64_t base = static_cast<int64_t>(blockIdx.x) * ROWS_PER_CTA; base < M; base += step) {
        const int64_t r_start = base + warp * ROWS_PER_WARP;
        const int64_t r_end = min(r_start + ROWS_PER_WARP, M);
        for (int64_t row = r_start; row < r_end; ++row) {
            const float mean = mean_in[row];
            const float rstd = rstd_in[row];
            const VecN<T, CC / 32> zv = *reinterpret_cast<const VecN<T, CC / 32>*>(z_saved + row * CC + c0);
            const VecN<T, CC / 32> dyv = *reinterpret_cast<const VecN<T, CC / 32>*>(dy + row * CC + c0);
            const VecN<T, CC / 32> dzsv = *reinterpret_cast<const VecN<T, CC / 32>*>(dz_skip + row * CC + c0);

            float u[CC / 32], p[CC / 32];
            float sum_p = 0.0f, sum_pu = 0.0f;
            #pragma unroll
            for (int i = 0; i < CC / 32; ++i) {
                float zf = to_f32(zv.v[i]);
                float dyf = to_f32(dyv.v[i]);
                u[i] = (zf - mean) * rstd;
                p[i] = dyf * wg[i];
                sum_p += p[i];
                sum_pu += p[i] * u[i];
                acc_dw[i] += dyf * u[i];
                acc_db[i] += dyf;
            }
            const float c1 = warp_sum(sum_p) * (1.0f / CC);
            const float c2 = warp_sum(sum_pu) * (1.0f / CC);

            VecN<T, CC / 32> outv;
            #pragma unroll
            for (int i = 0; i < CC / 32; ++i) {
                float dz_ln = to_f32(from_f32<T>(rstd * (p[i] - c1 - u[i] * c2)));
                outv.v[i] = from_f32<T>(to_f32(dzsv.v[i]) + dz_ln);
            }
            *reinterpret_cast<VecN<T, CC / 32>*>(dz_tot + row * CC + c0) = outv;
        }
    }

    __shared__ float sm_dw[4][CC];
    __shared__ float sm_db[4][CC];
    #pragma unroll
    for (int i = 0; i < CC / 32; ++i) {
        sm_dw[warp][c0 + i] = acc_dw[i];
        sm_db[warp][c0 + i] = acc_db[i];
    }
    __syncthreads();

    for (int c = threadIdx.x; c < CC; c += 128) {
        partial_dw[blockIdx.x * CC + c] = sm_dw[0][c] + sm_dw[1][c] + sm_dw[2][c] + sm_dw[3][c];
        partial_db[blockIdx.x * CC + c] = sm_db[0][c] + sm_db[1][c] + sm_db[2][c] + sm_db[3][c];
    }
}

// ===========================================================================
// 3. Fused GELU + Split(128, 128) + SlowGain LayerNorm32 on gate branch
// ===========================================================================
template <typename T, int CC>
__global__ void gelu_split_ln128_fwd_kernel(
    const T* __restrict__ fc1,
    const float* __restrict__ w_raw,
    const float* __restrict__ b,
    T* __restrict__ a_out,
    T* __restrict__ gn_out,
    float* __restrict__ mean_out,
    float* __restrict__ rstd_out,
    int64_t M,
    float w_gain,
    float eps) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * 4 + warp;
    if (row >= M) return;

    const int c0 = lane * (CC / 32);
    const T* row_ptr = fc1 + row * (2 * CC);

    // Branch a: [0..127]
    const VecN<T, CC / 32> xa = *reinterpret_cast<const VecN<T, CC / 32>*>(row_ptr + c0);
    VecN<T, CC / 32> ao;
    #pragma unroll
    for (int i = 0; i < CC / 32; ++i) {
        ao.v[i] = from_f32<T>(gelu_f32(to_f32(xa.v[i])));
    }
    *reinterpret_cast<VecN<T, CC / 32>*>(a_out + row * CC + c0) = ao;

    // Branch g: [128..255] -> GELU -> exact low-prec round -> FP32 LayerNorm32
    const VecN<T, CC / 32> xg = *reinterpret_cast<const VecN<T, CC / 32>*>(row_ptr + CC + c0);
    float gf[CC / 32];
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < CC / 32; ++i) {
        T gq = from_f32<T>(gelu_f32(to_f32(xg.v[i])));
        gf[i] = to_f32(gq);
        sum += gf[i];
    }
    const float mean = warp_sum(sum) * (1.0f / CC);
    float var_sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < CC / 32; ++i) {
        float d = gf[i] - mean;
        var_sum += d * d;
    }
    const float rstd = rsqrtf(warp_sum(var_sum) * (1.0f / CC) + eps);
    if (lane == 0) {
        mean_out[row] = mean;
        rstd_out[row] = rstd;
    }

    float wv_[CC / 32];
    #pragma unroll
    for (int i = 0; i < CC / 32; ++i) wv_[i] = w_raw[c0 + i];
    float bv_[CC / 32];
    #pragma unroll
    for (int i = 0; i < CC / 32; ++i) bv_[i] = b[c0 + i];
    float wg[CC / 32];
    #pragma unroll
    for (int i = 0; i < CC / 32; ++i) wg[i] = wv_[i] * w_gain;
    float bf[CC / 32];
    #pragma unroll
    for (int i = 0; i < CC / 32; ++i) bf[i] = bv_[i];

    VecN<T, CC / 32> gnv;
    #pragma unroll
    for (int i = 0; i < CC / 32; ++i) {
        gnv.v[i] = from_f32<T>((gf[i] - mean) * rstd * wg[i] + bf[i]);
    }
    *reinterpret_cast<VecN<T, CC / 32>*>(gn_out + row * CC + c0) = gnv;
}

template <typename T, int CC, int ROWS_PER_WARP>
__global__ void gelu_split_ln128_bwd_stage1_kernel(
    const T* __restrict__ da,
    const T* __restrict__ dgn,
    const T* __restrict__ fc1,
    const float* __restrict__ mean_in,
    const float* __restrict__ rstd_in,
    const float* __restrict__ w_raw,
    T* __restrict__ dfc1,
    float* __restrict__ partial_dw,
    float* __restrict__ partial_db,
    int64_t M,
    float w_gain) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int c0 = lane * (CC / 32);

    float wv_[CC / 32];
    #pragma unroll
    for (int i = 0; i < CC / 32; ++i) wv_[i] = w_raw[c0 + i];
    float wg[CC / 32];
    #pragma unroll
    for (int i = 0; i < CC / 32; ++i) wg[i] = wv_[i] * w_gain;

    float acc_dw[CC / 32] = {};
    float acc_db[CC / 32] = {};

    constexpr int ROWS_PER_CTA = 4 * ROWS_PER_WARP;
    const int64_t step = static_cast<int64_t>(gridDim.x) * ROWS_PER_CTA;

    for (int64_t base = static_cast<int64_t>(blockIdx.x) * ROWS_PER_CTA; base < M; base += step) {
        const int64_t r_start = base + warp * ROWS_PER_WARP;
        const int64_t r_end = min(r_start + ROWS_PER_WARP, M);
        for (int64_t row = r_start; row < r_end; ++row) {
            const T* row_in = fc1 + row * (2 * CC);
            T* row_out = dfc1 + row * (2 * CC);

            // Branch a backward
            const VecN<T, CC / 32> xa = *reinterpret_cast<const VecN<T, CC / 32>*>(row_in + c0);
            const VecN<T, CC / 32> dav = *reinterpret_cast<const VecN<T, CC / 32>*>(da + row * CC + c0);
            VecN<T, CC / 32> dxa;
            #pragma unroll
            for (int i = 0; i < CC / 32; ++i) {
                dxa.v[i] = from_f32<T>(to_f32(dav.v[i]) * gelu_bwd_f32(to_f32(xa.v[i])));
            }
            *reinterpret_cast<VecN<T, CC / 32>*>(row_out + c0) = dxa;

            // Branch g backward (recompute g = to_T(gelu(xg)) from fc1)
            const float mean = mean_in[row];
            const float rstd = rstd_in[row];
            const VecN<T, CC / 32> xg = *reinterpret_cast<const VecN<T, CC / 32>*>(row_in + CC + c0);
            const VecN<T, CC / 32> dgnv = *reinterpret_cast<const VecN<T, CC / 32>*>(dgn + row * CC + c0);

            float xgf[CC / 32], cdf_g[CC / 32], u[CC / 32], p[CC / 32];
            float sum_p = 0.0f, sum_pu = 0.0f;
            constexpr float SQRT1_2 = 0.70710678118654752440f;
            constexpr float INV_SQRT_2PI = 0.39894228040143267794f;
            #pragma unroll
            for (int i = 0; i < CC / 32; ++i) {
                xgf[i] = to_f32(xg.v[i]);
                cdf_g[i] = 0.5f * (1.0f + erff(xgf[i] * SQRT1_2));
                float gf = to_f32(from_f32<T>(xgf[i] * cdf_g[i]));
                float dyf = to_f32(dgnv.v[i]);
                u[i] = (gf - mean) * rstd;
                p[i] = dyf * wg[i];
                sum_p += p[i];
                sum_pu += p[i] * u[i];
                acc_dw[i] += dyf * u[i];
                acc_db[i] += dyf;
            }
            const float c1 = warp_sum(sum_p) * (1.0f / CC);
            const float c2 = warp_sum(sum_pu) * (1.0f / CC);

            VecN<T, CC / 32> dxg;
            #pragma unroll
            for (int i = 0; i < CC / 32; ++i) {
                float dg = to_f32(from_f32<T>(rstd * (p[i] - c1 - u[i] * c2)));
                float gbwd = cdf_g[i] + xgf[i] * (INV_SQRT_2PI * expf(-0.5f * xgf[i] * xgf[i]));
                dxg.v[i] = from_f32<T>(dg * gbwd);
            }
            *reinterpret_cast<VecN<T, CC / 32>*>(row_out + CC + c0) = dxg;
        }
    }

    __shared__ float sm_dw[4][CC];
    __shared__ float sm_db[4][CC];
    #pragma unroll
    for (int i = 0; i < CC / 32; ++i) {
        sm_dw[warp][c0 + i] = acc_dw[i];
        sm_db[warp][c0 + i] = acc_db[i];
    }
    __syncthreads();

    for (int c = threadIdx.x; c < CC; c += 128) {
        partial_dw[blockIdx.x * CC + c] = sm_dw[0][c] + sm_dw[1][c] + sm_dw[2][c] + sm_dw[3][c];
        partial_db[blockIdx.x * CC + c] = sm_db[0][c] + sm_db[1][c] + sm_db[2][c] + sm_db[3][c];
    }
}

// ===========================================================================
// 4. Direct-NHWC GainDW3x3(gn) * a  (10x10 SMEM halo, 0-atomic bwd)
// ===========================================================================
template <typename T, int CC>
__global__ void dw3x3_mul_nhwc_fwd_kernel(
    const T* __restrict__ gn,
    const T* __restrict__ a,
    const float* __restrict__ w_raw,  // [128, 9]
    const float* __restrict__ bias,   // [128]
    T* __restrict__ out,
    int B, int H, int W,
    int nty, int ntx,
    float dw_gain) {
    const int cg = blockIdx.y;  // 0..3 (32 channels per group)
    const int tile_idx = blockIdx.x;
    const int tiles_per_img = nty * ntx;
    const int b = tile_idx / tiles_per_img;
    const int rem = tile_idx - b * tiles_per_img;
    const int ty = rem / ntx;
    const int tx = rem - ty * ntx;
    const int y0 = ty * 8;
    const int x0 = tx * 8;

    const int tid = threadIdx.x;  // 0..255
    const int lc = tid & 31;      // 0..31 channel within group
    const int row_y = tid >> 5;   // 0..7
    const int c = cg * 32 + lc;

    __shared__ __align__(16) T sm_gn[10][10][32];

    const int64_t img_off = static_cast<int64_t>(b) * H * W * CC + cg * 32;
    const T zero_t = from_f32<T>(0.0f);
    // Vectorized 128-bit Vec8<T> halo load: 100 pixels x 4 Vec8 = 400 loads across 256 threads!
    for (int idx = tid; idx < 400; idx += 256) {
        const int pix = idx >> 2;
        const int c8 = idx & 3;
        const int hy = pix / 10;
        const int hx = pix - hy * 10;
        const int gy = y0 + hy - 1;
        const int gx = x0 + hx - 1;
        Vec8<T> v;
        if (gy >= 0 && gy < H && gx >= 0 && gx < W) {
            v = *reinterpret_cast<const Vec8<T>*>(gn + img_off + (static_cast<int64_t>(gy) * W + gx) * CC + c8 * 8);
        } else {
            #pragma unroll
            for (int k = 0; k < 8; ++k) v.v[k] = zero_t;
        }
        *reinterpret_cast<Vec8<T>*>(&sm_gn[hy][hx][c8 * 8]) = v;
    }
    __syncthreads();

    float wf[9];
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
        wf[k] = to_f32(from_f32<T>(w_raw[c * 9 + k] * dw_gain));
    }
    const float bf = to_f32(from_f32<T>(bias[c]));

    const int gy = y0 + row_y;
    if (gy < H) {
        #pragma unroll
        for (int ix = 0; ix < 8; ++ix) {
            const int gx = x0 + ix;
            if (gx < W) {
                float acc = bf;
                acc = fmaf(to_f32(sm_gn[row_y + 0][ix + 0][lc]), wf[0], acc);
                acc = fmaf(to_f32(sm_gn[row_y + 0][ix + 1][lc]), wf[1], acc);
                acc = fmaf(to_f32(sm_gn[row_y + 0][ix + 2][lc]), wf[2], acc);
                acc = fmaf(to_f32(sm_gn[row_y + 1][ix + 0][lc]), wf[3], acc);
                acc = fmaf(to_f32(sm_gn[row_y + 1][ix + 1][lc]), wf[4], acc);
                acc = fmaf(to_f32(sm_gn[row_y + 1][ix + 2][lc]), wf[5], acc);
                acc = fmaf(to_f32(sm_gn[row_y + 2][ix + 0][lc]), wf[6], acc);
                acc = fmaf(to_f32(sm_gn[row_y + 2][ix + 1][lc]), wf[7], acc);
                acc = fmaf(to_f32(sm_gn[row_y + 2][ix + 2][lc]), wf[8], acc);
                const float vq = to_f32(from_f32<T>(acc));
                const int64_t pix_off = img_off + (static_cast<int64_t>(gy) * W + gx) * CC + lc;
                out[pix_off] = from_f32<T>(to_f32(a[pix_off]) * vq);
            }
        }
    }
}

template <typename T, int CC>
__global__ void dw3x3_mul_nhwc_bwd_stage1_kernel(
    const T* __restrict__ dout,
    const T* __restrict__ gn,
    const T* __restrict__ a,
    const float* __restrict__ w_raw,  // [128, 9]
    const float* __restrict__ bias,   // [128]
    T* __restrict__ dgn,
    T* __restrict__ da,
    float* __restrict__ partial_all,  // [G, 10, 128] coalesced! taps 0..8 = dw, tap 9 = db
    int B, int H, int W,
    int nty, int ntx,
    int total_tiles,
    float dw_gain) {
    const int cg = blockIdx.y;  // 0..3
    const int tid = threadIdx.x;  // 0..255
    const int lc = tid & 31;
    const int row_y = tid >> 5;   // 0..7
    const int c = cg * 32 + lc;

    float wf[9];
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
        wf[k] = to_f32(from_f32<T>(w_raw[c * 9 + k] * dw_gain));
    }
    const float bf = to_f32(from_f32<T>(bias[c]));

    float acc_dw[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    float acc_db = 0.0f;

    // v4: Explicit shared-memory union (16,896 B total -> exact same high SM75..SM120 occupancy!)
    // Reuses activation footprint as float red[8][10][32] (10,240 B) for single-phase 8-warp coalesced reduction.
    __shared__ __align__(16) union {
        struct {
            T gn[10][10][32];
            T dv[10][10][32];
            T dout[8][8][32];
        } act;
        float red[8][10][32];
    } sm;

    const T zero_t = from_f32<T>(0.0f);
    const int tiles_per_img = nty * ntx;

    for (int tile_idx = blockIdx.x; tile_idx < total_tiles; tile_idx += gridDim.x) {
        const int b = tile_idx / tiles_per_img;
        const int rem = tile_idx - b * tiles_per_img;
        const int ty = rem / ntx;
        const int tx = rem - ty * ntx;
        const int y0 = ty * 8;
        const int x0 = tx * 8;
        const int64_t img_off = static_cast<int64_t>(b) * H * W * CC + cg * 32;

        for (int idx = tid; idx < 400; idx += 256) {
            const int pix = idx >> 2;
            const int c8 = idx & 3;
            const int hy = pix / 10;
            const int hx = pix - hy * 10;
            const int gy = y0 + hy - 1;
            const int gx = x0 + hx - 1;
            Vec8<T> gv, dvv;
            if (gy >= 0 && gy < H && gx >= 0 && gx < W) {
                const int64_t off = img_off + (static_cast<int64_t>(gy) * W + gx) * CC + c8 * 8;
                gv = *reinterpret_cast<const Vec8<T>*>(gn + off);
                const Vec8<T> dov = *reinterpret_cast<const Vec8<T>*>(dout + off);
                const Vec8<T> av = *reinterpret_cast<const Vec8<T>*>(a + off);
                if (hy >= 1 && hy <= 8 && hx >= 1 && hx <= 8) {
                    *reinterpret_cast<Vec8<T>*>(&sm.act.dout[hy - 1][hx - 1][c8 * 8]) = dov;
                }
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    dvv.v[k] = from_f32<T>(to_f32(dov.v[k]) * to_f32(av.v[k]));
                }
            } else {
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    gv.v[k] = zero_t;
                    dvv.v[k] = zero_t;
                }
            }
            *reinterpret_cast<Vec8<T>*>(&sm.act.gn[hy][hx][c8 * 8]) = gv;
            *reinterpret_cast<Vec8<T>*>(&sm.act.dv[hy][hx][c8 * 8]) = dvv;
        }
        __syncthreads();

        const int gy = y0 + row_y;
        if (gy < H) {
            #pragma unroll
            for (int ix = 0; ix < 8; ++ix) {
                const int gx = x0 + ix;
                if (gx < W) {
                    const int64_t off = img_off + (static_cast<int64_t>(gy) * W + gx) * CC + lc;
                    const float g00 = to_f32(sm.act.gn[row_y + 0][ix + 0][lc]);
                    const float g01 = to_f32(sm.act.gn[row_y + 0][ix + 1][lc]);
                    const float g02 = to_f32(sm.act.gn[row_y + 0][ix + 2][lc]);
                    const float g10 = to_f32(sm.act.gn[row_y + 1][ix + 0][lc]);
                    const float g11 = to_f32(sm.act.gn[row_y + 1][ix + 1][lc]);
                    const float g12 = to_f32(sm.act.gn[row_y + 1][ix + 2][lc]);
                    const float g20 = to_f32(sm.act.gn[row_y + 2][ix + 0][lc]);
                    const float g21 = to_f32(sm.act.gn[row_y + 2][ix + 1][lc]);
                    const float g22 = to_f32(sm.act.gn[row_y + 2][ix + 2][lc]);

                    float v = bf;
                    v = fmaf(g00, wf[0], v);
                    v = fmaf(g01, wf[1], v);
                    v = fmaf(g02, wf[2], v);
                    v = fmaf(g10, wf[3], v);
                    v = fmaf(g11, wf[4], v);
                    v = fmaf(g12, wf[5], v);
                    v = fmaf(g20, wf[6], v);
                    v = fmaf(g21, wf[7], v);
                    v = fmaf(g22, wf[8], v);
                    const float vq = to_f32(from_f32<T>(v));
                    const float dout_c = to_f32(sm.act.dout[row_y][ix][lc]);
                    da[off] = from_f32<T>(dout_c * vq);

                    float dg = 0.0f;
                    dg = fmaf(to_f32(sm.act.dv[row_y + 0][ix + 0][lc]), wf[8], dg);
                    dg = fmaf(to_f32(sm.act.dv[row_y + 0][ix + 1][lc]), wf[7], dg);
                    dg = fmaf(to_f32(sm.act.dv[row_y + 0][ix + 2][lc]), wf[6], dg);
                    dg = fmaf(to_f32(sm.act.dv[row_y + 1][ix + 0][lc]), wf[5], dg);
                    dg = fmaf(to_f32(sm.act.dv[row_y + 1][ix + 1][lc]), wf[4], dg);
                    dg = fmaf(to_f32(sm.act.dv[row_y + 1][ix + 2][lc]), wf[3], dg);
                    dg = fmaf(to_f32(sm.act.dv[row_y + 2][ix + 0][lc]), wf[2], dg);
                    dg = fmaf(to_f32(sm.act.dv[row_y + 2][ix + 1][lc]), wf[1], dg);
                    dg = fmaf(to_f32(sm.act.dv[row_y + 2][ix + 2][lc]), wf[0], dg);
                    dgn[off] = from_f32<T>(dg);

                    const float dvc = to_f32(sm.act.dv[row_y + 1][ix + 1][lc]);
                    acc_db += dvc;
                    acc_dw[0] = fmaf(dvc, g00, acc_dw[0]);
                    acc_dw[1] = fmaf(dvc, g01, acc_dw[1]);
                    acc_dw[2] = fmaf(dvc, g02, acc_dw[2]);
                    acc_dw[3] = fmaf(dvc, g10, acc_dw[3]);
                    acc_dw[4] = fmaf(dvc, g11, acc_dw[4]);
                    acc_dw[5] = fmaf(dvc, g12, acc_dw[5]);
                    acc_dw[6] = fmaf(dvc, g20, acc_dw[6]);
                    acc_dw[7] = fmaf(dvc, g21, acc_dw[7]);
                    acc_dw[8] = fmaf(dvc, g22, acc_dw[8]);
                }
            }
        }
        __syncthreads();
    }

    // Single-phase 8-warp deterministic reduction + 128B coalesced store to partial_all[group, tap, channel]
    #pragma unroll
    for (int k = 0; k < 9; ++k) sm.red[row_y][k][lc] = acc_dw[k];
    sm.red[row_y][9][lc] = acc_db;
    __syncthreads();

    for (int t = row_y; t < 10; t += 8) {
        float s = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) s += sm.red[r][t][lc];
        partial_all[(static_cast<int64_t>(blockIdx.x) * 10 + t) * CC + c] = s;
    }
}

template <typename T, int CC>
__global__ void dw3x3_reduce_partials_kernel(
    const float* __restrict__ partial_all,  // [num_groups, 10, 128]
    float* __restrict__ dw_raw,             // [128, 9]
    float* __restrict__ db,                 // [128]
    int num_groups,
    float dw_gain) {
    // v4: 40 CTAs (4 channel-groups x 10 taps) x 256 threads (8 warps x 32 contiguous channels).
    // 8x SM parallelism, 8x shorter loop, 100% 128B coalesced reads, deterministic ascending order!
    const int cg = blockIdx.x / 10;
    const int tap = blockIdx.x - cg * 10;
    const int warp = threadIdx.x >> 5;  // 0..7
    const int lane = threadIdx.x & 31;  // 0..31
    const int c = cg * 32 + lane;

    float s = 0.0f;
    for (int g = warp; g < num_groups; g += 8) {
        s += partial_all[(static_cast<int64_t>(g) * 10 + tap) * CC + c];
    }
    __shared__ float sm[8][32];
    sm[warp][lane] = s;
    __syncthreads();
    if (warp == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += sm[w][lane];
        const float rounded = to_f32(from_f32<T>(tot));
        if (tap < 9) {
            dw_raw[c * 9 + tap] = rounded * dw_gain;
        } else {
            db[c] = rounded;
        }
    }
}

// ===========================================================================
// 5b. Fast Coalesced 2-Stage Linear Bias Backward Sum (Eager SM75..SM120!)
// ===========================================================================
template <typename T>
__global__ void bias_sum_bwd_stage1_kernel(
    const T* __restrict__ dy,      // [M, C] contiguous (C % 32 == 0)
    float* __restrict__ partial,   // [G, C] FP32
    int64_t M,
    int C) {
    // 1 CTA = 128 threads (4 warps x 32 contiguous channels)
    const int cg = blockIdx.y;     // 0 .. C/32 - 1
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int c = cg * 32 + lane;
    const int g = blockIdx.x;
    const int G = gridDim.x;

    float acc = 0.0f;
    const int64_t step = static_cast<int64_t>(G) * 4;
    for (int64_t r = static_cast<int64_t>(g) * 4 + warp; r < M; r += step) {
        acc += to_f32(dy[r * C + c]);
    }
    __shared__ float sm[4][32];
    sm[warp][lane] = acc;
    __syncthreads();
    if (warp == 0) {
        partial[static_cast<int64_t>(g) * C + c] = sm[0][lane] + sm[1][lane] + sm[2][lane] + sm[3][lane];
    }
}

template <typename T>
__global__ void bias_sum_bwd_stage2_kernel(
    const float* __restrict__ partial,
    float* __restrict__ db,
    int G,
    int C) {
    const int warp = threadIdx.x >> 5;  // 0..7
    const int lane = threadIdx.x & 31;
    const int c = blockIdx.x * 32 + lane;
    if (c >= C) return;
    float s = 0.0f;
    for (int g = warp; g < G; g += 8) {
        s += partial[static_cast<int64_t>(g) * C + c];
    }
    __shared__ float sm[8][32];
    sm[warp][lane] = s;
    __syncthreads();
    if (warp == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += sm[w][lane];
        db[c] = to_f32(from_f32<T>(tot));
    }
}

// ===========================================================================
// 5. Fused Q/K/Gate Rowwise Weight-Norm + SlowGain x4 ((7C/2) x C; C = 128 or 64)
//    rows: q,k [0, 3C/2) | v [3C/2, 5C/2) pass through | gate [5C/2, 7C/2); wn_gain [5C/2]
// ===========================================================================
template <typename T, int CC>
__global__ void qkvg_wn_fwd_kernel(
    const float* __restrict__ w_raw,   // [7C/2, C] FP32
    const float* __restrict__ wn_gain, // [5C/2] FP32
    T* __restrict__ w_eff,             // [7C/2, C] BF16/FP16
    float wn_scale) {
    static_assert(CC == 64 || CC == 128 || CC == 192, "qkvg_wn: C must be 64, 128 or 192");
    constexpr int NV = CC / 32, QK = 3 * CC / 2, ROWS = 7 * CC / 2;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= ROWS) return;

    const int c0 = lane * NV;
    float wf[NV];
    #pragma unroll
    for (int i = 0; i < NV; ++i) wf[i] = w_raw[row * CC + c0 + i];

    VecN<T, NV> out;
    if (row >= QK && row < QK + CC) {
        #pragma unroll
        for (int i = 0; i < NV; ++i) out.v[i] = from_f32<T>(wf[i]);
    } else {
        float sq;
        if constexpr (NV == 4) {
            sq = wf[0] * wf[0] + wf[1] * wf[1] + wf[2] * wf[2] + wf[3] * wf[3];  // C=128: original rounding
        } else {
            sq = wf[0] * wf[0];
            #pragma unroll
            for (int i = 1; i < NV; ++i) sq += wf[i] * wf[i];
        }
        float norm = sqrtf(warp_sum(sq));
        float denom = fmaxf(norm, 1e-6f);
        int g_idx = (row < QK) ? row : (row - CC);
        float mult = (wn_gain[g_idx] * wn_scale) / denom;
        #pragma unroll
        for (int i = 0; i < NV; ++i) out.v[i] = from_f32<T>(wf[i] * mult);
    }
    *reinterpret_cast<VecN<T, NV>*>(w_eff + row * CC + c0) = out;
}

template <typename T, int CC>
__global__ void qkvg_wn_bwd_kernel(
    const T* __restrict__ dw_eff,      // [7C/2, C] BF16/FP16
    const float* __restrict__ w_raw,   // [7C/2, C] FP32
    const float* __restrict__ wn_gain, // [5C/2] FP32
    float* __restrict__ dw_raw,        // [7C/2, C] FP32
    float* __restrict__ dwn_gain,      // [5C/2] FP32
    float wn_scale) {
    static_assert(CC == 64 || CC == 128 || CC == 192, "qkvg_wn: C must be 64, 128 or 192");
    constexpr int NV = CC / 32, QK = 3 * CC / 2, ROWS = 7 * CC / 2;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= ROWS) return;

    const int c0 = lane * NV;
    const VecN<T, NV> gv = *reinterpret_cast<const VecN<T, NV>*>(dw_eff + row * CC + c0);
    float G[NV];
    #pragma unroll
    for (int i = 0; i < NV; ++i) G[i] = to_f32(gv.v[i]);

    if (row >= QK && row < QK + CC) {
        #pragma unroll
        for (int i = 0; i < NV; ++i) dw_raw[row * CC + c0 + i] = G[i];
    } else {
        float wf[NV];
        #pragma unroll
        for (int i = 0; i < NV; ++i) wf[i] = w_raw[row * CC + c0 + i];
        float sq;
        if constexpr (NV == 4) {
            sq = wf[0] * wf[0] + wf[1] * wf[1] + wf[2] * wf[2] + wf[3] * wf[3];  // C=128: original rounding
        } else {
            sq = wf[0] * wf[0];
            #pragma unroll
            for (int i = 1; i < NV; ++i) sq += wf[i] * wf[i];
        }
        float norm = sqrtf(warp_sum(sq));
        bool clamped = (norm < 1e-6f);
        float inv_r = 1.0f / fmaxf(norm, 1e-6f);

        float u[NV];
        float dot_uG = 0.0f;
        #pragma unroll
        for (int i = 0; i < NV; ++i) {
            u[i] = wf[i] * inv_r;
            dot_uG += u[i] * G[i];
        }
        dot_uG = warp_sum(dot_uG);

        const int g_idx = (row < QK) ? row : (row - CC);
        const float g_eff = wn_gain[g_idx] * wn_scale;
        if (lane == 0) {
            dwn_gain[g_idx] = dot_uG * wn_scale;
        }

        const float proj = clamped ? 0.0f : dot_uG;
        const float coeff = g_eff * inv_r;
        #pragma unroll
        for (int i = 0; i < NV; ++i) dw_raw[row * CC + c0 + i] = coeff * (G[i] - u[i] * proj);
    }
}

// ===========================================================================
// C++ Launch Wrappers
// ===========================================================================
template <int CC>
static std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> ln128_gain_fwd_impl(
    const torch::Tensor& x,
    const torch::Tensor& w_raw,
    const torch::Tensor& b,
    double w_gain,
    double eps) {
    TORCH_CHECK(x.is_cuda() && x.size(-1) == CC && x.stride(-1) == 1, "x must be CUDA with last dim CC contiguous");
    const c10::cuda::CUDAGuard device_guard(x.device());
    auto x_flat = x.reshape({-1, CC});
    int64_t M = x_flat.size(0);
    int64_t row_stride = x_flat.stride(0);
    auto y = torch::empty_like(x_flat, x_flat.options().memory_format(torch::MemoryFormat::Contiguous));
    auto mean = torch::empty({M}, x.options().dtype(torch::kFloat32));
    auto rstd = torch::empty({M}, x.options().dtype(torch::kFloat32));

    auto stream = at::cuda::getCurrentCUDAStream();
    int grid = static_cast<int>((M + 3) / 4);
    if (x.scalar_type() == torch::kBFloat16) {
        ln128_gain_fwd_kernel<__nv_bfloat16, CC><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_flat.data_ptr<at::BFloat16>()),
            w_raw.data_ptr<float>(), b.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(y.data_ptr<at::BFloat16>()),
            mean.data_ptr<float>(), rstd.data_ptr<float>(),
            M, row_stride, static_cast<float>(w_gain), static_cast<float>(eps));
    } else if (x.scalar_type() == torch::kHalf) {
        ln128_gain_fwd_kernel<__half, CC><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const __half*>(x_flat.data_ptr<at::Half>()),
            w_raw.data_ptr<float>(), b.data_ptr<float>(),
            reinterpret_cast<__half*>(y.data_ptr<at::Half>()),
            mean.data_ptr<float>(), rstd.data_ptr<float>(),
            M, row_stride, static_cast<float>(w_gain), static_cast<float>(eps));
    } else {
        TORCH_CHECK(false, "ln128_gain_fwd supports only bf16/fp16");
    }
    return {y.view(x.sizes()), mean, rstd};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> ln128_gain_fwd(
    const torch::Tensor& x,
    const torch::Tensor& w_raw,
    const torch::Tensor& b,
    double w_gain,
    double eps) {
    const int64_t cc = x.size(-1);
    TORCH_CHECK(cc == 64 || cc == 128 || cc == 192, "ln128_gain_fwd: channel width must be 64, 128 or 192");
    if (cc == 192) return ln128_gain_fwd_impl<192>(x, w_raw, b, w_gain, eps);
    return cc == 64 ? ln128_gain_fwd_impl<64>(x, w_raw, b, w_gain, eps) : ln128_gain_fwd_impl<128>(x, w_raw, b, w_gain, eps);
}

static inline int pick_ln_rpw_and_ctas(int64_t M, int& num_ctas);

// C = 64 rows are 128 B: at FR's C = 128 CTA counts too few warps are resident to hide the per-row load latency.
// FR (C = 128) keeps its launch, so its sums stay bit-identical.
template <int CC>
static inline int pick_ln_rpw_and_ctas_cc(int64_t M, int& num_ctas) {
    if constexpr (CC == 64) {
        // 5090 sweep at M = 32768 (E step): rpw 8 x 2048 CTAs best (16 x 512: 12.70 ms, 8 x 2048: 12.45 ms)
        constexpr int rpw = 8;
        constexpr int64_t rpc = 4 * rpw;
        num_ctas = static_cast<int>(std::min<int64_t>(2048, std::max<int64_t>(1, (M + rpc - 1) / rpc)));
        return rpw;
    } else {
        return pick_ln_rpw_and_ctas(M, num_ctas);
    }
}

static inline int pick_ln_rpw_and_ctas(int64_t M, int& num_ctas) {
    // v4: B4 (M=16384) -> 512 CTAs x rpw=8; B8 (32768) -> 512 CTAs x rpw=16;
    // B16 (65536) -> 1024 CTAs x rpw=16; B32 (131072) -> 1024 CTAs x rpw=32.
    int rpw = (M <= 16384) ? 8 : ((M <= 65536) ? 16 : 32);
    int max_ctas = (M <= 32768) ? 512 : 1024;
    int64_t rpc = 4 * rpw;
    num_ctas = static_cast<int>(std::min<int64_t>(max_ctas, std::max<int64_t>(1, (M + rpc - 1) / rpc)));
    return rpw;
}

template <int CC>
static std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> ln128_gain_bwd_impl(
    const torch::Tensor& dy,
    const torch::Tensor& x,
    const torch::Tensor& mean,
    const torch::Tensor& rstd,
    const torch::Tensor& w_raw,
    double w_gain) {
    const c10::cuda::CUDAGuard device_guard(x.device());
    auto dy_c = dy.contiguous().view({-1, CC});
    auto x_flat = x.reshape({-1, CC});
    int64_t M = x_flat.size(0);
    int64_t row_stride = x_flat.stride(0);
    auto dx = torch::empty({M, CC}, dy_c.options());
    int num_ctas = 0;
    int rpw = pick_ln_rpw_and_ctas_cc<CC>(M, num_ctas);
    auto p_dw = torch::empty({num_ctas, CC}, w_raw.options());
    auto p_db = torch::empty({num_ctas, CC}, w_raw.options());
    auto dw = torch::empty({CC}, w_raw.options());
    auto db = torch::empty({CC}, w_raw.options());

    auto stream = at::cuda::getCurrentCUDAStream();
    auto launch = [&](auto dummy_t, auto dummy_pt) {
        using T = decltype(dummy_t);
        using PtrT = decltype(dummy_pt);
        auto go = [&](auto rpw_tag) {
            constexpr int RPW = decltype(rpw_tag)::value;
            ln128_gain_bwd_stage1_kernel<T, CC, RPW><<<num_ctas, 128, 0, stream>>>(
                reinterpret_cast<const T*>(dy_c.data_ptr<PtrT>()),
                reinterpret_cast<const T*>(x_flat.data_ptr<PtrT>()),
                mean.data_ptr<float>(), rstd.data_ptr<float>(), w_raw.data_ptr<float>(),
                reinterpret_cast<T*>(dx.data_ptr<PtrT>()),
                p_dw.data_ptr<float>(), p_db.data_ptr<float>(),
                M, row_stride, static_cast<float>(w_gain));
        };
        if (rpw == 4) go(std::integral_constant<int, 4>{});
        else if (rpw == 8) go(std::integral_constant<int, 8>{});
        else if (rpw == 16) go(std::integral_constant<int, 16>{});
        else go(std::integral_constant<int, 32>{});
    };
    if (x.scalar_type() == torch::kBFloat16) launch(__nv_bfloat16{}, at::BFloat16{});
    else if (x.scalar_type() == torch::kHalf) launch(__half{}, at::Half{});
    else TORCH_CHECK(false, "ln128_gain_bwd supports only bf16/fp16");

    ln128_reduce_partials_kernel<CC><<<CC / 8, 256, 0, stream>>>(
        p_dw.data_ptr<float>(), p_db.data_ptr<float>(),
        dw.data_ptr<float>(), db.data_ptr<float>(),
        num_ctas, static_cast<float>(w_gain));
    return {dx.view(x.sizes()), dw, db};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> ln128_gain_bwd(
    const torch::Tensor& dy,
    const torch::Tensor& x,
    const torch::Tensor& mean,
    const torch::Tensor& rstd,
    const torch::Tensor& w_raw,
    double w_gain) {
    const int64_t cc = x.size(-1);
    TORCH_CHECK(cc == 64 || cc == 128 || cc == 192, "ln128_gain_bwd: channel width must be 64, 128 or 192");
    if (cc == 192) return ln128_gain_bwd_impl<192>(dy, x, mean, rstd, w_raw, w_gain);
    return cc == 64 ? ln128_gain_bwd_impl<64>(dy, x, mean, rstd, w_raw, w_gain) : ln128_gain_bwd_impl<128>(dy, x, mean, rstd, w_raw, w_gain);
}

template <int CC>
static std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> res_ln128_gain_fwd_impl(
    const torch::Tensor& x,
    const torch::Tensor& delta,
    const torch::Tensor& w_raw,
    const torch::Tensor& b,
    double w_gain,
    double eps) {
    const c10::cuda::CUDAGuard device_guard(x.device());
    auto x_c = x.contiguous();
    auto d_c = delta.contiguous();
    int64_t M = x_c.numel() / CC;
    auto z_out = torch::empty_like(x_c);
    auto y_out = torch::empty_like(x_c);
    auto mean = torch::empty({M}, x.options().dtype(torch::kFloat32));
    auto rstd = torch::empty({M}, x.options().dtype(torch::kFloat32));

    auto stream = at::cuda::getCurrentCUDAStream();
    int grid = static_cast<int>((M + 3) / 4);
    if (x_c.scalar_type() == torch::kBFloat16) {
        res_ln128_gain_fwd_kernel<__nv_bfloat16, CC><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(d_c.data_ptr<at::BFloat16>()),
            w_raw.data_ptr<float>(), b.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(z_out.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(y_out.data_ptr<at::BFloat16>()),
            mean.data_ptr<float>(), rstd.data_ptr<float>(),
            M, static_cast<float>(w_gain), static_cast<float>(eps));
    } else if (x_c.scalar_type() == torch::kHalf) {
        res_ln128_gain_fwd_kernel<__half, CC><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const __half*>(x_c.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(d_c.data_ptr<at::Half>()),
            w_raw.data_ptr<float>(), b.data_ptr<float>(),
            reinterpret_cast<__half*>(z_out.data_ptr<at::Half>()),
            reinterpret_cast<__half*>(y_out.data_ptr<at::Half>()),
            mean.data_ptr<float>(), rstd.data_ptr<float>(),
            M, static_cast<float>(w_gain), static_cast<float>(eps));
    } else {
        TORCH_CHECK(false, "res_ln128_gain_fwd supports only bf16/fp16");
    }
    return {z_out, y_out, mean, rstd};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> res_ln128_gain_fwd(
    const torch::Tensor& x,
    const torch::Tensor& delta,
    const torch::Tensor& w_raw,
    const torch::Tensor& b,
    double w_gain,
    double eps) {
    const int64_t cc = x.size(-1);
    TORCH_CHECK(cc == 64 || cc == 128 || cc == 192, "res_ln128_gain_fwd: channel width must be 64, 128 or 192");
    if (cc == 192) return res_ln128_gain_fwd_impl<192>(x, delta, w_raw, b, w_gain, eps);
    return cc == 64 ? res_ln128_gain_fwd_impl<64>(x, delta, w_raw, b, w_gain, eps) : res_ln128_gain_fwd_impl<128>(x, delta, w_raw, b, w_gain, eps);
}

template <int CC>
static std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> res_ln128_gain_bwd_impl(
    const torch::Tensor& dz_skip,
    const torch::Tensor& dy,
    const torch::Tensor& z_saved,
    const torch::Tensor& mean,
    const torch::Tensor& rstd,
    const torch::Tensor& w_raw,
    double w_gain) {
    const c10::cuda::CUDAGuard device_guard(z_saved.device());
    auto dzs_c = dz_skip.contiguous();
    auto dy_c = dy.contiguous();
    auto z_c = z_saved.contiguous();
    int64_t M = z_c.numel() / CC;
    auto dz_tot = torch::empty_like(z_c);
    int num_ctas = 0;
    int rpw = pick_ln_rpw_and_ctas_cc<CC>(M, num_ctas);
    auto p_dw = torch::empty({num_ctas, CC}, w_raw.options());
    auto p_db = torch::empty({num_ctas, CC}, w_raw.options());
    auto dw = torch::empty({CC}, w_raw.options());
    auto db = torch::empty({CC}, w_raw.options());

    auto stream = at::cuda::getCurrentCUDAStream();
    auto launch = [&](auto dummy_t, auto dummy_pt) {
        using T = decltype(dummy_t);
        using PtrT = decltype(dummy_pt);
        auto go = [&](auto rpw_tag) {
            constexpr int RPW = decltype(rpw_tag)::value;
            res_ln128_gain_bwd_stage1_kernel<T, CC, RPW><<<num_ctas, 128, 0, stream>>>(
                reinterpret_cast<const T*>(dzs_c.data_ptr<PtrT>()),
                reinterpret_cast<const T*>(dy_c.data_ptr<PtrT>()),
                reinterpret_cast<const T*>(z_c.data_ptr<PtrT>()),
                mean.data_ptr<float>(), rstd.data_ptr<float>(), w_raw.data_ptr<float>(),
                reinterpret_cast<T*>(dz_tot.data_ptr<PtrT>()),
                p_dw.data_ptr<float>(), p_db.data_ptr<float>(),
                M, static_cast<float>(w_gain));
        };
        if (rpw == 4) go(std::integral_constant<int, 4>{});
        else if (rpw == 8) go(std::integral_constant<int, 8>{});
        else if (rpw == 16) go(std::integral_constant<int, 16>{});
        else go(std::integral_constant<int, 32>{});
    };
    if (z_c.scalar_type() == torch::kBFloat16) launch(__nv_bfloat16{}, at::BFloat16{});
    else if (z_c.scalar_type() == torch::kHalf) launch(__half{}, at::Half{});
    else TORCH_CHECK(false, "res_ln128_gain_bwd supports only bf16/fp16");

    ln128_reduce_partials_kernel<CC><<<CC / 8, 256, 0, stream>>>(
        p_dw.data_ptr<float>(), p_db.data_ptr<float>(),
        dw.data_ptr<float>(), db.data_ptr<float>(),
        num_ctas, static_cast<float>(w_gain));
    return {dz_tot, dw, db};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> res_ln128_gain_bwd(
    const torch::Tensor& dz_skip,
    const torch::Tensor& dy,
    const torch::Tensor& z_saved,
    const torch::Tensor& mean,
    const torch::Tensor& rstd,
    const torch::Tensor& w_raw,
    double w_gain) {
    const int64_t cc = z_saved.size(-1);
    TORCH_CHECK(cc == 64 || cc == 128 || cc == 192, "res_ln128_gain_bwd: channel width must be 64, 128 or 192");
    if (cc == 192) return res_ln128_gain_bwd_impl<192>(dz_skip, dy, z_saved, mean, rstd, w_raw, w_gain);
    return cc == 64 ? res_ln128_gain_bwd_impl<64>(dz_skip, dy, z_saved, mean, rstd, w_raw, w_gain) : res_ln128_gain_bwd_impl<128>(dz_skip, dy, z_saved, mean, rstd, w_raw, w_gain);
}

template <int CC>
static std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> gelu_split_ln128_fwd_impl(
    const torch::Tensor& fc1,
    const torch::Tensor& w_raw,
    const torch::Tensor& b,
    double w_gain,
    double eps) {
    const c10::cuda::CUDAGuard device_guard(fc1.device());
    auto fc1_c = fc1.contiguous();
    TORCH_CHECK(fc1_c.size(-1) == 2 * CC, "fc1 must have last dim 2C");
    int64_t M = fc1_c.numel() / (2 * CC);
    auto out_sizes = fc1_c.sizes().vec();
    out_sizes.back() = CC;
    auto a_out = torch::empty(out_sizes, fc1_c.options());
    auto gn_out = torch::empty(out_sizes, fc1_c.options());
    auto mean = torch::empty({M}, fc1.options().dtype(torch::kFloat32));
    auto rstd = torch::empty({M}, fc1.options().dtype(torch::kFloat32));

    auto stream = at::cuda::getCurrentCUDAStream();
    int grid = static_cast<int>((M + 3) / 4);
    if (fc1_c.scalar_type() == torch::kBFloat16) {
        gelu_split_ln128_fwd_kernel<__nv_bfloat16, CC><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(fc1_c.data_ptr<at::BFloat16>()),
            w_raw.data_ptr<float>(), b.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(a_out.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(gn_out.data_ptr<at::BFloat16>()),
            mean.data_ptr<float>(), rstd.data_ptr<float>(),
            M, static_cast<float>(w_gain), static_cast<float>(eps));
    } else if (fc1_c.scalar_type() == torch::kHalf) {
        gelu_split_ln128_fwd_kernel<__half, CC><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const __half*>(fc1_c.data_ptr<at::Half>()),
            w_raw.data_ptr<float>(), b.data_ptr<float>(),
            reinterpret_cast<__half*>(a_out.data_ptr<at::Half>()),
            reinterpret_cast<__half*>(gn_out.data_ptr<at::Half>()),
            mean.data_ptr<float>(), rstd.data_ptr<float>(),
            M, static_cast<float>(w_gain), static_cast<float>(eps));
    } else {
        TORCH_CHECK(false, "gelu_split_ln128_fwd supports only bf16/fp16");
    }
    return {a_out, gn_out, mean, rstd};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> gelu_split_ln128_fwd(
    const torch::Tensor& fc1,
    const torch::Tensor& w_raw,
    const torch::Tensor& b,
    double w_gain,
    double eps) {
    const int64_t cc = fc1.size(-1) / 2;
    TORCH_CHECK(cc == 64 || cc == 128 || cc == 192, "gelu_split_ln128_fwd: channel width must be 64, 128 or 192");
    if (cc == 192) return gelu_split_ln128_fwd_impl<192>(fc1, w_raw, b, w_gain, eps);
    return cc == 64 ? gelu_split_ln128_fwd_impl<64>(fc1, w_raw, b, w_gain, eps) : gelu_split_ln128_fwd_impl<128>(fc1, w_raw, b, w_gain, eps);
}

template <int CC>
static std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> gelu_split_ln128_bwd_impl(
    const torch::Tensor& da,
    const torch::Tensor& dgn,
    const torch::Tensor& fc1,
    const torch::Tensor& mean,
    const torch::Tensor& rstd,
    const torch::Tensor& w_raw,
    double w_gain) {
    const c10::cuda::CUDAGuard device_guard(fc1.device());
    auto da_c = da.contiguous();
    auto dgn_c = dgn.contiguous();
    auto fc1_c = fc1.contiguous();
    int64_t M = fc1_c.numel() / (2 * CC);
    auto dfc1 = torch::empty_like(fc1_c);
    int num_ctas = 0;
    int rpw = pick_ln_rpw_and_ctas_cc<CC>(M, num_ctas);
    auto p_dw = torch::empty({num_ctas, CC}, w_raw.options());
    auto p_db = torch::empty({num_ctas, CC}, w_raw.options());
    auto dw = torch::empty({CC}, w_raw.options());
    auto db = torch::empty({CC}, w_raw.options());

    auto stream = at::cuda::getCurrentCUDAStream();
    auto launch = [&](auto dummy_t, auto dummy_pt) {
        using T = decltype(dummy_t);
        using PtrT = decltype(dummy_pt);
        auto go = [&](auto rpw_tag) {
            constexpr int RPW = decltype(rpw_tag)::value;
            gelu_split_ln128_bwd_stage1_kernel<T, CC, RPW><<<num_ctas, 128, 0, stream>>>(
                reinterpret_cast<const T*>(da_c.data_ptr<PtrT>()),
                reinterpret_cast<const T*>(dgn_c.data_ptr<PtrT>()),
                reinterpret_cast<const T*>(fc1_c.data_ptr<PtrT>()),
                mean.data_ptr<float>(), rstd.data_ptr<float>(), w_raw.data_ptr<float>(),
                reinterpret_cast<T*>(dfc1.data_ptr<PtrT>()),
                p_dw.data_ptr<float>(), p_db.data_ptr<float>(),
                M, static_cast<float>(w_gain));
        };
        if (rpw == 4) go(std::integral_constant<int, 4>{});
        else if (rpw == 8) go(std::integral_constant<int, 8>{});
        else if (rpw == 16) go(std::integral_constant<int, 16>{});
        else go(std::integral_constant<int, 32>{});
    };
    if (fc1_c.scalar_type() == torch::kBFloat16) launch(__nv_bfloat16{}, at::BFloat16{});
    else if (fc1_c.scalar_type() == torch::kHalf) launch(__half{}, at::Half{});
    else TORCH_CHECK(false, "gelu_split_ln128_bwd supports only bf16/fp16");

    ln128_reduce_partials_kernel<CC><<<CC / 8, 256, 0, stream>>>(
        p_dw.data_ptr<float>(), p_db.data_ptr<float>(),
        dw.data_ptr<float>(), db.data_ptr<float>(),
        num_ctas, static_cast<float>(w_gain));
    return {dfc1, dw, db};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> gelu_split_ln128_bwd(
    const torch::Tensor& da,
    const torch::Tensor& dgn,
    const torch::Tensor& fc1,
    const torch::Tensor& mean,
    const torch::Tensor& rstd,
    const torch::Tensor& w_raw,
    double w_gain) {
    const int64_t cc = fc1.size(-1) / 2;
    TORCH_CHECK(cc == 64 || cc == 128 || cc == 192, "gelu_split_ln128_bwd: channel width must be 64, 128 or 192");
    if (cc == 192) return gelu_split_ln128_bwd_impl<192>(da, dgn, fc1, mean, rstd, w_raw, w_gain);
    return cc == 64 ? gelu_split_ln128_bwd_impl<64>(da, dgn, fc1, mean, rstd, w_raw, w_gain) : gelu_split_ln128_bwd_impl<128>(da, dgn, fc1, mean, rstd, w_raw, w_gain);
}

template <int CC>
static torch::Tensor dw3x3_mul_nhwc_fwd_impl(
    const torch::Tensor& gn,
    const torch::Tensor& a,
    const torch::Tensor& weight,
    const torch::Tensor& bias,
    double dw_gain) {
    const c10::cuda::CUDAGuard device_guard(gn.device());
    auto gn_c = gn.contiguous();
    auto a_c = a.contiguous();
    // weight is [128, 1, 3, 3] in either NCHW (9,9,3,1) or NHWC (9,1,3,1) — same flat memory!
    auto w_flat = (weight.stride(0) == 9 && weight.stride(2) == 3 && weight.stride(3) == 1)
        ? weight
        : weight.contiguous();
    auto b_c = bias.contiguous();
    int B = static_cast<int>(gn_c.size(0));
    int H = static_cast<int>(gn_c.size(1));
    int W = static_cast<int>(gn_c.size(2));
    TORCH_CHECK(gn_c.size(3) == CC, "dw3x3_mul_nhwc_fwd channel mismatch");
    auto out = torch::empty_like(gn_c);

    int nty = (H + 7) / 8;
    int ntx = (W + 7) / 8;
    dim3 grid(B * nty * ntx, CC / 32);
    auto stream = at::cuda::getCurrentCUDAStream();
    if (gn_c.scalar_type() == torch::kBFloat16) {
        dw3x3_mul_nhwc_fwd_kernel<__nv_bfloat16, CC><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(gn_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(a_c.data_ptr<at::BFloat16>()),
            w_flat.data_ptr<float>(), b_c.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
            B, H, W, nty, ntx, static_cast<float>(dw_gain));
    } else if (gn_c.scalar_type() == torch::kHalf) {
        dw3x3_mul_nhwc_fwd_kernel<__half, CC><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __half*>(gn_c.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(a_c.data_ptr<at::Half>()),
            w_flat.data_ptr<float>(), b_c.data_ptr<float>(),
            reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
            B, H, W, nty, ntx, static_cast<float>(dw_gain));
    } else {
        TORCH_CHECK(false, "dw3x3_mul_nhwc_fwd supports only bf16/fp16");
    }
    return out;
}

torch::Tensor dw3x3_mul_nhwc_fwd(
    const torch::Tensor& gn,
    const torch::Tensor& a,
    const torch::Tensor& weight,
    const torch::Tensor& bias,
    double dw_gain) {
    const int64_t cc = gn.size(-1);
    TORCH_CHECK(cc == 64 || cc == 128 || cc == 192, "dw3x3_mul_nhwc_fwd: channel width must be 64, 128 or 192");
    if (cc == 192) return dw3x3_mul_nhwc_fwd_impl<192>(gn, a, weight, bias, dw_gain);
    return cc == 64 ? dw3x3_mul_nhwc_fwd_impl<64>(gn, a, weight, bias, dw_gain) : dw3x3_mul_nhwc_fwd_impl<128>(gn, a, weight, bias, dw_gain);
}

template <int CC>
static std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> dw3x3_mul_nhwc_bwd_impl(
    const torch::Tensor& dout,
    const torch::Tensor& gn,
    const torch::Tensor& a,
    const torch::Tensor& weight,
    const torch::Tensor& bias,
    double dw_gain) {
    const c10::cuda::CUDAGuard device_guard(gn.device());
    auto dout_c = dout.contiguous();
    auto gn_c = gn.contiguous();
    auto a_c = a.contiguous();
    auto w_flat = (weight.stride(0) == 9 && weight.stride(2) == 3 && weight.stride(3) == 1)
        ? weight
        : weight.contiguous();
    auto b_c = bias.contiguous();
    int B = static_cast<int>(gn_c.size(0));
    int H = static_cast<int>(gn_c.size(1));
    int W = static_cast<int>(gn_c.size(2));
    int nty = (H + 7) / 8;
    int ntx = (W + 7) / 8;
    int total_tiles = B * nty * ntx;
    int num_groups = std::min(256, total_tiles);

    auto dgn = torch::empty_like(gn_c);
    auto da = torch::empty_like(a_c);
    auto p_all = torch::empty({num_groups, 10, CC}, weight.options().dtype(torch::kFloat32));
    auto dw = torch::empty({CC, 1, 3, 3}, weight.options().dtype(torch::kFloat32));
    auto db = torch::empty({CC}, bias.options().dtype(torch::kFloat32));

    dim3 grid(num_groups, CC / 32);
    auto stream = at::cuda::getCurrentCUDAStream();
    if (gn_c.scalar_type() == torch::kBFloat16) {
        dw3x3_mul_nhwc_bwd_stage1_kernel<__nv_bfloat16, CC><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(dout_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(gn_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(a_c.data_ptr<at::BFloat16>()),
            w_flat.data_ptr<float>(), b_c.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(dgn.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(da.data_ptr<at::BFloat16>()),
            p_all.data_ptr<float>(),
            B, H, W, nty, ntx, total_tiles, static_cast<float>(dw_gain));
        dw3x3_reduce_partials_kernel<__nv_bfloat16, CC><<<CC / 32 * 10, 256, 0, stream>>>(
            p_all.data_ptr<float>(),
            dw.data_ptr<float>(), db.data_ptr<float>(),
            num_groups, static_cast<float>(dw_gain));
    } else if (gn_c.scalar_type() == torch::kHalf) {
        dw3x3_mul_nhwc_bwd_stage1_kernel<__half, CC><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __half*>(dout_c.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(gn_c.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(a_c.data_ptr<at::Half>()),
            w_flat.data_ptr<float>(), b_c.data_ptr<float>(),
            reinterpret_cast<__half*>(dgn.data_ptr<at::Half>()),
            reinterpret_cast<__half*>(da.data_ptr<at::Half>()),
            p_all.data_ptr<float>(),
            B, H, W, nty, ntx, total_tiles, static_cast<float>(dw_gain));
        dw3x3_reduce_partials_kernel<__half, CC><<<CC / 32 * 10, 256, 0, stream>>>(
            p_all.data_ptr<float>(),
            dw.data_ptr<float>(), db.data_ptr<float>(),
            num_groups, static_cast<float>(dw_gain));
    } else {
        TORCH_CHECK(false, "dw3x3_mul_nhwc_bwd supports only bf16/fp16");
    }
    return {dgn, da, dw, db};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> dw3x3_mul_nhwc_bwd(
    const torch::Tensor& dout,
    const torch::Tensor& gn,
    const torch::Tensor& a,
    const torch::Tensor& weight,
    const torch::Tensor& bias,
    double dw_gain) {
    const int64_t cc = gn.size(-1);
    TORCH_CHECK(cc == 64 || cc == 128 || cc == 192, "dw3x3_mul_nhwc_bwd: channel width must be 64, 128 or 192");
    if (cc == 192) return dw3x3_mul_nhwc_bwd_impl<192>(dout, gn, a, weight, bias, dw_gain);
    return cc == 64 ? dw3x3_mul_nhwc_bwd_impl<64>(dout, gn, a, weight, bias, dw_gain) : dw3x3_mul_nhwc_bwd_impl<128>(dout, gn, a, weight, bias, dw_gain);
}


template <int CC>
static torch::Tensor qkvg_wn_fwd_impl(
    const torch::Tensor& w_raw,
    const torch::Tensor& wn_gain,
    double wn_scale,
    int64_t out_dtype_code) {
    // out_dtype_code: 0 = bf16, 1 = fp16
    const c10::cuda::CUDAGuard device_guard(w_raw.device());
    auto w_c = w_raw.contiguous();
    auto g_c = wn_gain.contiguous();
    TORCH_CHECK(w_c.size(0) == 7 * CC / 2 && w_c.size(1) == CC && g_c.size(0) == 5 * CC / 2);
    auto dtype = (out_dtype_code == 0) ? torch::kBFloat16 : torch::kHalf;
    auto w_eff = torch::empty({7 * CC / 2, CC}, w_c.options().dtype(dtype));

    auto stream = at::cuda::getCurrentCUDAStream();
    int grid = 7 * CC / 8;
    if (dtype == torch::kBFloat16) {
        qkvg_wn_fwd_kernel<__nv_bfloat16, CC><<<grid, 128, 0, stream>>>(
            w_c.data_ptr<float>(), g_c.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(w_eff.data_ptr<at::BFloat16>()),
            static_cast<float>(wn_scale));
    } else {
        qkvg_wn_fwd_kernel<__half, CC><<<grid, 128, 0, stream>>>(
            w_c.data_ptr<float>(), g_c.data_ptr<float>(),
            reinterpret_cast<__half*>(w_eff.data_ptr<at::Half>()),
            static_cast<float>(wn_scale));
    }
    return w_eff;
}

torch::Tensor qkvg_wn_fwd(
    const torch::Tensor& w_raw,
    const torch::Tensor& wn_gain,
    double wn_scale,
    int64_t out_dtype_code) {
    const int64_t cc = w_raw.size(1);
    TORCH_CHECK(cc == 64 || cc == 128 || cc == 192, "qkvg_wn_fwd: channel width must be 64, 128 or 192");
    if (cc == 192) return qkvg_wn_fwd_impl<192>(w_raw, wn_gain, wn_scale, out_dtype_code);
    return cc == 64 ? qkvg_wn_fwd_impl<64>(w_raw, wn_gain, wn_scale, out_dtype_code) : qkvg_wn_fwd_impl<128>(w_raw, wn_gain, wn_scale, out_dtype_code);
}

template <int CC>
static std::tuple<torch::Tensor, torch::Tensor> qkvg_wn_bwd_impl(
    const torch::Tensor& dw_eff,
    const torch::Tensor& w_raw,
    const torch::Tensor& wn_gain,
    double wn_scale) {
    const c10::cuda::CUDAGuard device_guard(w_raw.device());
    auto dw_c = dw_eff.contiguous();
    auto w_c = w_raw.contiguous();
    auto g_c = wn_gain.contiguous();
    auto dw_raw = torch::empty({7 * CC / 2, CC}, w_c.options());
    auto dwn_gain = torch::empty({5 * CC / 2}, g_c.options());

    auto stream = at::cuda::getCurrentCUDAStream();
    int grid = 7 * CC / 8;
    if (dw_c.scalar_type() == torch::kBFloat16) {
        qkvg_wn_bwd_kernel<__nv_bfloat16, CC><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(dw_c.data_ptr<at::BFloat16>()),
            w_c.data_ptr<float>(), g_c.data_ptr<float>(),
            dw_raw.data_ptr<float>(), dwn_gain.data_ptr<float>(),
            static_cast<float>(wn_scale));
    } else if (dw_c.scalar_type() == torch::kHalf) {
        qkvg_wn_bwd_kernel<__half, CC><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const __half*>(dw_c.data_ptr<at::Half>()),
            w_c.data_ptr<float>(), g_c.data_ptr<float>(),
            dw_raw.data_ptr<float>(), dwn_gain.data_ptr<float>(),
            static_cast<float>(wn_scale));
    } else {
        TORCH_CHECK(false, "qkvg_wn_bwd supports only bf16/fp16");
    }
    return {dw_raw, dwn_gain};
}

std::tuple<torch::Tensor, torch::Tensor> qkvg_wn_bwd(
    const torch::Tensor& dw_eff,
    const torch::Tensor& w_raw,
    const torch::Tensor& wn_gain,
    double wn_scale) {
    const int64_t cc = w_raw.size(1);
    TORCH_CHECK(cc == 64 || cc == 128 || cc == 192, "qkvg_wn_bwd: channel width must be 64, 128 or 192");
    if (cc == 192) return qkvg_wn_bwd_impl<192>(dw_eff, w_raw, wn_gain, wn_scale);
    return cc == 64 ? qkvg_wn_bwd_impl<64>(dw_eff, w_raw, wn_gain, wn_scale) : qkvg_wn_bwd_impl<128>(dw_eff, w_raw, wn_gain, wn_scale);
}

}  // namespace w64
}  // namespace fr_train
