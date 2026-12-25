#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cublasLt.h>
#include <cstdio>
#include <mutex>
#include <unordered_map>
#if !defined(_WIN32)
#include <dlfcn.h>
#endif
#include "common.cuh"

namespace fr_train {

namespace w64 {
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> ln128_gain_fwd(
    const torch::Tensor& x,
    const torch::Tensor& w_raw,
    const torch::Tensor& b,
    double w_gain,
    double eps);
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> ln128_gain_bwd(
    const torch::Tensor& dy,
    const torch::Tensor& x,
    const torch::Tensor& mean,
    const torch::Tensor& rstd,
    const torch::Tensor& w_raw,
    double w_gain);
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> res_ln128_gain_fwd(
    const torch::Tensor& x,
    const torch::Tensor& delta,
    const torch::Tensor& w_raw,
    const torch::Tensor& b,
    double w_gain,
    double eps);
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> res_ln128_gain_bwd(
    const torch::Tensor& dz_skip,
    const torch::Tensor& dy,
    const torch::Tensor& z_saved,
    const torch::Tensor& mean,
    const torch::Tensor& rstd,
    const torch::Tensor& w_raw,
    double w_gain);
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> gelu_split_ln128_fwd(
    const torch::Tensor& fc1,
    const torch::Tensor& w_raw,
    const torch::Tensor& b,
    double w_gain,
    double eps);
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> gelu_split_ln128_bwd(
    const torch::Tensor& da,
    const torch::Tensor& dgn,
    const torch::Tensor& fc1,
    const torch::Tensor& mean,
    const torch::Tensor& rstd,
    const torch::Tensor& w_raw,
    double w_gain);
torch::Tensor dw3x3_mul_nhwc_fwd(
    const torch::Tensor& gn,
    const torch::Tensor& a,
    const torch::Tensor& weight,
    const torch::Tensor& bias,
    double dw_gain);
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> dw3x3_mul_nhwc_bwd(
    const torch::Tensor& dout,
    const torch::Tensor& gn,
    const torch::Tensor& a,
    const torch::Tensor& weight,
    const torch::Tensor& bias,
    double dw_gain);
torch::Tensor qkvg_wn_fwd(
    const torch::Tensor& w_raw,
    const torch::Tensor& wn_gain,
    double wn_scale,
    int64_t out_dtype_code);
std::tuple<torch::Tensor, torch::Tensor> qkvg_wn_bwd(
    const torch::Tensor& dw_eff,
    const torch::Tensor& w_raw,
    const torch::Tensor& wn_gain,
    double wn_scale);
}  // namespace w64


// ===========================================================================
// 1. C=128 SlowGain LayerNorm32 (128-bit Vec8 half-warp, 0-atomic bwd)
// ===========================================================================
template <typename T>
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
    // 128 threads = 8 half-warps = 8 rows/CTA; 16 lanes x Vec8 = 128 elems
    const int hw = threadIdx.x >> 4;
    const int lane = threadIdx.x & 15;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * 8 + hw;
    if (row >= M) return;

    const int c0 = lane * 8;
    const Vec8<T> xv = ld_vec8_cs(x + row * x_row_stride + c0);
    float xf[8];
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        xf[i] = to_f32(xv.v[i]);
        sum += xf[i];
    }
    const float mean = halfwarp_sum(sum) * (1.0f / 128.0f);

    float var_sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float d = xf[i] - mean;
        var_sum += d * d;
    }
    const float rstd = rsqrtf(halfwarp_sum(var_sum) * (1.0f / 128.0f) + eps);

    if (lane == 0) {
        mean_out[row] = mean;
        rstd_out[row] = rstd;
    }

    const float4 w0 = *reinterpret_cast<const float4*>(w_raw + c0);
    const float4 w1 = *reinterpret_cast<const float4*>(w_raw + c0 + 4);
    const float4 b0 = *reinterpret_cast<const float4*>(b + c0);
    const float4 b1 = *reinterpret_cast<const float4*>(b + c0 + 4);
    const float wg[8] = {
        w0.x * w_gain, w0.y * w_gain, w0.z * w_gain, w0.w * w_gain,
        w1.x * w_gain, w1.y * w_gain, w1.z * w_gain, w1.w * w_gain
    };
    const float bf[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};

    Vec8<T> yv;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        yv.v[i] = from_f32<T>((xf[i] - mean) * rstd * wg[i] + bf[i]);
    }
    st_vec8_cs(y + row * 128 + c0, yv);
}

template <typename T>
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
    const int hw = threadIdx.x >> 4;
    const int lane = threadIdx.x & 15;
    const int c0 = lane * 8;

    const float4 w0 = *reinterpret_cast<const float4*>(w_raw + c0);
    const float4 w1 = *reinterpret_cast<const float4*>(w_raw + c0 + 4);
    const float wg[8] = {
        w0.x * w_gain, w0.y * w_gain, w0.z * w_gain, w0.w * w_gain,
        w1.x * w_gain, w1.y * w_gain, w1.z * w_gain, w1.w * w_gain
    };

    float acc_dw[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float acc_db[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    const int64_t chunk = (M + gridDim.x - 1) / gridDim.x;
    const int64_t r_begin = static_cast<int64_t>(blockIdx.x) * chunk;
    const int64_t r_end = min(M, r_begin + chunk);

    for (int64_t row = r_begin + hw; row < r_end; row += 8) {
        const float mean = mean_in[row];
        const float rstd = rstd_in[row];
        const Vec8<T> xv = ld_vec8_cs(x + row * x_row_stride + c0);
        const Vec8<T> dyv = ld_vec8_cs(dy + row * 128 + c0);

        float u[8], p[8];
        float sum_p = 0.0f, sum_pu = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float xf = to_f32(xv.v[i]);
            float dyf = to_f32(dyv.v[i]);
            u[i] = (xf - mean) * rstd;
            p[i] = dyf * wg[i];
            sum_p += p[i];
            sum_pu += p[i] * u[i];
            acc_dw[i] += dyf * u[i];
            acc_db[i] += dyf;
        }
        const float c1 = halfwarp_sum(sum_p) * (1.0f / 128.0f);
        const float c2 = halfwarp_sum(sum_pu) * (1.0f / 128.0f);

        Vec8<T> dxv;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            dxv.v[i] = from_f32<T>(rstd * (p[i] - c1 - u[i] * c2));
        }
        st_vec8_cs(dx + row * 128 + c0, dxv);
    }

    __shared__ float sm_dw[8][128];
    __shared__ float sm_db[8][128];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        sm_dw[hw][c0 + i] = acc_dw[i];
        sm_db[hw][c0 + i] = acc_db[i];
    }
    __syncthreads();

    const int c = threadIdx.x;
    float tdw = 0.0f, tdb = 0.0f;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        tdw += sm_dw[r][c];
        tdb += sm_db[r][c];
    }
    partial_dw[blockIdx.x * 128 + c] = tdw;
    partial_db[blockIdx.x * 128 + c] = tdb;
}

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
        s_dw += partial_dw[g * 128 + c];
        s_db += partial_db[g * 128 + c];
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
        __syncwarp(0xffffffffu);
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
// 2. Fused Residual Add + C=128 SlowGain LayerNorm32 (128-bit Vec8 half-warp)
// ===========================================================================
template <typename T>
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
    const int hw = threadIdx.x >> 4;
    const int lane = threadIdx.x & 15;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * 8 + hw;
    if (row >= M) return;

    const int c0 = lane * 8;
    const Vec8<T> xv = ld_vec8_cs(x + row * 128 + c0);
    const Vec8<T> dv = ld_vec8_cs(delta + row * 128 + c0);

    Vec8<T> zv;
    float zf[8];
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        zv.v[i] = from_f32<T>(to_f32(xv.v[i]) + to_f32(dv.v[i]));
        zf[i] = to_f32(zv.v[i]);  // Exact low-precision rounding before LN32
        sum += zf[i];
    }
    st_vec8_cs(z_out + row * 128 + c0, zv);

    const float mean = halfwarp_sum(sum) * (1.0f / 128.0f);
    float var_sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float d = zf[i] - mean;
        var_sum += d * d;
    }
    const float rstd = rsqrtf(halfwarp_sum(var_sum) * (1.0f / 128.0f) + eps);
    if (lane == 0) {
        mean_out[row] = mean;
        rstd_out[row] = rstd;
    }

    const float4 w0 = *reinterpret_cast<const float4*>(w_raw + c0);
    const float4 w1 = *reinterpret_cast<const float4*>(w_raw + c0 + 4);
    const float4 b0 = *reinterpret_cast<const float4*>(b + c0);
    const float4 b1 = *reinterpret_cast<const float4*>(b + c0 + 4);
    const float wg[8] = {
        w0.x * w_gain, w0.y * w_gain, w0.z * w_gain, w0.w * w_gain,
        w1.x * w_gain, w1.y * w_gain, w1.z * w_gain, w1.w * w_gain
    };
    const float bf[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};

    Vec8<T> yv;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        yv.v[i] = from_f32<T>((zf[i] - mean) * rstd * wg[i] + bf[i]);
    }
    st_vec8_cs(y_out + row * 128 + c0, yv);
}

template <typename T>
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
    const int hw = threadIdx.x >> 4;
    const int lane = threadIdx.x & 15;
    const int c0 = lane * 8;

    const float4 w0 = *reinterpret_cast<const float4*>(w_raw + c0);
    const float4 w1 = *reinterpret_cast<const float4*>(w_raw + c0 + 4);
    const float wg[8] = {
        w0.x * w_gain, w0.y * w_gain, w0.z * w_gain, w0.w * w_gain,
        w1.x * w_gain, w1.y * w_gain, w1.z * w_gain, w1.w * w_gain
    };

    float acc_dw[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float acc_db[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    const int64_t chunk = (M + gridDim.x - 1) / gridDim.x;
    const int64_t r_begin = static_cast<int64_t>(blockIdx.x) * chunk;
    const int64_t r_end = min(M, r_begin + chunk);

    for (int64_t row = r_begin + hw; row < r_end; row += 8) {
        const float mean = mean_in[row];
        const float rstd = rstd_in[row];
        const Vec8<T> zv = ld_vec8_cs(z_saved + row * 128 + c0);
        const Vec8<T> dyv = ld_vec8_cs(dy + row * 128 + c0);
        const Vec8<T> dzsv = ld_vec8_cs(dz_skip + row * 128 + c0);

        float u[8], p[8];
        float sum_p = 0.0f, sum_pu = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float zf = to_f32(zv.v[i]);
            float dyf = to_f32(dyv.v[i]);
            u[i] = (zf - mean) * rstd;
            p[i] = dyf * wg[i];
            sum_p += p[i];
            sum_pu += p[i] * u[i];
            acc_dw[i] += dyf * u[i];
            acc_db[i] += dyf;
        }
        const float c1 = halfwarp_sum(sum_p) * (1.0f / 128.0f);
        const float c2 = halfwarp_sum(sum_pu) * (1.0f / 128.0f);

        Vec8<T> outv;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float dz_ln = to_f32(from_f32<T>(rstd * (p[i] - c1 - u[i] * c2)));
            outv.v[i] = from_f32<T>(to_f32(dzsv.v[i]) + dz_ln);
        }
        st_vec8_cs(dz_tot + row * 128 + c0, outv);
    }

    __shared__ float sm_dw[8][128];
    __shared__ float sm_db[8][128];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        sm_dw[hw][c0 + i] = acc_dw[i];
        sm_db[hw][c0 + i] = acc_db[i];
    }
    __syncthreads();

    const int c = threadIdx.x;
    float tdw = 0.0f, tdb = 0.0f;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        tdw += sm_dw[r][c];
        tdb += sm_db[r][c];
    }
    partial_dw[blockIdx.x * 128 + c] = tdw;
    partial_db[blockIdx.x * 128 + c] = tdb;
}

// ===========================================================================
// 3. Fused GELU + Split(128, 128) + SlowGain LayerNorm32 (128-bit Vec8)
// ===========================================================================
template <typename T>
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
    const int hw = threadIdx.x >> 4;
    const int lane = threadIdx.x & 15;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * 8 + hw;
    if (row >= M) return;

    const int c0 = lane * 8;
    const T* row_ptr = fc1 + row * 256;

    // Branch a: [0..127]
    const Vec8<T> xa = ld_vec8_cs(row_ptr + c0);
    Vec8<T> ao;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        ao.v[i] = from_f32<T>(gelu_f32(to_f32(xa.v[i])));
    }
    st_vec8_cs(a_out + row * 128 + c0, ao);

    // Branch g: [128..255] -> GELU -> exact low-prec round -> FP32 LayerNorm32
    const Vec8<T> xg = ld_vec8_cs(row_ptr + 128 + c0);
    float gf[8];
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        T gq = from_f32<T>(gelu_f32(to_f32(xg.v[i])));
        gf[i] = to_f32(gq);
        sum += gf[i];
    }
    const float mean = halfwarp_sum(sum) * (1.0f / 128.0f);
    float var_sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float d = gf[i] - mean;
        var_sum += d * d;
    }
    const float rstd = rsqrtf(halfwarp_sum(var_sum) * (1.0f / 128.0f) + eps);
    if (lane == 0) {
        mean_out[row] = mean;
        rstd_out[row] = rstd;
    }

    const float4 w0 = *reinterpret_cast<const float4*>(w_raw + c0);
    const float4 w1 = *reinterpret_cast<const float4*>(w_raw + c0 + 4);
    const float4 b0 = *reinterpret_cast<const float4*>(b + c0);
    const float4 b1 = *reinterpret_cast<const float4*>(b + c0 + 4);
    const float wg[8] = {
        w0.x * w_gain, w0.y * w_gain, w0.z * w_gain, w0.w * w_gain,
        w1.x * w_gain, w1.y * w_gain, w1.z * w_gain, w1.w * w_gain
    };
    const float bf[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};

    Vec8<T> gnv;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        gnv.v[i] = from_f32<T>((gf[i] - mean) * rstd * wg[i] + bf[i]);
    }
    st_vec8_cs(gn_out + row * 128 + c0, gnv);
}

template <typename T>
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
    const int hw = threadIdx.x >> 4;
    const int lane = threadIdx.x & 15;
    const int c0 = lane * 8;

    const float4 w0 = *reinterpret_cast<const float4*>(w_raw + c0);
    const float4 w1 = *reinterpret_cast<const float4*>(w_raw + c0 + 4);
    const float wg[8] = {
        w0.x * w_gain, w0.y * w_gain, w0.z * w_gain, w0.w * w_gain,
        w1.x * w_gain, w1.y * w_gain, w1.z * w_gain, w1.w * w_gain
    };

    float acc_dw[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float acc_db[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    const int64_t chunk = (M + gridDim.x - 1) / gridDim.x;
    const int64_t r_begin = static_cast<int64_t>(blockIdx.x) * chunk;
    const int64_t r_end = min(M, r_begin + chunk);
    constexpr float SQRT1_2 = 0.70710678118654752440f;
    constexpr float INV_SQRT_2PI = 0.39894228040143267794f;

    for (int64_t row = r_begin + hw; row < r_end; row += 8) {
        const T* row_in = fc1 + row * 256;
        T* row_out = dfc1 + row * 256;

        // Branch a backward
        const Vec8<T> xa = ld_vec8_cs(row_in + c0);
        const Vec8<T> dav = ld_vec8_cs(da + row * 128 + c0);
        Vec8<T> dxa;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            dxa.v[i] = from_f32<T>(to_f32(dav.v[i]) * gelu_bwd_f32(to_f32(xa.v[i])));
        }
        st_vec8_cs(row_out + c0, dxa);

        // Branch g backward (recompute g = to_T(gelu(xg)) from fc1)
        const float mean = mean_in[row];
        const float rstd = rstd_in[row];
        const Vec8<T> xg = ld_vec8_cs(row_in + 128 + c0);
        const Vec8<T> dgnv = ld_vec8_cs(dgn + row * 128 + c0);

        float xgf[8], cdf_g[8], u[8], p[8];
        float sum_p = 0.0f, sum_pu = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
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
        const float c1 = halfwarp_sum(sum_p) * (1.0f / 128.0f);
        const float c2 = halfwarp_sum(sum_pu) * (1.0f / 128.0f);

        Vec8<T> dxg;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float dg = to_f32(from_f32<T>(rstd * (p[i] - c1 - u[i] * c2)));
            float gbwd = cdf_g[i] + xgf[i] * (INV_SQRT_2PI * expf(-0.5f * xgf[i] * xgf[i]));
            dxg.v[i] = from_f32<T>(dg * gbwd);
        }
        st_vec8_cs(row_out + 128 + c0, dxg);
    }

    __shared__ float sm_dw[8][128];
    __shared__ float sm_db[8][128];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        sm_dw[hw][c0 + i] = acc_dw[i];
        sm_db[hw][c0 + i] = acc_db[i];
    }
    __syncthreads();

    const int c = threadIdx.x;
    float tdw = 0.0f, tdb = 0.0f;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        tdw += sm_dw[r][c];
        tdb += sm_db[r][c];
    }
    partial_dw[blockIdx.x * 128 + c] = tdw;
    partial_db[blockIdx.x * 128 + c] = tdb;
}

// ===========================================================================
// 4. Direct-NHWC GainDW3x3(gn) * a  (64ch/CTA Vec2 128B coalesced, 0-atomic bwd)
// ===========================================================================
template <typename T>
__global__ void dw3x3_mul_nhwc_fwd_kernel(
    const T* __restrict__ gn,
    const T* __restrict__ a,
    const float* __restrict__ w_raw,  // [128, 9]
    const float* __restrict__ bias,   // [128]
    T* __restrict__ out,
    int B, int H, int W,
    int nty, int ntx,
    float dw_gain) {
    const int cg = blockIdx.y;  // 0..1 (64 channels per group -> 100% 128B Vec2 coalesced!)
    const int tile_idx = blockIdx.x;
    const int tiles_per_img = nty * ntx;
    const int b = tile_idx / tiles_per_img;
    const int rem = tile_idx - b * tiles_per_img;
    const int ty = rem / ntx;
    const int tx = rem - ty * ntx;
    const int y0 = ty * 8;
    const int x0 = tx * 8;

    const int tid = threadIdx.x;  // 0..255
    const int lc2 = tid & 31;     // 0..31 channel-pair within 64-ch group
    const int lc = lc2 * 2;       // 0,2,4..62
    const int row_y = tid >> 5;   // 0..7
    const int c0 = cg * 64 + lc;

    __shared__ __align__(16) T sm_gn[10][10][64];

    const int64_t img_off = static_cast<int64_t>(b) * H * W * 128 + cg * 64;
    const T zero_t = from_f32<T>(0.0f);
    // Vectorized 128-bit Vec8<T> halo load: 100 pixels x 8 Vec8 = 800 loads across 256 threads
    for (int idx = tid; idx < 800; idx += 256) {
        const int pix = idx >> 3;
        const int c8 = idx & 7;
        const int hy = pix / 10;
        const int hx = pix - hy * 10;
        const int gy = y0 + hy - 1;
        const int gx = x0 + hx - 1;
        Vec8<T> v;
        if (gy >= 0 && gy < H && gx >= 0 && gx < W) {
            v = ld_vec8_cs(gn + img_off + (static_cast<int64_t>(gy) * W + gx) * 128 + c8 * 8);
        } else {
            #pragma unroll
            for (int k = 0; k < 8; ++k) v.v[k] = zero_t;
        }
        *reinterpret_cast<Vec8<T>*>(&sm_gn[hy][hx][c8 * 8]) = v;
    }
    __syncthreads();

    float wf0[9], wf1[9];
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
        wf0[k] = to_f32(from_f32<T>(w_raw[c0 * 9 + k] * dw_gain));
        wf1[k] = to_f32(from_f32<T>(w_raw[(c0 + 1) * 9 + k] * dw_gain));
    }
    const float bf0 = to_f32(from_f32<T>(bias[c0]));
    const float bf1 = to_f32(from_f32<T>(bias[c0 + 1]));

    const int gy = y0 + row_y;
    if (gy < H) {
        #pragma unroll
        for (int ix = 0; ix < 8; ++ix) {
            const int gx = x0 + ix;
            if (gx < W) {
                float acc0 = bf0, acc1 = bf1;
                #pragma unroll
                for (int dy = 0; dy < 3; ++dy) {
                    #pragma unroll
                    for (int dx = 0; dx < 3; ++dx) {
                        const Vec2<T> gv = *reinterpret_cast<const Vec2<T>*>(&sm_gn[row_y + dy][ix + dx][lc]);
                        const int tap = dy * 3 + dx;
                        acc0 = fmaf(to_f32(gv.v[0]), wf0[tap], acc0);
                        acc1 = fmaf(to_f32(gv.v[1]), wf1[tap], acc1);
                    }
                }
                const float vq0 = to_f32(from_f32<T>(acc0));
                const float vq1 = to_f32(from_f32<T>(acc1));
                const int64_t pix_off = img_off + (static_cast<int64_t>(gy) * W + gx) * 128 + lc;
                const Vec2<T> av = ld_vec2_cs(a + pix_off);
                Vec2<T> ov;
                ov.v[0] = from_f32<T>(to_f32(av.v[0]) * vq0);
                ov.v[1] = from_f32<T>(to_f32(av.v[1]) * vq1);
                st_vec2_cs(out + pix_off, ov);
            }
        }
    }
}

template <typename T>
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
    const int cg = blockIdx.y;  // 0..1 (64 channels per group -> 100% 128B Vec2 coalesced!)
    const int tid = threadIdx.x;  // 0..255
    const int lc2 = tid & 31;
    const int lc = lc2 * 2;
    const int row_y = tid >> 5;   // 0..7
    const int c0 = cg * 64 + lc;

    float wf0[9], wf1[9];
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
        wf0[k] = to_f32(from_f32<T>(w_raw[c0 * 9 + k] * dw_gain));
        wf1[k] = to_f32(from_f32<T>(w_raw[(c0 + 1) * 9 + k] * dw_gain));
    }
    const float bf0 = to_f32(from_f32<T>(bias[c0]));
    const float bf1 = to_f32(from_f32<T>(bias[c0 + 1]));

    float acc_dw0[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    float acc_dw1[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    float acc_db0 = 0.0f, acc_db1 = 0.0f;

    // 25,600 B union (3-col sliding register cache -> 3 CTAs/SM on SM86/SM89/SM120, 0 spills!)
    __shared__ __align__(16) union {
        struct {
            T gn[10][10][64];
            T dv[10][10][64];
        } act;
        float red[8][10][64];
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
        const int64_t img_off = static_cast<int64_t>(b) * H * W * 128 + cg * 64;

        for (int idx = tid; idx < 800; idx += 256) {
            const int pix = idx >> 3;
            const int c8 = idx & 7;
            const int hy = pix / 10;
            const int hx = pix - hy * 10;
            const int gy = y0 + hy - 1;
            const int gx = x0 + hx - 1;
            Vec8<T> gv, dvv;
            if (gy >= 0 && gy < H && gx >= 0 && gx < W) {
                const int64_t off = img_off + (static_cast<int64_t>(gy) * W + gx) * 128 + c8 * 8;
                gv = ld_vec8_cs(gn + off);
                const Vec8<T> dov = ld_vec8_cs(dout + off);
                const Vec8<T> av = ld_vec8_cs(a + off);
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
            // 3-column sliding register cache across dy=0,1,2 cuts SMEM reads 3x!
            float g0_c0[3], g1_c0[3], g0_c1[3], g1_c1[3];
            float d0_c0[3], d1_c0[3], d0_c1[3], d1_c1[3];
            #pragma unroll
            for (int dy = 0; dy < 3; ++dy) {
                const Vec2<T> gv0 = *reinterpret_cast<const Vec2<T>*>(&sm.act.gn[row_y + dy][0][lc]);
                const Vec2<T> gv1 = *reinterpret_cast<const Vec2<T>*>(&sm.act.gn[row_y + dy][1][lc]);
                const Vec2<T> dv0 = *reinterpret_cast<const Vec2<T>*>(&sm.act.dv[row_y + dy][0][lc]);
                const Vec2<T> dv1 = *reinterpret_cast<const Vec2<T>*>(&sm.act.dv[row_y + dy][1][lc]);
                g0_c0[dy] = to_f32(gv0.v[0]); g1_c0[dy] = to_f32(gv0.v[1]);
                g0_c1[dy] = to_f32(gv1.v[0]); g1_c1[dy] = to_f32(gv1.v[1]);
                d0_c0[dy] = to_f32(dv0.v[0]); d1_c0[dy] = to_f32(dv0.v[1]);
                d0_c1[dy] = to_f32(dv1.v[0]); d1_c1[dy] = to_f32(dv1.v[1]);
            }
            #pragma unroll
            for (int ix = 0; ix < 8; ++ix) {
                float g0_c2[3], g1_c2[3], d0_c2[3], d1_c2[3];
                #pragma unroll
                for (int dy = 0; dy < 3; ++dy) {
                    const Vec2<T> gv2 = *reinterpret_cast<const Vec2<T>*>(&sm.act.gn[row_y + dy][ix + 2][lc]);
                    const Vec2<T> dv2 = *reinterpret_cast<const Vec2<T>*>(&sm.act.dv[row_y + dy][ix + 2][lc]);
                    g0_c2[dy] = to_f32(gv2.v[0]); g1_c2[dy] = to_f32(gv2.v[1]);
                    d0_c2[dy] = to_f32(dv2.v[0]); d1_c2[dy] = to_f32(dv2.v[1]);
                }
                const int gx = x0 + ix;
                if (gx < W) {
                    const int64_t off = img_off + (static_cast<int64_t>(gy) * W + gx) * 128 + lc;
                    const float dvc0 = d0_c1[1];
                    const float dvc1 = d1_c1[1];
                    acc_db0 += dvc0;
                    acc_db1 += dvc1;

                    float v0 = bf0, v1 = bf1;
                    float dg0 = 0.0f, dg1 = 0.0f;
                    #pragma unroll
                    for (int dy = 0; dy < 3; ++dy) {
                        const int t0 = dy * 3;
                        v0 = fmaf(g0_c0[dy], wf0[t0], v0);
                        v0 = fmaf(g0_c1[dy], wf0[t0 + 1], v0);
                        v0 = fmaf(g0_c2[dy], wf0[t0 + 2], v0);
                        v1 = fmaf(g1_c0[dy], wf1[t0], v1);
                        v1 = fmaf(g1_c1[dy], wf1[t0 + 1], v1);
                        v1 = fmaf(g1_c2[dy], wf1[t0 + 2], v1);
                        dg0 = fmaf(d0_c0[dy], wf0[8 - t0], fmaf(d0_c1[dy], wf0[7 - t0], fmaf(d0_c2[dy], wf0[6 - t0], dg0)));
                        dg1 = fmaf(d1_c0[dy], wf1[8 - t0], fmaf(d1_c1[dy], wf1[7 - t0], fmaf(d1_c2[dy], wf1[6 - t0], dg1)));
                        acc_dw0[t0]     = fmaf(dvc0, g0_c0[dy], acc_dw0[t0]);
                        acc_dw0[t0 + 1] = fmaf(dvc0, g0_c1[dy], acc_dw0[t0 + 1]);
                        acc_dw0[t0 + 2] = fmaf(dvc0, g0_c2[dy], acc_dw0[t0 + 2]);
                        acc_dw1[t0]     = fmaf(dvc1, g1_c0[dy], acc_dw1[t0]);
                        acc_dw1[t0 + 1] = fmaf(dvc1, g1_c1[dy], acc_dw1[t0 + 1]);
                        acc_dw1[t0 + 2] = fmaf(dvc1, g1_c2[dy], acc_dw1[t0 + 2]);
                    }
                    const Vec2<T> dout_v = ld_vec2_cs(dout + off);
                    Vec2<T> da_v, dgn_v;
                    da_v.v[0] = from_f32<T>(to_f32(dout_v.v[0]) * to_f32(from_f32<T>(v0)));
                    da_v.v[1] = from_f32<T>(to_f32(dout_v.v[1]) * to_f32(from_f32<T>(v1)));
                    dgn_v.v[0] = from_f32<T>(dg0);
                    dgn_v.v[1] = from_f32<T>(dg1);
                    st_vec2_cs(da + off, da_v);
                    st_vec2_cs(dgn + off, dgn_v);
                }
                #pragma unroll
                for (int dy = 0; dy < 3; ++dy) {
                    g0_c0[dy] = g0_c1[dy]; g1_c0[dy] = g1_c1[dy];
                    g0_c1[dy] = g0_c2[dy]; g1_c1[dy] = g1_c2[dy];
                    d0_c0[dy] = d0_c1[dy]; d1_c0[dy] = d1_c1[dy];
                    d0_c1[dy] = d0_c2[dy]; d1_c1[dy] = d1_c2[dy];
                }
            }
        }
        __syncthreads();
    }

    // Single-phase 8-warp deterministic reduction + 128B coalesced store to partial_all[group, tap, channel]
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
        sm.red[row_y][k][lc] = acc_dw0[k];
        sm.red[row_y][k][lc + 1] = acc_dw1[k];
    }
    sm.red[row_y][9][lc] = acc_db0;
    sm.red[row_y][9][lc + 1] = acc_db1;
    __syncthreads();

    const int t_grp = tid >> 6;     // 0..3
    const int ch_loc = tid & 63;    // 0..63
    for (int t = t_grp; t < 10; t += 4) {
        float s = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) s += sm.red[r][t][ch_loc];
        partial_all[(static_cast<int64_t>(blockIdx.x) * 10 + t) * 128 + cg * 64 + ch_loc] = s;
    }
}

template <typename T>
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
        s += partial_all[(static_cast<int64_t>(g) * 10 + tap) * 128 + c];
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
// 5b. Fast 128-bit Vectorized Contiguous-Chunk Bias Backward Sum (SM75..SM120)
// ===========================================================================
template <typename T>
__global__ void bias_sum_bwd_stage1_v64_kernel(
    const T* __restrict__ dy,      // [M, C] contiguous (C % 64 == 0)
    float* __restrict__ partial,   // [G, C] FP32
    int64_t M,
    int C) {
    // 1 CTA = 128 threads = 16 rows x 8 threads/row (8 * Vec8 = 64 ch = 128B cache line/row!)
    const int tid = threadIdx.x;
    const int row_t = tid >> 3;    // 0..15
    const int c8 = tid & 7;        // 0..7
    const int c_base = blockIdx.y * 64;
    const int c0 = c_base + c8 * 8;
    const int g = blockIdx.x;
    const int G = gridDim.x;

    const int64_t chunk = (M + G - 1) / G;
    const int64_t r_begin = static_cast<int64_t>(g) * chunk;
    const int64_t r_end = min(M, r_begin + chunk);

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int64_t r = r_begin + row_t; r < r_end; r += 16) {
        const Vec8<T> v = ld_vec8_cs(dy + r * C + c0);
        #pragma unroll
        for (int k = 0; k < 8; ++k) acc[k] += to_f32(v.v[k]);
    }

    __shared__ float sm[16][64];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        sm[row_t][c8 * 8 + k] = acc[k];
    }
    __syncthreads();

    if (tid < 64) {
        float tot = 0.0f;
        #pragma unroll
        for (int r = 0; r < 16; ++r) tot += sm[r][tid];
        partial[static_cast<int64_t>(g) * C + c_base + tid] = tot;
    }
}

template <typename T>
__global__ void bias_sum_bwd_stage1_kernel(
    const T* __restrict__ dy,      // [M, C] contiguous (C % 32 == 0)
    float* __restrict__ partial,   // [G, C] FP32
    int64_t M,
    int C) {
    // Fallback for C % 32 == 0 && C % 64 != 0: 16 rows x 8 threads/row (8 * Vec4 = 32 ch)
    const int tid = threadIdx.x;
    const int row_t = tid >> 3;    // 0..15
    const int c4 = tid & 7;        // 0..7
    const int c_base = blockIdx.y * 32;
    const int c0 = c_base + c4 * 4;
    const int g = blockIdx.x;
    const int G = gridDim.x;

    const int64_t chunk = (M + G - 1) / G;
    const int64_t r_begin = static_cast<int64_t>(g) * chunk;
    const int64_t r_end = min(M, r_begin + chunk);

    float acc[4] = {0, 0, 0, 0};
    for (int64_t r = r_begin + row_t; r < r_end; r += 16) {
        const Vec4<T> v = ld_vec4_cs(dy + r * C + c0);
        #pragma unroll
        for (int k = 0; k < 4; ++k) acc[k] += to_f32(v.v[k]);
    }

    __shared__ float sm[16][32];
    #pragma unroll
    for (int k = 0; k < 4; ++k) sm[row_t][c4 * 4 + k] = acc[k];
    __syncthreads();

    if (tid < 32) {
        float tot = 0.0f;
        #pragma unroll
        for (int r = 0; r < 16; ++r) tot += sm[r][tid];
        partial[static_cast<int64_t>(g) * C + c_base + tid] = tot;
    }
}

// ===========================================================================
// 5c. Zero-Atomic Signed Permutation on C=128 (Replaces atomic indexing_bwd!)
// ===========================================================================
template <bool IS_BWD>
__global__ void signed_permute128_fp32_kernel(
    const float* __restrict__ x,        // [M, 128] FP32
    const int64_t* __restrict__ idx,    // [128] perm_idx (fwd) or inv_perm_idx (bwd)
    const float* __restrict__ sgn,      // [128] perm_sgn
    float* __restrict__ out,            // [M, 128] FP32
    int64_t M) {
    const int warp = threadIdx.x >> 5;  // 0..3
    const int lane = threadIdx.x & 31;  // 0..31
    const int64_t row = static_cast<int64_t>(blockIdx.x) * 4 + warp;
    if (row >= M) return;

    __shared__ float sm[4][128];
    const int c0 = lane * 4;
    const float4 xv = *reinterpret_cast<const float4*>(x + row * 128 + c0);
    sm[warp][c0 + 0] = xv.x;
    sm[warp][c0 + 1] = xv.y;
    sm[warp][c0 + 2] = xv.z;
    sm[warp][c0 + 3] = xv.w;
    __syncwarp();

    float4 ov;
    float o_arr[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int c = c0 + i;
        const int p = static_cast<int>(__ldg(idx + c));
        const float s = IS_BWD ? __ldg(sgn + p) : __ldg(sgn + c);
        o_arr[i] = sm[warp][p] * s;
    }
    ov.x = o_arr[0]; ov.y = o_arr[1]; ov.z = o_arr[2]; ov.w = o_arr[3];
    *reinterpret_cast<float4*>(out + row * 128 + c0) = ov;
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
        db[c] = tot;
    }
}

// ===========================================================================
// 5. Fused Q/K/Gate Rowwise Weight-Norm + SlowGain x4 (448 x 128)
// ===========================================================================
template <typename T>
__global__ void qkvg_wn_fwd_kernel(
    const float* __restrict__ w_raw,   // [448, 128] FP32
    const float* __restrict__ wn_gain, // [320] FP32
    T* __restrict__ w_eff,             // [448, 128] BF16/FP16
    float wn_scale) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= 448) return;

    const int c0 = lane * 4;
    const float4 wv = *reinterpret_cast<const float4*>(w_raw + row * 128 + c0);
    const float wf[4] = {wv.x, wv.y, wv.z, wv.w};

    Vec4<T> out;
    if (row >= 192 && row < 320) {
        // V rows pass through unchanged
        #pragma unroll
        for (int i = 0; i < 4; ++i) out.v[i] = from_f32<T>(wf[i]);
    } else {
        float sq = wf[0] * wf[0] + wf[1] * wf[1] + wf[2] * wf[2] + wf[3] * wf[3];
        float norm = sqrtf(warp_sum(sq));
        float denom = fmaxf(norm, 1e-6f);
        int g_idx = (row < 192) ? row : (row - 128);
        float mult = (wn_gain[g_idx] * wn_scale) / denom;
        #pragma unroll
        for (int i = 0; i < 4; ++i) out.v[i] = from_f32<T>(wf[i] * mult);
    }
    *reinterpret_cast<Vec4<T>*>(w_eff + row * 128 + c0) = out;
}

template <typename T>
__global__ void qkvg_wn_bwd_kernel(
    const T* __restrict__ dw_eff,      // [448, 128] BF16/FP16
    const float* __restrict__ w_raw,   // [448, 128] FP32
    const float* __restrict__ wn_gain, // [320] FP32
    float* __restrict__ dw_raw,        // [448, 128] FP32
    float* __restrict__ dwn_gain,      // [320] FP32
    float wn_scale) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= 448) return;

    const int c0 = lane * 4;
    const Vec4<T> gv = *reinterpret_cast<const Vec4<T>*>(dw_eff + row * 128 + c0);
    const float G[4] = {to_f32(gv.v[0]), to_f32(gv.v[1]), to_f32(gv.v[2]), to_f32(gv.v[3])};

    if (row >= 192 && row < 320) {
        *reinterpret_cast<float4*>(dw_raw + row * 128 + c0) = make_float4(G[0], G[1], G[2], G[3]);
    } else {
        const float4 wv = *reinterpret_cast<const float4*>(w_raw + row * 128 + c0);
        const float wf[4] = {wv.x, wv.y, wv.z, wv.w};
        float sq = wf[0] * wf[0] + wf[1] * wf[1] + wf[2] * wf[2] + wf[3] * wf[3];
        float norm = sqrtf(warp_sum(sq));
        bool clamped = (norm < 1e-6f);
        float inv_r = 1.0f / fmaxf(norm, 1e-6f);

        float u[4];
        float dot_uG = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            u[i] = wf[i] * inv_r;
            dot_uG += u[i] * G[i];
        }
        dot_uG = warp_sum(dot_uG);

        const int g_idx = (row < 192) ? row : (row - 128);
        const float g_eff = wn_gain[g_idx] * wn_scale;
        if (lane == 0) {
            dwn_gain[g_idx] = dot_uG * wn_scale;
        }

        const float proj = clamped ? 0.0f : dot_uG;
        const float coeff = g_eff * inv_r;
        float4 out;
        out.x = coeff * (G[0] - u[0] * proj);
        out.y = coeff * (G[1] - u[1] * proj);
        out.z = coeff * (G[2] - u[2] * proj);
        out.w = coeff * (G[3] - u[3] * proj);
        *reinterpret_cast<float4*>(dw_raw + row * 128 + c0) = out;
    }
}

// ===========================================================================
// C++ Launch Wrappers
// ===========================================================================
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> ln128_gain_fwd(
    const torch::Tensor& x,
    const torch::Tensor& w_raw,
    const torch::Tensor& b,
    double w_gain,
    double eps) {
    if (x.size(-1) != 128) {
        TORCH_CHECK(x.size(-1) == 64 || x.size(-1) == 192, "ln128_gain_fwd: channel width must be 64, 128 or 192");
        return w64::ln128_gain_fwd(x, w_raw, b, w_gain, eps);
    }
    TORCH_CHECK(x.is_cuda() && x.size(-1) == 128, "x must be CUDA with last dim 128");
    const c10::cuda::CUDAGuard device_guard(x.device());
    auto x_base = (x.stride(-1) == 1) ? x : x.contiguous();
    auto x_flat = x_base.reshape({-1, 128});
    if ((x_flat.stride(0) & 7) != 0) {
        x_flat = x_flat.contiguous();
    }
    int64_t M = x_flat.size(0);
    int64_t row_stride = x_flat.stride(0);
    auto y = torch::empty_like(x_flat, x_flat.options().memory_format(torch::MemoryFormat::Contiguous));
    auto mean = torch::empty({M}, x.options().dtype(torch::kFloat32));
    auto rstd = torch::empty({M}, x.options().dtype(torch::kFloat32));

    auto stream = at::cuda::getCurrentCUDAStream();
    int grid = static_cast<int>((M + 7) / 8);
    if (x.scalar_type() == torch::kBFloat16) {
        ln128_gain_fwd_kernel<__nv_bfloat16><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_flat.data_ptr<at::BFloat16>()),
            w_raw.data_ptr<float>(), b.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(y.data_ptr<at::BFloat16>()),
            mean.data_ptr<float>(), rstd.data_ptr<float>(),
            M, row_stride, static_cast<float>(w_gain), static_cast<float>(eps));
    } else if (x.scalar_type() == torch::kHalf) {
        ln128_gain_fwd_kernel<__half><<<grid, 128, 0, stream>>>(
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

static inline int get_sm_count() {
    auto* prop = at::cuda::getCurrentDeviceProperties();
    return prop ? prop->multiProcessorCount : 68;
}

static inline int pick_ln_ctas(int64_t M) {
    // Balanced contiguous-chunk grid: 4 CTAs/SM fills SM75/86/89 with minimal partial overhead!
    const int sm = get_sm_count();
    int target = (sm <= 96) ? (sm * 4) : ((M <= 32768) ? 512 : 1024);
    int64_t max_useful = std::max<int64_t>(1, (M + 15) / 16);
    return static_cast<int>(std::min<int64_t>(target, max_useful));
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> ln128_gain_bwd(
    const torch::Tensor& dy,
    const torch::Tensor& x,
    const torch::Tensor& mean,
    const torch::Tensor& rstd,
    const torch::Tensor& w_raw,
    double w_gain) {
    if (x.size(-1) != 128) {
        TORCH_CHECK(x.size(-1) == 64 || x.size(-1) == 192, "ln128_gain_bwd: channel width must be 64, 128 or 192");
        return w64::ln128_gain_bwd(dy, x, mean, rstd, w_raw, w_gain);
    }
    const c10::cuda::CUDAGuard device_guard(x.device());
    auto dy_c = dy.contiguous().view({-1, 128});
    auto x_base = (x.stride(-1) == 1) ? x : x.contiguous();
    auto x_flat = x_base.reshape({-1, 128});
    if ((x_flat.stride(0) & 7) != 0) {
        x_flat = x_flat.contiguous();
    }
    int64_t M = x_flat.size(0);
    int64_t row_stride = x_flat.stride(0);
    auto dx = torch::empty({M, 128}, dy_c.options());
    int num_ctas = pick_ln_ctas(M);
    auto p_dw = torch::empty({num_ctas, 128}, w_raw.options());
    auto p_db = torch::empty({num_ctas, 128}, w_raw.options());
    auto dw = torch::empty({128}, w_raw.options());
    auto db = torch::empty({128}, w_raw.options());

    auto stream = at::cuda::getCurrentCUDAStream();
    if (x.scalar_type() == torch::kBFloat16) {
        ln128_gain_bwd_stage1_kernel<__nv_bfloat16><<<num_ctas, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(dy_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(x_flat.data_ptr<at::BFloat16>()),
            mean.data_ptr<float>(), rstd.data_ptr<float>(), w_raw.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(dx.data_ptr<at::BFloat16>()),
            p_dw.data_ptr<float>(), p_db.data_ptr<float>(),
            M, row_stride, static_cast<float>(w_gain));
    } else if (x.scalar_type() == torch::kHalf) {
        ln128_gain_bwd_stage1_kernel<__half><<<num_ctas, 128, 0, stream>>>(
            reinterpret_cast<const __half*>(dy_c.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(x_flat.data_ptr<at::Half>()),
            mean.data_ptr<float>(), rstd.data_ptr<float>(), w_raw.data_ptr<float>(),
            reinterpret_cast<__half*>(dx.data_ptr<at::Half>()),
            p_dw.data_ptr<float>(), p_db.data_ptr<float>(),
            M, row_stride, static_cast<float>(w_gain));
    } else {
        TORCH_CHECK(false, "ln128_gain_bwd supports only bf16/fp16");
    }

    ln128_reduce_partials_kernel<<<16, 256, 0, stream>>>(
        p_dw.data_ptr<float>(), p_db.data_ptr<float>(),
        dw.data_ptr<float>(), db.data_ptr<float>(),
        num_ctas, static_cast<float>(w_gain));
    return {dx.view(x.sizes()), dw, db};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> res_ln128_gain_fwd(
    const torch::Tensor& x,
    const torch::Tensor& delta,
    const torch::Tensor& w_raw,
    const torch::Tensor& b,
    double w_gain,
    double eps) {
    if (x.size(-1) != 128) {
        TORCH_CHECK(x.size(-1) == 64 || x.size(-1) == 192, "res_ln128_gain_fwd: channel width must be 64, 128 or 192");
        return w64::res_ln128_gain_fwd(x, delta, w_raw, b, w_gain, eps);
    }
    const c10::cuda::CUDAGuard device_guard(x.device());
    auto x_c = x.contiguous();
    auto d_c = delta.contiguous();
    int64_t M = x_c.numel() / 128;
    auto z_out = torch::empty_like(x_c);
    auto y_out = torch::empty_like(x_c);
    auto mean = torch::empty({M}, x.options().dtype(torch::kFloat32));
    auto rstd = torch::empty({M}, x.options().dtype(torch::kFloat32));

    auto stream = at::cuda::getCurrentCUDAStream();
    int grid = static_cast<int>((M + 7) / 8);
    if (x_c.scalar_type() == torch::kBFloat16) {
        res_ln128_gain_fwd_kernel<__nv_bfloat16><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(d_c.data_ptr<at::BFloat16>()),
            w_raw.data_ptr<float>(), b.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(z_out.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(y_out.data_ptr<at::BFloat16>()),
            mean.data_ptr<float>(), rstd.data_ptr<float>(),
            M, static_cast<float>(w_gain), static_cast<float>(eps));
    } else if (x_c.scalar_type() == torch::kHalf) {
        res_ln128_gain_fwd_kernel<__half><<<grid, 128, 0, stream>>>(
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

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> res_ln128_gain_bwd(
    const torch::Tensor& dz_skip,
    const torch::Tensor& dy,
    const torch::Tensor& z_saved,
    const torch::Tensor& mean,
    const torch::Tensor& rstd,
    const torch::Tensor& w_raw,
    double w_gain) {
    if (z_saved.size(-1) != 128) {
        TORCH_CHECK(z_saved.size(-1) == 64 || z_saved.size(-1) == 192, "res_ln128_gain_bwd: channel width must be 64, 128 or 192");
        return w64::res_ln128_gain_bwd(dz_skip, dy, z_saved, mean, rstd, w_raw, w_gain);
    }
    const c10::cuda::CUDAGuard device_guard(z_saved.device());
    auto dzs_c = dz_skip.contiguous();
    auto dy_c = dy.contiguous();
    auto z_c = z_saved.contiguous();
    int64_t M = z_c.numel() / 128;
    auto dz_tot = torch::empty_like(z_c);
    int num_ctas = pick_ln_ctas(M);
    auto p_dw = torch::empty({num_ctas, 128}, w_raw.options());
    auto p_db = torch::empty({num_ctas, 128}, w_raw.options());
    auto dw = torch::empty({128}, w_raw.options());
    auto db = torch::empty({128}, w_raw.options());

    auto stream = at::cuda::getCurrentCUDAStream();
    if (z_c.scalar_type() == torch::kBFloat16) {
        res_ln128_gain_bwd_stage1_kernel<__nv_bfloat16><<<num_ctas, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(dzs_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(dy_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(z_c.data_ptr<at::BFloat16>()),
            mean.data_ptr<float>(), rstd.data_ptr<float>(), w_raw.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(dz_tot.data_ptr<at::BFloat16>()),
            p_dw.data_ptr<float>(), p_db.data_ptr<float>(),
            M, static_cast<float>(w_gain));
    } else if (z_c.scalar_type() == torch::kHalf) {
        res_ln128_gain_bwd_stage1_kernel<__half><<<num_ctas, 128, 0, stream>>>(
            reinterpret_cast<const __half*>(dzs_c.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(dy_c.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(z_c.data_ptr<at::Half>()),
            mean.data_ptr<float>(), rstd.data_ptr<float>(), w_raw.data_ptr<float>(),
            reinterpret_cast<__half*>(dz_tot.data_ptr<at::Half>()),
            p_dw.data_ptr<float>(), p_db.data_ptr<float>(),
            M, static_cast<float>(w_gain));
    } else {
        TORCH_CHECK(false, "res_ln128_gain_bwd supports only bf16/fp16");
    }

    ln128_reduce_partials_kernel<<<16, 256, 0, stream>>>(
        p_dw.data_ptr<float>(), p_db.data_ptr<float>(),
        dw.data_ptr<float>(), db.data_ptr<float>(),
        num_ctas, static_cast<float>(w_gain));
    return {dz_tot, dw, db};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> gelu_split_ln128_fwd(
    const torch::Tensor& fc1,
    const torch::Tensor& w_raw,
    const torch::Tensor& b,
    double w_gain,
    double eps) {
    if (fc1.size(-1) / 2 != 128) {
        TORCH_CHECK(fc1.size(-1) / 2 == 64 || fc1.size(-1) / 2 == 192, "gelu_split_ln128_fwd: channel width must be 64, 128 or 192");
        return w64::gelu_split_ln128_fwd(fc1, w_raw, b, w_gain, eps);
    }
    const c10::cuda::CUDAGuard device_guard(fc1.device());
    auto fc1_c = fc1.contiguous();
    TORCH_CHECK(fc1_c.size(-1) == 256, "fc1 must have last dim 256");
    int64_t M = fc1_c.numel() / 256;
    auto out_sizes = fc1_c.sizes().vec();
    out_sizes.back() = 128;
    auto a_out = torch::empty(out_sizes, fc1_c.options());
    auto gn_out = torch::empty(out_sizes, fc1_c.options());
    auto mean = torch::empty({M}, fc1.options().dtype(torch::kFloat32));
    auto rstd = torch::empty({M}, fc1.options().dtype(torch::kFloat32));

    auto stream = at::cuda::getCurrentCUDAStream();
    int grid = static_cast<int>((M + 7) / 8);
    if (fc1_c.scalar_type() == torch::kBFloat16) {
        gelu_split_ln128_fwd_kernel<__nv_bfloat16><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(fc1_c.data_ptr<at::BFloat16>()),
            w_raw.data_ptr<float>(), b.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(a_out.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(gn_out.data_ptr<at::BFloat16>()),
            mean.data_ptr<float>(), rstd.data_ptr<float>(),
            M, static_cast<float>(w_gain), static_cast<float>(eps));
    } else if (fc1_c.scalar_type() == torch::kHalf) {
        gelu_split_ln128_fwd_kernel<__half><<<grid, 128, 0, stream>>>(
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

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> gelu_split_ln128_bwd(
    const torch::Tensor& da,
    const torch::Tensor& dgn,
    const torch::Tensor& fc1,
    const torch::Tensor& mean,
    const torch::Tensor& rstd,
    const torch::Tensor& w_raw,
    double w_gain) {
    if (fc1.size(-1) / 2 != 128) {
        TORCH_CHECK(fc1.size(-1) / 2 == 64 || fc1.size(-1) / 2 == 192, "gelu_split_ln128_bwd: channel width must be 64, 128 or 192");
        return w64::gelu_split_ln128_bwd(da, dgn, fc1, mean, rstd, w_raw, w_gain);
    }
    const c10::cuda::CUDAGuard device_guard(fc1.device());
    auto da_c = da.contiguous();
    auto dgn_c = dgn.contiguous();
    auto fc1_c = fc1.contiguous();
    int64_t M = fc1_c.numel() / 256;
    auto dfc1 = torch::empty_like(fc1_c);
    int num_ctas = pick_ln_ctas(M);
    auto p_dw = torch::empty({num_ctas, 128}, w_raw.options());
    auto p_db = torch::empty({num_ctas, 128}, w_raw.options());
    auto dw = torch::empty({128}, w_raw.options());
    auto db = torch::empty({128}, w_raw.options());

    auto stream = at::cuda::getCurrentCUDAStream();
    if (fc1_c.scalar_type() == torch::kBFloat16) {
        gelu_split_ln128_bwd_stage1_kernel<__nv_bfloat16><<<num_ctas, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(da_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(dgn_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(fc1_c.data_ptr<at::BFloat16>()),
            mean.data_ptr<float>(), rstd.data_ptr<float>(), w_raw.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(dfc1.data_ptr<at::BFloat16>()),
            p_dw.data_ptr<float>(), p_db.data_ptr<float>(),
            M, static_cast<float>(w_gain));
    } else if (fc1_c.scalar_type() == torch::kHalf) {
        gelu_split_ln128_bwd_stage1_kernel<__half><<<num_ctas, 128, 0, stream>>>(
            reinterpret_cast<const __half*>(da_c.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(dgn_c.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(fc1_c.data_ptr<at::Half>()),
            mean.data_ptr<float>(), rstd.data_ptr<float>(), w_raw.data_ptr<float>(),
            reinterpret_cast<__half*>(dfc1.data_ptr<at::Half>()),
            p_dw.data_ptr<float>(), p_db.data_ptr<float>(),
            M, static_cast<float>(w_gain));
    } else {
        TORCH_CHECK(false, "gelu_split_ln128_bwd supports only bf16/fp16");
    }

    ln128_reduce_partials_kernel<<<16, 256, 0, stream>>>(
        p_dw.data_ptr<float>(), p_db.data_ptr<float>(),
        dw.data_ptr<float>(), db.data_ptr<float>(),
        num_ctas, static_cast<float>(w_gain));
    return {dfc1, dw, db};
}

torch::Tensor dw3x3_mul_nhwc_fwd(
    const torch::Tensor& gn,
    const torch::Tensor& a,
    const torch::Tensor& weight,
    const torch::Tensor& bias,
    double dw_gain) {
    if (gn.size(-1) != 128) {
        TORCH_CHECK(gn.size(-1) == 64 || gn.size(-1) == 192, "dw3x3_mul_nhwc_fwd: channel width must be 64, 128 or 192");
        return w64::dw3x3_mul_nhwc_fwd(gn, a, weight, bias, dw_gain);
    }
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
    TORCH_CHECK(gn_c.size(3) == 128, "dw3x3_mul_nhwc_fwd requires C=128");
    auto out = torch::empty_like(gn_c);

    int nty = (H + 7) / 8;
    int ntx = (W + 7) / 8;
    dim3 grid(B * nty * ntx, 2);
    auto stream = at::cuda::getCurrentCUDAStream();
    if (gn_c.scalar_type() == torch::kBFloat16) {
        dw3x3_mul_nhwc_fwd_kernel<__nv_bfloat16><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(gn_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(a_c.data_ptr<at::BFloat16>()),
            w_flat.data_ptr<float>(), b_c.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
            B, H, W, nty, ntx, static_cast<float>(dw_gain));
    } else if (gn_c.scalar_type() == torch::kHalf) {
        dw3x3_mul_nhwc_fwd_kernel<__half><<<grid, 256, 0, stream>>>(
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

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> dw3x3_mul_nhwc_bwd(
    const torch::Tensor& dout,
    const torch::Tensor& gn,
    const torch::Tensor& a,
    const torch::Tensor& weight,
    const torch::Tensor& bias,
    double dw_gain) {
    if (gn.size(-1) != 128) {
        TORCH_CHECK(gn.size(-1) == 64 || gn.size(-1) == 192, "dw3x3_mul_nhwc_bwd: channel width must be 64, 128 or 192");
        return w64::dw3x3_mul_nhwc_bwd(dout, gn, a, weight, bias, dw_gain);
    }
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
    int sm = get_sm_count();
    int max_groups = (sm <= 96) ? (sm * 2) : 256;
    int num_groups = std::min(max_groups, total_tiles);

    auto dgn = torch::empty_like(gn_c);
    auto da = torch::empty_like(a_c);
    auto p_all = torch::empty({num_groups, 10, 128}, weight.options().dtype(torch::kFloat32));
    auto dw = torch::empty({128, 1, 3, 3}, weight.options().dtype(torch::kFloat32));
    auto db = torch::empty({128}, bias.options().dtype(torch::kFloat32));

    dim3 grid(num_groups, 2);
    auto stream = at::cuda::getCurrentCUDAStream();
    if (gn_c.scalar_type() == torch::kBFloat16) {
        dw3x3_mul_nhwc_bwd_stage1_kernel<__nv_bfloat16><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(dout_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(gn_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(a_c.data_ptr<at::BFloat16>()),
            w_flat.data_ptr<float>(), b_c.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(dgn.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(da.data_ptr<at::BFloat16>()),
            p_all.data_ptr<float>(),
            B, H, W, nty, ntx, total_tiles, static_cast<float>(dw_gain));
        dw3x3_reduce_partials_kernel<__nv_bfloat16><<<40, 256, 0, stream>>>(
            p_all.data_ptr<float>(),
            dw.data_ptr<float>(), db.data_ptr<float>(),
            num_groups, static_cast<float>(dw_gain));
    } else if (gn_c.scalar_type() == torch::kHalf) {
        dw3x3_mul_nhwc_bwd_stage1_kernel<__half><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __half*>(dout_c.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(gn_c.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(a_c.data_ptr<at::Half>()),
            w_flat.data_ptr<float>(), b_c.data_ptr<float>(),
            reinterpret_cast<__half*>(dgn.data_ptr<at::Half>()),
            reinterpret_cast<__half*>(da.data_ptr<at::Half>()),
            p_all.data_ptr<float>(),
            B, H, W, nty, ntx, total_tiles, static_cast<float>(dw_gain));
        dw3x3_reduce_partials_kernel<__half><<<40, 256, 0, stream>>>(
            p_all.data_ptr<float>(),
            dw.data_ptr<float>(), db.data_ptr<float>(),
            num_groups, static_cast<float>(dw_gain));
    } else {
        TORCH_CHECK(false, "dw3x3_mul_nhwc_bwd supports only bf16/fp16");
    }
    return {dgn, da, dw, db};
}

torch::Tensor bias_sum_bwd(const torch::Tensor& dy) {
    const c10::cuda::CUDAGuard device_guard(dy.device());
    auto dy_c = dy.contiguous();
    int C = static_cast<int>(dy_c.size(-1));
    TORCH_CHECK((C % 32) == 0, "bias_sum_bwd requires C % 32 == 0");
    int64_t M = dy_c.numel() / C;
    const int sm = get_sm_count();
    auto stream = at::cuda::getCurrentCUDAStream();
    auto db = torch::empty({C}, dy_c.options().dtype(torch::kFloat32));
    if ((C % 64) == 0) {
        int n_cg = C / 64;
        int target_ctas = sm * 4;
        int G = std::max(16, std::min(256, (target_ctas + n_cg - 1) / n_cg));
        G = static_cast<int>(std::min<int64_t>(G, std::max<int64_t>(1, (M + 15) / 16)));
        auto partial = torch::empty({G, C}, dy_c.options().dtype(torch::kFloat32));
        dim3 grid(G, n_cg);
        if (dy_c.scalar_type() == torch::kBFloat16) {
            bias_sum_bwd_stage1_v64_kernel<__nv_bfloat16><<<grid, 128, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(dy_c.data_ptr<at::BFloat16>()),
                partial.data_ptr<float>(), M, C);
            bias_sum_bwd_stage2_kernel<__nv_bfloat16><<<C / 32, 256, 0, stream>>>(
                partial.data_ptr<float>(), db.data_ptr<float>(), G, C);
        } else if (dy_c.scalar_type() == torch::kHalf) {
            bias_sum_bwd_stage1_v64_kernel<__half><<<grid, 128, 0, stream>>>(
                reinterpret_cast<const __half*>(dy_c.data_ptr<at::Half>()),
                partial.data_ptr<float>(), M, C);
            bias_sum_bwd_stage2_kernel<__half><<<C / 32, 256, 0, stream>>>(
                partial.data_ptr<float>(), db.data_ptr<float>(), G, C);
        } else {
            TORCH_CHECK(false, "bias_sum_bwd supports only bf16/fp16");
        }
    } else {
        int n_cg = C / 32;
        int target_ctas = sm * 4;
        int G = std::max(16, std::min(256, (target_ctas + n_cg - 1) / n_cg));
        G = static_cast<int>(std::min<int64_t>(G, std::max<int64_t>(1, (M + 15) / 16)));
        auto partial = torch::empty({G, C}, dy_c.options().dtype(torch::kFloat32));
        dim3 grid(G, n_cg);
        if (dy_c.scalar_type() == torch::kBFloat16) {
            bias_sum_bwd_stage1_kernel<__nv_bfloat16><<<grid, 128, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(dy_c.data_ptr<at::BFloat16>()),
                partial.data_ptr<float>(), M, C);
            bias_sum_bwd_stage2_kernel<__nv_bfloat16><<<C / 32, 256, 0, stream>>>(
                partial.data_ptr<float>(), db.data_ptr<float>(), G, C);
        } else if (dy_c.scalar_type() == torch::kHalf) {
            bias_sum_bwd_stage1_kernel<__half><<<grid, 128, 0, stream>>>(
                reinterpret_cast<const __half*>(dy_c.data_ptr<at::Half>()),
                partial.data_ptr<float>(), M, C);
            bias_sum_bwd_stage2_kernel<__half><<<C / 32, 256, 0, stream>>>(
                partial.data_ptr<float>(), db.data_ptr<float>(), G, C);
        } else {
            TORCH_CHECK(false, "bias_sum_bwd supports only bf16/fp16");
        }
    }
    return db;
}

torch::Tensor signed_permute128_fwd(
    const torch::Tensor& x,
    const torch::Tensor& perm_idx,
    const torch::Tensor& perm_sgn) {
    const c10::cuda::CUDAGuard device_guard(x.device());
    auto x_c = x.contiguous();
    auto idx_c = perm_idx.contiguous();
    auto sgn_c = perm_sgn.contiguous();
    TORCH_CHECK(x_c.size(-1) == 128 && x_c.scalar_type() == torch::kFloat32, "signed_permute128 requires FP32 C=128");
    int64_t M = x_c.numel() / 128;
    auto out = torch::empty_like(x_c);
    auto stream = at::cuda::getCurrentCUDAStream();
    int grid = static_cast<int>((M + 3) / 4);
    signed_permute128_fp32_kernel<false><<<grid, 128, 0, stream>>>(
        x_c.data_ptr<float>(), idx_c.data_ptr<int64_t>(), sgn_c.data_ptr<float>(),
        out.data_ptr<float>(), M);
    return out;
}

torch::Tensor signed_permute128_bwd(
    const torch::Tensor& dy,
    const torch::Tensor& inv_perm_idx,
    const torch::Tensor& perm_sgn) {
    const c10::cuda::CUDAGuard device_guard(dy.device());
    auto dy_c = dy.contiguous();
    auto idx_c = inv_perm_idx.contiguous();
    auto sgn_c = perm_sgn.contiguous();
    TORCH_CHECK(dy_c.size(-1) == 128 && dy_c.scalar_type() == torch::kFloat32, "signed_permute128_bwd requires FP32 C=128");
    int64_t M = dy_c.numel() / 128;
    auto dx = torch::empty_like(dy_c);
    auto stream = at::cuda::getCurrentCUDAStream();
    int grid = static_cast<int>((M + 3) / 4);
    signed_permute128_fp32_kernel<true><<<grid, 128, 0, stream>>>(
        dy_c.data_ptr<float>(), idx_c.data_ptr<int64_t>(), sgn_c.data_ptr<float>(),
        dx.data_ptr<float>(), M);
    return dx;
}

torch::Tensor qkvg_wn_fwd(
    const torch::Tensor& w_raw,
    const torch::Tensor& wn_gain,
    double wn_scale,
    int64_t out_dtype_code) {
    if (w_raw.size(1) != 128) {
        TORCH_CHECK(w_raw.size(1) == 64 || w_raw.size(1) == 192, "qkvg_wn_fwd: channel width must be 64, 128 or 192");
        return w64::qkvg_wn_fwd(w_raw, wn_gain, wn_scale, out_dtype_code);
    }
    // out_dtype_code: 0 = bf16, 1 = fp16
    const c10::cuda::CUDAGuard device_guard(w_raw.device());
    auto w_c = w_raw.contiguous();
    auto g_c = wn_gain.contiguous();
    TORCH_CHECK(w_c.size(0) == 448 && w_c.size(1) == 128 && g_c.size(0) == 320);
    auto dtype = (out_dtype_code == 0) ? torch::kBFloat16 : torch::kHalf;
    auto w_eff = torch::empty({448, 128}, w_c.options().dtype(dtype));

    auto stream = at::cuda::getCurrentCUDAStream();
    int grid = 448 / 4;
    if (dtype == torch::kBFloat16) {
        qkvg_wn_fwd_kernel<__nv_bfloat16><<<grid, 128, 0, stream>>>(
            w_c.data_ptr<float>(), g_c.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(w_eff.data_ptr<at::BFloat16>()),
            static_cast<float>(wn_scale));
    } else {
        qkvg_wn_fwd_kernel<__half><<<grid, 128, 0, stream>>>(
            w_c.data_ptr<float>(), g_c.data_ptr<float>(),
            reinterpret_cast<__half*>(w_eff.data_ptr<at::Half>()),
            static_cast<float>(wn_scale));
    }
    return w_eff;
}

std::tuple<torch::Tensor, torch::Tensor> qkvg_wn_bwd(
    const torch::Tensor& dw_eff,
    const torch::Tensor& w_raw,
    const torch::Tensor& wn_gain,
    double wn_scale) {
    if (w_raw.size(1) != 128) {
        TORCH_CHECK(w_raw.size(1) == 64 || w_raw.size(1) == 192, "qkvg_wn_bwd: channel width must be 64, 128 or 192");
        return w64::qkvg_wn_bwd(dw_eff, w_raw, wn_gain, wn_scale);
    }
    const c10::cuda::CUDAGuard device_guard(w_raw.device());
    auto dw_c = dw_eff.contiguous();
    auto w_c = w_raw.contiguous();
    auto g_c = wn_gain.contiguous();
    auto dw_raw = torch::empty({448, 128}, w_c.options());
    auto dwn_gain = torch::empty({320}, g_c.options());

    auto stream = at::cuda::getCurrentCUDAStream();
    int grid = 448 / 4;
    if (dw_c.scalar_type() == torch::kBFloat16) {
        qkvg_wn_bwd_kernel<__nv_bfloat16><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(dw_c.data_ptr<at::BFloat16>()),
            w_c.data_ptr<float>(), g_c.data_ptr<float>(),
            dw_raw.data_ptr<float>(), dwn_gain.data_ptr<float>(),
            static_cast<float>(wn_scale));
    } else if (dw_c.scalar_type() == torch::kHalf) {
        qkvg_wn_bwd_kernel<__half><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const __half*>(dw_c.data_ptr<at::Half>()),
            w_c.data_ptr<float>(), g_c.data_ptr<float>(),
            dw_raw.data_ptr<float>(), dwn_gain.data_ptr<float>(),
            static_cast<float>(wn_scale));
    } else {
        TORCH_CHECK(false, "qkvg_wn_bwd supports only bf16/fp16");
    }
    return {dw_raw, dwn_gain};
}

// ===========================================================================
// 6. Autotuned Linear Backward (dw + db): BGRADB vs Plain cuBLASLt vs matmul
//    Supports direct FP32 dw/db output (eliminating 1,552 cast kernels!) and
//    automatically selects the fastest path per (GPU, M, N, K, dtype, out_fp32).
// ===========================================================================
namespace {
struct LtBgradKey {
    int dev;
    int64_t M, N, K;
    int dtype;    // 0 = bf16, 1 = fp16
    int out_fp32; // 0 = 16-bit, 1 = fp32
    bool operator==(const LtBgradKey& o) const {
        return dev == o.dev && M == o.M && N == o.N && K == o.K &&
               dtype == o.dtype && out_fp32 == o.out_fp32;
    }
};
struct LtBgradKeyHash {
    size_t operator()(const LtBgradKey& k) const {
        return (static_cast<size_t>(k.M) * 1315423911ULL) ^
               (static_cast<size_t>(k.N) << 18) ^
               (static_cast<size_t>(k.K) << 6) ^
               (static_cast<size_t>(k.dev) << 3) ^
               (static_cast<size_t>(k.dtype) << 1) ^
               static_cast<size_t>(k.out_fp32);
    }
};
struct LtBgradPlan {
    // mode: 0 = cuBLASLt BGRADB, 1 = cuBLASLt plain GEMM + bias_sum_bwd, 2 = torch::matmul + bias_sum_bwd
    int mode = 2;
    cublasLtMatmulDesc_t opDesc = nullptr;
    cublasLtMatrixLayout_t aDesc = nullptr, bDesc = nullptr, cDesc = nullptr;
    cublasLtMatmulAlgo_t algo;
    size_t ws_bytes = 0;
};
static std::mutex g_lt_mu;
static std::unordered_map<LtBgradKey, LtBgradPlan, LtBgradKeyHash> g_lt_plans;
static constexpr size_t kLtWsBytes = 8 * 1024 * 1024;

struct LtApi {
    decltype(&cublasLtMatmulDescCreate) desc_create = nullptr;
    decltype(&cublasLtMatmulDescDestroy) desc_destroy = nullptr;
    decltype(&cublasLtMatmulDescSetAttribute) desc_set_attr = nullptr;
    decltype(&cublasLtMatrixLayoutCreate) layout_create = nullptr;
    decltype(&cublasLtMatrixLayoutDestroy) layout_destroy = nullptr;
    decltype(&cublasLtMatmulPreferenceCreate) pref_create = nullptr;
    decltype(&cublasLtMatmulPreferenceDestroy) pref_destroy = nullptr;
    decltype(&cublasLtMatmulPreferenceSetAttribute) pref_set_attr = nullptr;
    decltype(&cublasLtMatmulAlgoGetHeuristic) algo_heuristic = nullptr;
    decltype(&cublasLtMatmul) matmul = nullptr;
    bool ok = false;
};

static const LtApi& get_lt_api() {
    static const LtApi api = []() {
        LtApi a{};
#if defined(_WIN32)
        a.desc_create = &cublasLtMatmulDescCreate;
        a.desc_destroy = &cublasLtMatmulDescDestroy;
        a.desc_set_attr = &cublasLtMatmulDescSetAttribute;
        a.layout_create = &cublasLtMatrixLayoutCreate;
        a.layout_destroy = &cublasLtMatrixLayoutDestroy;
        a.pref_create = &cublasLtMatmulPreferenceCreate;
        a.pref_destroy = &cublasLtMatmulPreferenceDestroy;
        a.pref_set_attr = &cublasLtMatmulPreferenceSetAttribute;
        a.algo_heuristic = &cublasLtMatmulAlgoGetHeuristic;
        a.matmul = &cublasLtMatmul;
        a.ok = true;
#else
        int rt_ver = 0;
        cudaRuntimeGetVersion(&rt_ver);
        const int cu_maj = rt_ver / 1000;
        char soname[64];
        std::snprintf(soname, sizeof(soname), "libcublasLt.so.%d", cu_maj);
        // Bind strictly to the libcublasLt matching PyTorch's CUDA runtime major version
        // (avoids ABI crash if another package e.g. TensorFlow preloaded libcublasLt.so.12).
        void* h = dlopen(soname, RTLD_LAZY | RTLD_NOLOAD);
        if (!h) {
            h = dlopen(soname, RTLD_LAZY | RTLD_LOCAL);
        }
        if (h) {
            using GetVerFn = size_t (*)();
            auto get_ver = reinterpret_cast<GetVerFn>(dlsym(h, "cublasLtGetVersion"));
            const int lt_maj = get_ver ? static_cast<int>(get_ver() / 10000) : cu_maj;
            if (lt_maj == cu_maj) {
                a.desc_create = reinterpret_cast<decltype(a.desc_create)>(dlsym(h, "cublasLtMatmulDescCreate"));
                a.desc_destroy = reinterpret_cast<decltype(a.desc_destroy)>(dlsym(h, "cublasLtMatmulDescDestroy"));
                a.desc_set_attr = reinterpret_cast<decltype(a.desc_set_attr)>(dlsym(h, "cublasLtMatmulDescSetAttribute"));
                a.layout_create = reinterpret_cast<decltype(a.layout_create)>(dlsym(h, "cublasLtMatrixLayoutCreate"));
                a.layout_destroy = reinterpret_cast<decltype(a.layout_destroy)>(dlsym(h, "cublasLtMatrixLayoutDestroy"));
                a.pref_create = reinterpret_cast<decltype(a.pref_create)>(dlsym(h, "cublasLtMatmulPreferenceCreate"));
                a.pref_destroy = reinterpret_cast<decltype(a.pref_destroy)>(dlsym(h, "cublasLtMatmulPreferenceDestroy"));
                a.pref_set_attr = reinterpret_cast<decltype(a.pref_set_attr)>(dlsym(h, "cublasLtMatmulPreferenceSetAttribute"));
                a.algo_heuristic = reinterpret_cast<decltype(a.algo_heuristic)>(dlsym(h, "cublasLtMatmulAlgoGetHeuristic"));
                a.matmul = reinterpret_cast<decltype(a.matmul)>(dlsym(h, "cublasLtMatmul"));
                a.ok = a.desc_create && a.desc_destroy && a.desc_set_attr &&
                       a.layout_create && a.layout_destroy &&
                       a.pref_create && a.pref_destroy && a.pref_set_attr &&
                       a.algo_heuristic && a.matmul;
            }
        }
#endif
        return a;
    }();
    return api;
}
}  // namespace

std::tuple<torch::Tensor, torch::Tensor> linear_bwd_dw_db(
    const torch::Tensor& dy,
    const torch::Tensor& x,
    bool out_fp32) {
    const c10::cuda::CUDAGuard device_guard(dy.device());
    auto dy_c = dy.contiguous();
    auto x_c = x.contiguous();
    const int64_t M = dy_c.size(0);
    const int64_t N = dy_c.size(1);
    const int64_t K = x_c.size(1);
    const int dev = dy_c.get_device();
    const int dt = (dy_c.scalar_type() == torch::kBFloat16) ? 0 : 1;
    const cudaDataType_t idt = (dt == 0) ? CUDA_R_16BF : CUDA_R_16F;
    const cudaDataType_t odt = out_fp32 ? CUDA_R_32F : idt;
    const auto out_scalar = out_fp32 ? torch::kFloat32 : dy_c.scalar_type();

    auto run_matmul_fb = [&]() -> std::tuple<torch::Tensor, torch::Tensor> {
        auto dw_fb = out_fp32
            ? torch::matmul(dy_c.to(torch::kFloat32).t(), x_c.to(torch::kFloat32))
            : torch::matmul(dy_c.t(), x_c);
        auto db_fb = bias_sum_bwd(dy_c);
        if (!out_fp32) db_fb = db_fb.to(dy_c.scalar_type());
        return {dw_fb, db_fb};
    };

    // Fallback cleanly if SM < 8.0, cuBLASLt runtime unavailable, or unsupported shape/dtype
    const auto& lt = get_lt_api();
    auto* prop = at::cuda::getCurrentDeviceProperties();
    if (!lt.ok || !prop || prop->major < 8 || (N % 8) != 0 || (K % 8) != 0 ||
        (dy_c.scalar_type() != torch::kBFloat16 && dy_c.scalar_type() != torch::kHalf)) {
        return run_matmul_fb();
    }

    cublasLtHandle_t handle = at::cuda::getCurrentCUDABlasLtHandle();
    auto stream = at::cuda::getCurrentCUDAStream();
    LtBgradPlan plan;
    {
        std::lock_guard<std::mutex> lock(g_lt_mu);
        LtBgradKey key{dev, M, N, K, dt, out_fp32 ? 1 : 0};
        auto pit = g_lt_plans.find(key);
        if (pit == g_lt_plans.end()) {
            LtBgradPlan p;
            p.mode = 2;
            cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
            const bool can_time = (cudaStreamIsCapturing(stream, &cap) == cudaSuccess &&
                                   cap == cudaStreamCaptureStatusNone);
            auto ws_tmp = torch::empty({static_cast<int64_t>(kLtWsBytes)}, dy_c.options().dtype(torch::kByte));
            void* ws = ws_tmp.data_ptr();
            if (ws != nullptr) {
                auto dw_tmp = torch::empty({N, K}, dy_c.options().dtype(out_scalar));
                auto db_tmp = torch::empty({N}, dy_c.options().dtype(out_scalar));
                auto build_lt = [&](bool use_bgrad, LtBgradPlan& cand, float& best_ms) -> bool {
                    if (lt.desc_create(&cand.opDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) {
                        return false;
                    }
                    cublasOperation_t opA = CUBLAS_OP_N, opB = CUBLAS_OP_T;
                    lt.desc_set_attr(cand.opDesc, CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA));
                    lt.desc_set_attr(cand.opDesc, CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB));
                    if (use_bgrad) {
                        cublasLtEpilogue_t epi = CUBLASLT_EPILOGUE_BGRADB;
                        lt.desc_set_attr(cand.opDesc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epi, sizeof(epi));
                        lt.desc_set_attr(cand.opDesc, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &odt, sizeof(odt));
                        void* bptr = db_tmp.data_ptr();
                        lt.desc_set_attr(cand.opDesc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bptr, sizeof(bptr));
                    }
                    lt.layout_create(&cand.aDesc, idt, K, M, K);
                    lt.layout_create(&cand.bDesc, idt, N, M, N);
                    lt.layout_create(&cand.cDesc, odt, K, N, K);

                    cublasLtMatmulPreference_t pref = nullptr;
                    lt.pref_create(&pref);
                    size_t ws_lim = kLtWsBytes;
                    lt.pref_set_attr(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_lim, sizeof(ws_lim));
                    cublasLtMatmulHeuristicResult_t res[16];
                    int returned = 0;
                    cublasStatus_t st = lt.algo_heuristic(
                        handle, cand.opDesc, cand.aDesc, cand.bDesc, cand.cDesc, cand.cDesc, pref, 16, res, &returned);
                    lt.pref_destroy(pref);
                    if (st != CUBLAS_STATUS_SUCCESS || returned <= 0) {
                        lt.layout_destroy(cand.aDesc);
                        lt.layout_destroy(cand.bDesc);
                        lt.layout_destroy(cand.cDesc);
                        lt.desc_destroy(cand.opDesc);
                        cand = LtBgradPlan{};
                        return false;
                    }
                    cand.algo = res[0].algo;
                    cand.ws_bytes = res[0].workspaceSize;
                    cand.mode = use_bgrad ? 0 : 1;
                    best_ms = 1e30f;
                    if (can_time) {
                        const float alpha = 1.0f, beta = 0.0f;
                        cudaEvent_t ev0 = nullptr, ev1 = nullptr;
                        if (cudaEventCreate(&ev0) == cudaSuccess && cudaEventCreate(&ev1) == cudaSuccess) {
                            for (int i = 0; i < returned; ++i) {
                                if (lt.matmul(handle, cand.opDesc, &alpha, x_c.data_ptr(), cand.aDesc,
                                              dy_c.data_ptr(), cand.bDesc, &beta, dw_tmp.data_ptr(), cand.cDesc,
                                              dw_tmp.data_ptr(), cand.cDesc, &res[i].algo, ws, kLtWsBytes,
                                              stream) != CUBLAS_STATUS_SUCCESS) {
                                    continue;
                                }
                                lt.matmul(handle, cand.opDesc, &alpha, x_c.data_ptr(), cand.aDesc,
                                          dy_c.data_ptr(), cand.bDesc, &beta, dw_tmp.data_ptr(), cand.cDesc,
                                          dw_tmp.data_ptr(), cand.cDesc, &res[i].algo, ws, kLtWsBytes, stream);
                                cudaEventRecord(ev0, stream);
                                for (int it = 0; it < 6; ++it) {
                                    lt.matmul(handle, cand.opDesc, &alpha, x_c.data_ptr(), cand.aDesc,
                                              dy_c.data_ptr(), cand.bDesc, &beta, dw_tmp.data_ptr(), cand.cDesc,
                                              dw_tmp.data_ptr(), cand.cDesc, &res[i].algo, ws, kLtWsBytes, stream);
                                }
                                cudaEventRecord(ev1, stream);
                                cudaEventSynchronize(ev1);
                                float ms = 0.0f;
                                cudaEventElapsedTime(&ms, ev0, ev1);
                                if (ms < best_ms) {
                                    best_ms = ms;
                                    cand.algo = res[i].algo;
                                    cand.ws_bytes = res[i].workspaceSize;
                                }
                            }
                            if (!use_bgrad && best_ms < 1e29f) {
                                for (int w = 0; w < 2; ++w) {
                                    lt.matmul(handle, cand.opDesc, &alpha, x_c.data_ptr(), cand.aDesc,
                                              dy_c.data_ptr(), cand.bDesc, &beta, dw_tmp.data_ptr(), cand.cDesc,
                                              dw_tmp.data_ptr(), cand.cDesc, &cand.algo, ws, kLtWsBytes, stream);
                                    auto b_t = bias_sum_bwd(dy_c);
                                    if (!out_fp32) b_t = b_t.to(dy_c.scalar_type());
                                }
                                cudaEventRecord(ev0, stream);
                                for (int it = 0; it < 6; ++it) {
                                    lt.matmul(handle, cand.opDesc, &alpha, x_c.data_ptr(), cand.aDesc,
                                              dy_c.data_ptr(), cand.bDesc, &beta, dw_tmp.data_ptr(), cand.cDesc,
                                              dw_tmp.data_ptr(), cand.cDesc, &cand.algo, ws, kLtWsBytes, stream);
                                    auto b_t = bias_sum_bwd(dy_c);
                                    if (!out_fp32) b_t = b_t.to(dy_c.scalar_type());
                                }
                                cudaEventRecord(ev1, stream);
                                cudaEventSynchronize(ev1);
                                cudaEventElapsedTime(&best_ms, ev0, ev1);
                            }
                            cudaEventDestroy(ev0);
                            cudaEventDestroy(ev1);
                        }
                    }
                    return true;
                };

                auto destroy_lt = [&](LtBgradPlan& c) {
                    if (c.aDesc) lt.layout_destroy(c.aDesc);
                    if (c.bDesc) lt.layout_destroy(c.bDesc);
                    if (c.cDesc) lt.layout_destroy(c.cDesc);
                    if (c.opDesc) lt.desc_destroy(c.opDesc);
                    c = LtBgradPlan{};
                };

                LtBgradPlan c_bgrad, c_plain;
                float ms_bgrad = 1e30f, ms_plain = 1e30f, ms_mm = 1e30f;
                const bool ok_bgrad = build_lt(true, c_bgrad, ms_bgrad);
                if (!can_time) {
                    if (ok_bgrad) {
                        p = c_bgrad;
                    }
                } else {
                    const bool ok_plain = build_lt(false, c_plain, ms_plain);
                    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
                    if (cudaEventCreate(&ev0) == cudaSuccess && cudaEventCreate(&ev1) == cudaSuccess) {
                        for (int w = 0; w < 2; ++w) { auto r = run_matmul_fb(); (void)r; }
                        cudaEventRecord(ev0, stream);
                        for (int it = 0; it < 6; ++it) { auto r = run_matmul_fb(); (void)r; }
                        cudaEventRecord(ev1, stream);
                        cudaEventSynchronize(ev1);
                        cudaEventElapsedTime(&ms_mm, ev0, ev1);
                        cudaEventDestroy(ev0);
                        cudaEventDestroy(ev1);
                    }
                    if (ok_bgrad && ms_bgrad <= ms_plain && ms_bgrad <= ms_mm) {
                        p = c_bgrad;
                        if (ok_plain) destroy_lt(c_plain);
                    } else if (ok_plain && ms_plain <= ms_mm) {
                        p = c_plain;
                        if (ok_bgrad) destroy_lt(c_bgrad);
                    } else {
                        p.mode = 2;
                        if (ok_bgrad) destroy_lt(c_bgrad);
                        if (ok_plain) destroy_lt(c_plain);
                    }
                }
            }
            pit = g_lt_plans.emplace(key, p).first;
        }
        plan = pit->second;
    }

    if (plan.mode == 2) {
        return run_matmul_fb();
    }

    // Stream- and CUDA-graph-safe per-call workspace backed by PyTorch's caching allocator.
    torch::Tensor ws_buf;
    void* ws_ptr = nullptr;
    if (plan.ws_bytes > 0) {
        ws_buf = torch::empty({static_cast<int64_t>(plan.ws_bytes)}, dy_c.options().dtype(torch::kByte));
        ws_ptr = ws_buf.data_ptr();
    }

    auto dw = torch::empty({N, K}, dy_c.options().dtype(out_scalar));
    if (plan.mode == 0) {
        auto db = torch::empty({N}, dy_c.options().dtype(out_scalar));
        cublasStatus_t st;
        {
            std::lock_guard<std::mutex> lock(g_lt_mu);
            void* bptr = db.data_ptr();
            lt.desc_set_attr(plan.opDesc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bptr, sizeof(bptr));
            const float alpha = 1.0f, beta = 0.0f;
            st = lt.matmul(
                handle, plan.opDesc, &alpha,
                x_c.data_ptr(), plan.aDesc,
                dy_c.data_ptr(), plan.bDesc,
                &beta,
                dw.data_ptr(), plan.cDesc,
                dw.data_ptr(), plan.cDesc,
                &plan.algo, ws_ptr, plan.ws_bytes, stream);
        }
        if (st != CUBLAS_STATUS_SUCCESS) return run_matmul_fb();
        return {dw, db};
    }

    const float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t st = lt.matmul(
        handle, plan.opDesc, &alpha,
        x_c.data_ptr(), plan.aDesc,
        dy_c.data_ptr(), plan.bDesc,
        &beta,
        dw.data_ptr(), plan.cDesc,
        dw.data_ptr(), plan.cDesc,
        &plan.algo, ws_ptr, plan.ws_bytes, stream);
    if (st != CUBLAS_STATUS_SUCCESS) return run_matmul_fb();
    auto db = bias_sum_bwd(dy_c);
    if (!out_fp32) db = db.to(dy_c.scalar_type());
    return {dw, db};
}

}  // namespace fr_train
