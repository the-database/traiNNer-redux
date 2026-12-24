// Fused skinny linear layers for FlashRelay tiny training (K = 64 input channels, N = 64 / 128 / 224 outputs).
//
// lin_fwd: y = x W^T (+ b) (+ res), x [M, 64] BF16/FP16, W [N, 64] FP32 or x's dtype (converted to x's dtype in
// shared memory, so no per-step weight cast kernels), b FP32, res [M, N] x's dtype. One warp owns 16 token rows at
// a time (grid-stride), the weights stay in shared memory for the CTA's lifetime.
// lin_bwd: dx = dy W, dW = dy^T x (FP32, atomically reduced per CTA), db = sum_rows dy (FP32), in one pass over
// dy and x. Tensor-core mma.sync m16n8k16 (SM80+); the Python side only dispatches here on SM80+.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include "common.cuh"
#include "tc_common.cuh"

namespace fr_train {
namespace {
using namespace tc;

constexpr int LK = 64;        // input channels
constexpr int LKP = LK + 8;   // padded smem row (halves): conflict-free ldmatrix

// W [N][64] (FP32 or T) -> smem T [N][LKP]
template <typename T, typename WT, int N>
__device__ __forceinline__ void load_w(T* ws, const WT* __restrict__ w, int tid, int nthr) {
    if constexpr (sizeof(WT) == 4) {
        for (int i = tid; i < N * LK / 4; i += nthr) {
            const float4 v = reinterpret_cast<const float4*>(w)[i];
            const int r = (i * 4) / LK, c = (i * 4) % LK;
            uint2 p;
            p.x = pack2<T>(v.x, v.y);
            p.y = pack2<T>(v.z, v.w);
            *reinterpret_cast<uint2*>(ws + r * LKP + c) = p;
        }
    } else {
        for (int i = tid; i < N * LK / 8; i += nthr) {
            const uint4 v = reinterpret_cast<const uint4*>(w)[i];
            const int r = (i * 8) / LK, c = (i * 8) % LK;
            *reinterpret_cast<uint4*>(ws + r * LKP + c) = v;
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// forward
// ---------------------------------------------------------------------------------------------------------------
template <typename T, typename WT, int N, bool BIAS, bool RES>
__global__ void __launch_bounds__(256) lin_fwd_kernel(const T* __restrict__ x, const WT* __restrict__ w,
                                                      const float* __restrict__ b, const T* __restrict__ res,
                                                      T* __restrict__ y, int64_t M) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    T* ws = reinterpret_cast<T*>(smem_raw);                 // [N][LKP]
    float* bs = reinterpret_cast<float*>(ws + N * LKP);     // [N]
    T* wtile = reinterpret_cast<T*>(bs + N);                // per warp: x [16][LKP]
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    load_w<T, WT, N>(ws, w, tid, blockDim.x);
    if (BIAS)
        for (int i = tid; i < N; i += blockDim.x) bs[i] = b[i];
    __syncthreads();
    T* xs = wtile + warp * 16 * LKP;
    const int64_t ntiles = (M + 15) / 16;
    const int64_t gw = static_cast<int64_t>(blockIdx.x) * 8 + warp, nw = static_cast<int64_t>(gridDim.x) * 8;
    const int g = lane >> 2, t4 = lane & 3;
    for (int64_t tile = gw; tile < ntiles; tile += nw) {
        const int64_t r0 = tile * 16;
        // x rows -> smem: 16 rows x 8 uint4
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int i = lane + 32 * j, r = i >> 3, c = (i & 7) * 8;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (r0 + r < M) v = *reinterpret_cast<const uint4*>(x + (r0 + r) * LK + c);
            *reinterpret_cast<uint4*>(xs + r * LKP + c) = v;
        }
        __syncwarp();
        uint32_t a[4][4];
#pragma unroll
        for (int ks = 0; ks < 4; ks++) ldsm_x4(a[ks], xs + (lane & 15) * LKP + ks * 16 + (lane >> 4) * 8);
#pragma unroll
        for (int n0 = 0; n0 < N; n0 += 16) {
            float c0[4] = {0.f, 0.f, 0.f, 0.f}, c1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int ks = 0; ks < 4; ks++) {
                uint32_t bq[4];
                // rows n0 + (lane & 7) + ((lane >> 4) << 3), k offset ((lane >> 3) & 1) * 8
                ldsm_x4(bq, ws + (n0 + (lane & 7) + ((lane >> 4) << 3)) * LKP + ks * 16 + ((lane >> 3) & 1) * 8);
                mma16816<MmaType<T>::bf16>(c0, a[ks], bq[0], bq[1]);
                mma16816<MmaType<T>::bf16>(c1, a[ks], bq[2], bq[3]);
            }
            const int ca = n0 + 2 * t4, cb = n0 + 8 + 2 * t4;
            float ba0 = 0.f, ba1 = 0.f, bb0 = 0.f, bb1 = 0.f;
            if (BIAS) ba0 = bs[ca], ba1 = bs[ca + 1], bb0 = bs[cb], bb1 = bs[cb + 1];
            // the matmul's output rounded to T, then the residual added (as y = x W^T + b; y + res)
            auto put = [&](int64_t row, float f0, float f1, float f2, float f3) {
                if (row >= M) return;
                uint32_t oa = pack2<T>(f0, f1), ob = pack2<T>(f2, f3);
                if (RES) {
                    const uint32_t ra = *reinterpret_cast<const uint32_t*>(res + row * N + ca);
                    const uint32_t rb = *reinterpret_cast<const uint32_t*>(res + row * N + cb);
                    oa = pack2<T>(lo_f32<T>(oa) + lo_f32<T>(ra), hi_f32<T>(oa) + hi_f32<T>(ra));
                    ob = pack2<T>(lo_f32<T>(ob) + lo_f32<T>(rb), hi_f32<T>(ob) + hi_f32<T>(rb));
                }
                *reinterpret_cast<uint32_t*>(y + row * N + ca) = oa;
                *reinterpret_cast<uint32_t*>(y + row * N + cb) = ob;
            };
            put(r0 + g, c0[0] + ba0, c0[1] + ba1, c1[0] + bb0, c1[1] + bb1);
            put(r0 + g + 8, c0[2] + ba0, c0[3] + ba1, c1[2] + bb0, c1[3] + bb1);
        }
        __syncwarp();
    }
}

// ---------------------------------------------------------------------------------------------------------------
// backward
// ---------------------------------------------------------------------------------------------------------------
template <int N>
struct BwdSplit;  // dW tiles: m (output channel) tiles of 16 x n (input channel) tiles of 8, per warp
template <>
struct BwdSplit<224> {
    static constexpr int MTW = 2, NTW = 8;
    static __device__ __forceinline__ int mt(int warp, int i) { return warp + 8 * i; }
    static __device__ __forceinline__ int nt0(int) { return 0; }
    static constexpr int MT = 14;
};
template <>
struct BwdSplit<128> {
    static constexpr int MTW = 1, NTW = 8;
    static __device__ __forceinline__ int mt(int warp, int) { return warp; }
    static __device__ __forceinline__ int nt0(int) { return 0; }
    static constexpr int MT = 8;
};
template <>
struct BwdSplit<64> {
    static constexpr int MTW = 1, NTW = 4;
    static __device__ __forceinline__ int mt(int warp, int) { return warp & 3; }
    static __device__ __forceinline__ int nt0(int warp) { return (warp >> 2) * 4; }
    static constexpr int MT = 4;
};

// backward: grid-stride over BM-row tiles, cp.async double-buffered dy / x tiles, W resident in smem
template <typename T, typename WT, int N, bool BIAS, int BM>
__global__ void __launch_bounds__(256) lin_bwd_kernel(const T* __restrict__ dy, const T* __restrict__ x,
                                                      const WT* __restrict__ w, T* __restrict__ dx,
                                                      float* __restrict__ dw, float* __restrict__ db, int64_t M) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ __align__(16) unsigned char smem_raw[];
    constexpr int NP = N + 8;
    constexpr int STAGE = BM * NP + BM * LKP;  // halves per stage
    using S = BwdSplit<N>;
    T* ws = reinterpret_cast<T*>(smem_raw);  // [N][LKP]
    T* st0 = ws + N * LKP;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 2, t4 = lane & 3;
    const int64_t ntiles = (M + BM - 1) / BM;

    auto issue = [&](int64_t tile, int stage) {
        T* ys = st0 + stage * STAGE;
        T* xs = ys + BM * NP;
        const int64_t r0 = tile * BM;
        constexpr int VY = N / 8;
        for (int i = tid; i < BM * VY; i += 256) {
            const int r = i / VY, c = (i % VY) * 8;
            const bool ok = r0 + r < M;
            const T* src = dy + (ok ? (r0 + r) * N + c : 0);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_u32(ys + r * NP + c)), "l"(src),
                         "r"(ok ? 16 : 0));
        }
        for (int i = tid; i < BM * 8; i += 256) {
            const int r = i >> 3, c = (i & 7) * 8;
            const bool ok = r0 + r < M;
            const T* src = x + (ok ? (r0 + r) * LK + c : 0);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_u32(xs + r * LKP + c)), "l"(src),
                         "r"(ok ? 16 : 0));
        }
    };

    if (blockIdx.x < ntiles) issue(blockIdx.x, 0);
    asm volatile("cp.async.commit_group;\n" ::);
    if (dx) load_w<T, WT, N>(ws, w, tid, blockDim.x);

    float acc[S::MTW][S::NTW][4];
#pragma unroll
    for (int i = 0; i < S::MTW; i++)
#pragma unroll
        for (int j = 0; j < S::NTW; j++) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;
    float bacc = 0.f;
    int it = 0;
    for (int64_t tile = blockIdx.x; tile < ntiles; tile += gridDim.x, it++) {
        const int64_t nxt = tile + gridDim.x;
        if (nxt < ntiles) issue(nxt, (it + 1) & 1);
        asm volatile("cp.async.commit_group;\n" ::);
        asm volatile("cp.async.wait_group 1;\n" ::);
        __syncthreads();
        const T* ys = st0 + (it & 1) * STAGE;
        const T* xs = ys + BM * NP;
        const int64_t r0 = tile * BM;
        if (BIAS && tid < N) {
            float s = 0.f;
#pragma unroll 8
            for (int r = 0; r < BM; r++) s += to_f32<T>(ys[r * NP + tid]);
            bacc += s;
        }
        // dW += dy^T x over this tile's BM tokens
#pragma unroll
        for (int ks = 0; ks < BM / 16; ks++) {
            uint32_t bx[S::NTW / 2][4];
#pragma unroll
            for (int p = 0; p < S::NTW / 2; p++) {
                const int n0 = (S::nt0(warp) + 2 * p) * 8;
                ldsm_x4_t(bx[p], xs + (ks * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * LKP + n0 + (lane >> 4) * 8);
            }
#pragma unroll
            for (int i = 0; i < S::MTW; i++) {
                const int mt = S::mt(warp, i);
                if (mt >= S::MT) continue;
                uint32_t a[4];
                ldsm_x4_t(a, ys + (ks * 16 + (lane & 7) + (lane >> 4) * 8) * NP + mt * 16 + ((lane >> 3) & 1) * 8);
#pragma unroll
                for (int p = 0; p < S::NTW / 2; p++) {
                    mma16816<MmaType<T>::bf16>(acc[i][2 * p], a, bx[p][0], bx[p][1]);
                    mma16816<MmaType<T>::bf16>(acc[i][2 * p + 1], a, bx[p][2], bx[p][3]);
                }
            }
        }
        if (dx) {
            // dx [BM][64] = dy [BM][N] W [N][64]: RG row groups of 16 x CG column groups
            constexpr int RG = BM / 16, CG = 8 / RG, NTX = 8 / CG;
            const int rw = (warp % RG) * 16, cw = (warp / RG) * (64 / CG);
            float cx[NTX][4];
#pragma unroll
            for (int j = 0; j < NTX; j++) cx[j][0] = cx[j][1] = cx[j][2] = cx[j][3] = 0.f;
#pragma unroll
            for (int ks = 0; ks < N / 16; ks++) {
                uint32_t a[4];
                ldsm_x4(a, ys + (rw + (lane & 15)) * NP + ks * 16 + (lane >> 4) * 8);
#pragma unroll
                for (int p = 0; p < NTX / 2; p++) {
                    uint32_t bq[4];
                    ldsm_x4_t(bq, ws + (ks * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * LKP + cw + p * 16 + (lane >> 4) * 8);
                    mma16816<MmaType<T>::bf16>(cx[2 * p], a, bq[0], bq[1]);
                    mma16816<MmaType<T>::bf16>(cx[2 * p + 1], a, bq[2], bq[3]);
                }
            }
#pragma unroll
            for (int j = 0; j < NTX; j++) {
                const int c = cw + j * 8 + 2 * t4;
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    const int64_t row = r0 + rw + g + 8 * h;
                    if (row < M) *reinterpret_cast<uint32_t*>(dx + row * LK + c) = pack2<T>(cx[j][2 * h], cx[j][2 * h + 1]);
                }
            }
        }
        __syncthreads();  // stage (it & 1) is refilled by the next iteration's issue
    }
    asm volatile("cp.async.wait_group 0;\n" ::);
    // reduce this CTA's partial dW / db: lane pairs swap halves so each lane holds 4 consecutive columns of one row
#pragma unroll
    for (int i = 0; i < S::MTW; i++) {
        const int mt = S::mt(warp, i);
        if (mt >= S::MT) continue;
#pragma unroll
        for (int j = 0; j < S::NTW; j++) {
            const bool odd = t4 & 1;
            const float s0 = odd ? acc[i][j][0] : acc[i][j][2];
            const float s1 = odd ? acc[i][j][1] : acc[i][j][3];
            const float v0 = __shfl_xor_sync(0xffffffffu, s0, 1);
            const float v1 = __shfl_xor_sync(0xffffffffu, s1, 1);
            const int col = (S::nt0(warp) + j) * 8 + 2 * (t4 & 2);
            const int row = mt * 16 + g + (odd ? 8 : 0);
            const float o0 = odd ? v0 : acc[i][j][0], o1 = odd ? v1 : acc[i][j][1];
            const float o2 = odd ? acc[i][j][2] : v0, o3 = odd ? acc[i][j][3] : v1;
            float* p = dw + row * LK + col;
#if __CUDA_ARCH__ >= 900
            asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};\n" ::"l"(p), "f"(o0), "f"(o1), "f"(o2), "f"(o3)
                         : "memory");
#else
            atomicAdd(p, o0);
            atomicAdd(p + 1, o1);
            atomicAdd(p + 2, o2);
            atomicAdd(p + 3, o3);
#endif
        }
    }
    if (BIAS && tid < N) atomicAdd(db + tid, bacc);
#endif
}

int num_sms() {
    static int n = 0;
    if (!n) {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
    }
    return n;
}

template <typename T, typename WT, int N, bool BIAS, bool RES>
void launch_fwd(const torch::Tensor& x, const torch::Tensor& w, const torch::Tensor* b, const torch::Tensor* res,
                torch::Tensor& y, int64_t M, cudaStream_t s) {
    const size_t smem = static_cast<size_t>(N) * LKP * 2 + N * 4 + 8 * 16 * LKP * 2;
    auto k = lin_fwd_kernel<T, WT, N, BIAS, RES>;
    static int occ = 0;
    if (!occ) {
        cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, k, 256, smem);
        occ = std::max(occ, 1);
    }
    const int64_t tiles = (M + 15) / 16;
    const int grid = static_cast<int>(std::min<int64_t>((tiles + 7) / 8, static_cast<int64_t>(num_sms()) * occ));
    k<<<std::max(grid, 1), 256, smem, s>>>(
        reinterpret_cast<const T*>(x.data_ptr()), reinterpret_cast<const WT*>(w.data_ptr()),
        BIAS ? b->data_ptr<float>() : nullptr, RES ? reinterpret_cast<const T*>(res->data_ptr()) : nullptr,
        reinterpret_cast<T*>(y.data_ptr()), M);
}

template <typename T, typename WT, int N, bool BIAS>
void launch_bwd(const torch::Tensor& dy, const torch::Tensor& x, const torch::Tensor& w, torch::Tensor* dx,
                torch::Tensor& dw, torch::Tensor* db, int64_t M, cudaStream_t s) {
    // BM = 32 at N = 224 keeps two stages + W under the 99 KB opt-in of SM86/89/120
    constexpr int BM = N > 128 ? 32 : 64;
    const size_t smem = (static_cast<size_t>(N) * LKP + 2 * (BM * (N + 8) + BM * LKP)) * 2;
    auto k = lin_bwd_kernel<T, WT, N, BIAS, BM>;
    static int occ = 0;
    if (!occ) {
        cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, k, 256, smem);
        occ = std::max(occ, 1);
    }
    const int64_t tiles = (M + BM - 1) / BM;
    // one CTA per SM: each CTA's partial dW costs N x 64 atomics, so more CTAs only add reduction traffic
    // (5090: 1 CTA/SM 9.3 / 15.1 / 26.2 us at N = 64 / 128 / 224 vs 12.6 / 15.4 / 26.4 at 2 CTAs/SM)
    (void)occ;
    const int grid = static_cast<int>(std::min<int64_t>(tiles, static_cast<int64_t>(num_sms())));
    k<<<std::max(grid, 1), 256, smem, s>>>(
        reinterpret_cast<const T*>(dy.data_ptr()), reinterpret_cast<const T*>(x.data_ptr()),
        reinterpret_cast<const WT*>(w.data_ptr()), dx ? reinterpret_cast<T*>(dx->data_ptr()) : nullptr,
        dw.data_ptr<float>(), BIAS ? db->data_ptr<float>() : nullptr, M);
}

template <typename T, typename WT>
void dispatch_fwd(const torch::Tensor& x, const torch::Tensor& w, const torch::Tensor* b, const torch::Tensor* res,
                  torch::Tensor& y, int64_t M, int N, cudaStream_t s) {
#define FR_LIN_F(NN)                                                                         \
    if (N == NN) {                                                                           \
        if (b && res) return launch_fwd<T, WT, NN, true, true>(x, w, b, res, y, M, s);       \
        if (b) return launch_fwd<T, WT, NN, true, false>(x, w, b, res, y, M, s);             \
        if (res) return launch_fwd<T, WT, NN, false, true>(x, w, b, res, y, M, s);           \
        return launch_fwd<T, WT, NN, false, false>(x, w, b, res, y, M, s);                   \
    }
    FR_LIN_F(64)
    FR_LIN_F(128)
    FR_LIN_F(224)
#undef FR_LIN_F
    TORCH_CHECK(false, "fused_linear: unsupported N ", N);
}

template <typename T, typename WT>
void dispatch_bwd(const torch::Tensor& dy, const torch::Tensor& x, const torch::Tensor& w, torch::Tensor* dx,
                  torch::Tensor& dw, torch::Tensor* db, int64_t M, int N, cudaStream_t s) {
#define FR_LIN_B(NN)                                                               \
    if (N == NN) {                                                                 \
        if (db) return launch_bwd<T, WT, NN, true>(dy, x, w, dx, dw, db, M, s);    \
        return launch_bwd<T, WT, NN, false>(dy, x, w, dx, dw, db, M, s);           \
    }
    FR_LIN_B(64)
    FR_LIN_B(128)
    FR_LIN_B(224)
#undef FR_LIN_B
    TORCH_CHECK(false, "fused_linear: unsupported N ", N);
}

}  // namespace

bool fused_linear_supported(int64_t k, int64_t n) { return k == LK && (n == 64 || n == 128 || n == 224); }

torch::Tensor fused_linear_fwd(const torch::Tensor& x, const torch::Tensor& w, const c10::optional<torch::Tensor>& b,
                               const c10::optional<torch::Tensor>& res) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.size(-1) == LK, "fused_linear: x must be contiguous [..., 64]");
    TORCH_CHECK(x.scalar_type() == torch::kBFloat16 || x.scalar_type() == torch::kHalf, "fused_linear: bf16/fp16 x");
    TORCH_CHECK(w.is_contiguous() && w.dim() == 2 && w.size(1) == LK, "fused_linear: w [N, 64] contiguous");
    TORCH_CHECK(w.scalar_type() == torch::kFloat || w.scalar_type() == x.scalar_type(), "fused_linear: w dtype");
    const int N = static_cast<int>(w.size(0));
    TORCH_CHECK(fused_linear_supported(LK, N), "fused_linear: unsupported N ", N);
    if (b) TORCH_CHECK(b->scalar_type() == torch::kFloat && b->is_contiguous() && b->numel() == N, "fused_linear: b fp32 [N]");
    const int64_t M = x.numel() / LK;
    auto sizes = x.sizes().vec();
    sizes.back() = N;
    if (res) TORCH_CHECK(res->scalar_type() == x.scalar_type() && res->is_contiguous() && res->numel() == M * N, "fused_linear: res");
    auto y = torch::empty(sizes, x.options());
    if (M == 0) return y;
    const at::cuda::CUDAGuard guard(x.device());
    cudaStream_t s = at::cuda::getCurrentCUDAStream();
    const torch::Tensor* bp = b ? &*b : nullptr;
    const torch::Tensor* rp = res ? &*res : nullptr;
    if (x.scalar_type() == torch::kBFloat16) {
        if (w.scalar_type() == torch::kFloat) dispatch_fwd<__nv_bfloat16, float>(x, w, bp, rp, y, M, N, s);
        else dispatch_fwd<__nv_bfloat16, __nv_bfloat16>(x, w, bp, rp, y, M, N, s);
    } else {
        if (w.scalar_type() == torch::kFloat) dispatch_fwd<__half, float>(x, w, bp, rp, y, M, N, s);
        else dispatch_fwd<__half, __half>(x, w, bp, rp, y, M, N, s);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

// returns (dx or empty, dW FP32 [N, 64], db FP32 [N] or empty)
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> fused_linear_bwd(const torch::Tensor& dy, const torch::Tensor& x,
                                                                         const torch::Tensor& w, bool need_dx, bool need_db) {
    TORCH_CHECK(dy.is_contiguous() && x.is_contiguous() && w.is_contiguous(), "fused_linear_bwd: contiguous inputs");
    const int N = static_cast<int>(w.size(0));
    const int64_t M = x.numel() / LK;
    TORCH_CHECK(dy.numel() == M * N && dy.scalar_type() == x.scalar_type(), "fused_linear_bwd: dy shape/dtype");
    // dW and db share one zeroed buffer (one memset)
    auto buf = torch::zeros({N * LK + (need_db ? N : 0)}, x.options().dtype(torch::kFloat));
    auto dw = buf.narrow(0, 0, N * LK).view({N, LK});
    auto db = need_db ? buf.narrow(0, N * LK, N) : torch::Tensor();
    auto dx = need_dx ? torch::empty_like(x) : torch::Tensor();
    if (M == 0) return {dx, dw, db};
    const at::cuda::CUDAGuard guard(x.device());
    cudaStream_t s = at::cuda::getCurrentCUDAStream();
    torch::Tensor* dxp = need_dx ? &dx : nullptr;
    torch::Tensor* dbp = need_db ? &db : nullptr;
    if (x.scalar_type() == torch::kBFloat16) {
        if (w.scalar_type() == torch::kFloat) dispatch_bwd<__nv_bfloat16, float>(dy, x, w, dxp, dw, dbp, M, N, s);
        else dispatch_bwd<__nv_bfloat16, __nv_bfloat16>(dy, x, w, dxp, dw, dbp, M, N, s);
    } else {
        if (w.scalar_type() == torch::kFloat) dispatch_bwd<__half, float>(dy, x, w, dxp, dw, dbp, M, N, s);
        else dispatch_bwd<__half, __half>(dy, x, w, dxp, dw, dbp, M, N, s);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dx, dw, db};
}

}  // namespace fr_train
