#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include "common.cuh"

namespace fr_train {

static inline void window_pad_host(int size, int ws, int shift, int& p0, int& p1) {
    if (shift == 0) {
        p0 = 0;
        p1 = (ws - (size % ws)) % ws;
    } else {
        int total = ((size + shift + ws - 1) / ws) * ws;
        p0 = shift;
        p1 = total - size - shift;
    }
}

// ---------------------------------------------------------------------------
// Compact Shifted W32 Bucket Mapping (exact bijection for H,W % 32 == 0, >= 64)
// ---------------------------------------------------------------------------
struct CompactWinInfo {
    int wy, wx;
    int vy0, vh, vx0, vw;
};

__device__ __forceinline__ CompactWinInfo compact_forward_map(int bucket, int u, int nh, int nw) {
    CompactWinInfo info;
    const int mw = nw - 2;
    const int mh = nh - 2;
    if (bucket == 0) {
        // 4 corners: Q_len = 256 (16 x 16)
        info.wy = (u >= 2) ? (nh - 1) : 0;
        info.wx = (u & 1) ? (nw - 1) : 0;
        info.vy0 = (info.wy == 0) ? 16 : 0;
        info.vh = 16;
        info.vx0 = (info.wx == 0) ? 16 : 0;
        info.vw = 16;
    } else if (bucket == 1) {
        // Edges: Q_len = 512 (16x32 or 32x16)
        if (u < mw) {
            info.wy = 0; info.wx = 1 + u;
            info.vy0 = 16; info.vh = 16; info.vx0 = 0; info.vw = 32;
        } else if (u < 2 * mw) {
            info.wy = nh - 1; info.wx = 1 + (u - mw);
            info.vy0 = 0; info.vh = 16; info.vx0 = 0; info.vw = 32;
        } else if (u < 2 * mw + mh) {
            info.wy = 1 + (u - 2 * mw); info.wx = 0;
            info.vy0 = 0; info.vh = 32; info.vx0 = 16; info.vw = 16;
        } else {
            info.wy = 1 + (u - 2 * mw - mh); info.wx = nw - 1;
            info.vy0 = 0; info.vh = 32; info.vx0 = 0; info.vw = 16;
        }
    } else {
        // Interior: Q_len = 1024 (32 x 32)
        info.wy = 1 + u / mw;
        info.wx = 1 + u % mw;
        info.vy0 = 0; info.vh = 32; info.vx0 = 0; info.vw = 32;
    }
    return info;
}

__device__ __forceinline__ void compact_inverse_map(
    int wy, int wx, int nh, int nw,
    int& bucket, int& win_u, int& vy0, int& vx0, int& vw) {
    const bool top = (wy == 0);
    const bool bot = (wy == nh - 1);
    const bool left = (wx == 0);
    const bool right = (wx == nw - 1);
    const bool v_edge = top || bot;
    const bool h_edge = left || right;
    const int mw = nw - 2;
    const int mh = nh - 2;
    if (v_edge && h_edge) {
        bucket = 0;
        win_u = (bot ? 2 : 0) + (right ? 1 : 0);
        vy0 = top ? 16 : 0;
        vx0 = left ? 16 : 0;
        vw = 16;
    } else if (v_edge) {
        bucket = 1;
        win_u = (bot ? mw : 0) + (wx - 1);
        vy0 = top ? 16 : 0;
        vx0 = 0;
        vw = 32;
    } else if (h_edge) {
        bucket = 1;
        win_u = 2 * mw + (right ? mh : 0) + (wy - 1);
        vy0 = 0;
        vx0 = left ? 16 : 0;
        vw = 16;
    } else {
        bucket = 2;
        win_u = (wy - 1) * mw + (wx - 1);
        vy0 = 0;
        vx0 = 0;
        vw = 32;
    }
}

// ---------------------------------------------------------------------------
// v2 per-head bounded Q/K content norm, fused into the pack kernels:
//   y = sqrt(2) * x / sqrt(1 + mean(x^2)) over each head's 24 Q (or K) content channels, in FP32.
// Each (token, head, Q|K) is handled by 4 consecutive lanes aligned to 4: lanes 0..2 hold the 24
// content channels (8 each), lane 3 (the Fourier lane) holds none. The arithmetic follows the PyTorch
// path (`_qk_bound_norm` and its autograd) operation by operation, without FMA contraction, and the
// 24-channel sums use PyTorch's reduction order, so results are bit-identical to that path.
// ---------------------------------------------------------------------------
constexpr float kQknSqrt2 = 1.41421356237309515f;

// Per-head Q gain from its raw parameter p: g = 4**tanh(p), in (1/4, 4) and 1 at p = 0.
__device__ __forceinline__ float qgain_from_raw(float p) { return exp2f(2.f * tanhf(p)); }
// dg/dp = g * ln4 * (1 - tanh(p)^2)
__device__ __forceinline__ float qgain_dgdp(float p) {
    const float t = tanhf(p);
    return exp2f(2.f * t) * 1.38629436111989061f * (1.f - t * t);
}

__device__ __forceinline__ unsigned qkn_group_mask() {
    return 0xFu << (threadIdx.x & 28u);  // this lane's aligned 4-lane group (blockDim % 32 == 0)
}

template <typename T>
__device__ __forceinline__ Vec8<T> vec8_zero() {
    Vec8<T> z;
    #pragma unroll
    for (int k = 0; k < 8; ++k) z.v[k] = from_f32<T>(0.f);
    return z;
}

// Sum of a 24-channel group in PyTorch's last-dim reduction order: 8 partials (c_j + c_{j+16}) + c_{j+8},
// combined as ((p0+p4)+(p2+p6)) + ((p1+p5)+(p3+p7)). Lane c8 holds c_{8*c8 .. 8*c8+7} (lane 3: unused).
// Returns the sum on all 4 lanes of the group.
__device__ __forceinline__ float qkn_group_sum(const float (&v)[8], unsigned gm) {
    float a[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        // PyTorch's accumulators start at 0 (0 + v also turns -0 into +0).
        const float v0 = __fadd_rn(0.f, v[k]);
        const float v1 = __shfl_down_sync(gm, v0, 1, 4);
        const float v2 = __shfl_down_sync(gm, v0, 2, 4);
        a[k] = __fadd_rn(__fadd_rn(v0, v2), v1);
    }
    const float s = __fadd_rn(__fadd_rn(__fadd_rn(a[0], a[4]), __fadd_rn(a[2], a[6])),
                              __fadd_rn(__fadd_rn(a[1], a[5]), __fadd_rn(a[3], a[7])));
    return __shfl_sync(gm, s, 0, 4);
}

template <typename T>
__device__ __forceinline__ void qkn_fwd_vec8(Vec8<T>& v, bool active, float mf, float post = 1.f) {
    const unsigned gm = qkn_group_mask();
    float f[8], sq[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        f[k] = active ? to_f32(v.v[k]) : 0.f;
        sq[k] = __fmul_rn(f[k], f[k]);
    }
    const float ss = qkn_group_sum(sq, gm);
    const float inv = __fmul_rn(kQknSqrt2, rsqrtf(__fadd_rn(1.f, __fmul_rn(ss, mf))));
    if (active) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) v.v[k] = from_f32<T>(__fmul_rn(__fmul_rn(f[k], inv), post));
    }
}

// dL/dx from dL/dy (gv, already rounded to T) and the raw x (xv).
template <typename T>
// With a per-head Q gain (y_out = gain * y): pass `gain` and `dgain` (set on all 4 lanes to this
// group's dL/dgain = sum(dL/dy_out * y)); gv is then dL/dy_out.
__device__ __forceinline__ Vec8<T> qkn_bwd_vec8(const Vec8<T>& gv, const Vec8<T>& xv, bool active, float mf,
                                                float gain = 1.f, float* dgain = nullptr) {
    const unsigned gm = qkn_group_mask();
    float g[8], x[8], sq[8], gxv[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        g[k] = active ? to_f32(gv.v[k]) : 0.f;
        x[k] = active ? to_f32(xv.v[k]) : 0.f;
        sq[k] = __fmul_rn(x[k], x[k]);
        gxv[k] = __fmul_rn(g[k], x[k]);
    }
    const float ss = qkn_group_sum(sq, gm);
    float gx = qkn_group_sum(gxv, gm);
    const float r = rsqrtf(__fadd_rn(1.f, __fmul_rn(ss, mf)));
    const float inv = __fmul_rn(kQknSqrt2, r);
    if (dgain != nullptr) {
        *dgain = gx * inv;  // sum(g * x * inv) = sum(dL/dy_out * y)
        gx *= gain;
        #pragma unroll
        for (int k = 0; k < 8; ++k) g[k] *= gain;
    }
    // inv = sqrt2 * rsqrt(1 + mean(x^2)): d_r = sqrt2 * sum(g x); rsqrt' = -0.5 * r^3; mean' = 1/24; (x^2)' = 2x
    const float d_r = __fmul_rn(gx, kQknSqrt2);
    const float d_m = __fmul_rn(__fmul_rn(-0.5f, d_r), __fmul_rn(__fmul_rn(r, r), r));
    const float d_sq = __fmul_rn(d_m, 1.f / 24.f);  // PyTorch divides by a scalar as a * (1/b)
    Vec8<T> out;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        out.v[k] = from_f32<T>(__fadd_rn(__fmul_rn(g[k], inv), __fmul_rn(d_sq, __fmul_rn(2.f, x[k]))));
    }
    return out;
}

// smem8 backward kernels: sm[8][112 * NHT] holds dqkvg (rounded to T) for 8 pixels; apply the Q/K norm
// backward in place, in groups (8 pixels x {Q,K} x NHT heads) of 4 lanes: one pass of the CTA's 256
// threads at 4 heads, one and a half at 6.
// qgain (raw p, [4]) / dgain_part ([npix, 4], rows from base_pix): optional per-head Q gain and its dL/dp.
template <typename T, int NHT>
__device__ __forceinline__ void qkn_bwd_smem8(T (*sm)[112 * NHT], const T* __restrict__ x8, int tid, float mf,
                                              const float* __restrict__ qgain = nullptr,
                                              float* __restrict__ dgain_part = nullptr) {
    const int c8 = tid & 3;
    const bool act = c8 < 3;
    for (int grp = tid >> 2; grp < 16 * NHT; grp += 64) {  // uniform over a warp's 8 groups
        const int p = grp / (2 * NHT), kind = (grp / NHT) & 1, gh = grp % NHT;
        const int ch = kind * (24 * NHT) + gh * 24 + (act ? c8 : 0) * 8;
        Vec8<T> gv = vec8_zero<T>(), xv = vec8_zero<T>();
        if (act) {
            gv = *reinterpret_cast<const Vec8<T>*>(&sm[p][ch]);
            xv = ld_vec8_cs(x8 + static_cast<int64_t>(p) * (112 * NHT) + ch);
        }
        // `qgain` and `kind` can differ between a warp's 4-lane groups; each group's shuffles use its own mask
        const bool gq = qgain != nullptr && kind == 0;
        const float praw = gq ? qgain[gh] : 0.f;
        float dgn = 0.f;
        Vec8<T> dx;
        if (qgain != nullptr) {
            dx = qkn_bwd_vec8(gv, xv, act, mf, gq ? qgain_from_raw(praw) : 1.f, &dgn);
            if (gq && c8 == 0) dgain_part[p * NHT + gh] = dgn * qgain_dgdp(praw);
        } else {
            dx = qkn_bwd_vec8(gv, xv, act, mf);
        }
        if (act) *reinterpret_cast<Vec8<T>*>(&sm[p][ch]) = dx;
    }
}

// ===========================================================================
// 1. Standard Window Pack Forward (W8 or W32, arbitrary H,W, 128-bit vectorized)
// ===========================================================================
template <typename T, bool QKN = false>
__global__ void pack_window_qkv_fwd_kernel(
    const T* __restrict__ qkvg,     // [B, H, W, 448]
    const float* __restrict__ pq,   // [n_h, L, 8]
    const float* __restrict__ pk,   // [n_h, L, 8]
    T* __restrict__ q_out,          // [B*nh*nw, n_h, L, 32]
    T* __restrict__ k_out,          // [B*nh*nw, n_h, L, 32]
    T* __restrict__ v_out,          // [B*nh*nw, n_h, L, 32]
    int B, int H, int W,
    int ws, int pt, int pb, int pl, int pr,
    int nh, int nw,
    int head_start, int n_h,
    int nht,
    float qkn_mf,  // qkn_mf: PyTorch's mean factor float(n_out) / numel for the Q/K norm (QKN only)
    const float* __restrict__ qgain = nullptr) {  // raw per-head Q gain p [nht]: Q *= 4**tanh(p) (QKN only)
    const int L = ws * ws;
    const int64_t total_toks = static_cast<int64_t>(B) * nh * nw * n_h * L;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t tok = idx >> 2;
    const int c8 = static_cast<int>(idx & 3);  // 0,1,2,3 -> 8 elements each
    if (tok >= total_toks) return;

    const int pos = static_cast<int>(tok % L);
    int64_t rem = tok / L;
    const int lh = static_cast<int>(rem % n_h);
    rem /= n_h;
    const int wx = static_cast<int>(rem % nw);
    rem /= nw;
    const int wy = static_cast<int>(rem % nh);
    const int b = static_cast<int>(rem / nh);

    const int ly = pos / ws;
    const int lx = pos - ly * ws;
    const int y = mirror_idx(wy * ws + ly, H, pt, pb);
    const int x = mirror_idx(wx * ws + lx, W, pl, pr);
    const int gh = head_start + lh;

    const int64_t pix_off = ((static_cast<int64_t>(b) * H + y) * W + x) * (112 * nht);
    const int64_t out_off = tok * 32 + c8 * 8;

    // V always reads 32 channels (c8 = 0..3)
    st_vec8_cs(v_out + out_off, ld_vec8_cs(qkvg + pix_off + 48 * nht + gh * 32 + c8 * 8));

    if constexpr (QKN) {
        const bool act = c8 < 3;
        Vec8<T> qv = vec8_zero<T>(), kv = vec8_zero<T>();
        if (act) {
            qv = ld_vec8_cs(qkvg + pix_off + gh * 24 + c8 * 8);
            kv = ld_vec8_cs(qkvg + pix_off + 24 * nht + gh * 24 + c8 * 8);
        }
        qkn_fwd_vec8(qv, act, qkn_mf, qgain != nullptr ? qgain_from_raw(qgain[gh]) : 1.f);
        qkn_fwd_vec8(kv, act, qkn_mf);
        if (act) {
            st_vec8_cs(q_out + out_off, qv);
            st_vec8_cs(k_out + out_off, kv);
            return;
        }
    }
    if (c8 < 3) {
        st_vec8_cs(q_out + out_off, ld_vec8_cs(qkvg + pix_off + gh * 24 + c8 * 8));
        st_vec8_cs(k_out + out_off, ld_vec8_cs(qkvg + pix_off + 24 * nht + gh * 24 + c8 * 8));
    } else {
        const float* pq_p = pq + (static_cast<int64_t>(lh) * L + pos) * 8;
        const float* pk_p = pk + (static_cast<int64_t>(lh) * L + pos) * 8;
        Vec8<T> qv, kv;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            qv.v[i] = from_f32<T>(pq_p[i]);
            kv.v[i] = from_f32<T>(pk_p[i]);
        }
        st_vec8_cs(q_out + out_off, qv);
        st_vec8_cs(k_out + out_off, kv);
    }
}

// Single-pass SMEM 8-pixel coalesced bifocal pack (unpadded & shifted, n_far >= 0):
// Reads qkvg[B,H,W,448] ONCE (7,168 B SMEM -> 100% occupancy) and emits near Q/K/V,
// far Q/K/V, and gate in 1 kernel with 512B warp-coalesced writes!
template <typename T, int NHT, bool PADDED, bool QKN = false>
__global__ void bifocal_pack_std_smem8_fwd_kernel(
    const T* __restrict__ qkvg,     // [B, H, W, 448]
    const float* __restrict__ pq_n, // [nn, 64, 8]
    const float* __restrict__ pk_n, // [nn, 64, 8]
    const float* __restrict__ pq_f, // [nf, 1024, 8] (may be null if n_far==0)
    const float* __restrict__ pk_f, // [nf, 1024, 8]
    T* __restrict__ q_n, T* __restrict__ k_n, T* __restrict__ v_n,
    T* __restrict__ q_f, T* __restrict__ k_f, T* __restrict__ v_f,
    T* __restrict__ gate_out,
    int B, int H, int W,
    int n_near, int n_far,
    int pt_n, int pb_n, int pl_n, int pr_n, int nh_n, int nw_n,
    int pt_f, int pb_f, int pl_f, int pr_f, int nh_f, int nw_f,
    float qkn_mf,  // qkn_mf: PyTorch's mean factor float(n_out) / numel for the Q/K norm (QKN only)
    const float* __restrict__ qgain = nullptr) {  // raw per-head Q gain p [4]: Q *= 4**tanh(p) (QKN only)
    const int64_t strip = blockIdx.x;
    const int strips_w = W >> 3;
    const int sx = static_cast<int>(strip % strips_w);
    const int64_t rem = strip / strips_w;
    const int y = static_cast<int>(rem % H);
    const int b = static_cast<int>(rem / H);
    const int x0 = sx << 3;
    const int tid = threadIdx.x;

    __shared__ __align__(16) T sm[8][112 * NHT];
    const int64_t base_pix = (static_cast<int64_t>(b) * H + y) * W + x0;
    const Vec8<T>* src8 = reinterpret_cast<const Vec8<T>*>(qkvg + base_pix * (112 * NHT));
    Vec8<T>* sm8 = reinterpret_cast<Vec8<T>*>(&sm[0][0]);
    for (int i = tid; i < 112 * NHT; i += 256) {
        sm8[i] = ld_vec8_cs(reinterpret_cast<const T*>(src8 + i));
    }
    __syncthreads();

    if (tid < 32 * NHT) {
        const int p = tid / (4 * NHT), c8 = tid % (4 * NHT);
        st_vec8_cs(gate_out + (base_pix + p) * (32 * NHT) + c8 * 8,
                   *reinterpret_cast<const Vec8<T>*>(&sm[p][80 * NHT + c8 * 8]));
    }

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int p = lane >> 2;
    const int c8 = lane & 3;
    const int x = x0 + p;

    for (int task = warp; task < 3 * NHT; task += 8) {
        const int kind = task / NHT;
        const int gh = task % NHT;
        Vec8<T> val;
        if (kind == 2) {
            val = *reinterpret_cast<const Vec8<T>*>(&sm[p][48 * NHT + gh * 32 + c8 * 8]);
        } else if (c8 < 3) {
            val = *reinterpret_cast<const Vec8<T>*>(&sm[p][kind * (24 * NHT) + gh * 24 + c8 * 8]);
        }
        if constexpr (QKN) {
            if (kind < 2) {  // kind is warp-uniform
                qkn_fwd_vec8(val, c8 < 3, qkn_mf,
                             (kind == 0 && qgain != nullptr) ? qgain_from_raw(qgain[gh]) : 1.f);
            }
        }
        if (!PADDED) {
            if (gh < n_near) {
                const int wy = y >> 3, ly = y & 7, wx = x0 >> 3;
                const int pos = (ly << 3) | p;
                if (kind < 2 && c8 == 3) {
                    const float* fp = (kind == 0 ? pq_n : pk_n) + (static_cast<int64_t>(gh) * 64 + pos) * 8;
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) val.v[k] = from_f32<T>(fp[k]);
                }
                const int64_t wid = (static_cast<int64_t>(b) * nh_n + wy) * nw_n + wx;
                T* dst = (kind == 0) ? q_n : ((kind == 1) ? k_n : v_n);
                st_vec8_cs(dst + ((wid * n_near + gh) * 64 + pos) * 32 + c8 * 8, val);
            } else {
                const int fh = gh - n_near;
                const int wy = y >> 5, ly = y & 31, wx = x0 >> 5, lx = (x0 & 31) + p;
                const int pos = (ly << 5) | lx;
                if (kind < 2 && c8 == 3) {
                    const float* fp = (kind == 0 ? pq_f : pk_f) + (static_cast<int64_t>(fh) * 1024 + pos) * 8;
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) val.v[k] = from_f32<T>(fp[k]);
                }
                const int64_t wid = (static_cast<int64_t>(b) * nh_f + wy) * nw_f + wx;
                T* dst = (kind == 0) ? q_f : ((kind == 1) ? k_f : v_f);
                st_vec8_cs(dst + ((wid * n_far + fh) * 1024 + pos) * 32 + c8 * 8, val);
            }
        } else {
            const bool is_near = (gh < n_near);
            const int lh = is_near ? gh : (gh - n_near);
            const int sh_ws = is_near ? 3 : 5;
            const int msk_ws = is_near ? 7 : 31;
            const int L = is_near ? 64 : 1024;
            const int pt = is_near ? pt_n : pt_f, pb = is_near ? pb_n : pb_f;
            const int pl = is_near ? pl_n : pl_f, pr = is_near ? pr_n : pr_f;
            const int nh = is_near ? nh_n : nh_f, nw = is_near ? nw_n : nw_f;
            const int n_h = is_near ? n_near : n_far;
            const float* fbase = is_near
                ? ((kind == 0) ? pq_n : pk_n)
                : ((kind == 0) ? pq_f : pk_f);
            T* dst = is_near
                ? ((kind == 0) ? q_n : ((kind == 1) ? k_n : v_n))
                : ((kind == 0) ? q_f : ((kind == 1) ? k_f : v_f));

            const MirrorImgs my = mirror_inverse_fast(y, H, pt, pb);
            const MirrorImgs mx = mirror_inverse_fast(x, W, pl, pr);
            for (int iy = 0; iy < my.cnt; ++iy) {
                const int py = my.get(iy);
                const int wy = py >> sh_ws, ly = py & msk_ws;
                for (int ix = 0; ix < mx.cnt; ++ix) {
                    const int px = mx.get(ix);
                    const int wx = px >> sh_ws, lx = px & msk_ws;
                    const int pos = (ly << sh_ws) | lx;
                    Vec8<T> outv = val;
                    if (kind < 2 && c8 == 3) {
                        const float* fp = fbase + (static_cast<int64_t>(lh) * L + pos) * 8;
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) outv.v[k] = from_f32<T>(fp[k]);
                    }
                    const int64_t wid = (static_cast<int64_t>(b) * nh + wy) * nw + wx;
                    st_vec8_cs(dst + ((wid * n_h + lh) * L + pos) * 32 + c8 * 8, outv);
                }
            }
        }
    }
}

// Single-pass SMEM 8-pixel coalesced W32-compact pack forward (8 kernels -> 1 kernel!)
template <typename T, int NHT, bool QKN = false>
__global__ void w32compact_smem8_fwd_kernel(
    const T* __restrict__ qkvg,
    const float* __restrict__ pq_n, const float* __restrict__ pk_n,
    const float* __restrict__ pq_f, const float* __restrict__ pk_f,
    T* __restrict__ q_n, T* __restrict__ k_n, T* __restrict__ v_n,
    T* __restrict__ q_c, T* __restrict__ k_c, T* __restrict__ v_c,
    T* __restrict__ q_e, T* __restrict__ k_e, T* __restrict__ v_e,
    T* __restrict__ q_i, T* __restrict__ k_i, T* __restrict__ v_i,
    T* __restrict__ gate_out,
    int B, int H, int W, int n_near, int n_far,
    int pt_n, int pb_n, int pl_n, int pr_n, int nh_n, int nw_n,
    int nh_f, int nw_f, int n_e, int n_i,
    float qkn_mf,  // qkn_mf: PyTorch's mean factor float(n_out) / numel for the Q/K norm (QKN only)
    const float* __restrict__ qgain = nullptr) {  // raw per-head Q gain p [4]: Q *= 4**tanh(p) (QKN only)
    const int64_t strip = blockIdx.x;
    const int strips_w = W >> 3;
    const int sx = static_cast<int>(strip % strips_w);
    const int64_t rem = strip / strips_w;
    const int y = static_cast<int>(rem % H);
    const int b = static_cast<int>(rem / H);
    const int x0 = sx << 3;
    const int tid = threadIdx.x;

    __shared__ __align__(16) T sm[8][112 * NHT];
    const int64_t base_pix = (static_cast<int64_t>(b) * H + y) * W + x0;
    const Vec8<T>* src8 = reinterpret_cast<const Vec8<T>*>(qkvg + base_pix * (112 * NHT));
    Vec8<T>* sm8 = reinterpret_cast<Vec8<T>*>(&sm[0][0]);
    for (int i = tid; i < 112 * NHT; i += 256) {
        sm8[i] = ld_vec8_cs(reinterpret_cast<const T*>(src8 + i));
    }
    __syncthreads();

    if (tid < 32 * NHT) {
        const int p = tid / (4 * NHT), c8 = tid % (4 * NHT);
        st_vec8_cs(gate_out + (base_pix + p) * (32 * NHT) + c8 * 8,
                   *reinterpret_cast<const Vec8<T>*>(&sm[p][80 * NHT + c8 * 8]));
    }

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int p = lane >> 2;
    const int c8 = lane & 3;
    const int x = x0 + p;

    for (int task = warp; task < 3 * NHT; task += 8) {
        const int kind = task / NHT;
        const int gh = task % NHT;
        Vec8<T> val;
        if (kind == 2) {
            val = *reinterpret_cast<const Vec8<T>*>(&sm[p][48 * NHT + gh * 32 + c8 * 8]);
        } else if (c8 < 3) {
            val = *reinterpret_cast<const Vec8<T>*>(&sm[p][kind * (24 * NHT) + gh * 24 + c8 * 8]);
        }
        if constexpr (QKN) {
            if (kind < 2) {  // kind is warp-uniform
                qkn_fwd_vec8(val, c8 < 3, qkn_mf,
                             (kind == 0 && qgain != nullptr) ? qgain_from_raw(qgain[gh]) : 1.f);
            }
        }

        if (gh < n_near) {
            const MirrorImgs my = mirror_inverse_fast(y, H, pt_n, pb_n);
            const MirrorImgs mx = mirror_inverse_fast(x, W, pl_n, pr_n);
            T* dst = (kind == 0) ? q_n : ((kind == 1) ? k_n : v_n);
            for (int iy = 0; iy < my.cnt; ++iy) {
                const int py = my.get(iy), wy = py >> 3, ly = py & 7;
                for (int ix = 0; ix < mx.cnt; ++ix) {
                    const int px = mx.get(ix), wx = px >> 3, lx = px & 7;
                    const int pos = (ly << 3) | lx;
                    Vec8<T> outv = val;
                    if (kind < 2 && c8 == 3) {
                        const float* fp = (kind == 0 ? pq_n : pk_n) + (static_cast<int64_t>(gh) * 64 + pos) * 8;
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) outv.v[k] = from_f32<T>(fp[k]);
                    }
                    const int64_t wid = (static_cast<int64_t>(b) * nh_n + wy) * nw_n + wx;
                    st_vec8_cs(dst + ((wid * n_near + gh) * 64 + pos) * 32 + c8 * 8, outv);
                }
            }
        } else {
            const int fh = gh - n_near;
            if (kind == 0) {
                const int py = y + 16, px = x + 16;
                const int wy = py >> 5, ly = py & 31, wx = px >> 5, lx = px & 31;
                int bucket, win_u, vy0, vx0, vw;
                compact_inverse_map(wy, wx, nh_f, nw_f, bucket, win_u, vy0, vx0, vw);
                const int qi = (ly - vy0) * vw + (lx - vx0);
                Vec8<T> outv = val;
                if (c8 == 3) {
                    const float* fp = pq_f + (static_cast<int64_t>(fh) * 1024 + ((ly << 5) | lx)) * 8;
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) outv.v[k] = from_f32<T>(fp[k]);
                }
                T* dst = (bucket == 0) ? q_c : ((bucket == 1) ? q_e : q_i);
                const int n_u = (bucket == 0) ? 4 : ((bucket == 1) ? n_e : n_i);
                const int q_len = (bucket == 0) ? 256 : ((bucket == 1) ? 512 : 1024);
                const int64_t wid = static_cast<int64_t>(b) * n_u + win_u;
                st_vec8_cs(dst + ((wid * n_far + fh) * q_len + qi) * 32 + c8 * 8, outv);
            } else {
                const MirrorImgs my = mirror_inverse_fast(y, H, 16, 16);
                const MirrorImgs mx = mirror_inverse_fast(x, W, 16, 16);
                for (int iy = 0; iy < my.cnt; ++iy) {
                    const int py = my.get(iy), wy = py >> 5, ly = py & 31;
                    for (int ix = 0; ix < mx.cnt; ++ix) {
                        const int px = mx.get(ix), wx = px >> 5, lx = px & 31;
                        int bucket, win_u, vy0, vx0, vw;
                        compact_inverse_map(wy, wx, nh_f, nw_f, bucket, win_u, vy0, vx0, vw);
                        const int pos = (ly << 5) | lx;
                        Vec8<T> outv = val;
                        if (kind == 1 && c8 == 3) {
                            const float* fp = pk_f + (static_cast<int64_t>(fh) * 1024 + pos) * 8;
                            #pragma unroll
                            for (int k = 0; k < 8; ++k) outv.v[k] = from_f32<T>(fp[k]);
                        }
                        T* dst = (kind == 1)
                            ? ((bucket == 0) ? k_c : ((bucket == 1) ? k_e : k_i))
                            : ((bucket == 0) ? v_c : ((bucket == 1) ? v_e : v_i));
                        const int n_u = (bucket == 0) ? 4 : ((bucket == 1) ? n_e : n_i);
                        const int64_t wid = static_cast<int64_t>(b) * n_u + win_u;
                        st_vec8_cs(dst + ((wid * n_far + fh) * 1024 + pos) * 32 + c8 * 8, outv);
                    }
                }
            }
        }
    }
}

// Single-pass SMEM 8-pixel coalesced IET near + far Q + gate forward (3 kernels -> 1 kernel!)
template <typename T, int NHT>
__global__ void iet_pack_near_q_gate_smem8_fwd_kernel(
    const T* __restrict__ qkvg,       // [B, H, W, 448]
    const float* __restrict__ pq_n,   // [nn, 64, 8]
    const float* __restrict__ pk_n,   // [nn, 64, 8]
    const float* __restrict__ pq_loc, // [nf, 256, 8]
    T* __restrict__ q_n, T* __restrict__ k_n, T* __restrict__ v_n,
    T* __restrict__ q_iet,            // [B*nf*nt, 1, 256, 32]
    T* __restrict__ gate_out,         // [B, H, W, 128]
    int B, int H, int W,
    int n_near, int n_far,
    int pt_n, int pb_n, int pl_n, int pr_n, int nh_n, int nw_n,
    int th, int tw) {
    const int64_t strip = blockIdx.x;
    const int strips_w = W >> 3;
    const int sx = static_cast<int>(strip % strips_w);
    const int64_t rem = strip / strips_w;
    const int y = static_cast<int>(rem % H);
    const int b = static_cast<int>(rem / H);
    const int x0 = sx << 3;
    const int tid = threadIdx.x;

    __shared__ __align__(16) T sm[8][112 * NHT];
    const int64_t base_pix = (static_cast<int64_t>(b) * H + y) * W + x0;
    const Vec8<T>* src8 = reinterpret_cast<const Vec8<T>*>(qkvg + base_pix * (112 * NHT));
    Vec8<T>* sm8 = reinterpret_cast<Vec8<T>*>(&sm[0][0]);
    for (int i = tid; i < 112 * NHT; i += 256) {
        sm8[i] = ld_vec8_cs(reinterpret_cast<const T*>(src8 + i));
    }
    __syncthreads();

    if (tid < 32 * NHT) {
        const int p = tid / (4 * NHT), c8 = tid % (4 * NHT);
        st_vec8_cs(gate_out + (base_pix + p) * (32 * NHT) + c8 * 8,
                   *reinterpret_cast<const Vec8<T>*>(&sm[p][80 * NHT + c8 * 8]));
    }

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int p = lane >> 2;
    const int c8 = lane & 3;
    const int x = x0 + p;
    const int n_near_tasks = 3 * n_near;
    const int total_tasks = n_near_tasks + n_far;

    for (int task = warp; task < total_tasks; task += 8) {
        if (task < n_near_tasks) {
            const int kind = task / n_near;
            const int gh = task - kind * n_near;
            Vec8<T> val;
            if (kind == 2) {
                val = *reinterpret_cast<const Vec8<T>*>(&sm[p][48 * NHT + gh * 32 + c8 * 8]);
            } else if (c8 < 3) {
                val = *reinterpret_cast<const Vec8<T>*>(&sm[p][kind * (24 * NHT) + gh * 24 + c8 * 8]);
            }
            const MirrorImgs my = mirror_inverse_fast(y, H, pt_n, pb_n);
            const MirrorImgs mx = mirror_inverse_fast(x, W, pl_n, pr_n);
            T* dst = (kind == 0) ? q_n : ((kind == 1) ? k_n : v_n);
            for (int iy = 0; iy < my.cnt; ++iy) {
                const int py = my.get(iy), wy = py >> 3, ly = py & 7;
                for (int ix = 0; ix < mx.cnt; ++ix) {
                    const int px = mx.get(ix), wx = px >> 3, lx = px & 7;
                    const int pos = (ly << 3) | lx;
                    Vec8<T> outv = val;
                    if (kind < 2 && c8 == 3) {
                        const float* fp = (kind == 0 ? pq_n : pk_n) + (static_cast<int64_t>(gh) * 64 + pos) * 8;
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) outv.v[k] = from_f32<T>(fp[k]);
                    }
                    const int64_t wid = (static_cast<int64_t>(b) * nh_n + wy) * nw_n + wx;
                    st_vec8_cs(dst + ((wid * n_near + gh) * 64 + pos) * 32 + c8 * 8, outv);
                }
            }
        } else {
            const int fh = task - n_near_tasks;
            const int gh = n_near + fh;
            const int nt = th * tw;
            const int ty = y >> 4, ly = y & 15;
            const int tx = x0 >> 4, lx = (x0 & 15) + p;
            const int tq = ty * tw + tx;
            const int pos = (ly << 4) | lx;
            Vec8<T> outv;
            if (c8 < 3) {
                outv = *reinterpret_cast<const Vec8<T>*>(&sm[p][gh * 24 + c8 * 8]);
            } else {
                const float* fp = pq_loc + (static_cast<int64_t>(fh) * 256 + pos) * 8;
                #pragma unroll
                for (int k = 0; k < 8; ++k) outv.v[k] = from_f32<T>(fp[k]);
            }
            const int64_t tok = ((static_cast<int64_t>(b) * n_far + fh) * nt + tq) * 256 + pos;
            st_vec8_cs(q_iet + tok * 32 + c8 * 8, outv);
        }
    }
}

// Warp-uniform SMEM 8-pixel coalesced bifocal pack backward (unpadded & shifted, n_far >= 0)
template <typename T, int NHT, bool QKN = false>
__global__ void bifocal_pack_std_smem8_bwd_kernel(
    const T* __restrict__ dq_n, const T* __restrict__ dk_n, const T* __restrict__ dv_n,
    const T* __restrict__ dq_f, const T* __restrict__ dk_f, const T* __restrict__ dv_f,
    const T* __restrict__ dgate, T* __restrict__ dqkvg,
    const T* __restrict__ qkvg_raw,  // pre-norm qkvg [B, H, W, 448] (QKN only)
    int B, int H, int W, int n_near, int n_far,
    int pt_n, int pb_n, int pl_n, int pr_n, int nh_n, int nw_n,
    int pt_f, int pb_f, int pl_f, int pr_f, int nh_f, int nw_f,
    float qkn_mf,  // qkn_mf: PyTorch's mean factor float(n_out) / numel for the Q/K norm (QKN only)
    const float* __restrict__ qgain = nullptr,  // raw per-head Q gain p [4] (QKN only)
    float* __restrict__ dgain_part = nullptr) {  // [B*H*W, 4]: per-pixel dL/dp (with qgain)
    const int64_t strip = blockIdx.x;
    const int strips_w = W >> 3;
    const int sx = static_cast<int>(strip % strips_w);
    const int64_t rem = strip / strips_w;
    const int y = static_cast<int>(rem % H);
    const int b = static_cast<int>(rem / H);
    const int x0 = sx << 3;
    const int tid = threadIdx.x;

    __shared__ __align__(16) T sm[8][112 * NHT];
    const int64_t base_pix = (static_cast<int64_t>(b) * H + y) * W + x0;
    if (tid < 32 * NHT) {
        const int p = tid / (4 * NHT), c8 = tid % (4 * NHT);
        *reinterpret_cast<Vec8<T>*>(&sm[p][80 * NHT + c8 * 8]) =
            ld_vec8_cs(dgate + (base_pix + p) * (32 * NHT) + c8 * 8);
    }

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int p = lane >> 2;
    const int c8 = lane & 3;
    const int x = x0 + p;

    for (int task = warp; task < 3 * NHT; task += 8) {
        const int kind = task / NHT;
        const int gh = task % NHT;
        if (kind < 2 && c8 == 3) continue;
        const bool is_near = (gh < n_near);
        const int lh = is_near ? gh : (gh - n_near);
        const int sh_ws = is_near ? 3 : 5;
        const int msk_ws = is_near ? 7 : 31;
        const int L = is_near ? 64 : 1024;
        const int pt = is_near ? pt_n : pt_f, pb = is_near ? pb_n : pb_f;
        const int pl = is_near ? pl_n : pl_f, pr = is_near ? pr_n : pr_f;
        const int nh = is_near ? nh_n : nh_f, nw = is_near ? nw_n : nw_f;
        const int n_h = is_near ? n_near : n_far;
        const T* src = is_near
            ? ((kind == 0) ? dq_n : ((kind == 1) ? dk_n : dv_n))
            : ((kind == 0) ? dq_f : ((kind == 1) ? dk_f : dv_f));

        const MirrorImgs my = mirror_inverse_fast(y, H, pt, pb);
        const MirrorImgs mx = mirror_inverse_fast(x, W, pl, pr);
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int iy = 0; iy < my.cnt; ++iy) {
            const int py = my.get(iy);
            const int wy = py >> sh_ws, ly = py & msk_ws;
            for (int ix = 0; ix < mx.cnt; ++ix) {
                const int px = mx.get(ix);
                const int wx = px >> sh_ws, lx = px & msk_ws;
                const int64_t wid = (static_cast<int64_t>(b) * nh + wy) * nw + wx;
                const int64_t off = ((wid * n_h + lh) * L + ((ly << sh_ws) | lx)) * 32 + c8 * 8;
                const Vec8<T> v = ld_vec8_cs(src + off);
                #pragma unroll
                for (int k = 0; k < 8; ++k) acc[k] += to_f32(v.v[k]);
            }
        }
        Vec8<T> outv;
        #pragma unroll
        for (int k = 0; k < 8; ++k) outv.v[k] = from_f32<T>(acc[k]);
        const int sm_c = (kind == 2) ? (48 * NHT + gh * 32 + c8 * 8) : (kind * (24 * NHT) + gh * 24 + c8 * 8);
        *reinterpret_cast<Vec8<T>*>(&sm[p][sm_c]) = outv;
    }
    __syncthreads();
    if constexpr (QKN) {
        qkn_bwd_smem8<T, NHT>(sm, qkvg_raw + base_pix * (112 * NHT), tid, qkn_mf, qgain,
                         dgain_part != nullptr ? dgain_part + base_pix * NHT : nullptr);
        __syncthreads();
    }

    Vec8<T>* dst8 = reinterpret_cast<Vec8<T>*>(dqkvg + base_pix * (112 * NHT));
    const Vec8<T>* sm8 = reinterpret_cast<const Vec8<T>*>(&sm[0][0]);
    for (int i = tid; i < 112 * NHT; i += 256) {
        st_vec8_cs(reinterpret_cast<T*>(dst8 + i), sm8[i]);
    }
}

// Warp-uniform SMEM 8-pixel coalesced unpack + sigmoid gate forward (128 threads = 4 warps = 1 warp/head!)
template <typename T, int NHT>
__global__ void unpack_gate_std_smem8_fwd_kernel(
    const T* __restrict__ o_near, const T* __restrict__ o_far,
    const T* __restrict__ gate, T* __restrict__ gated_out,
    int B, int H, int W, int n_near, int n_far,
    int pt_n, int pl_n, int nh_n, int nw_n,
    int pt_f, int pl_f, int nh_f, int nw_f) {
    const int64_t strip = blockIdx.x;
    const int strips_w = W >> 3;
    const int sx = static_cast<int>(strip % strips_w);
    const int64_t rem = strip / strips_w;
    const int y = static_cast<int>(rem % H);
    const int b = static_cast<int>(rem / H);
    const int x0 = sx << 3;
    const int tid = threadIdx.x;

    __shared__ __align__(16) T sm_g[8][32 * NHT];
    const int64_t base_pix = (static_cast<int64_t>(b) * H + y) * W + x0;
    reinterpret_cast<Vec8<T>*>(&sm_g[0][0])[tid] = ld_vec8_cs(gate + base_pix * (32 * NHT) + tid * 8);
    __syncthreads();

    const int gh = tid >> 5;
    const int lane = tid & 31;
    const int p = lane >> 2;
    const int c8 = lane & 3;
    const int x = x0 + p;

    Vec8<T> ov;
    if (gh < n_near) {
        const int py = y + pt_n, px = x + pl_n;
        const int64_t wid = (static_cast<int64_t>(b) * nh_n + (py >> 3)) * nw_n + (px >> 3);
        ov = ld_vec8_cs(o_near + ((wid * n_near + gh) * 64 + (((py & 7) << 3) | (px & 7))) * 32 + c8 * 8);
    } else {
        const int fh = gh - n_near;
        const int py = y + pt_f, px = x + pl_f;
        const int64_t wid = (static_cast<int64_t>(b) * nh_f + (py >> 5)) * nw_f + (px >> 5);
        ov = ld_vec8_cs(o_far + ((wid * n_far + fh) * 1024 + (((py & 31) << 5) | (px & 31))) * 32 + c8 * 8);
    }
    const Vec8<T> gv = *reinterpret_cast<const Vec8<T>*>(&sm_g[p][gh * 32 + c8 * 8]);
    Vec8<T> out;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float sig = to_f32(from_f32<T>(sigmoid_f32(to_f32(gv.v[k]))));
        out.v[k] = from_f32<T>(to_f32(ov.v[k]) * sig);
    }
    *reinterpret_cast<Vec8<T>*>(&sm_g[p][gh * 32 + c8 * 8]) = out;
    __syncthreads();
    st_vec8_cs(gated_out + base_pix * (32 * NHT) + tid * 8, reinterpret_cast<const Vec8<T>*>(&sm_g[0][0])[tid]);
}

// Low-register SMEM 8-pixel coalesced W32-compact pack backward (replaces 56-thread/pix scattered kernel)
template <typename T, int NHT, bool QKN = false>
__global__ void w32compact_smem8_bwd_kernel(
    const T* __restrict__ dq_n, const T* __restrict__ dk_n, const T* __restrict__ dv_n,
    const T* __restrict__ dq_c, const T* __restrict__ dk_c, const T* __restrict__ dv_c,
    const T* __restrict__ dq_e, const T* __restrict__ dk_e, const T* __restrict__ dv_e,
    const T* __restrict__ dq_i, const T* __restrict__ dk_i, const T* __restrict__ dv_i,
    const T* __restrict__ dgate,
    T* __restrict__ dqkvg,
    const T* __restrict__ qkvg_raw,  // pre-norm qkvg [B, H, W, 448] (QKN only)
    int B, int H, int W, int n_near, int n_far,
    int pt_n, int pb_n, int pl_n, int pr_n, int nh_n, int nw_n,
    int nh_f, int nw_f, int n_e, int n_i,
    float qkn_mf,  // qkn_mf: PyTorch's mean factor float(n_out) / numel for the Q/K norm (QKN only)
    const float* __restrict__ qgain = nullptr,  // raw per-head Q gain p [4] (QKN only)
    float* __restrict__ dgain_part = nullptr) {  // [B*H*W, 4]: per-pixel dL/dp (with qgain)
    const int64_t strip = blockIdx.x;
    const int strips_w = W >> 3;
    const int sx = static_cast<int>(strip % strips_w);
    const int64_t rem = strip / strips_w;
    const int y = static_cast<int>(rem % H);
    const int b = static_cast<int>(rem / H);
    const int x0 = sx << 3;
    const int tid = threadIdx.x;

    __shared__ __align__(16) T sm[8][112 * NHT];
    const int64_t base_pix = (static_cast<int64_t>(b) * H + y) * W + x0;
    if (tid < 32 * NHT) {
        const int p = tid / (4 * NHT), c8 = tid % (4 * NHT);
        *reinterpret_cast<Vec8<T>*>(&sm[p][80 * NHT + c8 * 8]) =
            ld_vec8_cs(dgate + (base_pix + p) * (32 * NHT) + c8 * 8);
    }

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int p = lane >> 2;
    const int c8 = lane & 3;
    const int x = x0 + p;

    for (int task = warp; task < 3 * NHT; task += 8) {
        const int kind = task / NHT;
        const int gh = task % NHT;
        if (kind < 2 && c8 == 3) continue;
        Vec8<T> outv;
        if (gh < n_near) {
            const T* src = (kind == 0) ? dq_n : ((kind == 1) ? dk_n : dv_n);
            const MirrorImgs my = mirror_inverse_fast(y, H, pt_n, pb_n);
            const MirrorImgs mx = mirror_inverse_fast(x, W, pl_n, pr_n);
            float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (int iy = 0; iy < my.cnt; ++iy) {
                const int py = my.get(iy), wy = py >> 3, ly = py & 7;
                for (int ix = 0; ix < mx.cnt; ++ix) {
                    const int px = mx.get(ix), wx = px >> 3, lx = px & 7;
                    const int64_t wid = (static_cast<int64_t>(b) * nh_n + wy) * nw_n + wx;
                    const Vec8<T> v = ld_vec8_cs(src + ((wid * n_near + gh) * 64 + ((ly << 3) | lx)) * 32 + c8 * 8);
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) acc[k] += to_f32(v.v[k]);
                }
            }
            #pragma unroll
            for (int k = 0; k < 8; ++k) outv.v[k] = from_f32<T>(acc[k]);
        } else {
            const int fh = gh - n_near;
            if (kind == 0) {
                const int py = y + 16, px = x + 16;
                int bucket, win_u, vy0, vx0, vw;
                compact_inverse_map(py >> 5, px >> 5, nh_f, nw_f, bucket, win_u, vy0, vx0, vw);
                const int qi = ((py & 31) - vy0) * vw + ((px & 31) - vx0);
                const T* src = (bucket == 0) ? dq_c : ((bucket == 1) ? dq_e : dq_i);
                const int n_u = (bucket == 0) ? 4 : ((bucket == 1) ? n_e : n_i);
                const int q_len = (bucket == 0) ? 256 : ((bucket == 1) ? 512 : 1024);
                const int64_t wid = static_cast<int64_t>(b) * n_u + win_u;
                outv = ld_vec8_cs(src + ((wid * n_far + fh) * q_len + qi) * 32 + c8 * 8);
            } else {
                const MirrorImgs my = mirror_inverse_fast(y, H, 16, 16);
                const MirrorImgs mx = mirror_inverse_fast(x, W, 16, 16);
                float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                for (int iy = 0; iy < my.cnt; ++iy) {
                    const int py = my.get(iy), wy = py >> 5, ly = py & 31;
                    for (int ix = 0; ix < mx.cnt; ++ix) {
                        const int px = mx.get(ix), wx = px >> 5, lx = px & 31;
                        int bucket, win_u, vy0, vx0, vw;
                        compact_inverse_map(wy, wx, nh_f, nw_f, bucket, win_u, vy0, vx0, vw);
                        const T* src = (kind == 1)
                            ? ((bucket == 0) ? dk_c : ((bucket == 1) ? dk_e : dk_i))
                            : ((bucket == 0) ? dv_c : ((bucket == 1) ? dv_e : dv_i));
                        const int n_u = (bucket == 0) ? 4 : ((bucket == 1) ? n_e : n_i);
                        const int64_t wid = static_cast<int64_t>(b) * n_u + win_u;
                        const Vec8<T> v = ld_vec8_cs(src + ((wid * n_far + fh) * 1024 + ((ly << 5) | lx)) * 32 + c8 * 8);
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) acc[k] += to_f32(v.v[k]);
                    }
                }
                #pragma unroll
                for (int k = 0; k < 8; ++k) outv.v[k] = from_f32<T>(acc[k]);
            }
        }
        const int sm_c = (kind == 2) ? (48 * NHT + gh * 32 + c8 * 8) : (kind * (24 * NHT) + gh * 24 + c8 * 8);
        *reinterpret_cast<Vec8<T>*>(&sm[p][sm_c]) = outv;
    }
    __syncthreads();
    if constexpr (QKN) {
        qkn_bwd_smem8<T, NHT>(sm, qkvg_raw + base_pix * (112 * NHT), tid, qkn_mf, qgain,
                         dgain_part != nullptr ? dgain_part + base_pix * NHT : nullptr);
        __syncthreads();
    }

    Vec8<T>* dst8 = reinterpret_cast<Vec8<T>*>(dqkvg + base_pix * (112 * NHT));
    const Vec8<T>* sm8 = reinterpret_cast<const Vec8<T>*>(&sm[0][0]);
    for (int i = tid; i < 112 * NHT; i += 256) {
        st_vec8_cs(reinterpret_cast<T*>(dst8 + i), sm8[i]);
    }
}

// Warp-uniform SMEM 8-pixel coalesced W32-compact unpack + sigmoid gate forward (128 threads)
template <typename T, int NHT>
__global__ void unpack_gate_w32compact_smem8_fwd_kernel(
    const T* __restrict__ o_near,
    const T* __restrict__ o_c, const T* __restrict__ o_e, const T* __restrict__ o_i,
    const T* __restrict__ gate, T* __restrict__ gated_out,
    int B, int H, int W, int n_near, int n_far,
    int pt_n, int pl_n, int nh_n, int nw_n,
    int nh_f, int nw_f, int n_e, int n_i) {
    const int64_t strip = blockIdx.x;
    const int strips_w = W >> 3;
    const int sx = static_cast<int>(strip % strips_w);
    const int64_t rem = strip / strips_w;
    const int y = static_cast<int>(rem % H);
    const int b = static_cast<int>(rem / H);
    const int x0 = sx << 3;
    const int tid = threadIdx.x;

    __shared__ __align__(16) T sm_g[8][32 * NHT];
    const int64_t base_pix = (static_cast<int64_t>(b) * H + y) * W + x0;
    reinterpret_cast<Vec8<T>*>(&sm_g[0][0])[tid] = ld_vec8_cs(gate + base_pix * (32 * NHT) + tid * 8);
    __syncthreads();

    const int gh = tid >> 5;
    const int lane = tid & 31;
    const int p = lane >> 2;
    const int c8 = lane & 3;
    const int x = x0 + p;

    Vec8<T> ov;
    if (gh < n_near) {
        const int py = y + pt_n, px = x + pl_n;
        const int64_t wid = (static_cast<int64_t>(b) * nh_n + (py >> 3)) * nw_n + (px >> 3);
        ov = ld_vec8_cs(o_near + ((wid * n_near + gh) * 64 + (((py & 7) << 3) | (px & 7))) * 32 + c8 * 8);
    } else {
        const int fh = gh - n_near;
        const int py = y + 16, px = x + 16;
        int bucket, win_u, vy0, vx0, vw;
        compact_inverse_map(py >> 5, px >> 5, nh_f, nw_f, bucket, win_u, vy0, vx0, vw);
        const int qi = ((py & 31) - vy0) * vw + ((px & 31) - vx0);
        const T* src = (bucket == 0) ? o_c : ((bucket == 1) ? o_e : o_i);
        const int n_u = (bucket == 0) ? 4 : ((bucket == 1) ? n_e : n_i);
        const int q_len = (bucket == 0) ? 256 : ((bucket == 1) ? 512 : 1024);
        const int64_t wid = static_cast<int64_t>(b) * n_u + win_u;
        ov = ld_vec8_cs(src + ((wid * n_far + fh) * q_len + qi) * 32 + c8 * 8);
    }
    const Vec8<T> gv = *reinterpret_cast<const Vec8<T>*>(&sm_g[p][gh * 32 + c8 * 8]);
    Vec8<T> out;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float sig = to_f32(from_f32<T>(sigmoid_f32(to_f32(gv.v[k]))));
        out.v[k] = from_f32<T>(to_f32(ov.v[k]) * sig);
    }
    *reinterpret_cast<Vec8<T>*>(&sm_g[p][gh * 32 + c8 * 8]) = out;
    __syncthreads();
    st_vec8_cs(gated_out + base_pix * (32 * NHT) + tid * 8, reinterpret_cast<const Vec8<T>*>(&sm_g[0][0])[tid]);
}

// Warp-uniform SMEM 8-pixel coalesced IET unpack + sigmoid gate forward (128 threads)
template <typename T, int NHT>
__global__ void iet_unpack_gate_smem8_fwd_kernel(
    const T* __restrict__ o_near, const T* __restrict__ o_iet,
    const T* __restrict__ gate, T* __restrict__ gated_out,
    int B, int H, int W, int n_near, int n_far,
    int pt_n, int pl_n, int nh_n, int nw_n, int th, int tw) {
    const int64_t strip = blockIdx.x;
    const int strips_w = W >> 3;
    const int sx = static_cast<int>(strip % strips_w);
    const int64_t rem = strip / strips_w;
    const int y = static_cast<int>(rem % H);
    const int b = static_cast<int>(rem / H);
    const int x0 = sx << 3;
    const int tid = threadIdx.x;

    __shared__ __align__(16) T sm_g[8][32 * NHT];
    const int64_t base_pix = (static_cast<int64_t>(b) * H + y) * W + x0;
    reinterpret_cast<Vec8<T>*>(&sm_g[0][0])[tid] = ld_vec8_cs(gate + base_pix * (32 * NHT) + tid * 8);
    __syncthreads();

    const int gh = tid >> 5;
    const int lane = tid & 31;
    const int p = lane >> 2;
    const int c8 = lane & 3;
    const int x = x0 + p;

    Vec8<T> ov;
    if (gh < n_near) {
        const int py = y + pt_n, px = x + pl_n;
        const int64_t wid = (static_cast<int64_t>(b) * nh_n + (py >> 3)) * nw_n + (px >> 3);
        ov = ld_vec8_cs(o_near + ((wid * n_near + gh) * 64 + (((py & 7) << 3) | (px & 7))) * 32 + c8 * 8);
    } else {
        const int fh = gh - n_near;
        const int ty = y >> 4, ly = y & 15;
        const int tx = x0 >> 4, lx = (x0 & 15) + p;
        const int nt = th * tw;
        const int tq = ty * tw + tx;
        const int64_t off = (((static_cast<int64_t>(b) * n_far + fh) * nt + tq) * 256 + ((ly << 4) | lx)) * 32 + c8 * 8;
        ov = ld_vec8_cs(o_iet + off);
    }
    const Vec8<T> gv = *reinterpret_cast<const Vec8<T>*>(&sm_g[p][gh * 32 + c8 * 8]);
    Vec8<T> out;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float sig = to_f32(from_f32<T>(sigmoid_f32(to_f32(gv.v[k]))));
        out.v[k] = from_f32<T>(to_f32(ov.v[k]) * sig);
    }
    *reinterpret_cast<Vec8<T>*>(&sm_g[p][gh * 32 + c8 * 8]) = out;
    __syncthreads();
    st_vec8_cs(gated_out + base_pix * (32 * NHT) + tid * 8, reinterpret_cast<const Vec8<T>*>(&sm_g[0][0])[tid]);
}

// Warp-uniform SMEM 8-pixel coalesced IET near + far Q + gate backward (runs strictly before iet_bwd_far_kv_coherent!)
template <typename T, int NHT>
__global__ void iet_bwd_near_q_gate_smem8_kernel(
    const T* __restrict__ dq_n, const T* __restrict__ dk_n, const T* __restrict__ dv_n,
    const T* __restrict__ dq_iet, const T* __restrict__ dgate,
    T* __restrict__ dqkvg,
    int B, int H, int W, int n_near, int n_far,
    int pt_n, int pb_n, int pl_n, int pr_n, int nh_n, int nw_n, int th, int tw) {
    const int64_t strip = blockIdx.x;
    const int strips_w = W >> 3;
    const int sx = static_cast<int>(strip % strips_w);
    const int64_t rem = strip / strips_w;
    const int y = static_cast<int>(rem % H);
    const int b = static_cast<int>(rem / H);
    const int x0 = sx << 3;
    const int tid = threadIdx.x;

    __shared__ __align__(16) T sm[8][112 * NHT];
    const int64_t base_pix = (static_cast<int64_t>(b) * H + y) * W + x0;
    if (tid < 32 * NHT) {
        const int p = tid / (4 * NHT), c8 = tid % (4 * NHT);
        *reinterpret_cast<Vec8<T>*>(&sm[p][80 * NHT + c8 * 8]) =
            ld_vec8_cs(dgate + (base_pix + p) * (32 * NHT) + c8 * 8);
    }

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int p = lane >> 2;
    const int c8 = lane & 3;
    const int x = x0 + p;
    const T zero_t = from_f32<T>(0.0f);

    for (int task = warp; task < 3 * NHT; task += 8) {
        const int kind = task / NHT;
        const int gh = task % NHT;
        if (kind < 2 && c8 == 3) continue;
        Vec8<T> outv;
        if (gh < n_near) {
            const T* src = (kind == 0) ? dq_n : ((kind == 1) ? dk_n : dv_n);
            const MirrorImgs my = mirror_inverse_fast(y, H, pt_n, pb_n);
            const MirrorImgs mx = mirror_inverse_fast(x, W, pl_n, pr_n);
            float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (int iy = 0; iy < my.cnt; ++iy) {
                const int py = my.get(iy), wy = py >> 3, ly = py & 7;
                for (int ix = 0; ix < mx.cnt; ++ix) {
                    const int px = mx.get(ix), wx = px >> 3, lx = px & 7;
                    const int64_t wid = (static_cast<int64_t>(b) * nh_n + wy) * nw_n + wx;
                    const Vec8<T> v = ld_vec8_cs(src + ((wid * n_near + gh) * 64 + ((ly << 3) | lx)) * 32 + c8 * 8);
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) acc[k] += to_f32(v.v[k]);
                }
            }
            #pragma unroll
            for (int k = 0; k < 8; ++k) outv.v[k] = from_f32<T>(acc[k]);
        } else if (kind == 0) {
            const int fh = gh - n_near;
            const int nt = th * tw;
            const int ty = y >> 4, ly = y & 15;
            const int tx = x0 >> 4, lx = (x0 & 15) + p;
            const int tq = ty * tw + tx;
            const int64_t off = (((static_cast<int64_t>(b) * n_far + fh) * nt + tq) * 256 + ((ly << 4) | lx)) * 32 + c8 * 8;
            outv = ld_vec8_cs(dq_iet + off);
        } else {
            #pragma unroll
            for (int k = 0; k < 8; ++k) outv.v[k] = zero_t;
        }
        const int sm_c = (kind == 2) ? (48 * NHT + gh * 32 + c8 * 8) : (kind * (24 * NHT) + gh * 24 + c8 * 8);
        *reinterpret_cast<Vec8<T>*>(&sm[p][sm_c]) = outv;
    }
    __syncthreads();

    Vec8<T>* dst8 = reinterpret_cast<Vec8<T>*>(dqkvg + base_pix * (112 * NHT));
    const Vec8<T>* sm8 = reinterpret_cast<const Vec8<T>*>(&sm[0][0]);
    for (int i = tid; i < 112 * NHT; i += 256) {
        st_vec8_cs(reinterpret_cast<T*>(dst8 + i), sm8[i]);
    }
}

template <typename T>
__global__ void copy_gate_from_qkvg_kernel(
    const T* __restrict__ qkvg,   // [B, H, W, 448]
    T* __restrict__ gate_out,     // [B, H, W, 128]
    int64_t num_pixels,
    int nht) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t pix = idx / (4 * nht);   // 16 Vec8 per pixel (128 elems)
    const int c8 = static_cast<int>(idx % (4 * nht));
    if (pix >= num_pixels) return;
    st_vec8_cs(gate_out + pix * (32 * nht) + c8 * 8, ld_vec8_cs(qkvg + pix * (112 * nht) + 80 * nht + c8 * 8));
}

// ===========================================================================
// 2. Compact Shifted W32 Pack Forward (3 exact buckets: 256 / 512 / 1024 Q)
// ===========================================================================
template <typename T, bool QKN = false>
__global__ void pack_w32compact_q_kernel(
    const T* __restrict__ qkvg,
    const float* __restrict__ pq,   // [nf, 1024, 8]
    T* __restrict__ q_out,          // [B*n_u, nf, Q_len, 32]
    int B, int H, int W,
    int nh, int nw,
    int head_start, int nf,
    int bucket, int n_u, int q_len,
    int nht,
    float qkn_mf,  // qkn_mf: PyTorch's mean factor float(n_out) / numel for the Q/K norm (QKN only)
    const float* __restrict__ qgain = nullptr) {  // raw per-head Q gain p [nht]: Q *= 4**tanh(p) (QKN only)
    const int64_t total_toks = static_cast<int64_t>(B) * n_u * nf * q_len;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t tok = idx >> 2;
    const int c8 = static_cast<int>(idx & 3);
    if (tok >= total_toks) return;

    const int qi = static_cast<int>(tok % q_len);
    int64_t rem = tok / q_len;
    const int fh = static_cast<int>(rem % nf);
    rem /= nf;
    const int u = static_cast<int>(rem % n_u);
    const int b = static_cast<int>(rem / n_u);

    const CompactWinInfo info = compact_forward_map(bucket, u, nh, nw);
    const int ly = info.vy0 + qi / info.vw;
    const int lx = info.vx0 + qi % info.vw;
    const int local_pos = (ly << 5) | lx;
    const int64_t out_off = tok * 32 + c8 * 8;

    if constexpr (QKN) {
        const bool act = c8 < 3;
        Vec8<T> qv = vec8_zero<T>();
        if (act) {
            const int y = info.wy * 32 + ly - 16;
            const int x = info.wx * 32 + lx - 16;
            const int64_t pix_off = ((static_cast<int64_t>(b) * H + y) * W + x) * (112 * nht);
            qv = ld_vec8_cs(qkvg + pix_off + (head_start + fh) * 24 + c8 * 8);
        }
        qkn_fwd_vec8(qv, act, qkn_mf, qgain != nullptr ? qgain_from_raw(qgain[head_start + fh]) : 1.f);
        if (act) {
            st_vec8_cs(q_out + out_off, qv);
            return;
        }
    }
    if (c8 < 3) {
        const int y = info.wy * 32 + ly - 16;
        const int x = info.wx * 32 + lx - 16;
        const int gh = head_start + fh;
        const int64_t pix_off = ((static_cast<int64_t>(b) * H + y) * W + x) * (112 * nht);
        st_vec8_cs(q_out + out_off, ld_vec8_cs(qkvg + pix_off + gh * 24 + c8 * 8));
    } else {
        const float* pq_p = pq + (static_cast<int64_t>(fh) * 1024 + local_pos) * 8;
        Vec8<T> qv;
        #pragma unroll
        for (int i = 0; i < 8; ++i) qv.v[i] = from_f32<T>(pq_p[i]);
        st_vec8_cs(q_out + out_off, qv);
    }
}

template <typename T, bool QKN = false>
__global__ void pack_w32compact_kv_kernel(
    const T* __restrict__ qkvg,
    const float* __restrict__ pk,   // [nf, 1024, 8]
    T* __restrict__ k_out,          // [B*n_u, nf, 1024, 32]
    T* __restrict__ v_out,          // [B*n_u, nf, 1024, 32]
    int B, int H, int W,
    int nh, int nw,
    int head_start, int nf,
    int bucket, int n_u,
    int nht,
    float qkn_mf) {  // qkn_mf: PyTorch's mean factor float(n_out) / numel for the Q/K norm (QKN only)
    const int64_t total_toks = static_cast<int64_t>(B) * n_u * nf * 1024;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t tok = idx >> 2;
    const int c8 = static_cast<int>(idx & 3);
    if (tok >= total_toks) return;

    const int ki = static_cast<int>(tok & 1023);
    int64_t rem = tok >> 10;
    const int fh = static_cast<int>(rem % nf);
    rem /= nf;
    const int u = static_cast<int>(rem % n_u);
    const int b = static_cast<int>(rem / n_u);

    const CompactWinInfo info = compact_forward_map(bucket, u, nh, nw);
    const int ly = ki >> 5;
    const int lx = ki & 31;
    const int y = mirror_idx(info.wy * 32 + ly, H, 16, 16);
    const int x = mirror_idx(info.wx * 32 + lx, W, 16, 16);
    const int gh = head_start + fh;
    const int64_t pix_off = ((static_cast<int64_t>(b) * H + y) * W + x) * (112 * nht);
    const int64_t out_off = tok * 32 + c8 * 8;

    st_vec8_cs(v_out + out_off, ld_vec8_cs(qkvg + pix_off + 48 * nht + gh * 32 + c8 * 8));

    if constexpr (QKN) {
        const bool act = c8 < 3;
        Vec8<T> kv = vec8_zero<T>();
        if (act) kv = ld_vec8_cs(qkvg + pix_off + 24 * nht + gh * 24 + c8 * 8);
        qkn_fwd_vec8(kv, act, qkn_mf);
        if (act) {
            st_vec8_cs(k_out + out_off, kv);
            return;
        }
    }
    if (c8 < 3) {
        st_vec8_cs(k_out + out_off, ld_vec8_cs(qkvg + pix_off + 24 * nht + gh * 24 + c8 * 8));
    } else {
        const float* pk_p = pk + (static_cast<int64_t>(fh) * 1024 + ki) * 8;
        Vec8<T> kv;
        #pragma unroll
        for (int i = 0; i < 8; ++i) kv.v[i] = from_f32<T>(pk_p[i]);
        st_vec8_cs(k_out + out_off, kv);
    }
}

// ===========================================================================
// 3. Zero-Atomic Deterministic Window Pack Backward -> Unified dqkvg[B,H,W,448]
// ===========================================================================
// Gather the dqkvg Vec8 `blk` (Q/K/V channel chunk) of pixel (b, y, x) from the packed windows.
template <typename T>
__device__ __forceinline__ Vec8<T> std_bwd_gather_vec8(
    const T* __restrict__ dq_n, const T* __restrict__ dk_n, const T* __restrict__ dv_n,
    const T* __restrict__ dq_f, const T* __restrict__ dk_f, const T* __restrict__ dv_f,
    int b, int y, int x, int blk, int H, int W,
    int n_near,
    int pt_n, int pb_n, int pl_n, int pr_n, int nh_n, int nw_n,
    int pt_f, int pb_f, int pl_f, int pr_f, int nh_f, int nw_f,
    int n_far, int nht) {
    int kind, gh, sub_c8;
    if (blk < 3 * nht) {
        kind = 0; gh = blk / 3; sub_c8 = blk % 3;
    } else if (blk < 6 * nht) {
        kind = 1; gh = (blk - 3 * nht) / 3; sub_c8 = (blk - 3 * nht) % 3;
    } else {
        kind = 2; gh = (blk - 6 * nht) >> 2; sub_c8 = (blk - 6 * nht) & 3;
    }

    const bool is_near = (gh < n_near);
    const int lh = is_near ? gh : (gh - n_near);
    const int ws = is_near ? 8 : 32;
    const int L = is_near ? 64 : 1024;
    const int pt = is_near ? pt_n : pt_f;
    const int pb = is_near ? pb_n : pb_f;
    const int pl = is_near ? pl_n : pl_f;
    const int pr = is_near ? pr_n : pr_f;
    const int nh = is_near ? nh_n : nh_f;
    const int nw = is_near ? nw_n : nw_f;
    const int n_h = is_near ? n_near : n_far;

    const T* src = is_near
        ? (kind == 0 ? dq_n : (kind == 1 ? dk_n : dv_n))
        : (kind == 0 ? dq_f : (kind == 1 ? dk_f : dv_f));

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (H > pt && H > pb && W > pl && W > pr) {
        const MirrorImgs my = mirror_inverse_fast(y, H, pt, pb);
        const MirrorImgs mx = mirror_inverse_fast(x, W, pl, pr);
        for (int iy = 0; iy < my.cnt; ++iy) {
            const int py = my.get(iy);
            const int wy = py / ws;
            const int ly = py - wy * ws;
            for (int ix = 0; ix < mx.cnt; ++ix) {
                const int px = mx.get(ix);
                const int wx = px / ws;
                const int lx = px - wx * ws;
                const int64_t win_id = (static_cast<int64_t>(b) * nh + wy) * nw + wx;
                const int64_t off = ((win_id * n_h + lh) * L + (ly * ws + lx)) * 32 + sub_c8 * 8;
                const Vec8<T> v = *reinterpret_cast<const Vec8<T>*>(src + off);
                #pragma unroll
                for (int k = 0; k < 8; ++k) acc[k] += to_f32(v.v[k]);
            }
        }
    } else {
        const int hp = H + pt + pb, wp = W + pl + pr;
        for (int py = 0; py < hp; ++py) {
            if (mirror_idx(py, H, pt, pb) != y) continue;
            const int wy = py / ws, ly = py - wy * ws;
            for (int px = 0; px < wp; ++px) {
                if (mirror_idx(px, W, pl, pr) != x) continue;
                const int wx = px / ws, lx = px - wx * ws;
                const int64_t win_id = (static_cast<int64_t>(b) * nh + wy) * nw + wx;
                const int64_t off = ((win_id * n_h + lh) * L + (ly * ws + lx)) * 32 + sub_c8 * 8;
                const Vec8<T> v = *reinterpret_cast<const Vec8<T>*>(src + off);
                #pragma unroll
                for (int k = 0; k < 8; ++k) acc[k] += to_f32(v.v[k]);
            }
        }
    }

    Vec8<T> out;
    #pragma unroll
    for (int k = 0; k < 8; ++k) out.v[k] = from_f32<T>(acc[k]);
    return out;
}

// One thread per output Vec8 (14 * nht per pixel). With QKN, each head's Q (and K) gets an aligned
// 4-lane group instead (16 * nht threads per pixel) so the norm backward can reduce over its 24 channels.
template <typename T, bool QKN = false>
__global__ void bifocal_pack_std_bwd_dqkvg_kernel(
    const T* __restrict__ dq_n, const T* __restrict__ dk_n, const T* __restrict__ dv_n,
    const T* __restrict__ dq_f, const T* __restrict__ dk_f, const T* __restrict__ dv_f,
    const T* __restrict__ dgate,   // [B, H, W, 32 * nht]
    T* __restrict__ dqkvg,         // [B, H, W, 112 * nht]
    int B, int H, int W,
    int n_near, int n_far,
    int pt_n, int pb_n, int pl_n, int pr_n, int nh_n, int nw_n,
    int pt_f, int pb_f, int pl_f, int pr_f, int nh_f, int nw_f,
    const T* __restrict__ qkvg_raw,  // pre-norm qkvg [B, H, W, 112 * nht] (QKN only)
    int nht,
    float qkn_mf,  // qkn_mf: PyTorch's mean factor float(n_out) / numel for the Q/K norm (QKN only)
    const float* __restrict__ qgain = nullptr,  // raw per-head Q gain p [nht] (QKN only)
    float* __restrict__ dgain_part = nullptr) {  // [B*H*W, nht]: per-pixel dL/dp (with qgain)
    const int per_pix = (QKN ? 16 : 14) * nht;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t pix = idx / per_pix;
    const int item = static_cast<int>(idx - pix * per_pix);
    const int64_t total_pix = static_cast<int64_t>(B) * H * W;
    if (pix >= total_pix) return;

    const int x = static_cast<int>(pix % W);
    int64_t rem = pix / W;
    const int y = static_cast<int>(rem % H);
    const int b = static_cast<int>(rem / H);
    T* drow = dqkvg + pix * (112 * nht);

    int blk = item;
    if constexpr (QKN) {
        if (item < 8 * nht) {
            const int c8 = item & 3;
            const bool act = c8 < 3;
            const int qb = (item >> 2) * 3 + (act ? c8 : 0);
            Vec8<T> gv = vec8_zero<T>(), xv = vec8_zero<T>();
            if (act) {
                gv = std_bwd_gather_vec8(dq_n, dk_n, dv_n, dq_f, dk_f, dv_f, b, y, x, qb, H, W, n_near,
                                         pt_n, pb_n, pl_n, pr_n, nh_n, nw_n, pt_f, pb_f, pl_f, pr_f, nh_f, nw_f,
                                         n_far, nht);
                xv = ld_vec8_cs(qkvg_raw + pix * (112 * nht) + qb * 8);
            }
            const int grp = item >> 2;  // groups 0..nht-1: Q heads; nht..2nht-1: K heads
            Vec8<T> dx;
            if (qgain != nullptr && grp < nht) {
                float dgn;
                const float praw = qgain[grp];
                dx = qkn_bwd_vec8(gv, xv, act, qkn_mf, qgain_from_raw(praw), &dgn);
                if (c8 == 0) dgain_part[pix * nht + grp] = dgn * qgain_dgdp(praw);  // dL/dp
            } else {
                dx = qkn_bwd_vec8(gv, xv, act, qkn_mf);
            }
            if (act) st_vec8_cs(drow + qb * 8, dx);
            return;
        }
        blk = item - 2 * nht;
    }

    if (blk >= 10 * nht) {
        // Gate channels 80*nht .. 112*nht
        const int c8 = blk - 10 * nht;
        st_vec8_cs(drow + blk * 8, ld_vec8_cs(dgate + pix * (32 * nht) + c8 * 8));
        return;
    }
    st_vec8_cs(drow + blk * 8,
               std_bwd_gather_vec8(dq_n, dk_n, dv_n, dq_f, dk_f, dv_f, b, y, x, blk, H, W, n_near,
                                   pt_n, pb_n, pl_n, pr_n, nh_n, nw_n, pt_f, pb_f, pl_f, pr_f, nh_f, nw_f,
                                   n_far, nht));
}

// Gather the dqkvg Vec8 `blk` (Q/K/V channel chunk) of pixel (b, y, x) for the compact W32 layout.
template <typename T>
__device__ __forceinline__ Vec8<T> w32compact_bwd_gather_vec8(
    const T* __restrict__ dq_n, const T* __restrict__ dk_n, const T* __restrict__ dv_n,
    const T* __restrict__ dq_c, const T* __restrict__ dk_c, const T* __restrict__ dv_c,
    const T* __restrict__ dq_e, const T* __restrict__ dk_e, const T* __restrict__ dv_e,
    const T* __restrict__ dq_i, const T* __restrict__ dk_i, const T* __restrict__ dv_i,
    int b, int y, int x, int blk, int H, int W,
    int n_near, int n_far,
    int pt_n, int pb_n, int pl_n, int pr_n, int nh_n, int nw_n,
    int nh_f, int nw_f, int n_e, int n_i,
    int nht) {
    int kind, gh, sub_c8;
    if (blk < 3 * nht) {
        kind = 0; gh = blk / 3; sub_c8 = blk % 3;
    } else if (blk < 6 * nht) {
        kind = 1; gh = (blk - 3 * nht) / 3; sub_c8 = (blk - 3 * nht) % 3;
    } else {
        kind = 2; gh = (blk - 6 * nht) >> 2; sub_c8 = (blk - 6 * nht) & 3;
    }

    if (gh < n_near) {
        // Near W8 (compact path guarantees H,W >= 64 > pt_n,pb_n,pl_n,pr_n <= 7)
        const T* src = (kind == 0) ? dq_n : ((kind == 1) ? dk_n : dv_n);
        const MirrorImgs my = mirror_inverse_fast(y, H, pt_n, pb_n);
        const MirrorImgs mx = mirror_inverse_fast(x, W, pl_n, pr_n);
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int iy = 0; iy < my.cnt; ++iy) {
            const int py = my.get(iy);
            const int wy = py >> 3;
            const int ly = py & 7;
            for (int ix = 0; ix < mx.cnt; ++ix) {
                const int px = mx.get(ix);
                const int wx = px >> 3;
                const int lx = px & 7;
                const int64_t win_id = (static_cast<int64_t>(b) * nh_n + wy) * nw_n + wx;
                const int64_t off = ((win_id * n_near + gh) * 64 + ((ly << 3) | lx)) * 32 + sub_c8 * 8;
                const Vec8<T> v = *reinterpret_cast<const Vec8<T>*>(src + off);
                #pragma unroll
                for (int k = 0; k < 8; ++k) acc[k] += to_f32(v.v[k]);
            }
        }
        Vec8<T> out;
        #pragma unroll
        for (int k = 0; k < 8; ++k) out.v[k] = from_f32<T>(acc[k]);
        return out;
    }

    const int fh = gh - n_near;
    if (kind == 0) {
        // Compact shifted W32 Q: EVERY valid pixel appears EXACTLY ONCE!
        const int py = y + 16;
        const int px = x + 16;
        const int wy = py >> 5, ly = py & 31;
        const int wx = px >> 5, lx = px & 31;
        int bucket, win_u, vy0, vx0, vw;
        compact_inverse_map(wy, wx, nh_f, nw_f, bucket, win_u, vy0, vx0, vw);
        const int qi = (ly - vy0) * vw + (lx - vx0);
        const T* src = (bucket == 0) ? dq_c : ((bucket == 1) ? dq_e : dq_i);
        const int n_u = (bucket == 0) ? 4 : ((bucket == 1) ? n_e : n_i);
        const int q_len = (bucket == 0) ? 256 : ((bucket == 1) ? 512 : 1024);
        const int64_t win_id = static_cast<int64_t>(b) * n_u + win_u;
        const int64_t off = ((win_id * n_far + fh) * q_len + qi) * 32 + sub_c8 * 8;
        return ld_vec8_cs(src + off);
    }
    // Compact shifted W32 K or V: up to 4 reflected images across buckets (H,W >= 64 > 16)!
    const MirrorImgs my = mirror_inverse_fast(y, H, 16, 16);
    const MirrorImgs mx = mirror_inverse_fast(x, W, 16, 16);
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int iy = 0; iy < my.cnt; ++iy) {
        const int py = my.get(iy);
        const int wy = py >> 5, ly = py & 31;
        for (int ix = 0; ix < mx.cnt; ++ix) {
            const int px = mx.get(ix);
            const int wx = px >> 5, lx = px & 31;
            int bucket, win_u, vy0, vx0, vw;
            compact_inverse_map(wy, wx, nh_f, nw_f, bucket, win_u, vy0, vx0, vw);
            const T* src = (kind == 1)
                ? ((bucket == 0) ? dk_c : ((bucket == 1) ? dk_e : dk_i))
                : ((bucket == 0) ? dv_c : ((bucket == 1) ? dv_e : dv_i));
            const int n_u = (bucket == 0) ? 4 : ((bucket == 1) ? n_e : n_i);
            const int64_t win_id = static_cast<int64_t>(b) * n_u + win_u;
            const int64_t off = ((win_id * n_far + fh) * 1024 + ((ly << 5) | lx)) * 32 + sub_c8 * 8;
            const Vec8<T> v = *reinterpret_cast<const Vec8<T>*>(src + off);
            #pragma unroll
            for (int k = 0; k < 8; ++k) acc[k] += to_f32(v.v[k]);
        }
    }
    Vec8<T> out;
    #pragma unroll
    for (int k = 0; k < 8; ++k) out.v[k] = from_f32<T>(acc[k]);
    return out;
}

// Same thread maps as bifocal_pack_std_bwd_dqkvg_kernel (14 * nht, or 16 * nht with QKN).
template <typename T, bool QKN = false>
__global__ void bifocal_pack_w32compact_bwd_dqkvg_kernel(
    const T* __restrict__ dq_n, const T* __restrict__ dk_n, const T* __restrict__ dv_n,
    const T* __restrict__ dq_c, const T* __restrict__ dk_c, const T* __restrict__ dv_c,
    const T* __restrict__ dq_e, const T* __restrict__ dk_e, const T* __restrict__ dv_e,
    const T* __restrict__ dq_i, const T* __restrict__ dk_i, const T* __restrict__ dv_i,
    const T* __restrict__ dgate,
    T* __restrict__ dqkvg,
    int B, int H, int W,
    int n_near, int n_far,
    int pt_n, int pb_n, int pl_n, int pr_n, int nh_n, int nw_n,
    int nh_f, int nw_f, int n_e, int n_i,
    const T* __restrict__ qkvg_raw,  // pre-norm qkvg [B, H, W, 112 * nht] (QKN only)
    int nht,
    float qkn_mf,  // qkn_mf: PyTorch's mean factor float(n_out) / numel for the Q/K norm (QKN only)
    const float* __restrict__ qgain = nullptr,  // raw per-head Q gain p [nht] (QKN only)
    float* __restrict__ dgain_part = nullptr) {  // [B*H*W, nht]: per-pixel dL/dp (with qgain)
    const int per_pix = (QKN ? 16 : 14) * nht;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t pix = idx / per_pix;
    const int item = static_cast<int>(idx - pix * per_pix);
    const int64_t total_pix = static_cast<int64_t>(B) * H * W;
    if (pix >= total_pix) return;

    const int x = static_cast<int>(pix % W);
    int64_t rem = pix / W;
    const int y = static_cast<int>(rem % H);
    const int b = static_cast<int>(rem / H);
    T* drow = dqkvg + pix * (112 * nht);

    int blk = item;
    if constexpr (QKN) {
        if (item < 8 * nht) {
            const int c8 = item & 3;
            const bool act = c8 < 3;
            const int qb = (item >> 2) * 3 + (act ? c8 : 0);
            Vec8<T> gv = vec8_zero<T>(), xv = vec8_zero<T>();
            if (act) {
                gv = w32compact_bwd_gather_vec8(dq_n, dk_n, dv_n, dq_c, dk_c, dv_c, dq_e, dk_e, dv_e,
                                                dq_i, dk_i, dv_i, b, y, x, qb, H, W, n_near, n_far,
                                                pt_n, pb_n, pl_n, pr_n, nh_n, nw_n, nh_f, nw_f, n_e, n_i, nht);
                xv = ld_vec8_cs(qkvg_raw + pix * (112 * nht) + qb * 8);
            }
            const int grp = item >> 2;  // groups 0..nht-1: Q heads; nht..2nht-1: K heads
            Vec8<T> dx;
            if (qgain != nullptr && grp < nht) {
                float dgn;
                const float praw = qgain[grp];
                dx = qkn_bwd_vec8(gv, xv, act, qkn_mf, qgain_from_raw(praw), &dgn);
                if (c8 == 0) dgain_part[pix * nht + grp] = dgn * qgain_dgdp(praw);  // dL/dp
            } else {
                dx = qkn_bwd_vec8(gv, xv, act, qkn_mf);
            }
            if (act) st_vec8_cs(drow + qb * 8, dx);
            return;
        }
        blk = item - 2 * nht;
    }

    if (blk >= 10 * nht) {
        const int c8 = blk - 10 * nht;
        st_vec8_cs(drow + blk * 8, ld_vec8_cs(dgate + pix * (32 * nht) + c8 * 8));
        return;
    }
    st_vec8_cs(drow + blk * 8,
               w32compact_bwd_gather_vec8(dq_n, dk_n, dv_n, dq_c, dk_c, dv_c, dq_e, dk_e, dv_e,
                                          dq_i, dk_i, dv_i, b, y, x, blk, H, W, n_near, n_far,
                                          pt_n, pb_n, pl_n, pr_n, nh_n, nw_n, nh_f, nw_f, n_e, n_i, nht));
}

// High-occupancy single-kernel deterministic FP32 reduction for dpq / dpk (Standard Window)
// 1 CTA per (h, pos), NTHREADS cooperating across windows with 128-bit Vec8<T> loads!
template <typename T, int NTHREADS>
__global__ void reduce_dpq_dpk_std_kernel(
    const T* __restrict__ dq,       // [nwin, n_h, L, 32]
    const T* __restrict__ dk,       // [nwin, n_h, L, 32]
    float* __restrict__ dpq,        // [n_h, L, 8]
    float* __restrict__ dpk,        // [n_h, L, 8]
    int nwin, int n_h, int L) {
    const int hp = blockIdx.x;      // 0 .. n_h * L - 1
    const int h = hp / L;
    const int pos = hp - h * L;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    constexpr int NWARPS = NTHREADS / 32;

    const int64_t stride = static_cast<int64_t>(n_h) * L * 32;
    const int64_t base = (static_cast<int64_t>(h) * L + pos) * 32 + 24;

    float sq[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float sk[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int w = tid; w < nwin; w += NTHREADS) {
        const int64_t off = static_cast<int64_t>(w) * stride + base;
        const Vec8<T> qv = *reinterpret_cast<const Vec8<T>*>(dq + off);
        const Vec8<T> kv = *reinterpret_cast<const Vec8<T>*>(dk + off);
        #pragma unroll
        for (int f = 0; f < 8; ++f) {
            sq[f] += to_f32(qv.v[f]);
            sk[f] += to_f32(kv.v[f]);
        }
    }

    __shared__ float sm[NWARPS][16];
    #pragma unroll
    for (int f = 0; f < 8; ++f) {
        float wq = warp_sum(sq[f]);
        float wk = warp_sum(sk[f]);
        if (lane == 0) {
            sm[warp][f] = wq;
            sm[warp][8 + f] = wk;
        }
    }
    __syncthreads();

    if (tid < 16) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < NWARPS; ++w) tot += sm[w][tid];
        const float qtot = to_f32(from_f32<T>(tot));
        if (tid < 8) {
            dpq[hp * 8 + tid] = qtot;
        } else {
            dpk[hp * 8 + (tid - 8)] = qtot;
        }
    }
}

// Deterministic FP32 reduction for dpq_far / dpk_far (Compact Shifted W32)
template <typename T>
__global__ void reduce_dpq_dpk_w32compact_kernel(
    const T* __restrict__ dq_c, const T* __restrict__ dk_c,
    const T* __restrict__ dq_e, const T* __restrict__ dk_e,
    const T* __restrict__ dq_i, const T* __restrict__ dk_i,
    float* __restrict__ dpq,
    float* __restrict__ dpk,
    int B, int nf, int nh, int nw, int n_e, int n_i) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = nf * 1024 * 8;
    if (idx >= total) return;
    const int f = idx & 7;
    const int pos = (idx >> 3) & 1023;
    const int fh = (idx >> 3) >> 10;
    const int ly = pos >> 5;
    const int lx = pos & 31;

    float sq = 0.0f;
    float sk = 0.0f;

    // 1. Corners (n_u = 4, q_len = 256)
    for (int u = 0; u < 4; ++u) {
        const CompactWinInfo info = compact_forward_map(0, u, nh, nw);
        const bool q_valid = (ly >= info.vy0 && ly < info.vy0 + info.vh && lx >= info.vx0 && lx < info.vx0 + info.vw);
        const int qi = (ly - info.vy0) * info.vw + (lx - info.vx0);
        for (int b = 0; b < B; ++b) {
            const int64_t wid = static_cast<int64_t>(b) * 4 + u;
            sk += to_f32(dk_c[((wid * nf + fh) * 1024 + pos) * 32 + 24 + f]);
            if (q_valid) {
                sq += to_f32(dq_c[((wid * nf + fh) * 256 + qi) * 32 + 24 + f]);
            }
        }
    }
    // 2. Edges (n_u = n_e, q_len = 512)
    for (int u = 0; u < n_e; ++u) {
        const CompactWinInfo info = compact_forward_map(1, u, nh, nw);
        const bool q_valid = (ly >= info.vy0 && ly < info.vy0 + info.vh && lx >= info.vx0 && lx < info.vx0 + info.vw);
        const int qi = (ly - info.vy0) * info.vw + (lx - info.vx0);
        for (int b = 0; b < B; ++b) {
            const int64_t wid = static_cast<int64_t>(b) * n_e + u;
            sk += to_f32(dk_e[((wid * nf + fh) * 1024 + pos) * 32 + 24 + f]);
            if (q_valid) {
                sq += to_f32(dq_e[((wid * nf + fh) * 512 + qi) * 32 + 24 + f]);
            }
        }
    }
    // 3. Interior (n_u = n_i, q_len = 1024, always valid)
    for (int u = 0; u < n_i; ++u) {
        for (int b = 0; b < B; ++b) {
            const int64_t wid = static_cast<int64_t>(b) * n_i + u;
            const int64_t off = ((wid * nf + fh) * 1024 + pos) * 32 + 24 + f;
            sk += to_f32(dk_i[off]);
            sq += to_f32(dq_i[off]);
        }
    }

    dpq[idx] = to_f32(from_f32<T>(sq));
    dpk[idx] = to_f32(from_f32<T>(sk));
}

// ===========================================================================
// 4. Fused Unpack + Sigmoid Gate Forward & Backward (Std & Compact W32)
// ===========================================================================
template <typename T>
__global__ void bifocal_unpack_gate_std_fwd_kernel(
    const T* __restrict__ o_near,   // [B*nh_n*nw_n, n_near, 64, 32]
    const T* __restrict__ o_far,    // [B*nh_f*nw_f, n_far, 1024, 32] (may be null if n_far==0)
    const T* __restrict__ gate,     // [B, H, W, 128]
    T* __restrict__ gated_out,      // [B, H, W, 128]
    int B, int H, int W,
    int n_near, int n_far,
    int pt_n, int pl_n, int nh_n, int nw_n,
    int pt_f, int pl_f, int nh_f, int nw_f,
    int nht) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t pix = idx / (4 * nht);   // 16 Vec8 per pixel
    const int c8 = static_cast<int>(idx % (4 * nht));
    const int64_t total_pix = static_cast<int64_t>(B) * H * W;
    if (pix >= total_pix) return;

    const int x = static_cast<int>(pix % W);
    int64_t rem = pix / W;
    const int y = static_cast<int>(rem % H);
    const int b = static_cast<int>(rem / H);

    const int gh = c8 >> 2;
    const int sub = (c8 & 3) * 8;
    Vec8<T> ov;
    if (gh < n_near) {
        const int py = y + pt_n, px = x + pl_n;
        const int wy = py >> 3, ly = py & 7;
        const int wx = px >> 3, lx = px & 7;
        const int64_t wid = (static_cast<int64_t>(b) * nh_n + wy) * nw_n + wx;
        const int64_t off = ((wid * n_near + gh) * 64 + ((ly << 3) | lx)) * 32 + sub;
        ov = *reinterpret_cast<const Vec8<T>*>(o_near + off);
    } else {
        const int fh = gh - n_near;
        const int py = y + pt_f, px = x + pl_f;
        const int wy = py >> 5, ly = py & 31;
        const int wx = px >> 5, lx = px & 31;
        const int64_t wid = (static_cast<int64_t>(b) * nh_f + wy) * nw_f + wx;
        const int64_t off = ((wid * n_far + fh) * 1024 + ((ly << 5) | lx)) * 32 + sub;
        ov = *reinterpret_cast<const Vec8<T>*>(o_far + off);
    }
    const Vec8<T> gv = ld_vec8_cs(gate + pix * (32 * nht) + c8 * 8);
    Vec8<T> out;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float sig = to_f32(from_f32<T>(sigmoid_f32(to_f32(gv.v[k]))));
        out.v[k] = from_f32<T>(to_f32(ov.v[k]) * sig);
    }
    st_vec8_cs(gated_out + pix * (32 * nht) + c8 * 8, out);
}

template <typename T>
__global__ void bifocal_unpack_gate_w32compact_fwd_kernel(
    const T* __restrict__ o_near,
    const T* __restrict__ o_c,
    const T* __restrict__ o_e,
    const T* __restrict__ o_i,
    const T* __restrict__ gate,
    T* __restrict__ gated_out,
    int B, int H, int W,
    int n_near, int n_far,
    int pt_n, int pl_n, int nh_n, int nw_n,
    int nh_f, int nw_f, int n_e, int n_i,
    int nht) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t pix = idx / (4 * nht);
    const int c8 = static_cast<int>(idx % (4 * nht));
    const int64_t total_pix = static_cast<int64_t>(B) * H * W;
    if (pix >= total_pix) return;

    const int x = static_cast<int>(pix % W);
    int64_t rem = pix / W;
    const int y = static_cast<int>(rem % H);
    const int b = static_cast<int>(rem / H);

    const int gh = c8 >> 2;
    const int sub = (c8 & 3) * 8;
    Vec8<T> ov;
    if (gh < n_near) {
        const int py = y + pt_n, px = x + pl_n;
        const int wy = py >> 3, ly = py & 7;
        const int wx = px >> 3, lx = px & 7;
        const int64_t wid = (static_cast<int64_t>(b) * nh_n + wy) * nw_n + wx;
        const int64_t off = ((wid * n_near + gh) * 64 + ((ly << 3) | lx)) * 32 + sub;
        ov = *reinterpret_cast<const Vec8<T>*>(o_near + off);
    } else {
        const int fh = gh - n_near;
        const int py = y + 16, px = x + 16;
        const int wy = py >> 5, ly = py & 31;
        const int wx = px >> 5, lx = px & 31;
        int bucket, win_u, vy0, vx0, vw;
        compact_inverse_map(wy, wx, nh_f, nw_f, bucket, win_u, vy0, vx0, vw);
        const int qi = (ly - vy0) * vw + (lx - vx0);
        const T* src = (bucket == 0) ? o_c : ((bucket == 1) ? o_e : o_i);
        const int n_u = (bucket == 0) ? 4 : ((bucket == 1) ? n_e : n_i);
        const int q_len = (bucket == 0) ? 256 : ((bucket == 1) ? 512 : 1024);
        const int64_t wid = static_cast<int64_t>(b) * n_u + win_u;
        const int64_t off = ((wid * n_far + fh) * q_len + qi) * 32 + sub;
        ov = *reinterpret_cast<const Vec8<T>*>(src + off);
    }
    const Vec8<T> gv = ld_vec8_cs(gate + pix * (32 * nht) + c8 * 8);
    Vec8<T> out;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float sig = to_f32(from_f32<T>(sigmoid_f32(to_f32(gv.v[k]))));
        out.v[k] = from_f32<T>(to_f32(ov.v[k]) * sig);
    }
    st_vec8_cs(gated_out + pix * (32 * nht) + c8 * 8, out);
}

// Backward: compute dgate + (for compact) do_c/do_e/do_i, plus padded do_window writer (zero memset!)
template <typename T>
__global__ void unpack_gate_bwd_dgate_std_kernel(
    const T* __restrict__ dgated,
    const T* __restrict__ o_near,
    const T* __restrict__ o_far,
    const T* __restrict__ gate,
    T* __restrict__ dgate,
    T* __restrict__ do_near,    // written directly ONLY if near has no pad; else null
    T* __restrict__ do_far,     // written directly ONLY if far has no pad; else null
    int B, int H, int W,
    int n_near, int n_far,
    int pt_n, int pl_n, int nh_n, int nw_n,
    int pt_f, int pl_f, int nh_f, int nw_f,
    int nht) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t pix = idx / (4 * nht);
    const int c8 = static_cast<int>(idx % (4 * nht));
    const int64_t total_pix = static_cast<int64_t>(B) * H * W;
    if (pix >= total_pix) return;

    const int x = static_cast<int>(pix % W);
    int64_t rem = pix / W;
    const int y = static_cast<int>(rem % H);
    const int b = static_cast<int>(rem / H);

    const int gh = c8 >> 2;
    const int sub = (c8 & 3) * 8;
    int64_t off;
    Vec8<T> ov;
    if (gh < n_near) {
        const int py = y + pt_n, px = x + pl_n;
        const int wy = py >> 3, ly = py & 7;
        const int wx = px >> 3, lx = px & 7;
        const int64_t wid = (static_cast<int64_t>(b) * nh_n + wy) * nw_n + wx;
        off = ((wid * n_near + gh) * 64 + ((ly << 3) | lx)) * 32 + sub;
        ov = *reinterpret_cast<const Vec8<T>*>(o_near + off);
    } else {
        const int fh = gh - n_near;
        const int py = y + pt_f, px = x + pl_f;
        const int wy = py >> 5, ly = py & 31;
        const int wx = px >> 5, lx = px & 31;
        const int64_t wid = (static_cast<int64_t>(b) * nh_f + wy) * nw_f + wx;
        off = ((wid * n_far + fh) * 1024 + ((ly << 5) | lx)) * 32 + sub;
        ov = *reinterpret_cast<const Vec8<T>*>(o_far + off);
    }

    const Vec8<T> gv = ld_vec8_cs(gate + pix * (32 * nht) + c8 * 8);
    const Vec8<T> dqv = ld_vec8_cs(dgated + pix * (32 * nht) + c8 * 8);
    Vec8<T> dg_out, do_out;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float sig = to_f32(from_f32<T>(sigmoid_f32(to_f32(gv.v[k]))));
        float dqf = to_f32(dqv.v[k]);
        do_out.v[k] = from_f32<T>(dqf * sig);
        float dsig = to_f32(from_f32<T>(dqf * to_f32(ov.v[k])));
        dg_out.v[k] = from_f32<T>(dsig * sig * (1.0f - sig));
    }
    st_vec8_cs(dgate + pix * (32 * nht) + c8 * 8, dg_out);
    if (gh < n_near && do_near != nullptr) {
        st_vec8_cs(do_near + off, do_out);
    } else if (gh >= n_near && do_far != nullptr) {
        st_vec8_cs(do_far + off, do_out);
    }
}

template <typename T>
__global__ void unpack_gate_bwd_padded_do_kernel(
    const T* __restrict__ dgated,
    const T* __restrict__ gate,
    T* __restrict__ do_win,     // [B*nh*nw, n_h, L, 32]
    int B, int H, int W,
    int ws, int pt, int pl, int nh, int nw,
    int head_start, int n_h,
    int nht) {
    const int L = ws * ws;
    const int64_t total_toks = static_cast<int64_t>(B) * nh * nw * n_h * L;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t tok = idx >> 2;
    const int sub_c8 = static_cast<int>(idx & 3);
    if (tok >= total_toks) return;

    const int pos = static_cast<int>(tok % L);
    int64_t rem = tok / L;
    const int lh = static_cast<int>(rem % n_h);
    rem /= n_h;
    const int wx = static_cast<int>(rem % nw);
    rem /= nw;
    const int wy = static_cast<int>(rem % nh);
    const int b = static_cast<int>(rem / nh);

    const int py = wy * ws + (pos / ws);
    const int px = wx * ws + (pos % ws);
    const int y = py - pt;
    const int x = px - pl;

    Vec8<T> out;
    if (y >= 0 && y < H && x >= 0 && x < W) {
        const int gh = head_start + lh;
        const int64_t off = ((static_cast<int64_t>(b) * H + y) * W + x) * (32 * nht) + gh * 32 + sub_c8 * 8;
        const Vec8<T> dqv = *reinterpret_cast<const Vec8<T>*>(dgated + off);
        const Vec8<T> gv = *reinterpret_cast<const Vec8<T>*>(gate + off);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float sig = to_f32(from_f32<T>(sigmoid_f32(to_f32(gv.v[k]))));
            out.v[k] = from_f32<T>(to_f32(dqv.v[k]) * sig);
        }
    } else {
        const T z = from_f32<T>(0.0f);
        #pragma unroll
        for (int k = 0; k < 8; ++k) out.v[k] = z;
    }
    *reinterpret_cast<Vec8<T>*>(do_win + tok * 32 + sub_c8 * 8) = out;
}

template <typename T>
__global__ void unpack_gate_bwd_w32compact_kernel(
    const T* __restrict__ dgated,
    const T* __restrict__ o_near,
    const T* __restrict__ o_c,
    const T* __restrict__ o_e,
    const T* __restrict__ o_i,
    const T* __restrict__ gate,
    T* __restrict__ dgate,
    T* __restrict__ do_near,    // non-null if near unpadded
    T* __restrict__ do_c,
    T* __restrict__ do_e,
    T* __restrict__ do_i,
    int B, int H, int W,
    int n_near, int n_far,
    int pt_n, int pl_n, int nh_n, int nw_n,
    int nh_f, int nw_f, int n_e, int n_i,
    int nht) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t pix = idx / (4 * nht);
    const int c8 = static_cast<int>(idx % (4 * nht));
    const int64_t total_pix = static_cast<int64_t>(B) * H * W;
    if (pix >= total_pix) return;

    const int x = static_cast<int>(pix % W);
    int64_t rem = pix / W;
    const int y = static_cast<int>(rem % H);
    const int b = static_cast<int>(rem / H);

    const int gh = c8 >> 2;
    const int sub = (c8 & 3) * 8;
    const Vec8<T> gv = ld_vec8_cs(gate + pix * (32 * nht) + c8 * 8);
    const Vec8<T> dqv = ld_vec8_cs(dgated + pix * (32 * nht) + c8 * 8);

    if (gh < n_near) {
        const int py = y + pt_n, px = x + pl_n;
        const int wy = py >> 3, ly = py & 7;
        const int wx = px >> 3, lx = px & 7;
        const int64_t wid = (static_cast<int64_t>(b) * nh_n + wy) * nw_n + wx;
        const int64_t off = ((wid * n_near + gh) * 64 + ((ly << 3) | lx)) * 32 + sub;
        const Vec8<T> ov = ld_vec8_cs(o_near + off);
        Vec8<T> dg_out, do_out;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float sig = to_f32(from_f32<T>(sigmoid_f32(to_f32(gv.v[k]))));
            float dqf = to_f32(dqv.v[k]);
            do_out.v[k] = from_f32<T>(dqf * sig);
            float dsig = to_f32(from_f32<T>(dqf * to_f32(ov.v[k])));
            dg_out.v[k] = from_f32<T>(dsig * sig * (1.0f - sig));
        }
        st_vec8_cs(dgate + pix * (32 * nht) + c8 * 8, dg_out);
        if (do_near != nullptr) {
            st_vec8_cs(do_near + off, do_out);
        }
    } else {
        const int fh = gh - n_near;
        const int py = y + 16, px = x + 16;
        const int wy = py >> 5, ly = py & 31;
        const int wx = px >> 5, lx = px & 31;
        int bucket, win_u, vy0, vx0, vw;
        compact_inverse_map(wy, wx, nh_f, nw_f, bucket, win_u, vy0, vx0, vw);
        const int qi = (ly - vy0) * vw + (lx - vx0);
        const T* o_src = (bucket == 0) ? o_c : ((bucket == 1) ? o_e : o_i);
        T* do_dst = (bucket == 0) ? do_c : ((bucket == 1) ? do_e : do_i);
        const int n_u = (bucket == 0) ? 4 : ((bucket == 1) ? n_e : n_i);
        const int q_len = (bucket == 0) ? 256 : ((bucket == 1) ? 512 : 1024);
        const int64_t wid = static_cast<int64_t>(b) * n_u + win_u;
        const int64_t off = ((wid * n_far + fh) * q_len + qi) * 32 + sub;
        const Vec8<T> ov = ld_vec8_cs(o_src + off);
        Vec8<T> dg_out, do_out;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float sig = to_f32(from_f32<T>(sigmoid_f32(to_f32(gv.v[k]))));
            float dqf = to_f32(dqv.v[k]);
            do_out.v[k] = from_f32<T>(dqf * sig);
            float dsig = to_f32(from_f32<T>(dqf * to_f32(ov.v[k])));
            dg_out.v[k] = from_f32<T>(dsig * sig * (1.0f - sig));
        }
        st_vec8_cs(dgate + pix * (32 * nht) + c8 * 8, dg_out);
        st_vec8_cs(do_dst + off, do_out);
    }
}

// ===========================================================================
// 5. Flash-IET Fused Gather + Fourier Rotation Pack & Unpack+Gate (0-Atomic Bwd)
// ===========================================================================
template <typename T, int NHT>
__global__ void iet_pack_q_fwd_kernel(
    const T* __restrict__ qkvg,       // [B, H, W, 448]
    const float* __restrict__ pq_loc, // [nf, 256, 8]
    T* __restrict__ q_iet,            // [B*nf*nt, 1, 256, 32]
    int B, int H, int W,
    int pb, int pr, int th, int tw,
    int head_start, int nf) {
    const int nt = th * tw;
    const int64_t total_toks = static_cast<int64_t>(B) * nf * nt * 256;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t tok = idx >> 2;
    const int c8 = static_cast<int>(idx & 3);
    if (tok >= total_toks) return;

    const int pos = static_cast<int>(tok & 255);
    int64_t rem = tok >> 8;
    const int tq = static_cast<int>(rem % nt);
    rem /= nt;
    const int fh = static_cast<int>(rem % nf);
    const int b = static_cast<int>(rem / nf);

    const int64_t out_off = tok * 32 + c8 * 8;
    if (c8 < 3) {
        const int ty = tq / tw, tx = tq % tw;
        const int py = ty * 16 + (pos >> 4);
        const int px = tx * 16 + (pos & 15);
        const int y = mirror_idx(py, H, 0, pb);
        const int x = mirror_idx(px, W, 0, pr);
        const int gh = head_start + fh;
        const int64_t pix_off = ((static_cast<int64_t>(b) * H + y) * W + x) * (112 * NHT);
        *reinterpret_cast<Vec8<T>*>(q_iet + out_off) =
            *reinterpret_cast<const Vec8<T>*>(qkvg + pix_off + gh * 24 + c8 * 8);
    } else {
        const float* p = pq_loc + (static_cast<int64_t>(fh) * 256 + pos) * 8;
        Vec8<T> qv;
        #pragma unroll
        for (int i = 0; i < 8; ++i) qv.v[i] = from_f32<T>(p[i]);
        *reinterpret_cast<Vec8<T>*>(q_iet + out_off) = qv;
    }
}

template <typename T, int NHT>
__global__ void iet_pack_kv_rot_fwd_kernel(
    const T* __restrict__ qkvg,       // [B, H, W, 448]
    const int64_t* __restrict__ tile_ids, // [B, nf, nt, 4]
    const float* __restrict__ pk_loc, // [nf, 256, 8]
    const float* __restrict__ cy,     // [nf, 2*th-1, 4]
    const float* __restrict__ sy,
    const float* __restrict__ cx,     // [nf, 2*tw-1, 4]
    const float* __restrict__ sx,
    T* __restrict__ k_iet,            // [B*nf*nt, 1, 1024, 32]
    T* __restrict__ v_iet,            // [B*nf*nt, 1, 1024, 32]
    int B, int H, int W,
    int pb, int pr, int th, int tw,
    int head_start, int nf) {
    const int nt = th * tw;
    const int64_t total_toks = static_cast<int64_t>(B) * nf * nt * 1024;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t tok = idx >> 2;
    const int c8 = static_cast<int>(idx & 3);
    if (tok >= total_toks) return;

    const int pos = static_cast<int>(tok & 255);
    const int slot = static_cast<int>((tok >> 8) & 3);
    int64_t rem = tok >> 10;
    const int tq = static_cast<int>(rem % nt);
    rem /= nt;
    const int fh = static_cast<int>(rem % nf);
    const int b = static_cast<int>(rem / nf);

    const int tk = static_cast<int>(tile_ids[((static_cast<int64_t>(b) * nf + fh) * nt + tq) * 4 + slot]);
    const int ky_t = tk / tw, kx_t = tk % tw;
    const int py = ky_t * 16 + (pos >> 4);
    const int px = kx_t * 16 + (pos & 15);
    const int y = mirror_idx(py, H, 0, pb);
    const int x = mirror_idx(px, W, 0, pr);
    const int gh = head_start + fh;
    const int64_t pix_off = ((static_cast<int64_t>(b) * H + y) * W + x) * (112 * NHT);
    const int64_t out_off = tok * 32 + c8 * 8;

    *reinterpret_cast<Vec8<T>*>(v_iet + out_off) =
        *reinterpret_cast<const Vec8<T>*>(qkvg + pix_off + 48 * NHT + gh * 32 + c8 * 8);

    if (c8 < 3) {
        *reinterpret_cast<Vec8<T>*>(k_iet + out_off) =
            *reinterpret_cast<const Vec8<T>*>(qkvg + pix_off + 24 * NHT + gh * 24 + c8 * 8);
    } else {
        const int qy_t = tq / tw, qx_t = tq % tw;
        const int dy = (ky_t - qy_t) + (th - 1);
        const int dx = (kx_t - qx_t) + (tw - 1);
        const int ny_tbl = 2 * th - 1;
        const int nx_tbl = 2 * tw - 1;
        const float* cy_p = cy + (fh * ny_tbl + dy) * 4;
        const float* sy_p = sy + (fh * ny_tbl + dy) * 4;
        const float* cx_p = cx + (fh * nx_tbl + dx) * 4;
        const float* sx_p = sx + (fh * nx_tbl + dx) * 4;
        const float* pkl = pk_loc + (fh * 256 + pos) * 8;
        Vec8<T> kv;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            float rc = cy_p[c] * cx_p[c] - sy_p[c] * sx_p[c];
            float rs = sy_p[c] * cx_p[c] + cy_p[c] * sx_p[c];
            float cl = pkl[c], sl = pkl[4 + c];
            kv.v[c] = from_f32<T>(cl * rc - sl * rs);
            kv.v[4 + c] = from_f32<T>(sl * rc + cl * rs);
        }
        *reinterpret_cast<Vec8<T>*>(k_iet + out_off) = kv;
    }
}

__global__ void iet_build_inv_mask_kernel(
    const int64_t* __restrict__ tile_ids,  // [B, nf, nt, 4]
    uint64_t* __restrict__ inv_mask,       // [B, nf, nt]
    int B, int nf, int nt) {
    // 1 warp per (b, fh, tk); valid for nt <= 16 (4*nt <= 64 bits).
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t gid = static_cast<int64_t>(blockIdx.x) * 4 + warp;
    const int64_t total = static_cast<int64_t>(B) * nf * nt;
    if (gid >= total) return;

    const int tk = static_cast<int>(gid % nt);
    const int64_t bh = gid / nt;
    const int n4 = nt * 4;
    const int64_t* ids_bh = tile_ids + bh * n4;

    const bool hit_lo = (lane < n4) && (__ldg(ids_bh + lane) == tk);
    const bool hit_hi = (lane + 32 < n4) && (__ldg(ids_bh + lane + 32) == tk);
    const unsigned lo = __ballot_sync(0xffffffffu, hit_lo);
    const unsigned hi = __ballot_sync(0xffffffffu, hit_hi);
    if (lane == 0) {
        inv_mask[gid] = (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
    }
}

template <typename T, int NHT>
__global__ void iet_bwd_near_q_gate_kernel(
    const T* __restrict__ dq_n, const T* __restrict__ dk_n, const T* __restrict__ dv_n,
    const T* __restrict__ dq_iet,
    const T* __restrict__ dgate,
    T* __restrict__ dqkvg,
    int B, int H, int W,
    int n_near, int n_far,
    int pt_n, int pb_n, int pl_n, int pr_n, int nh_n, int nw_n,
    int th, int tw) {
    // v4 warp-coherent fast path for unpadded IET (pb_i == 0, pr_i == 0):
    // handles ONLY near Q/K/V, far Q, and gate (dense n_slots = 14 * NHT - 7*n_far per pixel).
    const int n_slots = 14 * NHT - 7 * n_far;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t pix = idx / n_slots;
    const int slot = static_cast<int>(idx - pix * n_slots);
    const int64_t total_pix = static_cast<int64_t>(B) * H * W;
    if (pix >= total_pix) return;

    const int x = static_cast<int>(pix % W);
    const int64_t rem = pix / W;
    const int y = static_cast<int>(rem % H);
    const int b = static_cast<int>(rem / H);

    const int gate_start = 3 * NHT + 7 * n_near;
    if (slot >= gate_start) {
        const int c8 = slot - gate_start;
        *reinterpret_cast<Vec8<T>*>(dqkvg + pix * (112 * NHT) + (10 * NHT + c8) * 8) =
            *reinterpret_cast<const Vec8<T>*>(dgate + pix * (32 * NHT) + c8 * 8);
        return;
    }

    int kind, gh, sub_c8, blk;
    if (slot < 3 * NHT) {
        blk = slot;
        kind = 0; gh = slot / 3; sub_c8 = slot % 3;
    } else if (slot < 3 * NHT + 3 * n_near) {
        blk = slot;
        kind = 1; gh = (slot - 3 * NHT) / 3; sub_c8 = (slot - 3 * NHT) % 3;
    } else {
        const int vs = slot - (3 * NHT + 3 * n_near);
        blk = 6 * NHT + vs;
        kind = 2; gh = vs >> 2; sub_c8 = vs & 3;
    }

    if (gh < n_near) {
        const T* src = (kind == 0) ? dq_n : ((kind == 1) ? dk_n : dv_n);
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (H > pt_n && H > pb_n && W > pl_n && W > pr_n) {
            const MirrorImgs my = mirror_inverse_fast(y, H, pt_n, pb_n);
            const MirrorImgs mx = mirror_inverse_fast(x, W, pl_n, pr_n);
            for (int iy = 0; iy < my.cnt; ++iy) {
                const int py = my.get(iy);
                const int wy = py >> 3, ly = py & 7;
                for (int ix = 0; ix < mx.cnt; ++ix) {
                    const int px = mx.get(ix);
                    const int wx = px >> 3, lx = px & 7;
                    const int64_t wid = (static_cast<int64_t>(b) * nh_n + wy) * nw_n + wx;
                    const int64_t off = ((wid * n_near + gh) * 64 + ((ly << 3) | lx)) * 32 + sub_c8 * 8;
                    const Vec8<T> v = *reinterpret_cast<const Vec8<T>*>(src + off);
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) acc[k] += to_f32(v.v[k]);
                }
            }
        } else {
            const int hp = H + pt_n + pb_n, wp = W + pl_n + pr_n;
            for (int py = 0; py < hp; ++py) {
                if (mirror_idx(py, H, pt_n, pb_n) != y) continue;
                const int wy = py >> 3, ly = py & 7;
                for (int px = 0; px < wp; ++px) {
                    if (mirror_idx(px, W, pl_n, pr_n) != x) continue;
                    const int wx = px >> 3, lx = px & 7;
                    const int64_t wid = (static_cast<int64_t>(b) * nh_n + wy) * nw_n + wx;
                    const int64_t off = ((wid * n_near + gh) * 64 + ((ly << 3) | lx)) * 32 + sub_c8 * 8;
                    const Vec8<T> v = *reinterpret_cast<const Vec8<T>*>(src + off);
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) acc[k] += to_f32(v.v[k]);
                }
            }
        }
        Vec8<T> out;
        #pragma unroll
        for (int k = 0; k < 8; ++k) out.v[k] = from_f32<T>(acc[k]);
        *reinterpret_cast<Vec8<T>*>(dqkvg + pix * (112 * NHT) + blk * 8) = out;
        return;
    }

    // Far Q (unpadded: 1-to-1 copy!)
    const int fh = gh - n_near;
    const int nt = th * tw;
    const int ty = y >> 4, ly = y & 15;
    const int tx = x >> 4, lx = x & 15;
    const int tq = ty * tw + tx;
    const int pos = (ly << 4) | lx;
    const int64_t off = (((static_cast<int64_t>(b) * n_far + fh) * nt + tq) * 256 + pos) * 32 + sub_c8 * 8;
    *reinterpret_cast<Vec8<T>*>(dqkvg + pix * (112 * NHT) + blk * 8) =
        *reinterpret_cast<const Vec8<T>*>(dq_iet + off);
}

template <typename T, int NHT>
__global__ void iet_bwd_far_kv_coherent_kernel(
    const T* __restrict__ dk_iet,
    const T* __restrict__ dv_iet,
    const uint64_t* __restrict__ inv_mask,
    T* __restrict__ dqkvg,
    int B, int H, int W,
    int n_near, int n_far,
    int th, int tw) {
    // v4 warp-coherent far K/V gather (unpadded, nt <= 16):
    // 1 warp = 8 consecutive spatial tokens (pos_grp*8 .. +7) x 4 Vec8 channel chunks (32 channels).
    // All 32 lanes share identical (b, fh, tk) and broadcast the exact same inv_mask -> 0 warp divergence
    // and 100% coalesced 512B L1/L2 streams from dk_iet & dv_iet!
    const int warp_in_cta = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t wid = static_cast<int64_t>(blockIdx.x) * 8 + warp_in_cta;
    const int nt = th * tw;
    const int64_t total_warps = static_cast<int64_t>(B) * n_far * nt * 32;
    if (wid >= total_warps) return;

    const int pos_grp = static_cast<int>(wid & 31);
    const int64_t bht = wid >> 5;
    const int tk = static_cast<int>(bht % nt);
    const int64_t bh = bht / nt;
    const int fh = static_cast<int>(bh % n_far);
    const int b = static_cast<int>(bh / n_far);

    const int tok_in_grp = lane >> 2;  // 0..7
    const int c8 = lane & 3;           // 0..3
    const int pos = (pos_grp << 3) | tok_in_grp;
    const int ty = tk / tw, tx = tk - ty * tw;
    const int y = (ty << 4) | (pos >> 4);
    const int x = (tx << 4) | (pos & 15);
    const int64_t pix = (static_cast<int64_t>(b) * H + y) * W + x;
    const int64_t bh_base = bh * nt;

    uint64_t m = __ldg(inv_mask + bh_base + tk);
    float acc_k[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float acc_v[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    while (m) {
        const int bit = __ffsll(static_cast<long long>(m)) - 1;
        m &= (m - 1);
        const int tq = bit >> 2;
        const int slot = bit & 3;
        const int64_t off = ((bh_base + tq) * 1024 + slot * 256 + pos) * 32 + c8 * 8;
        if (c8 < 3) {
            const Vec8<T> kv = *reinterpret_cast<const Vec8<T>*>(dk_iet + off);
            #pragma unroll
            for (int k = 0; k < 8; ++k) acc_k[k] += to_f32(kv.v[k]);
        }
        const Vec8<T> vv = *reinterpret_cast<const Vec8<T>*>(dv_iet + off);
        #pragma unroll
        for (int k = 0; k < 8; ++k) acc_v[k] += to_f32(vv.v[k]);
    }

    const int gh = n_near + fh;
    if (c8 < 3) {
        Vec8<T> ok;
        #pragma unroll
        for (int k = 0; k < 8; ++k) ok.v[k] = from_f32<T>(acc_k[k]);
        *reinterpret_cast<Vec8<T>*>(dqkvg + pix * (112 * NHT) + (3 * NHT + gh * 3 + c8) * 8) = ok;
    }
    Vec8<T> ov;
    #pragma unroll
    for (int k = 0; k < 8; ++k) ov.v[k] = from_f32<T>(acc_v[k]);
    *reinterpret_cast<Vec8<T>*>(dqkvg + pix * (112 * NHT) + (6 * NHT + gh * 4 + c8) * 8) = ov;
}

// ===========================================================================
// 5. Fused IET Seed Tile Masses from BMM Scores (0 intermediate DRAM traffic!)
// ===========================================================================
template <typename T>
__device__ __forceinline__ void load_scores8(const T* ptr, float out[8]) {
    const Vec8<T> v = *reinterpret_cast<const Vec8<T>*>(ptr);
    #pragma unroll
    for (int i = 0; i < 8; ++i) out[i] = to_f32(v.v[i]);
}

template <>
__device__ __forceinline__ void load_scores8<float>(const float* ptr, float out[8]) {
    const float4 v0 = *reinterpret_cast<const float4*>(ptr);
    const float4 v1 = *reinterpret_cast<const float4*>(ptr + 4);
    out[0] = v0.x; out[1] = v0.y; out[2] = v0.z; out[3] = v0.w;
    out[4] = v1.x; out[5] = v1.y; out[6] = v1.z; out[7] = v1.w;
}

template <typename T>
__global__ void iet_scores_to_masses_kernel(
    const T* __restrict__ scores,  // [M, 256, 4, 256] contiguous
    float* __restrict__ masses,    // [M, 4] FP32
    int M) {
    // 1 CTA per tile m; 256 threads = 8 warps = 2 query rows x 4 slots.
    const int m = blockIdx.x;
    if (m >= M) return;
    const int warp = threadIdx.x >> 5;   // 0..7
    const int lane = threadIdx.x & 31;   // 0..31
    const int ql = warp >> 2;            // 0..1
    const int slot = warp & 3;           // 0..3

    __shared__ float sm_lse[2][4];
    __shared__ float sm_acc[2][4];

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int64_t m_base = static_cast<int64_t>(m) * (256 * 4 * 256);

    for (int q = ql; q < 256; q += 2) {
        const int64_t off = m_base + (static_cast<int64_t>(q) * 4 + slot) * 256 + lane * 8;
        float v[8];
        load_scores8<T>(scores + off, v);

        float lmax = fmaxf(fmaxf(fmaxf(v[0], v[1]), fmaxf(v[2], v[3])),
                           fmaxf(fmaxf(v[4], v[5]), fmaxf(v[6], v[7])));
        const float mx = warp_max(lmax);
        float lsum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            lsum += expf(v[i] - mx);
        }
        const float tot = warp_sum(lsum);
        if (lane == 0) {
            sm_lse[ql][slot] = mx + logf(tot);
        }
        __syncthreads();
        if (lane == 0 && slot == 0) {
            const float l0 = sm_lse[ql][0];
            const float l1 = sm_lse[ql][1];
            const float l2 = sm_lse[ql][2];
            const float l3 = sm_lse[ql][3];
            const float m4 = fmaxf(fmaxf(l0, l1), fmaxf(l2, l3));
            const float e0 = expf(l0 - m4);
            const float e1 = expf(l1 - m4);
            const float e2 = expf(l2 - m4);
            const float e3 = expf(l3 - m4);
            const float inv = 1.0f / (e0 + e1 + e2 + e3);
            acc[0] += e0 * inv;
            acc[1] += e1 * inv;
            acc[2] += e2 * inv;
            acc[3] += e3 * inv;
        }
        __syncthreads();
    }

    if (lane == 0 && slot == 0) {
        #pragma unroll
        for (int s = 0; s < 4; ++s) sm_acc[ql][s] = acc[s];
    }
    __syncthreads();
    if (threadIdx.x < 4) {
        const int s = threadIdx.x;
        masses[m * 4 + s] = (sm_acc[0][s] + sm_acc[1][s]) * (1.0f / 256.0f);
    }
}

// ===========================================================================
// 5b. Fused Tensor Core Q @ K^T -> IET Seed Tile Masses (ZERO 134MB score DRAM!)
// ===========================================================================
template <typename T>
__device__ __forceinline__ void mma_m16n8k16_f32(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1);

template <>
__device__ __forceinline__ void mma_m16n8k16_f32<__nv_bfloat16>(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

template <>
__device__ __forceinline__ void mma_m16n8k16_f32<__half>(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

template <typename T>
__global__ void iet_qk_to_masses_kernel(
    const T* __restrict__ q_iet,  // [M, 256, 32]
    const T* __restrict__ k_iet,  // [M, 1024, 32]
    float* __restrict__ masses,   // [M, 4] FP32
    int M,
    float scale) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;       // 0..255 (8 warps)
    const int warp = tid >> 5;         // 0..7
    const int lane = tid & 31;         // 0..31

    __shared__ __align__(16) T sm_k[64][40];  // 5,120 B (16B aligned rows)
    __shared__ float sm_out[8][4];

    const T* q_m = q_iet + static_cast<int64_t>(m) * (256 * 32);
    const T* k_m = k_iet + static_cast<int64_t>(m) * (1024 * 32);

    const int load_kr = tid >> 2;      // 0..63
    const int load_c8 = tid & 3;       // 0..3

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int gid = lane >> 2;         // 0..7
    const int t4 = lane & 3;           // 0..3
    // Each warp owns 32 query rows: 2 passes x 16 rows (r0..r3 per lane)
    const int r_base = warp * 32;
    const T* qp0 = q_m + (r_base + gid) * 32;
    const T* qp1 = q_m + (r_base + gid + 8) * 32;
    const T* qp2 = q_m + (r_base + 16 + gid) * 32;
    const T* qp3 = q_m + (r_base + 16 + gid + 8) * 32;

    const uint32_t a0_lo = *reinterpret_cast<const uint32_t*>(qp0 + t4 * 2);
    const uint32_t a1_lo = *reinterpret_cast<const uint32_t*>(qp1 + t4 * 2);
    const uint32_t a2_lo = *reinterpret_cast<const uint32_t*>(qp0 + 8 + t4 * 2);
    const uint32_t a3_lo = *reinterpret_cast<const uint32_t*>(qp1 + 8 + t4 * 2);
    const uint32_t a0_hi = *reinterpret_cast<const uint32_t*>(qp0 + 16 + t4 * 2);
    const uint32_t a1_hi = *reinterpret_cast<const uint32_t*>(qp1 + 16 + t4 * 2);
    const uint32_t a2_hi = *reinterpret_cast<const uint32_t*>(qp0 + 24 + t4 * 2);
    const uint32_t a3_hi = *reinterpret_cast<const uint32_t*>(qp1 + 24 + t4 * 2);

    const uint32_t b0_lo_q = *reinterpret_cast<const uint32_t*>(qp2 + t4 * 2);
    const uint32_t b1_lo_q = *reinterpret_cast<const uint32_t*>(qp3 + t4 * 2);
    const uint32_t b2_lo_q = *reinterpret_cast<const uint32_t*>(qp2 + 8 + t4 * 2);
    const uint32_t b3_lo_q = *reinterpret_cast<const uint32_t*>(qp3 + 8 + t4 * 2);
    const uint32_t b0_hi_q = *reinterpret_cast<const uint32_t*>(qp2 + 16 + t4 * 2);
    const uint32_t b1_hi_q = *reinterpret_cast<const uint32_t*>(qp3 + 16 + t4 * 2);
    const uint32_t b2_hi_q = *reinterpret_cast<const uint32_t*>(qp2 + 24 + t4 * 2);
    const uint32_t b3_hi_q = *reinterpret_cast<const uint32_t*>(qp3 + 24 + t4 * 2);

    float lse[4][4];
    #pragma unroll
    for (int slot = 0; slot < 4; ++slot) {
        float m0 = -1e30f, s0 = 0.0f;
        float m1 = -1e30f, s1 = 0.0f;
        float m2 = -1e30f, s2 = 0.0f;
        float m3 = -1e30f, s3 = 0.0f;

        for (int ch = 0; ch < 4; ++ch) {
            const int k_off = (slot * 256 + ch * 64 + load_kr) * 32 + load_c8 * 8;
            *reinterpret_cast<Vec8<T>*>(&sm_k[load_kr][load_c8 * 8]) = ld_vec8_cs(k_m + k_off);
            __syncthreads();

            #pragma unroll
            for (int kb = 0; kb < 8; ++kb) {
                const T* kp = &sm_k[kb * 8 + gid][0];
                const uint32_t kb0_lo = *reinterpret_cast<const uint32_t*>(kp + t4 * 2);
                const uint32_t kb1_lo = *reinterpret_cast<const uint32_t*>(kp + 8 + t4 * 2);
                const uint32_t kb0_hi = *reinterpret_cast<const uint32_t*>(kp + 16 + t4 * 2);
                const uint32_t kb1_hi = *reinterpret_cast<const uint32_t*>(kp + 24 + t4 * 2);

                // Pass 0: rows r0, r1
                float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
                mma_m16n8k16_f32<T>(c0, c1, c2, c3, a0_lo, a1_lo, a2_lo, a3_lo, kb0_lo, kb1_lo);
                mma_m16n8k16_f32<T>(c0, c1, c2, c3, a0_hi, a1_hi, a2_hi, a3_hi, kb0_hi, kb1_hi);
                c0 *= scale; c1 *= scale; c2 *= scale; c3 *= scale;

                float bm0 = fmaxf(c0, c1);
                bm0 = fmaxf(bm0, __shfl_xor_sync(0xffffffffu, bm0, 1));
                bm0 = fmaxf(bm0, __shfl_xor_sync(0xffffffffu, bm0, 2));
                float nm0 = fmaxf(m0, bm0);
                float eo0 = (m0 > -1e20f) ? expf(m0 - nm0) : 0.0f;
                float p0 = expf(c0 - nm0) + expf(c1 - nm0);
                p0 += __shfl_xor_sync(0xffffffffu, p0, 1);
                p0 += __shfl_xor_sync(0xffffffffu, p0, 2);
                s0 = s0 * eo0 + p0; m0 = nm0;

                float bm1 = fmaxf(c2, c3);
                bm1 = fmaxf(bm1, __shfl_xor_sync(0xffffffffu, bm1, 1));
                bm1 = fmaxf(bm1, __shfl_xor_sync(0xffffffffu, bm1, 2));
                float nm1 = fmaxf(m1, bm1);
                float eo1 = (m1 > -1e20f) ? expf(m1 - nm1) : 0.0f;
                float p1 = expf(c2 - nm1) + expf(c3 - nm1);
                p1 += __shfl_xor_sync(0xffffffffu, p1, 1);
                p1 += __shfl_xor_sync(0xffffffffu, p1, 2);
                s1 = s1 * eo1 + p1; m1 = nm1;

                // Pass 1: rows r2, r3
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                mma_m16n8k16_f32<T>(d0, d1, d2, d3, b0_lo_q, b1_lo_q, b2_lo_q, b3_lo_q, kb0_lo, kb1_lo);
                mma_m16n8k16_f32<T>(d0, d1, d2, d3, b0_hi_q, b1_hi_q, b2_hi_q, b3_hi_q, kb0_hi, kb1_hi);
                d0 *= scale; d1 *= scale; d2 *= scale; d3 *= scale;

                float bm2 = fmaxf(d0, d1);
                bm2 = fmaxf(bm2, __shfl_xor_sync(0xffffffffu, bm2, 1));
                bm2 = fmaxf(bm2, __shfl_xor_sync(0xffffffffu, bm2, 2));
                float nm2 = fmaxf(m2, bm2);
                float eo2 = (m2 > -1e20f) ? expf(m2 - nm2) : 0.0f;
                float p2 = expf(d0 - nm2) + expf(d1 - nm2);
                p2 += __shfl_xor_sync(0xffffffffu, p2, 1);
                p2 += __shfl_xor_sync(0xffffffffu, p2, 2);
                s2 = s2 * eo2 + p2; m2 = nm2;

                float bm3 = fmaxf(d2, d3);
                bm3 = fmaxf(bm3, __shfl_xor_sync(0xffffffffu, bm3, 1));
                bm3 = fmaxf(bm3, __shfl_xor_sync(0xffffffffu, bm3, 2));
                float nm3 = fmaxf(m3, bm3);
                float eo3 = (m3 > -1e20f) ? expf(m3 - nm3) : 0.0f;
                float p3 = expf(d2 - nm3) + expf(d3 - nm3);
                p3 += __shfl_xor_sync(0xffffffffu, p3, 1);
                p3 += __shfl_xor_sync(0xffffffffu, p3, 2);
                s3 = s3 * eo3 + p3; m3 = nm3;
            }
            __syncthreads();
        }
        lse[0][slot] = m0 + logf(s0);
        lse[1][slot] = m1 + logf(s1);
        lse[2][slot] = m2 + logf(s2);
        lse[3][slot] = m3 + logf(s3);
    }

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (t4 == 0) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float l0 = lse[r][0], l1 = lse[r][1], l2 = lse[r][2], l3 = lse[r][3];
            const float m4 = fmaxf(fmaxf(l0, l1), fmaxf(l2, l3));
            const float e0 = expf(l0 - m4), e1 = expf(l1 - m4), e2 = expf(l2 - m4), e3 = expf(l3 - m4);
            const float inv = 1.0f / (e0 + e1 + e2 + e3);
            acc[0] += e0 * inv; acc[1] += e1 * inv; acc[2] += e2 * inv; acc[3] += e3 * inv;
        }
    }
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        float ws = warp_sum(acc[s]);
        if (lane == 0) sm_out[warp][s] = ws;
    }
    __syncthreads();
    if (tid < 4) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += sm_out[w][tid];
        masses[m * 4 + tid] = tot * (1.0f / 256.0f);
    }
#else
    // Portable SM75 fallback: 1 warp = 32 query rows, 32 lanes compute 2 keys each per 64-key chunk
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int r = warp * 32; r < warp * 32 + 32; ++r) {
        const T* qp = q_m + r * 32;
        float lse_s[4];
        for (int slot = 0; slot < 4; ++slot) {
            float ms = -1e30f, ss = 0.0f;
            for (int ch = 0; ch < 4; ++ch) {
                const int k_off = (slot * 256 + ch * 64 + load_kr) * 32 + load_c8 * 8;
                *reinterpret_cast<Vec8<T>*>(&sm_k[load_kr][load_c8 * 8]) =
                    *reinterpret_cast<const Vec8<T>*>(k_m + k_off);
                __syncthreads();
                float dot0 = 0.0f, dot1 = 0.0f;
                const T* kp0 = &sm_k[lane * 2][0];
                const T* kp1 = &sm_k[lane * 2 + 1][0];
                #pragma unroll
                for (int d = 0; d < 32; ++d) {
                    float qv = to_f32(qp[d]);
                    dot0 = fmaf(qv, to_f32(kp0[d]), dot0);
                    dot1 = fmaf(qv, to_f32(kp1[d]), dot1);
                }
                dot0 *= scale; dot1 *= scale;
                float bm = warp_max(fmaxf(dot0, dot1));
                float nm = fmaxf(ms, bm);
                float eo = (ms > -1e20f) ? expf(ms - nm) : 0.0f;
                float ps = warp_sum(expf(dot0 - nm) + expf(dot1 - nm));
                ss = ss * eo + ps; ms = nm;
                __syncthreads();
            }
            lse_s[slot] = ms + logf(ss);
        }
        if (lane == 0) {
            const float m4 = fmaxf(fmaxf(lse_s[0], lse_s[1]), fmaxf(lse_s[2], lse_s[3]));
            const float e0 = expf(lse_s[0] - m4), e1 = expf(lse_s[1] - m4);
            const float e2 = expf(lse_s[2] - m4), e3 = expf(lse_s[3] - m4);
            const float inv = 1.0f / (e0 + e1 + e2 + e3);
            acc[0] += e0 * inv; acc[1] += e1 * inv; acc[2] += e2 * inv; acc[3] += e3 * inv;
        }
    }
    if (lane == 0) {
        #pragma unroll
        for (int s = 0; s < 4; ++s) sm_out[warp][s] = acc[s];
    }
    __syncthreads();
    if (tid < 4) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += sm_out[w][tid];
        masses[m * 4 + tid] = tot * (1.0f / 256.0f);
    }
#endif
}

// ===========================================================================
// 6. Fused Stationary 2D Fourier Factors (Rect W8/W32 -> eliminates ~1,500 Eager ops!)
// ===========================================================================
__global__ void fourier_factors_rect_fwd_kernel(
    const float* __restrict__ coords,  // [L, 2]
    const float* __restrict__ freq,    // [H, 4, 2]
    const float* __restrict__ a_raw,   // [H, 4]
    const float* __restrict__ b_raw,   // [H, 4]
    float* __restrict__ pq,            // [H, L, 8]
    float* __restrict__ pk,            // [H, L, 8]
    int H, int L,
    float amp_gain, float sc, float amp_bound) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int tot = H * L;
    if (idx >= tot) return;
    const int h = idx / L;
    const int n = idx - h * L;
    const float cy = coords[n * 2 + 0];
    const float cx = coords[n * 2 + 1];
    const float inv_b = amp_gain / amp_bound;
    float* pq_out = pq + idx * 8;
    float* pk_out = pk + idx * 8;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int hc = h * 4 + c;
        const float a = amp_bound * tanhf(a_raw[hc] * inv_b);
        const float b = amp_bound * tanhf(b_raw[hc] * inv_b);
        const float ph = cy * freq[hc * 2 + 0] + cx * freq[hc * 2 + 1];
        float s, co;
        sincosf(ph, &s, &co);
        pq_out[c] = (a * co + b * s) * sc;
        pq_out[c + 4] = (a * s - b * co) * sc;
        pk_out[c] = co;
        pk_out[c + 4] = s;
    }
}

__global__ void fourier_factors_rect_bwd_kernel(
    const float* __restrict__ dpq,     // [H, L, 8]
    const float* __restrict__ dpk,     // [H, L, 8]
    const float* __restrict__ coords,  // [L, 2]
    const float* __restrict__ freq,    // [H, 4, 2]
    const float* __restrict__ a_raw,   // [H, 4]
    const float* __restrict__ b_raw,   // [H, 4]
    float* __restrict__ dfreq,         // [H, 4, 2]
    float* __restrict__ da_raw,        // [H, 4]
    float* __restrict__ db_raw,        // [H, 4]
    int L,
    float amp_gain, float sc, float amp_bound) {
    // 1 CTA per (h, c); 128 threads deterministically reduce across n = 0..L-1.
    const int hc = blockIdx.x;
    const int h = hc >> 2;
    const int c = hc & 3;
    const int tid = threadIdx.x;

    const float inv_b = amp_gain / amp_bound;
    const float ta = tanhf(a_raw[hc] * inv_b);
    const float tb = tanhf(b_raw[hc] * inv_b);
    const float a = amp_bound * ta;
    const float b = amp_bound * tb;
    const float f0 = freq[hc * 2 + 0];
    const float f1 = freq[hc * 2 + 1];

    float s_da = 0.0f, s_db = 0.0f, s_df0 = 0.0f, s_df1 = 0.0f;
    for (int n = tid; n < L; n += 128) {
        const float cy = coords[n * 2 + 0];
        const float cx = coords[n * 2 + 1];
        const float ph = cy * f0 + cx * f1;
        float s, co;
        sincosf(ph, &s, &co);
        const int off = (h * L + n) * 8;
        const float gq0 = dpq[off + c];
        const float gq1 = dpq[off + c + 4];
        const float gk0 = dpk[off + c];
        const float gk1 = dpk[off + c + 4];
        s_da += sc * (gq0 * co + gq1 * s);
        s_db += sc * (gq0 * s - gq1 * co);
        const float dc = sc * (gq0 * a - gq1 * b) + gk0;
        const float ds = sc * (gq0 * b + gq1 * a) + gk1;
        const float dph = -s * dc + co * ds;
        s_df0 += dph * cy;
        s_df1 += dph * cx;
    }

    // Deterministic 4-warp shared-memory reduction
    const int warp = tid >> 5;
    const int lane = tid & 31;
    s_da = warp_sum(s_da);
    s_db = warp_sum(s_db);
    s_df0 = warp_sum(s_df0);
    s_df1 = warp_sum(s_df1);
    __shared__ float sm[4][4];
    if (lane == 0) {
        sm[warp][0] = s_da;
        sm[warp][1] = s_db;
        sm[warp][2] = s_df0;
        sm[warp][3] = s_df1;
    }
    __syncthreads();
    if (tid == 0) {
        const float tot_da = sm[0][0] + sm[1][0] + sm[2][0] + sm[3][0];
        const float tot_db = sm[0][1] + sm[1][1] + sm[2][1] + sm[3][1];
        const float tot_f0 = sm[0][2] + sm[1][2] + sm[2][2] + sm[3][2];
        const float tot_f1 = sm[0][3] + sm[1][3] + sm[2][3] + sm[3][3];
        da_raw[hc] = tot_da * amp_gain * (1.0f - ta * ta);
        db_raw[hc] = tot_db * amp_gain * (1.0f - tb * tb);
        dfreq[hc * 2 + 0] = tot_f0;
        dfreq[hc * 2 + 1] = tot_f1;
    }
}

template <typename T, int NHT>
__global__ void iet_pack_rot_bwd_dqkvg_kernel(
    const T* __restrict__ dq_n, const T* __restrict__ dk_n, const T* __restrict__ dv_n,
    const T* __restrict__ dq_iet, const T* __restrict__ dk_iet, const T* __restrict__ dv_iet,
    const int64_t* __restrict__ tile_ids,
    const uint64_t* __restrict__ inv_mask,
    const T* __restrict__ dgate,
    T* __restrict__ dqkvg,
    int B, int H, int W,
    int n_near, int n_far,
    int pt_n, int pb_n, int pl_n, int pr_n, int nh_n, int nw_n,
    int pb_i, int pr_i, int th, int tw) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t pix = idx / (14 * NHT);
    const int blk = static_cast<int>(idx - pix * (14 * NHT));
    const int64_t total_pix = static_cast<int64_t>(B) * H * W;
    if (pix >= total_pix) return;

    const int x = static_cast<int>(pix % W);
    int64_t rem = pix / W;
    const int y = static_cast<int>(rem % H);
    const int b = static_cast<int>(rem / H);

    if (blk >= 10 * NHT) {
        const int c8 = blk - 10 * NHT;
        st_vec8_cs(dqkvg + pix * (112 * NHT) + blk * 8, ld_vec8_cs(dgate + pix * (32 * NHT) + c8 * 8));
        return;
    }

    int kind, gh, sub_c8;
    if (blk < 3 * NHT) {
        kind = 0; gh = blk / 3; sub_c8 = blk % 3;
    } else if (blk < 6 * NHT) {
        kind = 1; gh = (blk - 3 * NHT) / 3; sub_c8 = (blk - 3 * NHT) % 3;
    } else {
        kind = 2; gh = (blk - 6 * NHT) >> 2; sub_c8 = (blk - 6 * NHT) & 3;
    }

    if (gh < n_near) {
        const T* src = (kind == 0) ? dq_n : ((kind == 1) ? dk_n : dv_n);
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (H > pt_n && H > pb_n && W > pl_n && W > pr_n) {
            const MirrorImgs my = mirror_inverse_fast(y, H, pt_n, pb_n);
            const MirrorImgs mx = mirror_inverse_fast(x, W, pl_n, pr_n);
            for (int iy = 0; iy < my.cnt; ++iy) {
                const int py = my.get(iy);
                const int wy = py >> 3, ly = py & 7;
                for (int ix = 0; ix < mx.cnt; ++ix) {
                    const int px = mx.get(ix);
                    const int wx = px >> 3, lx = px & 7;
                    const int64_t wid = (static_cast<int64_t>(b) * nh_n + wy) * nw_n + wx;
                    const int64_t off = ((wid * n_near + gh) * 64 + ((ly << 3) | lx)) * 32 + sub_c8 * 8;
                    const Vec8<T> v = *reinterpret_cast<const Vec8<T>*>(src + off);
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) acc[k] += to_f32(v.v[k]);
                }
            }
        } else {
            const int hp = H + pt_n + pb_n, wp = W + pl_n + pr_n;
            for (int py = 0; py < hp; ++py) {
                if (mirror_idx(py, H, pt_n, pb_n) != y) continue;
                const int wy = py >> 3, ly = py & 7;
                for (int px = 0; px < wp; ++px) {
                    if (mirror_idx(px, W, pl_n, pr_n) != x) continue;
                    const int wx = px >> 3, lx = px & 7;
                    const int64_t wid = (static_cast<int64_t>(b) * nh_n + wy) * nw_n + wx;
                    const int64_t off = ((wid * n_near + gh) * 64 + ((ly << 3) | lx)) * 32 + sub_c8 * 8;
                    const Vec8<T> v = *reinterpret_cast<const Vec8<T>*>(src + off);
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) acc[k] += to_f32(v.v[k]);
                }
            }
        }
        Vec8<T> out;
        #pragma unroll
        for (int k = 0; k < 8; ++k) out.v[k] = from_f32<T>(acc[k]);
        *reinterpret_cast<Vec8<T>*>(dqkvg + pix * (112 * NHT) + blk * 8) = out;
        return;
    }

    const int fh = gh - n_near;
    const int nt = th * tw;
    const bool fast_i = (H > pb_i && W > pr_i);
    const MirrorImgs my_i = fast_i ? mirror_inverse_fast(y, H, 0, pb_i) : MirrorImgs{0, 0, 0, 0};
    const MirrorImgs mx_i = fast_i ? mirror_inverse_fast(x, W, 0, pr_i) : MirrorImgs{0, 0, 0, 0};

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (kind == 0) {
        if (fast_i) {
            for (int iy = 0; iy < my_i.cnt; ++iy) {
                const int py = my_i.get(iy);
                const int ty = py >> 4, ly = py & 15;
                for (int ix = 0; ix < mx_i.cnt; ++ix) {
                    const int px = mx_i.get(ix);
                    const int tx = px >> 4, lx = px & 15;
                    const int tq = ty * tw + tx;
                    const int pos = (ly << 4) | lx;
                    const int64_t off = (((static_cast<int64_t>(b) * n_far + fh) * nt + tq) * 256 + pos) * 32 + sub_c8 * 8;
                    const Vec8<T> v = *reinterpret_cast<const Vec8<T>*>(dq_iet + off);
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) acc[k] += to_f32(v.v[k]);
                }
            }
        } else {
            for (int py = 0; py < H + pb_i; ++py) {
                if (mirror_idx(py, H, 0, pb_i) != y) continue;
                const int ty = py >> 4, ly = py & 15;
                for (int px = 0; px < W + pr_i; ++px) {
                    if (mirror_idx(px, W, 0, pr_i) != x) continue;
                    const int tx = px >> 4, lx = px & 15;
                    const int64_t off = (((static_cast<int64_t>(b) * n_far + fh) * nt + (ty * tw + tx)) * 256 + ((ly << 4) | lx)) * 32 + sub_c8 * 8;
                    const Vec8<T> v = *reinterpret_cast<const Vec8<T>*>(dq_iet + off);
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) acc[k] += to_f32(v.v[k]);
                }
            }
        }
    } else {
        const T* src = (kind == 1) ? dk_iet : dv_iet;
        const int64_t* ids_bh = tile_ids + (static_cast<int64_t>(b) * n_far + fh) * nt * 4;
        const int64_t bh_base = (static_cast<int64_t>(b) * n_far + fh) * nt;
        if (fast_i) {
            for (int iy = 0; iy < my_i.cnt; ++iy) {
                const int py = my_i.get(iy);
                const int ty = py >> 4, ly = py & 15;
                for (int ix = 0; ix < mx_i.cnt; ++ix) {
                    const int px = mx_i.get(ix);
                    const int tx = px >> 4, lx = px & 15;
                    const int tk = ty * tw + tx;
                    const int pos = (ly << 4) | lx;
                    if (inv_mask != nullptr) {
                        uint64_t m = __ldg(inv_mask + bh_base + tk);
                        while (m) {
                            const int bit = __ffsll(static_cast<long long>(m)) - 1;
                            m &= (m - 1);
                            const int tq = bit >> 2;
                            const int slot = bit & 3;
                            const int64_t off = ((bh_base + tq) * 1024 + slot * 256 + pos) * 32 + sub_c8 * 8;
                            const Vec8<T> v = *reinterpret_cast<const Vec8<T>*>(src + off);
                            #pragma unroll
                            for (int k = 0; k < 8; ++k) acc[k] += to_f32(v.v[k]);
                        }
                    } else {
                        for (int tq = 0; tq < nt; ++tq) {
                            const longlong2 p0 = __ldg(reinterpret_cast<const longlong2*>(ids_bh + tq * 4));
                            const longlong2 p1 = __ldg(reinterpret_cast<const longlong2*>(ids_bh + tq * 4 + 2));
                            const int64_t ids4[4] = {p0.x, p0.y, p1.x, p1.y};
                            #pragma unroll
                            for (int slot = 0; slot < 4; ++slot) {
                                if (ids4[slot] == tk) {
                                    const int64_t off = ((bh_base + tq) * 1024 + slot * 256 + pos) * 32 + sub_c8 * 8;
                                    const Vec8<T> v = *reinterpret_cast<const Vec8<T>*>(src + off);
                                    #pragma unroll
                                    for (int k = 0; k < 8; ++k) acc[k] += to_f32(v.v[k]);
                                }
                            }
                        }
                    }
                }
            }
        } else {
            for (int py = 0; py < H + pb_i; ++py) {
                if (mirror_idx(py, H, 0, pb_i) != y) continue;
                const int ty = py >> 4, ly = py & 15;
                for (int px = 0; px < W + pr_i; ++px) {
                    if (mirror_idx(px, W, 0, pr_i) != x) continue;
                    const int tx = px >> 4, lx = px & 15;
                    const int tk = ty * tw + tx;
                    const int pos = (ly << 4) | lx;
                    if (inv_mask != nullptr) {
                        uint64_t m = __ldg(inv_mask + bh_base + tk);
                        while (m) {
                            const int bit = __ffsll(static_cast<long long>(m)) - 1;
                            m &= (m - 1);
                            const int tq = bit >> 2;
                            const int slot = bit & 3;
                            const int64_t off = ((bh_base + tq) * 1024 + slot * 256 + pos) * 32 + sub_c8 * 8;
                            const Vec8<T> v = *reinterpret_cast<const Vec8<T>*>(src + off);
                            #pragma unroll
                            for (int k = 0; k < 8; ++k) acc[k] += to_f32(v.v[k]);
                        }
                    } else {
                        for (int tq = 0; tq < nt; ++tq) {
                            const longlong2 p0 = __ldg(reinterpret_cast<const longlong2*>(ids_bh + tq * 4));
                            const longlong2 p1 = __ldg(reinterpret_cast<const longlong2*>(ids_bh + tq * 4 + 2));
                            const int64_t ids4[4] = {p0.x, p0.y, p1.x, p1.y};
                            #pragma unroll
                            for (int slot = 0; slot < 4; ++slot) {
                                if (ids4[slot] == tk) {
                                    const int64_t off = ((bh_base + tq) * 1024 + slot * 256 + pos) * 32 + sub_c8 * 8;
                                    const Vec8<T> v = *reinterpret_cast<const Vec8<T>*>(src + off);
                                    #pragma unroll
                                    for (int k = 0; k < 8; ++k) acc[k] += to_f32(v.v[k]);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    Vec8<T> out;
    #pragma unroll
    for (int k = 0; k < 8; ++k) out.v[k] = from_f32<T>(acc[k]);
    *reinterpret_cast<Vec8<T>*>(dqkvg + pix * (112 * NHT) + blk * 8) = out;
}

// High-occupancy single-kernel deterministic reduction for IET dpq_loc / dpk_loc
// 1 CTA (128 threads = 4 warps) per (fh, pos), 128-bit Vec8<T> loads across (b, tq)!
template <typename T>
__global__ void iet_reduce_dpq_dpk_loc_kernel(
    const T* __restrict__ dq_iet,       // [B*nf*nt, 1, 256, 32]
    const T* __restrict__ dk_iet,       // [B*nf*nt, 1, 1024, 32]
    const int64_t* __restrict__ tile_ids,
    const float* __restrict__ cy, const float* __restrict__ sy,
    const float* __restrict__ cx, const float* __restrict__ sx,
    float* __restrict__ dpq_loc,        // [nf, 256, 8]
    float* __restrict__ dpk_loc,        // [nf, 256, 8]
    int B, int nf, int th, int tw) {
    const int hp = blockIdx.x;          // 0 .. nf*256 - 1
    const int fh = hp >> 8;
    const int pos = hp & 255;
    const int tid = threadIdx.x;        // 0..127
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nt = th * tw;
    const int ny_tbl = 2 * th - 1;
    const int nx_tbl = 2 * tw - 1;
    const int total_btq = B * nt;

    float sq[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float sk[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int btq = tid; btq < total_btq; btq += 128) {
        const int b = btq / nt;
        const int tq = btq - b * nt;
        const int64_t bh = static_cast<int64_t>(b) * nf + fh;
        const int64_t qoff = ((bh * nt + tq) * 256 + pos) * 32 + 24;
        const Vec8<T> qv = *reinterpret_cast<const Vec8<T>*>(dq_iet + qoff);
        #pragma unroll
        for (int f = 0; f < 8; ++f) sq[f] += to_f32(qv.v[f]);

        const int qy_t = tq / tw, qx_t = tq % tw;
        const int64_t* ids = tile_ids + (bh * nt + tq) * 4;
        #pragma unroll
        for (int slot = 0; slot < 4; ++slot) {
            const int tk = static_cast<int>(__ldg(ids + slot));
            const int dy = (tk / tw - qy_t) + (th - 1);
            const int dx = (tk % tw - qx_t) + (tw - 1);
            const float4 cy4 = *reinterpret_cast<const float4*>(cy + (fh * ny_tbl + dy) * 4);
            const float4 sy4 = *reinterpret_cast<const float4*>(sy + (fh * ny_tbl + dy) * 4);
            const float4 cx4 = *reinterpret_cast<const float4*>(cx + (fh * nx_tbl + dx) * 4);
            const float4 sx4 = *reinterpret_cast<const float4*>(sx + (fh * nx_tbl + dx) * 4);
            const float cy_a[4] = {cy4.x, cy4.y, cy4.z, cy4.w};
            const float sy_a[4] = {sy4.x, sy4.y, sy4.z, sy4.w};
            const float cx_a[4] = {cx4.x, cx4.y, cx4.z, cx4.w};
            const float sx_a[4] = {sx4.x, sx4.y, sx4.z, sx4.w};

            const int64_t koff = ((bh * nt + tq) * 1024 + slot * 256 + pos) * 32 + 24;
            const Vec8<T> kv = *reinterpret_cast<const Vec8<T>*>(dk_iet + koff);
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                float rc = cy_a[c] * cx_a[c] - sy_a[c] * sx_a[c];
                float rs = sy_a[c] * cx_a[c] + cy_a[c] * sx_a[c];
                float dc_rot = to_f32(kv.v[c]);
                float ds_rot = to_f32(kv.v[4 + c]);
                sk[c] += dc_rot * rc + ds_rot * rs;
                sk[4 + c] += ds_rot * rc - dc_rot * rs;
            }
        }
    }

    __shared__ float sm[4][16];
    #pragma unroll
    for (int f = 0; f < 8; ++f) {
        float wq = warp_sum(sq[f]);
        float wk = warp_sum(sk[f]);
        if (lane == 0) {
            sm[warp][f] = wq;
            sm[warp][8 + f] = wk;
        }
    }
    __syncthreads();

    if (tid < 16) {
        float tot = sm[0][tid] + sm[1][tid] + sm[2][tid] + sm[3][tid];
        if (tid < 8) dpq_loc[hp * 8 + tid] = to_f32(from_f32<T>(tot));
        else dpk_loc[hp * 8 + (tid - 8)] = tot;
    }
}

template <typename T>
__global__ void iet_compute_drc_drs_kernel(
    const T* __restrict__ dk_iet,     // [B*nf*nt, 1, 1024, 32]
    const float* __restrict__ pk_loc, // [nf, 256, 8]
    float* __restrict__ drc_drs,      // [B, nf, nt, 4, 8] (0..3 drc, 4..7 drs)
    int B, int nf, int nt) {
    // 1 warp per (b, fh, tq, slot)
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t g_idx = static_cast<int64_t>(blockIdx.x) * 4 + warp;
    const int64_t total = static_cast<int64_t>(B) * nf * nt * 4;
    if (g_idx >= total) return;

    const int slot = static_cast<int>(g_idx & 3);
    int64_t rem = g_idx >> 2;
    const int tq = static_cast<int>(rem % nt);
    rem /= nt;
    const int fh = static_cast<int>(rem % nf);
    const int b = static_cast<int>(rem / nf);

    const int64_t k_base = (((static_cast<int64_t>(b) * nf + fh) * nt + tq) * 1024 + slot * 256) * 32;
    const float* pkl_h = pk_loc + fh * 256 * 8;

    float drc[4] = {0, 0, 0, 0};
    float drs[4] = {0, 0, 0, 0};
    for (int pos = lane; pos < 256; pos += 32) {
        const T* kp = dk_iet + k_base + pos * 32 + 24;
        const float* pp = pkl_h + pos * 8;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            float dc = to_f32(kp[c]);
            float ds = to_f32(kp[4 + c]);
            float cl = pp[c], sl = pp[4 + c];
            drc[c] += dc * cl + ds * sl;
            drs[c] += ds * cl - dc * sl;
        }
    }
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        float sc = warp_sum(drc[c]);
        float ss = warp_sum(drs[c]);
        if (lane == 0) {
            drc_drs[g_idx * 8 + c] = sc;
            drc_drs[g_idx * 8 + 4 + c] = ss;
        }
    }
}

// High-occupancy single-kernel deterministic reduction for IET dcy/dsy/dcx/dsx
// 1 CTA (256 threads = 8 warps) per output element (fh, d_tgt, c)!
__global__ void iet_reduce_daxis_kernel(
    const float* __restrict__ drc_drs,
    const int64_t* __restrict__ tile_ids,
    const float* __restrict__ cy, const float* __restrict__ sy,
    const float* __restrict__ cx, const float* __restrict__ sx,
    float* __restrict__ dcy, float* __restrict__ dsy,
    float* __restrict__ dcx, float* __restrict__ dsx,
    int B, int nf, int th, int tw) {
    const int ny_tbl = 2 * th - 1;
    const int nx_tbl = 2 * tw - 1;
    const int n_y_elems = nf * ny_tbl * 4;
    const int idx = blockIdx.x;
    const int tid = threadIdx.x;  // 0..255
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nt = th * tw;
    const int total_g = B * nt * 4;

    float s0 = 0.0f, s1 = 0.0f;
    const bool is_y = (idx < n_y_elems);
    const int local_idx = is_y ? idx : (idx - n_y_elems);
    const int c = local_idx & 3;
    const int d_tgt = (local_idx >> 2) % (is_y ? ny_tbl : nx_tbl);
    const int fh = (local_idx >> 2) / (is_y ? ny_tbl : nx_tbl);

    for (int g_local = tid; g_local < total_g; g_local += 256) {
        const int slot = g_local & 3;
        const int btq = g_local >> 2;
        const int b = btq / nt;
        const int tq = btq - b * nt;
        const int64_t bh = static_cast<int64_t>(b) * nf + fh;
        const int64_t g = (bh * nt + tq) * 4 + slot;
        const int tk = static_cast<int>(__ldg(tile_ids + g));
        const int qy_t = tq / tw, qx_t = tq % tw;
        if (is_y) {
            if ((tk / tw - qy_t) + (th - 1) == d_tgt) {
                const int dx = (tk % tw - qx_t) + (tw - 1);
                const float cx_v = cx[(fh * nx_tbl + dx) * 4 + c];
                const float sx_v = sx[(fh * nx_tbl + dx) * 4 + c];
                const float drc = drc_drs[g * 8 + c];
                const float drs = drc_drs[g * 8 + 4 + c];
                s0 += drc * cx_v + drs * sx_v;
                s1 += -drc * sx_v + drs * cx_v;
            }
        } else {
            if ((tk % tw - qx_t) + (tw - 1) == d_tgt) {
                const int dy = (tk / tw - qy_t) + (th - 1);
                const float cy_v = cy[(fh * ny_tbl + dy) * 4 + c];
                const float sy_v = sy[(fh * ny_tbl + dy) * 4 + c];
                const float drc = drc_drs[g * 8 + c];
                const float drs = drc_drs[g * 8 + 4 + c];
                s0 += drc * cy_v + drs * sy_v;
                s1 += -drc * sy_v + drs * cy_v;
            }
        }
    }

    __shared__ float sm0[8], sm1[8];
    float w0 = warp_sum(s0);
    float w1 = warp_sum(s1);
    if (lane == 0) {
        sm0[warp] = w0;
        sm1[warp] = w1;
    }
    __syncthreads();
    if (tid == 0) {
        float t0 = 0.0f, t1 = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) { t0 += sm0[w]; t1 += sm1[w]; }
        if (is_y) { dcy[local_idx] = t0; dsy[local_idx] = t1; }
        else { dcx[local_idx] = t0; dsx[local_idx] = t1; }
    }
}

template <typename T, int NHT>
__global__ void iet_unpack_gate_fwd_kernel(
    const T* __restrict__ o_near,
    const T* __restrict__ o_iet,    // [B*nf*nt, 1, 256, 32]
    const T* __restrict__ gate,
    T* __restrict__ gated_out,
    int B, int H, int W,
    int n_near, int n_far,
    int pt_n, int pl_n, int nh_n, int nw_n,
    int th, int tw) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t pix = idx / (4 * NHT);
    const int c8 = static_cast<int>(idx % (4 * NHT));
    const int64_t total_pix = static_cast<int64_t>(B) * H * W;
    if (pix >= total_pix) return;

    const int x = static_cast<int>(pix % W);
    int64_t rem = pix / W;
    const int y = static_cast<int>(rem % H);
    const int b = static_cast<int>(rem / H);

    const int gh = c8 >> 2;
    const int sub = (c8 & 3) * 8;
    Vec8<T> ov;
    if (gh < n_near) {
        const int py = y + pt_n, px = x + pl_n;
        const int wy = py >> 3, ly = py & 7;
        const int wx = px >> 3, lx = px & 7;
        const int64_t wid = (static_cast<int64_t>(b) * nh_n + wy) * nw_n + wx;
        const int64_t off = ((wid * n_near + gh) * 64 + ((ly << 3) | lx)) * 32 + sub;
        ov = *reinterpret_cast<const Vec8<T>*>(o_near + off);
    } else {
        const int fh = gh - n_near;
        const int ty = y >> 4, ly = y & 15;
        const int tx = x >> 4, lx = x & 15;
        const int nt = th * tw;
        const int tq = ty * tw + tx;
        const int64_t off = (((static_cast<int64_t>(b) * n_far + fh) * nt + tq) * 256 + ((ly << 4) | lx)) * 32 + sub;
        ov = *reinterpret_cast<const Vec8<T>*>(o_iet + off);
    }
    const Vec8<T> gv = ld_vec8_cs(gate + pix * (32 * NHT) + c8 * 8);
    Vec8<T> out;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float sig = to_f32(from_f32<T>(sigmoid_f32(to_f32(gv.v[k]))));
        out.v[k] = from_f32<T>(to_f32(ov.v[k]) * sig);
    }
    st_vec8_cs(gated_out + pix * (32 * NHT) + c8 * 8, out);
}

template <typename T, int NHT>
__global__ void iet_unpack_gate_bwd_dgate_kernel(
    const T* __restrict__ dgated,
    const T* __restrict__ o_near,
    const T* __restrict__ o_iet,
    const T* __restrict__ gate,
    T* __restrict__ dgate,
    T* __restrict__ do_near,    // non-null if near unpadded
    T* __restrict__ do_iet,     // non-null if iet unpadded
    int B, int H, int W,
    int n_near, int n_far,
    int pt_n, int pl_n, int nh_n, int nw_n,
    int th, int tw) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t pix = idx / (4 * NHT);
    const int c8 = static_cast<int>(idx % (4 * NHT));
    const int64_t total_pix = static_cast<int64_t>(B) * H * W;
    if (pix >= total_pix) return;

    const int x = static_cast<int>(pix % W);
    int64_t rem = pix / W;
    const int y = static_cast<int>(rem % H);
    const int b = static_cast<int>(rem / H);

    const int gh = c8 >> 2;
    const int sub = (c8 & 3) * 8;
    int64_t off;
    Vec8<T> ov;
    if (gh < n_near) {
        const int py = y + pt_n, px = x + pl_n;
        const int wy = py >> 3, ly = py & 7;
        const int wx = px >> 3, lx = px & 7;
        const int64_t wid = (static_cast<int64_t>(b) * nh_n + wy) * nw_n + wx;
        off = ((wid * n_near + gh) * 64 + ((ly << 3) | lx)) * 32 + sub;
        ov = *reinterpret_cast<const Vec8<T>*>(o_near + off);
    } else {
        const int fh = gh - n_near;
        const int ty = y >> 4, ly = y & 15;
        const int tx = x >> 4, lx = x & 15;
        const int nt = th * tw;
        const int tq = ty * tw + tx;
        off = (((static_cast<int64_t>(b) * n_far + fh) * nt + tq) * 256 + ((ly << 4) | lx)) * 32 + sub;
        ov = *reinterpret_cast<const Vec8<T>*>(o_iet + off);
    }
    const Vec8<T> gv = ld_vec8_cs(gate + pix * (32 * NHT) + c8 * 8);
    const Vec8<T> dqv = ld_vec8_cs(dgated + pix * (32 * NHT) + c8 * 8);
    Vec8<T> dg_out, do_out;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float sig = to_f32(from_f32<T>(sigmoid_f32(to_f32(gv.v[k]))));
        float dqf = to_f32(dqv.v[k]);
        do_out.v[k] = from_f32<T>(dqf * sig);
        float dsig = to_f32(from_f32<T>(dqf * to_f32(ov.v[k])));
        dg_out.v[k] = from_f32<T>(dsig * sig * (1.0f - sig));
    }
    st_vec8_cs(dgate + pix * (32 * NHT) + c8 * 8, dg_out);
    if (gh < n_near && do_near != nullptr) {
        st_vec8_cs(do_near + off, do_out);
    } else if (gh >= n_near && do_iet != nullptr) {
        st_vec8_cs(do_iet + off, do_out);
    }
}

template <typename T, int NHT>
__global__ void iet_unpack_bwd_padded_do_kernel(
    const T* __restrict__ dgated,
    const T* __restrict__ gate,
    T* __restrict__ do_iet,
    int B, int H, int W,
    int th, int tw, int head_start, int nf) {
    const int nt = th * tw;
    const int64_t total_toks = static_cast<int64_t>(B) * nf * nt * 256;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t tok = idx >> 2;
    const int sub_c8 = static_cast<int>(idx & 3);
    if (tok >= total_toks) return;

    const int pos = static_cast<int>(tok & 255);
    int64_t rem = tok >> 8;
    const int tq = static_cast<int>(rem % nt);
    rem /= nt;
    const int fh = static_cast<int>(rem % nf);
    const int b = static_cast<int>(rem / nf);

    const int y = (tq / tw) * 16 + (pos >> 4);
    const int x = (tq % tw) * 16 + (pos & 15);
    Vec8<T> out;
    if (y < H && x < W) {
        const int gh = head_start + fh;
        const int64_t off = ((static_cast<int64_t>(b) * H + y) * W + x) * (32 * NHT) + gh * 32 + sub_c8 * 8;
        const Vec8<T> dqv = *reinterpret_cast<const Vec8<T>*>(dgated + off);
        const Vec8<T> gv = *reinterpret_cast<const Vec8<T>*>(gate + off);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float sig = to_f32(from_f32<T>(sigmoid_f32(to_f32(gv.v[k]))));
            out.v[k] = from_f32<T>(to_f32(dqv.v[k]) * sig);
        }
    } else {
        const T z = from_f32<T>(0.0f);
        #pragma unroll
        for (int k = 0; k < 8; ++k) out.v[k] = z;
    }
    *reinterpret_cast<Vec8<T>*>(do_iet + tok * 32 + sub_c8 * 8) = out;
}

// Standalone v2 Q/K bound norm over a whole qkvg row (for paths that need the normalized Q/K before
// packing, e.g. IET routing): out = qkvg with each head's 24 Q and K channels normalized, V and gate
// copied. BWD: out = dqkvg from dy (= d out) and the pre-norm qkvg. 16 * nht threads per pixel: aligned
// 4-lane groups for the 2 * nht Q/K heads, then 8 * nht Vec8 copies of the V and gate channels.
template <typename T, bool BWD>
__global__ void qk_bound_norm_kernel(
    const T* __restrict__ a,      // fwd: qkvg; bwd: dy
    const T* __restrict__ x,      // bwd: pre-norm qkvg (unused in fwd)
    T* __restrict__ out,
    int64_t npix, int nht,
    float qkn_mf,  // qkn_mf: PyTorch's mean factor float(n_out) / numel for the Q/K norm (QKN only)
    const float* __restrict__ qgain = nullptr,  // raw per-head Q gain p [nht]: Q *= 4**tanh(p)
    float* __restrict__ dgain_part = nullptr) {  // bwd with qgain: [npix, nht] per-pixel dL/dp
    const int per_pix = 16 * nht;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t pix = idx / per_pix;
    const int item = static_cast<int>(idx - pix * per_pix);
    if (pix >= npix) return;
    const int64_t row = pix * (112 * nht);
    if (item < 8 * nht) {
        const int c8 = item & 3;
        const bool act = c8 < 3;
        const int ch = (item >> 2) * 24 + (act ? c8 : 0) * 8;
        Vec8<T> v = vec8_zero<T>();
        if (act) v = ld_vec8_cs(a + row + ch);
        const int grp = item >> 2;  // groups 0..nht-1: Q heads
        const bool gq = qgain != nullptr && grp < nht;
        if constexpr (BWD) {
            Vec8<T> xv = vec8_zero<T>();
            if (act) xv = ld_vec8_cs(x + row + ch);
            if (gq) {
                const float praw = qgain[grp];
                float dgn;
                v = qkn_bwd_vec8(v, xv, act, qkn_mf, qgain_from_raw(praw), &dgn);
                if (c8 == 0) dgain_part[pix * nht + grp] = dgn * qgain_dgdp(praw);
            } else {
                v = qkn_bwd_vec8(v, xv, act, qkn_mf);
            }
        } else {
            qkn_fwd_vec8(v, act, qkn_mf, gq ? qgain_from_raw(qgain[grp]) : 1.f);
        }
        if (act) st_vec8_cs(out + row + ch, v);
        return;
    }
    const int ch = 48 * nht + (item - 8 * nht) * 8;
    st_vec8_cs(out + row + ch, ld_vec8_cs(a + row + ch));
}

// v2 bounded RMS conditioning R(x) = x * rsqrt(1 + mean_c(x^2)) over a contiguous channel dim of C = 64,
// 128 or 192 (NHWC, or NCHW in channels_last memory), and its backward, bit-identical to the PyTorch
// `_rms_cond_*` path: one warp per row, summing in PyTorch's order for that width (C = 64: lane l holds
// c_l + c_{l+32}; C = 128 and 192: a lane's C / 32 neighbours in order; then a shfl_down tree 16..1).
template <int C>
__device__ __forceinline__ float rms_row_sum(const float (&v)[C / 32]) {
    float s;
    if constexpr (C == 64) {
        s = __fadd_rn(__fadd_rn(__fadd_rn(__fadd_rn(0.f, v[0]), __fadd_rn(0.f, v[1])), 0.f), 0.f);
    } else {
        s = __fadd_rn(0.f, v[0]);
        #pragma unroll
        for (int k = 1; k < C / 32; ++k) s = __fadd_rn(s, __fadd_rn(0.f, v[k]));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) s = __fadd_rn(s, __shfl_down_sync(0xffffffffu, s, off));
    return __shfl_sync(0xffffffffu, s, 0);
}

template <typename T, int C>
__device__ __forceinline__ void rms_row_load(const T* __restrict__ row, int lane, float (&v)[C / 32]) {
    if constexpr (C == 64) {
        v[0] = to_f32(row[lane]);
        v[1] = to_f32(row[lane + 32]);
    } else {
        #pragma unroll
        for (int k = 0; k < C / 32; ++k) v[k] = to_f32(row[C / 32 * lane + k]);
    }
}

template <typename T, int C>
__device__ __forceinline__ void rms_row_store(T* __restrict__ row, int lane, const float (&v)[C / 32]) {
    if constexpr (C == 64) {
        row[lane] = from_f32<T>(v[0]);
        row[lane + 32] = from_f32<T>(v[1]);
    } else {
        #pragma unroll
        for (int k = 0; k < C / 32; ++k) row[C / 32 * lane + k] = from_f32<T>(v[k]);
    }
}

// FWD: out = R(a). BWD: out = dx from dy = a and the input x.
template <typename T, int C, bool BWD>
__global__ void rms_cond_kernel(const T* __restrict__ a, const T* __restrict__ x, T* __restrict__ out,
                                int64_t rows, float mf) {
    constexpr int E = C / 32;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= rows) return;  // warp-uniform
    const int64_t off = row * C;
    float xv[E], sq[E];
    rms_row_load<T, C>((BWD ? x : a) + off, lane, xv);
    #pragma unroll
    for (int k = 0; k < E; ++k) sq[k] = __fmul_rn(xv[k], xv[k]);
    const float r = rsqrtf(__fadd_rn(1.f, __fmul_rn(rms_row_sum<C>(sq), mf)));
    float o[E];
    if constexpr (BWD) {
        float g[E], gx[E];
        rms_row_load<T, C>(a + off, lane, g);
        #pragma unroll
        for (int k = 0; k < E; ++k) gx[k] = __fmul_rn(g[k], xv[k]);
        const float d_r = rms_row_sum<C>(gx);
        const float d_u = __fmul_rn(__fmul_rn(-0.5f, d_r), __fmul_rn(__fmul_rn(r, r), r));
        const float d_sq = __fmul_rn(d_u, 1.f / C);
        #pragma unroll
        for (int k = 0; k < E; ++k) o[k] = __fadd_rn(__fmul_rn(g[k], r), __fmul_rn(d_sq, __fmul_rn(2.f, xv[k])));
    } else {
        #pragma unroll
        for (int k = 0; k < E; ++k) o[k] = __fmul_rn(xv[k], r);
    }
    rms_row_store<T, C>(out + off, lane, o);
}

// ===========================================================================
// C++ Launch Wrappers
// ===========================================================================
// PyTorch's mean over the 24 channels of each Q/K head scales the sum by float(n_out) / float(numel)
// (not always exactly 1/24 for large tensors); the fused Q/K norm uses the same factor.
// f(integral_constant<int, NHT>) for the 4-head (128 channels) or 6-head (192) build of a kernel
template <typename F>
static inline void with_heads(int nht, F&& f) {
    if (nht == 4) {
        f(std::integral_constant<int, 4>{});
    } else {
        TORCH_CHECK(nht == 6, "expected 4 or 6 heads");
        f(std::integral_constant<int, 6>{});
    }
}

static inline float qkn_mean_factor(int64_t npix, int nht) {
    const int64_t n_out = npix * 2 * nht;
    return static_cast<float>(n_out) / static_cast<float>(n_out * 24);
}

template <typename T, typename PtrT, bool QKN>
static inline void launch_bifocal_pack_std_fwd_impl(
    const float* qgain,
    const torch::Tensor& qkvg, const torch::Tensor& pq_n, const torch::Tensor& pk_n,
    const torch::Tensor& pq_f, const torch::Tensor& pk_f,
    torch::Tensor& q_n, torch::Tensor& k_n, torch::Tensor& v_n,
    torch::Tensor& q_f, torch::Tensor& k_f, torch::Tensor& v_f,
    torch::Tensor& gate_out,
    int B, int H, int W, int n_near, int n_far,
    int pt_n, int pb_n, int pl_n, int pr_n, int nh_n, int nw_n,
    int pt_f, int pb_f, int pl_f, int pr_f, int nh_f, int nw_f,
    cudaStream_t stream) {
    const int nht = n_near + n_far;
    const bool unpadded = (pt_n == 0 && pb_n == 0 && pl_n == 0 && pr_n == 0 &&
                           (n_far == 0 || (pt_f == 0 && pb_f == 0 && pl_f == 0 && pr_f == 0)));
    // smem8 fast path: 4 or 6 heads only; FR tiny (2 heads) takes the generic kernels.
    const bool fast_smem8 = (nht == 4 || nht == 6) && ((W & 7) == 0) &&
                            (H > pt_n && H > pb_n && W > pl_n && W > pr_n) &&
                            (n_far == 0 || (H > pt_f && H > pb_f && W > pl_f && W > pr_f));
    if (fast_smem8) {
        const int64_t strips = static_cast<int64_t>(B) * H * (W >> 3);
        const float* pqf_p = (n_far > 0) ? pq_f.data_ptr<float>() : nullptr;
        const float* pkf_p = (n_far > 0) ? pk_f.data_ptr<float>() : nullptr;
        T* qf_p = (n_far > 0) ? reinterpret_cast<T*>(q_f.data_ptr<PtrT>()) : nullptr;
        T* kf_p = (n_far > 0) ? reinterpret_cast<T*>(k_f.data_ptr<PtrT>()) : nullptr;
        T* vf_p = (n_far > 0) ? reinterpret_cast<T*>(v_f.data_ptr<PtrT>()) : nullptr;
        if (unpadded) {
            with_heads(nht, [&](auto h) {
                bifocal_pack_std_smem8_fwd_kernel<T, decltype(h)::value, false, QKN><<<strips, 256, 0, stream>>>(
                    reinterpret_cast<const T*>(qkvg.data_ptr<PtrT>()),
                    pq_n.data_ptr<float>(), pk_n.data_ptr<float>(), pqf_p, pkf_p,
                    reinterpret_cast<T*>(q_n.data_ptr<PtrT>()),
                    reinterpret_cast<T*>(k_n.data_ptr<PtrT>()),
                    reinterpret_cast<T*>(v_n.data_ptr<PtrT>()),
                    qf_p, kf_p, vf_p,
                    reinterpret_cast<T*>(gate_out.data_ptr<PtrT>()),
                    B, H, W, n_near, n_far,
                    pt_n, pb_n, pl_n, pr_n, nh_n, nw_n,
                    pt_f, pb_f, pl_f, pr_f, nh_f, nw_f, qkn_mean_factor(static_cast<int64_t>(B) * H * W, nht), qgain);
            });
        } else {
            with_heads(nht, [&](auto h) {
                bifocal_pack_std_smem8_fwd_kernel<T, decltype(h)::value, true, QKN><<<strips, 256, 0, stream>>>(
                    reinterpret_cast<const T*>(qkvg.data_ptr<PtrT>()),
                    pq_n.data_ptr<float>(), pk_n.data_ptr<float>(), pqf_p, pkf_p,
                    reinterpret_cast<T*>(q_n.data_ptr<PtrT>()),
                    reinterpret_cast<T*>(k_n.data_ptr<PtrT>()),
                    reinterpret_cast<T*>(v_n.data_ptr<PtrT>()),
                    qf_p, kf_p, vf_p,
                    reinterpret_cast<T*>(gate_out.data_ptr<PtrT>()),
                    B, H, W, n_near, n_far,
                    pt_n, pb_n, pl_n, pr_n, nh_n, nw_n,
                    pt_f, pb_f, pl_f, pr_f, nh_f, nw_f, qkn_mean_factor(static_cast<int64_t>(B) * H * W, nht), qgain);
            });
        }
        return;
    }
    {
        int64_t n = static_cast<int64_t>(B) * nh_n * nw_n * n_near * 64 * 4;
        pack_window_qkv_fwd_kernel<T, QKN><<<(n + 255) / 256, 256, 0, stream>>>(
            reinterpret_cast<const T*>(qkvg.data_ptr<PtrT>()),
            pq_n.data_ptr<float>(), pk_n.data_ptr<float>(),
            reinterpret_cast<T*>(q_n.data_ptr<PtrT>()),
            reinterpret_cast<T*>(k_n.data_ptr<PtrT>()),
            reinterpret_cast<T*>(v_n.data_ptr<PtrT>()),
            B, H, W, 8, pt_n, pb_n, pl_n, pr_n, nh_n, nw_n, 0, n_near, nht, qkn_mean_factor(static_cast<int64_t>(B) * H * W, nht), qgain);
    }
    if (n_far > 0) {
        int64_t n = static_cast<int64_t>(B) * nh_f * nw_f * n_far * 1024 * 4;
        pack_window_qkv_fwd_kernel<T, QKN><<<(n + 255) / 256, 256, 0, stream>>>(
            reinterpret_cast<const T*>(qkvg.data_ptr<PtrT>()),
            pq_f.data_ptr<float>(), pk_f.data_ptr<float>(),
            reinterpret_cast<T*>(q_f.data_ptr<PtrT>()),
            reinterpret_cast<T*>(k_f.data_ptr<PtrT>()),
            reinterpret_cast<T*>(v_f.data_ptr<PtrT>()),
            B, H, W, 32, pt_f, pb_f, pl_f, pr_f, nh_f, nw_f, n_near, n_far, nht, qkn_mean_factor(static_cast<int64_t>(B) * H * W, nht), qgain);
    }
    {
        int64_t npix = static_cast<int64_t>(B) * H * W;
        int64_t n = npix * 4 * nht;
        copy_gate_from_qkvg_kernel<T><<<(n + 255) / 256, 256, 0, stream>>>(
            reinterpret_cast<const T*>(qkvg.data_ptr<PtrT>()),
            reinterpret_cast<T*>(gate_out.data_ptr<PtrT>()),
            npix, nht);
    }
}

static torch::Tensor qk_bound_norm_launch(const torch::Tensor& a, const torch::Tensor* x, bool bwd,
                                          const float* qgain = nullptr, float* dgain_part = nullptr) {
    const c10::cuda::CUDAGuard device_guard(a.device());
    auto a_c = a.contiguous();
    TORCH_CHECK(a_c.dim() == 4, "qk_bound_norm: expected [B, H, W, 112 * heads]");
    const int nht = static_cast<int>(a_c.size(3) / 112);
    TORCH_CHECK(a_c.size(3) == 112 * nht && nht >= 1, "qk_bound_norm: channel width must be 112 * heads");
    TORCH_CHECK(a_c.scalar_type() == torch::kBFloat16 || a_c.scalar_type() == torch::kHalf, "qk_bound_norm: bf16/fp16 only");
    torch::Tensor x_c;
    if (bwd) {
        x_c = x->contiguous();
        TORCH_CHECK(x_c.sizes() == a_c.sizes() && x_c.scalar_type() == a_c.scalar_type(), "qk_bound_norm_bwd: qkvg must match dy");
    }
    auto out = torch::empty_like(a_c);
    const int64_t npix = a_c.numel() / a_c.size(3);
    const int64_t n = npix * 16 * nht;
    if (n == 0) return out;
    auto stream = at::cuda::getCurrentCUDAStream();
    auto go = [&](auto dummy_t, auto dummy_pt) {
        using T = decltype(dummy_t);
        using PtrT = decltype(dummy_pt);
        const T* ap = reinterpret_cast<const T*>(a_c.data_ptr<PtrT>());
        T* op = reinterpret_cast<T*>(out.data_ptr<PtrT>());
        if (bwd) {
            qk_bound_norm_kernel<T, true><<<(n + 255) / 256, 256, 0, stream>>>(
                ap, reinterpret_cast<const T*>(x_c.data_ptr<PtrT>()), op, npix, nht, qkn_mean_factor(npix, nht),
                qgain, dgain_part);
        } else {
            qk_bound_norm_kernel<T, false><<<(n + 255) / 256, 256, 0, stream>>>(
                ap, nullptr, op, npix, nht, qkn_mean_factor(npix, nht), qgain);
        }
    };
    if (a_c.scalar_type() == torch::kBFloat16) {
        go(__nv_bfloat16{}, at::BFloat16{});
    } else {
        go(__half{}, at::Half{});
    }
    return out;
}

torch::Tensor qk_bound_norm_fwd(const torch::Tensor& qkvg) {
    return qk_bound_norm_launch(qkvg, nullptr, false);
}

torch::Tensor qk_bound_norm_bwd(const torch::Tensor& dy, const torch::Tensor& qkvg) {
    return qk_bound_norm_launch(dy, &qkvg, true);
}

static torch::Tensor qgain_raw_checked(const torch::Tensor& p, const torch::Tensor& qkvg) {
    const int64_t nht = qkvg.size(3) / 112;
    auto pc = p.to(torch::kFloat32).contiguous();
    TORCH_CHECK(pc.numel() == nht && pc.device() == qkvg.device(), "q_gain must be [heads] on the qkvg device");
    return pc;
}

// Q/K norm with the per-head Q gain 4**tanh(p) (raw p): forward, and backward -> (dqkvg, dp).
torch::Tensor qk_bound_norm_gain_fwd(const torch::Tensor& qkvg, const torch::Tensor& p) {
    auto pc = qgain_raw_checked(p, qkvg);
    return qk_bound_norm_launch(qkvg, nullptr, false, pc.data_ptr<float>());
}

std::tuple<torch::Tensor, torch::Tensor> qk_bound_norm_gain_bwd(
    const torch::Tensor& dy, const torch::Tensor& qkvg, const torch::Tensor& p) {
    auto pc = qgain_raw_checked(p, qkvg);
    const int64_t nht = qkvg.size(3) / 112;
    auto part = torch::empty({qkvg.numel() / qkvg.size(3), nht}, qkvg.options().dtype(torch::kFloat32));
    auto dx = qk_bound_norm_launch(dy, &qkvg, true, pc.data_ptr<float>(), part.data_ptr<float>());
    return {dx, part.sum(0)};
}

// x: a 4-D tensor whose channel dim `cdim` (1 or 3) is innermost in memory and dense (NHWC contiguous,
// or NCHW in channels_last), C = 64, 128 or 192.
static torch::Tensor rms_cond_launch(const torch::Tensor& a, const torch::Tensor* x, int64_t cdim, bool bwd) {
    const c10::cuda::CUDAGuard device_guard(a.device());
    TORCH_CHECK(a.dim() == 4 && (cdim == 1 || cdim == 3), "rms_cond: 4-D input, channel dim 1 or 3");
    const auto mf_layout = cdim == 3 ? at::MemoryFormat::Contiguous : at::MemoryFormat::ChannelsLast;
    TORCH_CHECK(a.is_contiguous(mf_layout), "rms_cond: channel dim must be innermost and dense");
    TORCH_CHECK(a.scalar_type() == torch::kBFloat16 || a.scalar_type() == torch::kHalf, "rms_cond: bf16/fp16 only");
    const int64_t C = a.size(cdim);
    TORCH_CHECK(C == 64 || C == 128 || C == 192, "rms_cond: channel width must be 64, 128 or 192");
    if (bwd) {
        TORCH_CHECK(x->sizes() == a.sizes() && x->strides() == a.strides() && x->scalar_type() == a.scalar_type(),
                    "rms_cond_bwd: x must match dy");
    }
    auto out = torch::empty_like(a);
    const int64_t rows = a.numel() / C;
    if (rows == 0) return out;
    const float mf = static_cast<float>(rows) / static_cast<float>(rows * C);  // PyTorch's mean factor
    auto stream = at::cuda::getCurrentCUDAStream();
    const int64_t blocks = (rows + 7) / 8;
    auto go = [&](auto dummy_t, auto dummy_pt) {
        using T = decltype(dummy_t);
        using PtrT = decltype(dummy_pt);
        const T* ap = reinterpret_cast<const T*>(a.data_ptr<PtrT>());
        const T* xp = bwd ? reinterpret_cast<const T*>(x->data_ptr<PtrT>()) : nullptr;
        T* op = reinterpret_cast<T*>(out.data_ptr<PtrT>());
        if (C == 64) {
            if (bwd) rms_cond_kernel<T, 64, true><<<blocks, 256, 0, stream>>>(ap, xp, op, rows, mf);
            else rms_cond_kernel<T, 64, false><<<blocks, 256, 0, stream>>>(ap, xp, op, rows, mf);
        } else if (C == 192) {
            if (bwd) rms_cond_kernel<T, 192, true><<<blocks, 256, 0, stream>>>(ap, xp, op, rows, mf);
            else rms_cond_kernel<T, 192, false><<<blocks, 256, 0, stream>>>(ap, xp, op, rows, mf);
        } else {
            if (bwd) rms_cond_kernel<T, 128, true><<<blocks, 256, 0, stream>>>(ap, xp, op, rows, mf);
            else rms_cond_kernel<T, 128, false><<<blocks, 256, 0, stream>>>(ap, xp, op, rows, mf);
        }
    };
    if (a.scalar_type() == torch::kBFloat16) {
        go(__nv_bfloat16{}, at::BFloat16{});
    } else {
        go(__half{}, at::Half{});
    }
    return out;
}

torch::Tensor rms_cond_fwd(const torch::Tensor& x, int64_t cdim) {
    return rms_cond_launch(x, nullptr, cdim, false);
}

torch::Tensor rms_cond_bwd(const torch::Tensor& dy, const torch::Tensor& x, int64_t cdim) {
    return rms_cond_launch(dy, &x, cdim, true);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
bifocal_pack_std_fwd(
    const torch::Tensor& qkvg,
    const torch::Tensor& pq_n, const torch::Tensor& pk_n,
    const torch::Tensor& pq_f, const torch::Tensor& pk_f,
    int64_t n_near, int64_t near_shift, int64_t far_shift, bool qk_norm,
    const c10::optional<torch::Tensor>& q_gain) {
    const c10::cuda::CUDAGuard device_guard(qkvg.device());
    auto qkvg_c = qkvg.contiguous();
    auto pqn_c = pq_n.contiguous(), pkn_c = pk_n.contiguous();
    auto pqf_c = pq_f.contiguous(), pkf_c = pk_f.contiguous();
    int B = qkvg_c.size(0), H = qkvg_c.size(1), W = qkvg_c.size(2);
    const int nht = static_cast<int>(qkvg_c.size(3) / 112);
    TORCH_CHECK(qkvg_c.size(3) == 112 * nht && (nht == 2 || nht == 4 || nht == 6), "qkvg width must be 112 * heads (2, 4 or 6)");
    int nn = static_cast<int>(n_near), nf = nht - nn;
    const float* qgain_p = nullptr;
    torch::Tensor qgain_c;
    if (q_gain.has_value() && q_gain->defined()) {
        TORCH_CHECK(qk_norm, "q_gain needs qk_norm");
        qgain_c = q_gain->to(torch::kFloat32).contiguous();
        TORCH_CHECK(qgain_c.numel() == nht && qgain_c.device() == qkvg.device(), "q_gain must be [heads] on the qkvg device");
        qgain_p = qgain_c.data_ptr<float>();
    }

    int pt_n, pb_n, pl_n, pr_n;
    window_pad_host(H, 8, static_cast<int>(near_shift), pt_n, pb_n);
    window_pad_host(W, 8, static_cast<int>(near_shift), pl_n, pr_n);
    int nh_n = (H + pt_n + pb_n) / 8, nw_n = (W + pl_n + pr_n) / 8;

    int pt_f = 0, pb_f = 0, pl_f = 0, pr_f = 0, nh_f = 0, nw_f = 0;
    if (nf > 0) {
        window_pad_host(H, 32, static_cast<int>(far_shift), pt_f, pb_f);
        window_pad_host(W, 32, static_cast<int>(far_shift), pl_f, pr_f);
        nh_f = (H + pt_f + pb_f) / 32;
        nw_f = (W + pl_f + pr_f) / 32;
    }

    auto opts = qkvg_c.options();
    auto q_n = torch::empty({B * nh_n * nw_n, nn, 64, 32}, opts);
    auto k_n = torch::empty({B * nh_n * nw_n, nn, 64, 32}, opts);
    auto v_n = torch::empty({B * nh_n * nw_n, nn, 64, 32}, opts);
    auto q_f = torch::empty({nf > 0 ? B * nh_f * nw_f : 0, nf, 1024, 32}, opts);
    auto k_f = torch::empty({nf > 0 ? B * nh_f * nw_f : 0, nf, 1024, 32}, opts);
    auto v_f = torch::empty({nf > 0 ? B * nh_f * nw_f : 0, nf, 1024, 32}, opts);
    auto gate_out = torch::empty({B, H, W, 32 * nht}, opts);

    auto stream = at::cuda::getCurrentCUDAStream();
    auto run = [&](auto qkn_c) {
        constexpr bool QKN = decltype(qkn_c)::value;
        if (qkvg_c.scalar_type() == torch::kBFloat16) {
            launch_bifocal_pack_std_fwd_impl<__nv_bfloat16, at::BFloat16, QKN>(
                qgain_p, qkvg_c, pqn_c, pkn_c, pqf_c, pkf_c, q_n, k_n, v_n, q_f, k_f, v_f, gate_out,
                B, H, W, nn, nf, pt_n, pb_n, pl_n, pr_n, nh_n, nw_n, pt_f, pb_f, pl_f, pr_f, nh_f, nw_f, stream);
        } else {
            launch_bifocal_pack_std_fwd_impl<__half, at::Half, QKN>(
                qgain_p, qkvg_c, pqn_c, pkn_c, pqf_c, pkf_c, q_n, k_n, v_n, q_f, k_f, v_f, gate_out,
                B, H, W, nn, nf, pt_n, pb_n, pl_n, pr_n, nh_n, nw_n, pt_f, pb_f, pl_f, pr_f, nh_f, nw_f, stream);
        }
    };
    if (qk_norm) {
        run(std::true_type{});
    } else {
        run(std::false_type{});
    }
    return {q_n, k_n, v_n, q_f, k_f, v_f, gate_out};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
bifocal_pack_std_bwd(
    const torch::Tensor& dq_n, const torch::Tensor& dk_n, const torch::Tensor& dv_n,
    const torch::Tensor& dq_f, const torch::Tensor& dk_f, const torch::Tensor& dv_f,
    const torch::Tensor& dgate,
    int64_t B, int64_t H, int64_t W,
    int64_t n_near, int64_t near_shift, int64_t far_shift,
    const torch::Tensor& qkvg, bool qk_norm, const c10::optional<torch::Tensor>& q_gain) {
    const c10::cuda::CUDAGuard device_guard(dgate.device());
    auto dqn = dq_n.contiguous(), dkn = dk_n.contiguous(), dvn = dv_n.contiguous();
    auto dqf = dq_f.contiguous(), dkf = dk_f.contiguous(), dvf = dv_f.contiguous();
    auto dg = dgate.contiguous();
    const int nht = static_cast<int>(dg.size(3) / 32);
    int nn = static_cast<int>(n_near), nf = nht - nn;
    const float* qgain_p = nullptr;
    torch::Tensor qgain_c;
    if (q_gain.has_value() && q_gain->defined()) {
        TORCH_CHECK(qk_norm, "q_gain needs qk_norm");
        qgain_c = q_gain->to(torch::kFloat32).contiguous();
        TORCH_CHECK(qgain_c.numel() == nht && qgain_c.device() == dgate.device(), "q_gain must be [heads] on the qkvg device");
        qgain_p = qgain_c.data_ptr<float>();
    }
    torch::Tensor qkvg_r;
    if (qk_norm) {
        qkvg_r = qkvg.contiguous();
        TORCH_CHECK(qkvg_r.scalar_type() == dg.scalar_type() && qkvg_r.dim() == 4 && qkvg_r.size(0) == B &&
                        qkvg_r.size(1) == H && qkvg_r.size(2) == W && qkvg_r.size(3) == 112 * nht,
                    "qk_norm backward needs the pre-norm qkvg [B, H, W, 112 * heads]");
    }

    int pt_n, pb_n, pl_n, pr_n;
    window_pad_host(H, 8, static_cast<int>(near_shift), pt_n, pb_n);
    window_pad_host(W, 8, static_cast<int>(near_shift), pl_n, pr_n);
    int nh_n = (H + pt_n + pb_n) / 8, nw_n = (W + pl_n + pr_n) / 8;

    int pt_f = 0, pb_f = 0, pl_f = 0, pr_f = 0, nh_f = 0, nw_f = 0;
    if (nf > 0) {
        window_pad_host(H, 32, static_cast<int>(far_shift), pt_f, pb_f);
        window_pad_host(W, 32, static_cast<int>(far_shift), pl_f, pr_f);
        nh_f = (H + pt_f + pb_f) / 32;
        nw_f = (W + pl_f + pr_f) / 32;
    }

    auto dqkvg = torch::empty({B, H, W, 112 * nht}, dg.options());
    auto fopts = dg.options().dtype(torch::kFloat32);
    auto dpq_n = torch::empty({nn, 64, 8}, fopts);
    auto dpk_n = torch::empty({nn, 64, 8}, fopts);
    auto dpq_f = torch::empty({nf, 1024, 8}, fopts);
    auto dpk_f = torch::empty({nf, 1024, 8}, fopts);

    torch::Tensor dgain_part, dgain;
    if (qgain_p != nullptr) dgain_part = torch::empty({B * H * W, nht}, fopts);
    float* dgp = qgain_p != nullptr ? dgain_part.data_ptr<float>() : nullptr;

    auto stream = at::cuda::getCurrentCUDAStream();
    const bool fast_smem8 = (nht == 4 || nht == 6) && ((W & 7) == 0) &&
                            (H > pt_n && H > pb_n && W > pl_n && W > pr_n) &&
                            (nf == 0 || (H > pt_f && H > pb_f && W > pl_f && W > pr_f));
    auto launch_bwd = [&](auto dummy_t, auto dummy_pt, auto qkn_c) {
        using T = decltype(dummy_t);
        using PtrT = decltype(dummy_pt);
        constexpr bool QKN = decltype(qkn_c)::value;
        const T* qkvg_p = QKN ? reinterpret_cast<const T*>(qkvg_r.data_ptr<PtrT>()) : nullptr;
        if (fast_smem8) {
            const int64_t strips = static_cast<int64_t>(B) * H * (W >> 3);
            with_heads(nht, [&](auto h) {
                bifocal_pack_std_smem8_bwd_kernel<T, decltype(h)::value, QKN><<<strips, 256, 0, stream>>>(
                    reinterpret_cast<const T*>(dqn.data_ptr<PtrT>()),
                    reinterpret_cast<const T*>(dkn.data_ptr<PtrT>()),
                    reinterpret_cast<const T*>(dvn.data_ptr<PtrT>()),
                    nf > 0 ? reinterpret_cast<const T*>(dqf.data_ptr<PtrT>()) : nullptr,
                    nf > 0 ? reinterpret_cast<const T*>(dkf.data_ptr<PtrT>()) : nullptr,
                    nf > 0 ? reinterpret_cast<const T*>(dvf.data_ptr<PtrT>()) : nullptr,
                    reinterpret_cast<const T*>(dg.data_ptr<PtrT>()),
                    reinterpret_cast<T*>(dqkvg.data_ptr<PtrT>()), qkvg_p,
                    B, H, W, nn, nf, pt_n, pb_n, pl_n, pr_n, nh_n, nw_n, pt_f, pb_f, pl_f, pr_f, nh_f, nw_f, qkn_mean_factor(static_cast<int64_t>(B) * H * W, nht),
                    qgain_p, dgp);
            });
        } else {
            int64_t n_dq = B * H * W * (QKN ? 16 : 14) * nht;
            bifocal_pack_std_bwd_dqkvg_kernel<T, QKN><<<(n_dq + 255) / 256, 256, 0, stream>>>(
                reinterpret_cast<const T*>(dqn.data_ptr<PtrT>()),
                reinterpret_cast<const T*>(dkn.data_ptr<PtrT>()),
                reinterpret_cast<const T*>(dvn.data_ptr<PtrT>()),
                nf > 0 ? reinterpret_cast<const T*>(dqf.data_ptr<PtrT>()) : nullptr,
                nf > 0 ? reinterpret_cast<const T*>(dkf.data_ptr<PtrT>()) : nullptr,
                nf > 0 ? reinterpret_cast<const T*>(dvf.data_ptr<PtrT>()) : nullptr,
                reinterpret_cast<const T*>(dg.data_ptr<PtrT>()),
                reinterpret_cast<T*>(dqkvg.data_ptr<PtrT>()),
                B, H, W, nn, nf, pt_n, pb_n, pl_n, pr_n, nh_n, nw_n, pt_f, pb_f, pl_f, pr_f, nh_f, nw_f, qkvg_p, nht, qkn_mean_factor(static_cast<int64_t>(B) * H * W, nht),
                qgain_p, dgp);
        }
        reduce_dpq_dpk_std_kernel<T, 256><<<nn * 64, 256, 0, stream>>>(
            reinterpret_cast<const T*>(dqn.data_ptr<PtrT>()),
            reinterpret_cast<const T*>(dkn.data_ptr<PtrT>()),
            dpq_n.data_ptr<float>(), dpk_n.data_ptr<float>(),
            static_cast<int>(B * nh_n * nw_n), nn, 64);
        if (nf > 0) {
            reduce_dpq_dpk_std_kernel<T, 64><<<nf * 1024, 64, 0, stream>>>(
                reinterpret_cast<const T*>(dqf.data_ptr<PtrT>()),
                reinterpret_cast<const T*>(dkf.data_ptr<PtrT>()),
                dpq_f.data_ptr<float>(), dpk_f.data_ptr<float>(),
                static_cast<int>(B * nh_f * nw_f), nf, 1024);
        }
    };
    const bool bf16 = dg.scalar_type() == torch::kBFloat16;
    if (bf16 && qk_norm) {
        launch_bwd(__nv_bfloat16{}, at::BFloat16{}, std::true_type{});
    } else if (bf16) {
        launch_bwd(__nv_bfloat16{}, at::BFloat16{}, std::false_type{});
    } else if (qk_norm) {
        launch_bwd(__half{}, at::Half{}, std::true_type{});
    } else {
        launch_bwd(__half{}, at::Half{}, std::false_type{});
    }
    dgain = qgain_p != nullptr ? dgain_part.sum(0) : torch::empty({0}, fopts);
    return {dqkvg, dpq_n, dpk_n, dpq_f, dpk_f, dgain};
}

// Compact shifted W32 pack fwd -> returns 13 tensors:
// (q_n, k_n, v_n, q_c, k_c, v_c, q_e, k_e, v_e, q_i, k_i, v_i, gate_out)
std::vector<torch::Tensor> bifocal_pack_w32compact_fwd(
    const torch::Tensor& qkvg,
    const torch::Tensor& pq_n, const torch::Tensor& pk_n,
    const torch::Tensor& pq_f, const torch::Tensor& pk_f,
    int64_t n_near, int64_t near_shift, bool qk_norm, const c10::optional<torch::Tensor>& q_gain) {
    const c10::cuda::CUDAGuard device_guard(qkvg.device());
    auto qkvg_c = qkvg.contiguous();
    auto pqn_c = pq_n.contiguous(), pkn_c = pk_n.contiguous();
    auto pqf_c = pq_f.contiguous(), pkf_c = pk_f.contiguous();
    int B = qkvg_c.size(0), H = qkvg_c.size(1), W = qkvg_c.size(2);
    TORCH_CHECK(H >= 64 && W >= 64 && (H % 32 == 0) && (W % 32 == 0), "compact shifted W32 requires H,W>=64 and %32==0");
    const int nht = static_cast<int>(qkvg_c.size(3) / 112);
    TORCH_CHECK(qkvg_c.size(3) == 112 * nht && (nht == 2 || nht == 4 || nht == 6), "qkvg width must be 112 * heads (2, 4 or 6)");
    int nn = static_cast<int>(n_near), nf = nht - nn;
    TORCH_CHECK(nf > 0, "compact shifted W32 requires n_far > 0");
    const float* qgain_p = nullptr;
    torch::Tensor qgain_c;
    if (q_gain.has_value() && q_gain->defined()) {
        TORCH_CHECK(qk_norm, "q_gain needs qk_norm");
        qgain_c = q_gain->to(torch::kFloat32).contiguous();
        TORCH_CHECK(qgain_c.numel() == nht && qgain_c.device() == qkvg.device(), "q_gain must be [heads] on the qkvg device");
        qgain_p = qgain_c.data_ptr<float>();
    }

    int pt_n, pb_n, pl_n, pr_n;
    window_pad_host(H, 8, static_cast<int>(near_shift), pt_n, pb_n);
    window_pad_host(W, 8, static_cast<int>(near_shift), pl_n, pr_n);
    int nh_n = (H + pt_n + pb_n) / 8, nw_n = (W + pl_n + pr_n) / 8;

    int nh_f = H / 32 + 1, nw_f = W / 32 + 1;
    int n_e = 2 * (nh_f - 2) + 2 * (nw_f - 2);
    int n_i = (nh_f - 2) * (nw_f - 2);

    auto opts = qkvg_c.options();
    auto q_n = torch::empty({B * nh_n * nw_n, nn, 64, 32}, opts);
    auto k_n = torch::empty({B * nh_n * nw_n, nn, 64, 32}, opts);
    auto v_n = torch::empty({B * nh_n * nw_n, nn, 64, 32}, opts);
    auto q_c = torch::empty({B * 4, nf, 256, 32}, opts);
    auto k_c = torch::empty({B * 4, nf, 1024, 32}, opts);
    auto v_c = torch::empty({B * 4, nf, 1024, 32}, opts);
    auto q_e = torch::empty({B * n_e, nf, 512, 32}, opts);
    auto k_e = torch::empty({B * n_e, nf, 1024, 32}, opts);
    auto v_e = torch::empty({B * n_e, nf, 1024, 32}, opts);
    auto q_i = torch::empty({B * n_i, nf, 1024, 32}, opts);
    auto k_i = torch::empty({B * n_i, nf, 1024, 32}, opts);
    auto v_i = torch::empty({B * n_i, nf, 1024, 32}, opts);
    auto gate_out = torch::empty({B, H, W, 32 * nht}, opts);

    auto stream = at::cuda::getCurrentCUDAStream();
    auto launch = [&](auto dummy_t, auto dummy_pt, auto qkn_c) {
        using T = decltype(dummy_t);
        using PtrT = decltype(dummy_pt);
        constexpr bool QKN = decltype(qkn_c)::value;
        // smem8 kernels take 4 or 6 heads; FR tiny (2 heads) uses the generic kernels.
        if (nht == 4 || nht == 6) {
            const int64_t strips = static_cast<int64_t>(B) * H * (W >> 3);
            with_heads(nht, [&](auto h) {
                w32compact_smem8_fwd_kernel<T, decltype(h)::value, QKN><<<strips, 256, 0, stream>>>(
                    reinterpret_cast<const T*>(qkvg_c.data_ptr<PtrT>()),
                    pqn_c.data_ptr<float>(), pkn_c.data_ptr<float>(),
                    pqf_c.data_ptr<float>(), pkf_c.data_ptr<float>(),
                    reinterpret_cast<T*>(q_n.data_ptr<PtrT>()),
                    reinterpret_cast<T*>(k_n.data_ptr<PtrT>()),
                    reinterpret_cast<T*>(v_n.data_ptr<PtrT>()),
                    reinterpret_cast<T*>(q_c.data_ptr<PtrT>()),
                    reinterpret_cast<T*>(k_c.data_ptr<PtrT>()),
                    reinterpret_cast<T*>(v_c.data_ptr<PtrT>()),
                    reinterpret_cast<T*>(q_e.data_ptr<PtrT>()),
                    reinterpret_cast<T*>(k_e.data_ptr<PtrT>()),
                    reinterpret_cast<T*>(v_e.data_ptr<PtrT>()),
                    reinterpret_cast<T*>(q_i.data_ptr<PtrT>()),
                    reinterpret_cast<T*>(k_i.data_ptr<PtrT>()),
                    reinterpret_cast<T*>(v_i.data_ptr<PtrT>()),
                    reinterpret_cast<T*>(gate_out.data_ptr<PtrT>()),
                    B, H, W, nn, nf, pt_n, pb_n, pl_n, pr_n, nh_n, nw_n, nh_f, nw_f, n_e, n_i, qkn_mean_factor(static_cast<int64_t>(B) * H * W, nht), qgain_p);
            });
        } else {
            const T* qkvg_p = reinterpret_cast<const T*>(qkvg_c.data_ptr<PtrT>());
            int64_t nn_tot = static_cast<int64_t>(B) * nh_n * nw_n * nn * 64 * 4;
            pack_window_qkv_fwd_kernel<T, QKN><<<(nn_tot + 255) / 256, 256, 0, stream>>>(
                qkvg_p, pqn_c.data_ptr<float>(), pkn_c.data_ptr<float>(),
                reinterpret_cast<T*>(q_n.data_ptr<PtrT>()),
                reinterpret_cast<T*>(k_n.data_ptr<PtrT>()),
                reinterpret_cast<T*>(v_n.data_ptr<PtrT>()),
                B, H, W, 8, pt_n, pb_n, pl_n, pr_n, nh_n, nw_n, 0, nn, nht, qkn_mean_factor(static_cast<int64_t>(B) * H * W, nht), qgain_p);
            // 3 compact buckets: Q + KV
            auto launch_bucket = [&](int bkt, int n_u, int qlen, torch::Tensor& qb, torch::Tensor& kb, torch::Tensor& vb) {
                int64_t nq = static_cast<int64_t>(B) * n_u * nf * qlen * 4;
                pack_w32compact_q_kernel<T, QKN><<<(nq + 255) / 256, 256, 0, stream>>>(
                    qkvg_p, pqf_c.data_ptr<float>(), reinterpret_cast<T*>(qb.data_ptr<PtrT>()),
                    B, H, W, nh_f, nw_f, nn, nf, bkt, n_u, qlen, nht, qkn_mean_factor(static_cast<int64_t>(B) * H * W, nht), qgain_p);
                int64_t nkv = static_cast<int64_t>(B) * n_u * nf * 1024 * 4;
                pack_w32compact_kv_kernel<T, QKN><<<(nkv + 255) / 256, 256, 0, stream>>>(
                    qkvg_p, pkf_c.data_ptr<float>(),
                    reinterpret_cast<T*>(kb.data_ptr<PtrT>()),
                    reinterpret_cast<T*>(vb.data_ptr<PtrT>()),
                    B, H, W, nh_f, nw_f, nn, nf, bkt, n_u, nht, qkn_mean_factor(static_cast<int64_t>(B) * H * W, nht));
            };
            launch_bucket(0, 4, 256, q_c, k_c, v_c);
            launch_bucket(1, n_e, 512, q_e, k_e, v_e);
            launch_bucket(2, n_i, 1024, q_i, k_i, v_i);
            int64_t npix = static_cast<int64_t>(B) * H * W;
            copy_gate_from_qkvg_kernel<T><<<(npix * 4 * nht + 255) / 256, 256, 0, stream>>>(
                qkvg_p, reinterpret_cast<T*>(gate_out.data_ptr<PtrT>()), npix, nht);
        }
    };
    const bool bf16 = qkvg_c.scalar_type() == torch::kBFloat16;
    if (bf16 && qk_norm) {
        launch(__nv_bfloat16{}, at::BFloat16{}, std::true_type{});
    } else if (bf16) {
        launch(__nv_bfloat16{}, at::BFloat16{}, std::false_type{});
    } else if (qk_norm) {
        launch(__half{}, at::Half{}, std::true_type{});
    } else {
        launch(__half{}, at::Half{}, std::false_type{});
    }
    return {q_n, k_n, v_n, q_c, k_c, v_c, q_e, k_e, v_e, q_i, k_i, v_i, gate_out};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
bifocal_pack_w32compact_bwd(
    const torch::Tensor& dq_n, const torch::Tensor& dk_n, const torch::Tensor& dv_n,
    const torch::Tensor& dq_c, const torch::Tensor& dk_c, const torch::Tensor& dv_c,
    const torch::Tensor& dq_e, const torch::Tensor& dk_e, const torch::Tensor& dv_e,
    const torch::Tensor& dq_i, const torch::Tensor& dk_i, const torch::Tensor& dv_i,
    const torch::Tensor& dgate,
    int64_t B, int64_t H, int64_t W,
    int64_t n_near, int64_t near_shift,
    const torch::Tensor& qkvg, bool qk_norm, const c10::optional<torch::Tensor>& q_gain) {
    const c10::cuda::CUDAGuard device_guard(dgate.device());
    auto dqn = dq_n.contiguous(), dkn = dk_n.contiguous(), dvn = dv_n.contiguous();
    auto dqc = dq_c.contiguous(), dkc = dk_c.contiguous(), dvc = dv_c.contiguous();
    auto dqe = dq_e.contiguous(), dke = dk_e.contiguous(), dve = dv_e.contiguous();
    auto dqi = dq_i.contiguous(), dki = dk_i.contiguous(), dvi = dv_i.contiguous();
    auto dg = dgate.contiguous();
    const int nht = static_cast<int>(dg.size(3) / 32);
    int nn = static_cast<int>(n_near), nf = nht - nn;
    const float* qgain_p = nullptr;
    torch::Tensor qgain_c;
    if (q_gain.has_value() && q_gain->defined()) {
        TORCH_CHECK(qk_norm, "q_gain needs qk_norm");
        qgain_c = q_gain->to(torch::kFloat32).contiguous();
        TORCH_CHECK(qgain_c.numel() == nht && qgain_c.device() == dgate.device(), "q_gain must be [heads] on the qkvg device");
        qgain_p = qgain_c.data_ptr<float>();
    }
    torch::Tensor qkvg_r;
    if (qk_norm) {
        qkvg_r = qkvg.contiguous();
        TORCH_CHECK(qkvg_r.scalar_type() == dg.scalar_type() && qkvg_r.dim() == 4 && qkvg_r.size(0) == B &&
                        qkvg_r.size(1) == H && qkvg_r.size(2) == W && qkvg_r.size(3) == 112 * nht,
                    "qk_norm backward needs the pre-norm qkvg [B, H, W, 112 * heads]");
    }

    int pt_n, pb_n, pl_n, pr_n;
    window_pad_host(H, 8, static_cast<int>(near_shift), pt_n, pb_n);
    window_pad_host(W, 8, static_cast<int>(near_shift), pl_n, pr_n);
    int nh_n = (H + pt_n + pb_n) / 8, nw_n = (W + pl_n + pr_n) / 8;

    int nh_f = H / 32 + 1, nw_f = W / 32 + 1;
    int n_e = 2 * (nh_f - 2) + 2 * (nw_f - 2);
    int n_i = (nh_f - 2) * (nw_f - 2);

    auto dqkvg = torch::empty({B, H, W, 112 * nht}, dg.options());
    auto fopts = dg.options().dtype(torch::kFloat32);
    auto dpq_n = torch::empty({nn, 64, 8}, fopts);
    auto dpk_n = torch::empty({nn, 64, 8}, fopts);
    auto dpq_f = torch::empty({nf, 1024, 8}, fopts);
    auto dpk_f = torch::empty({nf, 1024, 8}, fopts);

    torch::Tensor dgain_part, dgain;
    if (qgain_p != nullptr) dgain_part = torch::empty({B * H * W, nht}, fopts);
    float* dgp = qgain_p != nullptr ? dgain_part.data_ptr<float>() : nullptr;

    auto stream = at::cuda::getCurrentCUDAStream();
    auto launch = [&](auto dummy_t, auto dummy_pt, auto qkn_c) {
        using T = decltype(dummy_t);
        using PtrT = decltype(dummy_pt);
        constexpr bool QKN = decltype(qkn_c)::value;
        const T* qkvg_p = QKN ? reinterpret_cast<const T*>(qkvg_r.data_ptr<PtrT>()) : nullptr;
        // smem8 kernels take 4 or 6 heads; FR tiny (2 heads) uses the generic kernels.
        if (nht == 4 || nht == 6) {
            const int64_t strips = static_cast<int64_t>(B) * H * (W >> 3);
            with_heads(nht, [&](auto h) {
                w32compact_smem8_bwd_kernel<T, decltype(h)::value, QKN><<<strips, 256, 0, stream>>>(
                    reinterpret_cast<const T*>(dqn.data_ptr<PtrT>()),
                    reinterpret_cast<const T*>(dkn.data_ptr<PtrT>()),
                    reinterpret_cast<const T*>(dvn.data_ptr<PtrT>()),
                    reinterpret_cast<const T*>(dqc.data_ptr<PtrT>()),
                    reinterpret_cast<const T*>(dkc.data_ptr<PtrT>()),
                    reinterpret_cast<const T*>(dvc.data_ptr<PtrT>()),
                    reinterpret_cast<const T*>(dqe.data_ptr<PtrT>()),
                    reinterpret_cast<const T*>(dke.data_ptr<PtrT>()),
                    reinterpret_cast<const T*>(dve.data_ptr<PtrT>()),
                    reinterpret_cast<const T*>(dqi.data_ptr<PtrT>()),
                    reinterpret_cast<const T*>(dki.data_ptr<PtrT>()),
                    reinterpret_cast<const T*>(dvi.data_ptr<PtrT>()),
                    reinterpret_cast<const T*>(dg.data_ptr<PtrT>()),
                    reinterpret_cast<T*>(dqkvg.data_ptr<PtrT>()), qkvg_p,
                    B, H, W, nn, nf, pt_n, pb_n, pl_n, pr_n, nh_n, nw_n, nh_f, nw_f, n_e, n_i, qkn_mean_factor(static_cast<int64_t>(B) * H * W, nht),
                    qgain_p, dgp);
            });
            reduce_dpq_dpk_std_kernel<T, 256><<<nn * 64, 256, 0, stream>>>(
                reinterpret_cast<const T*>(dqn.data_ptr<PtrT>()),
                reinterpret_cast<const T*>(dkn.data_ptr<PtrT>()),
                dpq_n.data_ptr<float>(), dpk_n.data_ptr<float>(),
                static_cast<int>(B * nh_n * nw_n), nn, 64);
            int tot_f = nf * 1024 * 8;
            reduce_dpq_dpk_w32compact_kernel<T><<<(tot_f + 255) / 256, 256, 0, stream>>>(
                reinterpret_cast<const T*>(dqc.data_ptr<PtrT>()),
                reinterpret_cast<const T*>(dkc.data_ptr<PtrT>()),
                reinterpret_cast<const T*>(dqe.data_ptr<PtrT>()),
                reinterpret_cast<const T*>(dke.data_ptr<PtrT>()),
                reinterpret_cast<const T*>(dqi.data_ptr<PtrT>()),
                reinterpret_cast<const T*>(dki.data_ptr<PtrT>()),
                dpq_f.data_ptr<float>(), dpk_f.data_ptr<float>(),
                static_cast<int>(B), nf, nh_f, nw_f, n_e, n_i);
        } else {
            int64_t n_dq = B * H * W * (QKN ? 16 : 14) * nht;
            bifocal_pack_w32compact_bwd_dqkvg_kernel<T, QKN><<<(n_dq + 255) / 256, 256, 0, stream>>>(
                reinterpret_cast<const T*>(dqn.data_ptr<PtrT>()),
                reinterpret_cast<const T*>(dkn.data_ptr<PtrT>()),
                reinterpret_cast<const T*>(dvn.data_ptr<PtrT>()),
                reinterpret_cast<const T*>(dqc.data_ptr<PtrT>()),
                reinterpret_cast<const T*>(dkc.data_ptr<PtrT>()),
                reinterpret_cast<const T*>(dvc.data_ptr<PtrT>()),
                reinterpret_cast<const T*>(dqe.data_ptr<PtrT>()),
                reinterpret_cast<const T*>(dke.data_ptr<PtrT>()),
                reinterpret_cast<const T*>(dve.data_ptr<PtrT>()),
                reinterpret_cast<const T*>(dqi.data_ptr<PtrT>()),
                reinterpret_cast<const T*>(dki.data_ptr<PtrT>()),
                reinterpret_cast<const T*>(dvi.data_ptr<PtrT>()),
                reinterpret_cast<const T*>(dg.data_ptr<PtrT>()),
                reinterpret_cast<T*>(dqkvg.data_ptr<PtrT>()),
                B, H, W, nn, nf, pt_n, pb_n, pl_n, pr_n, nh_n, nw_n, nh_f, nw_f, n_e, n_i, qkvg_p, nht, qkn_mean_factor(static_cast<int64_t>(B) * H * W, nht),
                qgain_p, dgp);
            reduce_dpq_dpk_std_kernel<T, 256><<<nn * 64, 256, 0, stream>>>(
                reinterpret_cast<const T*>(dqn.data_ptr<PtrT>()),
                reinterpret_cast<const T*>(dkn.data_ptr<PtrT>()),
                dpq_n.data_ptr<float>(), dpk_n.data_ptr<float>(),
                static_cast<int>(B * nh_n * nw_n), nn, 64);
            int tot_f = nf * 1024 * 8;
            reduce_dpq_dpk_w32compact_kernel<T><<<(tot_f + 255) / 256, 256, 0, stream>>>(
                reinterpret_cast<const T*>(dqc.data_ptr<PtrT>()),
                reinterpret_cast<const T*>(dkc.data_ptr<PtrT>()),
                reinterpret_cast<const T*>(dqe.data_ptr<PtrT>()),
                reinterpret_cast<const T*>(dke.data_ptr<PtrT>()),
                reinterpret_cast<const T*>(dqi.data_ptr<PtrT>()),
                reinterpret_cast<const T*>(dki.data_ptr<PtrT>()),
                dpq_f.data_ptr<float>(), dpk_f.data_ptr<float>(),
                static_cast<int>(B), nf, nh_f, nw_f, n_e, n_i);
        }
    };
    const bool bf16 = dg.scalar_type() == torch::kBFloat16;
    if (bf16 && qk_norm) {
        launch(__nv_bfloat16{}, at::BFloat16{}, std::true_type{});
    } else if (bf16) {
        launch(__nv_bfloat16{}, at::BFloat16{}, std::false_type{});
    } else if (qk_norm) {
        launch(__half{}, at::Half{}, std::true_type{});
    } else {
        launch(__half{}, at::Half{}, std::false_type{});
    }
    dgain = qgain_p != nullptr ? dgain_part.sum(0) : torch::empty({0}, fopts);
    return {dqkvg, dpq_n, dpk_n, dpq_f, dpk_f, dgain};
}

torch::Tensor bifocal_unpack_gate_std_fwd(
    const torch::Tensor& o_near, const torch::Tensor& o_far, const torch::Tensor& gate,
    int64_t n_near, int64_t near_shift, int64_t far_shift) {
    const c10::cuda::CUDAGuard device_guard(gate.device());
    auto on = o_near.contiguous(), of = o_far.contiguous(), g = gate.contiguous();
    int B = g.size(0), H = g.size(1), W = g.size(2);
    const int nht = static_cast<int>(g.size(3) / 32);
    int nn = static_cast<int>(n_near), nf = nht - nn;

    int pt_n, pb_n, pl_n, pr_n;
    window_pad_host(H, 8, static_cast<int>(near_shift), pt_n, pb_n);
    window_pad_host(W, 8, static_cast<int>(near_shift), pl_n, pr_n);
    int nh_n = (H + pt_n + pb_n) / 8, nw_n = (W + pl_n + pr_n) / 8;

    int pt_f = 0, pb_f = 0, pl_f = 0, pr_f = 0, nh_f = 0, nw_f = 0;
    if (nf > 0) {
        window_pad_host(H, 32, static_cast<int>(far_shift), pt_f, pb_f);
        window_pad_host(W, 32, static_cast<int>(far_shift), pl_f, pr_f);
        nh_f = (H + pt_f + pb_f) / 32;
        nw_f = (W + pl_f + pr_f) / 32;
    }

    auto out = torch::empty_like(g);
    int64_t n = static_cast<int64_t>(B) * H * W * 4 * nht;
    auto stream = at::cuda::getCurrentCUDAStream();
    auto launch = [&](auto dummy_t, auto dummy_pt) {
        using T = decltype(dummy_t);
        using PtrT = decltype(dummy_pt);
        if ((nht == 4 || nht == 6) && (W & 7) == 0) {
            const int64_t strips = static_cast<int64_t>(B) * H * (W >> 3);
            with_heads(nht, [&](auto h) {
                unpack_gate_std_smem8_fwd_kernel<T, decltype(h)::value><<<strips, 32 * decltype(h)::value, 0, stream>>>(
                    reinterpret_cast<const T*>(on.data_ptr<PtrT>()),
                    nf > 0 ? reinterpret_cast<const T*>(of.data_ptr<PtrT>()) : nullptr,
                    reinterpret_cast<const T*>(g.data_ptr<PtrT>()),
                    reinterpret_cast<T*>(out.data_ptr<PtrT>()),
                    B, H, W, nn, nf, pt_n, pl_n, nh_n, nw_n, pt_f, pl_f, nh_f, nw_f);
            });
        } else {
            int64_t n = static_cast<int64_t>(B) * H * W * 4 * nht;
            bifocal_unpack_gate_std_fwd_kernel<T><<<(n + 255) / 256, 256, 0, stream>>>(
                reinterpret_cast<const T*>(on.data_ptr<PtrT>()),
                nf > 0 ? reinterpret_cast<const T*>(of.data_ptr<PtrT>()) : nullptr,
                reinterpret_cast<const T*>(g.data_ptr<PtrT>()),
                reinterpret_cast<T*>(out.data_ptr<PtrT>()),
                B, H, W, nn, nf, pt_n, pl_n, nh_n, nw_n, pt_f, pl_f, nh_f, nw_f, nht);
        }
    };
    if (g.scalar_type() == torch::kBFloat16) {
        launch(__nv_bfloat16{}, at::BFloat16{});
    } else {
        launch(__half{}, at::Half{});
    }
    return out;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> bifocal_unpack_gate_std_bwd(
    const torch::Tensor& dgated,
    const torch::Tensor& o_near, const torch::Tensor& o_far, const torch::Tensor& gate,
    int64_t n_near, int64_t near_shift, int64_t far_shift) {
    const c10::cuda::CUDAGuard device_guard(gate.device());
    auto dq = dgated.contiguous(), on = o_near.contiguous(), of = o_far.contiguous(), g = gate.contiguous();
    int B = g.size(0), H = g.size(1), W = g.size(2);
    const int nht = static_cast<int>(g.size(3) / 32);
    int nn = static_cast<int>(n_near), nf = nht - nn;

    int pt_n, pb_n, pl_n, pr_n;
    window_pad_host(H, 8, static_cast<int>(near_shift), pt_n, pb_n);
    window_pad_host(W, 8, static_cast<int>(near_shift), pl_n, pr_n);
    int nh_n = (H + pt_n + pb_n) / 8, nw_n = (W + pl_n + pr_n) / 8;
    bool near_pad = (pt_n || pb_n || pl_n || pr_n);

    int pt_f = 0, pb_f = 0, pl_f = 0, pr_f = 0, nh_f = 0, nw_f = 0;
    bool far_pad = false;
    if (nf > 0) {
        window_pad_host(H, 32, static_cast<int>(far_shift), pt_f, pb_f);
        window_pad_host(W, 32, static_cast<int>(far_shift), pl_f, pr_f);
        nh_f = (H + pt_f + pb_f) / 32;
        nw_f = (W + pl_f + pr_f) / 32;
        far_pad = (pt_f || pb_f || pl_f || pr_f);
    }

    auto dgate = torch::empty_like(g);
    auto do_near = torch::empty_like(on);
    auto do_far = torch::empty_like(of);
    auto stream = at::cuda::getCurrentCUDAStream();

    auto launch = [&](auto dummy_t, auto dummy_pt) {
        using T = decltype(dummy_t);
        using PtrT = decltype(dummy_pt);
        int64_t n_pix = static_cast<int64_t>(B) * H * W * 4 * nht;
        unpack_gate_bwd_dgate_std_kernel<T><<<(n_pix + 255) / 256, 256, 0, stream>>>(
            reinterpret_cast<const T*>(dq.data_ptr<PtrT>()),
            reinterpret_cast<const T*>(on.data_ptr<PtrT>()),
            nf > 0 ? reinterpret_cast<const T*>(of.data_ptr<PtrT>()) : nullptr,
            reinterpret_cast<const T*>(g.data_ptr<PtrT>()),
            reinterpret_cast<T*>(dgate.data_ptr<PtrT>()),
            near_pad ? nullptr : reinterpret_cast<T*>(do_near.data_ptr<PtrT>()),
            (nf == 0 || far_pad) ? nullptr : reinterpret_cast<T*>(do_far.data_ptr<PtrT>()),
            B, H, W, nn, nf, pt_n, pl_n, nh_n, nw_n, pt_f, pl_f, nh_f, nw_f, nht);
        if (near_pad) {
            int64_t n_w = static_cast<int64_t>(B) * nh_n * nw_n * nn * 64 * 4;
            unpack_gate_bwd_padded_do_kernel<T><<<(n_w + 255) / 256, 256, 0, stream>>>(
                reinterpret_cast<const T*>(dq.data_ptr<PtrT>()),
                reinterpret_cast<const T*>(g.data_ptr<PtrT>()),
                reinterpret_cast<T*>(do_near.data_ptr<PtrT>()),
                B, H, W, 8, pt_n, pl_n, nh_n, nw_n, 0, nn, nht);
        }
        if (nf > 0 && far_pad) {
            int64_t n_w = static_cast<int64_t>(B) * nh_f * nw_f * nf * 1024 * 4;
            unpack_gate_bwd_padded_do_kernel<T><<<(n_w + 255) / 256, 256, 0, stream>>>(
                reinterpret_cast<const T*>(dq.data_ptr<PtrT>()),
                reinterpret_cast<const T*>(g.data_ptr<PtrT>()),
                reinterpret_cast<T*>(do_far.data_ptr<PtrT>()),
                B, H, W, 32, pt_f, pl_f, nh_f, nw_f, nn, nf, nht);
        }
    };
    if (g.scalar_type() == torch::kBFloat16) {
        launch(__nv_bfloat16{}, at::BFloat16{});
    } else {
        launch(__half{}, at::Half{});
    }
    return {do_near, do_far, dgate};
}

torch::Tensor bifocal_unpack_gate_w32compact_fwd(
    const torch::Tensor& o_near,
    const torch::Tensor& o_c, const torch::Tensor& o_e, const torch::Tensor& o_i,
    const torch::Tensor& gate,
    int64_t n_near, int64_t near_shift) {
    const c10::cuda::CUDAGuard device_guard(gate.device());
    auto on = o_near.contiguous(), oc = o_c.contiguous(), oe = o_e.contiguous(), oi = o_i.contiguous();
    auto g = gate.contiguous();
    int B = g.size(0), H = g.size(1), W = g.size(2);
    const int nht = static_cast<int>(g.size(3) / 32);
    int nn = static_cast<int>(n_near), nf = nht - nn;

    int pt_n, pb_n, pl_n, pr_n;
    window_pad_host(H, 8, static_cast<int>(near_shift), pt_n, pb_n);
    window_pad_host(W, 8, static_cast<int>(near_shift), pl_n, pr_n);
    int nh_n = (H + pt_n + pb_n) / 8, nw_n = (W + pl_n + pr_n) / 8;
    int nh_f = H / 32 + 1, nw_f = W / 32 + 1;
    int n_e = 2 * (nh_f - 2) + 2 * (nw_f - 2);
    int n_i = (nh_f - 2) * (nw_f - 2);

    auto out = torch::empty_like(g);
    int64_t n = static_cast<int64_t>(B) * H * W * 4 * nht;
    auto stream = at::cuda::getCurrentCUDAStream();
    const int64_t strips = static_cast<int64_t>(B) * H * (W >> 3);
    auto launch = [&](auto dummy_t, auto dummy_pt) {
        using T = decltype(dummy_t);
        using PtrT = decltype(dummy_pt);
        // smem8 kernel takes 4 or 6 heads; FR tiny (2 heads) uses the generic kernel.
        if (nht == 4 || nht == 6) {
            with_heads(nht, [&](auto h) {
                unpack_gate_w32compact_smem8_fwd_kernel<T, decltype(h)::value><<<strips, 32 * decltype(h)::value, 0, stream>>>(
                    reinterpret_cast<const T*>(on.data_ptr<PtrT>()),
                    reinterpret_cast<const T*>(oc.data_ptr<PtrT>()),
                    reinterpret_cast<const T*>(oe.data_ptr<PtrT>()),
                    reinterpret_cast<const T*>(oi.data_ptr<PtrT>()),
                    reinterpret_cast<const T*>(g.data_ptr<PtrT>()),
                    reinterpret_cast<T*>(out.data_ptr<PtrT>()),
                    B, H, W, nn, nf, pt_n, pl_n, nh_n, nw_n, nh_f, nw_f, n_e, n_i);
            });
        } else {
            bifocal_unpack_gate_w32compact_fwd_kernel<T><<<(n + 255) / 256, 256, 0, stream>>>(
                reinterpret_cast<const T*>(on.data_ptr<PtrT>()),
                reinterpret_cast<const T*>(oc.data_ptr<PtrT>()),
                reinterpret_cast<const T*>(oe.data_ptr<PtrT>()),
                reinterpret_cast<const T*>(oi.data_ptr<PtrT>()),
                reinterpret_cast<const T*>(g.data_ptr<PtrT>()),
                reinterpret_cast<T*>(out.data_ptr<PtrT>()),
                B, H, W, nn, nf, pt_n, pl_n, nh_n, nw_n, nh_f, nw_f, n_e, n_i, nht);
        }
    };
    if (g.scalar_type() == torch::kBFloat16) {
        launch(__nv_bfloat16{}, at::BFloat16{});
    } else {
        launch(__half{}, at::Half{});
    }
    return out;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
bifocal_unpack_gate_w32compact_bwd(
    const torch::Tensor& dgated,
    const torch::Tensor& o_near,
    const torch::Tensor& o_c, const torch::Tensor& o_e, const torch::Tensor& o_i,
    const torch::Tensor& gate,
    int64_t n_near, int64_t near_shift) {
    const c10::cuda::CUDAGuard device_guard(gate.device());
    auto dq = dgated.contiguous(), on = o_near.contiguous();
    auto oc = o_c.contiguous(), oe = o_e.contiguous(), oi = o_i.contiguous();
    auto g = gate.contiguous();
    int B = g.size(0), H = g.size(1), W = g.size(2);
    const int nht = static_cast<int>(g.size(3) / 32);
    int nn = static_cast<int>(n_near), nf = nht - nn;

    int pt_n, pb_n, pl_n, pr_n;
    window_pad_host(H, 8, static_cast<int>(near_shift), pt_n, pb_n);
    window_pad_host(W, 8, static_cast<int>(near_shift), pl_n, pr_n);
    int nh_n = (H + pt_n + pb_n) / 8, nw_n = (W + pl_n + pr_n) / 8;
    bool near_pad = (pt_n || pb_n || pl_n || pr_n);
    int nh_f = H / 32 + 1, nw_f = W / 32 + 1;
    int n_e = 2 * (nh_f - 2) + 2 * (nw_f - 2);
    int n_i = (nh_f - 2) * (nw_f - 2);

    auto dgate = torch::empty_like(g);
    auto do_near = torch::empty_like(on);
    auto do_c = torch::empty_like(oc);
    auto do_e = torch::empty_like(oe);
    auto do_i = torch::empty_like(oi);
    auto stream = at::cuda::getCurrentCUDAStream();

    auto launch = [&](auto dummy_t, auto dummy_pt) {
        using T = decltype(dummy_t);
        using PtrT = decltype(dummy_pt);
        int64_t n_pix = static_cast<int64_t>(B) * H * W * 4 * nht;
        unpack_gate_bwd_w32compact_kernel<T><<<(n_pix + 255) / 256, 256, 0, stream>>>(
            reinterpret_cast<const T*>(dq.data_ptr<PtrT>()),
            reinterpret_cast<const T*>(on.data_ptr<PtrT>()),
            reinterpret_cast<const T*>(oc.data_ptr<PtrT>()),
            reinterpret_cast<const T*>(oe.data_ptr<PtrT>()),
            reinterpret_cast<const T*>(oi.data_ptr<PtrT>()),
            reinterpret_cast<const T*>(g.data_ptr<PtrT>()),
            reinterpret_cast<T*>(dgate.data_ptr<PtrT>()),
            near_pad ? nullptr : reinterpret_cast<T*>(do_near.data_ptr<PtrT>()),
            reinterpret_cast<T*>(do_c.data_ptr<PtrT>()),
            reinterpret_cast<T*>(do_e.data_ptr<PtrT>()),
            reinterpret_cast<T*>(do_i.data_ptr<PtrT>()),
            B, H, W, nn, nf, pt_n, pl_n, nh_n, nw_n, nh_f, nw_f, n_e, n_i, nht);
        if (near_pad) {
            int64_t n_w = static_cast<int64_t>(B) * nh_n * nw_n * nn * 64 * 4;
            unpack_gate_bwd_padded_do_kernel<T><<<(n_w + 255) / 256, 256, 0, stream>>>(
                reinterpret_cast<const T*>(dq.data_ptr<PtrT>()),
                reinterpret_cast<const T*>(g.data_ptr<PtrT>()),
                reinterpret_cast<T*>(do_near.data_ptr<PtrT>()),
                B, H, W, 8, pt_n, pl_n, nh_n, nw_n, 0, nn, nht);
        }
    };
    if (g.scalar_type() == torch::kBFloat16) {
        launch(__nv_bfloat16{}, at::BFloat16{});
    } else {
        launch(__half{}, at::Half{});
    }
    return {do_near, do_c, do_e, do_i, dgate};
}

// Flash-IET Pack + Rotated Fourier Forward/Backward + Unpack+Gate
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
iet_pack_rot_fwd(
    const torch::Tensor& qkvg,
    const torch::Tensor& tile_ids,
    const torch::Tensor& pq_n, const torch::Tensor& pk_n,
    const torch::Tensor& pq_loc, const torch::Tensor& pk_loc,
    const torch::Tensor& cy, const torch::Tensor& sy,
    const torch::Tensor& cx, const torch::Tensor& sx,
    int64_t n_near, int64_t near_shift) {
    const c10::cuda::CUDAGuard device_guard(qkvg.device());
    auto qkvg_c = qkvg.contiguous();
    auto ids_c = tile_ids.contiguous();
    auto pqn_c = pq_n.contiguous(), pkn_c = pk_n.contiguous();
    auto pql_c = pq_loc.contiguous(), pkl_c = pk_loc.contiguous();
    auto cy_c = cy.contiguous(), sy_c = sy.contiguous(), cx_c = cx.contiguous(), sx_c = sx.contiguous();

    int B = qkvg_c.size(0), H = qkvg_c.size(1), W = qkvg_c.size(2);
    const int nht = static_cast<int>(qkvg_c.size(3) / 112);
    int nn = static_cast<int>(n_near), nf = nht - nn;
    int pt_n, pb_n, pl_n, pr_n;
    window_pad_host(H, 8, static_cast<int>(near_shift), pt_n, pb_n);
    window_pad_host(W, 8, static_cast<int>(near_shift), pl_n, pr_n);
    int nh_n = (H + pt_n + pb_n) / 8, nw_n = (W + pl_n + pr_n) / 8;

    int pb_i = (16 - (H % 16)) % 16, pr_i = (16 - (W % 16)) % 16;
    int th = (H + pb_i) / 16, tw = (W + pr_i) / 16, nt = th * tw;

    auto opts = qkvg_c.options();
    auto q_n = torch::empty({B * nh_n * nw_n, nn, 64, 32}, opts);
    auto k_n = torch::empty({B * nh_n * nw_n, nn, 64, 32}, opts);
    auto v_n = torch::empty({B * nh_n * nw_n, nn, 64, 32}, opts);
    auto q_iet = torch::empty({B * nf * nt, 1, 256, 32}, opts);
    auto k_iet = torch::empty({B * nf * nt, 1, 1024, 32}, opts);
    auto v_iet = torch::empty({B * nf * nt, 1, 1024, 32}, opts);
    auto gate_out = torch::empty({B, H, W, 32 * nht}, opts);

    auto stream = at::cuda::getCurrentCUDAStream();
    const bool fast_smem8 = ((W & 7) == 0) && (pb_i == 0) && (pr_i == 0) &&
                            (H > pt_n && H > pb_n && W > pl_n && W > pr_n);
    auto launch = [&](auto dummy_t, auto dummy_pt) {
        using T = decltype(dummy_t);
        using PtrT = decltype(dummy_pt);
        const T* qkvg_p = reinterpret_cast<const T*>(qkvg_c.data_ptr<PtrT>());
        if (fast_smem8) {
            const int64_t strips = static_cast<int64_t>(B) * H * (W >> 3);
            with_heads(nht, [&](auto h) {
                iet_pack_near_q_gate_smem8_fwd_kernel<T, decltype(h)::value><<<strips, 256, 0, stream>>>(
                    qkvg_p, pqn_c.data_ptr<float>(), pkn_c.data_ptr<float>(), pql_c.data_ptr<float>(),
                    reinterpret_cast<T*>(q_n.data_ptr<PtrT>()),
                    reinterpret_cast<T*>(k_n.data_ptr<PtrT>()),
                    reinterpret_cast<T*>(v_n.data_ptr<PtrT>()),
                    reinterpret_cast<T*>(q_iet.data_ptr<PtrT>()),
                    reinterpret_cast<T*>(gate_out.data_ptr<PtrT>()),
                    B, H, W, nn, nf, pt_n, pb_n, pl_n, pr_n, nh_n, nw_n, th, tw);
            });
        } else {
            int64_t nn_tot = static_cast<int64_t>(B) * nh_n * nw_n * nn * 64 * 4;
            pack_window_qkv_fwd_kernel<T><<<(nn_tot + 255) / 256, 256, 0, stream>>>(
                qkvg_p, pqn_c.data_ptr<float>(), pkn_c.data_ptr<float>(),
                reinterpret_cast<T*>(q_n.data_ptr<PtrT>()),
                reinterpret_cast<T*>(k_n.data_ptr<PtrT>()),
                reinterpret_cast<T*>(v_n.data_ptr<PtrT>()),
                B, H, W, 8, pt_n, pb_n, pl_n, pr_n, nh_n, nw_n, 0, nn, nht, 0.f);
            int64_t nqi = static_cast<int64_t>(B) * nf * nt * 256 * 4;
            with_heads(nht, [&](auto h) {
                iet_pack_q_fwd_kernel<T, decltype(h)::value><<<(nqi + 255) / 256, 256, 0, stream>>>(
                    qkvg_p, pql_c.data_ptr<float>(), reinterpret_cast<T*>(q_iet.data_ptr<PtrT>()),
                    B, H, W, pb_i, pr_i, th, tw, nn, nf);
            });
            int64_t npix = static_cast<int64_t>(B) * H * W;
            copy_gate_from_qkvg_kernel<T><<<(npix * 4 * nht + 255) / 256, 256, 0, stream>>>(
                qkvg_p, reinterpret_cast<T*>(gate_out.data_ptr<PtrT>()), npix, nht);
        }
        int64_t nkvi = static_cast<int64_t>(B) * nf * nt * 1024 * 4;
        with_heads(nht, [&](auto h) {
            iet_pack_kv_rot_fwd_kernel<T, decltype(h)::value><<<(nkvi + 255) / 256, 256, 0, stream>>>(
                qkvg_p, ids_c.data_ptr<int64_t>(), pkl_c.data_ptr<float>(),
                cy_c.data_ptr<float>(), sy_c.data_ptr<float>(), cx_c.data_ptr<float>(), sx_c.data_ptr<float>(),
                reinterpret_cast<T*>(k_iet.data_ptr<PtrT>()),
                reinterpret_cast<T*>(v_iet.data_ptr<PtrT>()),
                B, H, W, pb_i, pr_i, th, tw, nn, nf);
        });
    };
    if (qkvg_c.scalar_type() == torch::kBFloat16) {
        launch(__nv_bfloat16{}, at::BFloat16{});
    } else {
        launch(__half{}, at::Half{});
    }
    return {q_n, k_n, v_n, q_iet, k_iet, v_iet, gate_out};
}

std::vector<torch::Tensor> iet_pack_rot_bwd(
    const torch::Tensor& dq_n, const torch::Tensor& dk_n, const torch::Tensor& dv_n,
    const torch::Tensor& dq_iet, const torch::Tensor& dk_iet, const torch::Tensor& dv_iet,
    const torch::Tensor& dgate,
    const torch::Tensor& tile_ids,
    const torch::Tensor& pk_loc,
    const torch::Tensor& cy, const torch::Tensor& sy,
    const torch::Tensor& cx, const torch::Tensor& sx,
    int64_t B, int64_t H, int64_t W,
    int64_t n_near, int64_t near_shift) {
    const c10::cuda::CUDAGuard device_guard(dgate.device());
    auto dqn = dq_n.contiguous(), dkn = dk_n.contiguous(), dvn = dv_n.contiguous();
    auto dqi = dq_iet.contiguous(), dki = dk_iet.contiguous(), dvi = dv_iet.contiguous();
    auto dg = dgate.contiguous(), ids_c = tile_ids.contiguous();
    auto pkl_c = pk_loc.contiguous();
    auto cy_c = cy.contiguous(), sy_c = sy.contiguous(), cx_c = cx.contiguous(), sx_c = sx.contiguous();

    const int nht = static_cast<int>(dg.size(3) / 32);
    int nn = static_cast<int>(n_near), nf = nht - nn;
    int pt_n, pb_n, pl_n, pr_n;
    window_pad_host(H, 8, static_cast<int>(near_shift), pt_n, pb_n);
    window_pad_host(W, 8, static_cast<int>(near_shift), pl_n, pr_n);
    int nh_n = (H + pt_n + pb_n) / 8, nw_n = (W + pl_n + pr_n) / 8;

    int pb_i = (16 - (H % 16)) % 16, pr_i = (16 - (W % 16)) % 16;
    int th = (H + pb_i) / 16, tw = (W + pr_i) / 16, nt = th * tw;

    auto dqkvg = torch::empty({B, H, W, 112 * nht}, dg.options());
    auto fopts = dg.options().dtype(torch::kFloat32);
    auto dpq_n = torch::empty({nn, 64, 8}, fopts);
    auto dpk_n = torch::empty({nn, 64, 8}, fopts);
    auto dpq_loc = torch::empty({nf, 256, 8}, fopts);
    auto dpk_loc = torch::empty({nf, 256, 8}, fopts);
    auto dcy = torch::empty_like(cy_c);
    auto dsy = torch::empty_like(sy_c);
    auto dcx = torch::empty_like(cx_c);
    auto dsx = torch::empty_like(sx_c);
    auto drc_drs = torch::empty({B, nf, nt, 4, 8}, fopts);
    torch::Tensor inv_mask_t;
    uint64_t* inv_mask_ptr = nullptr;

    auto stream = at::cuda::getCurrentCUDAStream();
    if (nt <= 16) {
        inv_mask_t = torch::empty({B * nf * nt}, ids_c.options().dtype(torch::kInt64));
        inv_mask_ptr = reinterpret_cast<uint64_t*>(inv_mask_t.data_ptr<int64_t>());
        int64_t tot_m = B * nf * nt;
        iet_build_inv_mask_kernel<<<(tot_m + 3) / 4, 128, 0, stream>>>(
            ids_c.data_ptr<int64_t>(), inv_mask_ptr, static_cast<int>(B), nf, nt);
    }

    auto launch = [&](auto dummy_t, auto dummy_pt) {
        using T = decltype(dummy_t);
        using PtrT = decltype(dummy_pt);
        if (pb_i == 0 && pr_i == 0 && inv_mask_ptr != nullptr) {
            const bool fast_smem8 = ((W & 7) == 0) && (H > pt_n && H > pb_n && W > pl_n && W > pr_n);
            if (fast_smem8) {
                const int64_t strips = static_cast<int64_t>(B) * H * (W >> 3);
                with_heads(nht, [&](auto h) {
                    iet_bwd_near_q_gate_smem8_kernel<T, decltype(h)::value><<<strips, 256, 0, stream>>>(
                        reinterpret_cast<const T*>(dqn.data_ptr<PtrT>()),
                        reinterpret_cast<const T*>(dkn.data_ptr<PtrT>()),
                        reinterpret_cast<const T*>(dvn.data_ptr<PtrT>()),
                        reinterpret_cast<const T*>(dqi.data_ptr<PtrT>()),
                        reinterpret_cast<const T*>(dg.data_ptr<PtrT>()),
                        reinterpret_cast<T*>(dqkvg.data_ptr<PtrT>()),
                        B, H, W, nn, nf, pt_n, pb_n, pl_n, pr_n, nh_n, nw_n, th, tw);
                });
            } else {
                const int n_slots = 14 * nht - 7 * nf;
                const int64_t n_nqg = B * H * W * n_slots;
                with_heads(nht, [&](auto h) {
                    iet_bwd_near_q_gate_kernel<T, decltype(h)::value><<<(n_nqg + 255) / 256, 256, 0, stream>>>(
                        reinterpret_cast<const T*>(dqn.data_ptr<PtrT>()),
                        reinterpret_cast<const T*>(dkn.data_ptr<PtrT>()),
                        reinterpret_cast<const T*>(dvn.data_ptr<PtrT>()),
                        reinterpret_cast<const T*>(dqi.data_ptr<PtrT>()),
                        reinterpret_cast<const T*>(dg.data_ptr<PtrT>()),
                        reinterpret_cast<T*>(dqkvg.data_ptr<PtrT>()),
                        B, H, W, nn, nf, pt_n, pb_n, pl_n, pr_n, nh_n, nw_n, th, tw);
                });
            }
            const int64_t tot_warps = static_cast<int64_t>(B) * nf * nt * 32;
            with_heads(nht, [&](auto h) {
                iet_bwd_far_kv_coherent_kernel<T, decltype(h)::value><<<(tot_warps + 7) / 8, 256, 0, stream>>>(
                    reinterpret_cast<const T*>(dki.data_ptr<PtrT>()),
                    reinterpret_cast<const T*>(dvi.data_ptr<PtrT>()),
                    inv_mask_ptr,
                    reinterpret_cast<T*>(dqkvg.data_ptr<PtrT>()),
                    B, H, W, nn, nf, th, tw);
            });
        } else {
            int64_t n_dq = B * H * W * 14 * nht;
            with_heads(nht, [&](auto h) {
                iet_pack_rot_bwd_dqkvg_kernel<T, decltype(h)::value><<<(n_dq + 255) / 256, 256, 0, stream>>>(
                    reinterpret_cast<const T*>(dqn.data_ptr<PtrT>()),
                    reinterpret_cast<const T*>(dkn.data_ptr<PtrT>()),
                    reinterpret_cast<const T*>(dvn.data_ptr<PtrT>()),
                    reinterpret_cast<const T*>(dqi.data_ptr<PtrT>()),
                    reinterpret_cast<const T*>(dki.data_ptr<PtrT>()),
                    reinterpret_cast<const T*>(dvi.data_ptr<PtrT>()),
                    ids_c.data_ptr<int64_t>(),
                    inv_mask_ptr,
                    reinterpret_cast<const T*>(dg.data_ptr<PtrT>()),
                    reinterpret_cast<T*>(dqkvg.data_ptr<PtrT>()),
                    B, H, W, nn, nf, pt_n, pb_n, pl_n, pr_n, nh_n, nw_n, pb_i, pr_i, th, tw);
            });
        }
        reduce_dpq_dpk_std_kernel<T, 256><<<nn * 64, 256, 0, stream>>>(
            reinterpret_cast<const T*>(dqn.data_ptr<PtrT>()),
            reinterpret_cast<const T*>(dkn.data_ptr<PtrT>()),
            dpq_n.data_ptr<float>(), dpk_n.data_ptr<float>(),
            static_cast<int>(B * nh_n * nw_n), nn, 64);
        iet_reduce_dpq_dpk_loc_kernel<T><<<nf * 256, 128, 0, stream>>>(
            reinterpret_cast<const T*>(dqi.data_ptr<PtrT>()),
            reinterpret_cast<const T*>(dki.data_ptr<PtrT>()),
            ids_c.data_ptr<int64_t>(),
            cy_c.data_ptr<float>(), sy_c.data_ptr<float>(), cx_c.data_ptr<float>(), sx_c.data_ptr<float>(),
            dpq_loc.data_ptr<float>(), dpk_loc.data_ptr<float>(),
            static_cast<int>(B), nf, th, tw);
        int64_t tot_w = B * nf * nt * 4;
        iet_compute_drc_drs_kernel<T><<<(tot_w + 3) / 4, 128, 0, stream>>>(
            reinterpret_cast<const T*>(dki.data_ptr<PtrT>()),
            pkl_c.data_ptr<float>(), drc_drs.data_ptr<float>(),
            static_cast<int>(B), nf, nt);
        int tot_ax = nf * ((2 * th - 1) + (2 * tw - 1)) * 4;
        iet_reduce_daxis_kernel<<<tot_ax, 256, 0, stream>>>(
            drc_drs.data_ptr<float>(), ids_c.data_ptr<int64_t>(),
            cy_c.data_ptr<float>(), sy_c.data_ptr<float>(), cx_c.data_ptr<float>(), sx_c.data_ptr<float>(),
            dcy.data_ptr<float>(), dsy.data_ptr<float>(), dcx.data_ptr<float>(), dsx.data_ptr<float>(),
            static_cast<int>(B), nf, th, tw);
    };
    if (dg.scalar_type() == torch::kBFloat16) {
        launch(__nv_bfloat16{}, at::BFloat16{});
    } else {
        launch(__half{}, at::Half{});
    }
    return {dqkvg, dpq_n, dpk_n, dpq_loc, dpk_loc, dcy, dsy, dcx, dsx};
}

torch::Tensor iet_unpack_gate_fwd(
    const torch::Tensor& o_near, const torch::Tensor& o_iet, const torch::Tensor& gate,
    int64_t n_near, int64_t near_shift) {
    const c10::cuda::CUDAGuard device_guard(gate.device());
    auto on = o_near.contiguous(), oi = o_iet.contiguous(), g = gate.contiguous();
    int B = g.size(0), H = g.size(1), W = g.size(2);
    const int nht = static_cast<int>(g.size(3) / 32);
    int nn = static_cast<int>(n_near), nf = nht - nn;
    int pt_n, pb_n, pl_n, pr_n;
    window_pad_host(H, 8, static_cast<int>(near_shift), pt_n, pb_n);
    window_pad_host(W, 8, static_cast<int>(near_shift), pl_n, pr_n);
    int nh_n = (H + pt_n + pb_n) / 8, nw_n = (W + pl_n + pr_n) / 8;
    int pb_i = (16 - (H % 16)) % 16, pr_i = (16 - (W % 16)) % 16;
    int th = (H + pb_i) / 16, tw = (W + pr_i) / 16;

    auto out = torch::empty_like(g);
    auto stream = at::cuda::getCurrentCUDAStream();
    auto launch = [&](auto dummy_t, auto dummy_pt) {
        using T = decltype(dummy_t);
        using PtrT = decltype(dummy_pt);
        if ((W & 7) == 0) {
            const int64_t strips = static_cast<int64_t>(B) * H * (W >> 3);
            with_heads(nht, [&](auto h) {
                iet_unpack_gate_smem8_fwd_kernel<T, decltype(h)::value><<<strips, 32 * decltype(h)::value, 0, stream>>>(
                    reinterpret_cast<const T*>(on.data_ptr<PtrT>()),
                    reinterpret_cast<const T*>(oi.data_ptr<PtrT>()),
                    reinterpret_cast<const T*>(g.data_ptr<PtrT>()),
                    reinterpret_cast<T*>(out.data_ptr<PtrT>()),
                    B, H, W, nn, nf, pt_n, pl_n, nh_n, nw_n, th, tw);
            });
        } else {
            int64_t n = static_cast<int64_t>(B) * H * W * 4 * nht;
            with_heads(nht, [&](auto h) {
                iet_unpack_gate_fwd_kernel<T, decltype(h)::value><<<(n + 255) / 256, 256, 0, stream>>>(
                    reinterpret_cast<const T*>(on.data_ptr<PtrT>()),
                    reinterpret_cast<const T*>(oi.data_ptr<PtrT>()),
                    reinterpret_cast<const T*>(g.data_ptr<PtrT>()),
                    reinterpret_cast<T*>(out.data_ptr<PtrT>()),
                    B, H, W, nn, nf, pt_n, pl_n, nh_n, nw_n, th, tw);
            });
        }
    };
    if (g.scalar_type() == torch::kBFloat16) {
        launch(__nv_bfloat16{}, at::BFloat16{});
    } else {
        launch(__half{}, at::Half{});
    }
    return out;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> iet_unpack_gate_bwd(
    const torch::Tensor& dgated,
    const torch::Tensor& o_near, const torch::Tensor& o_iet, const torch::Tensor& gate,
    int64_t n_near, int64_t near_shift) {
    const c10::cuda::CUDAGuard device_guard(gate.device());
    auto dq = dgated.contiguous(), on = o_near.contiguous(), oi = o_iet.contiguous(), g = gate.contiguous();
    int B = g.size(0), H = g.size(1), W = g.size(2);
    const int nht = static_cast<int>(g.size(3) / 32);
    int nn = static_cast<int>(n_near), nf = nht - nn;
    int pt_n, pb_n, pl_n, pr_n;
    window_pad_host(H, 8, static_cast<int>(near_shift), pt_n, pb_n);
    window_pad_host(W, 8, static_cast<int>(near_shift), pl_n, pr_n);
    int nh_n = (H + pt_n + pb_n) / 8, nw_n = (W + pl_n + pr_n) / 8;
    bool near_pad = (pt_n || pb_n || pl_n || pr_n);
    int pb_i = (16 - (H % 16)) % 16, pr_i = (16 - (W % 16)) % 16;
    int th = (H + pb_i) / 16, tw = (W + pr_i) / 16;
    bool iet_pad = (pb_i || pr_i);

    auto dgate = torch::empty_like(g);
    auto do_near = torch::empty_like(on);
    auto do_iet = torch::empty_like(oi);
    auto stream = at::cuda::getCurrentCUDAStream();

    auto launch = [&](auto dummy_t, auto dummy_pt) {
        using T = decltype(dummy_t);
        using PtrT = decltype(dummy_pt);
        int64_t n_pix = static_cast<int64_t>(B) * H * W * 4 * nht;
        with_heads(nht, [&](auto h) {
            iet_unpack_gate_bwd_dgate_kernel<T, decltype(h)::value><<<(n_pix + 255) / 256, 256, 0, stream>>>(
                reinterpret_cast<const T*>(dq.data_ptr<PtrT>()),
                reinterpret_cast<const T*>(on.data_ptr<PtrT>()),
                reinterpret_cast<const T*>(oi.data_ptr<PtrT>()),
                reinterpret_cast<const T*>(g.data_ptr<PtrT>()),
                reinterpret_cast<T*>(dgate.data_ptr<PtrT>()),
                near_pad ? nullptr : reinterpret_cast<T*>(do_near.data_ptr<PtrT>()),
                iet_pad ? nullptr : reinterpret_cast<T*>(do_iet.data_ptr<PtrT>()),
                B, H, W, nn, nf, pt_n, pl_n, nh_n, nw_n, th, tw);
        });
        if (near_pad) {
            int64_t n_w = static_cast<int64_t>(B) * nh_n * nw_n * nn * 64 * 4;
            unpack_gate_bwd_padded_do_kernel<T><<<(n_w + 255) / 256, 256, 0, stream>>>(
                reinterpret_cast<const T*>(dq.data_ptr<PtrT>()),
                reinterpret_cast<const T*>(g.data_ptr<PtrT>()),
                reinterpret_cast<T*>(do_near.data_ptr<PtrT>()),
                B, H, W, 8, pt_n, pl_n, nh_n, nw_n, 0, nn, nht);
        }
        if (iet_pad) {
            int64_t n_i = static_cast<int64_t>(B) * nf * th * tw * 256 * 4;
            with_heads(nht, [&](auto h) {
                iet_unpack_bwd_padded_do_kernel<T, decltype(h)::value><<<(n_i + 255) / 256, 256, 0, stream>>>(
                    reinterpret_cast<const T*>(dq.data_ptr<PtrT>()),
                    reinterpret_cast<const T*>(g.data_ptr<PtrT>()),
                    reinterpret_cast<T*>(do_iet.data_ptr<PtrT>()),
                    B, H, W, th, tw, nn, nf);
            });
        }
    };
    if (g.scalar_type() == torch::kBFloat16) {
        launch(__nv_bfloat16{}, at::BFloat16{});
    } else {
        launch(__half{}, at::Half{});
    }
    return {do_near, do_iet, dgate};
}

torch::Tensor iet_scores_to_masses(const torch::Tensor& scores) {
    const c10::cuda::CUDAGuard device_guard(scores.device());
    auto sc_c = scores.contiguous();
    TORCH_CHECK(sc_c.dim() == 4 && sc_c.size(1) == 256 && sc_c.size(2) == 4 && sc_c.size(3) == 256,
                "iet_scores_to_masses requires [M, 256, 4, 256]");
    int M = static_cast<int>(sc_c.size(0));
    auto masses = torch::empty({M, 4}, sc_c.options().dtype(torch::kFloat32));
    auto stream = at::cuda::getCurrentCUDAStream();
    if (sc_c.scalar_type() == torch::kBFloat16) {
        iet_scores_to_masses_kernel<__nv_bfloat16><<<M, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(sc_c.data_ptr<at::BFloat16>()),
            masses.data_ptr<float>(), M);
    } else if (sc_c.scalar_type() == torch::kHalf) {
        iet_scores_to_masses_kernel<__half><<<M, 256, 0, stream>>>(
            reinterpret_cast<const __half*>(sc_c.data_ptr<at::Half>()),
            masses.data_ptr<float>(), M);
    } else if (sc_c.scalar_type() == torch::kFloat32) {
        iet_scores_to_masses_kernel<float><<<M, 256, 0, stream>>>(
            sc_c.data_ptr<float>(), masses.data_ptr<float>(), M);
    } else {
        TORCH_CHECK(false, "iet_scores_to_masses supports bf16/fp16/fp32");
    }
    return masses;
}

torch::Tensor iet_qk_to_masses(
    const torch::Tensor& q_iet,
    const torch::Tensor& k_iet,
    double scale) {
    const c10::cuda::CUDAGuard device_guard(q_iet.device());
    auto q_c = q_iet.contiguous();
    auto k_c = k_iet.contiguous();
    TORCH_CHECK(q_c.dim() == 3 && q_c.size(1) == 256 && q_c.size(2) == 32,
                "iet_qk_to_masses requires q_iet [M, 256, 32]");
    TORCH_CHECK(k_c.dim() == 3 && k_c.size(0) == q_c.size(0) && k_c.size(1) == 1024 && k_c.size(2) == 32,
                "iet_qk_to_masses requires k_iet [M, 1024, 32]");
    int M = static_cast<int>(q_c.size(0));
    auto masses = torch::empty({M, 4}, q_c.options().dtype(torch::kFloat32));
    auto stream = at::cuda::getCurrentCUDAStream();
    if (q_c.scalar_type() == torch::kBFloat16) {
        iet_qk_to_masses_kernel<__nv_bfloat16><<<M, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(k_c.data_ptr<at::BFloat16>()),
            masses.data_ptr<float>(), M, static_cast<float>(scale));
    } else if (q_c.scalar_type() == torch::kHalf) {
        iet_qk_to_masses_kernel<__half><<<M, 256, 0, stream>>>(
            reinterpret_cast<const __half*>(q_c.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(k_c.data_ptr<at::Half>()),
            masses.data_ptr<float>(), M, static_cast<float>(scale));
    } else {
        TORCH_CHECK(false, "iet_qk_to_masses supports bf16/fp16");
    }
    return masses;
}

std::tuple<torch::Tensor, torch::Tensor> fourier_factors_rect_fwd(
    const torch::Tensor& coords,
    const torch::Tensor& freq,
    const torch::Tensor& a_raw,
    const torch::Tensor& b_raw,
    double amp_gain, double content, double amp_bound) {
    const c10::cuda::CUDAGuard device_guard(freq.device());
    auto co = coords.contiguous().to(torch::kFloat32);
    auto fr = freq.contiguous().to(torch::kFloat32);
    auto ar = a_raw.contiguous().to(torch::kFloat32);
    auto br = b_raw.contiguous().to(torch::kFloat32);
    int H = static_cast<int>(fr.size(0));
    int L = static_cast<int>(co.size(0));
    auto opts = fr.options();
    auto pq = torch::empty({H, L, 8}, opts);
    auto pk = torch::empty({H, L, 8}, opts);
    auto stream = at::cuda::getCurrentCUDAStream();
    float sc = std::sqrt(static_cast<float>(content));
    fourier_factors_rect_fwd_kernel<<<(H * L + 127) / 128, 128, 0, stream>>>(
        co.data_ptr<float>(), fr.data_ptr<float>(), ar.data_ptr<float>(), br.data_ptr<float>(),
        pq.data_ptr<float>(), pk.data_ptr<float>(),
        H, L, static_cast<float>(amp_gain), sc, static_cast<float>(amp_bound));
    return {pq, pk};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> fourier_factors_rect_bwd(
    const torch::Tensor& dpq,
    const torch::Tensor& dpk,
    const torch::Tensor& coords,
    const torch::Tensor& freq,
    const torch::Tensor& a_raw,
    const torch::Tensor& b_raw,
    double amp_gain, double content, double amp_bound) {
    const c10::cuda::CUDAGuard device_guard(freq.device());
    auto gq = dpq.contiguous().to(torch::kFloat32);
    auto gk = dpk.contiguous().to(torch::kFloat32);
    auto co = coords.contiguous().to(torch::kFloat32);
    auto fr = freq.contiguous().to(torch::kFloat32);
    auto ar = a_raw.contiguous().to(torch::kFloat32);
    auto br = b_raw.contiguous().to(torch::kFloat32);
    int H = static_cast<int>(fr.size(0));
    int L = static_cast<int>(co.size(0));
    auto opts = fr.options();
    auto dfreq = torch::empty_like(fr);
    auto da_raw = torch::empty_like(ar);
    auto db_raw = torch::empty_like(br);
    auto stream = at::cuda::getCurrentCUDAStream();
    float sc = std::sqrt(static_cast<float>(content));
    fourier_factors_rect_bwd_kernel<<<H * 4, 128, 0, stream>>>(
        gq.data_ptr<float>(), gk.data_ptr<float>(),
        co.data_ptr<float>(), fr.data_ptr<float>(), ar.data_ptr<float>(), br.data_ptr<float>(),
        dfreq.data_ptr<float>(), da_raw.data_ptr<float>(), db_raw.data_ptr<float>(),
        L, static_cast<float>(amp_gain), sc, static_cast<float>(amp_bound));
    return {dfreq, da_raw, db_raw};
}

// ===========================================================================
// 7. Custom FlashAttention-Style Tensor Core W8 (64x64, D=32) Fwd & Bwd
//    Zero atomics, zero convert_dq, zero register spills (SM80..SM120).
// ===========================================================================
template <typename T>
__device__ __forceinline__ uint32_t w8_pack2_f32(float a, float b);

template <>
__device__ __forceinline__ uint32_t w8_pack2_f32<__nv_bfloat16>(float a, float b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
#else
    Vec2<__nv_bfloat16> v;
    v.v[0] = from_f32<__nv_bfloat16>(a);
    v.v[1] = from_f32<__nv_bfloat16>(b);
    return *reinterpret_cast<const uint32_t*>(&v);
#endif
}

template <>
__device__ __forceinline__ uint32_t w8_pack2_f32<__half>(float a, float b) {
    __half2 v = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
}

template <typename T>
__device__ __forceinline__ uint32_t w8_pack2_t(T a, T b) {
    Vec2<T> v;
    v.v[0] = a;
    v.v[1] = b;
    return *reinterpret_cast<const uint32_t*>(&v);
}

template <typename T>
__global__ void w8_flash_fwd_kernel(
    const T* __restrict__ Q,   // [N, 64, 32]
    const T* __restrict__ K,   // [N, 64, 32]
    const T* __restrict__ V,   // [N, 64, 32]
    T* __restrict__ O,         // [N, 64, 32]
    float* __restrict__ LSE,   // [N, 64]
    int N,
    float scale) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int w = blockIdx.x;
    if (w >= N) return;
    const int tid = threadIdx.x;    // 0..127 (4 warps)
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;      // 0..7
    const int t4 = lane & 3;        // 0..3

    __shared__ __align__(16) T sm_k[64][40];
    __shared__ __align__(16) T sm_vt[32][72];

    const int64_t base = static_cast<int64_t>(w) * (64 * 32);
    const T* qw = Q + base;
    const T* kw = K + base;
    const T* vw = V + base;
    T* ow = O + base;

    // Load K (2 Vec8/thread) and V^T (2 Vec8/thread)
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int idx = tid + it * 128;
        const int r = idx >> 2;
        const int c8 = idx & 3;
        *reinterpret_cast<Vec8<T>*>(&sm_k[r][c8 * 8]) = *reinterpret_cast<const Vec8<T>*>(kw + r * 32 + c8 * 8);
        const Vec8<T> vv = *reinterpret_cast<const Vec8<T>*>(vw + r * 32 + c8 * 8);
        #pragma unroll
        for (int j = 0; j < 8; ++j) sm_vt[c8 * 8 + j][r] = vv.v[j];
    }
    __syncthreads();

    // Load Q[16, 32] into warp registers
    const int r0 = warp * 16 + gid;
    const T* qp0 = qw + r0 * 32;
    const T* qp1 = qw + (r0 + 8) * 32;
    const uint32_t a0_lo = *reinterpret_cast<const uint32_t*>(qp0 + t4 * 2);
    const uint32_t a1_lo = *reinterpret_cast<const uint32_t*>(qp1 + t4 * 2);
    const uint32_t a2_lo = *reinterpret_cast<const uint32_t*>(qp0 + 8 + t4 * 2);
    const uint32_t a3_lo = *reinterpret_cast<const uint32_t*>(qp1 + 8 + t4 * 2);
    const uint32_t a0_hi = *reinterpret_cast<const uint32_t*>(qp0 + 16 + t4 * 2);
    const uint32_t a1_hi = *reinterpret_cast<const uint32_t*>(qp1 + 16 + t4 * 2);
    const uint32_t a2_hi = *reinterpret_cast<const uint32_t*>(qp0 + 24 + t4 * 2);
    const uint32_t a3_hi = *reinterpret_cast<const uint32_t*>(qp1 + 24 + t4 * 2);

    float s[8][4];
    #pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
        const T* kp = &sm_k[nb * 8 + gid][0];
        const uint32_t b0_lo = *reinterpret_cast<const uint32_t*>(kp + t4 * 2);
        const uint32_t b1_lo = *reinterpret_cast<const uint32_t*>(kp + 8 + t4 * 2);
        const uint32_t b0_hi = *reinterpret_cast<const uint32_t*>(kp + 16 + t4 * 2);
        const uint32_t b1_hi = *reinterpret_cast<const uint32_t*>(kp + 24 + t4 * 2);
        s[nb][0] = s[nb][1] = s[nb][2] = s[nb][3] = 0.0f;
        mma_m16n8k16_f32<T>(s[nb][0], s[nb][1], s[nb][2], s[nb][3], a0_lo, a1_lo, a2_lo, a3_lo, b0_lo, b1_lo);
        mma_m16n8k16_f32<T>(s[nb][0], s[nb][1], s[nb][2], s[nb][3], a0_hi, a1_hi, a2_hi, a3_hi, b0_hi, b1_hi);
        s[nb][0] *= scale; s[nb][1] *= scale; s[nb][2] *= scale; s[nb][3] *= scale;
    }

    float m0 = -1e30f, m1 = -1e30f;
    #pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
        m0 = fmaxf(m0, fmaxf(s[nb][0], s[nb][1]));
        m1 = fmaxf(m1, fmaxf(s[nb][2], s[nb][3]));
    }
    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 1));
    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 2));
    m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 1));
    m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 2));

    float l0 = 0.0f, l1 = 0.0f;
    #pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
        s[nb][0] = expf(s[nb][0] - m0); s[nb][1] = expf(s[nb][1] - m0);
        s[nb][2] = expf(s[nb][2] - m1); s[nb][3] = expf(s[nb][3] - m1);
        l0 += s[nb][0] + s[nb][1];
        l1 += s[nb][2] + s[nb][3];
    }
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1); l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1); l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    if (t4 == 0) {
        LSE[static_cast<int64_t>(w) * 64 + r0] = m0 + logf(l0);
        LSE[static_cast<int64_t>(w) * 64 + r0 + 8] = m1 + logf(l1);
    }
    const float inv0 = 1.0f / l0, inv1 = 1.0f / l1;

    uint32_t pr[4][4];
    #pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
        const int n0 = 2 * kb, n1 = 2 * kb + 1;
        pr[kb][0] = w8_pack2_f32<T>(s[n0][0] * inv0, s[n0][1] * inv0);
        pr[kb][1] = w8_pack2_f32<T>(s[n0][2] * inv1, s[n0][3] * inv1);
        pr[kb][2] = w8_pack2_f32<T>(s[n1][0] * inv0, s[n1][1] * inv0);
        pr[kb][3] = w8_pack2_f32<T>(s[n1][2] * inv1, s[n1][3] * inv1);
    }

    #pragma unroll
    for (int db = 0; db < 4; ++db) {
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        #pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
            const T* vp = &sm_vt[db * 8 + gid][kb * 16];
            const uint32_t vb0 = *reinterpret_cast<const uint32_t*>(vp + t4 * 2);
            const uint32_t vb1 = *reinterpret_cast<const uint32_t*>(vp + 8 + t4 * 2);
            mma_m16n8k16_f32<T>(o0, o1, o2, o3, pr[kb][0], pr[kb][1], pr[kb][2], pr[kb][3], vb0, vb1);
        }
        *reinterpret_cast<uint32_t*>(ow + r0 * 32 + db * 8 + t4 * 2) = w8_pack2_f32<T>(o0, o1);
        *reinterpret_cast<uint32_t*>(ow + (r0 + 8) * 32 + db * 8 + t4 * 2) = w8_pack2_f32<T>(o2, o3);
    }
#endif
}

template <typename T>
__global__ void w8_flash_bwd_kernel(
    const T* __restrict__ Q,
    const T* __restrict__ K,
    const T* __restrict__ V,
    const T* __restrict__ O,
    const T* __restrict__ dO,
    const float* __restrict__ LSE,
    T* __restrict__ dQ,
    T* __restrict__ dK,
    T* __restrict__ dV,
    int N,
    float scale) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int w = blockIdx.x;
    if (w >= N) return;
    const int tid = threadIdx.x;    // 0..127 (4 warps)
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int t4 = lane & 3;

    __shared__ __align__(16) T sm_q[64][40];
    __shared__ __align__(16) T sm_k[64][40];
    __shared__ __align__(16) T sm_v[64][40];
    __shared__ __align__(16) T sm_do[64][40];
    __shared__ __align__(16) T sm_pt[64][72];
    __shared__ __align__(16) T sm_dst[64][72];
    __shared__ float sm_D[64];
    __shared__ float sm_lse[64];

    const int64_t base = static_cast<int64_t>(w) * (64 * 32);
    const T* qw = Q + base; const T* kw = K + base; const T* vw = V + base;
    const T* ow = O + base; const T* dow = dO + base;
    T* dqw = dQ + base; T* dkw = dK + base; T* dvw = dV + base;

    if (tid < 64) sm_lse[tid] = LSE[static_cast<int64_t>(w) * 64 + tid];
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int idx = tid + it * 128;
        const int r = idx >> 2;
        const int c8 = idx & 3;
        const int off = r * 32 + c8 * 8;
        *reinterpret_cast<Vec8<T>*>(&sm_q[r][c8 * 8]) = *reinterpret_cast<const Vec8<T>*>(qw + off);
        *reinterpret_cast<Vec8<T>*>(&sm_k[r][c8 * 8]) = *reinterpret_cast<const Vec8<T>*>(kw + off);
        *reinterpret_cast<Vec8<T>*>(&sm_v[r][c8 * 8]) = *reinterpret_cast<const Vec8<T>*>(vw + off);
        const Vec8<T> dov = *reinterpret_cast<const Vec8<T>*>(dow + off);
        const Vec8<T> ov  = *reinterpret_cast<const Vec8<T>*>(ow + off);
        *reinterpret_cast<Vec8<T>*>(&sm_do[r][c8 * 8]) = dov;
        float dot = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) dot += to_f32(dov.v[j]) * to_f32(ov.v[j]);
        dot += __shfl_xor_sync(0xffffffffu, dot, 1);
        dot += __shfl_xor_sync(0xffffffffu, dot, 2);
        if (c8 == 0) sm_D[r] = dot;
    }
    __syncthreads();

    // Phase 1: each warp owns 16 query rows -> compute P, dS, write sm_pt/sm_dst, and emit dQ = dS @ K!
    const int r0 = warp * 16 + gid;
    const int r1 = r0 + 8;
    const float lse0 = sm_lse[r0], lse1 = sm_lse[r1];
    const float D0 = sm_D[r0], D1 = sm_D[r1];

    const T* qp0 = &sm_q[r0][0]; const T* qp1 = &sm_q[r1][0];
    const uint32_t q0_lo = *reinterpret_cast<const uint32_t*>(qp0 + t4 * 2);
    const uint32_t q1_lo = *reinterpret_cast<const uint32_t*>(qp1 + t4 * 2);
    const uint32_t q2_lo = *reinterpret_cast<const uint32_t*>(qp0 + 8 + t4 * 2);
    const uint32_t q3_lo = *reinterpret_cast<const uint32_t*>(qp1 + 8 + t4 * 2);
    const uint32_t q0_hi = *reinterpret_cast<const uint32_t*>(qp0 + 16 + t4 * 2);
    const uint32_t q1_hi = *reinterpret_cast<const uint32_t*>(qp1 + 16 + t4 * 2);
    const uint32_t q2_hi = *reinterpret_cast<const uint32_t*>(qp0 + 24 + t4 * 2);
    const uint32_t q3_hi = *reinterpret_cast<const uint32_t*>(qp1 + 24 + t4 * 2);

    const T* dop0 = &sm_do[r0][0]; const T* dop1 = &sm_do[r1][0];
    const uint32_t do0_lo = *reinterpret_cast<const uint32_t*>(dop0 + t4 * 2);
    const uint32_t do1_lo = *reinterpret_cast<const uint32_t*>(dop1 + t4 * 2);
    const uint32_t do2_lo = *reinterpret_cast<const uint32_t*>(dop0 + 8 + t4 * 2);
    const uint32_t do3_lo = *reinterpret_cast<const uint32_t*>(dop1 + 8 + t4 * 2);
    const uint32_t do0_hi = *reinterpret_cast<const uint32_t*>(dop0 + 16 + t4 * 2);
    const uint32_t do1_hi = *reinterpret_cast<const uint32_t*>(dop1 + 16 + t4 * 2);
    const uint32_t do2_hi = *reinterpret_cast<const uint32_t*>(dop0 + 24 + t4 * 2);
    const uint32_t do3_hi = *reinterpret_cast<const uint32_t*>(dop1 + 24 + t4 * 2);

    uint32_t dsr[4][4];
    #pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int nb = kb * 2 + sub;
            const int kc = nb * 8 + t4 * 2;
            const T* kp = &sm_k[nb * 8 + gid][0];
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            mma_m16n8k16_f32<T>(s0, s1, s2, s3, q0_lo, q1_lo, q2_lo, q3_lo,
                                *reinterpret_cast<const uint32_t*>(kp + t4 * 2),
                                *reinterpret_cast<const uint32_t*>(kp + 8 + t4 * 2));
            mma_m16n8k16_f32<T>(s0, s1, s2, s3, q0_hi, q1_hi, q2_hi, q3_hi,
                                *reinterpret_cast<const uint32_t*>(kp + 16 + t4 * 2),
                                *reinterpret_cast<const uint32_t*>(kp + 24 + t4 * 2));
            const float p0 = expf(s0 * scale - lse0), p1 = expf(s1 * scale - lse0);
            const float p2 = expf(s2 * scale - lse1), p3 = expf(s3 * scale - lse1);
            sm_pt[kc + 0][r0] = from_f32<T>(p0); sm_pt[kc + 1][r0] = from_f32<T>(p1);
            sm_pt[kc + 0][r1] = from_f32<T>(p2); sm_pt[kc + 1][r1] = from_f32<T>(p3);

            const T* vp = &sm_v[nb * 8 + gid][0];
            float dp0 = 0.0f, dp1 = 0.0f, dp2 = 0.0f, dp3 = 0.0f;
            mma_m16n8k16_f32<T>(dp0, dp1, dp2, dp3, do0_lo, do1_lo, do2_lo, do3_lo,
                                *reinterpret_cast<const uint32_t*>(vp + t4 * 2),
                                *reinterpret_cast<const uint32_t*>(vp + 8 + t4 * 2));
            mma_m16n8k16_f32<T>(dp0, dp1, dp2, dp3, do0_hi, do1_hi, do2_hi, do3_hi,
                                *reinterpret_cast<const uint32_t*>(vp + 16 + t4 * 2),
                                *reinterpret_cast<const uint32_t*>(vp + 24 + t4 * 2));
            const float ds0 = p0 * (dp0 - D0) * scale;
            const float ds1 = p1 * (dp1 - D0) * scale;
            const float ds2 = p2 * (dp2 - D1) * scale;
            const float ds3 = p3 * (dp3 - D1) * scale;
            const T tds0 = from_f32<T>(ds0), tds1 = from_f32<T>(ds1);
            const T tds2 = from_f32<T>(ds2), tds3 = from_f32<T>(ds3);
            sm_dst[kc + 0][r0] = tds0; sm_dst[kc + 1][r0] = tds1;
            sm_dst[kc + 0][r1] = tds2; sm_dst[kc + 1][r1] = tds3;
            if (sub == 0) {
                dsr[kb][0] = w8_pack2_t(tds0, tds1);
                dsr[kb][1] = w8_pack2_t(tds2, tds3);
            } else {
                dsr[kb][2] = w8_pack2_t(tds0, tds1);
                dsr[kb][3] = w8_pack2_t(tds2, tds3);
            }
        }
    }

    // dQ = dS @ K (using dsr in regs + sm_k!)
    #pragma unroll
    for (int db = 0; db < 4; ++db) {
        const int d = db * 8 + gid;
        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
        #pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
            const int k0 = kb * 16 + t4 * 2;
            const uint32_t kb0 = w8_pack2_t(sm_k[k0][d], sm_k[k0 + 1][d]);
            const uint32_t kb1 = w8_pack2_t(sm_k[k0 + 8][d], sm_k[k0 + 9][d]);
            mma_m16n8k16_f32<T>(g0, g1, g2, g3, dsr[kb][0], dsr[kb][1], dsr[kb][2], dsr[kb][3], kb0, kb1);
        }
        *reinterpret_cast<uint32_t*>(dqw + r0 * 32 + db * 8 + t4 * 2) = w8_pack2_f32<T>(g0, g1);
        *reinterpret_cast<uint32_t*>(dqw + r1 * 32 + db * 8 + t4 * 2) = w8_pack2_f32<T>(g2, g3);
    }
    __syncthreads();

    // Phase 2: each warp owns 16 K/V rows (r0, r1) -> emit dV = P^T @ dO and dK = dS^T @ Q!
    #pragma unroll
    for (int db = 0; db < 4; ++db) {
        const int d = db * 8 + gid;
        float dv0 = 0.0f, dv1 = 0.0f, dv2 = 0.0f, dv3 = 0.0f;
        float dk0 = 0.0f, dk1 = 0.0f, dk2 = 0.0f, dk3 = 0.0f;
        #pragma unroll
        for (int qb = 0; qb < 4; ++qb) {
            const int q0 = qb * 16 + t4 * 2;
            const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&sm_pt[r0][q0]);
            const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&sm_pt[r1][q0]);
            const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&sm_pt[r0][q0 + 8]);
            const uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&sm_pt[r1][q0 + 8]);
            const uint32_t dob0 = w8_pack2_t(sm_do[q0][d], sm_do[q0 + 1][d]);
            const uint32_t dob1 = w8_pack2_t(sm_do[q0 + 8][d], sm_do[q0 + 9][d]);
            mma_m16n8k16_f32<T>(dv0, dv1, dv2, dv3, pa0, pa1, pa2, pa3, dob0, dob1);

            const uint32_t dsa0 = *reinterpret_cast<const uint32_t*>(&sm_dst[r0][q0]);
            const uint32_t dsa1 = *reinterpret_cast<const uint32_t*>(&sm_dst[r1][q0]);
            const uint32_t dsa2 = *reinterpret_cast<const uint32_t*>(&sm_dst[r0][q0 + 8]);
            const uint32_t dsa3 = *reinterpret_cast<const uint32_t*>(&sm_dst[r1][q0 + 8]);
            const uint32_t qb0 = w8_pack2_t(sm_q[q0][d], sm_q[q0 + 1][d]);
            const uint32_t qb1 = w8_pack2_t(sm_q[q0 + 8][d], sm_q[q0 + 9][d]);
            mma_m16n8k16_f32<T>(dk0, dk1, dk2, dk3, dsa0, dsa1, dsa2, dsa3, qb0, qb1);
        }
        *reinterpret_cast<uint32_t*>(dvw + r0 * 32 + db * 8 + t4 * 2) = w8_pack2_f32<T>(dv0, dv1);
        *reinterpret_cast<uint32_t*>(dvw + r1 * 32 + db * 8 + t4 * 2) = w8_pack2_f32<T>(dv2, dv3);
        *reinterpret_cast<uint32_t*>(dkw + r0 * 32 + db * 8 + t4 * 2) = w8_pack2_f32<T>(dk0, dk1);
        *reinterpret_cast<uint32_t*>(dkw + r1 * 32 + db * 8 + t4 * 2) = w8_pack2_f32<T>(dk2, dk3);
    }
#endif
}

std::tuple<torch::Tensor, torch::Tensor> w8_flash_fwd(
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    double scale) {
    const c10::cuda::CUDAGuard device_guard(q.device());
    auto* prop = at::cuda::getCurrentDeviceProperties();
    TORCH_CHECK(prop && prop->major >= 8, "w8_flash_fwd requires SM80+");
    auto qc = q.contiguous(), kc = k.contiguous(), vc = v.contiguous();
    TORCH_CHECK(qc.dim() == 3 && qc.size(1) == 64 && qc.size(2) == 32, "w8_flash_fwd requires [N, 64, 32]");
    int N = static_cast<int>(qc.size(0));
    auto o = torch::empty_like(qc);
    auto lse = torch::empty({N, 64}, qc.options().dtype(torch::kFloat32));
    if (N == 0) return {o, lse};
    auto stream = at::cuda::getCurrentCUDAStream();
    if (qc.scalar_type() == torch::kBFloat16) {
        w8_flash_fwd_kernel<__nv_bfloat16><<<N, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(qc.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(kc.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(vc.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(o.data_ptr<at::BFloat16>()),
            lse.data_ptr<float>(), N, static_cast<float>(scale));
    } else if (qc.scalar_type() == torch::kHalf) {
        w8_flash_fwd_kernel<__half><<<N, 128, 0, stream>>>(
            reinterpret_cast<const __half*>(qc.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(kc.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(vc.data_ptr<at::Half>()),
            reinterpret_cast<__half*>(o.data_ptr<at::Half>()),
            lse.data_ptr<float>(), N, static_cast<float>(scale));
    } else {
        TORCH_CHECK(false, "w8_flash_fwd supports bf16/fp16");
    }
    return {o, lse};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> w8_flash_bwd(
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    const torch::Tensor& o,
    const torch::Tensor& do_t,
    const torch::Tensor& lse,
    double scale) {
    const c10::cuda::CUDAGuard device_guard(q.device());
    auto* prop = at::cuda::getCurrentDeviceProperties();
    TORCH_CHECK(prop && prop->major >= 8, "w8_flash_bwd requires SM80+");
    auto qc = q.contiguous(), kc = k.contiguous(), vc = v.contiguous();
    auto oc = o.contiguous(), doc = do_t.contiguous(), lsec = lse.contiguous();
    int N = static_cast<int>(qc.size(0));
    auto dq = torch::empty_like(qc);
    auto dk = torch::empty_like(kc);
    auto dv = torch::empty_like(vc);
    if (N == 0) return {dq, dk, dv};
    auto stream = at::cuda::getCurrentCUDAStream();
    if (qc.scalar_type() == torch::kBFloat16) {
        w8_flash_bwd_kernel<__nv_bfloat16><<<N, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(qc.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(kc.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(vc.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(oc.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(doc.data_ptr<at::BFloat16>()),
            lsec.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(dq.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(dk.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(dv.data_ptr<at::BFloat16>()),
            N, static_cast<float>(scale));
    } else if (qc.scalar_type() == torch::kHalf) {
        w8_flash_bwd_kernel<__half><<<N, 128, 0, stream>>>(
            reinterpret_cast<const __half*>(qc.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(kc.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(vc.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(oc.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(doc.data_ptr<at::Half>()),
            lsec.data_ptr<float>(),
            reinterpret_cast<__half*>(dq.data_ptr<at::Half>()),
            reinterpret_cast<__half*>(dk.data_ptr<at::Half>()),
            reinterpret_cast<__half*>(dv.data_ptr<at::Half>()),
            N, static_cast<float>(scale));
    } else {
        TORCH_CHECK(false, "w8_flash_bwd supports bf16/fp16");
    }
    return {dq, dk, dv};
}

}  // namespace fr_train
