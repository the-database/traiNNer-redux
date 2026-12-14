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

// ===========================================================================
// 1. Standard Window Pack Forward (W8 or W32, arbitrary H,W, 128-bit vectorized)
// ===========================================================================
template <typename T>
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
    int head_start, int n_h) {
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

    const int64_t pix_off = ((static_cast<int64_t>(b) * H + y) * W + x) * 448;
    const int64_t out_off = tok * 32 + c8 * 8;

    // V always reads 32 channels (c8 = 0..3)
    *reinterpret_cast<Vec8<T>*>(v_out + out_off) =
        *reinterpret_cast<const Vec8<T>*>(qkvg + pix_off + 192 + gh * 32 + c8 * 8);

    if (c8 < 3) {
        *reinterpret_cast<Vec8<T>*>(q_out + out_off) =
            *reinterpret_cast<const Vec8<T>*>(qkvg + pix_off + gh * 24 + c8 * 8);
        *reinterpret_cast<Vec8<T>*>(k_out + out_off) =
            *reinterpret_cast<const Vec8<T>*>(qkvg + pix_off + 96 + gh * 24 + c8 * 8);
    } else {
        const float* pq_p = pq + (static_cast<int64_t>(lh) * L + pos) * 8;
        const float* pk_p = pk + (static_cast<int64_t>(lh) * L + pos) * 8;
        Vec8<T> qv, kv;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            qv.v[i] = from_f32<T>(pq_p[i]);
            kv.v[i] = from_f32<T>(pk_p[i]);
        }
        *reinterpret_cast<Vec8<T>*>(q_out + out_off) = qv;
        *reinterpret_cast<Vec8<T>*>(k_out + out_off) = kv;
    }
}

template <typename T>
__global__ void copy_gate_from_qkvg_kernel(
    const T* __restrict__ qkvg,   // [B, H, W, 448]
    T* __restrict__ gate_out,     // [B, H, W, 128]
    int64_t num_pixels) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t pix = idx >> 4;   // 16 Vec8 per pixel (128 elems)
    const int c8 = static_cast<int>(idx & 15);
    if (pix >= num_pixels) return;
    *reinterpret_cast<Vec8<T>*>(gate_out + pix * 128 + c8 * 8) =
        *reinterpret_cast<const Vec8<T>*>(qkvg + pix * 448 + 320 + c8 * 8);
}

// ===========================================================================
// 2. Compact Shifted W32 Pack Forward (3 exact buckets: 256 / 512 / 1024 Q)
// ===========================================================================
template <typename T>
__global__ void pack_w32compact_q_kernel(
    const T* __restrict__ qkvg,
    const float* __restrict__ pq,   // [nf, 1024, 8]
    T* __restrict__ q_out,          // [B*n_u, nf, Q_len, 32]
    int B, int H, int W,
    int nh, int nw,
    int head_start, int nf,
    int bucket, int n_u, int q_len) {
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

    if (c8 < 3) {
        const int y = info.wy * 32 + ly - 16;
        const int x = info.wx * 32 + lx - 16;
        const int gh = head_start + fh;
        const int64_t pix_off = ((static_cast<int64_t>(b) * H + y) * W + x) * 448;
        *reinterpret_cast<Vec8<T>*>(q_out + out_off) =
            *reinterpret_cast<const Vec8<T>*>(qkvg + pix_off + gh * 24 + c8 * 8);
    } else {
        const float* pq_p = pq + (static_cast<int64_t>(fh) * 1024 + local_pos) * 8;
        Vec8<T> qv;
        #pragma unroll
        for (int i = 0; i < 8; ++i) qv.v[i] = from_f32<T>(pq_p[i]);
        *reinterpret_cast<Vec8<T>*>(q_out + out_off) = qv;
    }
}

template <typename T>
__global__ void pack_w32compact_kv_kernel(
    const T* __restrict__ qkvg,
    const float* __restrict__ pk,   // [nf, 1024, 8]
    T* __restrict__ k_out,          // [B*n_u, nf, 1024, 32]
    T* __restrict__ v_out,          // [B*n_u, nf, 1024, 32]
    int B, int H, int W,
    int nh, int nw,
    int head_start, int nf,
    int bucket, int n_u) {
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
    const int64_t pix_off = ((static_cast<int64_t>(b) * H + y) * W + x) * 448;
    const int64_t out_off = tok * 32 + c8 * 8;

    *reinterpret_cast<Vec8<T>*>(v_out + out_off) =
        *reinterpret_cast<const Vec8<T>*>(qkvg + pix_off + 192 + gh * 32 + c8 * 8);

    if (c8 < 3) {
        *reinterpret_cast<Vec8<T>*>(k_out + out_off) =
            *reinterpret_cast<const Vec8<T>*>(qkvg + pix_off + 96 + gh * 24 + c8 * 8);
    } else {
        const float* pk_p = pk + (static_cast<int64_t>(fh) * 1024 + ki) * 8;
        Vec8<T> kv;
        #pragma unroll
        for (int i = 0; i < 8; ++i) kv.v[i] = from_f32<T>(pk_p[i]);
        *reinterpret_cast<Vec8<T>*>(k_out + out_off) = kv;
    }
}

// ===========================================================================
// 3. Zero-Atomic Deterministic Window Pack Backward -> Unified dqkvg[B,H,W,448]
// ===========================================================================
template <typename T>
__global__ void bifocal_pack_std_bwd_dqkvg_kernel(
    const T* __restrict__ dq_n, const T* __restrict__ dk_n, const T* __restrict__ dv_n,
    const T* __restrict__ dq_f, const T* __restrict__ dk_f, const T* __restrict__ dv_f,
    const T* __restrict__ dgate,   // [B, H, W, 128]
    T* __restrict__ dqkvg,         // [B, H, W, 448]
    int B, int H, int W,
    int n_near, int n_far,
    int pt_n, int pb_n, int pl_n, int pr_n, int nh_n, int nw_n,
    int pt_f, int pb_f, int pl_f, int pr_f, int nh_f, int nw_f) {
    // 56 Vec8 blocks per pixel (56 * 8 = 448 channels!)
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t pix = idx / 56;
    const int blk = static_cast<int>(idx - pix * 56);  // 0..55
    const int64_t total_pix = static_cast<int64_t>(B) * H * W;
    if (pix >= total_pix) return;

    const int x = static_cast<int>(pix % W);
    int64_t rem = pix / W;
    const int y = static_cast<int>(rem % H);
    const int b = static_cast<int>(rem / H);

    if (blk >= 40) {
        // Gate channels 320..447 (blk 40..55 -> c8 = blk - 40)
        const int c8 = blk - 40;
        *reinterpret_cast<Vec8<T>*>(dqkvg + pix * 448 + blk * 8) =
            *reinterpret_cast<const Vec8<T>*>(dgate + pix * 128 + c8 * 8);
        return;
    }

    int kind, gh, sub_c8;
    if (blk < 12) {
        kind = 0; gh = blk / 3; sub_c8 = blk % 3;
    } else if (blk < 24) {
        kind = 1; gh = (blk - 12) / 3; sub_c8 = (blk - 12) % 3;
    } else {
        kind = 2; gh = (blk - 24) >> 2; sub_c8 = (blk - 24) & 3;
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
    *reinterpret_cast<Vec8<T>*>(dqkvg + pix * 448 + blk * 8) = out;
}

template <typename T>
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
    int nh_f, int nw_f, int n_e, int n_i) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t pix = idx / 56;
    const int blk = static_cast<int>(idx - pix * 56);
    const int64_t total_pix = static_cast<int64_t>(B) * H * W;
    if (pix >= total_pix) return;

    const int x = static_cast<int>(pix % W);
    int64_t rem = pix / W;
    const int y = static_cast<int>(rem % H);
    const int b = static_cast<int>(rem / H);

    if (blk >= 40) {
        const int c8 = blk - 40;
        *reinterpret_cast<Vec8<T>*>(dqkvg + pix * 448 + blk * 8) =
            *reinterpret_cast<const Vec8<T>*>(dgate + pix * 128 + c8 * 8);
        return;
    }

    int kind, gh, sub_c8;
    if (blk < 12) {
        kind = 0; gh = blk / 3; sub_c8 = blk % 3;
    } else if (blk < 24) {
        kind = 1; gh = (blk - 12) / 3; sub_c8 = (blk - 12) % 3;
    } else {
        kind = 2; gh = (blk - 24) >> 2; sub_c8 = (blk - 24) & 3;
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
        *reinterpret_cast<Vec8<T>*>(dqkvg + pix * 448 + blk * 8) = out;
        return;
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
        *reinterpret_cast<Vec8<T>*>(dqkvg + pix * 448 + blk * 8) =
            *reinterpret_cast<const Vec8<T>*>(src + off);
    } else {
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
        *reinterpret_cast<Vec8<T>*>(dqkvg + pix * 448 + blk * 8) = out;
    }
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
    int pt_f, int pl_f, int nh_f, int nw_f) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t pix = idx >> 4;   // 16 Vec8 per pixel
    const int c8 = static_cast<int>(idx & 15);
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
    const Vec8<T> gv = *reinterpret_cast<const Vec8<T>*>(gate + pix * 128 + c8 * 8);
    Vec8<T> out;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float sig = to_f32(from_f32<T>(sigmoid_f32(to_f32(gv.v[k]))));
        out.v[k] = from_f32<T>(to_f32(ov.v[k]) * sig);
    }
    *reinterpret_cast<Vec8<T>*>(gated_out + pix * 128 + c8 * 8) = out;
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
    int nh_f, int nw_f, int n_e, int n_i) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t pix = idx >> 4;
    const int c8 = static_cast<int>(idx & 15);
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
    const Vec8<T> gv = *reinterpret_cast<const Vec8<T>*>(gate + pix * 128 + c8 * 8);
    Vec8<T> out;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float sig = to_f32(from_f32<T>(sigmoid_f32(to_f32(gv.v[k]))));
        out.v[k] = from_f32<T>(to_f32(ov.v[k]) * sig);
    }
    *reinterpret_cast<Vec8<T>*>(gated_out + pix * 128 + c8 * 8) = out;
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
    int pt_f, int pl_f, int nh_f, int nw_f) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t pix = idx >> 4;
    const int c8 = static_cast<int>(idx & 15);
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

    const Vec8<T> gv = *reinterpret_cast<const Vec8<T>*>(gate + pix * 128 + c8 * 8);
    const Vec8<T> dqv = *reinterpret_cast<const Vec8<T>*>(dgated + pix * 128 + c8 * 8);
    Vec8<T> dg_out, do_out;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float sig = to_f32(from_f32<T>(sigmoid_f32(to_f32(gv.v[k]))));
        float dqf = to_f32(dqv.v[k]);
        do_out.v[k] = from_f32<T>(dqf * sig);
        float dsig = to_f32(from_f32<T>(dqf * to_f32(ov.v[k])));
        dg_out.v[k] = from_f32<T>(dsig * sig * (1.0f - sig));
    }
    *reinterpret_cast<Vec8<T>*>(dgate + pix * 128 + c8 * 8) = dg_out;
    if (gh < n_near && do_near != nullptr) {
        *reinterpret_cast<Vec8<T>*>(do_near + off) = do_out;
    } else if (gh >= n_near && do_far != nullptr) {
        *reinterpret_cast<Vec8<T>*>(do_far + off) = do_out;
    }
}

template <typename T>
__global__ void unpack_gate_bwd_padded_do_kernel(
    const T* __restrict__ dgated,
    const T* __restrict__ gate,
    T* __restrict__ do_win,     // [B*nh*nw, n_h, L, 32]
    int B, int H, int W,
    int ws, int pt, int pl, int nh, int nw,
    int head_start, int n_h) {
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
        const int64_t off = ((static_cast<int64_t>(b) * H + y) * W + x) * 128 + gh * 32 + sub_c8 * 8;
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
    int nh_f, int nw_f, int n_e, int n_i) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t pix = idx >> 4;
    const int c8 = static_cast<int>(idx & 15);
    const int64_t total_pix = static_cast<int64_t>(B) * H * W;
    if (pix >= total_pix) return;

    const int x = static_cast<int>(pix % W);
    int64_t rem = pix / W;
    const int y = static_cast<int>(rem % H);
    const int b = static_cast<int>(rem / H);

    const int gh = c8 >> 2;
    const int sub = (c8 & 3) * 8;
    const Vec8<T> gv = *reinterpret_cast<const Vec8<T>*>(gate + pix * 128 + c8 * 8);
    const Vec8<T> dqv = *reinterpret_cast<const Vec8<T>*>(dgated + pix * 128 + c8 * 8);

    if (gh < n_near) {
        const int py = y + pt_n, px = x + pl_n;
        const int wy = py >> 3, ly = py & 7;
        const int wx = px >> 3, lx = px & 7;
        const int64_t wid = (static_cast<int64_t>(b) * nh_n + wy) * nw_n + wx;
        const int64_t off = ((wid * n_near + gh) * 64 + ((ly << 3) | lx)) * 32 + sub;
        const Vec8<T> ov = *reinterpret_cast<const Vec8<T>*>(o_near + off);
        Vec8<T> dg_out, do_out;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float sig = to_f32(from_f32<T>(sigmoid_f32(to_f32(gv.v[k]))));
            float dqf = to_f32(dqv.v[k]);
            do_out.v[k] = from_f32<T>(dqf * sig);
            float dsig = to_f32(from_f32<T>(dqf * to_f32(ov.v[k])));
            dg_out.v[k] = from_f32<T>(dsig * sig * (1.0f - sig));
        }
        *reinterpret_cast<Vec8<T>*>(dgate + pix * 128 + c8 * 8) = dg_out;
        if (do_near != nullptr) {
            *reinterpret_cast<Vec8<T>*>(do_near + off) = do_out;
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
        const Vec8<T> ov = *reinterpret_cast<const Vec8<T>*>(o_src + off);
        Vec8<T> dg_out, do_out;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float sig = to_f32(from_f32<T>(sigmoid_f32(to_f32(gv.v[k]))));
            float dqf = to_f32(dqv.v[k]);
            do_out.v[k] = from_f32<T>(dqf * sig);
            float dsig = to_f32(from_f32<T>(dqf * to_f32(ov.v[k])));
            dg_out.v[k] = from_f32<T>(dsig * sig * (1.0f - sig));
        }
        *reinterpret_cast<Vec8<T>*>(dgate + pix * 128 + c8 * 8) = dg_out;
        *reinterpret_cast<Vec8<T>*>(do_dst + off) = do_out;
    }
}

// ===========================================================================
// 5. Flash-IET Fused Gather + Fourier Rotation Pack & Unpack+Gate (0-Atomic Bwd)
// ===========================================================================
template <typename T>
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
        const int64_t pix_off = ((static_cast<int64_t>(b) * H + y) * W + x) * 448;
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

template <typename T>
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
    const int64_t pix_off = ((static_cast<int64_t>(b) * H + y) * W + x) * 448;
    const int64_t out_off = tok * 32 + c8 * 8;

    *reinterpret_cast<Vec8<T>*>(v_iet + out_off) =
        *reinterpret_cast<const Vec8<T>*>(qkvg + pix_off + 192 + gh * 32 + c8 * 8);

    if (c8 < 3) {
        *reinterpret_cast<Vec8<T>*>(k_iet + out_off) =
            *reinterpret_cast<const Vec8<T>*>(qkvg + pix_off + 96 + gh * 24 + c8 * 8);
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

template <typename T>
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
    // handles ONLY near Q/K/V, far Q, and gate (dense n_slots = 56 - 7*n_far per pixel).
    const int n_slots = 56 - 7 * n_far;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t pix = idx / n_slots;
    const int slot = static_cast<int>(idx - pix * n_slots);
    const int64_t total_pix = static_cast<int64_t>(B) * H * W;
    if (pix >= total_pix) return;

    const int x = static_cast<int>(pix % W);
    const int64_t rem = pix / W;
    const int y = static_cast<int>(rem % H);
    const int b = static_cast<int>(rem / H);

    const int gate_start = 12 + 7 * n_near;
    if (slot >= gate_start) {
        const int c8 = slot - gate_start;
        *reinterpret_cast<Vec8<T>*>(dqkvg + pix * 448 + (40 + c8) * 8) =
            *reinterpret_cast<const Vec8<T>*>(dgate + pix * 128 + c8 * 8);
        return;
    }

    int kind, gh, sub_c8, blk;
    if (slot < 12) {
        blk = slot;
        kind = 0; gh = slot / 3; sub_c8 = slot % 3;
    } else if (slot < 12 + 3 * n_near) {
        blk = slot;
        kind = 1; gh = (slot - 12) / 3; sub_c8 = (slot - 12) % 3;
    } else {
        const int vs = slot - (12 + 3 * n_near);
        blk = 24 + vs;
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
        *reinterpret_cast<Vec8<T>*>(dqkvg + pix * 448 + blk * 8) = out;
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
    *reinterpret_cast<Vec8<T>*>(dqkvg + pix * 448 + blk * 8) =
        *reinterpret_cast<const Vec8<T>*>(dq_iet + off);
}

template <typename T>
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
        *reinterpret_cast<Vec8<T>*>(dqkvg + pix * 448 + (12 + gh * 3 + c8) * 8) = ok;
    }
    Vec8<T> ov;
    #pragma unroll
    for (int k = 0; k < 8; ++k) ov.v[k] = from_f32<T>(acc_v[k]);
    *reinterpret_cast<Vec8<T>*>(dqkvg + pix * 448 + (24 + gh * 4 + c8) * 8) = ov;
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

template <typename T>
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
    const int64_t pix = idx / 56;
    const int blk = static_cast<int>(idx - pix * 56);
    const int64_t total_pix = static_cast<int64_t>(B) * H * W;
    if (pix >= total_pix) return;

    const int x = static_cast<int>(pix % W);
    int64_t rem = pix / W;
    const int y = static_cast<int>(rem % H);
    const int b = static_cast<int>(rem / H);

    if (blk >= 40) {
        const int c8 = blk - 40;
        *reinterpret_cast<Vec8<T>*>(dqkvg + pix * 448 + blk * 8) =
            *reinterpret_cast<const Vec8<T>*>(dgate + pix * 128 + c8 * 8);
        return;
    }

    int kind, gh, sub_c8;
    if (blk < 12) {
        kind = 0; gh = blk / 3; sub_c8 = blk % 3;
    } else if (blk < 24) {
        kind = 1; gh = (blk - 12) / 3; sub_c8 = (blk - 12) % 3;
    } else {
        kind = 2; gh = (blk - 24) >> 2; sub_c8 = (blk - 24) & 3;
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
        *reinterpret_cast<Vec8<T>*>(dqkvg + pix * 448 + blk * 8) = out;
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
    *reinterpret_cast<Vec8<T>*>(dqkvg + pix * 448 + blk * 8) = out;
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

template <typename T>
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
    const int64_t pix = idx >> 4;
    const int c8 = static_cast<int>(idx & 15);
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
    const Vec8<T> gv = *reinterpret_cast<const Vec8<T>*>(gate + pix * 128 + c8 * 8);
    Vec8<T> out;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float sig = to_f32(from_f32<T>(sigmoid_f32(to_f32(gv.v[k]))));
        out.v[k] = from_f32<T>(to_f32(ov.v[k]) * sig);
    }
    *reinterpret_cast<Vec8<T>*>(gated_out + pix * 128 + c8 * 8) = out;
}

template <typename T>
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
    const int64_t pix = idx >> 4;
    const int c8 = static_cast<int>(idx & 15);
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
    const Vec8<T> gv = *reinterpret_cast<const Vec8<T>*>(gate + pix * 128 + c8 * 8);
    const Vec8<T> dqv = *reinterpret_cast<const Vec8<T>*>(dgated + pix * 128 + c8 * 8);
    Vec8<T> dg_out, do_out;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float sig = to_f32(from_f32<T>(sigmoid_f32(to_f32(gv.v[k]))));
        float dqf = to_f32(dqv.v[k]);
        do_out.v[k] = from_f32<T>(dqf * sig);
        float dsig = to_f32(from_f32<T>(dqf * to_f32(ov.v[k])));
        dg_out.v[k] = from_f32<T>(dsig * sig * (1.0f - sig));
    }
    *reinterpret_cast<Vec8<T>*>(dgate + pix * 128 + c8 * 8) = dg_out;
    if (gh < n_near && do_near != nullptr) {
        *reinterpret_cast<Vec8<T>*>(do_near + off) = do_out;
    } else if (gh >= n_near && do_iet != nullptr) {
        *reinterpret_cast<Vec8<T>*>(do_iet + off) = do_out;
    }
}

template <typename T>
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
        const int64_t off = ((static_cast<int64_t>(b) * H + y) * W + x) * 128 + gh * 32 + sub_c8 * 8;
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

// ===========================================================================
// C++ Launch Wrappers
// ===========================================================================
template <typename T, typename PtrT>
static inline void launch_bifocal_pack_std_fwd_impl(
    const torch::Tensor& qkvg, const torch::Tensor& pq_n, const torch::Tensor& pk_n,
    const torch::Tensor& pq_f, const torch::Tensor& pk_f,
    torch::Tensor& q_n, torch::Tensor& k_n, torch::Tensor& v_n,
    torch::Tensor& q_f, torch::Tensor& k_f, torch::Tensor& v_f,
    torch::Tensor& gate_out,
    int B, int H, int W, int n_near, int n_far,
    int pt_n, int pb_n, int pl_n, int pr_n, int nh_n, int nw_n,
    int pt_f, int pb_f, int pl_f, int pr_f, int nh_f, int nw_f,
    cudaStream_t stream) {
    {
        int64_t n = static_cast<int64_t>(B) * nh_n * nw_n * n_near * 64 * 4;
        pack_window_qkv_fwd_kernel<T><<<(n + 255) / 256, 256, 0, stream>>>(
            reinterpret_cast<const T*>(qkvg.data_ptr<PtrT>()),
            pq_n.data_ptr<float>(), pk_n.data_ptr<float>(),
            reinterpret_cast<T*>(q_n.data_ptr<PtrT>()),
            reinterpret_cast<T*>(k_n.data_ptr<PtrT>()),
            reinterpret_cast<T*>(v_n.data_ptr<PtrT>()),
            B, H, W, 8, pt_n, pb_n, pl_n, pr_n, nh_n, nw_n, 0, n_near);
    }
    if (n_far > 0) {
        int64_t n = static_cast<int64_t>(B) * nh_f * nw_f * n_far * 1024 * 4;
        pack_window_qkv_fwd_kernel<T><<<(n + 255) / 256, 256, 0, stream>>>(
            reinterpret_cast<const T*>(qkvg.data_ptr<PtrT>()),
            pq_f.data_ptr<float>(), pk_f.data_ptr<float>(),
            reinterpret_cast<T*>(q_f.data_ptr<PtrT>()),
            reinterpret_cast<T*>(k_f.data_ptr<PtrT>()),
            reinterpret_cast<T*>(v_f.data_ptr<PtrT>()),
            B, H, W, 32, pt_f, pb_f, pl_f, pr_f, nh_f, nw_f, n_near, n_far);
    }
    {
        int64_t npix = static_cast<int64_t>(B) * H * W;
        int64_t n = npix * 16;
        copy_gate_from_qkvg_kernel<T><<<(n + 255) / 256, 256, 0, stream>>>(
            reinterpret_cast<const T*>(qkvg.data_ptr<PtrT>()),
            reinterpret_cast<T*>(gate_out.data_ptr<PtrT>()),
            npix);
    }
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
bifocal_pack_std_fwd(
    const torch::Tensor& qkvg,
    const torch::Tensor& pq_n, const torch::Tensor& pk_n,
    const torch::Tensor& pq_f, const torch::Tensor& pk_f,
    int64_t n_near, int64_t near_shift, int64_t far_shift) {
    const c10::cuda::CUDAGuard device_guard(qkvg.device());
    auto qkvg_c = qkvg.contiguous();
    auto pqn_c = pq_n.contiguous(), pkn_c = pk_n.contiguous();
    auto pqf_c = pq_f.contiguous(), pkf_c = pk_f.contiguous();
    int B = qkvg_c.size(0), H = qkvg_c.size(1), W = qkvg_c.size(2);
    int nn = static_cast<int>(n_near), nf = 4 - nn;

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
    auto gate_out = torch::empty({B, H, W, 128}, opts);

    auto stream = at::cuda::getCurrentCUDAStream();
    if (qkvg_c.scalar_type() == torch::kBFloat16) {
        launch_bifocal_pack_std_fwd_impl<__nv_bfloat16, at::BFloat16>(
            qkvg_c, pqn_c, pkn_c, pqf_c, pkf_c, q_n, k_n, v_n, q_f, k_f, v_f, gate_out,
            B, H, W, nn, nf, pt_n, pb_n, pl_n, pr_n, nh_n, nw_n, pt_f, pb_f, pl_f, pr_f, nh_f, nw_f, stream);
    } else {
        launch_bifocal_pack_std_fwd_impl<__half, at::Half>(
            qkvg_c, pqn_c, pkn_c, pqf_c, pkf_c, q_n, k_n, v_n, q_f, k_f, v_f, gate_out,
            B, H, W, nn, nf, pt_n, pb_n, pl_n, pr_n, nh_n, nw_n, pt_f, pb_f, pl_f, pr_f, nh_f, nw_f, stream);
    }
    return {q_n, k_n, v_n, q_f, k_f, v_f, gate_out};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
bifocal_pack_std_bwd(
    const torch::Tensor& dq_n, const torch::Tensor& dk_n, const torch::Tensor& dv_n,
    const torch::Tensor& dq_f, const torch::Tensor& dk_f, const torch::Tensor& dv_f,
    const torch::Tensor& dgate,
    int64_t B, int64_t H, int64_t W,
    int64_t n_near, int64_t near_shift, int64_t far_shift) {
    const c10::cuda::CUDAGuard device_guard(dgate.device());
    auto dqn = dq_n.contiguous(), dkn = dk_n.contiguous(), dvn = dv_n.contiguous();
    auto dqf = dq_f.contiguous(), dkf = dk_f.contiguous(), dvf = dv_f.contiguous();
    auto dg = dgate.contiguous();
    int nn = static_cast<int>(n_near), nf = 4 - nn;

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

    auto dqkvg = torch::empty({B, H, W, 448}, dg.options());
    auto fopts = dg.options().dtype(torch::kFloat32);
    auto dpq_n = torch::empty({nn, 64, 8}, fopts);
    auto dpk_n = torch::empty({nn, 64, 8}, fopts);
    auto dpq_f = torch::empty({nf, 1024, 8}, fopts);
    auto dpk_f = torch::empty({nf, 1024, 8}, fopts);

    auto stream = at::cuda::getCurrentCUDAStream();
    int64_t n_dq = B * H * W * 56;
    if (dg.scalar_type() == torch::kBFloat16) {
        bifocal_pack_std_bwd_dqkvg_kernel<__nv_bfloat16><<<(n_dq + 255) / 256, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(dqn.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(dkn.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(dvn.data_ptr<at::BFloat16>()),
            nf > 0 ? reinterpret_cast<const __nv_bfloat16*>(dqf.data_ptr<at::BFloat16>()) : nullptr,
            nf > 0 ? reinterpret_cast<const __nv_bfloat16*>(dkf.data_ptr<at::BFloat16>()) : nullptr,
            nf > 0 ? reinterpret_cast<const __nv_bfloat16*>(dvf.data_ptr<at::BFloat16>()) : nullptr,
            reinterpret_cast<const __nv_bfloat16*>(dg.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(dqkvg.data_ptr<at::BFloat16>()),
            B, H, W, nn, nf, pt_n, pb_n, pl_n, pr_n, nh_n, nw_n, pt_f, pb_f, pl_f, pr_f, nh_f, nw_f);
        reduce_dpq_dpk_std_kernel<__nv_bfloat16, 256><<<nn * 64, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(dqn.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(dkn.data_ptr<at::BFloat16>()),
            dpq_n.data_ptr<float>(), dpk_n.data_ptr<float>(),
            static_cast<int>(B * nh_n * nw_n), nn, 64);
        if (nf > 0) {
            reduce_dpq_dpk_std_kernel<__nv_bfloat16, 64><<<nf * 1024, 64, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(dqf.data_ptr<at::BFloat16>()),
                reinterpret_cast<const __nv_bfloat16*>(dkf.data_ptr<at::BFloat16>()),
                dpq_f.data_ptr<float>(), dpk_f.data_ptr<float>(),
                static_cast<int>(B * nh_f * nw_f), nf, 1024);
        }
    } else {
        bifocal_pack_std_bwd_dqkvg_kernel<__half><<<(n_dq + 255) / 256, 256, 0, stream>>>(
            reinterpret_cast<const __half*>(dqn.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(dkn.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(dvn.data_ptr<at::Half>()),
            nf > 0 ? reinterpret_cast<const __half*>(dqf.data_ptr<at::Half>()) : nullptr,
            nf > 0 ? reinterpret_cast<const __half*>(dkf.data_ptr<at::Half>()) : nullptr,
            nf > 0 ? reinterpret_cast<const __half*>(dvf.data_ptr<at::Half>()) : nullptr,
            reinterpret_cast<const __half*>(dg.data_ptr<at::Half>()),
            reinterpret_cast<__half*>(dqkvg.data_ptr<at::Half>()),
            B, H, W, nn, nf, pt_n, pb_n, pl_n, pr_n, nh_n, nw_n, pt_f, pb_f, pl_f, pr_f, nh_f, nw_f);
        reduce_dpq_dpk_std_kernel<__half, 256><<<nn * 64, 256, 0, stream>>>(
            reinterpret_cast<const __half*>(dqn.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(dkn.data_ptr<at::Half>()),
            dpq_n.data_ptr<float>(), dpk_n.data_ptr<float>(),
            static_cast<int>(B * nh_n * nw_n), nn, 64);
        if (nf > 0) {
            reduce_dpq_dpk_std_kernel<__half, 64><<<nf * 1024, 64, 0, stream>>>(
                reinterpret_cast<const __half*>(dqf.data_ptr<at::Half>()),
                reinterpret_cast<const __half*>(dkf.data_ptr<at::Half>()),
                dpq_f.data_ptr<float>(), dpk_f.data_ptr<float>(),
                static_cast<int>(B * nh_f * nw_f), nf, 1024);
        }
    }
    return {dqkvg, dpq_n, dpk_n, dpq_f, dpk_f};
}

// Compact shifted W32 pack fwd -> returns 13 tensors:
// (q_n, k_n, v_n, q_c, k_c, v_c, q_e, k_e, v_e, q_i, k_i, v_i, gate_out)
std::vector<torch::Tensor> bifocal_pack_w32compact_fwd(
    const torch::Tensor& qkvg,
    const torch::Tensor& pq_n, const torch::Tensor& pk_n,
    const torch::Tensor& pq_f, const torch::Tensor& pk_f,
    int64_t n_near, int64_t near_shift) {
    const c10::cuda::CUDAGuard device_guard(qkvg.device());
    auto qkvg_c = qkvg.contiguous();
    auto pqn_c = pq_n.contiguous(), pkn_c = pk_n.contiguous();
    auto pqf_c = pq_f.contiguous(), pkf_c = pk_f.contiguous();
    int B = qkvg_c.size(0), H = qkvg_c.size(1), W = qkvg_c.size(2);
    TORCH_CHECK(H >= 64 && W >= 64 && (H % 32 == 0) && (W % 32 == 0), "compact shifted W32 requires H,W>=64 and %32==0");
    int nn = static_cast<int>(n_near), nf = 4 - nn;
    TORCH_CHECK(nf > 0, "compact shifted W32 requires n_far > 0");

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
    auto gate_out = torch::empty({B, H, W, 128}, opts);

    auto stream = at::cuda::getCurrentCUDAStream();
    auto launch = [&](auto dummy_t, auto dummy_pt) {
        using T = decltype(dummy_t);
        using PtrT = decltype(dummy_pt);
        const T* qkvg_p = reinterpret_cast<const T*>(qkvg_c.data_ptr<PtrT>());
        int64_t nn_tot = static_cast<int64_t>(B) * nh_n * nw_n * nn * 64 * 4;
        pack_window_qkv_fwd_kernel<T><<<(nn_tot + 255) / 256, 256, 0, stream>>>(
            qkvg_p, pqn_c.data_ptr<float>(), pkn_c.data_ptr<float>(),
            reinterpret_cast<T*>(q_n.data_ptr<PtrT>()),
            reinterpret_cast<T*>(k_n.data_ptr<PtrT>()),
            reinterpret_cast<T*>(v_n.data_ptr<PtrT>()),
            B, H, W, 8, pt_n, pb_n, pl_n, pr_n, nh_n, nw_n, 0, nn);
        // 3 compact buckets: Q + KV
        auto launch_bucket = [&](int bkt, int n_u, int qlen, torch::Tensor& qb, torch::Tensor& kb, torch::Tensor& vb) {
            int64_t nq = static_cast<int64_t>(B) * n_u * nf * qlen * 4;
            pack_w32compact_q_kernel<T><<<(nq + 255) / 256, 256, 0, stream>>>(
                qkvg_p, pqf_c.data_ptr<float>(), reinterpret_cast<T*>(qb.data_ptr<PtrT>()),
                B, H, W, nh_f, nw_f, nn, nf, bkt, n_u, qlen);
            int64_t nkv = static_cast<int64_t>(B) * n_u * nf * 1024 * 4;
            pack_w32compact_kv_kernel<T><<<(nkv + 255) / 256, 256, 0, stream>>>(
                qkvg_p, pkf_c.data_ptr<float>(),
                reinterpret_cast<T*>(kb.data_ptr<PtrT>()),
                reinterpret_cast<T*>(vb.data_ptr<PtrT>()),
                B, H, W, nh_f, nw_f, nn, nf, bkt, n_u);
        };
        launch_bucket(0, 4, 256, q_c, k_c, v_c);
        launch_bucket(1, n_e, 512, q_e, k_e, v_e);
        launch_bucket(2, n_i, 1024, q_i, k_i, v_i);
        int64_t npix = static_cast<int64_t>(B) * H * W;
        copy_gate_from_qkvg_kernel<T><<<(npix * 16 + 255) / 256, 256, 0, stream>>>(
            qkvg_p, reinterpret_cast<T*>(gate_out.data_ptr<PtrT>()), npix);
    };
    if (qkvg_c.scalar_type() == torch::kBFloat16) {
        launch(__nv_bfloat16{}, at::BFloat16{});
    } else {
        launch(__half{}, at::Half{});
    }
    return {q_n, k_n, v_n, q_c, k_c, v_c, q_e, k_e, v_e, q_i, k_i, v_i, gate_out};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
bifocal_pack_w32compact_bwd(
    const torch::Tensor& dq_n, const torch::Tensor& dk_n, const torch::Tensor& dv_n,
    const torch::Tensor& dq_c, const torch::Tensor& dk_c, const torch::Tensor& dv_c,
    const torch::Tensor& dq_e, const torch::Tensor& dk_e, const torch::Tensor& dv_e,
    const torch::Tensor& dq_i, const torch::Tensor& dk_i, const torch::Tensor& dv_i,
    const torch::Tensor& dgate,
    int64_t B, int64_t H, int64_t W,
    int64_t n_near, int64_t near_shift) {
    const c10::cuda::CUDAGuard device_guard(dgate.device());
    auto dqn = dq_n.contiguous(), dkn = dk_n.contiguous(), dvn = dv_n.contiguous();
    auto dqc = dq_c.contiguous(), dkc = dk_c.contiguous(), dvc = dv_c.contiguous();
    auto dqe = dq_e.contiguous(), dke = dk_e.contiguous(), dve = dv_e.contiguous();
    auto dqi = dq_i.contiguous(), dki = dk_i.contiguous(), dvi = dv_i.contiguous();
    auto dg = dgate.contiguous();
    int nn = static_cast<int>(n_near), nf = 4 - nn;

    int pt_n, pb_n, pl_n, pr_n;
    window_pad_host(H, 8, static_cast<int>(near_shift), pt_n, pb_n);
    window_pad_host(W, 8, static_cast<int>(near_shift), pl_n, pr_n);
    int nh_n = (H + pt_n + pb_n) / 8, nw_n = (W + pl_n + pr_n) / 8;

    int nh_f = H / 32 + 1, nw_f = W / 32 + 1;
    int n_e = 2 * (nh_f - 2) + 2 * (nw_f - 2);
    int n_i = (nh_f - 2) * (nw_f - 2);

    auto dqkvg = torch::empty({B, H, W, 448}, dg.options());
    auto fopts = dg.options().dtype(torch::kFloat32);
    auto dpq_n = torch::empty({nn, 64, 8}, fopts);
    auto dpk_n = torch::empty({nn, 64, 8}, fopts);
    auto dpq_f = torch::empty({nf, 1024, 8}, fopts);
    auto dpk_f = torch::empty({nf, 1024, 8}, fopts);

    auto stream = at::cuda::getCurrentCUDAStream();
    auto launch = [&](auto dummy_t, auto dummy_pt) {
        using T = decltype(dummy_t);
        using PtrT = decltype(dummy_pt);
        int64_t n_dq = B * H * W * 56;
        bifocal_pack_w32compact_bwd_dqkvg_kernel<T><<<(n_dq + 255) / 256, 256, 0, stream>>>(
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
            B, H, W, nn, nf, pt_n, pb_n, pl_n, pr_n, nh_n, nw_n, nh_f, nw_f, n_e, n_i);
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
    };
    if (dg.scalar_type() == torch::kBFloat16) {
        launch(__nv_bfloat16{}, at::BFloat16{});
    } else {
        launch(__half{}, at::Half{});
    }
    return {dqkvg, dpq_n, dpk_n, dpq_f, dpk_f};
}

torch::Tensor bifocal_unpack_gate_std_fwd(
    const torch::Tensor& o_near, const torch::Tensor& o_far, const torch::Tensor& gate,
    int64_t n_near, int64_t near_shift, int64_t far_shift) {
    const c10::cuda::CUDAGuard device_guard(gate.device());
    auto on = o_near.contiguous(), of = o_far.contiguous(), g = gate.contiguous();
    int B = g.size(0), H = g.size(1), W = g.size(2);
    int nn = static_cast<int>(n_near), nf = 4 - nn;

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
    int64_t n = static_cast<int64_t>(B) * H * W * 16;
    auto stream = at::cuda::getCurrentCUDAStream();
    if (g.scalar_type() == torch::kBFloat16) {
        bifocal_unpack_gate_std_fwd_kernel<__nv_bfloat16><<<(n + 255) / 256, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(on.data_ptr<at::BFloat16>()),
            nf > 0 ? reinterpret_cast<const __nv_bfloat16*>(of.data_ptr<at::BFloat16>()) : nullptr,
            reinterpret_cast<const __nv_bfloat16*>(g.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
            B, H, W, nn, nf, pt_n, pl_n, nh_n, nw_n, pt_f, pl_f, nh_f, nw_f);
    } else {
        bifocal_unpack_gate_std_fwd_kernel<__half><<<(n + 255) / 256, 256, 0, stream>>>(
            reinterpret_cast<const __half*>(on.data_ptr<at::Half>()),
            nf > 0 ? reinterpret_cast<const __half*>(of.data_ptr<at::Half>()) : nullptr,
            reinterpret_cast<const __half*>(g.data_ptr<at::Half>()),
            reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
            B, H, W, nn, nf, pt_n, pl_n, nh_n, nw_n, pt_f, pl_f, nh_f, nw_f);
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
    int nn = static_cast<int>(n_near), nf = 4 - nn;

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
        int64_t n_pix = static_cast<int64_t>(B) * H * W * 16;
        unpack_gate_bwd_dgate_std_kernel<T><<<(n_pix + 255) / 256, 256, 0, stream>>>(
            reinterpret_cast<const T*>(dq.data_ptr<PtrT>()),
            reinterpret_cast<const T*>(on.data_ptr<PtrT>()),
            nf > 0 ? reinterpret_cast<const T*>(of.data_ptr<PtrT>()) : nullptr,
            reinterpret_cast<const T*>(g.data_ptr<PtrT>()),
            reinterpret_cast<T*>(dgate.data_ptr<PtrT>()),
            near_pad ? nullptr : reinterpret_cast<T*>(do_near.data_ptr<PtrT>()),
            (nf == 0 || far_pad) ? nullptr : reinterpret_cast<T*>(do_far.data_ptr<PtrT>()),
            B, H, W, nn, nf, pt_n, pl_n, nh_n, nw_n, pt_f, pl_f, nh_f, nw_f);
        if (near_pad) {
            int64_t n_w = static_cast<int64_t>(B) * nh_n * nw_n * nn * 64 * 4;
            unpack_gate_bwd_padded_do_kernel<T><<<(n_w + 255) / 256, 256, 0, stream>>>(
                reinterpret_cast<const T*>(dq.data_ptr<PtrT>()),
                reinterpret_cast<const T*>(g.data_ptr<PtrT>()),
                reinterpret_cast<T*>(do_near.data_ptr<PtrT>()),
                B, H, W, 8, pt_n, pl_n, nh_n, nw_n, 0, nn);
        }
        if (nf > 0 && far_pad) {
            int64_t n_w = static_cast<int64_t>(B) * nh_f * nw_f * nf * 1024 * 4;
            unpack_gate_bwd_padded_do_kernel<T><<<(n_w + 255) / 256, 256, 0, stream>>>(
                reinterpret_cast<const T*>(dq.data_ptr<PtrT>()),
                reinterpret_cast<const T*>(g.data_ptr<PtrT>()),
                reinterpret_cast<T*>(do_far.data_ptr<PtrT>()),
                B, H, W, 32, pt_f, pl_f, nh_f, nw_f, nn, nf);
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
    int nn = static_cast<int>(n_near), nf = 4 - nn;

    int pt_n, pb_n, pl_n, pr_n;
    window_pad_host(H, 8, static_cast<int>(near_shift), pt_n, pb_n);
    window_pad_host(W, 8, static_cast<int>(near_shift), pl_n, pr_n);
    int nh_n = (H + pt_n + pb_n) / 8, nw_n = (W + pl_n + pr_n) / 8;
    int nh_f = H / 32 + 1, nw_f = W / 32 + 1;
    int n_e = 2 * (nh_f - 2) + 2 * (nw_f - 2);
    int n_i = (nh_f - 2) * (nw_f - 2);

    auto out = torch::empty_like(g);
    int64_t n = static_cast<int64_t>(B) * H * W * 16;
    auto stream = at::cuda::getCurrentCUDAStream();
    if (g.scalar_type() == torch::kBFloat16) {
        bifocal_unpack_gate_w32compact_fwd_kernel<__nv_bfloat16><<<(n + 255) / 256, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(on.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(oc.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(oe.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(oi.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(g.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
            B, H, W, nn, nf, pt_n, pl_n, nh_n, nw_n, nh_f, nw_f, n_e, n_i);
    } else {
        bifocal_unpack_gate_w32compact_fwd_kernel<__half><<<(n + 255) / 256, 256, 0, stream>>>(
            reinterpret_cast<const __half*>(on.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(oc.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(oe.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(oi.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(g.data_ptr<at::Half>()),
            reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
            B, H, W, nn, nf, pt_n, pl_n, nh_n, nw_n, nh_f, nw_f, n_e, n_i);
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
    int nn = static_cast<int>(n_near), nf = 4 - nn;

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
        int64_t n_pix = static_cast<int64_t>(B) * H * W * 16;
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
            B, H, W, nn, nf, pt_n, pl_n, nh_n, nw_n, nh_f, nw_f, n_e, n_i);
        if (near_pad) {
            int64_t n_w = static_cast<int64_t>(B) * nh_n * nw_n * nn * 64 * 4;
            unpack_gate_bwd_padded_do_kernel<T><<<(n_w + 255) / 256, 256, 0, stream>>>(
                reinterpret_cast<const T*>(dq.data_ptr<PtrT>()),
                reinterpret_cast<const T*>(g.data_ptr<PtrT>()),
                reinterpret_cast<T*>(do_near.data_ptr<PtrT>()),
                B, H, W, 8, pt_n, pl_n, nh_n, nw_n, 0, nn);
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
    int nn = static_cast<int>(n_near), nf = 4 - nn;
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
    auto gate_out = torch::empty({B, H, W, 128}, opts);

    auto stream = at::cuda::getCurrentCUDAStream();
    auto launch = [&](auto dummy_t, auto dummy_pt) {
        using T = decltype(dummy_t);
        using PtrT = decltype(dummy_pt);
        const T* qkvg_p = reinterpret_cast<const T*>(qkvg_c.data_ptr<PtrT>());
        int64_t nn_tot = static_cast<int64_t>(B) * nh_n * nw_n * nn * 64 * 4;
        pack_window_qkv_fwd_kernel<T><<<(nn_tot + 255) / 256, 256, 0, stream>>>(
            qkvg_p, pqn_c.data_ptr<float>(), pkn_c.data_ptr<float>(),
            reinterpret_cast<T*>(q_n.data_ptr<PtrT>()),
            reinterpret_cast<T*>(k_n.data_ptr<PtrT>()),
            reinterpret_cast<T*>(v_n.data_ptr<PtrT>()),
            B, H, W, 8, pt_n, pb_n, pl_n, pr_n, nh_n, nw_n, 0, nn);
        int64_t nqi = static_cast<int64_t>(B) * nf * nt * 256 * 4;
        iet_pack_q_fwd_kernel<T><<<(nqi + 255) / 256, 256, 0, stream>>>(
            qkvg_p, pql_c.data_ptr<float>(), reinterpret_cast<T*>(q_iet.data_ptr<PtrT>()),
            B, H, W, pb_i, pr_i, th, tw, nn, nf);
        int64_t nkvi = static_cast<int64_t>(B) * nf * nt * 1024 * 4;
        iet_pack_kv_rot_fwd_kernel<T><<<(nkvi + 255) / 256, 256, 0, stream>>>(
            qkvg_p, ids_c.data_ptr<int64_t>(), pkl_c.data_ptr<float>(),
            cy_c.data_ptr<float>(), sy_c.data_ptr<float>(), cx_c.data_ptr<float>(), sx_c.data_ptr<float>(),
            reinterpret_cast<T*>(k_iet.data_ptr<PtrT>()),
            reinterpret_cast<T*>(v_iet.data_ptr<PtrT>()),
            B, H, W, pb_i, pr_i, th, tw, nn, nf);
        int64_t npix = static_cast<int64_t>(B) * H * W;
        copy_gate_from_qkvg_kernel<T><<<(npix * 16 + 255) / 256, 256, 0, stream>>>(
            qkvg_p, reinterpret_cast<T*>(gate_out.data_ptr<PtrT>()), npix);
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

    int nn = static_cast<int>(n_near), nf = 4 - nn;
    int pt_n, pb_n, pl_n, pr_n;
    window_pad_host(H, 8, static_cast<int>(near_shift), pt_n, pb_n);
    window_pad_host(W, 8, static_cast<int>(near_shift), pl_n, pr_n);
    int nh_n = (H + pt_n + pb_n) / 8, nw_n = (W + pl_n + pr_n) / 8;

    int pb_i = (16 - (H % 16)) % 16, pr_i = (16 - (W % 16)) % 16;
    int th = (H + pb_i) / 16, tw = (W + pr_i) / 16, nt = th * tw;

    auto dqkvg = torch::empty({B, H, W, 448}, dg.options());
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
            const int n_slots = 56 - 7 * nf;
            const int64_t n_nqg = B * H * W * n_slots;
            iet_bwd_near_q_gate_kernel<T><<<(n_nqg + 255) / 256, 256, 0, stream>>>(
                reinterpret_cast<const T*>(dqn.data_ptr<PtrT>()),
                reinterpret_cast<const T*>(dkn.data_ptr<PtrT>()),
                reinterpret_cast<const T*>(dvn.data_ptr<PtrT>()),
                reinterpret_cast<const T*>(dqi.data_ptr<PtrT>()),
                reinterpret_cast<const T*>(dg.data_ptr<PtrT>()),
                reinterpret_cast<T*>(dqkvg.data_ptr<PtrT>()),
                B, H, W, nn, nf, pt_n, pb_n, pl_n, pr_n, nh_n, nw_n, th, tw);
            const int64_t tot_warps = static_cast<int64_t>(B) * nf * nt * 32;
            iet_bwd_far_kv_coherent_kernel<T><<<(tot_warps + 7) / 8, 256, 0, stream>>>(
                reinterpret_cast<const T*>(dki.data_ptr<PtrT>()),
                reinterpret_cast<const T*>(dvi.data_ptr<PtrT>()),
                inv_mask_ptr,
                reinterpret_cast<T*>(dqkvg.data_ptr<PtrT>()),
                B, H, W, nn, nf, th, tw);
        } else {
            int64_t n_dq = B * H * W * 56;
            iet_pack_rot_bwd_dqkvg_kernel<T><<<(n_dq + 255) / 256, 256, 0, stream>>>(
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
    int nn = static_cast<int>(n_near), nf = 4 - nn;
    int pt_n, pb_n, pl_n, pr_n;
    window_pad_host(H, 8, static_cast<int>(near_shift), pt_n, pb_n);
    window_pad_host(W, 8, static_cast<int>(near_shift), pl_n, pr_n);
    int nh_n = (H + pt_n + pb_n) / 8, nw_n = (W + pl_n + pr_n) / 8;
    int pb_i = (16 - (H % 16)) % 16, pr_i = (16 - (W % 16)) % 16;
    int th = (H + pb_i) / 16, tw = (W + pr_i) / 16;

    auto out = torch::empty_like(g);
    int64_t n = static_cast<int64_t>(B) * H * W * 16;
    auto stream = at::cuda::getCurrentCUDAStream();
    if (g.scalar_type() == torch::kBFloat16) {
        iet_unpack_gate_fwd_kernel<__nv_bfloat16><<<(n + 255) / 256, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(on.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(oi.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(g.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
            B, H, W, nn, nf, pt_n, pl_n, nh_n, nw_n, th, tw);
    } else {
        iet_unpack_gate_fwd_kernel<__half><<<(n + 255) / 256, 256, 0, stream>>>(
            reinterpret_cast<const __half*>(on.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(oi.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(g.data_ptr<at::Half>()),
            reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
            B, H, W, nn, nf, pt_n, pl_n, nh_n, nw_n, th, tw);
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
    int nn = static_cast<int>(n_near), nf = 4 - nn;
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
        int64_t n_pix = static_cast<int64_t>(B) * H * W * 16;
        iet_unpack_gate_bwd_dgate_kernel<T><<<(n_pix + 255) / 256, 256, 0, stream>>>(
            reinterpret_cast<const T*>(dq.data_ptr<PtrT>()),
            reinterpret_cast<const T*>(on.data_ptr<PtrT>()),
            reinterpret_cast<const T*>(oi.data_ptr<PtrT>()),
            reinterpret_cast<const T*>(g.data_ptr<PtrT>()),
            reinterpret_cast<T*>(dgate.data_ptr<PtrT>()),
            near_pad ? nullptr : reinterpret_cast<T*>(do_near.data_ptr<PtrT>()),
            iet_pad ? nullptr : reinterpret_cast<T*>(do_iet.data_ptr<PtrT>()),
            B, H, W, nn, nf, pt_n, pl_n, nh_n, nw_n, th, tw);
        if (near_pad) {
            int64_t n_w = static_cast<int64_t>(B) * nh_n * nw_n * nn * 64 * 4;
            unpack_gate_bwd_padded_do_kernel<T><<<(n_w + 255) / 256, 256, 0, stream>>>(
                reinterpret_cast<const T*>(dq.data_ptr<PtrT>()),
                reinterpret_cast<const T*>(g.data_ptr<PtrT>()),
                reinterpret_cast<T*>(do_near.data_ptr<PtrT>()),
                B, H, W, 8, pt_n, pl_n, nh_n, nw_n, 0, nn);
        }
        if (iet_pad) {
            int64_t n_i = static_cast<int64_t>(B) * nf * th * tw * 256 * 4;
            iet_unpack_bwd_padded_do_kernel<T><<<(n_i + 255) / 256, 256, 0, stream>>>(
                reinterpret_cast<const T*>(dq.data_ptr<PtrT>()),
                reinterpret_cast<const T*>(g.data_ptr<PtrT>()),
                reinterpret_cast<T*>(do_iet.data_ptr<PtrT>()),
                B, H, W, th, tw, nn, nf);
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

}  // namespace fr_train
