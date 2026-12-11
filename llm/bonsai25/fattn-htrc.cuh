#pragma once

#include "common.cuh"
#include "ggml-common.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <type_traits>
#include <unordered_map>

// Global dirty flag defined in fattn.cu and consumed in ggml-cuda.cu so one eager
// decode step rebuilds HTRC page bounds after prefill before CUDA graph capture.
std::atomic<bool> & ggml_cuda_htrc_dirty_flag();

namespace ggml_htrc {

static constexpr int kHtrcSplits    = 64;
static constexpr int kMacroFactor   = 16;  // 16 leaf pages per macro-page (512 tok @ page=32)
static constexpr int kMaxMacroK     = 256; // max 4096 candidate leaf pages in 2-level mode

__device__ __forceinline__ float htrc_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float htrc_warp_max(float v) {
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

template <ggml_type TYPE_KV>
__device__ __forceinline__ float htrc_load_kv_elem(const char * __restrict__ row_ptr, int b, int lane) {
    if constexpr (TYPE_KV == GGML_TYPE_Q8_0) {
        const block_q8_0 * blk = reinterpret_cast<const block_q8_0 *>(row_ptr) + b;
        return __half2float(blk->d) * static_cast<float>(blk->qs[lane]);
    } else if constexpr (TYPE_KV == GGML_TYPE_Q4_0) {
        const block_q4_0 * blk = reinterpret_cast<const block_q4_0 *>(row_ptr) + b;
        const uint8_t packed = blk->qs[lane & 15];
        const int q = (lane < 16) ? (static_cast<int>(packed & 0x0Fu) - 8) : (static_cast<int>(packed >> 4) - 8);
        return __half2float(blk->d) * static_cast<float>(q);
    } else {
        const half * hrow = reinterpret_cast<const half *>(row_ptr);
        return __half2float(hrow[b * 32 + lane]);
    }
}

// Coalesced even-pair loader (l0 in {0, 2, ..., 30}) returning half2 for shared-KV staging.
template <ggml_type TYPE_KV>
__device__ __forceinline__ half2 htrc_load_kv_pair(const char * __restrict__ row_ptr, int b, int l0) {
    if constexpr (TYPE_KV == GGML_TYPE_Q8_0) {
        const block_q8_0 * blk = reinterpret_cast<const block_q8_0 *>(row_ptr) + b;
        const float d = __half2float(blk->d);
        return __floats2half2_rn(d * static_cast<float>(blk->qs[l0]),
                                 d * static_cast<float>(blk->qs[l0 + 1]));
    } else if constexpr (TYPE_KV == GGML_TYPE_Q4_0) {
        const block_q4_0 * blk = reinterpret_cast<const block_q4_0 *>(row_ptr) + b;
        const float d = __half2float(blk->d);
        if (l0 < 16) {
            const int q0 = static_cast<int>(blk->qs[l0]     & 0x0Fu) - 8;
            const int q1 = static_cast<int>(blk->qs[l0 + 1] & 0x0Fu) - 8;
            return __floats2half2_rn(d * static_cast<float>(q0), d * static_cast<float>(q1));
        } else {
            const int q0 = static_cast<int>(blk->qs[l0 - 16] >> 4) - 8;
            const int q1 = static_cast<int>(blk->qs[l0 - 15] >> 4) - 8;
            return __floats2half2_rn(d * static_cast<float>(q0), d * static_cast<float>(q1));
        }
    } else {
        const half2 * h2 = reinterpret_cast<const half2 *>(row_ptr);
        return h2[b * 16 + (l0 >> 1)];
    }
}

// Kernel 0a: Build FP16 leaf (k_min, k_max) bounding boxes + page_valid for all pages of K.
// Grid: (n_kv, n_pages), Block: D threads (128 or 256).
template <int D, ggml_type TYPE_K>
__global__ void __launch_bounds__(D) k_ggml_htrc_build_all(
        const char * __restrict__ K_ptr,
        const half * __restrict__ mask_h,
        int kv_len,
        int64_t nb11,
        int64_t nb12,
        int n_kv,
        int page_size,
        int max_pages,
        half * __restrict__ d_kmin,
        half * __restrict__ d_kmax,
        uint8_t * __restrict__ d_pvalid) {
    const int kh = blockIdx.x;
    const int pg = blockIdx.y;
    const int d  = threadIdx.x;
    if (kh >= n_kv || pg >= max_pages) return;

    const int b    = d >> 5;
    const int lane = d & 31;
    const int t0   = pg * page_size;
    const int t1   = min(t0 + page_size, kv_len);

    float mn =  1e30f;
    float mx = -1e30f;
    bool any = false;
    const char * k_head = K_ptr + static_cast<size_t>(kh) * nb12;
    for (int t = t0; t < t1; ++t) {
        if (mask_h && __half2float(mask_h[t]) < -1e4f) continue;
        any = true;
        const float val = htrc_load_kv_elem<TYPE_K>(k_head + static_cast<size_t>(t) * nb11, b, lane);
        mn = fminf(mn, val);
        mx = fmaxf(mx, val);
    }

    const size_t idx = (static_cast<size_t>(pg) * n_kv + kh) * D + d;
    d_kmin[idx] = __float2half_rn(any ? mn : 0.0f);
    d_kmax[idx] = __float2half_rn(any ? mx : 0.0f);
    if (d == 0 && kh == 0) {
        d_pvalid[pg] = any ? 1 : 0;
    }
}

// Kernel 0b: Build Level-1 macro-page bounding boxes (16 leaf pages per macro-page).
// Grid: (n_kv, n_macro), Block: D threads.
template <int D>
__global__ void __launch_bounds__(D) k_ggml_htrc_build_macro_all(
        int n_kv,
        int n_pages,
        int n_macro,
        const half * __restrict__ d_kmin,
        const half * __restrict__ d_kmax,
        const uint8_t * __restrict__ d_pvalid,
        half * __restrict__ d_mkmin,
        half * __restrict__ d_mkmax,
        uint8_t * __restrict__ d_mvalid) {
    const int kh = blockIdx.x;
    const int mp = blockIdx.y;
    const int d  = threadIdx.x;
    if (kh >= n_kv || mp >= n_macro) return;

    const int p0 = mp * kMacroFactor;
    const int p1 = min(p0 + kMacroFactor, n_pages);
    float mn =  1e30f;
    float mx = -1e30f;
    bool any = false;
    for (int pg = p0; pg < p1; ++pg) {
        if (!d_pvalid[pg]) continue;
        any = true;
        const size_t idx = (static_cast<size_t>(pg) * n_kv + kh) * D + d;
        mn = fminf(mn, __half2float(d_kmin[idx]));
        mx = fmaxf(mx, __half2float(d_kmax[idx]));
    }
    const size_t midx = (static_cast<size_t>(mp) * n_kv + kh) * D + d;
    d_mkmin[midx] = __float2half_rn(any ? mn : 0.0f);
    d_mkmax[midx] = __float2half_rn(any ? mx : 0.0f);
    if (d == 0 && kh == 0) {
        d_mvalid[mp] = any ? 1 : 0;
    }
}

// Kernel 1a: Find highest valid page index from mask (CUDA-Graph safe, O(n_pages) instead of O(kv_len)).
__global__ void __launch_bounds__(256) k_ggml_htrc_find_last_valid(
        const half * __restrict__ mask_h,
        int kv_len,
        int page_size,
        int max_pages,
        int32_t * __restrict__ d_last_valid_page) {
    const int tid = threadIdx.x;
    int best_pg = 0;
    if (!mask_h) {
        best_pg = max_pages - 1;
    } else {
        // Check first token of each page (32x-64x fewer memory loads than scanning every token).
        for (int pg = tid; pg < max_pages; pg += 256) {
            const int t0 = pg * page_size;
            if (t0 < kv_len && __half2float(mask_h[t0]) > -1e4f) {
                best_pg = pg;
            }
        }
    }
    __shared__ int sh[8];
    const int warp = tid >> 5;
    const int lane = tid & 31;
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        best_pg = max(best_pg, __shfl_xor_sync(0xFFFFFFFFu, best_pg, off));
    }
    if (lane == 0) sh[warp] = best_pg;
    __syncthreads();
    if (tid == 0) {
        int m = sh[0];
        for (int w = 1; w < 8; ++w) m = max(m, sh[w]);
        if (m >= max_pages) m = max_pages - 1;
        d_last_valid_page[0] = m;
    }
}

// Kernel 1b: Update last 2 valid leaf pages on every decode step (CUDA-Graph safe).
template <int D, ggml_type TYPE_K>
__global__ void __launch_bounds__(D) k_ggml_htrc_update_tail(
        const char * __restrict__ K_ptr,
        const half * __restrict__ mask_h,
        int kv_len,
        int64_t nb11,
        int64_t nb12,
        int n_kv,
        int page_size,
        int max_pages,
        const int32_t * __restrict__ d_last_valid_page,
        half * __restrict__ d_kmin,
        half * __restrict__ d_kmax,
        uint8_t * __restrict__ d_pvalid) {
    const int kh = blockIdx.x;
    const int pg = d_last_valid_page[0] - static_cast<int>(blockIdx.y);
    const int d  = threadIdx.x;
    if (kh >= n_kv || pg < 0 || pg >= max_pages) return;

    const int b    = d >> 5;
    const int lane = d & 31;
    const int t0   = pg * page_size;
    const int t1   = min(t0 + page_size, kv_len);

    float mn =  1e30f;
    float mx = -1e30f;
    bool any = false;
    const char * k_head = K_ptr + static_cast<size_t>(kh) * nb12;
    for (int t = t0; t < t1; ++t) {
        if (mask_h && __half2float(mask_h[t]) < -1e4f) continue;
        any = true;
        const float val = htrc_load_kv_elem<TYPE_K>(k_head + static_cast<size_t>(t) * nb11, b, lane);
        mn = fminf(mn, val);
        mx = fmaxf(mx, val);
    }

    const size_t idx = (static_cast<size_t>(pg) * n_kv + kh) * D + d;
    if (any) {
        d_kmin[idx] = __float2half_rn(mn);
        d_kmax[idx] = __float2half_rn(mx);
    }
    if (d == 0 && kh == 0) {
        d_pvalid[pg] = any ? 1 : 0;
    }
}

// Kernel 1c: Update last 2 macro-pages after tail leaf update (CUDA-Graph safe).
template <int D>
__global__ void __launch_bounds__(D) k_ggml_htrc_update_tail_macro(
        int n_kv,
        int n_pages,
        int n_macro,
        const int32_t * __restrict__ d_last_valid_page,
        const half * __restrict__ d_kmin,
        const half * __restrict__ d_kmax,
        const uint8_t * __restrict__ d_pvalid,
        half * __restrict__ d_mkmin,
        half * __restrict__ d_mkmax,
        uint8_t * __restrict__ d_mvalid) {
    const int kh = blockIdx.x;
    const int mp = (d_last_valid_page[0] / kMacroFactor) - static_cast<int>(blockIdx.y);
    const int d  = threadIdx.x;
    if (kh >= n_kv || mp < 0 || mp >= n_macro) return;

    const int p0 = mp * kMacroFactor;
    const int p1 = min(p0 + kMacroFactor, n_pages);
    float mn =  1e30f;
    float mx = -1e30f;
    bool any = false;
    for (int pg = p0; pg < p1; ++pg) {
        if (!d_pvalid[pg]) continue;
        any = true;
        const size_t idx = (static_cast<size_t>(pg) * n_kv + kh) * D + d;
        mn = fminf(mn, __half2float(d_kmin[idx]));
        mx = fmaxf(mx, __half2float(d_kmax[idx]));
    }
    const size_t midx = (static_cast<size_t>(mp) * n_kv + kh) * D + d;
    if (any) {
        d_mkmin[midx] = __float2half_rn(mn);
        d_mkmax[midx] = __float2half_rn(mx);
    }
    if (d == 0 && kh == 0) {
        d_mvalid[mp] = any ? 1 : 0;
    }
}

// ==================== 1-LEVEL SCORER + TOPK (with half2 + neighbor dilation) ====================

template <int D, int GQA>
__global__ void __launch_bounds__(256) k_ggml_htrc_score_pages_1lvl(
        const char * __restrict__ Q_ptr,
        int64_t nb02,
        float scale,
        float lambda_r,
        int n_kv,
        int max_pages,
        int sink_pages,
        int mid_pages,
        int recent_pages,
        const int32_t * __restrict__ d_last_valid_page,
        const half * __restrict__ d_kmin,
        const half * __restrict__ d_kmax,
        const uint8_t * __restrict__ d_pvalid,
        float * __restrict__ d_scores) {
    const int kh = blockIdx.x;
    if (kh >= n_kv) return;

    const int total_pages = min(max_pages, d_last_valid_page[0] + 1);
    const int first_mid   = sink_pages;
    const int last_mid    = total_pages - recent_pages;
    if (last_mid - first_mid <= mid_pages) return;

    const int tid      = threadIdx.x;
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int w_global = blockIdx.y * 8 + warp;
    const int w_stride = gridDim.y * 8;

    constexpr int N_H2 = D / 64;
    float q0[GQA][N_H2], q1[GQA][N_H2];
    const int h0 = kh * GQA;
#pragma unroll
    for (int r = 0; r < GQA; ++r) {
        const float * qh = reinterpret_cast<const float *>(Q_ptr + static_cast<size_t>(h0 + r) * nb02);
#pragma unroll
        for (int j = 0; j < N_H2; ++j) {
            const int d = (j * 32 + lane) * 2;
            q0[r][j] = qh[d];
            q1[r][j] = qh[d + 1];
        }
    }

    for (int pg = first_mid + w_global; pg < last_mid; pg += w_stride) {
        if (!d_pvalid[pg]) {
            if (lane == 0) {
#pragma unroll
                for (int r = 0; r < GQA; ++r) {
                    d_scores[(static_cast<size_t>(kh) * GQA + r) * max_pages + pg] = -1e30f;
                }
            }
            continue;
        }
        const size_t base2 = (static_cast<size_t>(pg) * n_kv + kh) * (D / 2);
        const half2 * kmin2 = reinterpret_cast<const half2 *>(d_kmin) + base2;
        const half2 * kmax2 = reinterpret_cast<const half2 *>(d_kmax) + base2;

        float acc[GQA];
#pragma unroll
        for (int r = 0; r < GQA; ++r) acc[r] = 0.0f;

#pragma unroll
        for (int j = 0; j < N_H2; ++j) {
            const float2 mn = __half22float2(kmin2[j * 32 + lane]);
            const float2 mx = __half22float2(kmax2[j * 32 + lane]);
            const float mid0 = 0.5f * (mn.x + mx.x);
            const float rad0 = 0.5f * (mx.x - mn.x) * lambda_r;
            const float mid1 = 0.5f * (mn.y + mx.y);
            const float rad1 = 0.5f * (mx.y - mn.y) * lambda_r;
#pragma unroll
            for (int r = 0; r < GQA; ++r) {
                const float v0 = q0[r][j];
                const float v1 = q1[r][j];
                acc[r] = fmaf(v0, mid0, fmaf(fabsf(v0), rad0, acc[r]));
                acc[r] = fmaf(v1, mid1, fmaf(fabsf(v1), rad1, acc[r]));
            }
        }
#pragma unroll
        for (int r = 0; r < GQA; ++r) {
            const float s = htrc_warp_sum(acc[r]) * scale;
            if (lane == 0) {
                d_scores[(static_cast<size_t>(kh) * GQA + r) * max_pages + pg] = s;
            }
        }
    }
}

template <int GQA>
__global__ void __launch_bounds__(256) k_ggml_htrc_topk_pages_1lvl(
        int n_kv,
        int max_pages,
        int max_sel,
        int sink_pages,
        int mid_pages,
        int recent_pages,
        float halo_margin,
        const int32_t * __restrict__ d_last_valid_page,
        const uint8_t * __restrict__ d_pvalid,
        const float * __restrict__ d_scores,
        int32_t * __restrict__ d_sel_pages,
        int32_t * __restrict__ d_n_sel) {
    const int kh = blockIdx.x;
    if (kh >= n_kv) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int total_pages = min(max_pages, d_last_valid_page[0] + 1);
    int32_t * out_pages = d_sel_pages + static_cast<size_t>(kh) * max_sel;

    if (total_pages <= sink_pages + mid_pages + recent_pages) {
        const int lim = min(total_pages, max_sel);
        for (int p = tid; p < lim; p += 256) out_pages[p] = p;
        if (tid == 0) d_n_sel[kh] = lim;
        return;
    }

    const int first_mid = sink_pages;
    const int last_mid  = total_pages - recent_pages;
    const int n_mid     = last_mid - first_mid;

    __shared__ int   hist[2048];
    __shared__ float sh_c[kMaxMacroK * kMacroFactor]; // 4096 floats = 16 KB (covers up to 256K @ page=64!)
    __shared__ float wmax[GQA][8];
    __shared__ float hmax[GQA];
    __shared__ int   cut_b;
    __shared__ int   out_cnt;

    for (int i = tid; i < 2048; i += 256) hist[i] = 0;

    float lm[GQA];
#pragma unroll
    for (int r = 0; r < GQA; ++r) lm[r] = -1e30f;

    for (int p = first_mid + tid; p < last_mid; p += 256) {
        if (!d_pvalid[p]) continue;
#pragma unroll
        for (int r = 0; r < GQA; ++r) {
            const float s = d_scores[(static_cast<size_t>(kh) * GQA + r) * max_pages + p];
            lm[r] = fmaxf(lm[r], s);
        }
    }
#pragma unroll
    for (int r = 0; r < GQA; ++r) {
        lm[r] = htrc_warp_max(lm[r]);
        if (lane == 0) wmax[r][warp] = lm[r];
    }
    __syncthreads();
    if (tid < GQA) {
        float bm = wmax[tid][0];
        for (int w = 1; w < 8; ++w) bm = fmaxf(bm, wmax[tid][w]);
        hmax[tid] = bm;
    }
    __syncthreads();

    const bool use_sh = (n_mid <= kMaxMacroK * kMacroFactor);
    if (use_sh) {
        for (int i = tid; i < n_mid; i += 256) {
            const int p = first_mid + i;
            if (!d_pvalid[p]) {
                sh_c[i] = -1e30f;
                continue;
            }
            float c = -1e30f;
#pragma unroll
            for (int r = 0; r < GQA; ++r) {
                c = fmaxf(c, d_scores[(static_cast<size_t>(kh) * GQA + r) * max_pages + p] - hmax[r]);
            }
            sh_c[i] = c;
        }
        __syncthreads();
    }

    auto norm_c_global = [&](int p) -> float {
        if (!d_pvalid[p]) return -1e30f;
        float c = -1e30f;
#pragma unroll
        for (int r = 0; r < GQA; ++r) {
            c = fmaxf(c, d_scores[(static_cast<size_t>(kh) * GQA + r) * max_pages + p] - hmax[r]);
        }
        return c;
    };

    auto bin_of = [&](int p) -> int {
        float c;
        if (use_sh) {
            const int i = p - first_mid;
            c = sh_c[i];
            if (halo_margin >= 0.0f) {
                if (i > 0)         c = fmaxf(c, sh_c[i - 1] - halo_margin);
                if (i + 1 < n_mid) c = fmaxf(c, sh_c[i + 1] - halo_margin);
            }
        } else {
            c = norm_c_global(p);
            if (halo_margin >= 0.0f) {
                if (p > first_mid)    c = fmaxf(c, norm_c_global(p - 1) - halo_margin);
                if (p + 1 < last_mid) c = fmaxf(c, norm_c_global(p + 1) - halo_margin);
            }
        }
        if (c <= -24.0f) return 0;
        int b = static_cast<int>((c + 24.0f) * (2046.0f / 24.0f)) + 1;
        return max(1, min(2047, b));
    };

    for (int p = first_mid + tid; p < last_mid; p += 256) {
        if (!d_pvalid[p]) continue;
        atomicAdd(&hist[bin_of(p)], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int cum = 0;
        int cb = 0;
        for (int b = 2047; b >= 0; --b) {
            cum += hist[b];
            if (cum >= mid_pages) { cb = b; break; }
        }
        cut_b = cb;
        out_cnt = sink_pages;
    }
    __syncthreads();

    const int cb = cut_b;
    const int mid_limit = min(sink_pages + mid_pages, max_sel - recent_pages);

    for (int p = first_mid + tid; p < last_mid; p += 256) {
        if (!d_pvalid[p]) continue;
        if (bin_of(p) > cb) {
            const int idx = atomicAdd(&out_cnt, 1);
            if (idx < mid_limit) out_pages[idx] = p;
        }
    }
    __syncthreads();

    for (int p = first_mid + tid; p < last_mid; p += 256) {
        if (!d_pvalid[p]) continue;
        if (bin_of(p) == cb) {
            const int idx = atomicAdd(&out_cnt, 1);
            if (idx < mid_limit) out_pages[idx] = p;
        }
    }
    __syncthreads();

    const int mid_end = min(out_cnt, mid_limit);
    for (int i = tid; i < sink_pages; i += 256) out_pages[i] = i;
    for (int i = tid; i < recent_pages; i += 256) out_pages[mid_end + i] = last_mid + i;
    if (tid == 0) d_n_sel[kh] = mid_end + recent_pages;
}

// ==================== 2-LEVEL MACRO-PAGE SCORER + TOPK (>64K) ====================

// Stage 1a: Score all macro-pages (16 leaf pages = 512 tokens each) with exact upper bound (lambda=1.0).
template <int D, int GQA>
__global__ void __launch_bounds__(256) k_ggml_htrc_score_macro(
        const char * __restrict__ Q_ptr,
        int64_t nb02,
        float scale,
        int n_kv,
        int max_pages,
        int n_macro,
        int sink_pages,
        int mid_pages,
        int recent_pages,
        const int32_t * __restrict__ d_last_valid_page,
        const half * __restrict__ d_mkmin,
        const half * __restrict__ d_mkmax,
        const uint8_t * __restrict__ d_mvalid,
        float * __restrict__ d_mscores) {
    const int kh = blockIdx.x;
    if (kh >= n_kv) return;

    const int total_pages = min(max_pages, d_last_valid_page[0] + 1);
    const int first_mid   = sink_pages;
    const int last_mid    = total_pages - recent_pages;
    if (last_mid - first_mid <= mid_pages) return;

    const int mp_first = first_mid / kMacroFactor;
    const int mp_last  = min(n_macro, (last_mid + kMacroFactor - 1) / kMacroFactor);

    const int tid      = threadIdx.x;
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int w_global = blockIdx.y * 8 + warp;
    const int w_stride = gridDim.y * 8;

    constexpr int N_H2 = D / 64;
    float q0[GQA][N_H2], q1[GQA][N_H2];
    const int h0 = kh * GQA;
#pragma unroll
    for (int r = 0; r < GQA; ++r) {
        const float * qh = reinterpret_cast<const float *>(Q_ptr + static_cast<size_t>(h0 + r) * nb02);
#pragma unroll
        for (int j = 0; j < N_H2; ++j) {
            const int d = (j * 32 + lane) * 2;
            q0[r][j] = qh[d];
            q1[r][j] = qh[d + 1];
        }
    }

    for (int mp = mp_first + w_global; mp < mp_last; mp += w_stride) {
        if (!d_mvalid[mp]) {
            if (lane == 0) {
#pragma unroll
                for (int r = 0; r < GQA; ++r) {
                    d_mscores[(static_cast<size_t>(kh) * GQA + r) * n_macro + mp] = -1e30f;
                }
            }
            continue;
        }
        const size_t base2 = (static_cast<size_t>(mp) * n_kv + kh) * (D / 2);
        const half2 * kmin2 = reinterpret_cast<const half2 *>(d_mkmin) + base2;
        const half2 * kmax2 = reinterpret_cast<const half2 *>(d_mkmax) + base2;

        float acc[GQA];
#pragma unroll
        for (int r = 0; r < GQA; ++r) acc[r] = 0.0f;

#pragma unroll
        for (int j = 0; j < N_H2; ++j) {
            const float2 mn = __half22float2(kmin2[j * 32 + lane]);
            const float2 mx = __half22float2(kmax2[j * 32 + lane]);
            const float mid0 = 0.5f * (mn.x + mx.x);
            const float rad0 = 0.5f * (mx.x - mn.x); // exact upper bound (lambda=1.0)
            const float mid1 = 0.5f * (mn.y + mx.y);
            const float rad1 = 0.5f * (mx.y - mn.y);
#pragma unroll
            for (int r = 0; r < GQA; ++r) {
                const float v0 = q0[r][j];
                const float v1 = q1[r][j];
                acc[r] = fmaf(v0, mid0, fmaf(fabsf(v0), rad0, acc[r]));
                acc[r] = fmaf(v1, mid1, fmaf(fabsf(v1), rad1, acc[r]));
            }
        }
#pragma unroll
        for (int r = 0; r < GQA; ++r) {
            const float s = htrc_warp_sum(acc[r]) * scale;
            if (lane == 0) {
                d_mscores[(static_cast<size_t>(kh) * GQA + r) * n_macro + mp] = s;
            }
        }
    }
}

// Stage 1b: Select Top macro_k macro-pages per KV head.
template <int GQA>
__global__ void __launch_bounds__(256) k_ggml_htrc_topk_macro(
        int n_kv,
        int max_pages,
        int n_macro,
        int macro_k,
        int sink_pages,
        int mid_pages,
        int recent_pages,
        const int32_t * __restrict__ d_last_valid_page,
        const uint8_t * __restrict__ d_mvalid,
        const float * __restrict__ d_mscores,
        int32_t * __restrict__ d_sel_macros,
        int32_t * __restrict__ d_n_sel_macros) {
    const int kh = blockIdx.x;
    if (kh >= n_kv) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int total_pages = min(max_pages, d_last_valid_page[0] + 1);
    const int first_mid   = sink_pages;
    const int last_mid    = total_pages - recent_pages;
    if (last_mid - first_mid <= mid_pages) {
        if (tid == 0) d_n_sel_macros[kh] = 0;
        return;
    }

    const int mp_first = first_mid / kMacroFactor;
    const int mp_last  = min(n_macro, (last_mid + kMacroFactor - 1) / kMacroFactor);
    const int n_avail  = mp_last - mp_first;
    int32_t * out_m    = d_sel_macros + static_cast<size_t>(kh) * macro_k;

    if (n_avail <= macro_k) {
        for (int i = tid; i < n_avail; i += 256) out_m[i] = mp_first + i;
        if (tid == 0) d_n_sel_macros[kh] = n_avail;
        return;
    }

    __shared__ int   hist[2048];
    __shared__ float wmax[GQA][8];
    __shared__ float hmax[GQA];
    __shared__ int   cut_b;
    __shared__ int   out_cnt;

    for (int i = tid; i < 2048; i += 256) hist[i] = 0;

    float lm[GQA];
#pragma unroll
    for (int r = 0; r < GQA; ++r) lm[r] = -1e30f;

    for (int mp = mp_first + tid; mp < mp_last; mp += 256) {
        if (!d_mvalid[mp]) continue;
#pragma unroll
        for (int r = 0; r < GQA; ++r) {
            lm[r] = fmaxf(lm[r], d_mscores[(static_cast<size_t>(kh) * GQA + r) * n_macro + mp]);
        }
    }
#pragma unroll
    for (int r = 0; r < GQA; ++r) {
        lm[r] = htrc_warp_max(lm[r]);
        if (lane == 0) wmax[r][warp] = lm[r];
    }
    __syncthreads();
    if (tid < GQA) {
        float bm = wmax[tid][0];
        for (int w = 1; w < 8; ++w) bm = fmaxf(bm, wmax[tid][w]);
        hmax[tid] = bm;
    }
    __syncthreads();

    auto bin_of = [&](int mp) -> int {
        float c = -1e30f;
#pragma unroll
        for (int r = 0; r < GQA; ++r) {
            c = fmaxf(c, d_mscores[(static_cast<size_t>(kh) * GQA + r) * n_macro + mp] - hmax[r]);
        }
        if (c <= -24.0f) return 0;
        int b = static_cast<int>((c + 24.0f) * (2046.0f / 24.0f)) + 1;
        return max(1, min(2047, b));
    };

    for (int mp = mp_first + tid; mp < mp_last; mp += 256) {
        if (!d_mvalid[mp]) continue;
        atomicAdd(&hist[bin_of(mp)], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int cum = 0;
        int cb = 0;
        for (int b = 2047; b >= 0; --b) {
            cum += hist[b];
            if (cum >= macro_k) { cb = b; break; }
        }
        cut_b = cb;
        out_cnt = 0;
    }
    __syncthreads();

    const int cb = cut_b;
    for (int mp = mp_first + tid; mp < mp_last; mp += 256) {
        if (!d_mvalid[mp]) continue;
        if (bin_of(mp) > cb) {
            const int idx = atomicAdd(&out_cnt, 1);
            if (idx < macro_k) out_m[idx] = mp;
        }
    }
    __syncthreads();
    for (int mp = mp_first + tid; mp < mp_last; mp += 256) {
        if (!d_mvalid[mp]) continue;
        if (bin_of(mp) == cb) {
            const int idx = atomicAdd(&out_cnt, 1);
            if (idx < macro_k) out_m[idx] = mp;
        }
    }
    __syncthreads();
    if (tid == 0) d_n_sel_macros[kh] = min(out_cnt, macro_k);
}

// Stage 2a: Score ONLY leaf pages inside selected macro-pages (compact candidate array).
template <int D, int GQA>
__global__ void __launch_bounds__(256) k_ggml_htrc_score_leaves_sparse(
        const char * __restrict__ Q_ptr,
        int64_t nb02,
        float scale,
        float lambda_r,
        int n_kv,
        int max_pages,
        int macro_k,
        int cand_cap,
        int sink_pages,
        int recent_pages,
        const int32_t * __restrict__ d_last_valid_page,
        const int32_t * __restrict__ d_sel_macros,
        const int32_t * __restrict__ d_n_sel_macros,
        const half * __restrict__ d_kmin,
        const half * __restrict__ d_kmax,
        const uint8_t * __restrict__ d_pvalid,
        int32_t * __restrict__ d_cand_pages,
        float * __restrict__ d_cand_scores) {
    const int kh = blockIdx.x;
    if (kh >= n_kv) return;

    const int n_sel_m = d_n_sel_macros[kh];
    if (n_sel_m <= 0) return;

    const int total_pages = min(max_pages, d_last_valid_page[0] + 1);
    const int first_mid   = sink_pages;
    const int last_mid    = total_pages - recent_pages;
    const int n_cand      = n_sel_m * kMacroFactor;

    const int tid      = threadIdx.x;
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int w_global = blockIdx.y * 8 + warp;
    const int w_stride = gridDim.y * 8;

    constexpr int N_H2 = D / 64;
    float q0[GQA][N_H2], q1[GQA][N_H2];
    const int h0 = kh * GQA;
#pragma unroll
    for (int r = 0; r < GQA; ++r) {
        const float * qh = reinterpret_cast<const float *>(Q_ptr + static_cast<size_t>(h0 + r) * nb02);
#pragma unroll
        for (int j = 0; j < N_H2; ++j) {
            const int d = (j * 32 + lane) * 2;
            q0[r][j] = qh[d];
            q1[r][j] = qh[d + 1];
        }
    }

    const int32_t * sel_m = d_sel_macros + static_cast<size_t>(kh) * macro_k;
    int32_t * cpages = d_cand_pages + static_cast<size_t>(kh) * cand_cap;

    for (int ci = w_global; ci < n_cand; ci += w_stride) {
        const int mp = sel_m[ci >> 4];
        const int pg = mp * kMacroFactor + (ci & (kMacroFactor - 1));
        if (pg < first_mid || pg >= last_mid || !d_pvalid[pg]) {
            if (lane == 0) {
                cpages[ci] = -1;
#pragma unroll
                for (int r = 0; r < GQA; ++r) {
                    d_cand_scores[(static_cast<size_t>(kh) * GQA + r) * cand_cap + ci] = -1e30f;
                }
            }
            continue;
        }

        const size_t base2 = (static_cast<size_t>(pg) * n_kv + kh) * (D / 2);
        const half2 * kmin2 = reinterpret_cast<const half2 *>(d_kmin) + base2;
        const half2 * kmax2 = reinterpret_cast<const half2 *>(d_kmax) + base2;

        float acc[GQA];
#pragma unroll
        for (int r = 0; r < GQA; ++r) acc[r] = 0.0f;

#pragma unroll
        for (int j = 0; j < N_H2; ++j) {
            const float2 mn = __half22float2(kmin2[j * 32 + lane]);
            const float2 mx = __half22float2(kmax2[j * 32 + lane]);
            const float mid0 = 0.5f * (mn.x + mx.x);
            const float rad0 = 0.5f * (mx.x - mn.x) * lambda_r;
            const float mid1 = 0.5f * (mn.y + mx.y);
            const float rad1 = 0.5f * (mx.y - mn.y) * lambda_r;
#pragma unroll
            for (int r = 0; r < GQA; ++r) {
                const float v0 = q0[r][j];
                const float v1 = q1[r][j];
                acc[r] = fmaf(v0, mid0, fmaf(fabsf(v0), rad0, acc[r]));
                acc[r] = fmaf(v1, mid1, fmaf(fabsf(v1), rad1, acc[r]));
            }
        }
        if (lane == 0) cpages[ci] = pg;
#pragma unroll
        for (int r = 0; r < GQA; ++r) {
            const float s = htrc_warp_sum(acc[r]) * scale;
            if (lane == 0) {
                d_cand_scores[(static_cast<size_t>(kh) * GQA + r) * cand_cap + ci] = s;
            }
        }
    }
}

// Stage 2b: Max-normalized GQA pooling + Neighbor-1 dilation + 2048-bin Top-K over compact candidates.
template <int GQA>
__global__ void __launch_bounds__(256) k_ggml_htrc_topk_leaves_sparse(
        int n_kv,
        int max_pages,
        int cand_cap,
        int max_sel,
        int sink_pages,
        int mid_pages,
        int recent_pages,
        float halo_margin,
        const int32_t * __restrict__ d_last_valid_page,
        const int32_t * __restrict__ d_n_sel_macros,
        const int32_t * __restrict__ d_cand_pages,
        const float * __restrict__ d_cand_scores,
        int32_t * __restrict__ d_sel_pages,
        int32_t * __restrict__ d_n_sel) {
    const int kh = blockIdx.x;
    if (kh >= n_kv) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int total_pages = min(max_pages, d_last_valid_page[0] + 1);
    int32_t * out_pages = d_sel_pages + static_cast<size_t>(kh) * max_sel;

    if (total_pages <= sink_pages + mid_pages + recent_pages) {
        const int lim = min(total_pages, max_sel);
        for (int p = tid; p < lim; p += 256) out_pages[p] = p;
        if (tid == 0) d_n_sel[kh] = lim;
        return;
    }

    const int last_mid = total_pages - recent_pages;
    const int n_cand   = min(cand_cap, d_n_sel_macros[kh] * kMacroFactor);
    const int32_t * cpages = d_cand_pages + static_cast<size_t>(kh) * cand_cap;

    __shared__ int   hist[2048];
    __shared__ float sh_c[kMaxMacroK * kMacroFactor]; // 4096 floats = 16 KB
    __shared__ float wmax[GQA][8];
    __shared__ float hmax[GQA];
    __shared__ int   cut_b;
    __shared__ int   out_cnt;

    for (int i = tid; i < 2048; i += 256) hist[i] = 0;

    float lm[GQA];
#pragma unroll
    for (int r = 0; r < GQA; ++r) lm[r] = -1e30f;

    for (int ci = tid; ci < n_cand; ci += 256) {
        if (cpages[ci] < 0) continue;
#pragma unroll
        for (int r = 0; r < GQA; ++r) {
            lm[r] = fmaxf(lm[r], d_cand_scores[(static_cast<size_t>(kh) * GQA + r) * cand_cap + ci]);
        }
    }
#pragma unroll
    for (int r = 0; r < GQA; ++r) {
        lm[r] = htrc_warp_max(lm[r]);
        if (lane == 0) wmax[r][warp] = lm[r];
    }
    __syncthreads();
    if (tid < GQA) {
        float bm = wmax[tid][0];
        for (int w = 1; w < 8; ++w) bm = fmaxf(bm, wmax[tid][w]);
        hmax[tid] = bm;
    }
    __syncthreads();

    // Populate normalized candidate scores into shared memory for O(1) neighbor dilation
    for (int ci = tid; ci < n_cand; ci += 256) {
        if (cpages[ci] < 0) {
            sh_c[ci] = -1e30f;
            continue;
        }
        float c = -1e30f;
#pragma unroll
        for (int r = 0; r < GQA; ++r) {
            c = fmaxf(c, d_cand_scores[(static_cast<size_t>(kh) * GQA + r) * cand_cap + ci] - hmax[r]);
        }
        sh_c[ci] = c;
    }
    __syncthreads();

    auto bin_of = [&](int ci) -> int {
        float c = sh_c[ci];
        if (halo_margin >= 0.0f) {
            const int sub = ci & (kMacroFactor - 1);
            if (sub > 0)                c = fmaxf(c, sh_c[ci - 1] - halo_margin);
            if (sub < kMacroFactor - 1) c = fmaxf(c, sh_c[ci + 1] - halo_margin);
        }
        if (c <= -24.0f) return 0;
        int b = static_cast<int>((c + 24.0f) * (2046.0f / 24.0f)) + 1;
        return max(1, min(2047, b));
    };

    for (int ci = tid; ci < n_cand; ci += 256) {
        if (cpages[ci] < 0) continue;
        atomicAdd(&hist[bin_of(ci)], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int cum = 0;
        int cb = 0;
        for (int b = 2047; b >= 0; --b) {
            cum += hist[b];
            if (cum >= mid_pages) { cb = b; break; }
        }
        cut_b = cb;
        out_cnt = sink_pages;
    }
    __syncthreads();

    const int cb = cut_b;
    const int mid_limit = min(sink_pages + mid_pages, max_sel - recent_pages);

    for (int ci = tid; ci < n_cand; ci += 256) {
        const int pg = cpages[ci];
        if (pg < 0) continue;
        if (bin_of(ci) > cb) {
            const int idx = atomicAdd(&out_cnt, 1);
            if (idx < mid_limit) out_pages[idx] = pg;
        }
    }
    __syncthreads();

    for (int ci = tid; ci < n_cand; ci += 256) {
        const int pg = cpages[ci];
        if (pg < 0) continue;
        if (bin_of(ci) == cb) {
            const int idx = atomicAdd(&out_cnt, 1);
            if (idx < mid_limit) out_pages[idx] = pg;
        }
    }
    __syncthreads();

    const int mid_end = min(out_cnt, mid_limit);
    for (int i = tid; i < sink_pages; i += 256) out_pages[i] = i;
    for (int i = tid; i < recent_pages; i += 256) out_pages[mid_end + i] = last_mid + i;
    if (tid == 0) d_n_sel[kh] = mid_end + recent_pages;
}

// ==================== HTRC v5: 6-HEAD GQA SHARED-KV DP4A + HALF2-VKQ ATTENTION ====================

// Kernel 3: Block-sparse Split-K attention sharing EVERY K and V load across all GQA Q-heads in one warp,
// using ggml's DP4A vec_dot_KQ + batched 32-token softmax + vectorized dequantize_V / half2 VKQ!
// Grid: (n_kv, n_splits=32), Block: dim3(32, 4) = 128 threads (4 warps). Zero __syncthreads() in inner loop!
template <int D, int GQA, ggml_type TYPE_K, ggml_type TYPE_V>
__global__ void __launch_bounds__(128) k_ggml_htrc_attn_splitk(
        const char * __restrict__ Q_ptr,
        const char * __restrict__ K_ptr,
        const char * __restrict__ V_ptr,
        const half * __restrict__ mask_h,
        int64_t nb02,
        int64_t nb11,
        int64_t nb12,
        int64_t nb21,
        int64_t nb22,
        int kv_len,
        int n_kv,
        float scale,
        float logit_softcap,
        int page_size,
        int max_sel,
        const int32_t * __restrict__ d_sel_pages,
        const int32_t * __restrict__ d_n_sel,
        float * __restrict__ d_part_m,
        float * __restrict__ d_part_l,
        float * __restrict__ d_part_o,
        int n_splits) {
    const int kh = blockIdx.x;
    const int sp = blockIdx.y;
    if (kh >= n_kv || sp >= n_splits) return;

    const int lane = threadIdx.x; // 0..31
    const int warp = threadIdx.y; // 0..3
    const int h0   = kh * GQA;

    const int n_sel = d_n_sel[kh];
    const int32_t * sel_pages = d_sel_pages + static_cast<size_t>(kh) * max_sel;
    const int p_beg = (n_sel * sp) / n_splits;
    const int p_end = (n_sel * (sp + 1)) / n_splits;

    constexpr bool Q_q8_1 = (TYPE_K != GGML_TYPE_F16);
    constexpr int  N_Q8   = D / (4 * 32); // 2 for D=256, 1 for D=128
    constexpr int  N_H2   = D / 64;       // 4 for D=256, 2 for D=128
    constexpr int  N_V4   = D / 128;      // 2 for D=256, 1 for D=128

    __shared__ int    sh_q_i32[GQA][D / 4];
    __shared__ float2 sh_q_ds[GQA][D / QK8_1];
    __shared__ half   sh_KQ[4][GQA][32];

    int    Q_i32[GQA][N_Q8];
    float2 Q_ds[GQA][N_Q8];
    half2  Q_h2[GQA][N_H2];

    if constexpr (Q_q8_1) {
        for (int r = warp; r < GQA; r += 4) {
            const float * Q_f = reinterpret_cast<const float *>(Q_ptr + static_cast<size_t>(h0 + r) * nb02);
#pragma unroll
            for (int i0 = 0; i0 < D / 4; i0 += 32) {
                quantize_q8_1_to_shared<float2, 32>(Q_f + i0 * 4, scale, sh_q_i32[r] + i0, sh_q_ds[r] + i0 / QI8_1);
            }
        }
        __syncthreads();
#pragma unroll
        for (int r = 0; r < GQA; ++r) {
#pragma unroll
            for (int j = 0; j < N_Q8; ++j) {
                const int i = j * 32 + lane;
                Q_i32[r][j] = sh_q_i32[r][i];
                Q_ds[r][j]  = sh_q_ds[r][i / QI8_1];
            }
        }
    } else {
#pragma unroll
        for (int r = 0; r < GQA; ++r) {
            const float * Q_f = reinterpret_cast<const float *>(Q_ptr + static_cast<size_t>(h0 + r) * nb02);
#pragma unroll
            for (int j = 0; j < N_H2; ++j) {
                const int d = (j * 32 + lane) * 2;
                Q_h2[r][j] = __floats2half2_rn(Q_f[d] * scale, Q_f[d + 1] * scale);
            }
        }
    }

    half2 VKQ[GQA][N_H2];
    float KQ_max[GQA];
    float KQ_sum[GQA];
#pragma unroll
    for (int r = 0; r < GQA; ++r) {
#pragma unroll
        for (int j = 0; j < N_H2; ++j) {
            VKQ[r][j] = make_half2(0.0f, 0.0f);
        }
        KQ_max[r] = -1e20f;
        KQ_sum[r] = 0.0f;
    }

    const char * k_head = K_ptr + static_cast<size_t>(kh) * nb12;
    const char * v_head = V_ptr + static_cast<size_t>(kh) * nb22;

    for (int pi = p_beg + warp; pi < p_end; pi += 4) {
        const int pg    = sel_pages[pi];
        const int k_beg = pg * page_size;
        const int k_end = min(k_beg + page_size, kv_len);

        for (int kb = k_beg; kb < k_end; kb += 32) {
            const int tc = min(32, k_end - kb);
            float KQ_reg[GQA];
            float KQ_max_new[GQA];
#pragma unroll
            for (int r = 0; r < GQA; ++r) {
                KQ_reg[r]     = -1e20f;
                KQ_max_new[r] = KQ_max[r];
            }

            // Pass 1: Load each K row ONCE into registers and dot against all GQA Q-heads!
            for (int i_KQ = 0; i_KQ < tc; ++i_KQ) {
                const int kp = kb + i_KQ;
                float mv = 0.0f;
                if (mask_h) {
                    mv = __half2float(mask_h[kp]);
                    if (mv < -1e4f) continue;
                }

                const char * krow = k_head + static_cast<size_t>(kp) * nb11;
                float dots[GQA];
#pragma unroll
                for (int r = 0; r < GQA; ++r) dots[r] = 0.0f;

                if constexpr (TYPE_K == GGML_TYPE_Q8_0) {
                    const block_q8_0 * K_q8 = reinterpret_cast<const block_q8_0 *>(krow);
#pragma unroll
                    for (int j = 0; j < N_Q8; ++j) {
                        const int k_KQ = j * 32 + lane;
                        const int ib   = k_KQ / QI8_0;
                        const int iqs  = k_KQ % QI8_0;
                        int v;
                        ggml_cuda_memcpy_1<sizeof(v), 2>(&v, K_q8[ib].qs + 4 * iqs);
                        const float kd = __half2float(K_q8[ib].d);
#pragma unroll
                        for (int r = 0; r < GQA; ++r) {
                            const int sumi = ggml_cuda_dp4a(v, Q_i32[r][j], 0);
                            dots[r] = fmaf(kd * Q_ds[r][j].x, static_cast<float>(sumi), dots[r]);
                        }
                    }
                } else if constexpr (TYPE_K == GGML_TYPE_Q4_0) {
                    const block_q4_0 * K_q4 = reinterpret_cast<const block_q4_0 *>(krow);
#pragma unroll
                    for (int j = 0; j < N_Q8; ++j) {
                        const int k_KQ  = j * 32 + lane;
                        const int ib    = k_KQ / QI8_1;
                        const int iqs4  = k_KQ % QI4_0;
                        const int shift = k_KQ & (QI8_1 / 2);
                        int v;
                        ggml_cuda_memcpy_1<sizeof(v), 2>(&v, K_q4[ib].qs + sizeof(int) * iqs4);
                        v = (v >> shift) & 0x0F0F0F0F;
                        const float kd = __half2float(K_q4[ib].d);
#pragma unroll
                        for (int r = 0; r < GQA; ++r) {
                            const int sumi = ggml_cuda_dp4a(v, Q_i32[r][j], 0);
                            dots[r] = fmaf(kd, sumi * Q_ds[r][j].x - (8.0f / QI8_1) * Q_ds[r][j].y, dots[r]);
                        }
                    }
                } else {
                    const half2 * kh2 = reinterpret_cast<const half2 *>(krow);
#pragma unroll
                    for (int j = 0; j < N_H2; ++j) {
                        const float2 kv = __half22float2(kh2[j * 32 + lane]);
#pragma unroll
                        for (int r = 0; r < GQA; ++r) {
                            const float2 qv = __half22float2(Q_h2[r][j]);
                            dots[r] = fmaf(kv.x, qv.x, fmaf(kv.y, qv.y, dots[r]));
                        }
                    }
                }

#pragma unroll
                for (int r = 0; r < GQA; ++r) {
                    float sum = htrc_warp_sum(dots[r]);
                    if (logit_softcap != 0.0f) {
                        sum = logit_softcap * tanhf(sum);
                    }
                    sum += mv;
                    KQ_max_new[r] = fmaxf(KQ_max_new[r], sum + FATTN_KQ_MAX_OFFSET);
                    if (lane == i_KQ) {
                        KQ_reg[r] = sum;
                    }
                }
            }

            // Batched 32-token Softmax rescale across all GQA heads
            bool any_valid = false;
#pragma unroll
            for (int r = 0; r < GQA; ++r) {
                if (KQ_max_new[r] <= -1e19f) {
                    sh_KQ[warp][r][lane] = __float2half_rn(0.0f);
                    continue;
                }
                any_valid = true;
                const float KQ_max_scale = (KQ_max[r] <= -1e19f) ? 0.0f : __expf(KQ_max[r] - KQ_max_new[r]);
                KQ_max[r] = KQ_max_new[r];
                const float w_tok = (lane < tc && KQ_reg[r] > -1e19f) ? __expf(KQ_reg[r] - KQ_max[r]) : 0.0f;
                KQ_sum[r] = KQ_sum[r] * KQ_max_scale + w_tok;
                sh_KQ[warp][r][lane] = __float2half_rn(w_tok);
                const half2 ms_h2 = __float2half2_rn(KQ_max_scale);
#pragma unroll
                for (int j = 0; j < N_H2; ++j) {
                    VKQ[r][j] = __hmul2(VKQ[r][j], ms_h2);
                }
            }
            if (!any_valid) continue;
            __syncwarp();

            // Pass 2: Load each V row ONCE and accumulate into all GQA Q-heads!
            for (int k0 = 0; k0 < tc; ++k0) {
                const char * vrow = v_head + static_cast<size_t>(kb + k0) * nb21;
                half2 KQ_k[GQA];
#pragma unroll
                for (int r = 0; r < GQA; ++r) {
                    KQ_k[r] = __half2half2(sh_KQ[warp][r][k0]);
                }
#pragma unroll
                for (int j = 0; j < N_V4; ++j) {
                    half2 tmp[2];
                    const int64_t i0 = static_cast<int64_t>(j) * 128 + lane * 4;
                    if constexpr (TYPE_V == GGML_TYPE_Q4_0) {
                        dequantize_V_q4_0<half, 4>(vrow, tmp, i0);
                    } else if constexpr (TYPE_V == GGML_TYPE_Q8_0) {
                        dequantize_V_q8_0<half, 4>(vrow, tmp, i0);
                    } else {
                        dequantize_V_f16<half, 4>(vrow, tmp, i0);
                    }
#pragma unroll
                    for (int r = 0; r < GQA; ++r) {
                        VKQ[r][j * 2 + 0] = __hfma2(tmp[0], KQ_k[r], VKQ[r][j * 2 + 0]);
                        VKQ[r][j * 2 + 1] = __hfma2(tmp[1], KQ_k[r], VKQ[r][j * 2 + 1]);
                    }
                }
            }
        }
    }

    // Epilogue: reduce 4 warps per Q-head
    __shared__ float sm_m[4];
    __shared__ float sm_l[4];
    __shared__ float sm_o[4][D];

#pragma unroll
    for (int r = 0; r < GQA; ++r) {
        const float ls = htrc_warp_sum(KQ_sum[r]);
        if (lane == 0) {
            sm_m[warp] = KQ_max[r];
            sm_l[warp] = ls;
        }
#pragma unroll
        for (int j = 0; j < N_V4; ++j) {
            const float2 f0 = __half22float2(VKQ[r][j * 2 + 0]);
            const float2 f1 = __half22float2(VKQ[r][j * 2 + 1]);
            const int d0 = j * 128 + lane * 4;
            sm_o[warp][d0 + 0] = f0.x;
            sm_o[warp][d0 + 1] = f0.y;
            sm_o[warp][d0 + 2] = f1.x;
            sm_o[warp][d0 + 3] = f1.y;
        }
        __syncthreads();

        if (warp == 0) {
            float mg = -1e20f;
            if (sm_l[0] > 0.0f) mg = fmaxf(mg, sm_m[0]);
            if (sm_l[1] > 0.0f) mg = fmaxf(mg, sm_m[1]);
            if (sm_l[2] > 0.0f) mg = fmaxf(mg, sm_m[2]);
            if (sm_l[3] > 0.0f) mg = fmaxf(mg, sm_m[3]);
            const float w0 = (sm_l[0] > 0.0f) ? __expf(sm_m[0] - mg) : 0.0f;
            const float w1 = (sm_l[1] > 0.0f) ? __expf(sm_m[1] - mg) : 0.0f;
            const float w2 = (sm_l[2] > 0.0f) ? __expf(sm_m[2] - mg) : 0.0f;
            const float w3 = (sm_l[3] > 0.0f) ? __expf(sm_m[3] - mg) : 0.0f;
            const float lt = sm_l[0] * w0 + sm_l[1] * w1 + sm_l[2] * w2 + sm_l[3] * w3;

            const size_t idx_sp = static_cast<size_t>(h0 + r) * n_splits + sp;
            if (lane == 0) {
                d_part_m[idx_sp] = mg;
                d_part_l[idx_sp] = lt;
            }
            float * out_sp = d_part_o + idx_sp * D;
#pragma unroll
            for (int b = 0; b < D / 32; ++b) {
                const int d = b * 32 + lane;
                out_sp[d] = sm_o[0][d] * w0 + sm_o[1][d] * w1 + sm_o[2][d] * w2 + sm_o[3][d] * w3;
            }
        }
        __syncthreads();
    }
}

// Kernel 4: Merge Split-K partials -> dst[h * D + d].
template <int D>
__global__ void __launch_bounds__(D) k_ggml_htrc_merge(
        const float * __restrict__ d_part_m,
        const float * __restrict__ d_part_l,
        const float * __restrict__ d_part_o,
        const float * __restrict__ sinks,
        float * __restrict__ dst_f,
        int n_head,
        int n_splits) {
    const int h = blockIdx.x;
    const int d = threadIdx.x;
    if (h >= n_head) return;

    const size_t base = static_cast<size_t>(h) * n_splits;
    float mg = sinks ? sinks[h] : -1e30f;
    for (int s = 0; s < n_splits; ++s) {
        if (d_part_l[base + s] > 0.0f) mg = fmaxf(mg, d_part_m[base + s]);
    }
    float lt  = sinks ? __expf(sinks[h] - mg) : 0.0f;
    float acc = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        const float ls = d_part_l[base + s];
        if (ls > 0.0f) {
            const float w = __expf(d_part_m[base + s] - mg);
            lt  += ls * w;
            acc  = fmaf(d_part_o[(base + s) * D + d], w, acc);
        }
    }
    dst_f[static_cast<size_t>(h) * D + d] = (lt > 0.0f) ? (acc / lt) : 0.0f;
}

struct LayerBoxCache {
    half *    d_kmin   = nullptr;
    half *    d_kmax   = nullptr;
    uint8_t * d_pvalid = nullptr;
    half *    d_mkmin  = nullptr;
    half *    d_mkmax  = nullptr;
    uint8_t * d_mvalid = nullptr;
    int       cap_pages = 0;
    int       cap_macro = 0;
    int       n_kv      = 0;
    int       D         = 0;
    bool      dirty     = true;
    int       last_kv_len = 0;

    void release() noexcept {
        if (d_kmin)   { cudaFree(d_kmin);   d_kmin   = nullptr; }
        if (d_kmax)   { cudaFree(d_kmax);   d_kmax   = nullptr; }
        if (d_pvalid) { cudaFree(d_pvalid); d_pvalid = nullptr; }
        if (d_mkmin)  { cudaFree(d_mkmin);  d_mkmin  = nullptr; }
        if (d_mkmax)  { cudaFree(d_mkmax);  d_mkmax  = nullptr; }
        if (d_mvalid) { cudaFree(d_mvalid); d_mvalid = nullptr; }
        cap_pages = 0;
        cap_macro = 0;
        dirty = true;
    }

    bool ensure(int need_pages, int kv_heads, int head_dim) {
        const int need_macro = (need_pages + kMacroFactor - 1) / kMacroFactor;
        if (need_pages <= cap_pages && need_macro <= cap_macro && kv_heads == n_kv && head_dim == D &&
            d_kmin && d_kmax && d_pvalid && d_mkmin && d_mkmax && d_mvalid) {
            return true;
        }
        release();
        const int alloc_pages = std::max(need_pages, std::max(256, cap_pages * 2));
        const int alloc_macro = (alloc_pages + kMacroFactor - 1) / kMacroFactor;
        const size_t box_bytes   = static_cast<size_t>(alloc_pages) * kv_heads * head_dim * sizeof(half);
        const size_t macro_bytes = static_cast<size_t>(alloc_macro) * kv_heads * head_dim * sizeof(half);
        if (cudaMalloc(&d_kmin,   box_bytes)   != cudaSuccess ||
            cudaMalloc(&d_kmax,   box_bytes)   != cudaSuccess ||
            cudaMalloc(&d_pvalid, alloc_pages * sizeof(uint8_t)) != cudaSuccess ||
            cudaMalloc(&d_mkmin,  macro_bytes) != cudaSuccess ||
            cudaMalloc(&d_mkmax,  macro_bytes) != cudaSuccess ||
            cudaMalloc(&d_mvalid, alloc_macro * sizeof(uint8_t)) != cudaSuccess) {
            cudaGetLastError();
            release();
            return false;
        }
        cudaMemset(d_pvalid, 0, alloc_pages * sizeof(uint8_t));
        cudaMemset(d_mvalid, 0, alloc_macro * sizeof(uint8_t));
        cap_pages = alloc_pages;
        cap_macro = alloc_macro;
        n_kv = kv_heads;
        D = head_dim;
        dirty = true;
        return true;
    }
};

struct HtrcManager {
    bool  enabled     = false;
    bool  initialized = false;
    int   page_size   = 32;
    int   sink_pages  = 4;
    int   mid_pages   = 192;   // 6144 tokens default
    int   recent_pages = 32;   // 1024 tokens default
    int   macro_k     = 128;   // 128 macro-pages = 2048 leaf pages = 65536 tok screened at coarse level
    int   splits      = 32;    // Split-K blocks per KV head (32 * 4 = 128 blocks)
    float lambda_r    = 1.0f;
    float halo_margin = 0.12f; // neighbor-1 page dilation margin (<0 disables)
    bool  banner_printed = false;

    std::mutex mu;
    std::unordered_map<const void *, LayerBoxCache> layers;

    // Shared scratch buffers
    int32_t * d_last_valid_page = nullptr;
    float *   d_scores          = nullptr; // 1-level leaf scores or macro scores
    int32_t * d_sel_macros      = nullptr;
    int32_t * d_n_sel_macros    = nullptr;
    int32_t * d_cand_pages      = nullptr;
    float *   d_cand_scores     = nullptr;
    int32_t * d_sel_pages       = nullptr;
    int32_t * d_n_sel           = nullptr;
    float *   d_part_m          = nullptr;
    float *   d_part_l          = nullptr;
    float *   d_part_o          = nullptr;

    int sc_cap_pages = 0;
    int sc_n_head    = 0;
    int sc_n_kv      = 0;
    int sc_max_sel   = 0;
    int sc_macro_k   = 0;
    int sc_D         = 0;

    void init_env() {
        if (initialized) return;
        initialized = true;
        const char * e = std::getenv("LLAMA_HTRC");
        enabled = e && (e[0] == '1' || e[0] == 'y' || e[0] == 'Y' || e[0] == 't' || e[0] == 'T');
        if (!enabled) return;

        auto env_int = [](const char * name, int def, int lo, int hi) {
            const char * s = std::getenv(name);
            return (s && s[0]) ? std::max(lo, std::min(hi, std::atoi(s))) : def;
        };
        page_size = env_int("LLAMA_HTRC_PAGE", 32, 16, 128);
        const int sink_tok   = env_int("LLAMA_HTRC_SINK",   128,  0, 4096);
        const int mid_tok    = env_int("LLAMA_HTRC_BUDGET", 6144, 64, 65536);
        const int recent_tok = env_int("LLAMA_HTRC_RECENT", 1024, 64, 16384);
        sink_pages   = (sink_tok > 0) ? std::max(1, (sink_tok + page_size - 1) / page_size) : 0;
        mid_pages    = std::max(1, (mid_tok + page_size - 1) / page_size);
        recent_pages = std::max(1, (recent_tok + page_size - 1) / page_size);

        const int default_mk = std::min(kMaxMacroK, std::max(128, (mid_pages * 10 + kMacroFactor - 1) / kMacroFactor));
        macro_k = env_int("LLAMA_HTRC_MACRO_K", default_mk, 32, kMaxMacroK);
        splits  = env_int("LLAMA_HTRC_SPLITS", 32, 4, kHtrcSplits);

        if (const char * ls = std::getenv("LLAMA_HTRC_LAMBDA"); ls && ls[0]) {
            lambda_r = std::max(0.0f, std::min(2.0f, static_cast<float>(std::atof(ls))));
        }
        if (const char * hs = std::getenv("LLAMA_HTRC_HALO"); hs && hs[0]) {
            halo_margin = static_cast<float>(std::atof(hs));
        }
    }

    bool ensure_scratch(int need_pages, int n_head, int n_kv, int D, int max_sel, int mk) {
        if (d_last_valid_page && need_pages <= sc_cap_pages && n_head <= sc_n_head &&
            n_kv <= sc_n_kv && max_sel <= sc_max_sel && mk <= sc_macro_k && D <= sc_D) {
            return true;
        }
        auto freep = [](auto *& p) { if (p) { cudaFree(p); p = nullptr; } };
        freep(d_last_valid_page);
        freep(d_scores);
        freep(d_sel_macros);
        freep(d_n_sel_macros);
        freep(d_cand_pages);
        freep(d_cand_scores);
        freep(d_sel_pages);
        freep(d_n_sel);
        freep(d_part_m);
        freep(d_part_l);
        freep(d_part_o);

        const int ap = std::max(need_pages, std::max(256, sc_cap_pages * 2));
        const int ah = std::max(n_head, sc_n_head);
        const int ak = std::max(n_kv, sc_n_kv);
        const int as = std::max(max_sel, sc_max_sel);
        const int am = std::max(mk, sc_macro_k);
        const int ac = am * kMacroFactor;
        const int ad = std::max(D, sc_D);

        if (cudaMalloc(&d_last_valid_page, sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(&d_scores,       static_cast<size_t>(ah) * ap * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_sel_macros,   static_cast<size_t>(ak) * am * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(&d_n_sel_macros, static_cast<size_t>(ak) * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(&d_cand_pages,   static_cast<size_t>(ak) * ac * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(&d_cand_scores,  static_cast<size_t>(ah) * ac * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_sel_pages,    static_cast<size_t>(ak) * as * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(&d_n_sel,        static_cast<size_t>(ak) * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(&d_part_m,       static_cast<size_t>(ah) * kHtrcSplits * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_part_l,       static_cast<size_t>(ah) * kHtrcSplits * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_part_o,       static_cast<size_t>(ah) * kHtrcSplits * ad * sizeof(float)) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        sc_cap_pages = ap;
        sc_n_head = ah;
        sc_n_kv = ak;
        sc_max_sel = as;
        sc_macro_k = am;
        sc_D = ad;
        return true;
    }

    template <int D, int GQA, ggml_type TYPE_K, ggml_type TYPE_V>
    bool dispatch_typed(
            cudaStream_t st,
            const ggml_tensor * Q,
            const ggml_tensor * K,
            const ggml_tensor * V,
            const ggml_tensor * mask,
            const ggml_tensor * sinks,
            ggml_tensor * dst,
            float scale,
            float logit_softcap,
            LayerBoxCache & lc,
            int n_pages,
            int max_sel,
            bool need_full_build) {
        const int kv_len  = static_cast<int>(K->ne[1]);
        const int n_head  = static_cast<int>(Q->ne[2]);
        const int n_kv    = static_cast<int>(K->ne[2]);
        const int n_macro = (n_pages + kMacroFactor - 1) / kMacroFactor;
        const half * mask_h   = mask  ? reinterpret_cast<const half *>(mask->data)   : nullptr;
        const float * sinks_f = sinks ? reinterpret_cast<const float *>(sinks->data) : nullptr;

        const int cand_cap = macro_k * kMacroFactor;
        const bool use_two_level = (n_pages > cand_cap + sink_pages + recent_pages);

        if (need_full_build) {
            k_ggml_htrc_build_all<D, TYPE_K><<<dim3(n_kv, n_pages), D, 0, st>>>(
                static_cast<const char *>(K->data), mask_h, kv_len,
                K->nb[1], K->nb[2], n_kv, page_size, n_pages,
                lc.d_kmin, lc.d_kmax, lc.d_pvalid);
            if (use_two_level) {
                k_ggml_htrc_build_macro_all<D><<<dim3(n_kv, n_macro), D, 0, st>>>(
                    n_kv, n_pages, n_macro,
                    lc.d_kmin, lc.d_kmax, lc.d_pvalid,
                    lc.d_mkmin, lc.d_mkmax, lc.d_mvalid);
            }
        }

        k_ggml_htrc_find_last_valid<<<1, 256, 0, st>>>(
            mask_h, kv_len, page_size, n_pages, d_last_valid_page);

        if (!need_full_build) {
            k_ggml_htrc_update_tail<D, TYPE_K><<<dim3(n_kv, 2), D, 0, st>>>(
                static_cast<const char *>(K->data), mask_h, kv_len,
                K->nb[1], K->nb[2], n_kv, page_size, n_pages,
                d_last_valid_page, lc.d_kmin, lc.d_kmax, lc.d_pvalid);
            if (use_two_level) {
                k_ggml_htrc_update_tail_macro<D><<<dim3(n_kv, 2), D, 0, st>>>(
                    n_kv, n_pages, n_macro, d_last_valid_page,
                    lc.d_kmin, lc.d_kmax, lc.d_pvalid,
                    lc.d_mkmin, lc.d_mkmax, lc.d_mvalid);
            }
        }

        if (use_two_level) {
            k_ggml_htrc_score_macro<D, GQA><<<dim3(n_kv, 16), 256, 0, st>>>(
                static_cast<const char *>(Q->data), Q->nb[2],
                scale, n_kv, n_pages, n_macro,
                sink_pages, mid_pages, recent_pages,
                d_last_valid_page, lc.d_mkmin, lc.d_mkmax, lc.d_mvalid, d_scores);

            k_ggml_htrc_topk_macro<GQA><<<n_kv, 256, 0, st>>>(
                n_kv, n_pages, n_macro, macro_k,
                sink_pages, mid_pages, recent_pages,
                d_last_valid_page, lc.d_mvalid, d_scores, d_sel_macros, d_n_sel_macros);

            k_ggml_htrc_score_leaves_sparse<D, GQA><<<dim3(n_kv, 32), 256, 0, st>>>(
                static_cast<const char *>(Q->data), Q->nb[2],
                scale, lambda_r, n_kv, n_pages, macro_k, cand_cap,
                sink_pages, recent_pages,
                d_last_valid_page, d_sel_macros, d_n_sel_macros,
                lc.d_kmin, lc.d_kmax, lc.d_pvalid,
                d_cand_pages, d_cand_scores);

            k_ggml_htrc_topk_leaves_sparse<GQA><<<n_kv, 256, 0, st>>>(
                n_kv, n_pages, cand_cap, max_sel,
                sink_pages, mid_pages, recent_pages, halo_margin,
                d_last_valid_page, d_n_sel_macros,
                d_cand_pages, d_cand_scores, d_sel_pages, d_n_sel);
        } else {
            k_ggml_htrc_score_pages_1lvl<D, GQA><<<dim3(n_kv, 32), 256, 0, st>>>(
                static_cast<const char *>(Q->data), Q->nb[2],
                scale, lambda_r, n_kv, n_pages,
                sink_pages, mid_pages, recent_pages,
                d_last_valid_page, lc.d_kmin, lc.d_kmax, lc.d_pvalid, d_scores);

            k_ggml_htrc_topk_pages_1lvl<GQA><<<n_kv, 256, 0, st>>>(
                n_kv, n_pages, max_sel,
                sink_pages, mid_pages, recent_pages, halo_margin,
                d_last_valid_page, lc.d_pvalid, d_scores, d_sel_pages, d_n_sel);
        }

        const int active_splits = splits;
        k_ggml_htrc_attn_splitk<D, GQA, TYPE_K, TYPE_V><<<dim3(n_kv, active_splits), dim3(32, 4), 0, st>>>(
            static_cast<const char *>(Q->data),
            static_cast<const char *>(K->data),
            static_cast<const char *>(V->data),
            mask_h,
            Q->nb[2], K->nb[1], K->nb[2], V->nb[1], V->nb[2],
            kv_len, n_kv, scale, logit_softcap, page_size, max_sel,
            d_sel_pages, d_n_sel, d_part_m, d_part_l, d_part_o, active_splits);

        k_ggml_htrc_merge<D><<<n_head, D, 0, st>>>(
            d_part_m, d_part_l, d_part_o, sinks_f,
            static_cast<float *>(dst->data), n_head, active_splits);

        return true;
    }

    bool try_run(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
        init_env();
        if (!enabled) return false;

        const ggml_tensor * Q     = dst->src[0];
        const ggml_tensor * K     = dst->src[1];
        const ggml_tensor * V     = dst->src[2];
        const ggml_tensor * mask  = dst->src[3];
        const ggml_tensor * sinks = dst->src[4];

        if (Q->ne[1] != 1 || Q->ne[3] != 1) {
            std::lock_guard<std::mutex> lk(mu);
            auto it = layers.find(K->data);
            if (it != layers.end()) it->second.dirty = true;
            ggml_cuda_htrc_dirty_flag().store(true, std::memory_order_release);
            return false;
        }

        if (Q->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) return false;
        const bool kv_ok =
            (K->type == GGML_TYPE_Q8_0 && V->type == GGML_TYPE_Q8_0) ||
            (K->type == GGML_TYPE_Q8_0 && V->type == GGML_TYPE_Q4_0) ||
            (K->type == GGML_TYPE_Q4_0 && V->type == GGML_TYPE_Q4_0) ||
            (K->type == GGML_TYPE_F16  && V->type == GGML_TYPE_F16);
        if (!kv_ok) return false;
        if (mask && mask->type != GGML_TYPE_F16) return false;
        if (Q->ne[0] != V->ne[0] || (Q->ne[0] != 256 && Q->ne[0] != 128)) return false;
        if (Q->ne[2] % K->ne[2] != 0) return false;

        const int D   = static_cast<int>(Q->ne[0]);
        const int gqa = static_cast<int>(Q->ne[2] / K->ne[2]);
        if (gqa != 6 && gqa != 4 && gqa != 8 && gqa != 2 && gqa != 3) return false;

        float scale = 1.0f, max_bias = 0.0f, logit_softcap = 0.0f;
        std::memcpy(&scale,         reinterpret_cast<const float *>(dst->op_params) + 0, sizeof(float));
        std::memcpy(&max_bias,      reinterpret_cast<const float *>(dst->op_params) + 1, sizeof(float));
        std::memcpy(&logit_softcap, reinterpret_cast<const float *>(dst->op_params) + 2, sizeof(float));
        if (max_bias != 0.0f) return false;
        if (logit_softcap != 0.0f) scale /= logit_softcap;

        const int kv_len  = static_cast<int>(K->ne[1]);
        const int n_pages = (kv_len + page_size - 1) / page_size;
        const int max_sel = sink_pages + mid_pages + recent_pages;

        if (n_pages <= max_sel) {
            return false;
        }

        cudaStream_t st = ctx.stream();
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        const bool capturing = (cudaStreamIsCapturing(st, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone);

        std::lock_guard<std::mutex> lk(mu);
        LayerBoxCache & lc = layers[K->data];
        if (!capturing) {
            if (!lc.ensure(n_pages, static_cast<int>(K->ne[2]), D)) return false;
            if (!ensure_scratch(n_pages, static_cast<int>(Q->ne[2]), static_cast<int>(K->ne[2]), D, max_sel, macro_k)) return false;
        } else {
            if (!lc.d_kmin || n_pages > lc.cap_pages || !d_last_valid_page || n_pages > sc_cap_pages) {
                return false;
            }
        }

        const bool need_full_build = (!capturing) && (lc.dirty || lc.last_kv_len != kv_len);
        lc.dirty = false;
        lc.last_kv_len = kv_len;

        if (!banner_printed) {
            banner_printed = true;
            std::fprintf(stderr,
                "[GGML-HTRC v5] active: D=%d GQA=%d kv=%s/%s page=%d sink=%d mid=%d recent=%d (attend<=%d tok, macro_k=%d, splits=%d, halo=%.2f, lambda=%.2f)\n",
                D, gqa, ggml_type_name(K->type), ggml_type_name(V->type), page_size,
                sink_pages * page_size, mid_pages * page_size, recent_pages * page_size,
                max_sel * page_size, macro_k, splits, halo_margin, lambda_r);
        }

        auto run_type = [&](auto d_tag, auto gqa_tag) -> bool {
            constexpr int DD = decltype(d_tag)::value;
            constexpr int GG = decltype(gqa_tag)::value;
            if (K->type == GGML_TYPE_Q8_0 && V->type == GGML_TYPE_Q8_0) {
                return dispatch_typed<DD, GG, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0>(st, Q, K, V, mask, sinks, dst, scale, logit_softcap, lc, n_pages, max_sel, need_full_build);
            } else if (K->type == GGML_TYPE_Q8_0 && V->type == GGML_TYPE_Q4_0) {
                return dispatch_typed<DD, GG, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0>(st, Q, K, V, mask, sinks, dst, scale, logit_softcap, lc, n_pages, max_sel, need_full_build);
            } else if (K->type == GGML_TYPE_Q4_0 && V->type == GGML_TYPE_Q4_0) {
                return dispatch_typed<DD, GG, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0>(st, Q, K, V, mask, sinks, dst, scale, logit_softcap, lc, n_pages, max_sel, need_full_build);
            } else {
                return dispatch_typed<DD, GG, GGML_TYPE_F16, GGML_TYPE_F16>(st, Q, K, V, mask, sinks, dst, scale, logit_softcap, lc, n_pages, max_sel, need_full_build);
            }
        };

        if (D == 256) {
            if (gqa == 6) return run_type(std::integral_constant<int, 256>{}, std::integral_constant<int, 6>{});
            if (gqa == 8) return run_type(std::integral_constant<int, 256>{}, std::integral_constant<int, 8>{});
            if (gqa == 4) return run_type(std::integral_constant<int, 256>{}, std::integral_constant<int, 4>{});
            if (gqa == 2) return run_type(std::integral_constant<int, 256>{}, std::integral_constant<int, 2>{});
            if (gqa == 3) return run_type(std::integral_constant<int, 256>{}, std::integral_constant<int, 3>{});
        } else if (D == 128) {
            if (gqa == 6) return run_type(std::integral_constant<int, 128>{}, std::integral_constant<int, 6>{});
            if (gqa == 8) return run_type(std::integral_constant<int, 128>{}, std::integral_constant<int, 8>{});
            if (gqa == 4) return run_type(std::integral_constant<int, 128>{}, std::integral_constant<int, 4>{});
            if (gqa == 2) return run_type(std::integral_constant<int, 128>{}, std::integral_constant<int, 2>{});
            if (gqa == 3) return run_type(std::integral_constant<int, 128>{}, std::integral_constant<int, 3>{});
        }
        return false;
    }
};

inline HtrcManager & manager() {
    static HtrcManager mgr;
    return mgr;
}

} // namespace ggml_htrc
