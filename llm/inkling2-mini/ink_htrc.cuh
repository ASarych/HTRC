// ink_htrc.cuh - HTRC/Quest Exact Bounding-Box Block-Sparse Global Attention for Inkling-2-Mini
// Targets the 8 dense global visits (zero RoPE, zero rel-bias beyond dist 1024):
//   - Maintains per-page FP16 (k_min, k_max) bounding boxes in VRAM (~3.1% of FP8 KV: 32 MiB @ 64K, 64 MiB @ 128K)
//   - Max-normalized GQA group scoring: score(page) = max_{r in 0..2} (UB_r(page) - max_{p'} UB_r(p'))
//   - 100% CUDA-Graph safe (reads qp = d_pos[0] on device, fixed grids)
//   - Always keeps exact sink window + exact recent window (>= 1024 rel_extent) + Top-K middle pages
//   - Reuses stock k_ink_flash_gqa_merge via part_m / part_l / part_o!
#pragma once

#include "ink_attn.cuh"
#include <cstdio>
#include <cstdlib>
#include <algorithm>

namespace strata::ink {

// Load a single K scalar (FP32) from any KV format (FP16 / FP8 / K8V8 / K8V4), VRAM or mapped host RAM.
__device__ __forceinline__ float ink_htrc_load_k1(
    const InkKvVisitDesc& kv, int sl, int p_idx, int kh, int d) {
    const bool use_host = (!kv.is_swa && kv.host_cap > 0 && p_idx >= kv.dev_cap);
    const int stride = use_host ? kv.host_cap : (kv.host_cap > 0 ? kv.dev_cap : kv.cap_pos);
    const int pos_l  = use_host ? (p_idx - kv.dev_cap) : p_idx;
    const size_t hbase = ((size_t)sl * stride + pos_l) * kInkKVHeads + kh;
    const size_t base  = hbase * kInkHeadDim + (size_t)d;
    if (kv.kv_fmt == 0) {
        const __half* pk = use_host ? kv.h_k_f16 : kv.k_f16;
        return __half2float(pk[base]);
    } else if (kv.kv_fmt == 1) {
        const uint8_t* pk = use_host ? kv.h_k_f8 : kv.k_f8;
        const float sk = (use_host ? kv.h_k_sc : kv.k_sc)[hbase];
        return e4m3_to_f32(pk[base]) * sk;
    } else {
        // K8V8 (2) and K8V4 (3) both store int8 K with per-head FP32 scale
        const uint8_t* pk = use_host ? kv.h_k_f8 : kv.k_f8;
        const float sk = (use_host ? kv.h_k_sc : kv.k_sc)[hbase];
        return (float)(int8_t)pk[base] * sk;
    }
}

// Kernel 1a: Single-token (M==1) page bounding-box update (100% CUDA-Graph safe).
// Grid: (8 KV heads, 1), Block: 128 threads (1 dim/thread).
__global__ void __launch_bounds__(128) k_ink_htrc_update_single(
    InkKvVisitDesc kv,
    int slot0,
    const int32_t* __restrict__ d_pos,
    __half* __restrict__ d_kmin,
    __half* __restrict__ d_kmax,
    int page_size,
    int max_pages) {
    const int kh = blockIdx.x;
    const int d  = threadIdx.x;
    if (kh >= kInkKVHeads) return;
    const int p = d_pos[0];
    if (p < 0 || p >= kv.cap_pos) return;
    const int pg = p / page_size;
    if (pg >= max_pages) return;

    const float kval = ink_htrc_load_k1(kv, slot0, p, kh, d);
    const size_t idx = ((size_t)pg * kInkKVHeads + kh) * kInkHeadDim + d;
    if ((p % page_size) == 0) {
        const __half h = __float2half_rn(kval);
        d_kmin[idx] = h;
        d_kmax[idx] = h;
    } else {
        const float mn = __half2float(d_kmin[idx]);
        const float mx = __half2float(d_kmax[idx]);
        d_kmin[idx] = __float2half_rn(fminf(mn, kval));
        d_kmax[idx] = __float2half_rn(fmaxf(mx, kval));
    }
}

// Kernel 1b: Prefill (M>1, contiguous [p0..p0+M-1]) page bounding-box update.
// Grid: (8 KV heads, n_pages_touched), Block: 128 threads.
__global__ void __launch_bounds__(128) k_ink_htrc_update_prefill(
    InkKvVisitDesc kv,
    int slot0,
    int p0,
    int M,
    int pg0,
    __half* __restrict__ d_kmin,
    __half* __restrict__ d_kmax,
    int page_size,
    int max_pages) {
    const int kh = blockIdx.x;
    const int pg = pg0 + blockIdx.y;
    const int d  = threadIdx.x;
    if (kh >= kInkKVHeads || pg < 0 || pg >= max_pages) return;

    const int pg_start = pg * page_size;
    const int t_beg = max(p0, pg_start);
    const int t_end = min(p0 + M, min(pg_start + page_size, kv.cap_pos));
    if (t_beg >= t_end) return;

    const size_t idx = ((size_t)pg * kInkKVHeads + kh) * kInkHeadDim + d;
    float mn = (t_beg == pg_start) ?  1e30f : __half2float(d_kmin[idx]);
    float mx = (t_beg == pg_start) ? -1e30f : __half2float(d_kmax[idx]);
    for (int t = t_beg; t < t_end; ++t) {
        const float kval = ink_htrc_load_k1(kv, slot0, t, kh, d);
        mn = fminf(mn, kval);
        mx = fmaxf(mx, kval);
    }
    d_kmin[idx] = __float2half_rn(mn);
    d_kmax[idx] = __float2half_rn(mx);
}

// Kernel 2a: Parallel page upper-bound scorer across 64 blocks (8 KV heads x 8 blocks x 8 warps = 64 warps/head).
// Computes exact bounding-box upper bound for all 3 GQA Q heads sharing KV head kh.
__global__ void __launch_bounds__(256) k_ink_htrc_score_pages(
    const float* __restrict__ q,          // [1, 24, 128]
    const int32_t* __restrict__ d_pos,    // [1]
    const __half* __restrict__ d_kmin,    // [max_pages, 8, 128]
    const __half* __restrict__ d_kmax,    // [max_pages, 8, 128]
    float* __restrict__ d_scores3,        // [8, 3, max_pages]
    int page_size,
    int max_pages,
    int sink_pages,
    int mid_pages,
    int recent_pages) {
    const int kh = blockIdx.x;            // 0..7
    if (kh >= kInkKVHeads) return;
    const int qp = d_pos[0];
    const int total_pages = min(max_pages, (max(0, qp) / page_size) + 1);
    const int first_mid = sink_pages;
    const int last_mid  = total_pages - recent_pages;
    if (last_mid - first_mid <= mid_pages) return; // short context: Kernel 2b emits all pages

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;            // 0..7
    const int lane = tid & 31;            // 0..31
    const int w_global = blockIdx.y * 8 + warp;
    const int w_stride = gridDim.y * 8;   // 64 warps per KV head
    const float scale = 0.08838834764831845f;

    const int h0 = 3 * kh;
    const float4 qv0 = *(const float4*)(q + (size_t)(h0 + 0) * kInkHeadDim + lane * 4);
    const float4 qv1 = *(const float4*)(q + (size_t)(h0 + 1) * kInkHeadDim + lane * 4);
    const float4 qv2 = *(const float4*)(q + (size_t)(h0 + 2) * kInkHeadDim + lane * 4);

    float* sc0 = d_scores3 + ((size_t)kh * 3 + 0) * max_pages;
    float* sc1 = d_scores3 + ((size_t)kh * 3 + 1) * max_pages;
    float* sc2 = d_scores3 + ((size_t)kh * 3 + 2) * max_pages;

    for (int pg = first_mid + w_global; pg < last_mid; pg += w_stride) {
        const size_t base = ((size_t)pg * kInkKVHeads + kh) * kInkHeadDim + lane * 4;
        const uint2 mn2 = *(const uint2*)(d_kmin + base);
        const uint2 mx2 = *(const uint2*)(d_kmax + base);
        const float2 mn_a = __half22float2(*reinterpret_cast<const __half2*>(&mn2.x));
        const float2 mn_b = __half22float2(*reinterpret_cast<const __half2*>(&mn2.y));
        const float2 mx_a = __half22float2(*reinterpret_cast<const __half2*>(&mx2.x));
        const float2 mx_b = __half22float2(*reinterpret_cast<const __half2*>(&mx2.y));

        float d0 = fmaxf(qv0.x * mn_a.x, qv0.x * mx_a.x) + fmaxf(qv0.y * mn_a.y, qv0.y * mx_a.y)
                 + fmaxf(qv0.z * mn_b.x, qv0.z * mx_b.x) + fmaxf(qv0.w * mn_b.y, qv0.w * mx_b.y);
        float d1 = fmaxf(qv1.x * mn_a.x, qv1.x * mx_a.x) + fmaxf(qv1.y * mn_a.y, qv1.y * mx_a.y)
                 + fmaxf(qv1.z * mn_b.x, qv1.z * mx_b.x) + fmaxf(qv1.w * mn_b.y, qv1.w * mx_b.y);
        float d2 = fmaxf(qv2.x * mn_a.x, qv2.x * mx_a.x) + fmaxf(qv2.y * mn_a.y, qv2.y * mx_a.y)
                 + fmaxf(qv2.z * mn_b.x, qv2.z * mx_b.x) + fmaxf(qv2.w * mn_b.y, qv2.w * mx_b.y);

        d0 = warp_sum(d0) * scale;
        d1 = warp_sum(d1) * scale;
        d2 = warp_sum(d2) * scale;
        if (lane == 0) {
            sc0[pg] = d0;
            sc1[pg] = d1;
            sc2[pg] = d2;
        }
    }
}

// Kernel 2b: Max-normalized GQA group pooling + 2048-bin histogram Top-K selection.
// Grid: (8 KV heads, 1), Block: 256 threads.
__global__ void __launch_bounds__(256) k_ink_htrc_topk_pages(
    const int32_t* __restrict__ d_pos,    // [1]
    const float* __restrict__ d_scores3,  // [8, 3, max_pages]
    int32_t* __restrict__ d_sel_pages,    // [8, max_sel]
    int32_t* __restrict__ d_n_sel,        // [8]
    int page_size,
    int max_pages,
    int max_sel,
    int sink_pages,
    int mid_pages,
    int recent_pages) {
    const int kh = blockIdx.x;
    if (kh >= kInkKVHeads) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int qp = d_pos[0];
    const int total_pages = min(max_pages, (max(0, qp) / page_size) + 1);
    int32_t* out_pages = d_sel_pages + (size_t)kh * max_sel;

    // Short context: attend ALL pages (100% exact dense attention!)
    if (total_pages <= sink_pages + mid_pages + recent_pages) {
        const int lim = min(total_pages, max_sel);
        for (int p = tid; p < lim; p += 256) out_pages[p] = p;
        if (tid == 0) d_n_sel[kh] = lim;
        return;
    }

    const int first_mid = sink_pages;
    const int last_mid  = total_pages - recent_pages;
    const float* sc0 = d_scores3 + ((size_t)kh * 3 + 0) * max_pages;
    const float* sc1 = d_scores3 + ((size_t)kh * 3 + 1) * max_pages;
    const float* sc2 = d_scores3 + ((size_t)kh * 3 + 2) * max_pages;

    __shared__ int   hist[2048];
    __shared__ float wmax[3][8];
    __shared__ float hmax[3];
    __shared__ int   cut_b;
    __shared__ int   out_cnt;

    for (int i = tid; i < 2048; i += 256) hist[i] = 0;

    // 1. Per-Q-head max over middle pages (prevents one high-norm Q head from starving its 2 GQA siblings)
    float m0 = -1e30f, m1 = -1e30f, m2 = -1e30f;
    for (int p = first_mid + tid; p < last_mid; p += 256) {
        m0 = fmaxf(m0, sc0[p]);
        m1 = fmaxf(m1, sc1[p]);
        m2 = fmaxf(m2, sc2[p]);
    }
    m0 = warp_max(m0);
    m1 = warp_max(m1);
    m2 = warp_max(m2);
    if (lane == 0) {
        wmax[0][warp] = m0;
        wmax[1][warp] = m1;
        wmax[2][warp] = m2;
    }
    __syncthreads();
    if (tid < 3) {
        float bm = wmax[tid][0];
        for (int w = 1; w < 8; ++w) bm = fmaxf(bm, wmax[tid][w]);
        hmax[tid] = bm;
    }
    __syncthreads();

    const float hm0 = hmax[0], hm1 = hmax[1], hm2 = hmax[2];
    auto bin_of = [&](int p) -> int {
        const float c = fmaxf(sc0[p] - hm0, fmaxf(sc1[p] - hm1, sc2[p] - hm2));
        if (c <= -24.0f) return 0;
        int b = (int)((c + 24.0f) * (2046.0f / 24.0f)) + 1;
        return max(1, min(2047, b));
    };

    // 2. Build 2048-bin histogram (0.0117 logit resolution across [-24, 0])
    for (int p = first_mid + tid; p < last_mid; p += 256) {
        atomicAdd(&hist[bin_of(p)], 1);
    }
    __syncthreads();

    // 3. Find exact cutoff bucket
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

    // 4. Emit strictly-above-cutoff middle pages
    for (int p = first_mid + tid; p < last_mid; p += 256) {
        if (bin_of(p) > cb) {
            const int idx = atomicAdd(&out_cnt, 1);
            if (idx < mid_limit) out_pages[idx] = p;
        }
    }
    __syncthreads();

    // 5. Fill remaining budget from boundary bucket
    for (int p = first_mid + tid; p < last_mid; p += 256) {
        if (bin_of(p) == cb) {
            const int idx = atomicAdd(&out_cnt, 1);
            if (idx < mid_limit) out_pages[idx] = p;
        }
    }
    __syncthreads();

    // 6. Emit unconditional sink and recent windows
    const int mid_end = min(out_cnt, mid_limit);
    for (int i = tid; i < sink_pages; i += 256) out_pages[i] = i;
    for (int i = tid; i < recent_pages; i += 256) out_pages[mid_end + i] = last_mid + i;
    if (tid == 0) d_n_sel[kh] = mid_end + recent_pages;
}

// Kernel 3: Block-sparse Split-K Flash-GQA decode over selected pages (reuses k_ink_flash_gqa_merge!).
// Grid: (8 KV heads, n_splits, 1), Block: 128 threads (4 warps).
__global__ void __launch_bounds__(128) k_ink_htrc_attn_splitk(
    const float* __restrict__ q,          // [1, 24, 128]
    const float* __restrict__ rel_table,  // [1, 24, 1025]
    const float* __restrict__ sinks,      // [1, 24]
    InkKvVisitDesc kv,
    int slot0,
    const int32_t* __restrict__ d_pos,    // [1]
    const int32_t* __restrict__ d_sel_pages, // [8, max_sel]
    const int32_t* __restrict__ d_n_sel,     // [8]
    int page_size,
    int max_sel,
    float* __restrict__ part_m,           // [1, 24, n_splits]
    float* __restrict__ part_l,           // [1, 24, n_splits]
    float* __restrict__ part_o,           // [1, 24, n_splits, 128]
    int n_splits) {
    const int kh = blockIdx.x;
    const int sp = blockIdx.y;
    if (kh >= kInkKVHeads || sp >= n_splits) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int qp   = d_pos[0];
    const int n_sel = d_n_sel[kh];
    const int32_t* sel_pages = d_sel_pages + (size_t)kh * max_sel;

    const int p_beg = (n_sel * sp) / n_splits;
    const int p_end = (n_sel * (sp + 1)) / n_splits;

    const int h0 = 3 * kh;
    const float scale = 0.08838834764831845f;
    const float4 qv0 = *(const float4*)(q + (size_t)(h0 + 0) * kInkHeadDim + lane * 4);
    const float4 qv1 = *(const float4*)(q + (size_t)(h0 + 1) * kInkHeadDim + lane * 4);
    const float4 qv2 = *(const float4*)(q + (size_t)(h0 + 2) * kInkHeadDim + lane * 4);
    const float* rt0 = rel_table + (size_t)(h0 + 0) * (kInkRelExtent + 1);
    const float* rt1 = rel_table + (size_t)(h0 + 1) * (kInkRelExtent + 1);
    const float* rt2 = rel_table + (size_t)(h0 + 2) * (kInkRelExtent + 1);

    float mw[3] = {
        (sp == 0 && warp == 0) ? sinks[h0 + 0] : -1e30f,
        (sp == 0 && warp == 0) ? sinks[h0 + 1] : -1e30f,
        (sp == 0 && warp == 0) ? sinks[h0 + 2] : -1e30f
    };
    float lw[3] = {
        (sp == 0 && warp == 0) ? 1.0f : 0.0f,
        (sp == 0 && warp == 0) ? 1.0f : 0.0f,
        (sp == 0 && warp == 0) ? 1.0f : 0.0f
    };
    float a[3][4] = {};

    const int k_cap = min(qp + 1, kv.cap_pos);
    for (int pi = p_beg; pi < p_end; ++pi) {
        const int pg = sel_pages[pi];
        const int k_beg = pg * page_size;
        const int k_end = min(k_beg + page_size, k_cap);
        for (int kp = k_beg + warp; kp < k_end; kp += 4) {
            float4 kv4, vv4;
            ink_kv_load4(kv, slot0, kp, kh, lane, kv4, vv4);
            const int dist = min(max(qp - kp, 0), kInkRelExtent);
            const float sc[3] = {
                warp_sum(qv0.x * kv4.x + qv0.y * kv4.y + qv0.z * kv4.z + qv0.w * kv4.w) * scale + rt0[dist],
                warp_sum(qv1.x * kv4.x + qv1.y * kv4.y + qv1.z * kv4.z + qv1.w * kv4.w) * scale + rt1[dist],
                warp_sum(qv2.x * kv4.x + qv2.y * kv4.y + qv2.z * kv4.z + qv2.w * kv4.w) * scale + rt2[dist]
            };
#pragma unroll
            for (int r = 0; r < 3; ++r) {
                const float mn = fmaxf(mw[r], sc[r]);
                const float al = __expf(mw[r] - mn);
                const float p  = __expf(sc[r] - mn);
                lw[r] = lw[r] * al + p;
                a[r][0] = a[r][0] * al + p * vv4.x;
                a[r][1] = a[r][1] * al + p * vv4.y;
                a[r][2] = a[r][2] * al + p * vv4.z;
                a[r][3] = a[r][3] * al + p * vv4.w;
                mw[r] = mn;
            }
        }
    }

    __shared__ float sm_m[4], sm_l[4], sm_a[4][kInkHeadDim];
#pragma unroll
    for (int r = 0; r < 3; ++r) {
        if (lane == 0) { sm_m[warp] = mw[r]; sm_l[warp] = lw[r]; }
        sm_a[warp][lane * 4 + 0] = a[r][0];
        sm_a[warp][lane * 4 + 1] = a[r][1];
        sm_a[warp][lane * 4 + 2] = a[r][2];
        sm_a[warp][lane * 4 + 3] = a[r][3];
        __syncthreads();
        if (warp == 0) {
            float mg = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
            float w0 = sm_l[0] > 0.0f ? __expf(sm_m[0] - mg) : 0.0f;
            float w1 = sm_l[1] > 0.0f ? __expf(sm_m[1] - mg) : 0.0f;
            float w2 = sm_l[2] > 0.0f ? __expf(sm_m[2] - mg) : 0.0f;
            float w3 = sm_l[3] > 0.0f ? __expf(sm_m[3] - mg) : 0.0f;
            const float lt = sm_l[0] * w0 + sm_l[1] * w1 + sm_l[2] * w2 + sm_l[3] * w3;
            const size_t idx_sp = (size_t)(h0 + r) * n_splits + sp;
            if (lane == 0) { part_m[idx_sp] = mg; part_l[idx_sp] = lt; }
            *(float4*)(part_o + idx_sp * kInkHeadDim + lane * 4) = make_float4(
                sm_a[0][lane * 4 + 0] * w0 + sm_a[1][lane * 4 + 0] * w1 + sm_a[2][lane * 4 + 0] * w2 + sm_a[3][lane * 4 + 0] * w3,
                sm_a[0][lane * 4 + 1] * w0 + sm_a[1][lane * 4 + 1] * w1 + sm_a[2][lane * 4 + 1] * w2 + sm_a[3][lane * 4 + 1] * w3,
                sm_a[0][lane * 4 + 2] * w0 + sm_a[1][lane * 4 + 2] * w1 + sm_a[2][lane * 4 + 2] * w2 + sm_a[3][lane * 4 + 2] * w3,
                sm_a[0][lane * 4 + 3] * w0 + sm_a[1][lane * 4 + 3] * w1 + sm_a[2][lane * 4 + 3] * w2 + sm_a[3][lane * 4 + 3] * w3);
        }
        __syncthreads();
    }
}

struct InkHtrcState {
    static constexpr int kMaxGlobalVisits = 8;

    bool enabled = false;
    bool only_host = false;
    int  page_size = 64;
    int  sink_pages = 2;
    int  mid_pages = 32;
    int  recent_pages = 16;
    int  max_pages = 0;
    int  max_sel = 0;
    int  n_global = 0;
    int  visit_to_g[kInkVisits]{};

    __half*  d_kmin[kMaxGlobalVisits]{};
    __half*  d_kmax[kMaxGlobalVisits]{};
    float*   d_scores3 = nullptr;
    int32_t* d_sel_pages = nullptr;
    int32_t* d_n_sel = nullptr;

    ~InkHtrcState() { release(); }

    void release() noexcept {
        for (int g = 0; g < kMaxGlobalVisits; ++g) {
            if (d_kmin[g]) { cudaFree(d_kmin[g]); d_kmin[g] = nullptr; }
            if (d_kmax[g]) { cudaFree(d_kmax[g]); d_kmax[g] = nullptr; }
        }
        if (d_scores3)   { cudaFree(d_scores3);   d_scores3   = nullptr; }
        if (d_sel_pages) { cudaFree(d_sel_pages); d_sel_pages = nullptr; }
        if (d_n_sel)     { cudaFree(d_n_sel);     d_n_sel     = nullptr; }
        enabled = false;
    }

    static bool env_on() noexcept {
        const char* e = std::getenv("STRATA_INK_HTRC");
        return e && (e[0] == '1' || e[0] == 'y' || e[0] == 'Y' || e[0] == 't' || e[0] == 'T');
    }

    void init(int max_ctx, int max_slots, const InkKvVisitDesc* kv_desc, bool ls_active, bool ep2_active) {
        release();
        for (int v = 0; v < kInkVisits; ++v) visit_to_g[v] = -1;
        if (!env_on() || max_slots != 1 || ls_active || ep2_active) return;

        auto env_int = [](const char* name, int def, int lo, int hi) {
            const char* e = std::getenv(name);
            if (!e || !e[0]) return def;
            return std::max(lo, std::min(hi, std::atoi(e)));
        };
        page_size = env_int("STRATA_INK_HTRC_PAGE", 64, 16, 256);
        const int sink_tok   = env_int("STRATA_INK_HTRC_SINK",   128,  0, 4096);
        const int mid_tok    = env_int("STRATA_INK_HTRC_BUDGET", 2048, 64, 32768);
        const int recent_tok = env_int("STRATA_INK_HTRC_RECENT", 1024, 64, 8192);
        sink_pages   = (sink_tok > 0) ? std::max(1, (sink_tok + page_size - 1) / page_size) : 0;
        mid_pages    = std::max(1, (mid_tok + page_size - 1) / page_size);
        recent_pages = std::max(1, (recent_tok + page_size - 1) / page_size);
        const char* oh = std::getenv("STRATA_INK_HTRC_ONLY_HOST");
        only_host = oh && (oh[0] == '1' || oh[0] == 'y' || oh[0] == 'Y');

        n_global = 0;
        for (int v = 0; v < kInkVisits; ++v) {
            if (!kv_desc[v].is_swa && n_global < kMaxGlobalVisits) {
                visit_to_g[v] = n_global++;
            }
        }
        max_pages = std::max(1, (max_ctx + page_size - 1) / page_size);
        max_sel   = std::min(max_pages, sink_pages + mid_pages + recent_pages);

        size_t total_bytes = 0;
        const size_t box_elems = (size_t)max_pages * kInkKVHeads * kInkHeadDim;
        const size_t box_bytes = box_elems * sizeof(__half);
        for (int g = 0; g < n_global; ++g) {
            if (cudaMalloc(&d_kmin[g], box_bytes) != cudaSuccess ||
                cudaMalloc(&d_kmax[g], box_bytes) != cudaSuccess) {
                cudaGetLastError();
                release();
                std::fprintf(stderr, "[InkHTRC] disabled: VRAM alloc failed for page bounds\n");
                return;
            }
            cudaMemset(d_kmin[g], 0, box_bytes);
            cudaMemset(d_kmax[g], 0, box_bytes);
            total_bytes += 2 * box_bytes;
        }
        const size_t sc_bytes  = (size_t)kInkKVHeads * 3 * max_pages * sizeof(float);
        const size_t sel_bytes = (size_t)kInkKVHeads * max_sel * sizeof(int32_t);
        const size_t n_bytes   = (size_t)kInkKVHeads * sizeof(int32_t);
        if (cudaMalloc(&d_scores3, sc_bytes) != cudaSuccess ||
            cudaMalloc(&d_sel_pages, sel_bytes) != cudaSuccess ||
            cudaMalloc(&d_n_sel, n_bytes) != cudaSuccess) {
            cudaGetLastError();
            release();
            std::fprintf(stderr, "[InkHTRC] disabled: VRAM alloc failed for scratch\n");
            return;
        }
        total_bytes += sc_bytes + sel_bytes + n_bytes;
        enabled = true;
        std::fprintf(stderr,
            "[InkHTRC] enabled on %d global visits: page=%d sink=%d mid=%d recent=%d (max_attend=%d tok, max_pages=%d, only_host=%d, vram=%.2f MiB)\n",
            n_global, page_size, sink_pages * page_size, mid_pages * page_size, recent_pages * page_size,
            max_sel * page_size, max_pages, (int)only_host, (double)total_bytes / 1048576.0);
    }

    void update_after_kv_write(int visit, const InkKvVisitDesc& kv, int slot0,
                               const int32_t* d_pos, int p0_val, int M, cudaStream_t st) const {
        if (!enabled || slot0 != 0) return;
        const int g = visit_to_g[visit];
        if (g < 0) return;
        if (M == 1) {
            k_ink_htrc_update_single<<<kInkKVHeads, 128, 0, st>>>(
                kv, slot0, d_pos, d_kmin[g], d_kmax[g], page_size, max_pages);
        } else if (M > 1) {
            const int pg0 = std::max(0, p0_val / page_size);
            const int pg1 = std::min(max_pages - 1, (p0_val + M - 1) / page_size);
            if (pg1 >= pg0) {
                k_ink_htrc_update_prefill<<<dim3(kInkKVHeads, pg1 - pg0 + 1), 128, 0, st>>>(
                    kv, slot0, p0_val, M, pg0, d_kmin[g], d_kmax[g], page_size, max_pages);
            }
        }
    }

    bool run_decode_splitk(int visit, const InkKvVisitDesc& kv, int slot0,
                           const float* d_q, const float* d_rel_table, const float* d_sinks,
                           const int32_t* d_pos,
                           float* d_attn_pm, float* d_attn_pl, float* d_attn_po,
                           int n_sp, cudaStream_t st) const {
        if (!enabled || slot0 != 0) return false;
        const int g = visit_to_g[visit];
        if (g < 0) return false;
        if (only_host && kv.host_cap == 0) return false;

        k_ink_htrc_score_pages<<<dim3(kInkKVHeads, 8), 256, 0, st>>>(
            d_q, d_pos, d_kmin[g], d_kmax[g], d_scores3,
            page_size, max_pages, sink_pages, mid_pages, recent_pages);
        k_ink_htrc_topk_pages<<<kInkKVHeads, 256, 0, st>>>(
            d_pos, d_scores3, d_sel_pages, d_n_sel,
            page_size, max_pages, max_sel, sink_pages, mid_pages, recent_pages);
        k_ink_htrc_attn_splitk<<<dim3(kInkKVHeads, n_sp, 1), 128, 0, st>>>(
            d_q, d_rel_table, d_sinks, kv, slot0, d_pos,
            d_sel_pages, d_n_sel, page_size, max_sel,
            d_attn_pm, d_attn_pl, d_attn_po, n_sp);
        return true;
    }
};

} // namespace strata::ink
