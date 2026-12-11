// GPU-side CUDA-Graph-capturable KV Leaf Streaming for HTRC-LLM on Strata.
//
// Combines:
//  1. Parallel device leaf residency planner (`kv_leaf_plan_kernel`) bit-identical
//     to the CPU reference `htrc_kv::plan`.
//  2. Strata-compatible CLOCK-eviction page resolver & vectorized uint4 UVA PCIe
//     copier (`kv_leaf_resolve_kernel`, `kv_leaf_copy_kernel`) across all four
//     Strata KV formats (f16, i8, q4, k8v4), with strict zero-eviction guard on
//     slot overflow (`plan.width == 0`).
//  3. Dual-plane streaming exact-leaf attention (`exact_leaf_stream_split<Fmt>`)
//     that reads resident pages (`page_table[lp] >= 0`) from VRAM slots and
//     nonresident/overflow pages (`page_table[lp] == -1`) directly from the
//     authoritative device-mapped pinned host planes.
#pragma once

#include "kv_leaf_plan.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cstdint>

namespace htrc_kv {

constexpr int Q_HEADS = 16;
constexpr int G_RATIO = Q_HEADS / kv_heads;  // 8
constexpr int Q8_GROUP = 64;
constexpr int Q4_BLOCK_BYTES = 18;
constexpr int Q4_ROW_BYTES = 144;            // (256 / 32) * 18
constexpr int KV_CTL_INTS = 16;              // [0]epoch [1]hand [2]placed [3]overflow [4..5]misses [6..7]lookups [8..9]calls

// Unified plane pointers for either VRAM resident slots or UVA device-mapped host pools.
// Layout per plane matches Strata `kv_stream.hpp`:
//   f16:  k_f16, v_f16               [page][kv_head][4][256]
//   i8:   k_i8, v_i8                 [page][kv_head][4][256]
//         k_scale, v_scale           [page][kv_head][4][4]   (fp16 scale per 64 dims)
//   q4:   k_q4, v_q4                 [page][kv_head][4][144] (8 x block_q4_0 of 18 B)
//   k8v4: k_i8, k_scale, v_q4
struct KvPlanes {
    __half* k_f16 = nullptr;
    __half* v_f16 = nullptr;
    int8_t* k_i8 = nullptr;
    int8_t* v_i8 = nullptr;
    __half* k_scale = nullptr;
    __half* v_scale = nullptr;
    uint8_t* k_q4 = nullptr;
    uint8_t* v_q4 = nullptr;
};

struct KvResidencyMap {
    int32_t* page_table = nullptr;  // (n_pages,) logical page -> slot >= 0, or -1
    int32_t* slot_block = nullptr;  // (n_slots,) slot -> logical page, or -1
    int32_t* slot_stamp = nullptr;  // (n_slots,) resolve epoch last used
    int32_t* slot_ref = nullptr;    // (n_slots,) CLOCK second-chance bit
    int32_t* ctl = nullptr;         // (KV_CTL_INTS,) device control/counters
    int32_t* miss_block = nullptr;  // (n_slots,)
    int32_t* miss_slot = nullptr;   // (n_slots,)
    int32_t n_pages = 0;
    int32_t n_slots = 0;
};

struct ByteRuns {
    const uint8_t* src[4];
    uint8_t* dst[4];
    int len[4];
    int n;
};

inline ByteRuns make_copy_runs(const KvPlanes& slots, const KvPlanes& host, Format fmt) {
    constexpr int rows = kv_heads * page_cells;  // 8 rows/page
    ByteRuns r{};
    if (fmt == Format::k8v4) {
        r.src[0] = reinterpret_cast<const uint8_t*>(host.k_i8);
        r.dst[0] = reinterpret_cast<uint8_t*>(slots.k_i8);
        r.len[0] = rows * head_dim;  // 2048 B
        r.src[1] = reinterpret_cast<const uint8_t*>(host.k_scale);
        r.dst[1] = reinterpret_cast<uint8_t*>(slots.k_scale);
        r.len[1] = rows * (head_dim / Q8_GROUP) * 2;  // 64 B
        r.src[2] = reinterpret_cast<const uint8_t*>(host.v_q4);
        r.dst[2] = reinterpret_cast<uint8_t*>(slots.v_q4);
        r.len[2] = rows * Q4_ROW_BYTES;  // 1152 B
        r.n = 3;
    } else if (fmt == Format::q4) {
        constexpr int bytes = rows * Q4_ROW_BYTES;  // 1152 B
        r.src[0] = reinterpret_cast<const uint8_t*>(host.k_q4);
        r.dst[0] = reinterpret_cast<uint8_t*>(slots.k_q4);
        r.len[0] = bytes;
        r.src[1] = reinterpret_cast<const uint8_t*>(host.v_q4);
        r.dst[1] = reinterpret_cast<uint8_t*>(slots.v_q4);
        r.len[1] = bytes;
        r.n = 2;
    } else if (fmt == Format::i8) {
        constexpr int codes = rows * head_dim;  // 2048 B
        constexpr int scales = rows * (head_dim / Q8_GROUP) * 2;  // 64 B
        r.src[0] = reinterpret_cast<const uint8_t*>(host.k_i8);
        r.dst[0] = reinterpret_cast<uint8_t*>(slots.k_i8);
        r.len[0] = codes;
        r.src[1] = reinterpret_cast<const uint8_t*>(host.v_i8);
        r.dst[1] = reinterpret_cast<uint8_t*>(slots.v_i8);
        r.len[1] = codes;
        r.src[2] = reinterpret_cast<const uint8_t*>(host.k_scale);
        r.dst[2] = reinterpret_cast<uint8_t*>(slots.k_scale);
        r.len[2] = scales;
        r.src[3] = reinterpret_cast<const uint8_t*>(host.v_scale);
        r.dst[3] = reinterpret_cast<uint8_t*>(slots.v_scale);
        r.len[3] = scales;
        r.n = 4;
    } else {
        constexpr int bytes = rows * head_dim * 2;  // 4096 B
        r.src[0] = reinterpret_cast<const uint8_t*>(host.k_f16);
        r.dst[0] = reinterpret_cast<uint8_t*>(slots.k_f16);
        r.len[0] = bytes;
        r.src[1] = reinterpret_cast<const uint8_t*>(host.v_f16);
        r.dst[1] = reinterpret_cast<uint8_t*>(slots.v_f16);
        r.len[1] = bytes;
        r.n = 2;
    }
    return r;
}

namespace detail {

constexpr int RT = 1024;

__device__ __forceinline__ int block_scan_1024(int v, int* warp_sums, int& total) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    int x = v;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) warp_sums[w] = x;
    __syncthreads();
    if (w == 0) {
        int t = warp_sums[lane];
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, t, o);
            if (lane >= o) t += y;
        }
        warp_sums[lane] = t;
    }
    __syncthreads();
    total = warp_sums[31];
    const int excl = x - v + (w > 0 ? warp_sums[w - 1] : 0);
    __syncthreads();
    return excl;
}

__device__ __forceinline__ int block_sum_1024(int v, int* warp_sums) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    int x = v;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) x += __shfl_down_sync(0xffffffffu, x, o);
    if (lane == 0) warp_sums[w] = x;
    __syncthreads();
    int tot = 0;
    if (w == 0) {
        tot = warp_sums[lane];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) tot += __shfl_down_sync(0xffffffffu, tot, o);
        if (lane == 0) warp_sums[0] = tot;
    }
    __syncthreads();
    tot = warp_sums[0];
    __syncthreads();
    return tot;
}

__device__ __forceinline__ float read_q4_elem(const uint8_t* row_ptr, int d) {
    const int blk = d >> 5;
    const uint8_t* bp = row_ptr + blk * Q4_BLOCK_BYTES;
    // Unaligned safe fp16 scale load (block_q4_0 is 18 bytes -> 2-byte aligned!)
    const uint16_t raw_d = *reinterpret_cast<const uint16_t*>(bp);
    const float sc = __half2float(__ushort_as_half(raw_d));
    const uint8_t b = bp[2 + (d & 15)];
    return sc * float(q4_code(b, d));
}

template <Format Fmt>
__device__ __forceinline__ void load_kv_token_elem(
    const KvPlanes& planes, int phys_page, int h, int pt, int d,
    float& k_out, float& v_out) {
    const size_t row = (((size_t)phys_page * kv_heads + h) * page_cells + pt);
    if constexpr (Fmt == Format::f16) {
        k_out = __half2float(planes.k_f16[row * head_dim + d]);
        v_out = __half2float(planes.v_f16[row * head_dim + d]);
    } else if constexpr (Fmt == Format::i8) {
        const size_t sidx = row * (head_dim / Q8_GROUP) + q8_scale_index(d);
        k_out = float(planes.k_i8[row * head_dim + d]) * __half2float(planes.k_scale[sidx]);
        v_out = float(planes.v_i8[row * head_dim + d]) * __half2float(planes.v_scale[sidx]);
    } else if constexpr (Fmt == Format::q4) {
        const size_t off = row * Q4_ROW_BYTES;
        k_out = read_q4_elem(planes.k_q4 + off, d);
        v_out = read_q4_elem(planes.v_q4 + off, d);
    } else {
        // Format::k8v4: K in INT8 + FP16 scale, V in Q4_0
        const size_t sidx = row * (head_dim / Q8_GROUP) + q8_scale_index(d);
        k_out = float(planes.k_i8[row * head_dim + d]) * __half2float(planes.k_scale[sidx]);
        v_out = read_q4_elem(planes.v_q4 + row * Q4_ROW_BYTES, d);
    }
}

}  // namespace detail

// =============================================================================
// 1. Parallel GPU Leaf Residency Planner (1 CTA x 1024 threads, CUDA Graph safe)
// =============================================================================
// Matches `htrc_kv::plan(...)` bit-for-bit on `Plan`, `ids[0..limit-1]`, and `hot[0..nl-1]`.
// If `n_dev != nullptr`, reads active token count from `n_dev[1]` (Strata `step` buffer),
// otherwise uses `n_scalar`. Optionally emits compact `opened_leaves` and `open_count`.
__global__ void __launch_bounds__(detail::RT) kv_leaf_plan_kernel(
    const int32_t* __restrict__ step_dev, int n_scalar, int nslots, int ids_capacity,
    const unsigned* __restrict__ masks, const int32_t* __restrict__ table,
    int32_t* __restrict__ ids, uint8_t* __restrict__ hot, Plan* __restrict__ out_plan,
    int32_t* __restrict__ opened_leaves = nullptr, int32_t* __restrict__ open_count = nullptr) {
    __shared__ int warp_sums[32];
    __shared__ int s_invalid;
    const int t = threadIdx.x;
    const int n = step_dev ? step_dev[1] : n_scalar;

    const bool bad_args = (n <= 0 || n > max_cells || nslots <= 0 ||
                           nslots > page_count(max_cells) || ids_capacity < 0 ||
                           !masks || !table || !hot || (ids_capacity && !ids));
    if (bad_args) {
        if (t == 0) {
            if (out_plan) *out_plan = Plan{};
            if (open_count) *open_count = 0;
        }
        return;
    }

    if (t == 0) s_invalid = 0;
    __syncthreads();

    const int nl = leaf_count(n);
    const int limit = nslots < ids_capacity ? nslots : ids_capacity;
    int total_pages = 0;
    int total_hot = 0;
    int total_cold = 0;
    int total_opened = 0;

    for (int l0 = 0; l0 < nl; l0 += detail::RT) {
        const int l = l0 + t;
        int lp_cnt = 0;
        int is_hot = 0;
        int is_cold = 0;
        int is_open = 0;

        if (l < nl) {
            hot[l] = 0;
            if (masks[l]) {
                is_open = 1;
                lp_cnt = leaf_pages(n, l);
                bool ready = true;
                for (int j = 0; j < lp_cnt; ++j) {
                    const int slot = table[page_id(l, j)];
                    if (slot < -1 || slot >= nslots) {
                        atomicExch(&s_invalid, 1);
                        ready = false;
                        break;
                    }
                    ready = ready && (slot >= 0);
                }
                hot[l] = ready ? 1 : 0;
                is_hot = ready ? 1 : 0;
                is_cold = ready ? 0 : 1;
            }
        }

        int chunk_pages = 0;
        const int page_excl = detail::block_scan_1024(lp_cnt, warp_sums, chunk_pages);
        if (s_invalid) break;

        if (lp_cnt > 0 && ids) {
            const int dst0 = total_pages + page_excl;
            for (int j = 0; j < lp_cnt; ++j) {
                const int idx = dst0 + j;
                if (idx < limit) ids[idx] = representative(l, j);
            }
        }
        total_pages += chunk_pages;

        if (opened_leaves) {
            int chunk_open = 0;
            const int open_excl = detail::block_scan_1024(is_open, warp_sums, chunk_open);
            if (is_open) opened_leaves[total_opened + open_excl] = l;
            total_opened += chunk_open;
        }

        total_hot += detail::block_sum_1024(is_hot, warp_sums);
        total_cold += detail::block_sum_1024(is_cold, warp_sums);
    }

    if (t == 0) {
        if (s_invalid) {
            if (out_plan) *out_plan = Plan{};
            if (open_count) *open_count = 0;
        } else {
            Plan p{};
            p.pages = total_pages;
            p.width = (total_pages <= limit) ? total_pages : 0;
            p.hot_leaves = total_hot;
            p.cold_leaves = total_cold;
            p.valid = true;
            if (out_plan) *out_plan = p;
            if (open_count) *open_count = total_opened;
        }
    }
}

// =============================================================================
// 2. Zero-Eviction-on-Overflow CLOCK Residency Resolver + Vectorized PCIe Copier
// =============================================================================
__global__ void kv_leaf_reset_kernel(KvResidencyMap m) {
    const int i0 = blockIdx.x * blockDim.x + threadIdx.x;
    const int st = gridDim.x * blockDim.x;
    for (int i = i0; i < m.n_pages; i += st) m.page_table[i] = -1;
    for (int i = i0; i < m.n_slots; i += st) {
        m.slot_block[i] = -1;
        m.slot_stamp[i] = -1;
        m.slot_ref[i] = 0;
    }
    if (i0 < KV_CTL_INTS) m.ctl[i0] = 0;
}

__global__ void __launch_bounds__(detail::RT) kv_leaf_resolve_kernel(
    KvResidencyMap m, const int32_t* __restrict__ ids, const Plan* __restrict__ plan_dev) {
    __shared__ int s_nmiss, s_cut;
    __shared__ int warp_sums[32];
    const int t = threadIdx.x;
    const Plan p = *plan_dev;

    // Strict zero-eviction guard: if plan invalid, empty, or overflows n_slots (width == 0 && pages > 0),
    // do NOT evict any resident slot; caller falls back to authoritative UVA host planes for cold pages.
    if (!p.valid || p.width <= 0) {
        if (t == 0) {
            m.ctl[2] = 0;  // 0 pages to copy
            if (p.valid && p.pages > 0 && p.width == 0) m.ctl[3] += 1;  // record overflow fallback
            unsigned long long* c = reinterpret_cast<unsigned long long*>(m.ctl + 4);
            c[2] += 1ull;  // calls
        }
        return;
    }

    const int epoch = m.ctl[0] + 1;
    if (t == 0) s_nmiss = 0;
    __syncthreads();

    // 1. Mark resident hits with current epoch + ref=1; claim cold misses (-1 -> -2) once.
    const int width = p.width;
    for (int i = t; i < width; i += detail::RT) {
        const int b = ids[i] / page_cells;
        const int sl = m.page_table[b];
        if (sl >= 0) {
            m.slot_stamp[sl] = epoch;
            m.slot_ref[sl] = 1;
        } else if (sl == -1 && atomicCAS(&m.page_table[b], -1, -2) == -1) {
            m.miss_block[atomicAdd(&s_nmiss, 1)] = b;
        }
    }
    __syncthreads();

    // 2. CLOCK sweep (handles any n_slots >= 1 safely by clamping sweep step width <= n_slots).
    const int need = s_nmiss;
    const int n = m.n_slots;
    const int step_w = (n < detail::RT) ? n : detail::RT;
    int hand = m.ctl[1], got = 0;

    for (int scanned = 0; got < need && scanned < 3 * n; scanned += step_w) {
        const bool active = (t < step_w);
        const int j = active ? ((hand + t) % n) : 0;
        const bool mine = active && (m.slot_stamp[j] == epoch);
        const bool cand = active && !mine && (m.slot_block[j] < 0 || m.slot_ref[j] == 0);
        int total = 0;
        const int rank = detail::block_scan_1024(cand ? 1 : 0, warp_sums, total);
        const int want = need - got;
        if (t == 0) s_cut = step_w;
        __syncthreads();
        if (cand && rank == want - 1) s_cut = t + 1;
        __syncthreads();
        const int cut = s_cut;
        if (cand && rank < want) {
            m.miss_slot[got + rank] = j;
            m.slot_stamp[j] = epoch;
        } else if (active && t < cut && !mine) {
            m.slot_ref[j] = 0;
        }
        got += (total < want) ? total : want;
        hand = (hand + cut) % n;
        __syncthreads();
    }

    // 3. Commit new page_table mappings (old resident -> -1, new page -> slot).
    const int placed = (got < need) ? got : need;
    for (int k = t; k < need; k += detail::RT) {
        const int b = m.miss_block[k];
        if (k >= placed) {
            m.page_table[b] = -1;
            continue;
        }
        const int sl = m.miss_slot[k];
        const int old = m.slot_block[sl];
        if (old >= 0) m.page_table[old] = -1;
        m.slot_block[sl] = b;
        m.slot_stamp[sl] = epoch;
        m.slot_ref[sl] = 1;
        m.page_table[b] = sl;
    }

    if (t == 0) {
        m.ctl[0] = epoch;
        m.ctl[1] = hand;
        m.ctl[2] = placed;
        if (placed < need) m.ctl[3] += 1;
        unsigned long long* c = reinterpret_cast<unsigned long long*>(m.ctl + 4);
        c[0] += (unsigned long long)placed;
        c[1] += (unsigned long long)width;
        c[2] += 1ull;
    }
}

// Vectorized 128-bit uint4 UVA PCIe copier (no-op when ctl[2] == 0, e.g. 100% hit or overflow fallback).
__global__ void kv_leaf_copy_kernel(KvResidencyMap m, ByteRuns r) {
    const int need = m.ctl[2];
    if (need <= 0) return;
    for (int k = blockIdx.x; k < need; k += gridDim.x) {
        const size_t b = (size_t)m.miss_block[k];
        const size_t sl = (size_t)m.miss_slot[k];
        for (int a = 0; a < r.n; ++a) {
            const uint4* __restrict__ src = reinterpret_cast<const uint4*>(r.src[a] + b * (size_t)r.len[a]);
            uint4* __restrict__ dst = reinterpret_cast<uint4*>(r.dst[a] + sl * (size_t)r.len[a]);
            const int nvec = r.len[a] >> 4;  // all Strata runs are multiples of 16 bytes
            for (int i = threadIdx.x; i < nvec; i += blockDim.x) dst[i] = src[i];
        }
    }
}

// =============================================================================
// 3. Dual-Plane 4-Format Streaming Exact-Leaf Attention (Split-4, 16 KB shared)
// =============================================================================
// Same partial contract as Strata `exact_leaf_split`:
//   - Grid: dim3(min(max(n_open*4, 64), 256), kv_heads), Block: 256 threads (head_dim)
//   - Reads resident pages (`table[lp] >= 0`) from VRAM `slots`, and nonresident
//     pages (`table[lp] == -1`, e.g. on slot-overflow fallback) directly from
//     authoritative UVA mapped-host `host` planes!
template <Format Fmt>
__global__ void exact_leaf_stream_split(
    KvPlanes slots, KvPlanes host, const int32_t* __restrict__ table,
    int logical_pages, int physical_slots,
    const unsigned* __restrict__ masks, const int32_t* __restrict__ opened_leaves,
    const int32_t* __restrict__ open_count, const float* __restrict__ q, float lam,
    float* __restrict__ pm, float* __restrict__ pv,
    int* __restrict__ status, const int32_t* __restrict__ step,
    const unsigned long long* __restrict__ bitmap) {
    const int h = blockIdx.y, d = threadIdx.x;
    if (__syncthreads_or(d == 0 && atomicAdd(status, 0) != 0)) return;
    const int n_open = *open_count;
    const int split = (n_open <= 512) ? 4 : 1;
    const int n_tasks = n_open * split;
    if (blockIdx.x >= n_tasks) return;

    const int tokens = step[1];
    const int j = d >> 5, lane = d & 31, qhead = h * G_RATIO + j;
    float query[head_dim / 32];
    #pragma unroll
    for (int f = 0; f < head_dim / 32; ++f)
        query[f] = q[qhead * head_dim + f * 32 + lane] * 0.0625f;
    const float loglam = (lam > 0.f) ? logf(lam) : 0.f;
    const int pages_per_task = (split == 4) ? 4 : 16;

    __shared__ float sk[2][4][head_dim], sv[2][4][head_dim];
    // Coalesced 128-bit uint4 staging buffer for quantized formats (i8/q4/k8v4):
    // eliminates uncoalesced byte/half PCIe transactions during direct UVA overflow reads.
    __shared__ uint4 raw_k[64], raw_v[64], raw_ks[2], raw_vs[2];

    auto load_page_to_smem = [&](int pg_abs, int leaf_begin, int leaf_end, int buf) {
        const int t0 = leaf_begin + pg_abs * page_cells;
        const int pcnt = min(page_cells, leaf_end - t0);
        const int lp = t0 / page_cells;
        if (lp < 0 || lp >= logical_pages) {
            if (d == 0) atomicExch(status, 1);
            return;
        }
        const int sl = table[lp];
        if (sl < -1 || sl >= physical_slots) {
            if (d == 0) atomicExch(status, 1);
            return;
        }
        const bool resident = (sl >= 0);
        const KvPlanes& src = resident ? slots : host;
        const int pidx = resident ? sl : lp;
        const size_t base_row = (size_t)(pidx * kv_heads + h) * page_cells;

        if constexpr (Fmt == Format::f16) {
            #pragma unroll
            for (int pt = 0; pt < page_cells; ++pt) {
                if (pt < pcnt) {
                    const size_t idx = (base_row + pt) * head_dim + d;
                    sk[buf][pt][d] = __half2float(src.k_f16[idx]);
                    sv[buf][pt][d] = __half2float(src.v_f16[idx]);
                }
            }
        } else if constexpr (Fmt == Format::i8) {
            // 1024 B k_i8 (64 uint4) + 1024 B v_i8 (64 uint4) + 32 B k_scale (2 uint4) + 32 B v_scale (2 uint4)
            const uint4* pk = reinterpret_cast<const uint4*>(src.k_i8 + base_row * head_dim);
            const uint4* pv_ptr = reinterpret_cast<const uint4*>(src.v_i8 + base_row * head_dim);
            const uint4* pks = reinterpret_cast<const uint4*>(src.k_scale + base_row * (head_dim / Q8_GROUP));
            const uint4* pvs = reinterpret_cast<const uint4*>(src.v_scale + base_row * (head_dim / Q8_GROUP));
            if (d < 64) raw_k[d] = pk[d];
            else if (d < 128) raw_v[d - 64] = pv_ptr[d - 64];
            else if (d < 130) raw_ks[d - 128] = pks[d - 128];
            else if (d < 132) raw_vs[d - 130] = pvs[d - 130];
            __syncthreads();
            const int8_t* sk_c = reinterpret_cast<const int8_t*>(raw_k);
            const int8_t* sv_c = reinterpret_cast<const int8_t*>(raw_v);
            const __half* sk_s = reinterpret_cast<const __half*>(raw_ks);
            const __half* sv_s = reinterpret_cast<const __half*>(raw_vs);
            const int s_off = q8_scale_index(d);
            #pragma unroll
            for (int pt = 0; pt < page_cells; ++pt) {
                if (pt < pcnt) {
                    sk[buf][pt][d] = float(sk_c[pt * head_dim + d]) * __half2float(sk_s[pt * 4 + s_off]);
                    sv[buf][pt][d] = float(sv_c[pt * head_dim + d]) * __half2float(sv_s[pt * 4 + s_off]);
                }
            }
        } else if constexpr (Fmt == Format::q4) {
            // 576 B k_q4 (36 uint4) + 576 B v_q4 (36 uint4)
            const uint4* pk = reinterpret_cast<const uint4*>(src.k_q4 + base_row * Q4_ROW_BYTES);
            const uint4* pv_ptr = reinterpret_cast<const uint4*>(src.v_q4 + base_row * Q4_ROW_BYTES);
            if (d < 36) raw_k[d] = pk[d];
            else if (d < 72) raw_v[d - 36] = pv_ptr[d - 36];
            __syncthreads();
            const uint8_t* sk_q = reinterpret_cast<const uint8_t*>(raw_k);
            const uint8_t* sv_q = reinterpret_cast<const uint8_t*>(raw_v);
            #pragma unroll
            for (int pt = 0; pt < page_cells; ++pt) {
                if (pt < pcnt) {
                    sk[buf][pt][d] = detail::read_q4_elem(sk_q + pt * Q4_ROW_BYTES, d);
                    sv[buf][pt][d] = detail::read_q4_elem(sv_q + pt * Q4_ROW_BYTES, d);
                }
            }
        } else {
            // Format::k8v4: 1024 B k_i8 (64 uint4) + 32 B k_scale (2 uint4) + 576 B v_q4 (36 uint4)
            const uint4* pk = reinterpret_cast<const uint4*>(src.k_i8 + base_row * head_dim);
            const uint4* pks = reinterpret_cast<const uint4*>(src.k_scale + base_row * (head_dim / Q8_GROUP));
            const uint4* pv_ptr = reinterpret_cast<const uint4*>(src.v_q4 + base_row * Q4_ROW_BYTES);
            if (d < 64) raw_k[d] = pk[d];
            else if (d < 100) raw_v[d - 64] = pv_ptr[d - 64];
            else if (d < 102) raw_ks[d - 100] = pks[d - 100];
            __syncthreads();
            const int8_t* sk_c = reinterpret_cast<const int8_t*>(raw_k);
            const __half* sk_s = reinterpret_cast<const __half*>(raw_ks);
            const uint8_t* sv_q = reinterpret_cast<const uint8_t*>(raw_v);
            const int s_off = q8_scale_index(d);
            #pragma unroll
            for (int pt = 0; pt < page_cells; ++pt) {
                if (pt < pcnt) {
                    sk[buf][pt][d] = float(sk_c[pt * head_dim + d]) * __half2float(sk_s[pt * 4 + s_off]);
                    sv[buf][pt][d] = detail::read_q4_elem(sv_q + pt * Q4_ROW_BYTES, d);
                }
            }
        }
    };

    for (int task = blockIdx.x; task < n_tasks; task += gridDim.x) {
        const int leaf = opened_leaves[task / split];
        const int sub = task % split;
        const int leaf_begin = leaf * leaf_cells;
        const int leaf_end = min(tokens, leaf_begin + leaf_cells);
        const unsigned hmask = (masks[leaf] >> (h * G_RATIO)) & 255u;
        const bool active = ((hmask >> j) & 1u) != 0u;
        const unsigned long long sel_bits = bitmap[leaf];

        float lm = -CUDART_INF_F;
        float acc[head_dim / 32] = {};

        const int p_start = sub * pages_per_task;
        const int p_end = min(p_start + pages_per_task, (leaf_end - leaf_begin + page_cells - 1) / page_cells);

        if (hmask && p_start < p_end) {
            int first_pg = p_start;
            while (first_pg < p_end && lam == 0.f && ((sel_bits >> (first_pg * page_cells)) & 15ull) == 0ull)
                ++first_pg;

            if (first_pg < p_end) {
                int cur = 0;
                load_page_to_smem(first_pg, leaf_begin, leaf_end, cur);
                __syncthreads();

                for (int pg = first_pg; pg < p_end; ) {
                    int next_pg = pg + 1;
                    while (next_pg < p_end && lam == 0.f && ((sel_bits >> (next_pg * page_cells)) & 15ull) == 0ull)
                        ++next_pg;

                    const int t0 = leaf_begin + pg * page_cells;
                    const int pcnt = min(page_cells, leaf_end - t0);
                    const unsigned pg_sel = (unsigned)((sel_bits >> (pg * page_cells)) & 15ull);

                    if (active) {
                        float sc[page_cells];
                        #pragma unroll
                        for (int pt = 0; pt < page_cells; ++pt) {
                            const bool tok_on = (pt < pcnt) && (((pg_sel >> pt) & 1u) || lam > 0.f);
                            float dot = 0.f;
                            if (tok_on) {
                                #pragma unroll
                                for (int f = 0; f < head_dim / 32; ++f)
                                    dot = fmaf(query[f], sk[cur][pt][f * 32 + lane], dot);
                                #pragma unroll
                                for (int off = 16; off > 0; off >>= 1)
                                    dot += __shfl_xor_sync(0xffffffffu, dot, off);
                                if (((pg_sel >> pt) & 1u) == 0u) dot += loglam;
                            } else {
                                dot = -CUDART_INF_F;
                            }
                            sc[pt] = dot;
                        }
                        const float pmax = fmaxf(fmaxf(sc[0], sc[1]), fmaxf(sc[2], sc[3]));
                        if (pmax > -CUDART_INF_F) {
                            const float mn = fmaxf(lm, pmax);
                            const float ea = (lm > -CUDART_INF_F) ? __expf(lm - mn) : 0.f;
                            const float e0 = (sc[0] > -CUDART_INF_F) ? __expf(sc[0] - mn) : 0.f;
                            const float e1 = (sc[1] > -CUDART_INF_F) ? __expf(sc[1] - mn) : 0.f;
                            const float e2 = (sc[2] > -CUDART_INF_F) ? __expf(sc[2] - mn) : 0.f;
                            const float e3 = (sc[3] > -CUDART_INF_F) ? __expf(sc[3] - mn) : 0.f;
                            const float den = ea + e0 + e1 + e2 + e3;
                            const float inv = 1.f / den;
                            const float wa = ea * inv;
                            const float w0 = e0 * inv, w1 = e1 * inv, w2 = e2 * inv, w3 = e3 * inv;
                            lm = mn + logf(den);
                            #pragma unroll
                            for (int f = 0; f < head_dim / 32; ++f) {
                                const int col = f * 32 + lane;
                                float vmix = wa * acc[f];
                                if (w0 > 0.f) vmix = fmaf(w0, sv[cur][0][col], vmix);
                                if (w1 > 0.f) vmix = fmaf(w1, sv[cur][1][col], vmix);
                                if (w2 > 0.f) vmix = fmaf(w2, sv[cur][2][col], vmix);
                                if (w3 > 0.f) vmix = fmaf(w3, sv[cur][3][col], vmix);
                                acc[f] = vmix;
                            }
                        }
                    }

                    if (next_pg < p_end) {
                        const int nxt = cur ^ 1;
                        load_page_to_smem(next_pg, leaf_begin, leaf_end, nxt);
                        __syncthreads();
                        cur = nxt;
                    }
                    pg = next_pg;
                }
            }
        }

        const size_t row_out = (size_t)task * Q_HEADS + qhead;
        if (lane == 0) pm[row_out] = lm;
        #pragma unroll
        for (int f = 0; f < head_dim / 32; ++f)
            pv[row_out * head_dim + f * 32 + lane] = acc[f];
        __syncthreads();
    }
}

// Host launch helpers (all CUDA-Graph capturable)
inline cudaError_t launch_kv_leaf_plan(
    const int32_t* step_dev, int n_scalar, int nslots, int ids_capacity,
    const unsigned* masks, const int32_t* table, int32_t* ids, uint8_t* hot,
    Plan* out_plan, int32_t* opened_leaves, int32_t* open_count, cudaStream_t stream) {
    kv_leaf_plan_kernel<<<1, detail::RT, 0, stream>>>(
        step_dev, n_scalar, nslots, ids_capacity, masks, table, ids, hot, out_plan, opened_leaves, open_count);
    return cudaPeekAtLastError();
}

inline cudaError_t launch_kv_leaf_resolve_and_copy(
    const KvResidencyMap& m, const KvPlanes& slots, const KvPlanes& host, Format fmt,
    const int32_t* ids, const Plan* plan_dev, cudaStream_t stream) {
    kv_leaf_resolve_kernel<<<1, detail::RT, 0, stream>>>(m, ids, plan_dev);
    auto e = cudaPeekAtLastError();
    if (e != cudaSuccess) return e;
    kv_leaf_copy_kernel<<<96, 128, 0, stream>>>(m, make_copy_runs(slots, host, fmt));
    return cudaPeekAtLastError();
}

inline cudaError_t launch_exact_leaf_stream(
    Format fmt, const KvPlanes& slots, const KvPlanes& host, const int32_t* table,
    int logical_pages, int physical_slots, const unsigned* masks,
    const int32_t* opened_leaves, const int32_t* open_count, const float* q, float lam,
    float* pm, float* pv, int* status, const int32_t* step,
    const unsigned long long* bitmap, int grid_x, cudaStream_t stream) {
    const dim3 grid(grid_x, kv_heads);
    switch (fmt) {
        case Format::f16:
            exact_leaf_stream_split<Format::f16><<<grid, head_dim, 0, stream>>>(
                slots, host, table, logical_pages, physical_slots, masks, opened_leaves,
                open_count, q, lam, pm, pv, status, step, bitmap);
            break;
        case Format::i8:
            exact_leaf_stream_split<Format::i8><<<grid, head_dim, 0, stream>>>(
                slots, host, table, logical_pages, physical_slots, masks, opened_leaves,
                open_count, q, lam, pm, pv, status, step, bitmap);
            break;
        case Format::q4:
            exact_leaf_stream_split<Format::q4><<<grid, head_dim, 0, stream>>>(
                slots, host, table, logical_pages, physical_slots, masks, opened_leaves,
                open_count, q, lam, pm, pv, status, step, bitmap);
            break;
        case Format::k8v4:
            exact_leaf_stream_split<Format::k8v4><<<grid, head_dim, 0, stream>>>(
                slots, host, table, logical_pages, physical_slots, masks, opened_leaves,
                open_count, q, lam, pm, pv, status, step, bitmap);
            break;
        default:
            return cudaErrorInvalidValue;
    }
    return cudaPeekAtLastError();
}

}  // namespace htrc_kv
