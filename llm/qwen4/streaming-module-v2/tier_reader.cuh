#pragma once
#include "stream_pages_v2.hpp"
#include <cuda_fp16.h>

namespace htrc_stream_v2 {
__device__ __forceinline__ float read_q4(const uint8_t* p, int d) {
    const uint8_t* b = p + 18 * (d >> 5);
    const uint16_t raw_d = *reinterpret_cast<const uint16_t*>(b);
    const float s = __half2float(__ushort_as_half(raw_d));
    const unsigned q = b[2 + (d & 15)];
    return s * float(int((d & 16) ? (q >> 4) : (q & 15)) - 8);
}

__device__ inline bool read(const Pages& p, int token, int h, int d, int pos, float& k, float& v) {
    if (token < 0 || token > pos) return false;
    auto l = locate(p, token / 4, pos);
    if (l.tier == invalid) return false;
    const void* const* a = l.tier == resident ? p.slots : l.tier == staged ? p.stage : p.mapped;
    const size_t row = size_t(l.index) * 8 + h * 4 + token % 4, off = row * 256 + d;
    const size_t scale = row * 4 + d / 64;
    if (p.format == f16) {
        k = __half2float(static_cast<const __half*>(a[0])[off]);
        v = __half2float(static_cast<const __half*>(a[1])[off]);
    } else if (p.format == i8) {
        k = float(static_cast<const int8_t*>(a[0])[off]) * __half2float(static_cast<const __half*>(a[2])[scale]);
        v = float(static_cast<const int8_t*>(a[1])[off]) * __half2float(static_cast<const __half*>(a[3])[scale]);
    } else if (p.format == q4) {
        k = read_q4(static_cast<const uint8_t*>(a[0]) + row * 144, d);
        v = read_q4(static_cast<const uint8_t*>(a[1]) + row * 144, d);
    } else if (p.format == k8v4) {
        k = float(static_cast<const int8_t*>(a[0])[off]) * __half2float(static_cast<const __half*>(a[1])[scale]);
        v = read_q4(static_cast<const uint8_t*>(a[2]) + row * 144, d);
    } else return false;
    return true;
}

// Coalesced 128-bit uint4 page loader for one (4-token page, KV head h) across all
// 256 threads of a CTA. Calls locate() ONCE per page (broadcast via smem) and stages
// quantized formats (i8/q4/k8v4) through a 2,112 B uint4 shared buffer to eliminate
// uncoalesced byte/half PCIe UVA transactions.
struct PageStageSmem {
    uint4 raw_k[64];   // up to 1024 B (i8 K or q4 K)
    uint4 raw_v[64];   // up to 1024 B (i8 V or q4 V)
    uint4 raw_ks[2];   // 32 B (i8 K scales)
    uint4 raw_vs[2];   // 32 B (i8 V scales)
    int tier;
    int index;
};

__device__ __forceinline__ bool load_page_coalesced(
    const Pages& p, int page, int pcnt, int h, int d, int pos,
    PageStageSmem& stg, float (&sk)[4][256], float (&sv)[4][256]) {
    if (d == 0) {
        const Location loc = locate(p, page, pos);
        stg.tier = int(loc.tier);
        stg.index = loc.index;
    }
    __syncthreads();
    if (stg.tier == int(invalid)) return false;

    const void* const* a = (stg.tier == int(resident)) ? p.slots
                         : (stg.tier == int(staged))   ? p.stage
                                                       : p.mapped;
    const size_t base_row = (size_t(stg.index) * 2 + h) * 4;
    bool finite_ok = true;

    if (p.format == f16) {
        const __half* pk = static_cast<const __half*>(a[0]) + base_row * 256;
        const __half* pv = static_cast<const __half*>(a[1]) + base_row * 256;
        #pragma unroll
        for (int pt = 0; pt < 4; ++pt) {
            if (pt < pcnt) {
                const float kv = __half2float(pk[pt * 256 + d]);
                const float vv = __half2float(pv[pt * 256 + d]);
                sk[pt][d] = kv; sv[pt][d] = vv;
                if (!isfinite(kv) || !isfinite(vv)) finite_ok = false;
            }
        }
    } else if (p.format == i8) {
        const uint4* pk  = reinterpret_cast<const uint4*>(static_cast<const int8_t*>(a[0]) + base_row * 256);
        const uint4* pv  = reinterpret_cast<const uint4*>(static_cast<const int8_t*>(a[1]) + base_row * 256);
        const uint4* pks = reinterpret_cast<const uint4*>(static_cast<const __half*>(a[2]) + base_row * 4);
        const uint4* pvs = reinterpret_cast<const uint4*>(static_cast<const __half*>(a[3]) + base_row * 4);
        if (d < 64) stg.raw_k[d] = pk[d];
        else if (d < 128) stg.raw_v[d - 64] = pv[d - 64];
        else if (d < 130) stg.raw_ks[d - 128] = pks[d - 128];
        else if (d < 132) stg.raw_vs[d - 130] = pvs[d - 130];
        __syncthreads();
        const int8_t* kc = reinterpret_cast<const int8_t*>(stg.raw_k);
        const int8_t* vc = reinterpret_cast<const int8_t*>(stg.raw_v);
        const __half* ks = reinterpret_cast<const __half*>(stg.raw_ks);
        const __half* vs = reinterpret_cast<const __half*>(stg.raw_vs);
        const int s_off = d >> 6;
        #pragma unroll
        for (int pt = 0; pt < 4; ++pt) {
            if (pt < pcnt) {
                const float kv = float(kc[pt * 256 + d]) * __half2float(ks[pt * 4 + s_off]);
                const float vv = float(vc[pt * 256 + d]) * __half2float(vs[pt * 4 + s_off]);
                sk[pt][d] = kv; sv[pt][d] = vv;
                if (!isfinite(kv) || !isfinite(vv)) finite_ok = false;
            }
        }
    } else if (p.format == q4) {
        const uint4* pk = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(a[0]) + base_row * 144);
        const uint4* pv = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(a[1]) + base_row * 144);
        if (d < 36) stg.raw_k[d] = pk[d];
        else if (d < 72) stg.raw_v[d - 36] = pv[d - 36];
        __syncthreads();
        const uint8_t* kq = reinterpret_cast<const uint8_t*>(stg.raw_k);
        const uint8_t* vq = reinterpret_cast<const uint8_t*>(stg.raw_v);
        #pragma unroll
        for (int pt = 0; pt < 4; ++pt) {
            if (pt < pcnt) {
                const float kv = read_q4(kq + pt * 144, d);
                const float vv = read_q4(vq + pt * 144, d);
                sk[pt][d] = kv; sv[pt][d] = vv;
                if (!isfinite(kv) || !isfinite(vv)) finite_ok = false;
            }
        }
    } else if (p.format == k8v4) {
        const uint4* pk  = reinterpret_cast<const uint4*>(static_cast<const int8_t*>(a[0]) + base_row * 256);
        const uint4* pks = reinterpret_cast<const uint4*>(static_cast<const __half*>(a[1]) + base_row * 4);
        const uint4* pv  = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(a[2]) + base_row * 144);
        if (d < 64) stg.raw_k[d] = pk[d];
        else if (d < 100) stg.raw_v[d - 64] = pv[d - 64];
        else if (d < 102) stg.raw_ks[d - 100] = pks[d - 100];
        __syncthreads();
        const int8_t* kc = reinterpret_cast<const int8_t*>(stg.raw_k);
        const __half* ks = reinterpret_cast<const __half*>(stg.raw_ks);
        const uint8_t* vq = reinterpret_cast<const uint8_t*>(stg.raw_v);
        const int s_off = d >> 6;
        #pragma unroll
        for (int pt = 0; pt < 4; ++pt) {
            if (pt < pcnt) {
                const float kv = float(kc[pt * 256 + d]) * __half2float(ks[pt * 4 + s_off]);
                const float vv = read_q4(vq + pt * 144, d);
                sk[pt][d] = kv; sv[pt][d] = vv;
                if (!isfinite(kv) || !isfinite(vv)) finite_ok = false;
            }
        }
    } else {
        return false;
    }
    return finite_ok;
}
} // namespace htrc_stream_v2
