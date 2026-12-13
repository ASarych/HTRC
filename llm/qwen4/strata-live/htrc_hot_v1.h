#pragma once
#include <cuda_runtime_api.h>
#include <cstdint>

struct HtrcPagesV1 {
    const void *k, *v;
    const int32_t* table;
    int page_size, logical_pages, physical_pages;
};
struct HtrcModuleV1 {
    uint32_t version, bytes, leaf, queries, kv_heads, head_dim, page_size;
    cudaError_t (*create)(void**,int,const float*,cudaStream_t) noexcept;
    cudaError_t (*enqueue)(void*,const HtrcPagesV1*,const float*,const int32_t*,const int32_t*,
                           float,float,float*,int*,int*) noexcept;
    void (*destroy)(void*) noexcept;
};
using HtrcQueryV1=const HtrcModuleV1* (*)() noexcept;

// Versioned optional extension. Existing V1 FP16 modules are ABI unchanged.
struct HtrcPagesInt8V1 {
    const int8_t *k, *v;
    const uint16_t *k_scale, *v_scale;
    const int32_t* table;
    int page_size, logical_pages, physical_pages;
};
using HtrcEnqueueInt8V1=cudaError_t (*)(void*,const HtrcPagesInt8V1*,const float*,
    const int32_t*,const int32_t*,float,float,float*,int*,int*) noexcept;
