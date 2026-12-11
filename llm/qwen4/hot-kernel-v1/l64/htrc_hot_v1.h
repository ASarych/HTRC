#pragma once
#include <cuda_runtime_api.h>
#include <cstdint>

// No model ownership crosses this ABI. All buffers are borrowed device pointers.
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
