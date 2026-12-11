#pragma once
#include <cuda_runtime_api.h>
#include "stream_pages_v2.hpp"

// New symbol/descriptor; never reinterpret or extend a V1 descriptor.
// Engine owns every page plane, the stage, streams and graph lifetimes.
// A module owns only its mathematical state. Plan/evaluate must be recorded
// once in order on the same stream; replay uses the same bound device arrays.
// Device status is authoritative. Check it before committing/publishing a
// token. A failed/cancelled graph requires retiring this trajectory.
struct HtrcModuleV2 {
    uint32_t version, bytes, leaf, queries, kv_heads, head_dim, page_size, format_mask;
    cudaError_t (*create)(void**,int,size_t,const float*,cudaStream_t) noexcept;
    size_t (*state_bytes)(const void*) noexcept;
    cudaError_t (*plan)(void*,const htrc_stream_v2::Pages*,const float*,const int32_t*,
                        const int32_t*,float,float,int,int*,int*,htrc_stream_v2::Demand*) noexcept;
    cudaError_t (*evaluate)(void*,float*) noexcept;
    void (*destroy)(void*) noexcept;
};
using HtrcQueryV2=const HtrcModuleV2* (*)() noexcept;
#if defined(HTRC_V2_BUILD) && defined(_WIN32)
#define HTRC_V2_EXPORT __declspec(dllexport)
#elif defined(HTRC_V2_BUILD)
#define HTRC_V2_EXPORT __attribute__((visibility("default")))
#else
#define HTRC_V2_EXPORT
#endif
extern "C" HTRC_V2_EXPORT const HtrcModuleV2* strata_htrc_query_v2() noexcept;
