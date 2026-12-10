#pragma once
#include "htrc_hot_v2.h"
#include "strata/kernels/kv_stream.hpp"

namespace strata::kernels {
struct StreamV2Stage;
cudaError_t stream_v2_create(StreamV2Stage** out,htrc_stream_v2::Pages* pages,
    const KvStreamMap& map,int cells,int budget,size_t bytes,const uint8_t* cpu,
    const uint8_t* mapped,size_t host_bytes,cudaStream_t producer);
void stream_v2_destroy(StreamV2Stage*);
size_t stream_v2_bytes(const StreamV2Stage*);
cudaError_t stream_v2_prepare(StreamV2Stage*,int pos);
cudaError_t stream_v2_resolve(StreamV2Stage*,const int32_t* ids,const int32_t* step,int cap);
cudaError_t stream_v2_export(StreamV2Stage*,const htrc_stream_v2::Demand&);
} // namespace strata::kernels
