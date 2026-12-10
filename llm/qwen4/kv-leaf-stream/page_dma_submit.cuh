#pragma once
#include "page_dma_batch.hpp"
#include <cuda_runtime.h>

namespace htrc_page_dma {
// The same CUDA 13 batch API as Strata's core/dma_batch.hpp, but with
// already validated aliases instead of its process-wide expert-pointer
// cache. KV allocations and offsets change with sessions. No CUDA call is
// made inside a graph or host callback. Mode 0 is the unbatched baseline.
inline cudaError_t submit(const Plane* planes,int n,const int32_t* ids,int count,
                          int capacity,int slots,int mode,cudaStream_t stream,Stats& stats){
    stats={};
    if(!stream||mode<0||mode>2)return cudaErrorInvalidValue;
    cudaStreamCaptureStatus capture;auto e=cudaStreamIsCapturing(stream,&capture);
    if(e!=cudaSuccess)return e;
    if(capture!=cudaStreamCaptureStatusNone)return cudaErrorStreamCaptureUnsupported;
    const bool ok=visit(planes,n,ids,count,capacity,slots,[&](const Copy* cp,int m,Stats& s){
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && defined(CUDART_VERSION) && CUDART_VERSION >= 13000
        if(mode!=0&&m>1){
            void* dst[batch_limit]{};const void* src[batch_limit]{};size_t sizes[batch_limit]{};
            for(int j=0;j<m;++j){dst[j]=cp[j].dst;src[j]=cp[j].mapped;sizes[j]=cp[j].bytes;}
            cudaMemcpyAttributes attr{};attr.srcAccessOrder=cudaMemcpySrcAccessOrderStream;
#if CUDART_VERSION >= 13040
            if(mode==2)attr.flags=cudaMemcpyFlagPreferOverlapWithCompute;
#endif
            size_t first=0;
            e=cudaMemcpyBatchAsync(dst,src,sizes,size_t(m),&attr,&first,1,stream);
            if(e!=cudaSuccess)return false;
            ++s.submissions;++s.batches;return true;
        }
#endif
        for(int j=0;j<m;++j){
            e=cudaMemcpyAsync(cp[j].dst,cp[j].cpu,cp[j].bytes,cudaMemcpyHostToDevice,stream);
            if(e!=cudaSuccess)return false;
            ++s.submissions;
        }
        return true;
    },stats);
    return ok?cudaSuccess:(e==cudaSuccess?cudaErrorInvalidValue:e);
}
} // namespace htrc_page_dma
