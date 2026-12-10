#pragma once
// CUDA Graph-compatible QSA+: UVA same-token or host DMA one-token-ahead.
// Caller owns model weights, state and graph lifetime.
#include <cuda_runtime.h>
#include <cstddef>
#include "strata/kernels/kv_stream.hpp"
#include "graph_qsa_policy.hpp"

namespace strata::kernels {
struct GraphQsaWeights {
    const float *hc_norm=nullptr,*index_norm=nullptr;
    const uint16_t *hc_down=nullptr,*hc_up=nullptr,*hc_inject=nullptr,*index_q=nullptr;
    int n=0,hc=0,lr=0;
    float eps=0;
};
struct GraphQsaStage;
cudaError_t graph_qsa_create(GraphQsaStage** out,const KvStreamMap& map,
    const QsaAttnPools& slots,const KvHostPools& host,int fmt,const QsaShapes& shape,
    const GraphQsaWeights& weights,const float* pooled,const float* dead,
    const float* cos_tab,const float* sin_tab,int max_blocks,int pages,size_t max_bytes,
    bool dma=false,const uint8_t* host_cpu=nullptr,const uint8_t* host_mapped=nullptr,size_t host_bytes=0);
struct GraphQsaDmaStats { uint64_t calls=0,pages=0,runs=0,copies=0,bytes=0,submissions=0,batches=0; };
GraphQsaDmaStats graph_qsa_dma_stats(const GraphQsaStage*);
cudaError_t graph_qsa_prepare_dma(GraphQsaStage*,int pos,cudaStream_t producer);
size_t graph_qsa_bytes(const GraphQsaStage*);
void graph_qsa_destroy(GraphQsaStage*);
// Record on producer before source residual reuse; target keys and sealed
// host pages immutable until join, which MUST precede the target append.
cudaError_t graph_qsa_predict(GraphQsaStage*,const float* residual,const int32_t* positions,
                              const int32_t* step,cudaStream_t producer);
cudaError_t graph_qsa_join(GraphQsaStage*,cudaStream_t producer);
// Only actual native IDs and steps determine cache residency. Caller must
// execute predict and join exactly once per window before this call.
cudaError_t graph_qsa_resolve(GraphQsaStage*,const int32_t* ids,const int32_t* step,
                              int cap,cudaStream_t producer);
} // namespace strata::kernels
