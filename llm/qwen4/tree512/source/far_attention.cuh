// Fused-v3 HTRC attention (Qwen4 16Q/2KV/D256) — RTX 5070 Ti roofline-optimized:
// 1. Batch-4 vectorized (float4 / uint4) plan_tree_gqa with 4-node block softmax
// 2. Dynamic Split-4 (16-token chunks) double-buffered exact_leaf_split (fills all 70 SMs!)
// 3. 64-CTA (16Q x 4D) 8-way row-parallel float4 reduce_and_publish
// 4. CUDA 13 Graph Conditional Node upkeep skip + shared transient scratch + 1M runtime capacity
#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstddef>
#include <cstdint>

namespace htrc_attn {
constexpr int D=256,H=2,Q=16,G=8,L=64,F=4,R=16,MAX_LEVELS=16,MAX_CAPACITY=1048576;

#ifdef HTRC_FP16_SUMMARY
using SumT = __half;
#else
using SumT = float;
#endif

struct Pages {
    const __half* k=nullptr;
    const __half* v=nullptr;
    const int32_t* table=nullptr;
    int page_size=4,logical_pages=0,physical_pages=0;
};

class Forest {
public:
    Forest()=default;
    ~Forest();
    Forest(const Forest&)=delete;
    Forest& operator=(const Forest&)=delete;
    cudaError_t init(int capacity,int batch_leaves,size_t max_bytes,
                     const float* scaled_anchors,cudaStream_t stream);
    cudaError_t enqueue_graph(const Pages&,const float* q,const int32_t* ids,
                              const int32_t* step,float lambda,float rho,bool force,
                              float* output,int* device_status,int* live_position=nullptr,bool tree_selector=false);
    size_t state_bytes() const { return bytes_; }
private:
    void release();
    cudaError_t outside_graph() const;
    cudaStream_t stream_=nullptr;
    int device_=0;
    float *a_=nullptr,*z_=nullptr,*r_=nullptr,*mass_=nullptr;
    SumT *g_=nullptr,*u_=nullptr;
#ifdef HTRC_MOMENTS_NVFP4
    float *proj_m_=nullptr,*cov_h_=nullptr,*j_gscale_=nullptr;
    uint64_t* j_bits_=nullptr;
    uint8_t* j_scales_=nullptr;
#endif
    int32_t *tree_ids_=nullptr,*tree_step_=nullptr;
    int offsets_[MAX_LEVELS]={},sizes_[MAX_LEVELS]={};
    int capacity_=0,batch_=0,levels_=0,total_=0;
    size_t bytes_=0;
    bool ready_=false, scratch_ref_=false;
};
} // namespace htrc_attn
