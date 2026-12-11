// Opt-in, host-controlled bridge for one cold Qwen4 GGUF prefill.
// Borrows native pooled index keys and FP16 KV pages. No CUDA Graph capture.
// The bridge owns no sequence cache and must not outlive the prompt invocation.
#pragma once
#include "qsa_index.cuh"
#include "far_attention.cuh"
#include "strata/kernels/qsa.hpp"
#include <string>

namespace htrc_bridge {
class Prefill {
public:
    Prefill()=default;
    ~Prefill();
    Prefill(const Prefill&)=delete;
    Prefill& operator=(const Prefill&)=delete;

    // One last query row per chunk, physical layer 3 only. Native scores and
    // native attention have already run. Check their IDs and lambda=0 output.
    // If replace is true, only the final sparse row is replaced by far-field
    // attention AFTER both parity gates pass. Not a performance benchmark.
    bool row(int capacity,int start,int tokens,const strata::kernels::QsaShapes& shape,
             const float* pooled,const float* dead,const float* index_q,
             const float* q,const int32_t* native_ids,const int32_t* step,
             const htrc_attn::Pages& pages,float* native_output,
             bool replace,float lam,float rho,cudaStream_t stream,std::string& err);

    int seen() const {return seen_;}
private:
    bool init(int capacity,const float* q,cudaStream_t stream,std::string& err);
    bool extend(const htrc_attn::Pages& p,int tokens,std::string& err);
    bool evaluate(const htrc_attn::Pages& p,const float* q,int tokens,int width,
                  float lam,float rho,std::string& err);
    bool sync(cudaError_t e,const char* context,std::string& err);
    cudaStream_t stream_=nullptr;
    htrc_qsa::Index index_;
    htrc_attn::Forest forest_;
    float *scores_=nullptr,*anchors_=nullptr,*result_=nullptr;
    int32_t *picked_=nullptr,*status_=nullptr;
    __half *k_=nullptr,*v_=nullptr;
    int capacity_=0,batch_=0,seen_=0;
    bool ready_=false;
};
}
