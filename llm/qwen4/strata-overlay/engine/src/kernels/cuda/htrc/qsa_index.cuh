// Native CUDA QSA index experiment for Strata qwen4exp.
// One owner = one layer, sequence and CUDA stream. Borrow the native FP32 pooled keys.
// No model/runtime dependency; use the existing Strata weighted-cell top-k downstream.
#pragma once
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace htrc_qsa {
constexpr int dim=128, heads=4, leaf=16, fanout=4, seed_limit=2048, max_levels=16;

// Host-controlled first implementation. Not graph-capture safe: prefix/launch sizes
// are host values. Do not call it from Strata's recorded verifier graph.
class Index {
public:
    Index()=default;
    ~Index();
    Index(const Index&)=delete;
    Index& operator=(const Index&)=delete;

    // Fixed capacity in completed four-token groups; no raw key copy.
    cudaError_t init(int capacity, std::size_t max_bytes, cudaStream_t stream);
    // Pooled pointer must remain stable until reset; old completed keys immutable.
    // Append launches only the nodes newly closed since the previous update.
    cudaError_t update(const float* pooled, int completed_groups);
    // Call before any overwrite of a rejected suffix, cache replacement, or reuse.
    cudaError_t truncate(int accepted_groups);
    cudaError_t reset();
    // q [4,128], dead [128], scores [at least groups+1], all device pointers.
    // Visible tokens may be an earlier prefix of the indexed keys (causal prefill).
    // Output matches the score layout of Strata's qsa_block_topk. Pruned complete
    // groups get -inf. Native partial tail gets its +1e9 bias, zero-weight spare
    // entry is still scored. No claim of native bitwise parity until GPU test.
    // Caller sets width=min(tokens,2051). groups=floor(tokens/4).
    // 'dense' explicitly bypasses all pruning for parity/fallback.
    cudaError_t score(const float* q,const float* dead,int tokens,int width,
                      float* scores,int score_capacity,bool dense=false);
    std::size_t state_bytes() const {return bytes_;}
    int groups() const {return groups_;}
private:
    void release();
    cudaStream_t stream_=nullptr;
    const float* keys_=nullptr;
    float *centers_=nullptr,*radii_=nullptr,*seeds_=nullptr,*cut_=nullptr;
    int* live_=nullptr;
    int capacity_=0,groups_=0,levels_=0,total_=0;
    int offset_[max_levels]={}, size_[max_levels]={};
    std::size_t bytes_=0;
    bool ready_=false;
};
} // namespace htrc_qsa
