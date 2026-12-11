#pragma once
// Native module API v1: borrowed device buffers, one cold prefill owner/stream.
// Modules may allocate private state, but may never own or modify model weights
// or the authoritative KV pages. No graph capture or speculative decode in v1.
#include "attention_modules.hpp"
#include "far_attention.cuh"
#include "strata/kernels/qsa.hpp"
#include <memory>
#include <string>

namespace htrc_modular {
struct Row {
    int capacity,start,tokens,width;
    const strata::kernels::QsaShapes& shape;
    const float *pooled,*dead,*index_q,*q;
    const int32_t *native_ids,*step;
    const htrc_attn::Pages& pages;
    const float* native_output;
    cudaStream_t stream;
};

// Selector supplies sorted unique causal IDs in the native width/layout.
// Borrowed result remains valid until the next call or destruction.
class Selector {
public:
    virtual ~Selector()=default;
    virtual bool select(const Row&,const int32_t*& selected,std::string& error)=0;
};
// An operator observes every prefix. It may maintain incremental private state.
// It returns a private device output only for a requested replacement. The
// coordinator, not the module, publishes that result to the engine.
class Operator {
public:
    virtual ~Operator()=default;
    virtual bool observe(const Row&,const int32_t* selected,
                         const htrc_modules::Plan&,bool replace,
                         const float*& result,std::string& error)=0;
};
std::unique_ptr<Selector> make_selector(const std::string& name);
std::unique_ptr<Operator> make_operator(const std::string& name);

class Prefill {
public:
    Prefill()=default;
    Prefill(const Prefill&)=delete;
    Prefill& operator=(const Prefill&)=delete;
    bool row(int capacity,int start,int tokens,const strata::kernels::QsaShapes& shape,
             const float* pooled,const float* dead,const float* index_q,const float* q,
             const int32_t* native_ids,const int32_t* step,const htrc_attn::Pages& pages,
             float* native_output,const htrc_modules::Plan& plan,bool replace,
             cudaStream_t stream,std::string& error);
    int seen()const{return seen_;}
private:
    std::unique_ptr<Selector> selector_;
    std::unique_ptr<Operator> operator_;
    htrc_modules::Plan plan_;
    int seen_=0,capacity_=0;
    cudaStream_t stream_=nullptr;
};
} // namespace htrc_modular
