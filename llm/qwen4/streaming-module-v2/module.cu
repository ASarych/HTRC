#define HTRC_V2_BUILD
#include "htrc_hot_v2.h"
#include "forest.hpp"
#include "stream_capacity.hpp"
#include <new>
namespace {
using htrc_attn::Forest;
cudaError_t create(void** out,int n,size_t budget,const float* anchor,cudaStream_t stream) noexcept {
    if(!out||*out||n<1||n>htrc_stream_v2::max_cells||!budget||!anchor||!stream)return cudaErrorInvalidValue;
    // Tune scratch width within the actual budget; no leaf or context is
    // dropped when the scratch allocation is smaller than the full mask.
    using namespace htrc_attn;
    const int scratch=htrc_stream_capacity::choose_scratch<L,F,H,Q,D>(n,budget,256);
    if(!scratch)return cudaErrorMemoryAllocation;
    auto* f=new(std::nothrow) Forest;
    if(!f)return cudaErrorMemoryAllocation;
    auto e=f->init(n,scratch,budget,anchor,stream);
    if(e!=cudaSuccess){delete f;return e;}
    *out=f;return cudaSuccess;
}
size_t bytes(const void* f) noexcept{return f?static_cast<const Forest*>(f)->state_bytes():0;}
cudaError_t plan(void* f,const htrc_stream_v2::Pages* p,const float* q,const int32_t* ids,
    const int32_t* step,float lambda,float rho,int force,int* status,int* live,
    htrc_stream_v2::Demand* demand) noexcept{
    if(!f||!p||!demand||(force!=0&&force!=1))return cudaErrorInvalidValue;
    *demand={};
    return static_cast<Forest*>(f)->plan_stream(*p,q,ids,step,lambda,rho,force!=0,status,live,*demand);
}
cudaError_t evaluate(void* f,float* out) noexcept {
    return f?static_cast<Forest*>(f)->evaluate_stream(out):cudaErrorInvalidValue;
}
void destroy(void* f) noexcept{delete static_cast<Forest*>(f);}
const HtrcModuleV2 api{2,sizeof(HtrcModuleV2),htrc_attn::L,htrc_attn::Q,htrc_attn::H,htrc_attn::D,4,
                       htrc_stream_v2::formats,create,bytes,plan,evaluate,destroy};
}
extern "C" HTRC_V2_EXPORT const HtrcModuleV2* strata_htrc_query_v2() noexcept{return &api;}
