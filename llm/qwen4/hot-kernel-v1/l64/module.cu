#include "htrc_hot_v1.h"
#include "far_attention.cuh"
#include <new>
namespace {
using namespace htrc_attn;
cudaError_t make(void** out,int n,const float* anchor,cudaStream_t stream) noexcept {
    if(!out||n<1||n>32768||!anchor||!stream)return cudaErrorInvalidValue;
    *out=nullptr;
    auto* f=new(std::nothrow) Forest;
    if(!f)return cudaErrorMemoryAllocation;
    auto e=f->init(n,(n+L-1)/L,64ull*1024*1024,anchor,stream);
    if(e!=cudaSuccess){delete f;return e;}
    *out=f;return cudaSuccess;
}
cudaError_t run(void* f,const HtrcPagesV1* p,const float* q,const int32_t* ids,const int32_t* step,
                float l,float r,float* out,int* status,int* pos) noexcept {
    if(!f||!p)return cudaErrorInvalidValue;
    Pages pages{static_cast<const __half*>(p->k),static_cast<const __half*>(p->v),p->table,
                 p->page_size,p->logical_pages,p->physical_pages};
    return static_cast<Forest*>(f)->enqueue_graph(pages,q,ids,step,l,r,false,out,status,pos);
}
void close(void* f) noexcept { delete static_cast<Forest*>(f); }
const HtrcModuleV1 api{1,sizeof(HtrcModuleV1),L,Q,H,D,4,make,run,close};
}
extern "C" __declspec(dllexport) const HtrcModuleV1* strata_htrc_query_v1() noexcept {return &api;}
