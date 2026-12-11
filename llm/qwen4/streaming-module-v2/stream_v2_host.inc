// Include after graph_qsa_prefetch.inc in the same native kv_stream.cu TU.
// Reuse its native CLOCK resolver and dual-source copy; no new map owner.
#include "stream_v2_host.hpp"
#include "graph_leaf_stage.cuh"
#include <new>
namespace strata::kernels {
struct StreamV2Stage {
    htrc_stream_v2::GraphLeafStage stage;
    KvStreamMap map{};
    Runs runs{};
    cudaStream_t producer=nullptr;
};
cudaError_t stream_v2_create(StreamV2Stage** out,htrc_stream_v2::Pages* pages,
    const KvStreamMap& map,int cells,int budget,size_t bytes,const uint8_t* cpu,
    const uint8_t* mapped,size_t host_bytes,cudaStream_t producer){
    if(!out||*out||!pages||!producer||map.page_table!=pages->table||
       map.n_blocks!=pages->logical_pages||map.n_slots!=pages->physical_slots||
       map.n_slots<RT||!map.ctl||!map.slot_block||!map.slot_stamp||!map.slot_ref||
       !map.miss_block||!map.miss_slot)return cudaErrorInvalidValue;
    auto* s=new(std::nothrow) StreamV2Stage;
    if(!s)return cudaErrorMemoryAllocation;
    s->map=map;s->producer=producer;s->runs.n=htrc_stream_v2::planes(pages->format);
    auto e=s->stage.init(*pages,cells,budget,bytes,cpu,mapped,host_bytes,producer);
    if(e!=cudaSuccess){delete s;return e;}
    for(int a=0;a<s->runs.n;++a){
        s->runs.src[a]=static_cast<const uint8_t*>(pages->mapped[a]);
        s->runs.dst[a]=static_cast<uint8_t*>(const_cast<void*>(pages->slots[a]));
        s->runs.len[a]=int(htrc_stream_v2::stride(pages->format,a));
    }
    *pages=s->stage.view();*out=s;return cudaSuccess;
}
void stream_v2_destroy(StreamV2Stage* s){delete s;}
size_t stream_v2_bytes(const StreamV2Stage* s){return s?s->stage.device_bytes():0;}
cudaError_t stream_v2_prepare(StreamV2Stage* s,int pos){
    return s?s->stage.prepare(pos):cudaErrorInvalidValue;
}
cudaError_t stream_v2_resolve(StreamV2Stage* s,const int32_t* ids,const int32_t* step,int cap){
    if(!s||!ids||!step||cap!=2051||s->map.n_slots<RT||cap/4+2>s->map.n_slots)
        return cudaErrorInvalidValue;
    resolve_kernel<<<1,RT,0,s->producer>>>(s->map,ids,step,1,cap,4);
    auto e=cudaPeekAtLastError();if(e!=cudaSuccess)return e;
    if((e=s->stage.wait())!=cudaSuccess)return e;
    auto p=s->stage.view();GraphStageView v{};v.budget=p.stage_slots;
    for(int a=0;a<s->runs.n;++a)v.data[a]=static_cast<uint8_t*>(const_cast<void*>(p.stage[a]));
    graph_dma_copy<<<96,128,0,s->producer>>>(s->map,s->runs,v,p.stage_record,step);
    return cudaPeekAtLastError();
}
cudaError_t stream_v2_export(StreamV2Stage* s,const htrc_stream_v2::Demand& d){
    return s?s->stage.export_next(d):cudaErrorInvalidValue;
}
} // namespace strata::kernels
