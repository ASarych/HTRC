// Include exactly once, at the end of the pinned native kv_stream.cu.
// Reuse original Runs, block_scan and CLOCK resolver from that TU.
#include "graph_qsa_prefetch.hpp"
#include "graph_dma_transport.cuh"
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/rope.hpp"
#include "strata/kernels/pdl.hpp"
#include <new>
#include <cmath>

namespace strata::kernels {
namespace {
using namespace qsa_graph_policy;
struct GraphStageView {
    int32_t* page_to_stage=nullptr;
    int32_t* pages=nullptr;
    int32_t* count=nullptr;
    uint8_t* data[4]{};
    int budget=0;
};
__global__ void graph_prediction_step(const int32_t* step,int32_t* prediction,int capacity){
    int cells=prediction_cells(sealed_pages(step[kStepPos],capacity));
    prediction[kStepPos]=cells-1;
    prediction[kStepNKv]=cells;
    prediction[kStepNBid]=cells/4;
    prediction[kStepWidth]=prediction_width(cells);
}
// Deterministic prefix-scan of the native ascending predicted cell list.
// Map is read-only here. Only missing, already completed pages qualify.
__global__ void graph_stage_plan(KvStreamMap m,GraphStageView v,
              const int32_t* actual_step,const int32_t* pred_step,const int32_t* ids){
    __shared__ int warp_sums[32],used;
    if(threadIdx.x==0)used=0;
    __syncthreads();
    int width=pred_step[kStepWidth];
    int sealed=sealed_pages(actual_step[kStepPos],int(m.n_blocks));
    for(int base=0;base<width;base+=RT){
        int j=base+threadIdx.x,id=j<width?ids[j]:-1,prev=j>0&&j<width?ids[j-1]:-1;
        bool take=id>=0&&id/4<sealed&&eligible(id,prev,sealed,m.page_table[id/4]);
        int total=0,rank=block_scan(take?1:0,warp_sums,total),offset=used+rank;
        if(take&&offset<v.budget){v.pages[offset]=id/4;if(v.page_to_stage)v.page_to_stage[id/4]=offset;}
        __syncthreads();
        if(threadIdx.x==0)used=min(v.budget,used+total);
        __syncthreads();
    }
    if(threadIdx.x==0)*v.count=used;
}
// UVA gather on a side stream (SMs + PCIe, NOT a copy-engine DMA).
__global__ void graph_stage_upload(Runs r,GraphStageView v){
    for(int j=blockIdx.x;j<*v.count;j+=gridDim.x){
        int p=v.pages[j];
        for(int a=0;a<r.n;++a){
            const uint4* src=reinterpret_cast<const uint4*>(r.src[a]+size_t(p)*r.len[a]);
            uint4* dst=reinterpret_cast<uint4*>(v.data[a]+size_t(j)*r.len[a]);
            for(int i=threadIdx.x;i<r.len[a]/16;i+=blockDim.x)dst[i]=src[i];
        }
    }
}
__global__ void graph_stage_copy(KvStreamMap m,Runs r,GraphStageView v){
    for(int j=blockIdx.x;j<m.ctl[2];j+=gridDim.x){
        int p=m.miss_block[j],slot=m.miss_slot[j],st=v.page_to_stage[p];
        for(int a=0;a<r.n;++a){
            const uint4* src=reinterpret_cast<const uint4*>(
                st>=0&&st<*v.count?v.data[a]+size_t(st)*r.len[a]:r.src[a]+size_t(p)*r.len[a]);
            uint4* dst=reinterpret_cast<uint4*>(r.dst[a]+size_t(slot)*r.len[a]);
            for(int i=threadIdx.x;i<r.len[a]/16;i+=blockDim.x)dst[i]=src[i];
        }
    }
}
// Current token's DMA metadata is separate from the actual CLOCK map.
// The external event joins the H2D copies before this kernel reads them.
__global__ void graph_dma_copy(KvStreamMap m,Runs r,GraphStageView v,
                                const int32_t* record,const int32_t* step){
    int n=record[0]==step[kStepPos]&&record[1]>=0&&record[1]<=v.budget?record[1]:0;
    for(int j=blockIdx.x;j<m.ctl[2];j+=gridDim.x){
        int p=m.miss_block[j],slot=m.miss_slot[j],lo=0,hi=n;
        while(lo<hi){int mid=lo+(hi-lo)/2;if(record[mid+2]<p)lo=mid+1;else hi=mid;}
        bool hit=lo<n&&record[lo+2]==p;
        for(int a=0;a<r.n;++a){
            const uint4* src=reinterpret_cast<const uint4*>(
                hit?v.data[a]+size_t(lo)*r.len[a]:r.src[a]+size_t(p)*r.len[a]);
            uint4* dst=reinterpret_cast<uint4*>(r.dst[a]+size_t(slot)*r.len[a]);
            for(int i=threadIdx.x;i<r.len[a]/16;i+=blockDim.x)dst[i]=src[i];
        }
    }
}
__global__ void graph_dma_export_pos(int32_t* record,const int32_t* step){record[0]=step[kStepPos];}
struct NoPdl {
    bool old;
    NoPdl():old(pdl_scope()){pdl_scope()=false;}
    ~NoPdl(){pdl_scope()=old;}
};
}
struct GraphQsaStage {
    KvStreamMap map{};
    Runs runs{};
    QsaShapes shape{};
    GraphQsaWeights w{};
    GraphStageView v{};
    const float *pooled=nullptr,*dead=nullptr,*cos_tab=nullptr,*sin_tab=nullptr;
    float *residual=nullptr,*xn=nullptr,*lo=nullptr,*rs=nullptr,*inject=nullptr,*mixed=nullptr,*q=nullptr,*scores=nullptr;
    int32_t *pred_step=nullptr,*pred_ids=nullptr;
    int max_blocks=0;
    size_t bytes=0;
    htrc_dma::GraphDmaStage* dma=nullptr;
    cudaStream_t side=nullptr;
    cudaEvent_t fork=nullptr,ready=nullptr;
    ~GraphQsaStage(){
        // Owner destroys all referencing graph execs and drains producer
        // BEFORE deletion. Also drain a partially initialized side stream.
        if(side)(void)cudaStreamSynchronize(side);
        if(fork)cudaEventDestroy(fork);
        if(ready)cudaEventDestroy(ready);
        if(side)cudaStreamDestroy(side);
        delete dma; // drain DMA before releasing the borrowed stage planes
        for(auto p:{residual,xn,lo,rs,inject,mixed,q,scores})if(p)cudaFree(p);
        for(auto p:{pred_step,pred_ids,v.page_to_stage,v.pages,v.count})if(p)cudaFree(p);
        for(auto p:v.data)if(p)cudaFree(p);
    }
};
cudaError_t graph_qsa_create(GraphQsaStage** out,const KvStreamMap& map,
    const QsaAttnPools& slots,const KvHostPools& host,int fmt,const QsaShapes& s,
    const GraphQsaWeights& w,const float* pooled,const float* dead,
    const float* cos_tab,const float* sin_tab,int max_blocks,int pages,size_t max_bytes,
    bool dma,const uint8_t* host_cpu,const uint8_t* host_mapped,size_t host_bytes){
    if(!out||*out||s.page_size!=4||s.idx_block!=4||s.idx_top_k!=2048||
       s.idx_n_head!=4||s.idx_dim!=128||s.n_head!=16||s.n_head_kv!=2||s.head_dim!=256||
       s.n_rot<2||s.n_rot>128||s.n_rot%2||qsa_pools_fp8(slots)||fmt<kKvF16||fmt>kKvHybrid||
       map.n_blocks<1||map.n_blocks>max_pages||map.n_slots<RT||map.n_slots>map.n_blocks||
       pages<1||pages>513||pages>map.n_blocks||max_blocks<map.n_blocks+1||max_blocks>max_pages+2||
       !map.page_table||slots.page_table!=map.page_table||!map.slot_block||!map.slot_stamp||
       !map.slot_ref||!map.ctl||!map.miss_block||!map.miss_slot||!pooled||!dead||
       (!native_rope_enabled()&&(!cos_tab||!sin_tab))||
       !fused_gr_supported(w.n,w.hc,w.lr)||!std::isfinite(w.eps)||w.eps<=0||
       !w.hc_norm||!w.index_norm||!w.hc_down||!w.hc_up||!w.hc_inject||!w.index_q)
        return cudaErrorInvalidValue;
    Runs r=runs_of(slots,host,fmt,s);
    size_t payload=0;
    for(int i=0;i<r.n;++i){
        if(!r.src[i]||!r.dst[i]||r.len[i]<=0||r.len[i]%16||
           reinterpret_cast<uintptr_t>(r.src[i])%16||reinterpret_cast<uintptr_t>(r.dst[i])%16)
            return cudaErrorInvalidValue;
        payload+=size_t(pages)*r.len[i];
    }
    const size_t scratch=(2*size_t(w.n)*w.hc+w.lr+2*w.hc+w.n+512+max_blocks)*sizeof(float);
    const size_t meta=(size_t(map.n_blocks)+pages+1+4+max_width+(dma?pages+2:0))*sizeof(int32_t);
    if(payload+scratch+meta>max_bytes)return cudaErrorMemoryAllocation;
    auto* a=new(std::nothrow) GraphQsaStage;
    if(!a)return cudaErrorMemoryAllocation;
    a->map=map;a->runs=r;a->shape=s;a->w=w;a->pooled=pooled;a->dead=dead;
    a->cos_tab=cos_tab;a->sin_tab=sin_tab;a->max_blocks=max_blocks;a->v.budget=pages;
    a->bytes=payload+scratch+meta;
    cudaError_t e;
    auto alloc=[&](auto** p,size_t n){return cudaMalloc(reinterpret_cast<void**>(p),n*sizeof(**p));};
    if((e=cudaStreamCreateWithFlags(&a->side,cudaStreamNonBlocking))!=cudaSuccess||
       (e=cudaEventCreateWithFlags(&a->fork,cudaEventDisableTiming))!=cudaSuccess||
       (e=cudaEventCreateWithFlags(&a->ready,cudaEventDisableTiming))!=cudaSuccess||
       (e=alloc(&a->residual,size_t(w.n)*w.hc))!=cudaSuccess||
       (e=alloc(&a->xn,size_t(w.n)*w.hc))!=cudaSuccess||
       (e=alloc(&a->lo,w.lr))!=cudaSuccess||(e=alloc(&a->rs,w.hc))!=cudaSuccess||
       (e=alloc(&a->inject,w.hc))!=cudaSuccess||(e=alloc(&a->mixed,w.n))!=cudaSuccess||
       (e=alloc(&a->q,512))!=cudaSuccess||(e=alloc(&a->scores,max_blocks))!=cudaSuccess||
       (e=alloc(&a->pred_step,4))!=cudaSuccess||(e=alloc(&a->pred_ids,max_width))!=cudaSuccess||
       (e=alloc(&a->v.page_to_stage,map.n_blocks))!=cudaSuccess||
       (e=alloc(&a->v.pages,pages))!=cudaSuccess||(e=alloc(&a->v.count,1))!=cudaSuccess){
        delete a;return e;
    }
    for(int i=0;i<r.n;++i)if((e=alloc(&a->v.data[i],size_t(pages)*r.len[i]))!=cudaSuccess){
        delete a;return e;
    }
    if(dma){
        a->dma=new(std::nothrow) htrc_dma::GraphDmaStage;
        if(!a->dma){delete a;return cudaErrorMemoryAllocation;}
        htrc_dma::Plane planes[4]{};
        for(int i=0;i<r.n;++i)planes[i]={r.src[i],a->v.data[i],size_t(r.len[i])};
        e=a->dma->init(host_cpu,host_mapped,host_bytes,planes,r.n,int(map.n_blocks),pages);
        if(e!=cudaSuccess){delete a;return e;}
    }
    *out=a;return cudaSuccess;
}
size_t graph_qsa_bytes(const GraphQsaStage* a){return a?a->bytes:0;}
void graph_qsa_destroy(GraphQsaStage* a){delete a;}
GraphQsaDmaStats graph_qsa_dma_stats(const GraphQsaStage* a){
    if(!a||!a->dma)return {};
    const auto s=a->dma->stats();return {s.calls,s.pages,s.runs,s.copies,s.bytes,s.submissions,s.batches};
}
cudaError_t graph_qsa_prepare_dma(GraphQsaStage* a,int pos,cudaStream_t producer){
    return a&&a->dma?a->dma->prepare(pos,producer):cudaErrorInvalidValue;
}
cudaError_t graph_qsa_predict(GraphQsaStage* a,const float* residual,const int32_t* positions,
                               const int32_t* step,cudaStream_t producer){
    if(!a||!residual||!positions||!step||!producer)return cudaErrorInvalidValue;
    NoPdl guard;
    auto& w=a->w;auto side=a->side;
    cudaError_t e;
    if((e=cudaMemcpyAsync(a->residual,residual,size_t(w.n)*w.hc*sizeof(float),cudaMemcpyDeviceToDevice,producer))!=cudaSuccess||
       (e=cudaEventRecord(a->fork,producer))!=cudaSuccess||
       (e=cudaStreamWaitEvent(side,a->fork,0))!=cudaSuccess)return e;
    FusedGrArgs h{};
    h.R=a->residual;h.R_out=a->residual;h.apply=false;
    h.w_norm=w.hc_norm;h.w_down=w.hc_down;h.w_up=w.hc_up;h.w_inject=w.hc_inject;
    h.eps=w.eps;h.lo=a->lo;h.rs=a->rs;h.inject_out=a->inject;h.mixed=a->mixed;
    (void)fused_gr_read_multi(&h,1,a->xn,side);
    if((e=cudaPeekAtLastError())!=cudaSuccess)return e;
    bf16_gemv_fp32_mmvf(a->mixed,w.index_q,a->q,w.n,512,side);
    if((e=cudaPeekAtLastError())!=cudaSuccess)return e;
    if(native_qsa_enabled())native_qsa_rms_norm_weighted(a->q,w.index_norm,a->q,128,4,w.eps,side);
    else rms_norm_weighted(a->q,w.index_norm,4,128,w.eps,side);
    if((e=cudaPeekAtLastError())!=cudaSuccess)return e;
    if(native_rope_enabled())native_rope_apply(a->q,a->q,4,128,int(a->shape.n_rot),rope_scaling(),positions,side);
    else rope_neox_apply(a->q,a->q,4,128,int(a->shape.n_rot),a->cos_tab,a->sin_tab,positions,side);
    if((e=cudaPeekAtLastError())!=cudaSuccess)return e;
    graph_prediction_step<<<1,1,0,side>>>(step,a->pred_step,int(a->map.n_blocks));
    if((e=cudaPeekAtLastError())!=cudaSuccess)return e;
    qsa_block_scores(a->pooled,a->dead,a->q,a->pred_step,1,a->max_blocks,a->shape,a->scores,side);
    qsa_block_topk(a->scores,a->pred_step,1,a->max_blocks,max_width,a->shape,a->pred_ids,side);
    if((e=cudaPeekAtLastError())!=cudaSuccess)return e;
    // DMA mode exports this prediction after actual resolution for NEXT token.
    // It never runs the SM/UVA speculative upload.
    if(a->dma)return cudaEventRecord(a->ready,side);
    if((e=cudaMemsetAsync(a->v.page_to_stage,0xff,size_t(a->map.n_blocks)*sizeof(int32_t),side))!=cudaSuccess)return e;
    graph_stage_plan<<<1,RT,0,side>>>(a->map,a->v,step,a->pred_step,a->pred_ids);
    if((e=cudaPeekAtLastError())!=cudaSuccess)return e;
    graph_stage_upload<<<96,128,0,side>>>(a->runs,a->v);
    if((e=cudaPeekAtLastError())!=cudaSuccess)return e;
    return cudaEventRecord(a->ready,side);
}
cudaError_t graph_qsa_join(GraphQsaStage* a,cudaStream_t producer){
    return a&&producer?cudaStreamWaitEvent(producer,a->ready,0):cudaErrorInvalidValue;
}
cudaError_t graph_qsa_resolve(GraphQsaStage* a,const int32_t* ids,const int32_t* step,
                               int cap,cudaStream_t producer){
    if(!a||!ids||!step||cap!=max_width||a->map.n_slots<RT||cap/page_cells+2>a->map.n_slots||!producer)return cudaErrorInvalidValue;
    resolve_kernel<<<1,RT,0,producer>>>(a->map,ids,step,1,cap,4);
    auto e=cudaPeekAtLastError();if(e!=cudaSuccess)return e;
    if(!a->dma){
        graph_stage_copy<<<96,128,0,producer>>>(a->map,a->runs,a->v);
        return cudaPeekAtLastError();
    }
    if((e=a->dma->wait(producer))!=cudaSuccess)return e;
    int32_t* rec=a->dma->record();
    graph_dma_copy<<<96,128,0,producer>>>(a->map,a->runs,a->v,rec,step);
    if((e=cudaPeekAtLastError())!=cudaSuccess)return e;
    // Re-plan from predicted IDs after the real CLOCK update, so selected
    // pages already resident after this token are not sent again by DMA.
    GraphStageView next=a->v;next.pages=rec+2;next.count=rec+1;next.page_to_stage=nullptr;
    graph_stage_plan<<<1,RT,0,producer>>>(a->map,next,step,a->pred_step,a->pred_ids);
    if((e=cudaPeekAtLastError())!=cudaSuccess)return e;
    graph_dma_export_pos<<<1,1,0,producer>>>(rec,step);
    if((e=cudaPeekAtLastError())!=cudaSuccess)return e;
    return a->dma->export_record(producer);
}
} // namespace strata::kernels
