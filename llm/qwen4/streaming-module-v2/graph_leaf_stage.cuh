#pragma once
#include "stream_pages_v2.hpp"
#include "graph_dma_transport.cuh"
#include <new>

namespace htrc_stream_v2 {
// Runs after evaluation: collect still-absent actual-demand pages for the
// NEXT token. One bounded ascending list, union across heads. No map writes.
static __global__ void export_demand(Demand d,Pages p,int32_t* record){
    __shared__ int prefix[8],used;
    const int pos=d.step[0],tokens=d.step[1],ns=d.step[3];
    if(*d.status||tokens!=pos+1||!demand_shape(d,tokens,ns)||
       (tokens+3)/4>p.logical_pages){
        if(threadIdx.x==0){record[0]=-1;record[1]=0;}
        return;
    }
    if(threadIdx.x==0)used=0;
    __syncthreads();
    const int lane=threadIdx.x&31,warp=threadIdx.x/32;
    for(int start=0;start<pos/4&&used<p.stage_slots;start+=256){
        int page=start+threadIdx.x;
        bool take=candidate(d,p,page,pos,ns);
        unsigned mask=__ballot_sync(0xffffffffu,take);
        if(lane==31)prefix[warp]=__popc(mask);
        __syncthreads();
        if(threadIdx.x==0)for(int w=1;w<8;++w)prefix[w]+=prefix[w-1];
        __syncthreads();
        int at=used+(warp?prefix[warp-1]:0)+__popc(mask&((1u<<lane)-1u));
        if(take&&at<p.stage_slots)record[2+at]=page;
        __syncthreads();
        if(threadIdx.x==0)used=min(p.stage_slots,used+prefix[7]);
        __syncthreads();
    }
    if(threadIdx.x==0){record[0]=pos;record[1]=used;}
}
// Engine-side adapter. NOT a DLL-owned transfer manager. Fixed addresses
// for one state slot/trajectory. Destroy graph execs and drain the producer
// before destruction. Never reuse a stage across an uncommitted trajectory.
class GraphLeafStage {
    Pages view_{};
    uint8_t* data_[4]{};
    htrc_dma::GraphDmaStage* dma_=nullptr;
    cudaStream_t producer_=nullptr;
    size_t bytes_=0;
    bool started_=false,ready_=false;
public:
    GraphLeafStage()=default;
    GraphLeafStage(const GraphLeafStage&)=delete;
    GraphLeafStage& operator=(const GraphLeafStage&)=delete;
    ~GraphLeafStage(){
        if(producer_&&cudaStreamSynchronize(producer_)!=cudaSuccess)std::abort();
        delete dma_;
        for(auto p:data_)if(p)cudaFree(p);
    }
    cudaError_t init(const Pages& backing,int cells,int budget,size_t max_bytes,
        const uint8_t* host_cpu,const uint8_t* host_mapped,size_t host_bytes,cudaStream_t producer){
        if(started_||!producer||!valid_view(backing,cells)||backing.stage_slots||
           !backing.mapped[0]||backing.physical_slots>=backing.logical_pages||
           budget<1||budget>htrc_dma::max_budget||budget>backing.logical_pages)
            return cudaErrorInvalidValue;
        cudaStreamCaptureStatus capture;auto e=cudaStreamIsCapturing(producer,&capture);
        if(e!=cudaSuccess)return e;
        if(capture!=cudaStreamCaptureStatusNone)return cudaErrorStreamCaptureUnsupported;
        size_t bytes=size_t(budget+2)*sizeof(int32_t);
        int n=planes(backing.format);
        for(int a=0;a<n;++a)bytes+=size_t(budget)*stride(backing.format,a);
        if(bytes>max_bytes)return cudaErrorMemoryAllocation;
        started_=true;producer_=producer;view_=backing;bytes_=bytes;
        dma_=new(std::nothrow) htrc_dma::GraphDmaStage;
        if(!dma_)return cudaErrorMemoryAllocation;
        htrc_dma::Plane p[4]{};
        for(int a=0;a<n;++a){
            size_t s=stride(backing.format,a);
            if((e=cudaMalloc(reinterpret_cast<void**>(&data_[a]),size_t(budget)*s))!=cudaSuccess)return e;
            p[a]={static_cast<const uint8_t*>(backing.mapped[a]),data_[a],s};
            view_.stage[a]=data_[a];
        }
        e=dma_->init(host_cpu,host_mapped,host_bytes,p,n,backing.logical_pages,budget);
        if(e!=cudaSuccess)return e;
        view_.stage_record=dma_->record();view_.stage_slots=budget;
        ready_=true;return cudaSuccess;
    }
    size_t device_bytes()const{return bytes_;}
    size_t pinned_bytes()const{return ready_?dma_->pinned_bytes():0;}
    Pages view()const{return ready_?view_:Pages{};}
    htrc_dma::Stats stats()const{return ready_?dma_->stats():htrc_dma::Stats{};}
    cudaError_t prepare(int pos){return ready_?dma_->prepare(pos,producer_):cudaErrorInvalidValue;}
    cudaError_t wait(){return ready_?dma_->wait(producer_):cudaErrorInvalidValue;}
    // Caller invokes only after evaluate and before record lifetime ends.
    // The current stage record is no longer read by the module at this point.
    cudaError_t export_next(const Demand& d){
        if(!ready_||!d.masks||!d.selected||!d.step||!d.status||
           d.cell_capacity<1||d.cell_capacity>view_.logical_pages*4||
           d.leaf_cells<4||d.leaf_cells>512||d.leaf_cells%4||
           d.mask_capacity<(d.cell_capacity+d.leaf_cells-1)/d.leaf_cells)
            return cudaErrorInvalidValue;
        export_demand<<<1,256,0,producer_>>>(d,view_,dma_->record());
        auto e=cudaPeekAtLastError();
        return e==cudaSuccess?dma_->export_record(producer_):e;
    }
};
} // namespace htrc_stream_v2
