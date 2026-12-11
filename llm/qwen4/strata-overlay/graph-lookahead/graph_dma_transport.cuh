#pragma once
#include "graph_dma_plan.hpp"
#include "page_dma_submit.cuh"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdlib>

namespace htrc_dma {
struct Plane { const uint8_t* mapped=nullptr; uint8_t* stage=nullptr; size_t stride=0; };
struct Stats { uint64_t calls=0, pages=0, runs=0, copies=0, bytes=0, submissions=0, batches=0; };
// One stage per layer, one owner thread. Producer and copy stream must be
// drained before reuse/free. The source pages are immutable until graph
// retirement. Exported IDs are a hint, never a page-table update.
class GraphDmaStage {
    int capacity_=0,budget_=0,n_=0,batch_mode_=0;
    size_t words_=0;
    const uint8_t* cpu_[4]{};
    Plane planes_[4]{};
    int32_t *in_=nullptr,*out_=nullptr,*record_=nullptr;
    cudaStream_t copy_=nullptr;
    cudaEvent_t ready_=nullptr;
    bool initialized_=false,failed_=false;
    Stats stats_{};
    cudaError_t fail(cudaError_t e){failed_=true;return e;}
public:
    GraphDmaStage()=default;
    GraphDmaStage(const GraphDmaStage&)=delete;
    GraphDmaStage& operator=(const GraphDmaStage&)=delete;
    ~GraphDmaStage(){
        // Caller has already drained and destroyed producer graph execs.
        // A failed retirement is not safe to reuse or free.
        if(copy_&&cudaStreamSynchronize(copy_)!=cudaSuccess)std::abort();
        if(ready_)cudaEventDestroy(ready_);
        if(copy_)cudaStreamDestroy(copy_);
        if(record_)cudaFree(record_);
        if(in_)cudaFreeHost(in_);
        if(out_)cudaFreeHost(out_);
    }
    cudaError_t init(const uint8_t* cpu_base,const uint8_t* mapped_base,
                       size_t host_bytes,const Plane* planes,int n,
                       int capacity,int budget){
        if(initialized_||copy_||failed_||!cpu_base||!mapped_base||!planes||
           n<1||n>4||capacity<1||capacity>max_pages||budget<1||
           budget>max_budget||budget>capacity)return cudaErrorInvalidValue;
        int dev=0,engines=0;cudaError_t e;
        if((e=cudaGetDevice(&dev))!=cudaSuccess||
           (e=cudaDeviceGetAttribute(&engines,cudaDevAttrAsyncEngineCount,dev))!=cudaSuccess)
            return fail(e);
        if(engines<1)return cudaErrorNotSupported;
        void* alias=nullptr;
        if((e=cudaHostGetDevicePointer(&alias,const_cast<uint8_t*>(cpu_base),0))!=cudaSuccess)
            return fail(e);
        if(alias!=mapped_base)return cudaErrorInvalidValue;
        for(int i=0;i<n;++i){
            uintptr_t p=0;
            if(!planes[i].stage||!planes[i].stride||
               !alias_span(reinterpret_cast<uintptr_t>(cpu_base),reinterpret_cast<uintptr_t>(mapped_base),
                           host_bytes,reinterpret_cast<uintptr_t>(planes[i].mapped),planes[i].stride,capacity,p))
                return cudaErrorInvalidValue;
            cpu_[i]=reinterpret_cast<const uint8_t*>(p);planes_[i]=planes[i];
        }
        capacity_=capacity;budget_=budget;n_=n;words_=size_t(budget)+2;
        batch_mode_=htrc_page_dma::batch_mode(std::getenv("STRATA_DMA_BATCH"));
        if((e=cudaStreamCreateWithFlags(&copy_,cudaStreamNonBlocking))!=cudaSuccess||
           (e=cudaEventCreateWithFlags(&ready_,cudaEventDisableTiming))!=cudaSuccess||
           (e=cudaHostAlloc(reinterpret_cast<void**>(&in_),words_*sizeof(int32_t),cudaHostAllocDefault))!=cudaSuccess||
           (e=cudaHostAlloc(reinterpret_cast<void**>(&out_),words_*sizeof(int32_t),cudaHostAllocDefault))!=cudaSuccess||
           (e=cudaMalloc(reinterpret_cast<void**>(&record_),words_*sizeof(int32_t)))!=cudaSuccess)
            return fail(e);
        std::fill_n(in_,words_,-1);std::fill_n(out_,words_,-1);
        // An external event must exist before graph capture; empty first stage.
        if((e=cudaEventRecord(ready_,copy_))!=cudaSuccess||
           (e=cudaEventSynchronize(ready_))!=cudaSuccess)return fail(e);
        initialized_=true;return cudaSuccess;
    }
    size_t bytes()const{return words_*sizeof(int32_t);}
    size_t pinned_bytes()const{return 2*bytes();}
    int32_t* record()const{return record_;}
    Stats stats()const{return stats_;}
    // Run outside capture, AFTER the previous graph AND commit have drained,
    // BEFORE the next graph is launched. No callback calls CUDA. All buffers
    // live through that graph. Source addresses are the pinned CPU aliases.
    cudaError_t prepare(int pos,cudaStream_t producer){
        if(!initialized_||failed_||!producer||pos<0||pos>=capacity_*cells_per_page)
            return cudaErrorInvalidValue;
        cudaStreamCaptureStatus capture;cudaError_t e;
        if((e=cudaStreamIsCapturing(producer,&capture))!=cudaSuccess)return fail(e);
        if(capture!=cudaStreamCaptureStatusNone)return cudaErrorStreamCaptureUnsupported;
        if((e=cudaStreamQuery(producer))!=cudaSuccess)return e;
        if((e=cudaEventQuery(ready_))!=cudaSuccess)return e;
        auto p=make_plan(out_,words_,pos,capacity_,budget_);
        // Discard the exported list immediately, even on skipped positions.
        out_[0]=-1;
        std::fill_n(in_,words_,-1);
        in_[0]=pos;in_[1]=int(p.pages.size());
        std::copy(p.pages.begin(),p.pages.end(),in_+2);
        htrc_page_dma::Plane planes[4]{};
        for(int a=0;a<n_;++a)planes[a]={cpu_[a],planes_[a].mapped,planes_[a].stage,planes_[a].stride};
        htrc_page_dma::Stats transfer{};
        if((e=htrc_page_dma::submit(planes,n_,p.pages.data(),int(p.pages.size()),capacity_,budget_,
                                   batch_mode_,copy_,transfer))!=cudaSuccess)return fail(e);
        if((e=cudaMemcpyAsync(record_,in_,bytes(),cudaMemcpyHostToDevice,copy_))!=cudaSuccess||
           (e=cudaEventRecord(ready_,copy_))!=cudaSuccess)return fail(e);
        ++stats_.calls;stats_.pages+=transfer.pages;stats_.runs+=transfer.runs;
        stats_.copies+=transfer.copies;stats_.bytes+=transfer.bytes;
        stats_.submissions+=transfer.submissions;stats_.batches+=transfer.batches;
        return cudaSuccess;
    }
    // This wait is a graph EVENT NODE, not a capture of an old dependency.
    // Its event must be recorded before every replay and not re-recorded
    // until the previous replay has finished.
    cudaError_t wait(cudaStream_t producer){
        if(!initialized_||failed_||!producer)return cudaErrorInvalidValue;
        cudaStreamCaptureStatus capture;auto e=cudaStreamIsCapturing(producer,&capture);
        if(e!=cudaSuccess)return e;
        if(capture==cudaStreamCaptureStatusInvalidated)return cudaErrorStreamCaptureInvalidated;
        return cudaStreamWaitEvent(producer,ready_,capture==cudaStreamCaptureStatusActive?
                                   cudaEventWaitExternal:cudaEventWaitDefault);
    }
    // Called after actual miss copies; record is overwritten by the next
    // prediction before this fixed-size D2H node. Host cannot read until the
    // whole producer graph has drained. No device->host poll in graph.
    cudaError_t export_record(cudaStream_t producer){
        if(!initialized_||failed_||!producer)return cudaErrorInvalidValue;
        return cudaMemcpyAsync(out_,record_,bytes(),cudaMemcpyDeviceToHost,producer);
    }
};
} // namespace htrc_dma
