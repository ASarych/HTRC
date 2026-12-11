#include "htrc_hot_v2.h"
#include "stream_capacity.hpp"
#include "graph_leaf_stage.cuh"
#include <cuda_fp16.h>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
using namespace htrc_stream_v2;
namespace {
void ck(cudaError_t e){
    if(e!=cudaSuccess){std::fprintf(stderr,"CUDA: %s\n",cudaGetErrorString(e));std::exit(2);}
}
template<class T> T* alloc(size_t n){
    T* p=nullptr;ck(cudaMalloc(reinterpret_cast<void**>(&p),n*sizeof(T)));return p;
}
int val(int token){return token%7-3;}
void half_at(uint8_t* p,float x){__half h=__float2half(x);std::memcpy(p,&h,2);}
void fill_plane(uint8_t* p,int fmt,int a,int cells){
    for(int page=0;page<cells/4;++page)for(int h=0;h<2;++h)for(int t=0;t<4;++t){
        size_t row=size_t(page)*8+h*4+t;
        int v=val(page*4+t);
        if(fmt==f16){
            for(int d=0;d<256;++d)half_at(p+2*(row*256+d),a==0?0.f:float(v));
        }else if(fmt==i8){
            if(a<2)std::memset(p+row*256,uint8_t(a==0?0:v),256);
            else for(int s=0;s<4;++s)half_at(p+2*(row*4+s),1.f);
        }else if(fmt==k8v4&&a==0){
            std::memset(p+row*256,0,256);
        }else if(fmt==k8v4&&a==1){
            for(int s=0;s<4;++s)half_at(p+2*(row*4+s),1.f);
        }else{
            int code=8+((fmt==q4&&a==0)?0:v);
            for(int b=0;b<8;++b){
                auto* block=p+row*144+b*18;
                half_at(block,1.f);std::memset(block+2,code|(code<<4),16);
            }
        }
    }
}
double reference(int pos,float lambda){
    double z=0,s=0;
    for(int t=0;t<=pos;++t){
        bool selected=t==0||t==4||t==8||t==pos;
        double w=selected?1.:lambda;s+=w*val(t);z+=w;
    }
    return s/z;
}
void run(int fmt,float lambda,bool one_partition=false){
    constexpr int cells=192,np=cells/4,nslots=2,budget=4;
    size_t total=0;for(int a=0;a<planes(fmt);++a)total+=np*stride(fmt,a);
    uint8_t *cpu=nullptr,*mapped=nullptr;
    ck(cudaHostAlloc(reinterpret_cast<void**>(&cpu),total,cudaHostAllocMapped));
    ck(cudaHostGetDevicePointer(reinterpret_cast<void**>(&mapped),cpu,0));
    Pages p{};p.format=fmt;p.logical_pages=np;p.physical_slots=nslots;
    int32_t* table=alloc<int32_t>(np);p.table=table;
    std::vector<int32_t> map(np,-1);map[0]=0;map[3]=1;
    ck(cudaMemcpy(table,map.data(),np*sizeof(int32_t),cudaMemcpyHostToDevice));
    uint8_t* slots[4]{};size_t off=0;
    for(int a=0;a<planes(fmt);++a){
        size_t s=stride(fmt,a);fill_plane(cpu+off,fmt,a,cells);
        p.mapped[a]=mapped+off;slots[a]=alloc<uint8_t>(nslots*s);p.slots[a]=slots[a];
        ck(cudaMemcpy(slots[a],cpu+off,s,cudaMemcpyHostToDevice));
        ck(cudaMemcpy(slots[a]+s,cpu+off+3*s,s,cudaMemcpyHostToDevice));
        off+=np*s;
    }
    auto* q=alloc<float>(16*256);auto* anchor=alloc<float>(2*256);auto* out=alloc<float>(16*256);
    auto* ids=alloc<int32_t>(4);auto* step=alloc<int32_t>(4);
    auto* live=alloc<int>(1);auto* status=alloc<int>(1);
    cudaStream_t stream=nullptr;ck(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    ck(cudaMemsetAsync(q,0,16*256*sizeof(float),stream));ck(cudaMemsetAsync(anchor,0,2*256*sizeof(float),stream));
    ck(cudaMemsetAsync(live,0,sizeof(int),stream));ck(cudaStreamSynchronize(stream));
    {
        GraphLeafStage stage;ck(stage.init(p,cells,budget,1<<20,cpu,mapped,total,stream));
        const auto* api=strata_htrc_query_v2();
        assert(api&&api->version==2&&api->bytes==sizeof(HtrcModuleV2)&&api->leaf==64&&(api->format_mask&(1u<<fmt)));
        const size_t state_budget=one_partition?
            htrc_stream_capacity::fixed_bytes<64,4,2,16,256>(cells)+
            htrc_stream_capacity::bytes_per_partition<16,256>():size_t(16)<<20;
        void* state=nullptr;ck(api->create(&state,cells,state_budget,anchor,stream));
        if(one_partition)assert(api->state_bytes(state)==state_budget);
        auto view=stage.view();Demand demand{};
        cudaGraph_t graph=nullptr;cudaGraphExec_t exec=nullptr;
        ck(cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal));
        ck(stage.wait());
        ck(api->plan(state,&view,q,ids,step,lambda,1.f,0,status,live,&demand));
        assert(demand.leaf_cells==64&&demand.mask_capacity==3);
        ck(api->evaluate(state,out));ck(stage.export_next(demand));
        ck(cudaStreamEndCapture(stream,&graph));ck(cudaGraphInstantiate(&exec,graph,0));
        std::vector<float> result(16*256);
        for(int pos:{126,127,128,129}){
            ck(stage.prepare(pos));
            int32_t si[]={pos,pos+1,(pos+1)/4,4},ii[]={0,4,8,pos};
            ck(cudaMemcpyAsync(step,si,sizeof(si),cudaMemcpyHostToDevice,stream));
            ck(cudaMemcpyAsync(ids,ii,sizeof(ii),cudaMemcpyHostToDevice,stream));
            ck(cudaGraphLaunch(exec,stream));ck(cudaStreamSynchronize(stream));
            int bad=-1,accepted=-1;
            ck(cudaMemcpy(&bad,status,sizeof(bad),cudaMemcpyDeviceToHost));
            ck(cudaMemcpy(&accepted,live,sizeof(accepted),cudaMemcpyDeviceToHost));
            assert(!bad&&accepted==pos+1);
            ck(cudaMemcpy(result.data(),out,result.size()*sizeof(float),cudaMemcpyDeviceToHost));
            double ref=reference(pos,lambda);
            for(float x:result)assert(std::isfinite(x)&&std::abs(double(x)-ref)<3e-5);
        }
        auto st=stage.stats();assert(st.calls==4&&st.pages>0&&st.bytes>0);
        std::vector<int32_t> map_after(np);
        ck(cudaMemcpy(map_after.data(),table,np*sizeof(int32_t),cudaMemcpyDeviceToHost));
        assert(map_after==map);
        std::printf("format=%d lambda=%.3f PASS pages=%llu bytes=%llu submissions=%llu batches=%llu\n",
            fmt,lambda,(unsigned long long)st.pages,(unsigned long long)st.bytes,
            (unsigned long long)st.submissions,(unsigned long long)st.batches);
        ck(cudaGraphExecDestroy(exec));ck(cudaGraphDestroy(graph));api->destroy(state);
    }
    ck(cudaStreamDestroy(stream));
    for(auto* ptr:slots)if(ptr)ck(cudaFree(ptr));
    ck(cudaFree(table));ck(cudaFree(q));ck(cudaFree(anchor));ck(cudaFree(out));
    ck(cudaFree(ids));ck(cudaFree(step));ck(cudaFree(live));ck(cudaFree(status));
    ck(cudaFreeHost(cpu));
}
}
int main(){
    ck(cudaSetDeviceFlags(cudaDeviceMapHost));
    for(int fmt=0;fmt<4;++fmt)run(fmt,0.f);
    run(f16,0.125f);
    run(f16,0.f,true);
    run(q4,0.125f,true);
    std::puts("PASS: four native formats, leaf closure, sparse and far math, graph DMA replay, unchanged map");
}
